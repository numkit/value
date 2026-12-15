// src/value_tensor_sortrows.cpp
//
// Pure L0 sortrows, issortedrows, and topkrows over numkit::Value.

#include <numkit/value/tensor_ops.hpp>
#include "value_tensor_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/radix_sort.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/thread_pool.h>
#include <keel/tuple.h>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {

namespace {

void validateSortRowsArgs(const Value &x, const keel::i32 *cols, keel::usize nCols)
{
    if (x.dims().is3D() || x.dims().ndim() > 2)
        throw Error("sortrows: input must be 2D",
                    0, 0, "sortrows", "", "numkit:sortrows:bad2D");
    const keel::usize C = x.dims().cols();
    for (keel::usize k = 0u; k < nCols; ++k) {
        const keel::i32 rawCol = cols[k];
        const keel::i32 absC = (rawCol < 0) ? -rawCol : rawCol;
        if (rawCol == 0 || keel::as<keel::usize>(absC) > C)
            throw Error("sortrows: column index out of range",
                        0, 0, "sortrows", "", "numkit:sortrows:badCol");
    }
}

using RowSortCmp = tensor_detail::SortCmp;
inline keel::String toAsciiLowerStr(keel::StringRef sv) { return tensor_detail::toAsciiLowerStr(sv); }
inline bool isNvOptionKey(const Value &v) { return tensor_detail::isSortNvKey(v); }
inline NanPlace parseRowNanPlace(const Value &v, const char *fn) { return tensor_detail::parseNanPlacementVal(v, fn); }
inline RowSortCmp parseRowCmpMethod(const Value &v, const char *fn) { return tensor_detail::parseCmpMethodVal(v, fn); }

template <typename C>
keel::Tuple<Value, Value>
sortRowsComplexImpl(const Value &x, ValueType vt, const C *data,
                    const keel::i32 *colsIn, keel::usize nColsIn,
                    NanPlace nanPlace, RowSortCmp cmpMethod, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows();
    const keel::usize ncols = x.dims().cols();
    if (R == 0u)
        return keel::make_tuple(x, Value::matrix(0u, 1u, ValueType::DOUBLE, mr));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = scratch.alloc_slice<keel::usize>(R);
    for (keel::usize i = 0u; i < R; ++i) perm[i] = i;

    keel::Array<keel::i32> defKeys(scratch.allocator());
    const keel::i32 *keysPtr = colsIn;
    keel::usize nKeys = nColsIn;
    if (nColsIn == 0u && ncols > 0u) {
        defKeys.resize_uninit(ncols);
        for (keel::usize c = 0u; c < ncols; ++c)
            defKeys[c] = keel::as<keel::i32>(c + 1u);
        keysPtr = defKeys.data();
        nKeys = ncols;
    }

    const bool useReal = (cmpMethod == RowSortCmp::Real);
    auto cxCmp = [useReal](const C &a, const C &b, bool desc, NanPlace np) noexcept -> keel::i32 {
        const bool an = tensor_detail::isNanComplex(a);
        const bool bn = tensor_detail::isNanComplex(b);
        const bool nanFirst = (np == NanPlace::Auto) ? desc : (np == NanPlace::First);
        if (an || bn) {
            if (an && bn) return 0;
            return (nanFirst ? an : bn) ? -1 : 1;
        }
        const bool ab = useReal ? tensor_detail::complexRealLess(a, b)
                                : tensor_detail::complexMagAngleLess(a, b);
        const bool ba = useReal ? tensor_detail::complexRealLess(b, a)
                                : tensor_detail::complexMagAngleLess(b, a);
        if (ab) return desc ? 1 : -1;
        if (ba) return desc ? -1 : 1;
        return 0;
    };

    keel::stable_sort(perm.data(), R,
        [data, R, ncols, keysPtr, nKeys, nanPlace, cxCmp](keel::usize a, keel::usize b) noexcept {
            for (keel::usize k = 0u; k < nKeys; ++k) {
                const keel::i32 rawCol = keysPtr[k];
                if (rawCol == 0) continue;
                const bool desc = rawCol < 0;
                const keel::usize c = keel::as<keel::usize>(desc ? -rawCol : rawCol) - 1u;
                if (c >= ncols) continue;
                const keel::i32 ord = cxCmp(data[c * R + a], data[c * R + b], desc, nanPlace);
                if (ord != 0) return ord < 0;
            }
            return false;
        },
        scratch.allocator());

    auto out = Value::matrixUninit(R, ncols, vt, mr);
    C *outPtr = (vt == ValueType::COMPLEX_SINGLE)
        ? reinterpret_cast<C *>(out.dataMut<keel::c32>())
        : reinterpret_cast<C *>(out.dataMut<keel::c64>());
    tensor_detail::gatherRowsColMajor(data, R, ncols, perm.data(), R, outPtr);
    auto idx = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
    keel::f64 *id = idx.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < R; ++i)
        id[i] = keel::index_0_to_1_f64(perm[i]);
    return keel::make_tuple(keel::move(out), keel::move(idx));
}

keel::Tuple<Value, Value>
sortRowsTextImpl(const Value &x, const keel::i32 *colsIn, keel::usize nColsIn,
                 NanPlace nanPlace, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows();
    const keel::usize C = x.dims().cols();
    const bool isStr = (x.type() == ValueType::STRING);
    if (R == 0u)
        return keel::make_tuple(x, Value::matrix(0u, 1u, ValueType::DOUBLE, mr));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = scratch.alloc_slice<keel::usize>(R);
    for (keel::usize i = 0u; i < R; ++i) perm[i] = i;

    keel::Array<keel::i32> defKeys(scratch.allocator());
    const keel::i32 *keysPtr = colsIn;
    keel::usize nKeys = nColsIn;
    if (nColsIn == 0u && C > 0u) {
        defKeys.resize_uninit(C);
        for (keel::usize c = 0u; c < C; ++c)
            defKeys[c] = keel::as<keel::i32>(c + 1u);
        keysPtr = defKeys.data();
        nKeys = C;
    }

    keel::stable_sort(perm.data(), R,
        [&x, R, C, keysPtr, nKeys, isStr, nanPlace](keel::usize a, keel::usize b) {
            for (keel::usize k = 0u; k < nKeys; ++k) {
                const keel::i32 rawCol = keysPtr[k];
                if (rawCol == 0) continue;
                const bool desc = rawCol < 0;
                const keel::usize c = keel::as<keel::usize>(desc ? -rawCol : rawCol) - 1u;
                if (c >= C) continue;
                if (isStr) {
                    const bool an = strings::isMissing(x, c * R + a);
                    const bool bn = strings::isMissing(x, c * R + b);
                    const bool nanFirst = (nanPlace == NanPlace::Auto) ? desc : (nanPlace == NanPlace::First);
                    if (an || bn) {
                        if (an && bn) continue;
                        return nanFirst ? an : bn;
                    }
                    const keel::i32 cmp = tensor_detail::compareLexText(strings::elemRef(x, c * R + a),
                                                                        strings::elemRef(x, c * R + b));
                    if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
                } else {
                    const keel::i32 cmp = tensor_detail::compareLexText(cells::at(x, c * R + a).asStringRef(),
                                                                        cells::at(x, c * R + b).asStringRef());
                    if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
                }
            }
            return false;
        },
        scratch.allocator());

    Value out = isStr ? strings::array(R, C, mr) : cells::create(R, C, mr);
    for (keel::usize c = 0u; c < C; ++c) {
        for (keel::usize i = 0u; i < R; ++i) {
            tensor_detail::copyCellElem(out, c * R + i, x, c * R + perm[i]);
        }
    }
    auto idx = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
    keel::f64 *id = idx.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < R; ++i) id[i] = keel::index_0_to_1_f64(perm[i]);
    return keel::make_tuple(keel::move(out), keel::move(idx));
}

keel::Tuple<Value, Value>
sortRowsImpl(const Value &x, const keel::i32 *cols, keel::usize nCols,
             NanPlace nanPlace, RowSortCmp cmpMethod, keel::Allocator *mr)
{
    validateSortRowsArgs(x, cols, nCols);

    if (x.type() == ValueType::COMPLEX_SINGLE)
        return sortRowsComplexImpl(x, ValueType::COMPLEX_SINGLE, x.data<keel::c32>(),
                                   cols, nCols, nanPlace, cmpMethod, mr);
    if (x.type() == ValueType::COMPLEX)
        return sortRowsComplexImpl(x, ValueType::COMPLEX, x.data<keel::c64>(),
                                   cols, nCols, nanPlace, cmpMethod, mr);

    if (x.type() == ValueType::STRING || x.type() == ValueType::CELL)
        return sortRowsTextImpl(x, cols, nCols, nanPlace, mr);

    const bool useAbs = (cmpMethod == RowSortCmp::Abs);
    const ValueType vt = x.type();
    const bool isDenseTyped = !x.isComplex() && !x.isSparse() && (
        vt == ValueType::DOUBLE || vt == ValueType::SINGLE ||
        vt == ValueType::INT8 || vt == ValueType::INT16 || vt == ValueType::INT32 || vt == ValueType::INT64 ||
        vt == ValueType::UINT8 || vt == ValueType::UINT16 || vt == ValueType::UINT32 || vt == ValueType::UINT64 ||
        vt == ValueType::LOGICAL || vt == ValueType::CHAR);

    if (isDenseTyped && !useAbs) {
        const keel::usize R = x.dims().rows();
        const keel::usize C = x.dims().cols();
        if (R == 0u) {
            return keel::make_tuple(Value::matrix(0u, C, vt, mr),
                                    Value::matrix(0u, 1u, ValueType::DOUBLE, mr));
        }

        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto perm = scratch.alloc_slice<keel::usize>(R);
        keel::parallel_for(R, 32768u, [&](keel::usize beg, keel::usize end) noexcept {
            for (keel::usize i = beg; i < end; ++i) perm[i] = i;
        });

        keel::Array<keel::i32> defKeys(scratch.allocator());
        const keel::i32 *keysPtr = cols;
        keel::usize nKeys = nCols;
        if (nCols == 0u && C > 0u) {
            defKeys.resize_uninit(C);
            for (keel::usize c = 0u; c < C; ++c)
                defKeys[c] = keel::as<keel::i32>(c + 1u);
            keysPtr = defKeys.data();
            nKeys = C;
        }

        if (R > 1u && C > 0u && nKeys > 0u) {
            auto keys = scratch.alloc_slice<keel::u64>(R);
            auto encodeFloatCol = [&](const auto *colPtr, bool desc, bool nanFirst) {
                const keel::u64 nanKey = nanFirst ? keel::u64{0} : keel::Limits<keel::u64>::kMax;
                keel::parallel_for(R, 32768u, [&](keel::usize beg, keel::usize end) noexcept {
                    for (keel::usize i = beg; i < end; ++i) {
                        const keel::f64 v = keel::as<keel::f64>(colPtr[perm[i]]);
                        if (keel::is_nan(v)) {
                            keys[i] = nanKey;
                        } else {
                            const keel::u64 bits = (v == 0.0) ? keel::u64{0} : keel::bit_cast<keel::u64>(v);
                            const keel::u64 ord = ((bits & (keel::u64{1} << 63)) != 0u)
                                ? ~bits
                                : (bits ^ (keel::u64{1} << 63));
                            keys[i] = desc ? ~ord : ord;
                        }
                    }
                });
            };
            auto encodeSignedCol = [&](const auto *colPtr, bool desc) {
                keel::parallel_for(R, 32768u, [&](keel::usize beg, keel::usize end) noexcept {
                    for (keel::usize i = beg; i < end; ++i) {
                        const keel::u64 ord =
                            keel::bit_cast<keel::u64>(keel::as<keel::i64>(colPtr[perm[i]])) ^
                            (keel::u64{1} << 63);
                        keys[i] = desc ? ~ord : ord;
                    }
                });
            };
            auto encodeUnsignedCol = [&](const auto *colPtr, bool desc) {
                keel::parallel_for(R, 32768u, [&](keel::usize beg, keel::usize end) noexcept {
                    for (keel::usize i = beg; i < end; ++i) {
                        const keel::u64 ord = keel::as<keel::u64>(colPtr[perm[i]]);
                        keys[i] = desc ? ~ord : ord;
                    }
                });
            };

            for (keel::usize ki = nKeys; ki-- > 0u;) {
                const keel::i32 rawCol = keysPtr[ki];
                if (rawCol == 0) continue;
                const bool desc = rawCol < 0;
                const keel::usize cIdx = keel::as<keel::usize>(desc ? -rawCol : rawCol) - 1u;
                if (cIdx >= C) continue;
                const bool nanFirst = (nanPlace == NanPlace::Auto) ? desc : (nanPlace == NanPlace::First);
                const keel::usize colOff = cIdx * R;
                switch (vt) {
                case ValueType::DOUBLE:  encodeFloatCol(x.data<keel::f64>() + colOff, desc, nanFirst); break;
                case ValueType::SINGLE:  encodeFloatCol(x.data<keel::f32>() + colOff, desc, nanFirst); break;
                case ValueType::INT8:    encodeSignedCol(x.data<keel::i8>() + colOff, desc); break;
                case ValueType::INT16:   encodeSignedCol(x.data<keel::i16>() + colOff, desc); break;
                case ValueType::INT32:   encodeSignedCol(x.data<keel::i32>() + colOff, desc); break;
                case ValueType::INT64:   encodeSignedCol(x.data<keel::i64>() + colOff, desc); break;
                case ValueType::UINT8:   encodeUnsignedCol(x.data<keel::u8>() + colOff, desc); break;
                case ValueType::UINT16:  encodeUnsignedCol(x.data<keel::u16>() + colOff, desc); break;
                case ValueType::UINT32:  encodeUnsignedCol(x.data<keel::u32>() + colOff, desc); break;
                case ValueType::UINT64:  encodeUnsignedCol(x.data<keel::u64>() + colOff, desc); break;
                case ValueType::LOGICAL: encodeUnsignedCol(x.logicalSpan().data() + colOff, desc); break;
                case ValueType::CHAR:    encodeUnsignedCol(x.data<char>() + colOff, desc); break;
                default: break;
                }
                keel::radix_sort_by_key<keel::u64, keel::usize>(
                    keys.data(), perm.data(), R, false, keel::RadixNanOrder::Auto, scratch.allocator());
            }
        }

        Value sorted;
        auto gatherTypedFast = [&](const auto *srcPtr, auto *dstPtr) {
            if (R * C >= 65536u && C > 1u) {
                keel::parallel_for(C, 1u, [&](keel::usize cb, keel::usize ce) noexcept {
                    for (keel::usize j = cb; j < ce; ++j) {
                        const auto *sc = srcPtr + j * R;
                        auto *dc = dstPtr + j * R;
                        for (keel::usize i = 0u; i < R; ++i) dc[i] = sc[perm[i]];
                    }
                });
            } else if (R >= 65536u) {
                for (keel::usize j = 0u; j < C; ++j) {
                    const auto *sc = srcPtr + j * R;
                    auto *dc = dstPtr + j * R;
                    keel::parallel_for(R, 32768u, [&](keel::usize beg, keel::usize end) noexcept {
                        for (keel::usize i = beg; i < end; ++i) dc[i] = sc[perm[i]];
                    });
                }
            } else {
                tensor_detail::gatherRowsColMajor(srcPtr, R, C, perm.data(), R, dstPtr);
            }
        };
        auto gatherNum = [&](auto tag) {
            using T = decltype(tag);
            sorted = Value::matrixUninit(R, C, vt, mr);
            gatherTypedFast(x.data<T>(), sorted.dataMut<T>());
        };
        if (C == 0u) {
            sorted = Value::matrix(R, 0u, vt, mr);
        } else {
            switch (vt) {
            case ValueType::DOUBLE:  gatherNum(keel::f64{}); break;
            case ValueType::SINGLE:  gatherNum(keel::f32{}); break;
            case ValueType::INT8:    gatherNum(keel::i8{});  break;
            case ValueType::INT16:   gatherNum(keel::i16{}); break;
            case ValueType::INT32:   gatherNum(keel::i32{}); break;
            case ValueType::INT64:   gatherNum(keel::i64{}); break;
            case ValueType::UINT8:   gatherNum(keel::u8{});  break;
            case ValueType::UINT16:  gatherNum(keel::u16{}); break;
            case ValueType::UINT32:  gatherNum(keel::u32{}); break;
            case ValueType::UINT64:  gatherNum(keel::u64{}); break;
            case ValueType::LOGICAL:
                sorted = Value::matrixUninit(R, C, ValueType::LOGICAL, mr);
                gatherTypedFast(x.logicalSpan().data(), sorted.logicalSpanMut().data());
                break;
            case ValueType::CHAR:
                sorted = Value::matrixUninit(R, C, ValueType::CHAR, mr);
                gatherTypedFast(x.data<char>(), sorted.dataMut<char>());
                break;
            default: break;
            }
        }
        auto idx = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
        keel::f64 *id = idx.dataMut<keel::f64>();
        keel::parallel_for(R, 32768u, [&](keel::usize beg, keel::usize end) noexcept {
            for (keel::usize i = beg; i < end; ++i)
                id[i] = keel::index_0_to_1_f64(perm[i]);
        });
        return keel::make_tuple(keel::move(sorted), keel::move(idx));
    }

    Value m = tensor_detail::valueToDouble(x, mr);
    const keel::usize R = m.dims().rows();
    const keel::usize C = m.dims().cols();
    if (R == 0u) {
        const ValueType outVt = (vt == ValueType::EMPTY) ? ValueType::DOUBLE : vt;
        return keel::make_tuple(Value::matrix(0u, C, outVt, mr),
                                Value::matrix(0u, 1u, ValueType::DOUBLE, mr));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = scratch.alloc_slice<keel::usize>(R);
    for (keel::usize i = 0u; i < R; ++i) perm[i] = i;

    keel::Array<keel::i32> defKeys(scratch.allocator());
    const keel::i32 *keysPtr = cols;
    keel::usize nKeys = nCols;
    if (nCols == 0u && C > 0u) {
        defKeys.resize_uninit(C);
        for (keel::usize c = 0u; c < C; ++c)
            defKeys[c] = keel::as<keel::i32>(c + 1u);
        keysPtr = defKeys.data();
        nKeys = C;
    }

    const keel::f64 *md = m.data<keel::f64>();
    keel::stable_sort(perm.data(), R,
        [md, R, C, keysPtr, nKeys, nanPlace, useAbs](keel::usize a, keel::usize b) noexcept {
            for (keel::usize k = 0u; k < nKeys; ++k) {
                const keel::i32 rawCol = keysPtr[k];
                if (rawCol == 0) continue;
                const bool desc = rawCol < 0;
                const keel::usize cIdx = keel::as<keel::usize>(desc ? -rawCol : rawCol) - 1u;
                if (cIdx >= C) continue;
                const keel::f64 av = md[cIdx * R + a];
                const keel::f64 bv = md[cIdx * R + b];
                const bool aNan = keel::is_nan(av);
                const bool bNan = keel::is_nan(bv);
                const bool nanFirst = (nanPlace == NanPlace::Auto) ? desc : (nanPlace == NanPlace::First);
                if (aNan || bNan) {
                    if (aNan && bNan) continue;
                    return nanFirst ? aNan : bNan;
                }
                if (useAbs) {
                    if (tensor_detail::realAbsLess(av, bv)) return !desc;
                    if (tensor_detail::realAbsLess(bv, av)) return desc;
                } else {
                    if (av < bv) return !desc;
                    if (av > bv) return desc;
                }
            }
            return false;
        },
        scratch.allocator());

    Value sorted;
    auto gatherTyped = [&](auto tag) {
        using T = decltype(tag);
        sorted = Value::matrixUninit(R, C, vt, mr);
        tensor_detail::gatherRowsColMajor(x.data<T>(), R, C, perm.data(), R, sorted.dataMut<T>());
    };
    if (C == 0u) {
        sorted = Value::matrix(R, 0u, (vt == ValueType::EMPTY) ? ValueType::DOUBLE : vt, mr);
    } else {
        switch (vt) {
        case ValueType::DOUBLE:  gatherTyped(keel::f64{}); break;
        case ValueType::SINGLE:  gatherTyped(keel::f32{}); break;
        case ValueType::INT8:    gatherTyped(keel::i8{});  break;
        case ValueType::INT16:   gatherTyped(keel::i16{}); break;
        case ValueType::INT32:   gatherTyped(keel::i32{}); break;
        case ValueType::INT64:   gatherTyped(keel::i64{}); break;
        case ValueType::UINT8:   gatherTyped(keel::u8{});  break;
        case ValueType::UINT16:  gatherTyped(keel::u16{}); break;
        case ValueType::UINT32:  gatherTyped(keel::u32{}); break;
        case ValueType::UINT64:  gatherTyped(keel::u64{}); break;
        case ValueType::LOGICAL:
            sorted = Value::matrixUninit(R, C, ValueType::LOGICAL, mr);
            tensor_detail::gatherRowsColMajor(x.logicalSpan().data(), R, C, perm.data(), R, sorted.logicalSpanMut().data());
            break;
        case ValueType::CHAR:
            sorted = Value::matrixUninit(R, C, ValueType::CHAR, mr);
            tensor_detail::gatherRowsColMajor(x.data<char>(), R, C, perm.data(), R, sorted.dataMut<char>());
            break;
        default:
            sorted = Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
            tensor_detail::gatherRowsColMajor(md, R, C, perm.data(), R, sorted.dataMut<keel::f64>());
            break;
        }
    }
    auto idx = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
    keel::f64 *id = idx.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < R; ++i)
        id[i] = keel::index_0_to_1_f64(perm[i]);
    return keel::make_tuple(keel::move(sorted), keel::move(idx));
}

} // namespace

keel::Tuple<Value, Value> sortrows(const Value &x, keel::Allocator *mr)
{
    return sortRowsImpl(x, nullptr, 0u, NanPlace::Auto, RowSortCmp::Auto, mr);
}

keel::Tuple<Value, Value> sortrows(const Value &x, keel::ArrayRef<keel::i32> cols, keel::Allocator *mr)
{
    return sortRowsImpl(x, cols.data(), cols.size(), NanPlace::Auto, RowSortCmp::Auto, mr);
}

void sortrows(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> cols(scratch.allocator());
    NanPlace nanPlace = NanPlace::Auto;
    RowSortCmp cmpMethod = RowSortCmp::Auto;

    auto dirDescend = [](keel::StringRef sv) -> bool {
        const keel::String s = toAsciiLowerStr(sv);
        if (s == "ascend") return false;
        if (s == "descend") return true;
        throw Error("sortrows: direction must be 'ascend' or 'descend'",
                    0, 0, "sortrows", "", "numkit:sortrows:badDirection");
    };
    auto collectDirs = [&](const Value &v, keel::Array<keel::u8> &out) {
        if (v.type() == ValueType::CELL) {
            for (const auto &e : cells::items(v))
                out.push_back(dirDescend(e.toString()) ? keel::u8{1} : keel::u8{0});
        } else if (v.type() == ValueType::STRING && v.numel() > 1u) {
            for (keel::usize idx = 0u; idx < v.numel(); ++idx)
                out.push_back(dirDescend(strings::elemRef(v, idx)) ? keel::u8{1} : keel::u8{0});
        } else {
            out.push_back(dirDescend(v.toString()) ? keel::u8{1} : keel::u8{0});
        }
    };
    auto isDirArg = [](const Value &v) {
        return (v.isText() && !isNvOptionKey(v)) || v.isCell();
    };

    keel::usize i = 0u;
    const keel::usize C = x.dims().cols();
    if (i < opts.size() && !opts[i].isText() && !opts[i].isCell()) {
        if (!opts[i].isEmpty()) {
            const keel::ArrayRef<keel::f64> cv = coerce::viewDouble(opts[i], scratch);
            cols.reserve(cv.size());
            for (keel::usize k = 0u; k < cv.size(); ++k) {
                const keel::f64 v = cv[k];
                if (v != keel::floor(v))
                    throw Error("sortrows: column index must be an integer",
                                0, 0, "sortrows", "", "numkit:sortrows:badCol");
                cols.push_back(keel::as<keel::i32>(v));
            }
        }
        ++i;
    }
    if (i < opts.size() && !opts[i].isEmpty() && isDirArg(opts[i])) {
        keel::Array<keel::u8> dirs(scratch.allocator());
        collectDirs(opts[i], dirs);
        if (cols.empty()) {
            if (dirs.size() == 1u) {
                const bool d = dirs[0] != 0u;
                for (keel::usize k = 1u; k <= C; ++k)
                    cols.push_back(d ? -keel::as<keel::i32>(k) : keel::as<keel::i32>(k));
            } else {
                if (dirs.size() != C)
                    throw Error("sortrows: number of directions must match the number of columns",
                                0, 0, "sortrows", "", "numkit:sortrows:dirCount");
                for (keel::usize k = 0u; k < C; ++k)
                    cols.push_back(dirs[k] ? -keel::as<keel::i32>(k + 1u) : keel::as<keel::i32>(k + 1u));
            }
        } else {
            if (dirs.size() == 1u) {
                const bool d = dirs[0] != 0u;
                for (auto &cc : cols) {
                    const keel::i32 a = (cc < 0) ? -cc : cc;
                    cc = d ? -a : a;
                }
            } else {
                if (dirs.size() != cols.size())
                    throw Error("sortrows: number of directions must match the number of sort columns",
                                0, 0, "sortrows", "", "numkit:sortrows:dirCount");
                for (keel::usize k = 0u; k < cols.size(); ++k) {
                    const keel::i32 a = (cols[k] < 0) ? -cols[k] : cols[k];
                    cols[k] = dirs[k] ? -a : a;
                }
            }
        }
        ++i;
    } else if (i < opts.size() && !opts[i].isText()) {
        throw Error("sortrows: direction must be 'ascend' or 'descend'",
                    0, 0, "sortrows", "", "numkit:sortrows:badDirection");
    }

    while (i < opts.size()) {
        if (!opts[i].isText() || (opts[i].isString() && !opts[i].isScalar()))
            throw Error("sortrows: invalid name-value argument",
                        0, 0, "sortrows", "", "numkit:sortrows:badArg");
        const keel::String nm = toAsciiLowerStr(opts[i].toString());
        if (i + 1u >= opts.size())
            throw Error(keel::format("sortrows: missing value for parameter '{}'", opts[i].toString()),
                        0, 0, "sortrows", "", "numkit:sortrows:unmatchedPVPair");
        if (nm == "missingplacement") {
            nanPlace = parseRowNanPlace(opts[i + 1u], "sortrows");
        } else if (nm == "comparisonmethod") {
            cmpMethod = parseRowCmpMethod(opts[i + 1u], "sortrows");
        } else {
            throw Error(keel::format("sortrows: unknown parameter '{}'", opts[i].toString()),
                        0, 0, "sortrows", "", "numkit:sortrows:badOption");
        }
        i = i + 2u;
    }

    auto [sorted, idx] = sortRowsImpl(x, cols.data(), cols.size(), nanPlace, cmpMethod, mr);
    if (outs.size() > 0u) outs[0] = keel::move(sorted);
    if (outs.size() > 1u) outs[1] = keel::move(idx);
}

} // namespace numkit
