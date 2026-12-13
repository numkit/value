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
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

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

template <typename C>
keel::Tuple<Value, Value>
sortRowsComplexImpl(const Value &x, ValueType vt, const C *data,
                    const keel::i32 *colsIn, keel::usize nColsIn, keel::Allocator *mr)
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

    auto cxLess = [](const C &a, const C &b) noexcept {
        const bool an = tensor_detail::isNanComplex(a);
        const bool bn = tensor_detail::isNanComplex(b);
        if (an || bn) {
            if (an && bn) return false;
            return bn;
        }
        return tensor_detail::complexMagAngleLess(a, b);
    };

    keel::stable_sort(perm.data(), R,
        [data, R, ncols, keysPtr, nKeys, cxLess](keel::usize a, keel::usize b) noexcept {
            for (keel::usize k = 0u; k < nKeys; ++k) {
                const keel::i32 rawCol = keysPtr[k];
                if (rawCol == 0) continue;
                const bool desc = rawCol < 0;
                const keel::usize c = keel::as<keel::usize>(desc ? -rawCol : rawCol) - 1u;
                if (c >= ncols) continue;
                const C &va = data[c * R + a];
                const C &vb = data[c * R + b];
                if (cxLess(va, vb)) return !desc;
                if (cxLess(vb, va)) return desc;
            }
            return false;
        },
        scratch.allocator());

    auto out = Value::matrixUninit(R, ncols, vt, mr);
    C *outPtr = (vt == ValueType::COMPLEX_SINGLE)
        ? reinterpret_cast<C *>(out.complexSingleDataMut())
        : reinterpret_cast<C *>(out.complexDataMut());
    tensor_detail::gatherRowsColMajor(data, R, ncols, perm.data(), R, outPtr);
    auto idx = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
    keel::f64 *id = idx.doubleDataMut();
    for (keel::usize i = 0u; i < R; ++i)
        id[i] = keel::index_0_to_1_f64(perm[i]);
    return keel::make_tuple(keel::move(out), keel::move(idx));
}

keel::Tuple<Value, Value>
sortRowsImpl(const Value &x, const keel::i32 *cols, keel::usize nCols, keel::Allocator *mr)
{
    validateSortRowsArgs(x, cols, nCols);

    if (x.type() == ValueType::COMPLEX_SINGLE)
        return sortRowsComplexImpl(x, ValueType::COMPLEX_SINGLE, x.complexSingleData(), cols, nCols, mr);
    if (x.type() == ValueType::COMPLEX)
        return sortRowsComplexImpl(x, ValueType::COMPLEX, x.complexData(), cols, nCols, mr);

    Value m = tensor_detail::valueToDouble(x, mr);
    const keel::usize R = m.dims().rows();
    const keel::usize C = m.dims().cols();
    if (R == 0u)
        return keel::make_tuple(keel::move(m), Value::matrix(0u, 1u, ValueType::DOUBLE, mr));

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

    const keel::f64 *md = m.doubleData();
    keel::stable_sort(perm.data(), R,
        [md, R, C, keysPtr, nKeys](keel::usize a, keel::usize b) noexcept {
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
                if (aNan && bNan) continue;
                if (aNan) return desc;
                if (bNan) return !desc;
                if (av < bv) return !desc;
                if (av > bv) return desc;
            }
            return false;
        },
        scratch.allocator());

    auto sorted = Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    tensor_detail::gatherRowsColMajor(md, R, C, perm.data(), R, sorted.doubleDataMut());
    auto idx = Value::matrixUninit(R, 1u, ValueType::DOUBLE, mr);
    keel::f64 *id = idx.doubleDataMut();
    for (keel::usize i = 0u; i < R; ++i)
        id[i] = keel::index_0_to_1_f64(perm[i]);
    return keel::make_tuple(keel::move(sorted), keel::move(idx));
}

template <typename C>
void topkrowsPermComplex(const C *data, keel::usize rows, keel::usize cols, keel::usize kk,
                         keel::ArrayRef<keel::usize> keyCols, keel::ArrayRef<keel::u8> descFlags,
                         bool compareRealFirst, keel::usize *permOut, keel::Allocator *scratchAlloc)
{
    using R = typename C::ValueType;
    keel::ArenaTemp scratch = keel::get_scratch(scratchAlloc);
    auto idx = scratch.alloc_slice<keel::usize>(rows);
    for (keel::usize i = 0u; i < rows; ++i) idx[i] = i;

    keel::stable_sort(idx.data(), rows,
        [data, rows, cols, keyCols, descFlags, compareRealFirst](keel::usize a, keel::usize b) noexcept {
            for (keel::usize j = 0u; j < keyCols.size(); ++j) {
                const keel::usize c = keyCols[j];
                if (c >= cols) continue;
                const C za = data[c * rows + a];
                const C zb = data[c * rows + b];
                const bool aNan = tensor_detail::isNanComplex(za);
                const bool bNan = tensor_detail::isNanComplex(zb);
                if (aNan && bNan) continue;
                if (aNan) return false;
                if (bNan) return true;
                R ka1 = R(0), ka2 = R(0), kb1 = R(0), kb2 = R(0);
                if (compareRealFirst) {
                    ka1 = za.real(); ka2 = za.imag();
                    kb1 = zb.real(); kb2 = zb.imag();
                } else {
                    ka1 = keel::abs(za); ka2 = keel::atan2(za.imag(), za.real());
                    kb1 = keel::abs(zb); kb2 = keel::atan2(zb.imag(), zb.real());
                }
                const bool desc = (descFlags[j] != 0u);
                if (ka1 != kb1) return desc ? (ka1 > kb1) : (ka1 < kb1);
                if (ka2 != kb2) return desc ? (ka2 > kb2) : (ka2 < kb2);
            }
            return false;
        },
        scratch.allocator());

    keel::copy_n(idx.data(), kk, permOut);
}

void topkrowsPermF64(const keel::f64 *data, keel::usize rows, keel::usize cols, keel::usize kk,
                     keel::ArrayRef<keel::usize> keyCols, keel::ArrayRef<keel::u8> descFlags,
                     keel::usize *permOut, keel::Allocator *scratchAlloc)
{
    keel::ArenaTemp scratch = keel::get_scratch(scratchAlloc);
    auto idx = scratch.alloc_slice<keel::usize>(rows);
    for (keel::usize i = 0u; i < rows; ++i) idx[i] = i;

    keel::stable_sort(idx.data(), rows,
        [data, rows, cols, keyCols, descFlags](keel::usize a, keel::usize b) noexcept {
            for (keel::usize j = 0u; j < keyCols.size(); ++j) {
                const keel::usize c = keyCols[j];
                if (c >= cols) continue;
                const keel::f64 va = data[c * rows + a];
                const keel::f64 vb = data[c * rows + b];
                const bool aNan = keel::is_nan(va);
                const bool bNan = keel::is_nan(vb);
                if (aNan && bNan) continue;
                if (aNan) return false;
                if (bNan) return true;
                if (va == vb) continue;
                return (descFlags[j] != 0u) ? (va > vb) : (va < vb);
            }
            return false;
        },
        scratch.allocator());

    keel::copy_n(idx.data(), kk, permOut);
}

keel::Tuple<Value, Value> topkrowsImpl(
    const Value &x, keel::usize k, keel::ArrayRef<keel::i32> colsIn,
    keel::ArrayRef<bool> descIn, keel::StringRef comparisonMethod,
    bool wantIndices, keel::Allocator *mr)
{
    if (x.dims().ndim() != 2)
        throw Error("topkrows: input must be a 2D matrix",
                    0, 0, "topkrows", "", "numkit:topkrows:notMatrix");

    const keel::usize m = keel::as<keel::usize>(x.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(x.dims().dim(1));
    const keel::usize kk = keel::min(k, m);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool isAuto = comparisonMethod.empty() || comparisonMethod.equals_ignore_ascii_case("auto");
    const bool isReal = comparisonMethod.equals_ignore_ascii_case("real");
    const bool isAbs  = comparisonMethod.equals_ignore_ascii_case("abs");
    if (!isAuto && !isReal && !isAbs)
        throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                    0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");

    keel::Array<keel::usize> cols(scratch.allocator());
    keel::Array<keel::u8> desc(scratch.allocator());
    bool anyNegCol = false;
    if (colsIn.empty()) {
        cols.reserve(n);
        for (keel::usize j = 0u; j < n; ++j) cols.push_back(j);
    } else {
        cols.reserve(colsIn.size());
        for (keel::i32 rawCol : colsIn) {
            if (rawCol == 0)
                throw Error("topkrows: column index out of range",
                            0, 0, "topkrows", "", "numkit:topkrows:badCol");
            const keel::i32 absCol = (rawCol < 0) ? -rawCol : rawCol;
            if (rawCol < 0) anyNegCol = true;
            const keel::usize col0 = keel::as<keel::usize>(absCol) - 1u;
            if (col0 >= n)
                throw Error("topkrows: column index out of range",
                            0, 0, "topkrows", "", "numkit:topkrows:badCol");
            cols.push_back(col0);
        }
    }

    if (descIn.size() == 1u) {
        desc.assign(cols.size(), descIn[0] ? keel::u8{1} : keel::u8{0});
    } else if (descIn.empty()) {
        if (anyNegCol && !colsIn.empty()) {
            desc.reserve(cols.size());
            for (keel::i32 rawCol : colsIn)
                desc.push_back(rawCol < 0 ? keel::u8{0} : keel::u8{1});
        } else {
            desc.assign(cols.size(), keel::u8{1});
        }
    } else if (descIn.size() == cols.size()) {
        desc.reserve(cols.size());
        for (bool d : descIn) desc.push_back(d ? keel::u8{1} : keel::u8{0});
    } else {
        throw Error("topkrows: direction must be a scalar or match the length of col",
                    0, 0, "topkrows", "", "numkit:topkrows:dirSize");
    }

    auto out = (n == 0u) ? Value::matrix(kk, 0u, x.type(), mr)
                         : Value::matrixUninit(kk, n, x.type(), mr);

    if (kk == 0u) {
        Value emptyIdx = wantIndices ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr) : Value();
        return keel::make_tuple(keel::move(out), keel::move(emptyIdx));
    }

    auto perm = scratch.alloc_slice<keel::usize>(kk);
    if (n == 0u) {
        for (keel::usize i = 0u; i < kk; ++i) perm[i] = i;
    } else if (x.type() == ValueType::COMPLEX_SINGLE) {
        topkrowsPermComplex(
            x.complexSingleData(), m, n, kk,
            keel::ArrayRef<keel::usize>(cols.data(), cols.size()),
            keel::ArrayRef<keel::u8>(desc.data(), desc.size()),
            isReal, perm.data(), scratch.allocator());
    } else if (x.isComplex() || isAbs) {
        const bool compareRealFirst = isReal || (isAuto && !x.isComplex());
        const keel::ArrayRef<keel::c64> acv = x.viewComplex(scratch);
        topkrowsPermComplex(
            acv.data(), m, n, kk,
            keel::ArrayRef<keel::usize>(cols.data(), cols.size()),
            keel::ArrayRef<keel::u8>(desc.data(), desc.size()),
            compareRealFirst, perm.data(), scratch.allocator());
    } else {
        const keel::ArrayRef<keel::f64> av = x.viewDouble(scratch);
        topkrowsPermF64(
            av.data(), m, n, kk,
            keel::ArrayRef<keel::usize>(cols.data(), cols.size()),
            keel::ArrayRef<keel::u8>(desc.data(), desc.size()),
            perm.data(), scratch.allocator());
    }

    if (n > 0u) {
        const keel::usize *idxPtr = perm.data();
        switch (x.type()) {
        case ValueType::DOUBLE:         tensor_detail::gatherRowsColMajor(x.doubleData(),        m, n, idxPtr, kk, out.doubleDataMut());        break;
        case ValueType::SINGLE:         tensor_detail::gatherRowsColMajor(x.singleData(),        m, n, idxPtr, kk, out.singleDataMut());        break;
        case ValueType::UINT8:          tensor_detail::gatherRowsColMajor(x.uint8Data(),         m, n, idxPtr, kk, out.uint8DataMut());         break;
        case ValueType::UINT16:         tensor_detail::gatherRowsColMajor(x.uint16Data(),        m, n, idxPtr, kk, out.uint16DataMut());        break;
        case ValueType::UINT32:         tensor_detail::gatherRowsColMajor(x.uint32Data(),        m, n, idxPtr, kk, out.uint32DataMut());        break;
        case ValueType::UINT64:         tensor_detail::gatherRowsColMajor(x.uint64Data(),        m, n, idxPtr, kk, out.uint64DataMut());        break;
        case ValueType::INT8:           tensor_detail::gatherRowsColMajor(x.int8Data(),          m, n, idxPtr, kk, out.int8DataMut());          break;
        case ValueType::INT16:          tensor_detail::gatherRowsColMajor(x.int16Data(),         m, n, idxPtr, kk, out.int16DataMut());         break;
        case ValueType::INT32:          tensor_detail::gatherRowsColMajor(x.int32Data(),         m, n, idxPtr, kk, out.int32DataMut());         break;
        case ValueType::INT64:          tensor_detail::gatherRowsColMajor(x.int64Data(),         m, n, idxPtr, kk, out.int64DataMut());         break;
        case ValueType::LOGICAL:        tensor_detail::gatherRowsColMajor(x.logicalData(),       m, n, idxPtr, kk, out.logicalDataMut());       break;
        case ValueType::COMPLEX:        tensor_detail::gatherRowsColMajor(x.complexData(),       m, n, idxPtr, kk, out.complexDataMut());       break;
        case ValueType::COMPLEX_SINGLE: tensor_detail::gatherRowsColMajor(x.complexSingleData(), m, n, idxPtr, kk, out.complexSingleDataMut()); break;
        case ValueType::CHAR:           tensor_detail::gatherRowsColMajor(x.charData(),          m, n, idxPtr, kk, out.charDataMut());          break;
        default: {
            const keel::ArrayRef<keel::f64> av = x.viewDouble(scratch);
            tensor_detail::gatherRowsColMajor(av.data(), m, n, idxPtr, kk, out.doubleDataMut());
            break;
        }
        }
    }

    Value idxVal;
    if (wantIndices) {
        idxVal = Value::matrixUninit(kk, 1u, ValueType::DOUBLE, mr);
        keel::f64 *id = idxVal.doubleDataMut();
        for (keel::usize i = 0u; i < kk; ++i)
            id[i] = keel::as<keel::f64>(perm[i] + 1u);
    }
    return keel::make_tuple(keel::move(out), keel::move(idxVal));
}

} // namespace

keel::Tuple<Value, Value> sortrows(const Value &x, keel::Allocator *mr)
{
    return sortRowsImpl(x, nullptr, 0u, mr);
}

keel::Tuple<Value, Value> sortrows(const Value &x, keel::ArrayRef<keel::i32> cols, keel::Allocator *mr)
{
    return sortRowsImpl(x, cols.data(), cols.size(), mr);
}

void sortrows(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> cols(scratch.allocator());

    auto dirDescend = [](keel::StringRef sv) -> bool {
        keel::String s = keel::String::from(sv);
        s.to_ascii_lower_in_place();
        if (s == "ascend") return false;
        if (s == "descend") return true;
        throw Error("sortrows: direction must be 'ascend' or 'descend'",
                    0, 0, "sortrows", "", "numkit:sortrows:badDirection");
    };
    auto collectDirs = [&](const Value &v, keel::Array<keel::u8> &out) {
        if (v.type() == ValueType::CELL ||
            (v.type() == ValueType::STRING && v.numel() > 1u)) {
            for (const auto &e : v.cellDataVec())
                out.push_back(dirDescend(e.toString()) ? keel::u8{1} : keel::u8{0});
        } else {
            out.push_back(dirDescend(v.toString()) ? keel::u8{1} : keel::u8{0});
        }
    };
    auto isDirArg = [](const Value &v) { return v.isText() || v.isCell(); };

    if (!opts.empty() && !opts[0].isEmpty()) {
        const auto &c = opts[0];
        if (isDirArg(c)) {
            const keel::usize C = x.dims().cols();
            keel::Array<keel::u8> dirs(scratch.allocator());
            collectDirs(c, dirs);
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
            const keel::ArrayRef<keel::f64> cv = c.viewDouble(scratch);
            cols.reserve(cv.size());
            for (keel::usize i = 0u; i < cv.size(); ++i) {
                const keel::f64 v = cv[i];
                if (v != keel::floor(v))
                    throw Error("sortrows: column index must be an integer",
                                0, 0, "sortrows", "", "numkit:sortrows:badCol");
                cols.push_back(keel::as<keel::i32>(v));
            }
            if (opts.size() >= 2u && !opts[1].isEmpty()) {
                if (!isDirArg(opts[1]))
                    throw Error("sortrows: direction must be 'ascend' or 'descend'",
                                0, 0, "sortrows", "", "numkit:sortrows:badDirection");
                keel::Array<keel::u8> dirs(scratch.allocator());
                collectDirs(opts[1], dirs);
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
                    for (keel::usize i = 0u; i < cols.size(); ++i) {
                        const keel::i32 a = (cols[i] < 0) ? -cols[i] : cols[i];
                        cols[i] = dirs[i] ? -a : a;
                    }
                }
            }
        }
    }
    auto [sorted, idx] = sortrows(x, keel::ArrayRef<keel::i32>(cols.data(), cols.size()), mr);
    if (outs.size() > 0u) outs[0] = keel::move(sorted);
    if (outs.size() > 1u) outs[1] = keel::move(idx);
}

Value issortedrows(const Value &x, keel::Allocator *mr)
{
    return issortedrows(x, keel::ArrayRef<Value>{}, mr);
}

Value issortedrows(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (x.isEmpty() || x.isScalar())
        return Value::logicalScalar(true, mr);
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("issortedrows: input must be 2-D");
    const keel::usize R = d.rows(), C = d.cols();
    if (R < 2u) return Value::logicalScalar(true, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> keys(scratch.allocator());
    if (!opts.empty() && !opts[0].isText() && !opts[0].isCell()) {
        const auto cv = opts[0].viewDouble(scratch);
        keys.reserve(cv.size());
        for (keel::f64 v : cv)
            keys.push_back(keel::as<keel::i32>(v));
    } else {
        keys.reserve(C);
        for (keel::usize c = 0u; c < C; ++c)
            keys.push_back(keel::as<keel::i32>(c + 1u));
    }
    bool forceDesc = false, hasDir = false;
    if (opts.size() >= 1u && opts.back().isText()) {
        const keel::String ds = opts.back().toString();
        if (ds.equals_ignore_ascii_case("descend")) { forceDesc = true; hasDir = true; }
        else if (ds.equals_ignore_ascii_case("ascend")) { forceDesc = false; hasDir = true; }
    }
    const keel::ArrayRef<keel::f64> dv = x.viewDouble(scratch);
    const keel::f64 *p = dv.data();
    auto getElem = [&](keel::usize row, keel::usize col) { return p[col * R + row]; };
    for (keel::usize i = 1u; i < R; ++i) {
        for (keel::usize ki = 0u; ki < keys.size(); ++ki) {
            const keel::i32 rawCol = keys[ki];
            if (rawCol == 0) continue;
            const bool desc = hasDir ? forceDesc : (rawCol < 0);
            const keel::usize c = keel::as<keel::usize>(rawCol < 0 ? -rawCol : rawCol) - 1u;
            if (c >= C)
                throw Error("issortedrows: column index out of range");
            const keel::f64 a = getElem(i - 1u, c);
            const keel::f64 b = getElem(i, c);
            if (keel::is_nan(a) || keel::is_nan(b))
                return Value::logicalScalar(false, mr);
            if (!desc) {
                if (a < b) break;
                if (a > b) return Value::logicalScalar(false, mr);
            } else {
                if (a > b) break;
                if (a < b) return Value::logicalScalar(false, mr);
            }
        }
    }
    return Value::logicalScalar(true, mr);
}

keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols,
                                   keel::ArrayRef<bool> desc, keel::Allocator *mr)
{
    return topkrowsImpl(x, k, cols, desc, "auto", true, mr);
}

keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols,
                                   keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod,
                                   keel::Allocator *mr)
{
    return topkrowsImpl(x, k, cols, desc, comparisonMethod, true, mr);
}

Value topkrowsValues(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols,
                     keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod,
                     keel::Allocator *mr)
{
    auto [vals, unusedIdx] = topkrowsImpl(x, k, cols, desc, comparisonMethod, false, mr);
    keel::unused(unusedIdx);
    return keel::move(vals);
}

void topkrows(const Value &x, const Value &k, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 kd = k.toScalar();
    if (!keel::is_finite(kd) || kd < 0.0 || kd != keel::floor(kd))
        throw Error("topkrows: k must be a non-negative integer",
                    0, 0, "topkrows", "", "numkit:topkrows:badK");

    auto toLower = [mr](keel::StringRef sv) {
        keel::String s = keel::String::from(sv, mr);
        s.to_ascii_lower_in_place();
        return s;
    };
    auto parseDirStr = [&](keel::StringRef raw) -> keel::u8 {
        const keel::String s = toLower(raw);
        if (s == "descend") return 1u;
        if (s == "ascend")  return 0u;
        throw Error("topkrows: direction must be 'ascend' or 'descend'",
                    0, 0, "topkrows", "", "numkit:topkrows:badDir");
    };

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> cols(scratch.allocator());
    keel::Array<bool> desc(scratch.allocator());
    keel::String compMethod = keel::String::from("auto", scratch.allocator());
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isText() && !opts[i].isCell()) {
        const keel::ArrayRef<keel::f64> cv = opts[i].viewDouble(scratch);
        cols.reserve(cv.size());
        for (keel::usize kk = 0u; kk < cv.size(); ++kk) {
            const keel::f64 v = cv[kk];
            if (v < 1.0 || v != keel::floor(v) || v > keel::as<keel::f64>(keel::Limits<keel::i32>::kMax))
                throw Error("topkrows: col must be a positive integer or vector of positive integers",
                            0, 0, "topkrows", "", "numkit:topkrows:badCol");
            cols.push_back(keel::as<keel::i32>(v));
        }
        ++i;
    }
    if (i < opts.size()) {
        if (opts[i].isCell()) {
            const auto &vec = opts[i].cellDataVec();
            desc.reserve(vec.size());
            for (const auto &el : vec)
                desc.push_back(parseDirStr(el.toString()) != 0u);
            ++i;
        } else if (opts[i].isString() && opts[i].numel() > 1u) {
            const keel::usize nStr = opts[i].numel();
            desc.reserve(nStr);
            for (keel::usize idx = 0u; idx < nStr; ++idx)
                desc.push_back(parseDirStr(opts[i].stringElemRef(idx)) != 0u);
            ++i;
        } else if (opts[i].isText()) {
            const keel::String s = toLower(opts[i].toString());
            if (s == "comparisonmethod") {
                if (i + 1u >= opts.size() || !opts[i + 1u].isText())
                    throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                                0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
                compMethod = toLower(opts[i + 1u].toString());
                if (compMethod != "auto" && compMethod != "real" && compMethod != "abs")
                    throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                                0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
                i += 2u;
            } else {
                desc.push_back(parseDirStr(s) != 0u);
                ++i;
            }
        }
    }
    while (i + 1u < opts.size() && opts[i].isText()) {
        const keel::String nm = toLower(opts[i].toString());
        if (nm == "comparisonmethod") {
            if (!opts[i + 1u].isText())
                throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                            0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
            compMethod = toLower(opts[i + 1u].toString());
            if (compMethod != "auto" && compMethod != "real" && compMethod != "abs")
                throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                            0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
            i += 2u;
            continue;
        }
        throw Error(keel::format("topkrows: unexpected argument '{}'", opts[i].toString()),
                    0, 0, "topkrows", "", "numkit:topkrows:badArg");
    }

    const keel::usize kReq = keel::as<keel::usize>(kd);
    if (outs.size() >= 2u) {
        auto [B, I] = topkrows(x, kReq, cols.as_ref(), desc.as_ref(), compMethod.as_ref(), mr);
        outs[0] = keel::move(B);
        outs[1] = keel::move(I);
    } else if (!outs.empty()) {
        outs[0] = topkrowsValues(x, kReq, cols.as_ref(), desc.as_ref(), compMethod.as_ref(), mr);
    }
}

} // namespace numkit
