// src/tensor_sort.cpp
//
// Pure L0 sort, sortValues, and issorted over numkit::Value
// using keel::radix_sort, keel::radix_sort_by_key, and keel::stable_sort.

#include <numkit/value/tensor_ops.hpp>
#include "tensor_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/radix_sort.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {

namespace {

using CharStorage = keel::Conditional<keel::IsSigned<char>, keel::i8, keel::u8>;

inline keel::RadixNanOrder toRadixNanOrder(NanPlace nanPlace) noexcept
{
    switch (nanPlace) {
    case NanPlace::First: return keel::RadixNanOrder::First;
    case NanPlace::Last:  return keel::RadixNanOrder::Last;
    case NanPlace::Auto:  return keel::RadixNanOrder::Auto;
    }
    return keel::RadixNanOrder::Auto;
}

template <typename T>
void sortValuesBno(const T *src, keel::usize B, keel::usize N, keel::usize O,
                   bool descend, keel::RadixNanOrder nanOrd, T *dst)
{
    if (B == 1u) {
        keel::copy_n(src, N * O, dst);
        for (keel::usize o = 0u; o < O; ++o)
            keel::radix_sort(dst + o * N, N, descend, nanOrd);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    auto slice = scratch.alloc_slice<T>(N);
    T *buf = slice.data();
    for (keel::usize o = 0u; o < O; ++o) {
        const keel::usize oBase = o * N * B;
        for (keel::usize b = 0u; b < B; ++b) {
            const keel::usize base = oBase + b;
            for (keel::usize k = 0u; k < N; ++k) buf[k] = src[base + k * B];
            keel::radix_sort(buf, N, descend, nanOrd);
            for (keel::usize k = 0u; k < N; ++k) dst[base + k * B] = buf[k];
        }
    }
}

void sortWithIndicesBnoF64(const keel::f64 *src, keel::usize B, keel::usize N, keel::usize O,
                           bool descend, keel::RadixNanOrder nanOrd,
                           keel::f64 *dstVal, keel::f64 *dstIdx1Based)
{
    keel::ArenaTemp scratch = keel::get_scratch();
    auto valBuf = scratch.alloc_slice<keel::f64>(N);
    auto perm = scratch.alloc_slice<keel::usize>(N);
    keel::f64 *vb = valBuf.data();
    keel::usize *ps = perm.data();

    for (keel::usize o = 0u; o < O; ++o) {
        const keel::usize oBase = o * N * B;
        for (keel::usize b = 0u; b < B; ++b) {
            const keel::usize base = oBase + b;
            if (B == 1u) {
                keel::f64 *colDst = dstVal + base;
                keel::copy_n(src + base, N, colDst);
                for (keel::usize k = 0u; k < N; ++k) ps[k] = k;
                keel::radix_sort_by_key(colDst, ps, N, descend, nanOrd);
                for (keel::usize k = 0u; k < N; ++k)
                    dstIdx1Based[base + k] = keel::index_0_to_1_f64(ps[k]);
            } else {
                for (keel::usize k = 0u; k < N; ++k) {
                    vb[k] = src[base + k * B];
                    ps[k] = k;
                }
                keel::radix_sort_by_key(vb, ps, N, descend, nanOrd);
                for (keel::usize k = 0u; k < N; ++k) {
                    const keel::usize lin = base + k * B;
                    dstVal[lin] = vb[k];
                    dstIdx1Based[lin] = keel::index_0_to_1_f64(ps[k]);
                }
            }
        }
    }
}

using SortCmp = tensor_detail::SortCmp;
inline NanPlace parseNanPlacementVal(const Value &v, keel::StringRef fn) { return tensor_detail::parseNanPlacementVal(v, fn); }
inline SortCmp parseCmpMethodVal(const Value &v, keel::StringRef fn) { return tensor_detail::parseCmpMethodVal(v, fn); }

template <typename C>
void sortComplexBno(const C *src, keel::usize B, keel::usize N, keel::usize O,
                    bool descend, NanPlace nanPlace, SortCmp cmpMethod,
                    C *dstVal, keel::f64 *dstIdx1Based)
{
    if (N == 1u) {
        keel::copy_n(src, B * O, dstVal);
        if (dstIdx1Based) keel::fill(dstIdx1Based, dstIdx1Based + B * O, 1.0);
        return;
    }
    const bool nanFirst = (nanPlace == NanPlace::Auto) ? descend : (nanPlace == NanPlace::First);
    const bool useReal = (cmpMethod == SortCmp::Real);
    struct Entry { C val; keel::usize idx; };

    keel::ArenaTemp scratch = keel::get_scratch();
    auto buf = scratch.alloc_slice<Entry>(N);
    Entry *bPtr = buf.data();

    auto lessFn = [descend, nanFirst, useReal](const Entry &a, const Entry &b) noexcept {
        const bool an = tensor_detail::isNanComplex(a.val);
        const bool bn = tensor_detail::isNanComplex(b.val);
        if (an || bn) {
            if (an && bn) return false;
            return nanFirst ? an : bn;
        }
        if (useReal) {
            return descend ? tensor_detail::complexRealLess(b.val, a.val)
                           : tensor_detail::complexRealLess(a.val, b.val);
        }
        return descend ? tensor_detail::complexMagAngleLess(b.val, a.val)
                       : tensor_detail::complexMagAngleLess(a.val, b.val);
    };

    for (keel::usize o = 0u; o < O; ++o) {
        const keel::usize oBase = o * N * B;
        for (keel::usize b = 0u; b < B; ++b) {
            const keel::usize base = oBase + b;
            for (keel::usize k = 0u; k < N; ++k)
                bPtr[k] = Entry{src[base + k * B], k};
            keel::stable_sort(bPtr, N, lessFn, scratch.allocator());
            for (keel::usize k = 0u; k < N; ++k) {
                const keel::usize lin = base + k * B;
                dstVal[lin] = bPtr[k].val;
                if (dstIdx1Based) dstIdx1Based[lin] = keel::index_0_to_1_f64(bPtr[k].idx);
            }
        }
    }
}

void sortAbsRealBno(const Value &x, keel::i32 dim, bool descend, NanPlace nanPlace,
                    Value &outVal, Value *outIdx, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const keel::i32 sortDim1 = (dim >= 1) ? keel::min(dim, 3) : ((R > 1u) ? 1 : (C > 1u) ? 2 : 3);
    const auto ext = (sortDim1 <= x.dims().ndim())
        ? tensor_detail::bnoExtentForDim(x.dims(), sortDim1)
        : tensor_detail::BnoExtent{x.numel(), 1u, 1u};

    const ValueType vt = x.type();
    outVal = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, vt, mr)
                             : Value::matrixUninit(R, C, vt, mr);
    if (outIdx) {
        *outIdx = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                                  : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    }
    if (x.numel() == 0u) return;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::f64 *src = xv.data();
    const bool nanFirst = (nanPlace == NanPlace::Auto) ? descend : (nanPlace == NanPlace::First);

    struct Entry { keel::f64 v; keel::usize idx; };
    auto buf = scratch.alloc_slice<Entry>(ext.N);
    Entry *bPtr = buf.data();
    auto permOut = scratch.alloc_slice<keel::usize>(x.numel());
    for (keel::usize o = 0u; o < ext.O; ++o) {
        const keel::usize oBase = o * ext.N * ext.B;
        for (keel::usize b = 0u; b < ext.B; ++b) {
            const keel::usize base = oBase + b;
            for (keel::usize k = 0u; k < ext.N; ++k)
                bPtr[k] = Entry{src[base + k * ext.B], k};
            keel::stable_sort(bPtr, ext.N,
                [descend, nanFirst](const Entry &a, const Entry &b) noexcept {
                    const bool an = keel::is_nan(a.v), bn = keel::is_nan(b.v);
                    if (an || bn) {
                        if (an && bn) return false;
                        return nanFirst ? an : bn;
                    }
                    return descend ? tensor_detail::realAbsLess(b.v, a.v)
                                   : tensor_detail::realAbsLess(a.v, b.v);
                },
                scratch.allocator());
            keel::f64 *idxPtr = outIdx ? outIdx->dataMut<keel::f64>() : nullptr;
            for (keel::usize k = 0u; k < ext.N; ++k) {
                const keel::usize dstLin = base + k * ext.B;
                permOut[dstLin] = base + bPtr[k].idx * ext.B;
                if (idxPtr) idxPtr[dstLin] = keel::index_0_to_1_f64(bPtr[k].idx);
            }
        }
    }

    auto copyByPerm = [&](auto tag) {
        using T = decltype(tag);
        const T *sp = x.data<T>();
        T *dp = outVal.dataMut<T>();
        for (keel::usize i = 0u; i < x.numel(); ++i) dp[i] = sp[permOut[i]];
    };
    switch (vt) {
    case ValueType::DOUBLE:  copyByPerm(keel::f64{}); break;
    case ValueType::SINGLE:  copyByPerm(keel::f32{}); break;
    case ValueType::INT8:    copyByPerm(keel::i8{});  break;
    case ValueType::INT16:   copyByPerm(keel::i16{}); break;
    case ValueType::INT32:   copyByPerm(keel::i32{}); break;
    case ValueType::INT64:   copyByPerm(keel::i64{}); break;
    case ValueType::UINT8:   copyByPerm(keel::u8{});  break;
    case ValueType::UINT16:  copyByPerm(keel::u16{}); break;
    case ValueType::UINT32:  copyByPerm(keel::u32{}); break;
    case ValueType::UINT64:  copyByPerm(keel::u64{}); break;
    case ValueType::LOGICAL: {
        const keel::u8 *sp = x.logicalSpan().data();
        keel::u8 *dp = outVal.logicalSpanMut().data();
        for (keel::usize i = 0u; i < x.numel(); ++i) dp[i] = sp[permOut[i]];
        break;
    }
    case ValueType::CHAR: {
        const keel::ArrayRef<char> sp = x.span<char>();
        char *dp = outVal.dataMut<char>();
        for (keel::usize i = 0u; i < x.numel(); ++i) dp[i] = sp[permOut[i]];
        break;
    }
    default: {
        keel::f64 *dp = outVal.dataMut<keel::f64>();
        for (keel::usize i = 0u; i < x.numel(); ++i) dp[i] = src[permOut[i]];
        break;
    }
    }
}

keel::Tuple<Value, Value>
sortComplex(const Value &x, keel::i32 dim, bool descend, NanPlace nanPlace, keel::Allocator *mr)
{
    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const keel::i32 sortDim1 = (dim >= 1) ? keel::min(dim, 3) : ((R > 1u) ? 1 : (C > 1u) ? 2 : 3);
    const auto ext = (sortDim1 <= x.dims().ndim())
        ? tensor_detail::bnoExtentForDim(x.dims(), sortDim1)
        : tensor_detail::BnoExtent{x.numel(), 1u, 1u};

    auto r = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, x.type(), mr)
                             : Value::matrixUninit(R, C, x.type(), mr);
    auto idx = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                               : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        sortComplexBno(x.data<keel::c32>(), ext.B, ext.N, ext.O, descend, nanPlace, SortCmp::Auto,
                       r.dataMut<keel::c32>(), idx.dataMut<keel::f64>());
    } else {
        sortComplexBno(x.data<keel::c64>(), ext.B, ext.N, ext.O, descend, nanPlace, SortCmp::Auto,
                       r.dataMut<keel::c64>(), idx.dataMut<keel::f64>());
    }
    return keel::make_tuple(keel::move(r), keel::move(idx));
}

keel::i32 cmpLex(keel::StringRef a, keel::StringRef b) noexcept
{
    const keel::usize n = keel::min(a.size(), b.size());
    for (keel::usize i = 0u; i < n; ++i) {
        const keel::u8 ca = keel::as<keel::u8>(a[i]);
        const keel::u8 cb = keel::as<keel::u8>(b[i]);
        if (ca != cb)
            return (ca < cb) ? -1 : 1;
    }
    if (a.size() != b.size())
        return (a.size() < b.size()) ? -1 : 1;
    return 0;
}

keel::Tuple<Value, Value>
sortTextArray(const Value &x, keel::i32 dim, bool descend, keel::Allocator *mr)
{
    const bool isCell = x.isCell();
    if (isCell) {
        for (keel::usize i = 0u; i < x.numel(); ++i) {
            const Value &el = cells::at(x, i);
            const bool validRowChar = el.isChar() && !el.dims().is3D()
                                      && (el.dims().rows() == 1u || el.isEmpty());
            if (!validRowChar)
                throw Error("sort: cell array elements must all be character vectors");
        }
    }

    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::i32 sortDim1 = (dim >= 1) ? dim : ((R > 1u) ? 1 : (C > 1u) ? 2 : 3);
    const auto ext = (sortDim1 <= x.dims().ndim())
        ? tensor_detail::bnoExtentForDim(x.dims(), sortDim1)
        : tensor_detail::BnoExtent{x.numel(), 1u, 1u};

    const keel::i32 nd = x.dims().ndim();
    keel::usize ndBuf[Dims::kMaxRank]{};
    if (nd >= 4) {
        for (keel::i32 k = 0; k < nd; ++k) ndBuf[k] = x.dims().dim(k);
    }
    Value r = isCell
        ? ((nd >= 4) ? cells::createND(ndBuf, nd, mr)
           : (nd == 3) ? cells::create3D(R, C, x.dims().pages(), mr)
                       : cells::create(R, C, mr))
        : ((nd >= 4) ? strings::arrayND(ndBuf, nd, mr)
           : (nd == 3) ? strings::array3D(R, C, x.dims().pages(), mr)
                       : strings::array(R, C, mr));
    Value idx = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    if (x.numel() == 0u)
        return keel::make_tuple(keel::move(r), keel::move(idx));

    struct Entry {
        keel::StringRef text;
        keel::usize idx;
    };
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto buf = scratch.alloc_slice<Entry>(ext.N);
    Entry *bPtr = buf.data();
    keel::f64 *dstIdx = idx.dataMut<keel::f64>();

    auto lessFn = [descend](const Entry &a, const Entry &b) noexcept -> bool {
        const keel::i32 c = cmpLex(a.text, b.text);
        return descend ? (c > 0) : (c < 0);
    };

    for (keel::usize o = 0u; o < ext.O; ++o) {
        const keel::usize oBase = o * ext.N * ext.B;
        for (keel::usize b = 0u; b < ext.B; ++b) {
            const keel::usize base = oBase + b;
            for (keel::usize k = 0u; k < ext.N; ++k) {
                const keel::usize lin = base + k * ext.B;
                const keel::StringRef ref = isCell ? cells::at(x, lin).asStringRef()
                                                   : strings::elemRef(x, lin);
                bPtr[k] = Entry{ref, k};
            }
            keel::stable_sort(bPtr, ext.N, lessFn, scratch.allocator());
            for (keel::usize k = 0u; k < ext.N; ++k) {
                const keel::usize lin = base + k * ext.B;
                if (isCell)
                    cells::atMut(r, lin) = cells::at(x, base + bPtr[k].idx * ext.B);
                else
                    strings::elemSet(r, lin, bPtr[k].text);
                dstIdx[lin] = keel::index_0_to_1_f64(bPtr[k].idx);
            }
        }
    }
    return keel::make_tuple(keel::move(r), keel::move(idx));
}

} // namespace

Value sortValues(const Value &x, keel::i32 dim, bool descend, NanPlace nanPlace, keel::Allocator *mr)
{
    if (x.isCell() || x.isString()) {
        auto [sortedT, idxUnused] = sortTextArray(x, dim, descend, mr);
        keel::unused(idxUnused);
        return sortedT;
    }
    if (x.isScalar()) return x;
    if (x.isComplex()) {
        auto [sortedC, idxUnused] = sortComplex(x, dim, descend, nanPlace, mr);
        keel::unused(idxUnused);
        return sortedC;
    }

    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const keel::i32 sortDim1 = (dim >= 1) ? keel::min(dim, 3) : ((R > 1u) ? 1 : (C > 1u) ? 2 : 3);
    const auto ext = (sortDim1 <= x.dims().ndim())
        ? tensor_detail::bnoExtentForDim(x.dims(), sortDim1)
        : tensor_detail::BnoExtent{x.numel(), 1u, 1u};

    const ValueType vt = x.type();
    auto r = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, vt, mr)
                             : Value::matrixUninit(R, C, vt, mr);
    if (x.numel() == 0u) return r;
    if (ext.N <= 1u) {
        keel::mem_copy(r.rawDataMut(), x.rawData(), x.numel() * elementSize(vt));
        return r;
    }

    const auto nanOrd = toRadixNanOrder(nanPlace);
    switch (vt) {
    case ValueType::DOUBLE:  sortValuesBno<keel::f64>(x.data<keel::f64>(),  ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::f64>());  return r;
    case ValueType::SINGLE:  sortValuesBno<keel::f32>(x.data<keel::f32>(),  ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::f32>());  return r;
    case ValueType::INT8:    sortValuesBno<keel::i8> (x.data<keel::i8>(),    ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::i8>());    return r;
    case ValueType::INT16:   sortValuesBno<keel::i16>(x.data<keel::i16>(),   ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::i16>());   return r;
    case ValueType::INT32:   sortValuesBno<keel::i32>(x.data<keel::i32>(),   ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::i32>());   return r;
    case ValueType::INT64:   sortValuesBno<keel::i64>(x.data<keel::i64>(),   ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::i64>());   return r;
    case ValueType::UINT8:   sortValuesBno<keel::u8> (x.data<keel::u8>(),   ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::u8>());   return r;
    case ValueType::UINT16:  sortValuesBno<keel::u16>(x.data<keel::u16>(),  ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::u16>());  return r;
    case ValueType::UINT32:  sortValuesBno<keel::u32>(x.data<keel::u32>(),  ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::u32>());  return r;
    case ValueType::UINT64:  sortValuesBno<keel::u64>(x.data<keel::u64>(),  ext.B, ext.N, ext.O, descend, nanOrd, r.dataMut<keel::u64>());  return r;
    case ValueType::LOGICAL: sortValuesBno<keel::u8> (x.logicalSpan().data(), ext.B, ext.N, ext.O, descend, nanOrd, r.logicalSpanMut().data()); return r;
    case ValueType::CHAR:
        sortValuesBno<CharStorage>(
            reinterpret_cast<const CharStorage *>(x.data<char>()),
            ext.B, ext.N, ext.O, descend, nanOrd,
            reinterpret_cast<CharStorage *>(r.dataMut<char>()));
        return r;
    default: {
        auto [s, idxUnused] = sort(x, dim, descend, nanPlace, mr);
        keel::unused(idxUnused);
        return s;
    }
    }
}

keel::Tuple<Value, Value> sort(const Value &x, keel::i32 dim, bool descend,
                               NanPlace nanPlace, keel::Allocator *mr)
{
    if (x.isCell() || x.isString())
        return sortTextArray(x, dim, descend, mr);
    if (x.isScalar())
        return keel::make_tuple(x, Value::scalar(1.0, mr));
    if (x.isComplex())
        return sortComplex(x, dim, descend, nanPlace, mr);

    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
    const keel::i32 sortDim1 = (dim >= 1) ? keel::min(dim, 3) : ((R > 1u) ? 1 : (C > 1u) ? 2 : 3);
    const auto ext = (sortDim1 <= x.dims().ndim())
        ? tensor_detail::bnoExtentForDim(x.dims(), sortDim1)
        : tensor_detail::BnoExtent{x.numel(), 1u, 1u};

    auto r = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                             : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    auto idx = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                               : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
    if (x.numel() == 0u)
        return keel::make_tuple(keel::move(r), keel::move(idx));

    sortWithIndicesBnoF64(x.data<keel::f64>(), ext.B, ext.N, ext.O, descend, toRadixNanOrder(nanPlace),
                          r.dataMut<keel::f64>(), idx.dataMut<keel::f64>());
    return keel::make_tuple(keel::move(r), keel::move(idx));
}

void sort(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 dim = -1;
    bool descend = false;
    NanPlace nanPlace = NanPlace::Auto;
    SortCmp cmpMethod = SortCmp::Auto;
    auto lower = [](keel::StringRef sv) {
        keel::String s = keel::String::from(sv);
        s.to_ascii_lower_in_place();
        return s;
    };
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isText()) {
        if (!opts[i].isEmpty()) dim = argcheck::dimArg(opts[i], "sort");
        ++i;
    }
    if (i < opts.size() && opts[i].isText()) {
        if (opts[i].isString() && !opts[i].isScalar())
            throw Error("sort: direction must be 'ascend' or 'descend'",
                        0, 0, "sort", "", "numkit:sort:badDirection");
        const keel::String d = lower(opts[i].toString());
        if (d == "ascend") {
            descend = false;
            ++i;
        } else if (d == "descend") {
            descend = true;
            ++i;
        } else if (d != "missingplacement" && d != "comparisonmethod") {
            throw Error("sort: direction must be 'ascend' or 'descend'",
                        0, 0, "sort", "", "numkit:sort:badDirection");
        }
    }
    while (i < opts.size()) {
        if (!opts[i].isText() || (opts[i].isString() && !opts[i].isScalar()))
            throw Error("sort: invalid name-value argument",
                        0, 0, "sort", "", "numkit:sort:badArg");
        const keel::String k = lower(opts[i].toString());
        if (i + 1u >= opts.size())
            throw Error(keel::format("sort: missing value for parameter '{}'", opts[i].toString()),
                        0, 0, "sort", "", "numkit:sort:unmatchedPVPair");
        if (k == "missingplacement") {
            nanPlace = parseNanPlacementVal(opts[i + 1u], "sort");
        } else if (k == "comparisonmethod") {
            cmpMethod = parseCmpMethodVal(opts[i + 1u], "sort");
        } else {
            throw Error(keel::format("sort: unknown option '{}'", opts[i].toString()),
                        0, 0, "sort", "", "numkit:sort:badOption");
        }
        i = i + 2u;
    }

    const ValueType vt = x.type();
    if (x.isComplex()) {
        if (cmpMethod == SortCmp::Real) {
            const keel::usize R = x.dims().rows(), C = x.dims().cols();
            const keel::usize P = x.dims().is3D() ? x.dims().pages() : 1u;
            const keel::i32 sortDim1 = (dim >= 1) ? keel::min(dim, 3) : ((R > 1u) ? 1 : (C > 1u) ? 2 : 3);
            const auto ext = (sortDim1 <= x.dims().ndim())
                ? tensor_detail::bnoExtentForDim(x.dims(), sortDim1)
                : tensor_detail::BnoExtent{x.numel(), 1u, 1u};
            auto r = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, vt, mr)
                                     : Value::matrixUninit(R, C, vt, mr);
            Value idxVal;
            keel::f64 *idxPtr = nullptr;
            if (outs.size() > 1u) {
                idxVal = x.dims().is3D() ? Value::matrix3dUninit(R, C, P, ValueType::DOUBLE, mr)
                                         : Value::matrixUninit(R, C, ValueType::DOUBLE, mr);
                idxPtr = idxVal.dataMut<keel::f64>();
            }
            if (vt == ValueType::COMPLEX_SINGLE) {
                sortComplexBno(x.data<keel::c32>(), ext.B, ext.N, ext.O, descend, nanPlace,
                               cmpMethod, r.dataMut<keel::c32>(), idxPtr);
            } else {
                sortComplexBno(x.data<keel::c64>(), ext.B, ext.N, ext.O, descend, nanPlace,
                               cmpMethod, r.dataMut<keel::c64>(), idxPtr);
            }
            if (outs.size() > 0u) outs[0] = keel::move(r);
            if (outs.size() > 1u) outs[1] = keel::move(idxVal);
            return;
        }
        auto [sortedC, idxC] = sortComplex(x, dim, descend, nanPlace, mr);
        if (outs.size() > 0u) outs[0] = keel::move(sortedC);
        if (outs.size() > 1u) outs[1] = keel::move(idxC);
        return;
    }

    if (cmpMethod == SortCmp::Abs && !x.isCell() && !x.isString()) {
        Value sortedA, idxA;
        sortAbsRealBno(x, dim, descend, nanPlace, sortedA, (outs.size() > 1u) ? &idxA : nullptr, mr);
        if (outs.size() > 0u) outs[0] = keel::move(sortedA);
        if (outs.size() > 1u) outs[1] = keel::move(idxA);
        return;
    }

    if (outs.size() <= 1u) {
        if (vt == ValueType::DOUBLE || vt == ValueType::SINGLE ||
            isIntegerType(vt) || vt == ValueType::LOGICAL ||
            vt == ValueType::CHAR || vt == ValueType::COMPLEX || vt == ValueType::COMPLEX_SINGLE) {
            if (!outs.empty())
                outs[0] = sortValues(x, dim, descend, nanPlace, mr);
            return;
        }
    }
    if (isIntegerType(vt) || vt == ValueType::LOGICAL || vt == ValueType::CHAR) {
        Value xd = tensor_detail::valueToDouble(x, mr);
        auto [sortedD, idxD] = sort(xd, dim, descend, nanPlace, mr);
        if (outs.size() > 0u) outs[0] = coerce::narrowDoubleToType(sortedD, vt, mr);
        if (outs.size() > 1u) outs[1] = keel::move(idxD);
        return;
    }
    auto [sorted, idx] = sort(x, dim, descend, nanPlace, mr);
    if (outs.size() > 0u) outs[0] = keel::move(sorted);
    if (outs.size() > 1u) outs[1] = keel::move(idx);
}

} // namespace numkit
