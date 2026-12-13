// src/value_tensor_sort.cpp
//
// Pure L0 sort, sortValues, and issorted over numkit::Value
// using keel::radix_sort, keel::radix_sort_by_key, and keel::stable_sort.

#include <numkit/value/tensor_ops.hpp>
#include "value_tensor_internal.hpp"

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

template <typename C>
void sortComplexBno(const C *src, keel::usize B, keel::usize N, keel::usize O,
                    bool descend, NanPlace nanPlace, C *dstVal, keel::f64 *dstIdx1Based)
{
    if (N == 1u) {
        keel::copy_n(src, B * O, dstVal);
        if (dstIdx1Based) keel::fill(dstIdx1Based, dstIdx1Based + B * O, 1.0);
        return;
    }
    const bool nanFirst = (nanPlace == NanPlace::Auto) ? descend : (nanPlace == NanPlace::First);
    struct Entry { C val; keel::usize idx; };

    keel::ArenaTemp scratch = keel::get_scratch();
    auto buf = scratch.alloc_slice<Entry>(N);
    Entry *bPtr = buf.data();

    auto lessFn = [descend, nanFirst](const Entry &a, const Entry &b) noexcept {
        const bool an = tensor_detail::isNanComplex(a.val);
        const bool bn = tensor_detail::isNanComplex(b.val);
        if (an || bn) {
            if (an && bn) return false;
            return nanFirst ? an : bn;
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
        sortComplexBno(x.complexSingleData(), ext.B, ext.N, ext.O, descend, nanPlace,
                       r.complexSingleDataMut(), idx.doubleDataMut());
    } else {
        sortComplexBno(x.complexData(), ext.B, ext.N, ext.O, descend, nanPlace,
                       r.complexDataMut(), idx.doubleDataMut());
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
            const Value &el = x.cellAt(i);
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
        ? ((nd >= 4) ? Value::cellND(ndBuf, nd, mr)
           : (nd == 3) ? Value::cell3D(R, C, x.dims().pages(), mr)
                       : Value::cell(R, C, mr))
        : ((nd >= 4) ? Value::stringArrayND(ndBuf, nd, mr)
           : (nd == 3) ? Value::stringArray3D(R, C, x.dims().pages(), mr)
                       : Value::stringArray(R, C, mr));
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
    keel::f64 *dstIdx = idx.doubleDataMut();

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
                const keel::StringRef ref = isCell ? x.cellAt(lin).asStringRef()
                                                   : x.stringElemRef(lin);
                bPtr[k] = Entry{ref, k};
            }
            keel::stable_sort(bPtr, ext.N, lessFn, scratch.allocator());
            for (keel::usize k = 0u; k < ext.N; ++k) {
                const keel::usize lin = base + k * ext.B;
                if (isCell)
                    r.cellAt(lin) = x.cellAt(base + bPtr[k].idx * ext.B);
                else
                    r.stringElemSet(lin, bPtr[k].text);
                dstIdx[lin] = keel::index_0_to_1_f64(bPtr[k].idx);
            }
        }
    }
    return keel::make_tuple(keel::move(r), keel::move(idx));
}

enum class SortMode : keel::u8 { Ascend, Descend, Monotonic, StrictAscend, StrictDescend };

bool readSortMode(const Value &m, SortMode &out)
{
    out = SortMode::Ascend;
    if (m.isEmpty()) return true;
    if (!m.isText()) return false;
    auto s = m.toString();
    s.to_ascii_lower_in_place();
    if (s == "ascend")        { out = SortMode::Ascend;        return true; }
    if (s == "descend")       { out = SortMode::Descend;       return true; }
    if (s == "monotonic")     { out = SortMode::Monotonic;     return true; }
    if (s == "strictascend")  { out = SortMode::StrictAscend;  return true; }
    if (s == "strictdescend") { out = SortMode::StrictDescend; return true; }
    return false;
}

bool runSorted(const keel::f64 *first, keel::usize n, SortMode mode) noexcept
{
    if (n < 2u) return true;
    auto checkAsc = [&](bool strict) noexcept -> bool {
        keel::usize endNonNan = n;
        while (endNonNan > 0u && keel::is_nan(first[endNonNan - 1u]))
            --endNonNan;
        for (keel::usize i = 0u; i < endNonNan; ++i)
            if (keel::is_nan(first[i])) return false;
        if (strict && (n - endNonNan) > 1u) return false;
        for (keel::usize i = 1u; i < endNonNan; ++i)
            if (strict ? (first[i] <= first[i - 1u]) : (first[i] < first[i - 1u])) return false;
        return true;
    };
    auto checkDesc = [&](bool strict) noexcept -> bool {
        keel::usize startNonNan = 0u;
        while (startNonNan < n && keel::is_nan(first[startNonNan]))
            ++startNonNan;
        for (keel::usize i = startNonNan; i < n; ++i)
            if (keel::is_nan(first[i])) return false;
        if (strict && startNonNan > 1u) return false;
        for (keel::usize i = startNonNan + 1u; i < n; ++i)
            if (strict ? (first[i] >= first[i - 1u]) : (first[i] > first[i - 1u])) return false;
        return true;
    };
    switch (mode) {
    case SortMode::Ascend:        return checkAsc(false);
    case SortMode::StrictAscend:  return checkAsc(true);
    case SortMode::Descend:       return checkDesc(false);
    case SortMode::StrictDescend: return checkDesc(true);
    case SortMode::Monotonic:     return checkAsc(false) || checkDesc(false);
    }
    return true;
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
    case ValueType::DOUBLE:  sortValuesBno<keel::f64>(x.doubleData(),  ext.B, ext.N, ext.O, descend, nanOrd, r.doubleDataMut());  return r;
    case ValueType::SINGLE:  sortValuesBno<keel::f32>(x.singleData(),  ext.B, ext.N, ext.O, descend, nanOrd, r.singleDataMut());  return r;
    case ValueType::INT8:    sortValuesBno<keel::i8> (x.int8Data(),    ext.B, ext.N, ext.O, descend, nanOrd, r.int8DataMut());    return r;
    case ValueType::INT16:   sortValuesBno<keel::i16>(x.int16Data(),   ext.B, ext.N, ext.O, descend, nanOrd, r.int16DataMut());   return r;
    case ValueType::INT32:   sortValuesBno<keel::i32>(x.int32Data(),   ext.B, ext.N, ext.O, descend, nanOrd, r.int32DataMut());   return r;
    case ValueType::INT64:   sortValuesBno<keel::i64>(x.int64Data(),   ext.B, ext.N, ext.O, descend, nanOrd, r.int64DataMut());   return r;
    case ValueType::UINT8:   sortValuesBno<keel::u8> (x.uint8Data(),   ext.B, ext.N, ext.O, descend, nanOrd, r.uint8DataMut());   return r;
    case ValueType::UINT16:  sortValuesBno<keel::u16>(x.uint16Data(),  ext.B, ext.N, ext.O, descend, nanOrd, r.uint16DataMut());  return r;
    case ValueType::UINT32:  sortValuesBno<keel::u32>(x.uint32Data(),  ext.B, ext.N, ext.O, descend, nanOrd, r.uint32DataMut());  return r;
    case ValueType::UINT64:  sortValuesBno<keel::u64>(x.uint64Data(),  ext.B, ext.N, ext.O, descend, nanOrd, r.uint64DataMut());  return r;
    case ValueType::LOGICAL: sortValuesBno<keel::u8> (x.logicalData(), ext.B, ext.N, ext.O, descend, nanOrd, r.logicalDataMut()); return r;
    case ValueType::CHAR:
        sortValuesBno<CharStorage>(
            reinterpret_cast<const CharStorage *>(x.charData()),
            ext.B, ext.N, ext.O, descend, nanOrd,
            reinterpret_cast<CharStorage *>(r.charDataMut()));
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

    sortWithIndicesBnoF64(x.doubleData(), ext.B, ext.N, ext.O, descend, toRadixNanOrder(nanPlace),
                          r.doubleDataMut(), idx.doubleDataMut());
    return keel::make_tuple(keel::move(r), keel::move(idx));
}

void sort(const Value &x, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 dim = -1;
    bool descend = false;
    NanPlace nanPlace = NanPlace::Auto;
    auto lower = [](keel::StringRef sv) {
        keel::String s = keel::String::from(sv);
        s.to_ascii_lower_in_place();
        return s;
    };
    for (keel::usize i = 0u; i < opts.size(); ++i) {
        if (opts[i].isEmpty()) continue;
        if (opts[i].isText()) {
            const keel::String d = lower(opts[i].toString());
            if (d == "descend") descend = true;
            else if (d == "ascend") descend = false;
            else if (d == "missingplacement" && i + 1u < opts.size()) {
                const keel::String v = lower(opts[i + 1u].toString());
                nanPlace = (v == "first") ? NanPlace::First
                         : (v == "last")  ? NanPlace::Last
                                          : NanPlace::Auto;
                ++i;
            }
        } else {
            dim = argcheck::dimArg(opts[i], "sort");
        }
    }
    const ValueType vt = x.type();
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
        if (outs.size() > 0u) outs[0] = tensor_detail::narrowDoubleToType(sortedD, vt, mr);
        if (outs.size() > 1u) outs[1] = keel::move(idxD);
        return;
    }
    auto [sorted, idx] = sort(x, dim, descend, nanPlace, mr);
    if (outs.size() > 0u) outs[0] = keel::move(sorted);
    if (outs.size() > 1u) outs[1] = keel::move(idx);
}

Value issorted(const Value &x, const Value &mode, keel::Allocator *mr)
{
    SortMode m = SortMode::Ascend;
    if (!readSortMode(mode, m))
        throw Error("issorted: unrecognized sort mode");
    if (x.isEmpty() || x.isScalar())
        return Value::logicalScalar(true, mr);

    const auto &d = x.dims();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> dv = x.viewDouble(scratch);
    const keel::f64 *p = dv.data();
    if (d.ndim() <= 2 && (d.rows() == 1u || d.cols() == 1u))
        return Value::logicalScalar(runSorted(p, x.numel(), m), mr);

    const keel::usize r = d.rows();
    const keel::usize restCount = x.numel() / r;
    for (keel::usize k = 0u; k < restCount; ++k) {
        if (!runSorted(p + k * r, r, m))
            return Value::logicalScalar(false, mr);
    }
    return Value::logicalScalar(true, mr);
}

} // namespace numkit
