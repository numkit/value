// src/value_tensor_internal.hpp
//
// Private shared L0 tensor helpers for modules/value/src/value_tensor_*.cpp.
#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/dims.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit::tensor_detail {

struct BnoExtent {
    keel::usize B = 1u;
    keel::usize N = 1u;
    keel::usize O = 1u;
};

inline BnoExtent bnoExtentForDim(const Dims &d, keel::i32 dim) noexcept
{
    const keel::i32 nd = d.ndim();
    if (dim < 1 || dim > nd)
        return BnoExtent{d.numel(), 1u, 1u};
    const keel::i32 axis = dim - 1;
    keel::usize b = 1u;
    for (keel::i32 i = 0; i < axis; ++i) b *= d.dim(i);
    keel::usize o = 1u;
    for (keel::i32 i = axis + 1; i < nd; ++i) o *= d.dim(i);
    return BnoExtent{b, d.dim(axis), o};
}

inline bool isCellOrString(ValueType t) noexcept
{
    return t == ValueType::CELL || t == ValueType::STRING;
}

inline Value makeCellOrString(ValueType t, keel::usize rows, keel::usize cols,
                              keel::Allocator *mr)
{
    return (t == ValueType::STRING) ? strings::array(rows, cols, mr)
                                    : cells::create(rows, cols, mr);
}

inline void copyCellElem(Value &dst, keel::usize dstIdx, const Value &src, keel::usize srcIdx)
{
    if (src.type() == ValueType::STRING)
        strings::elemSet(dst, dstIdx, strings::elem(src, srcIdx));
    else
        cells::atMut(dst, dstIdx) = cells::at(src, srcIdx);
}

template <typename T>
inline void gatherRowsColMajor(const T *src, keel::usize srcRows, keel::usize cols,
                               const keel::usize *rowPerm, keel::usize outRows,
                               T *dst) noexcept
{
    for (keel::usize j = 0u; j < cols; ++j) {
        const T *sc = src + j * srcRows;
        T *dc = dst + j * outRows;
        for (keel::usize i = 0u; i < outRows; ++i)
            dc[i] = sc[rowPerm[i]];
    }
}

inline Value valueToDouble(const Value &x, keel::Allocator *mr)
{
    if (x.type() == ValueType::DOUBLE)
        return x;
    const keel::usize n = x.numel();
    if (n == 0u)
        return Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    if (x.isScalar() && x.type() != ValueType::OBJECT)
        return Value::scalar(x.toScalar(), mr);
    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    coerce::copyAsDouble(x, out.dataMut<keel::f64>());
    return out;
}

inline Value narrowDoubleToType(const Value &d, ValueType targetType, keel::Allocator *mr)
{
    if (d.isComplex()) {
        if (targetType == ValueType::SINGLE) {
            const keel::usize n = d.numel();
            if (n == 0u) return Value::forDims(d.dims(), ValueType::COMPLEX_SINGLE, mr);
            Value r = Value::forDimsUninit(d.dims(), ValueType::COMPLEX_SINGLE, mr);
            const keel::c64 *src = d.data<keel::c64>();
            keel::c32 *dst = r.dataMut<keel::c32>();
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = keel::c32(keel::as<keel::f32>(src[i].real()), keel::as<keel::f32>(src[i].imag()));
            return r;
        }
        return d;
    }
    if (d.type() == targetType || targetType == ValueType::DOUBLE)
        return d;
    const keel::usize n = d.numel();
    if (targetType == ValueType::SINGLE) {
        if (n == 0u) return Value::forDims(d.dims(), ValueType::SINGLE, mr);
        Value r = Value::forDimsUninit(d.dims(), ValueType::SINGLE, mr);
        coerce::copyAsSingle(d, keel::MutArrayRef<keel::f32>(r.dataMut<keel::f32>(), n));
        return r;
    }
    if (targetType != ValueType::LOGICAL && targetType != ValueType::CHAR
        && !isIntegerType(targetType))
        return d;
    if (n == 0u)
        return Value::forDims(d.dims(), targetType, mr);
    if (targetType == ValueType::LOGICAL) {
        if (d.isScalar())
            return Value::logicalScalar(d.toScalar() != 0.0, mr);
        Value r = Value::forDimsUninit(d.dims(), ValueType::LOGICAL, mr);
        coerce::copyAsLogicalBytes(d, keel::MutArrayRef<keel::u8>(r.logicalSpanMut().data(), n));
        return r;
    }
    if (targetType == ValueType::CHAR) {
        Value r = Value::forDimsUninit(d.dims(), ValueType::CHAR, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> dv = coerce::viewDouble(d, scratch);
        char *dst = r.dataMut<char>();
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f64 v = dv[i];
            if (!keel::is_finite(v) || v <= 0.0) dst[i] = '\0';
            else {
                const keel::f64 t = keel::trunc(v);
                dst[i] = keel::as<char>(t > 255.0 ? keel::u8{255} : keel::as<keel::u8>(t));
            }
        }
        return r;
    }
    return convertSaturateRound(d, targetType, mr);
}

template <typename T>
inline bool isNonzeroElemT(const T *p, keel::usize i) noexcept { return p[i] != T{0}; }

template <typename C>
inline bool isNonzeroComplex(const C *p, keel::usize i) noexcept
{
    using R = typename C::ValueType;
    return p[i].real() != R(0) || p[i].imag() != R(0);
}

template <typename Visit>
void forEachNonzero(const Value &x, Visit visit)
{
    const keel::usize n = x.numel();
    switch (x.type()) {
    case ValueType::LOGICAL: {
        const keel::u8 *p = x.logicalSpan().data();
        for (keel::usize i = 0u; i < n; ++i) if (p[i]) visit(i);
        break;
    }
    case ValueType::DOUBLE: {
        const keel::f64 *p = x.data<keel::f64>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::SINGLE: {
        const keel::f32 *p = x.data<keel::f32>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::COMPLEX: {
        const keel::c64 *p = x.data<keel::c64>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroComplex(p, i)) visit(i);
        break;
    }
    case ValueType::COMPLEX_SINGLE: {
        const keel::c32 *p = x.data<keel::c32>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroComplex(p, i)) visit(i);
        break;
    }
    case ValueType::INT8: {
        const keel::i8 *p = x.data<keel::i8>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::INT16: {
        const keel::i16 *p = x.data<keel::i16>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::INT32: {
        const keel::i32 *p = x.data<keel::i32>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::INT64: {
        const keel::i64 *p = x.data<keel::i64>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::UINT8: {
        const keel::u8 *p = x.data<keel::u8>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::UINT16: {
        const keel::u16 *p = x.data<keel::u16>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::UINT32: {
        const keel::u32 *p = x.data<keel::u32>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    case ValueType::UINT64: {
        const keel::u64 *p = x.data<keel::u64>();
        for (keel::usize i = 0u; i < n; ++i) if (isNonzeroElemT(p, i)) visit(i);
        break;
    }
    default:
        throw Error("nnz/nonzeros: unsupported element type",
                    0, 0, "nnz", "", "numkit:nnz:badType");
    }
}

template <typename C>
inline bool isNanComplex(const C &z) noexcept
{
    return keel::is_nan(z.real()) || keel::is_nan(z.imag());
}

template <typename C>
inline bool complexMagAngleLess(const C &a, const C &b) noexcept
{
    using R = typename C::ValueType;
    const R ma = a.real() * a.real() + a.imag() * a.imag();
    const R mb = b.real() * b.real() + b.imag() * b.imag();
    if (ma != mb) return ma < mb;
    return keel::atan2(a.imag(), a.real()) < keel::atan2(b.imag(), b.real());
}

template <typename C>
inline bool complexRealLess(const C &a, const C &b) noexcept
{
    if (a.real() != b.real()) return a.real() < b.real();
    return a.imag() < b.imag();
}

inline bool realAbsLess(keel::f64 a, keel::f64 b) noexcept
{
    const keel::f64 aa = keel::abs(a);
    const keel::f64 ab = keel::abs(b);
    if (aa != ab) return aa < ab;
    return a < b;
}

inline keel::i32 compareLexText(keel::StringRef a, keel::StringRef b) noexcept
{
    const keel::usize n = keel::min(a.size(), b.size());
    for (keel::usize i = 0u; i < n; ++i) {
        const keel::u8 ca = keel::as<keel::u8>(a[i]);
        const keel::u8 cb = keel::as<keel::u8>(b[i]);
        if (ca != cb) return (ca < cb) ? -1 : 1;
    }
    if (a.size() != b.size()) return (a.size() < b.size()) ? -1 : 1;
    return 0;
}

enum class SortCmp : keel::u8 { Auto = 0, Real = 1, Abs = 2 };

inline keel::String toAsciiLowerStr(keel::StringRef sv)
{
    keel::String s = keel::String::from(sv);
    s.to_ascii_lower_in_place();
    return s;
}

inline bool isSortNvKey(const Value &v)
{
    if (!v.isText() || (v.isString() && !v.isScalar())) return false;
    const keel::String s = toAsciiLowerStr(v.toString());
    return s == "missingplacement" || s == "comparisonmethod";
}

inline NanPlace parseNanPlacementVal(const Value &v, const char *fn)
{
    if (!v.isText() || (v.isString() && !v.isScalar()))
        throw Error(keel::format("{}: MissingPlacement must be 'auto', 'first', or 'last'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badMissingPlacement", fn));
    const keel::String s = toAsciiLowerStr(v.toString());
    if (s == "auto")  return NanPlace::Auto;
    if (s == "first") return NanPlace::First;
    if (s == "last")  return NanPlace::Last;
    throw Error(keel::format("{}: MissingPlacement must be 'auto', 'first', or 'last'", fn),
                0, 0, fn, "", keel::format("numkit:{}:badMissingPlacement", fn));
}

inline SortCmp parseCmpMethodVal(const Value &v, const char *fn)
{
    if (!v.isText() || (v.isString() && !v.isScalar()))
        throw Error(keel::format("{}: ComparisonMethod must be 'auto', 'real', or 'abs'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badCompMethod", fn));
    const keel::String s = toAsciiLowerStr(v.toString());
    if (s == "auto") return SortCmp::Auto;
    if (s == "real") return SortCmp::Real;
    if (s == "abs")  return SortCmp::Abs;
    throw Error(keel::format("{}: ComparisonMethod must be 'auto', 'real', or 'abs'", fn),
                0, 0, fn, "", keel::format("numkit:{}:badCompMethod", fn));
}

} // namespace numkit::tensor_detail
