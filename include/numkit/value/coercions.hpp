#pragma once
// include/numkit/value/coercions.hpp
//
// Canonical N-D (1D..32D), SIMD-accelerated, uninitialized-allocation numeric
// and complex coercions over `numkit::Value` powered by `keel::vmath`.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::coerce {

[[nodiscard]] inline keel::c64 toComplex(const Value &v) { return v.toComplexScalar(); }

[[nodiscard]] inline keel::c32 toComplexSingle(const Value &v)
{
    if (v.type() == ValueType::COMPLEX_SINGLE && v.isScalar())
        return v.data<keel::c32>()[0];
    const keel::c64 c = v.toComplexScalar();
    return keel::c32(keel::as<keel::f32>(c.real()), keel::as<keel::f32>(c.imag()));
}

void copyAsDouble(const Value &v, keel::f64 *dst);
inline void copyAsDouble(const Value &v, keel::MutArrayRef<keel::f64> dst) { copyAsDouble(v, dst.data()); }
void copyAsSingle(const Value &v, keel::MutArrayRef<keel::f32> dst);
void copyAsComplex(const Value &v, keel::c64 *dst);
inline void copyAsComplex(const Value &v, keel::MutArrayRef<keel::c64> dst) { copyAsComplex(v, dst.data()); }
void copyAsComplexSingle(const Value &v, keel::c32 *dst);
inline void copyAsComplexSingle(const Value &v, keel::MutArrayRef<keel::c32> dst) { copyAsComplexSingle(v, dst.data()); }
void copyAsLogicalBytes(const Value &v, keel::MutArrayRef<keel::u8> dst);
void copyAsInt32(const Value &v, keel::MutArrayRef<keel::i32> dst);

[[nodiscard]] bool tryCopyIndices1BasedTo0Based(const Value &v,
                                               keel::MutArrayRef<keel::usize> dst,
                                               keel::usize max1Based);
[[nodiscard]] bool tryCopyIndices0Based(const Value &v,
                                        keel::MutArrayRef<keel::usize> dst,
                                        keel::usize maxExclusive);
[[nodiscard]] bool tryCopyBits01(const Value &v, keel::MutArrayRef<keel::u8> dst);
[[nodiscard]] bool tryCopyPositiveU64(const Value &v, keel::MutArrayRef<keel::u64> dst);

[[nodiscard]] keel::ArrayRef<keel::f64> viewDouble(const Value &v, keel::ArenaTemp &scratch);
[[nodiscard]] keel::ArrayRef<keel::f32> viewSingle(const Value &v, keel::ArenaTemp &scratch);
[[nodiscard]] keel::ArrayRef<keel::c64> viewComplex(const Value &v, keel::ArenaTemp &scratch);
[[nodiscard]] keel::ArrayRef<keel::c32> viewComplexSingle(const Value &v, keel::ArenaTemp &scratch);
[[nodiscard]] keel::ArrayRef<keel::u8>  viewLogicalBytes(const Value &v, keel::ArenaTemp &scratch);
[[nodiscard]] keel::ArrayRef<keel::i32> viewInt32(const Value &v, keel::ArenaTemp &scratch);

[[nodiscard]] keel::Array<keel::f64> toDoubleArray(const Value &v, keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::Array<keel::f32> toSingleArray(const Value &v, keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::Array<keel::c64> toComplexArray(const Value &v, keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::Array<keel::u8>  toLogicalArray(const Value &v, keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::Array<keel::i32> toInt32Array(const Value &v, keel::Allocator *alloc = nullptr);

[[nodiscard]] inline keel::MatRef<keel::f64> viewMatDouble(const Value &v, keel::ArenaTemp &scratch)
{
    return keel::MatRef<keel::f64>(viewDouble(v, scratch), v.dims().rows(), v.dims().cols());
}

[[nodiscard]] inline keel::MatRef<keel::c64> viewMatComplex(const Value &v, keel::ArenaTemp &scratch)
{
    return keel::MatRef<keel::c64>(viewComplex(v, scratch), v.dims().rows(), v.dims().cols());
}

/// Demote COMPLEX to DOUBLE (or COMPLEX_SINGLE to SINGLE) when all imaginary parts are zero.
[[nodiscard]] inline Value narrowComplex(const Value &v, keel::Allocator *mr = nullptr)
{
    if (v.isRankedMatrix())
        return v;
    if (v.type() == ValueType::COMPLEX_SINGLE) {
        const keel::usize n = v.numel();
        if (n == 0u)
            return Value::forDims(v.dims(), ValueType::SINGLE, mr);
        const keel::c32 *cs = v.data<keel::c32>();
        if (!keel::vmath::all_imag_zero(cs, n))
            return v;
        if (v.isScalar())
            return Value::singleScalar(cs[0].real(), mr);
        Value out = Value::forDimsUninit(v.dims(), ValueType::SINGLE, mr);
        keel::vmath::real(cs, out.dataMut<keel::f32>(), n);
        return out;
    }
    if (v.type() != ValueType::COMPLEX)
        return v;
    const keel::usize n = v.numel();
    if (n == 0u)
        return Value::forDims(v.dims(), ValueType::DOUBLE, mr);
    const keel::c64 *cd = v.data<keel::c64>();
    if (!keel::vmath::all_imag_zero(cd, n))
        return v;
    if (v.isScalar())
        return Value::scalar(cd[0].real(), mr);
    Value out = Value::forDimsUninit(v.dims(), ValueType::DOUBLE, mr);
    keel::vmath::real(cd, out.dataMut<keel::f64>(), n);
    return out;
}

/// Coerce any numeric/logical/char Value to a contiguous DOUBLE Value (O(1) pass-through if already DOUBLE).
[[nodiscard]] inline Value toDoubleValue(const Value &x, keel::Allocator *mr = nullptr)
{
    if (x.type() == ValueType::DOUBLE)
        return x;
    const keel::usize n = x.numel();
    if (n == 0u)
        return Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    if (x.isScalar() && x.type() != ValueType::OBJECT)
        return Value::scalar(x.toScalar(), mr);
    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    switch (x.type()) {
    case ValueType::SINGLE:         keel::vmath::convert<keel::f32, keel::f64>(x.data<keel::f32>(),  dst, n); break;
    case ValueType::INT8:           keel::vmath::convert<keel::i8,  keel::f64>(x.data<keel::i8>(),   dst, n); break;
    case ValueType::INT16:          keel::vmath::convert<keel::i16, keel::f64>(x.data<keel::i16>(),  dst, n); break;
    case ValueType::INT32:          keel::vmath::convert<keel::i32, keel::f64>(x.data<keel::i32>(),  dst, n); break;
    case ValueType::INT64:          keel::vmath::convert<keel::i64, keel::f64>(x.data<keel::i64>(),  dst, n); break;
    case ValueType::UINT8:          keel::vmath::convert<keel::u8,  keel::f64>(x.data<keel::u8>(),   dst, n); break;
    case ValueType::UINT16:         keel::vmath::convert<keel::u16, keel::f64>(x.data<keel::u16>(),  dst, n); break;
    case ValueType::UINT32:         keel::vmath::convert<keel::u32, keel::f64>(x.data<keel::u32>(),  dst, n); break;
    case ValueType::UINT64:         keel::vmath::convert<keel::u64, keel::f64>(x.data<keel::u64>(),  dst, n); break;
    case ValueType::LOGICAL:        keel::vmath::logical_to_float<keel::f64>(x.logicalSpan().data(), dst, n); break;
    case ValueType::COMPLEX:        keel::vmath::real(x.data<keel::c64>(), dst, n); break;
    case ValueType::COMPLEX_SINGLE: {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto re32 = scratch.alloc_slice<keel::f32>(n);
        keel::vmath::real(x.data<keel::c32>(), re32.data(), n);
        keel::vmath::convert<keel::f32, keel::f64>(re32.data(), dst, n);
        break;
    }
    default:                        copyAsDouble(x, dst); break;
    }
    return out;
}

/// Widen a SINGLE / COMPLEX_SINGLE Value to DOUBLE / COMPLEX (1D..32D shape-preserving).
[[nodiscard]] inline Value widenSingleToDouble(const Value &v, keel::Allocator *mr = nullptr)
{
    if (v.type() == ValueType::COMPLEX_SINGLE) {
        const keel::usize n = v.numel();
        if (n == 0u)
            return Value::forDims(v.dims(), ValueType::COMPLEX, mr);
        Value out = Value::forDimsUninit(v.dims(), ValueType::COMPLEX, mr);
        keel::vmath::widen_c32_to_c64(v.data<keel::c32>(), out.dataMut<keel::c64>(), n);
        return out;
    }
    if (v.type() != ValueType::SINGLE)
        return v;
    const keel::usize n = v.numel();
    if (n == 0u)
        return Value::forDims(v.dims(), ValueType::DOUBLE, mr);
    Value out = Value::forDimsUninit(v.dims(), ValueType::DOUBLE, mr);
    keel::vmath::convert<keel::f32, keel::f64>(v.data<keel::f32>(), out.dataMut<keel::f64>(), n);
    return out;
}

/// Narrow a DOUBLE / COMPLEX Value to SINGLE / COMPLEX_SINGLE (1D..32D shape-preserving).
[[nodiscard]] inline Value narrowDoubleToSingle(const Value &v, keel::Allocator *mr = nullptr)
{
    if (v.type() == ValueType::COMPLEX_SINGLE)
        return v;
    if (v.type() == ValueType::COMPLEX) {
        const keel::usize n = v.numel();
        if (n == 0u)
            return Value::forDims(v.dims(), ValueType::COMPLEX_SINGLE, mr);
        Value out = Value::forDimsUninit(v.dims(), ValueType::COMPLEX_SINGLE, mr);
        keel::vmath::narrow_c64_to_c32(v.data<keel::c64>(), out.dataMut<keel::c32>(), n);
        return out;
    }
    if (v.type() != ValueType::DOUBLE)
        return v;
    const keel::usize n = v.numel();
    if (n == 0u)
        return Value::forDims(v.dims(), ValueType::SINGLE, mr);
    Value out = Value::forDimsUninit(v.dims(), ValueType::SINGLE, mr);
    keel::vmath::convert<keel::f64, keel::f32>(v.data<keel::f64>(), out.dataMut<keel::f32>(), n);
    return out;
}

[[nodiscard]] inline Value narrowDoubleToSingleIf(const Value &v, bool wantSingle, keel::Allocator *mr = nullptr)
{
    return wantSingle ? narrowDoubleToSingle(v, mr) : v;
}

/// Widen real/complex single numeric/logical/char inputs to DOUBLE/COMPLEX while keeping DOUBLE and COMPLEX unchanged.
[[nodiscard]] inline Value widenToFloat64(const Value &v, keel::Allocator *mr = nullptr)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return v;
    if (t == ValueType::COMPLEX_SINGLE)
        return widenSingleToDouble(v, mr);
    if (t == ValueType::SINGLE || t == ValueType::LOGICAL
        || t == ValueType::CHAR || isIntegerType(t)) {
        return toDoubleValue(v, mr);
    }
    return v;
}

/// Canonical lexicographic complex ordering: sort by magnitude squared, then phase angle `atan2(im, re)`.
[[nodiscard]] inline bool complexMagAngleLess(keel::c64 a, keel::c64 b) noexcept
{
    const keel::f64 ma = a.real() * a.real() + a.imag() * a.imag();
    const keel::f64 mb = b.real() * b.real() + b.imag() * b.imag();
    if (ma != mb) return ma < mb;
    return keel::atan2(a.imag(), a.real()) < keel::atan2(b.imag(), b.real());
}

/// Coerce single/logical/char/int/string scalars to DOUBLE/COMPLEX while preserving DOUBLE and COMPLEX.
[[nodiscard]] inline Value toDoubleMatrixWithStringCodes(const Value &v, keel::Allocator *mr = nullptr)
{
    const ValueType t = v.type();
    if (t == ValueType::DOUBLE || t == ValueType::COMPLEX)
        return v;
    if (t == ValueType::COMPLEX_SINGLE)
        return widenSingleToDouble(v, mr);
    if (t == ValueType::STRING) {
        const keel::String sv = v.toString(mr);
        Value out = Value::matrixUninit(1u, sv.size(), ValueType::DOUBLE, mr);
        if (!sv.empty()) {
            keel::vmath::convert<keel::u8, keel::f64>(
                reinterpret_cast<const keel::u8 *>(sv.data()), out.dataMut<keel::f64>(), sv.size());
        }
        return out;
    }
    return widenToFloat64(v, mr);
}

/// Build a `1 x numel(v)` DOUBLE or COMPLEX row scaled by `factor`.
[[nodiscard]] inline Value scaleRealOrComplexRow(const Value &v, keel::f64 factor,
                                                 keel::Allocator *mr = nullptr)
{
    const keel::usize n = v.numel();
    if (v.isComplex()) {
        Value out = Value::matrixUninit(1u, n, ValueType::COMPLEX, mr);
        if (n > 0u) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto src = viewComplex(v, scratch);
            keel::vmath::scale<keel::c64>(src.data(), factor, out.dataMut<keel::c64>(), n);
        }
        return out;
    }
    Value out = Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto src = viewDouble(v, scratch);
        keel::vmath::scale<keel::f64>(src.data(), factor, out.dataMut<keel::f64>(), n);
    }
    return out;
}

/// Convert real/double `src` into `targetType` with rounding and integer saturation, preserving `dims()`.
[[nodiscard]] Value convertSaturateRound(const Value &src, ValueType targetType,
                                         keel::Allocator *alloc = nullptr);

/// Promote a DOUBLE or SINGLE Value in-place to COMPLEX or COMPLEX_SINGLE.
void promoteToComplex(Value &v, keel::Allocator *alloc = nullptr);

/// Narrow a DOUBLE (or promoted) Value back to `targetType` (`DOUBLE`, `SINGLE`, `LOGICAL`, `CHAR`, or `INT8..UINT64`).
[[nodiscard]] inline Value narrowDoubleToType(const Value &d, ValueType targetType,
                                              keel::Allocator *mr = nullptr)
{
    if (d.isComplex())
        return (targetType == ValueType::SINGLE) ? narrowDoubleToSingle(d, mr) : d;
    if (d.type() == targetType || targetType == ValueType::DOUBLE)
        return d;
    if (targetType == ValueType::SINGLE)
        return narrowDoubleToSingle(d, mr);
    if (targetType != ValueType::LOGICAL && targetType != ValueType::CHAR
        && !isIntegerType(targetType))
        return d;
    const keel::usize n = d.numel();
    if (n == 0u)
        return Value::forDims(d.dims(), targetType, mr);
    if (targetType == ValueType::LOGICAL) {
        if (d.isScalar())
            return Value::logicalScalar(d.toScalar() != 0.0, mr);
        Value r = Value::forDimsUninit(d.dims(), ValueType::LOGICAL, mr);
        if (d.type() == ValueType::DOUBLE) {
            keel::vmath::nonzero_to_u8<keel::f64>(d.data<keel::f64>(), r.logicalSpanMut().data(), n);
        } else {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto dv = viewDouble(d, scratch);
            keel::vmath::nonzero_to_u8<keel::f64>(dv.data(), r.logicalSpanMut().data(), n);
        }
        return r;
    }
    if (targetType == ValueType::CHAR) {
        Value r = Value::forDimsUninit(d.dims(), ValueType::CHAR, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto dv = viewDouble(d, scratch);
        keel::vmath::convert_f64_to_char_trunc(dv.data(), r.dataMut<char>(), n);
        return r;
    }
    return convertSaturateRound(d, targetType, mr);
}

/// Output class for binary set operations (`union` / `intersect` / `setdiff` / `setxor`) given operand classes.
[[nodiscard]] constexpr ValueType preservedSetOpType(ValueType ta, ValueType tb) noexcept
{
    if (ta == ValueType::COMPLEX || tb == ValueType::COMPLEX
        || ta == ValueType::COMPLEX_SINGLE || tb == ValueType::COMPLEX_SINGLE) {
        return (ta == ValueType::SINGLE || tb == ValueType::SINGLE
                || ta == ValueType::COMPLEX_SINGLE || tb == ValueType::COMPLEX_SINGLE)
               ? ValueType::COMPLEX_SINGLE
               : ValueType::COMPLEX;
    }
    if (ta == tb && (ta == ValueType::SINGLE || ta == ValueType::LOGICAL
                     || ta == ValueType::CHAR || isIntegerType(ta)))
        return ta;
    if ((ta == ValueType::SINGLE || tb == ValueType::SINGLE)
        && !isIntegerType(ta) && !isIntegerType(tb))
        return ValueType::SINGLE;
    return ValueType::DOUBLE;
}

/// Convert a DOUBLE Value to a target real numeric ValueType (`SINGLE` or `INT8..UINT64`), preserving N-D dims.
[[nodiscard]] inline Value castDoubleToValueType(const Value &src, ValueType t,
                                                 keel::Allocator *mr = nullptr)
{
    if (t == ValueType::DOUBLE) return src;
    Value dst = Value::forDimsUninit(src.dims(), t, mr);
    const keel::usize n = src.numel();
    const keel::f64 *sp = src.data<keel::f64>();
    auto castLoop = [&](auto *dp) {
        using T = keel::RemovePointer<decltype(dp)>;
        for (keel::usize i = 0u; i < n; ++i)
            dp[i] = keel::as<T>(sp[i]);
    };
    switch (t) {
    case ValueType::SINGLE: castLoop(dst.dataMut<keel::f32>()); break;
    case ValueType::INT8:   castLoop(dst.dataMut<keel::i8>());  break;
    case ValueType::INT16:  castLoop(dst.dataMut<keel::i16>()); break;
    case ValueType::INT32:  castLoop(dst.dataMut<keel::i32>()); break;
    case ValueType::INT64:  castLoop(dst.dataMut<keel::i64>()); break;
    case ValueType::UINT8:  castLoop(dst.dataMut<keel::u8>());  break;
    case ValueType::UINT16: castLoop(dst.dataMut<keel::u16>()); break;
    case ValueType::UINT32: castLoop(dst.dataMut<keel::u32>()); break;
    case ValueType::UINT64: castLoop(dst.dataMut<keel::u64>()); break;
    default:
        throw Error("castDoubleToValueType: unsupported type",
                    0, 0, "castDoubleToValueType", "", "numkit:castDoubleToValueType:badType");
    }
    return dst;
}

} // namespace numkit::coerce
