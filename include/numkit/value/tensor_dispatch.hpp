#pragma once
// include/numkit/value/tensor_dispatch.hpp
//
// Typed unary and broadcasted binary dispatchers over `numkit::Value`, powered by `keel::vmath`.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/vmath.h>

#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit {

/// abs() for an integer-typed Value: preserves class and saturates (`abs(intmin) -> intmax`).
[[nodiscard]] inline Value absIntegerSaturate(const Value &x, keel::Allocator *mr = nullptr)
{
    auto satSigned = [&](auto tag) {
        using T = decltype(tag);
        Value r = createLikeUninit(x, x.type(), mr);
        keel::vmath::sat_abs<T>(x.data<T>(), r.dataMut<T>(), x.numel());
        return r;
    };
    switch (x.type()) {
    case ValueType::INT8:   return satSigned(keel::i8{});
    case ValueType::INT16:  return satSigned(keel::i16{});
    case ValueType::INT32:  return satSigned(keel::i32{});
    case ValueType::INT64:  return satSigned(keel::i64{});
    default:                return x;
    }
}

/// Exact same-class copy preserving full 64-bit integer precision.
[[nodiscard]] inline Value copyIntegerSameClass(const Value &x, keel::Allocator *mr = nullptr)
{
    if (x.isEmpty())
        return createLike(x, x.type(), mr);
    Value r = createLikeUninit(x, x.type(), mr);
    keel::mem_copy(r.rawDataMut(), x.rawData(), x.rawBytes());
    return r;
}

template <typename T, typename Op>
Value elementwiseTyped(const Value &a, const Value &b, ValueType targetType, Op op,
                       keel::Allocator *mr = nullptr)
{
    if (a.isEmpty() || b.isEmpty())
        return emptyResultForBinary(a, b, targetType, mr);

    auto readScalarTyped = [](const Value &v, ValueType tgt) -> T {
        if (v.type() == tgt) return v.data<T>()[0];
        if constexpr (keel::IsIntegral<T>)
            return keel::round_sat<T>(v.toScalar());
        else
            return keel::as<T>(v.toScalar());
    };

    if (a.isScalar() && b.isScalar()) {
        const T res = op(readScalarTyped(a, targetType), readScalarTyped(b, targetType));
        if (targetType == ValueType::DOUBLE)
            return Value::scalar(keel::as<keel::f64>(res), mr);
        auto r = Value::matrixUninit(1u, 1u, targetType, mr);
        r.dataMut<T>()[0] = res;
        return r;
    }

    Dims outD;
    if (a.isScalar()) outD = b.dims();
    else if (b.isScalar() || a.dims() == b.dims()) outD = a.dims();
    else validateBroadcastDimsOrThrow(a, b, outD, "elementwiseTyped");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto getTypedPtr = [&](const Value &v, Value &hold) -> const T * {
        if (v.type() == targetType) return v.data<T>();
        if constexpr (keel::IsSame<T, keel::f64>) {
            keel::unused(hold);
            return coerce::viewDouble(v, scratch).data();
        } else if constexpr (keel::IsSame<T, keel::f32>) {
            keel::unused(hold);
            return coerce::viewSingle(v, scratch).data();
        } else {
            hold = coerce::convertSaturateRound(v, targetType, scratch.allocator());
            return hold.data<T>();
        }
    };
    Value holdA, holdB;
    const T *pa = getTypedPtr(a, holdA);
    const T *pb = getTypedPtr(b, holdB);

    auto r = createForDimsUninit(outD, targetType, mr);
    runValueBroadcast(pa, a.dims(), pb, b.dims(), r.dataMut<T>(), outD, keel::move(op));
    return r;
}

template <typename Op>
Value elementwiseDouble(const Value &a, const Value &b, Op op, keel::Allocator *mr = nullptr)
{
    if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) {
        return elementwiseTyped<keel::f32>(a, b, ValueType::SINGLE,
            [op](keel::f32 x, keel::f32 y) -> keel::f32 {
                return keel::as<keel::f32>(op(keel::as<keel::f64>(x), keel::as<keel::f64>(y)));
            }, mr);
    }
    if (a.isEmpty() || b.isEmpty())
        return emptyResultForBinary(a, b, ValueType::DOUBLE, mr);
    if (a.isScalar() && b.isScalar())
        return Value::scalar(op(a.toScalar(), b.toScalar()), mr);
    if (a.type() != ValueType::DOUBLE || b.type() != ValueType::DOUBLE)
        return elementwiseTyped<keel::f64>(a, b, ValueType::DOUBLE, keel::move(op), mr);

    Dims outD;
    if (a.isScalar()) outD = b.dims();
    else if (b.isScalar() || a.dims() == b.dims()) outD = a.dims();
    else validateBroadcastDimsOrThrow(a, b, outD, "elementwiseDouble");

    auto r = createForDimsUninit(outD, ValueType::DOUBLE, mr);
    runValueBroadcast(a.data<keel::f64>(), a.dims(), b.data<keel::f64>(), b.dims(),
                      r.dataMut<keel::f64>(), outD, keel::move(op));
    return r;
}

template <typename Op>
Value elementwiseComplex(const Value &a, const Value &b, Op op, keel::Allocator *mr = nullptr)
{
    const bool outSingle = (a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                            b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE);
    if (a.isEmpty() || b.isEmpty())
        return emptyResultForBinary(a, b, outSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX, mr);
    if (a.isScalar() && b.isScalar()) {
        const keel::c64 res = op(coerce::toComplex(a), coerce::toComplex(b));
        if (res.imag() == 0.0) {
            if (outSingle) {
                Value s = Value::matrixUninit(1u, 1u, ValueType::SINGLE, mr);
                s.dataMut<keel::f32>()[0] = keel::as<keel::f32>(res.real());
                return s;
            }
            return Value::scalar(res.real(), mr);
        }
        if (outSingle)
            return Value::complexSingleScalar(keel::as<keel::f32>(res.real()),
                                              keel::as<keel::f32>(res.imag()), mr);
        return Value::complexScalar(res, mr);
    }

    Dims outD;
    if (a.isScalar()) outD = b.dims();
    else if (b.isScalar() || a.dims() == b.dims()) outD = a.dims();
    else validateBroadcastDimsOrThrow(a, b, outD, "elementwiseComplex");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::c64> av = coerce::viewComplex(a, scratch);
    const keel::ArrayRef<keel::c64> bv = coerce::viewComplex(b, scratch);
    auto r = createForDimsUninit(outD, ValueType::COMPLEX, mr);
    runValueBroadcast(av.data(), a.dims(), bv.data(), b.dims(), r.dataMut<keel::c64>(), outD,
                      keel::move(op), kCheapElementwiseThreshold / 2u);
    return coerce::narrowComplex(coerce::narrowDoubleToSingleIf(r, outSingle, mr), mr);
}

template <typename Op>
Value unaryDouble(const Value &a, Op op, keel::Allocator *mr = nullptr)
{
    if (a.type() == ValueType::SINGLE) {
        if (a.numel() == 0u) return createLike(a, ValueType::SINGLE, mr);
        auto r = createLikeUninit(a, ValueType::SINGLE, mr);
        runValueUnaryMap(a.data<keel::f32>(), r.dataMut<keel::f32>(), a.numel(),
            [op](keel::f32 v) -> keel::f32 {
                return keel::as<keel::f32>(op(keel::as<keel::f64>(v)));
            });
        return r;
    }
    if (a.isScalar()) return Value::scalar(op(a.toScalar()), mr);
    if (a.numel() == 0u) return createLike(a, ValueType::DOUBLE, mr);
    auto r = createLikeUninit(a, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *src = coerce::viewDouble(a, scratch).data();
    runValueUnaryMap(src, r.dataMut<keel::f64>(), a.numel(), keel::move(op));
    return r;
}

template <typename Op>
Value unaryComplex(const Value &a, Op op, keel::Allocator *mr = nullptr)
{
    const bool singleCx = (a.type() == ValueType::COMPLEX_SINGLE);
    if (a.isScalar()) {
        const keel::c64 v = op(coerce::toComplex(a));
        if (v.imag() == 0.0) {
            if (singleCx) {
                Value s = Value::matrixUninit(1u, 1u, ValueType::SINGLE, mr);
                s.dataMut<keel::f32>()[0] = keel::as<keel::f32>(v.real());
                return s;
            }
            return Value::scalar(v.real(), mr);
        }
        if (singleCx)
            return Value::complexSingleScalar(keel::as<keel::f32>(v.real()),
                                              keel::as<keel::f32>(v.imag()), mr);
        return Value::complexScalar(v, mr);
    }
    if (singleCx) {
        if (a.numel() == 0u) return createLike(a, ValueType::COMPLEX_SINGLE, mr);
        auto r = createLikeUninit(a, ValueType::COMPLEX_SINGLE, mr);
        runValueUnaryMap(a.data<keel::c32>(), r.dataMut<keel::c32>(), a.numel(),
            [op](keel::c32 z) {
                const keel::c64 w = op(keel::c64(keel::as<keel::f64>(z.real()), keel::as<keel::f64>(z.imag())));
                return keel::c32(keel::as<keel::f32>(w.real()), keel::as<keel::f32>(w.imag()));
            },
            kCheapElementwiseThreshold / 2u);
        return coerce::narrowComplex(r, mr);
    }
    if (a.numel() == 0u) return createLike(a, ValueType::COMPLEX, mr);
    auto r = createLikeUninit(a, ValueType::COMPLEX, mr);
    runValueUnaryMap(a.data<keel::c64>(), r.dataMut<keel::c64>(), a.numel(), keel::move(op),
                     kCheapElementwiseThreshold / 2u);
    return coerce::narrowComplex(r, mr);
}

[[nodiscard]] inline ValueType resolveIntegerPairType(const Value &a, const Value &b)
{
    const ValueType ta = a.type(), tb = b.type();
    const bool ai = isIntegerType(ta), bi = isIntegerType(tb);
    const bool af = isFloatType(ta),   bf = isFloatType(tb);
    const bool aS = (ta == ValueType::SINGLE), bS = (tb == ValueType::SINGLE);

    if (ai && bi) {
        if (ta != tb)
            throw numkit::Error("Integers can only be combined with integers of the same class");
        return ta;
    }
    if ((ai && bS) || (bi && aS))
        throw numkit::Error("Integers can only be combined with integers of the same class, or scalar double values");
    if (ai && (bf || tb == ValueType::LOGICAL)) return ta;
    if (bi && (af || ta == ValueType::LOGICAL)) return tb;
    if (aS || bS) return ValueType::SINGLE;
    return ValueType::EMPTY;
}

template <typename Op>
Value dispatchIntegerBinaryOp(const Value &a, const Value &b, Op op, keel::Allocator *mr = nullptr)
{
    const ValueType target = resolveIntegerPairType(a, b);
    if (target == ValueType::EMPTY) return Value();

    switch (target) {
    case ValueType::INT8:   return elementwiseTyped<keel::i8>(a, b, target, [&](keel::i8 x, keel::i8 y) { return op(x, y); }, mr);
    case ValueType::INT16:  return elementwiseTyped<keel::i16>(a, b, target, [&](keel::i16 x, keel::i16 y) { return op(x, y); }, mr);
    case ValueType::INT32:  return elementwiseTyped<keel::i32>(a, b, target, [&](keel::i32 x, keel::i32 y) { return op(x, y); }, mr);
    case ValueType::INT64:  return elementwiseTyped<keel::i64>(a, b, target, [&](keel::i64 x, keel::i64 y) { return op(x, y); }, mr);
    case ValueType::UINT8:  return elementwiseTyped<keel::u8>(a, b, target, [&](keel::u8 x, keel::u8 y) { return op(x, y); }, mr);
    case ValueType::UINT16: return elementwiseTyped<keel::u16>(a, b, target, [&](keel::u16 x, keel::u16 y) { return op(x, y); }, mr);
    case ValueType::UINT32: return elementwiseTyped<keel::u32>(a, b, target, [&](keel::u32 x, keel::u32 y) { return op(x, y); }, mr);
    case ValueType::UINT64: return elementwiseTyped<keel::u64>(a, b, target, [&](keel::u64 x, keel::u64 y) { return op(x, y); }, mr);
    case ValueType::SINGLE: return elementwiseTyped<keel::f32>(a, b, target, [&](keel::f32 x, keel::f32 y) { return op(x, y); }, mr);
    default: return Value();
    }
}

template <typename T, typename Op>
Value unaryTyped(const Value &a, ValueType targetType, Op op, keel::Allocator *mr = nullptr)
{
    if (a.isEmpty())
        return createLike(a, targetType, mr);
    auto r = createLikeUninit(a, targetType, mr);
    runValueUnaryMap(a.data<T>(), r.dataMut<T>(), a.numel(), keel::move(op));
    return r;
}

template <typename Fn>
decltype(auto) dispatchIntegerType(ValueType vt, Fn &&fn)
{
    switch (vt) {
    case ValueType::INT8:   return fn(keel::i8{});
    case ValueType::INT16:  return fn(keel::i16{});
    case ValueType::INT32:  return fn(keel::i32{});
    case ValueType::INT64:  return fn(keel::i64{});
    case ValueType::UINT8:  return fn(keel::u8{});
    case ValueType::UINT16: return fn(keel::u16{});
    case ValueType::UINT32: return fn(keel::u32{});
    case ValueType::UINT64: return fn(keel::u64{});
    default:
        throw Error("internal: expected integer ValueType");
    }
}

template <typename T>
    requires keel::IsIntegral<T>
[[nodiscard]] constexpr T satIntPow(T x, T y) noexcept
{
    if (y >= T{0}) {
        T acc = T{1};
        T base = x;
        keel::u64 exp = keel::as<keel::u64>(y);
        while (exp > 0ULL) {
            if ((exp & 1ULL) != 0ULL)
                acc = keel::sat_mul(acc, base);
            exp >>= 1ULL;
            if (exp > 0ULL)
                base = keel::sat_mul(base, base);
        }
        return acc;
    }
    const keel::f64 res = keel::round(keel::pow(keel::as<keel::f64>(x), keel::as<keel::f64>(y)));
    if (res > keel::as<keel::f64>(keel::Limits<T>::kMax)) return keel::Limits<T>::kMax;
    if (res < keel::as<keel::f64>(keel::Limits<T>::kMin)) return keel::Limits<T>::kMin;
    return keel::as<T>(res);
}

template <typename Fn>
decltype(auto) dispatchRealNumericType(ValueType vt, Fn &&fn)
{
    switch (vt) {
    case ValueType::DOUBLE: return fn(keel::f64{});
    case ValueType::SINGLE: return fn(keel::f32{});
    default:                return dispatchIntegerType(vt, keel::forward<Fn>(fn));
    }
}

} // namespace numkit
