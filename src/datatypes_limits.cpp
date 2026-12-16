// src/datatypes_limits.cpp
//
// Numeric limits (flintmax, intmax, intmin, eps, epsEntry, realmax, realmin).

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/datatypes.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {
namespace {

inline keel::String readTypeName(const Value &t, keel::StringRef def)
{
    if (t.isEmpty()) return keel::String::from(def);
    if (!t.isText())
        throw Error("numeric-limit: type argument must be a string");
    keel::String s = t.toString();
    s.to_ascii_lower_in_place();
    return s;
}

template <typename T>
inline Value typedScalar(ValueType vt, T v, keel::Allocator *mr)
{
    auto r = Value::matrix(1u, 1u, vt, mr);
    r.dataMut<T>()[0] = v;
    return r;
}

inline keel::String readLikeClass(const Value &t, const Value &proto, bool expectInt, keel::StringRef fn)
{
    if (!t.isText() || t.toString() != "like")
        throw Error("Expected 'like' followed by prototype", 0, 0, fn, "", "numkit:invalidClassName");
    const ValueType pt = proto.type();
    if (expectInt ? !isIntegerType(pt) : !isFloatType(pt))
        throw Error("Prototype has unsupported class for this limit function",
                    0, 0, fn, "", "numkit:invalidClassName");
    return keel::String::from(mtypeName(pt));
}

} // namespace

Value flintmax(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "double");
    if (name == "single")
        return typedScalar<keel::f32>(ValueType::SINGLE, keel::as<keel::f32>(1u << 24), mr);
    if (name == "double")
        return Value::scalar(9007199254740992.0, mr);
    throw Error("flintmax: type must be 'double' or 'single'");
}

Value flintmax(const Value &t, const Value &proto, keel::Allocator *mr)
{
    if (proto.isUnset()) return flintmax(t, mr);
    return flintmax(readLikeClass(t, proto, false, "flintmax"), mr);
}

Value intmax(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "int32");
    if (name == "int8")   return typedScalar<keel::i8>(ValueType::INT8, keel::Limits<keel::i8>::kMax, mr);
    if (name == "int16")  return typedScalar<keel::i16>(ValueType::INT16, keel::Limits<keel::i16>::kMax, mr);
    if (name == "int32")  return typedScalar<keel::i32>(ValueType::INT32, keel::Limits<keel::i32>::kMax, mr);
    if (name == "int64")  return typedScalar<keel::i64>(ValueType::INT64, keel::Limits<keel::i64>::kMax, mr);
    if (name == "uint8")  return typedScalar<keel::u8>(ValueType::UINT8, keel::Limits<keel::u8>::kMax, mr);
    if (name == "uint16") return typedScalar<keel::u16>(ValueType::UINT16, keel::Limits<keel::u16>::kMax, mr);
    if (name == "uint32") return typedScalar<keel::u32>(ValueType::UINT32, keel::Limits<keel::u32>::kMax, mr);
    if (name == "uint64") return typedScalar<keel::u64>(ValueType::UINT64, keel::Limits<keel::u64>::kMax, mr);
    throw Error("intmax: unsupported integer class");
}

Value intmax(const Value &t, const Value &proto, keel::Allocator *mr)
{
    if (proto.isUnset()) return intmax(t, mr);
    return intmax(readLikeClass(t, proto, true, "intmax"), mr);
}

Value intmin(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "int32");
    if (name == "int8")   return typedScalar<keel::i8>(ValueType::INT8, keel::Limits<keel::i8>::kMin, mr);
    if (name == "int16")  return typedScalar<keel::i16>(ValueType::INT16, keel::Limits<keel::i16>::kMin, mr);
    if (name == "int32")  return typedScalar<keel::i32>(ValueType::INT32, keel::Limits<keel::i32>::kMin, mr);
    if (name == "int64")  return typedScalar<keel::i64>(ValueType::INT64, keel::Limits<keel::i64>::kMin, mr);
    if (name == "uint8")  return typedScalar<keel::u8>(ValueType::UINT8, keel::as<keel::u8>(0), mr);
    if (name == "uint16") return typedScalar<keel::u16>(ValueType::UINT16, keel::as<keel::u16>(0), mr);
    if (name == "uint32") return typedScalar<keel::u32>(ValueType::UINT32, keel::as<keel::u32>(0), mr);
    if (name == "uint64") return typedScalar<keel::u64>(ValueType::UINT64, keel::as<keel::u64>(0), mr);
    throw Error("intmin: unsupported integer class");
}

Value intmin(const Value &t, const Value &proto, keel::Allocator *mr)
{
    if (proto.isUnset()) return intmin(t, mr);
    return intmin(readLikeClass(t, proto, true, "intmin"), mr);
}

Value eps(keel::Allocator *mr)
{
    return Value::scalar(keel::Limits<keel::f64>::kEpsilon, mr);
}

Value eps(keel::StringRef className, keel::Allocator *mr)
{
    if (className == "double")
        return Value::scalar(keel::Limits<keel::f64>::kEpsilon, mr);
    if (className == "single")
        return typedScalar<keel::f32>(ValueType::SINGLE, keel::Limits<keel::f32>::kEpsilon, mr);
    throw Error("eps: class name must be 'double' or 'single'",
                0, 0, "eps", "", "numkit:eps:invalidClassName");
}

Value eps(const Value &x, keel::Allocator *mr)
{
    if (x.isText())
        return eps(keel::StringRef(x.toString()), mr);
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        if (x.isEmpty()) return createLike(x, ValueType::SINGLE, mr);
        const keel::usize n = x.numel();
        if (n == 1u) {
            const keel::c32 c = coerce::toComplexSingle(x);
            return typedScalar<keel::f32>(ValueType::SINGLE, keel::ulp(keel::hypot(c.real(), c.imag())), mr);
        }
        Value r = createLikeUninit(x, ValueType::SINGLE, mr);
        const keel::c32 *src = x.data<keel::c32>();
        keel::f32 *dst = r.dataMut<keel::f32>();
        for (keel::usize i = 0u; i < n; ++i)
            dst[i] = keel::ulp(keel::hypot(src[i].real(), src[i].imag()));
        return r;
    }
    if (x.type() == ValueType::COMPLEX) {
        if (x.isEmpty()) return createLike(x, ValueType::DOUBLE, mr);
        const keel::usize n = x.numel();
        if (x.isScalar()) return Value::scalar(keel::ulp(keel::abs(coerce::toComplex(x))), mr);
        Value r = createLikeUninit(x, ValueType::DOUBLE, mr);
        const keel::c64 *src = x.data<keel::c64>();
        keel::f64 *dst = r.dataMut<keel::f64>();
        for (keel::usize i = 0u; i < n; ++i)
            dst[i] = keel::ulp(keel::abs(src[i]));
        return r;
    }
    if (x.type() == ValueType::DOUBLE) {
        if (x.isEmpty()) return createLike(x, ValueType::DOUBLE, mr);
        if (x.isScalar()) return Value::scalar(keel::ulp(x.toScalar()), mr);
        return unaryTyped<keel::f64>(x, ValueType::DOUBLE, [](keel::f64 v) { return keel::ulp(v); }, mr);
    }
    if (x.type() == ValueType::SINGLE) {
        if (x.isEmpty()) return createLike(x, ValueType::SINGLE, mr);
        if (x.isScalar()) return typedScalar<keel::f32>(ValueType::SINGLE, keel::ulp(x.data<keel::f32>()[0]), mr);
        return unaryTyped<keel::f32>(x, ValueType::SINGLE, [](keel::f32 v) { return keel::ulp(v); }, mr);
    }
    throw Error("eps: input must be 'double' or 'single', or a floating-point array",
                0, 0, "eps", "", "numkit:eps:invalidClassName");
}

Value eps(const Value &x, const Value &proto, keel::Allocator *mr)
{
    if (proto.isUnset()) return eps(x, mr);
    return eps(readLikeClass(x, proto, false, "eps"), mr);
}

Value epsEntry(const Value &x, keel::Allocator *mr)
{
    return x.isUnset() ? eps(mr) : eps(x, mr);
}

Value epsEntry(const Value &x, const Value &proto, keel::Allocator *mr)
{
    if (!proto.isUnset())
        return eps(x, proto, mr);
    return x.isUnset() ? eps(mr) : eps(x, mr);
}

Value realmax(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "double");
    if (name == "single")
        return typedScalar<keel::f32>(ValueType::SINGLE, keel::Limits<keel::f32>::kMax, mr);
    if (name == "double")
        return Value::scalar(keel::Limits<keel::f64>::kMax, mr);
    throw Error("realmax: type must be 'double' or 'single'");
}

Value realmax(const Value &t, const Value &proto, keel::Allocator *mr)
{
    if (proto.isUnset()) return realmax(t, mr);
    return realmax(readLikeClass(t, proto, false, "realmax"), mr);
}

Value realmin(const Value &t, keel::Allocator *mr)
{
    auto name = readTypeName(t, "double");
    if (name == "single")
        return typedScalar<keel::f32>(ValueType::SINGLE, keel::Limits<keel::f32>::kMin, mr);
    if (name == "double")
        return Value::scalar(keel::Limits<keel::f64>::kMin, mr);
    throw Error("realmin: type must be 'double' or 'single'");
}

Value realmin(const Value &t, const Value &proto, keel::Allocator *mr)
{
    if (proto.isUnset()) return realmin(t, mr);
    return realmin(readLikeClass(t, proto, false, "realmin"), mr);
}

Value flintmax(keel::StringRef className, keel::Allocator *mr) { return flintmax(Value::fromString(className, mr), mr); }
Value intmax(keel::StringRef className, keel::Allocator *mr)   { return intmax(Value::fromString(className, mr), mr); }
Value intmin(keel::StringRef className, keel::Allocator *mr)   { return intmin(Value::fromString(className, mr), mr); }
Value realmax(keel::StringRef className, keel::Allocator *mr)  { return realmax(Value::fromString(className, mr), mr); }
Value realmin(keel::StringRef className, keel::Allocator *mr)  { return realmin(Value::fromString(className, mr), mr); }

} // namespace numkit
