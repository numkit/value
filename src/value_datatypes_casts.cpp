// src/value_datatypes_casts.cpp
//
// Numeric constructors, logical(), cast(), typecast(), and swapbytes().

#include <keel/arena.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit {
namespace {

keel::f64 parseStringNum(keel::StringRef raw) noexcept
{
    keel::usize b = 0u, e = raw.size();
    auto isWs = [](char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' || ch == '\v';
    };
    while (b < e && isWs(raw[b])) ++b;
    while (e > b && isWs(raw[e - 1u])) --e;
    if (b >= e) return keel::Limits<keel::f64>::quiet_nan();
    const keel::StringRef t = raw.substr(b, e - b);
    auto lowerEq = [](keel::StringRef s, const char *lit, keel::usize len) noexcept {
        if (s.size() != len) return false;
        for (keel::usize i = 0u; i < len; ++i) {
            const char c = (s[i] >= 'A' && s[i] <= 'Z') ? static_cast<char>(s[i] + ('a' - 'A')) : s[i];
            if (c != lit[i]) return false;
        }
        return true;
    };
    if (lowerEq(t, "inf", 3u) || lowerEq(t, "+inf", 4u))
        return keel::Limits<keel::f64>::infinity();
    if (lowerEq(t, "-inf", 4u))
        return -keel::Limits<keel::f64>::infinity();
    if (lowerEq(t, "nan", 3u) || lowerEq(t, "+nan", 4u) || lowerEq(t, "-nan", 4u))
        return keel::Limits<keel::f64>::quiet_nan();
    auto r = keel::parse_f64(t);
    return r.is_ok() ? r.value() : keel::Limits<keel::f64>::quiet_nan();
}

template <typename T>
Value stringArrayToFloat(ValueType targetType, const Value &x, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n == 0u) return createLike(x, targetType, mr);
    if (x.isScalar()) {
        const keel::f64 v = strings::isMissing(x, 0u)
                                ? keel::Limits<keel::f64>::quiet_nan()
                                : parseStringNum(strings::elemRef(x, 0u));
        auto r = Value::matrix(1u, 1u, targetType, mr);
        r.dataMut<T>()[0] = keel::as<T>(v);
        return r;
    }
    Value out = createLikeUninit(x, targetType, mr);
    T *dst = out.dataMut<T>();
    for (keel::usize i = 0u; i < n; ++i) {
        const keel::f64 v = strings::isMissing(x, i)
                                ? keel::Limits<keel::f64>::quiet_nan()
                                : parseStringNum(strings::elemRef(x, i));
        dst[i] = keel::as<T>(v);
    }
    return out;
}

template <typename T>
Value numericConstructor(ValueType targetType, const Value &x, keel::Allocator *mr)
{
    if (x.isUnset()) {
        auto r = Value::matrix(1u, 1u, targetType, mr);
        r.dataMut<T>()[0] = T{};
        return r;
    }
    if (x.isString() && targetType == ValueType::DOUBLE)
        return stringArrayToFloat<T>(targetType, x, mr);
    if (x.isSparse()) {
        if (targetType == ValueType::DOUBLE) return SparseValueAccess::toDouble(x, mr);
        if (targetType == ValueType::SINGLE) return SparseValueAccess::toSingle(x, mr);
        throw Error(keel::format("{}: sparse inputs cannot be converted to integer types",
                                 mtypeName(targetType)),
                    0, 0, mtypeName(targetType), "", "numkit:cast:sparseToInt");
    }
    argcheck::require(x, mtypeName(targetType), "x", 1u, argcheck::kNumericLogicalChar);
    if (x.isComplex()) {
        if (targetType == ValueType::SINGLE) {
            if (x.type() == ValueType::COMPLEX_SINGLE) return x;
            const keel::usize n = x.numel();
            if (n == 0u) return createLike(x, ValueType::COMPLEX_SINGLE, mr);
            Value r = createLikeUninit(x, ValueType::COMPLEX_SINGLE, mr);
            keel::vmath::narrow_c64_to_c32(x.data<keel::c64>(), r.dataMut<keel::c32>(), n);
            return r;
        }
        if (targetType == ValueType::DOUBLE) {
            if (x.type() == ValueType::COMPLEX) return x;
            const keel::usize n = x.numel();
            if (n == 0u) return createLike(x, ValueType::COMPLEX, mr);
            Value r = createLikeUninit(x, ValueType::COMPLEX, mr);
            keel::vmath::widen_c32_to_c64(x.data<keel::c32>(), r.dataMut<keel::c64>(), n);
            return r;
        }
    }
    if (x.type() == targetType) return x;
    const keel::usize n = x.numel();
    if (n == 0u) return createLike(x, targetType, mr);
    if constexpr (keel::IsIntegral<T>) {
        return coerce::convertSaturateRound(x, targetType, mr);
    } else if constexpr (keel::IsSame<T, keel::f64>) {
        return coerce::toDoubleValue(x, mr);
    } else {
        Value r = createLikeUninit(x, ValueType::SINGLE, mr);
        keel::f32 *dst = r.dataMut<keel::f32>();
        switch (x.type()) {
        case ValueType::DOUBLE:  keel::vmath::convert<keel::f64, keel::f32>(x.data<keel::f64>(),  dst, n); return r;
        case ValueType::INT8:    keel::vmath::convert<keel::i8,  keel::f32>(x.data<keel::i8>(),    dst, n); return r;
        case ValueType::INT16:   keel::vmath::convert<keel::i16, keel::f32>(x.data<keel::i16>(),   dst, n); return r;
        case ValueType::INT32:   keel::vmath::convert<keel::i32, keel::f32>(x.data<keel::i32>(),   dst, n); return r;
        case ValueType::INT64:   keel::vmath::convert<keel::i64, keel::f32>(x.data<keel::i64>(),   dst, n); return r;
        case ValueType::UINT8:   keel::vmath::convert<keel::u8,  keel::f32>(x.data<keel::u8>(),   dst, n); return r;
        case ValueType::UINT16:  keel::vmath::convert<keel::u16, keel::f32>(x.data<keel::u16>(),  dst, n); return r;
        case ValueType::UINT32:  keel::vmath::convert<keel::u32, keel::f32>(x.data<keel::u32>(),  dst, n); return r;
        case ValueType::UINT64:  keel::vmath::convert<keel::u64, keel::f32>(x.data<keel::u64>(),  dst, n); return r;
        case ValueType::LOGICAL: keel::vmath::logical_to_float<keel::f32>(x.logicalSpan().data(),    dst, n); return r;
        default: {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
            keel::vmath::convert<keel::f64, keel::f32>(xv.data(), dst, n);
            return r;
        }
        }
    }
}

template <typename T>
Value swapBytesArray(const Value &x, keel::Allocator *mr)
{
    return transformSameType<T>(x, mr,
        [](const T *src, T *dst, keel::usize n) {
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = keel::byteswap(src[i]);
        });
}

struct TypeInfo { ValueType vt; keel::usize elemSize; };

TypeInfo typeInfoFor(keel::StringRef classname) noexcept
{
    if (classname == "double")  return { ValueType::DOUBLE,  sizeof(keel::f64) };
    if (classname == "single")  return { ValueType::SINGLE,  sizeof(keel::f32) };
    if (classname == "int8")    return { ValueType::INT8,    sizeof(keel::i8)  };
    if (classname == "int16")   return { ValueType::INT16,   sizeof(keel::i16) };
    if (classname == "int32")   return { ValueType::INT32,   sizeof(keel::i32) };
    if (classname == "int64")   return { ValueType::INT64,   sizeof(keel::i64) };
    if (classname == "uint8")   return { ValueType::UINT8,   sizeof(keel::u8)  };
    if (classname == "uint16")  return { ValueType::UINT16,  sizeof(keel::u16) };
    if (classname == "uint32")  return { ValueType::UINT32,  sizeof(keel::u32) };
    if (classname == "uint64")  return { ValueType::UINT64,  sizeof(keel::u64) };
    if (classname == "logical") return { ValueType::LOGICAL, sizeof(keel::u8)  };
    if (classname == "char")    return { ValueType::CHAR,    sizeof(char)      };
    return { ValueType::DOUBLE, 0u };
}

} // namespace

Value toDouble(const Value &x, keel::Allocator *mr) { return numericConstructor<keel::f64>(ValueType::DOUBLE, x, mr); }
Value single(const Value &x, keel::Allocator *mr)   { return numericConstructor<keel::f32>(ValueType::SINGLE, x, mr); }
Value int8(const Value &x, keel::Allocator *mr)     { return numericConstructor<keel::i8>(ValueType::INT8, x, mr); }
Value int16(const Value &x, keel::Allocator *mr)    { return numericConstructor<keel::i16>(ValueType::INT16, x, mr); }
Value int32(const Value &x, keel::Allocator *mr)    { return numericConstructor<keel::i32>(ValueType::INT32, x, mr); }
Value int64(const Value &x, keel::Allocator *mr)    { return numericConstructor<keel::i64>(ValueType::INT64, x, mr); }
Value uint8(const Value &x, keel::Allocator *mr)    { return numericConstructor<keel::u8>(ValueType::UINT8, x, mr); }
Value uint16(const Value &x, keel::Allocator *mr)   { return numericConstructor<keel::u16>(ValueType::UINT16, x, mr); }
Value uint32(const Value &x, keel::Allocator *mr)   { return numericConstructor<keel::u32>(ValueType::UINT32, x, mr); }
Value uint64(const Value &x, keel::Allocator *mr)   { return numericConstructor<keel::u64>(ValueType::UINT64, x, mr); }

Value logical(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isLogical()) return x;
    if (x.isSparse()) return SparseValueAccess::toLogical(x, p);
    argcheck::require(x, "logical", "x", 1u, argcheck::kNumericLogicalChar);
    if (x.isScalar()) {
        if (x.isComplex()) {
            const keel::c64 c = coerce::toComplex(x);
            if (c.imag() != 0.0)
                throw Error("Complex values cannot be converted to logicals",
                            0, 0, "logical", "", "numkit:logical:complex");
            if (keel::is_nan(c.real()))
                throw Error("NaN values cannot be converted to logical values",
                            0, 0, "logical", "", "numkit:logical:nan");
            return Value::logicalScalar(c.real() != 0.0, p);
        }
        if (x.type() == ValueType::DOUBLE || x.type() == ValueType::SINGLE) {
            const keel::f64 d = x.toScalar();
            if (keel::is_nan(d))
                throw Error("NaN values cannot be converted to logical values",
                            0, 0, "logical", "", "numkit:logical:nan");
            return Value::logicalScalar(d != 0.0, p);
        }
        return Value::logicalScalar(x.toScalar() != 0.0, p);
    }
    const keel::usize n = x.numel();
    if (n == 0u) return createLike(x, ValueType::LOGICAL, p);
    Value r = createLikeUninit(x, ValueType::LOGICAL, p);
    if (x.type() == ValueType::DOUBLE) {
        const keel::f64 *src = x.data<keel::f64>();
        if (keel::any_of(keel::ArrayRef<keel::f64>(src, n), [](keel::f64 v) { return keel::is_nan(v); }))
            throw Error("NaN values cannot be converted to logical values",
                        0, 0, "logical", "", "numkit:logical:nan");
        keel::vmath::nonzero_to_u8<keel::f64>(src, r.logicalSpanMut().data(), n);
    } else if (x.type() == ValueType::SINGLE) {
        const keel::f32 *src = x.data<keel::f32>();
        if (keel::any_of(keel::ArrayRef<keel::f32>(src, n), [](keel::f32 v) { return keel::is_nan(v); }))
            throw Error("NaN values cannot be converted to logical values",
                        0, 0, "logical", "", "numkit:logical:nan");
        keel::vmath::nonzero_to_u8<keel::f32>(src, r.logicalSpanMut().data(), n);
    } else if (x.type() == ValueType::COMPLEX) {
        const keel::c64 *cd = x.data<keel::c64>();
        keel::u8 *dst = r.logicalSpanMut().data();
        for (keel::usize i = 0u; i < n; ++i) {
            if (cd[i].imag() != 0.0)
                throw Error("Complex values cannot be converted to logicals",
                            0, 0, "logical", "", "numkit:logical:complex");
            if (keel::is_nan(cd[i].real()))
                throw Error("NaN values cannot be converted to logical values",
                            0, 0, "logical", "", "numkit:logical:nan");
            dst[i] = cd[i].real() != 0.0 ? 1u : 0u;
        }
    } else if (x.type() == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *cd = x.data<keel::c32>();
        keel::u8 *dst = r.logicalSpanMut().data();
        for (keel::usize i = 0u; i < n; ++i) {
            if (cd[i].imag() != 0.0f)
                throw Error("Complex values cannot be converted to logicals",
                            0, 0, "logical", "", "numkit:logical:complex");
            if (keel::is_nan(cd[i].real()))
                throw Error("NaN values cannot be converted to logical values",
                            0, 0, "logical", "", "numkit:logical:nan");
            dst[i] = cd[i].real() != 0.0f ? 1u : 0u;
        }
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(p);
        const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
        keel::u8 *dst = r.logicalSpanMut().data();
        for (keel::usize i = 0u; i < n; ++i) {
            if (keel::is_nan(xv[i]))
                throw Error("NaN values cannot be converted to logical values",
                            0, 0, "logical", "", "numkit:logical:nan");
            dst[i] = xv[i] != 0.0 ? 1u : 0u;
        }
    }
    return r;
}

Value cast(const Value &x, keel::StringRef classname, keel::Allocator *mr)
{
    if (classname == "double")  return toDouble(x, mr);
    if (classname == "single")  return single(x, mr);
    if (classname == "int8")    return int8(x, mr);
    if (classname == "int16")   return int16(x, mr);
    if (classname == "int32")   return int32(x, mr);
    if (classname == "int64")   return int64(x, mr);
    if (classname == "uint8")   return uint8(x, mr);
    if (classname == "uint16")  return uint16(x, mr);
    if (classname == "uint32")  return uint32(x, mr);
    if (classname == "uint64")  return uint64(x, mr);
    if (classname == "logical") return logical(x, mr);
    if (classname == "char")    return toChar(x, mr);
    if (classname == "string")  return toString(x, mr);
    throw Error(keel::format("cast: unsupported class '{}'", classname),
                 0, 0, "cast", "", "numkit:cast:badClass");
}

Value cast(const Value &v, const Value &targetOrLike, const Value &proto, keel::Allocator *mr)
{
    if (!targetOrLike.isText())
        throw Error("cast: second arg must be a class name or 'like'",
                    0, 0, "cast", "", "numkit:cast:badClass");
    const keel::String target = targetOrLike.toString();
    if (target == "like") {
        if (proto.isUnset())
            argcheck::checkNargin(2u, 3u, "cast");
        const keel::StringRef cname(mtypeName(proto.type()));
        Value r = cast(v, cname, mr);
        if (proto.isComplex() && !r.isComplex())
            coerce::promoteToComplex(r, mr);
        if (proto.type() == ValueType::COMPLEX_SINGLE && r.type() == ValueType::COMPLEX)
            r = coerce::narrowDoubleToSingleIf(r, true, mr);
        if (proto.isSparse() && !r.isSparse())
            r = numkit::sparse(keel::ArrayRef<Value>(&r, 1u), mr);
        return r;
    }
    if (!proto.isUnset())
        argcheck::checkNargin(3u, 2u, 2u, "cast");
    return cast(v, target, mr);
}

Value typecast(const Value &x, keel::StringRef classname, keel::Allocator *mr)
{
    const TypeInfo info = typeInfoFor(classname);
    if (info.elemSize == 0u)
        throw Error(keel::format("typecast: unsupported class '{}'", classname),
                     0, 0, "typecast", "", "numkit:typecast:badClass");
    if (x.isSparse())
        throw Error("typecast: sparse inputs are not supported",
                     0, 0, "typecast", "", "numkit:typecast:sparseUnsupported");

    const Dims &xd = x.dims();
    const bool isEmpty00 = (xd.ndim() == 2 && xd.rows() == 0u && xd.cols() == 0u);
    if (!isEmpty00 && !xd.isVector())
        throw Error("typecast: first input must be a full vector",
                     0, 0, "typecast", "", "numkit:typecast:notVector");

    if (x.type() == ValueType::COMPLEX || x.type() == ValueType::COMPLEX_SINGLE) {
        const ValueType baseT = (x.type() == ValueType::COMPLEX) ? ValueType::DOUBLE : ValueType::SINGLE;
        const keel::usize n = x.numel();
        Value xr = Value::forDimsUninit(xd, baseT, mr);
        Value xi = Value::forDimsUninit(xd, baseT, mr);
        if (n > 0u) {
            if (x.type() == ValueType::COMPLEX) {
                const keel::c64 *cp = x.data<keel::c64>();
                keel::f64 *rp = xr.dataMut<keel::f64>(), *ip = xi.dataMut<keel::f64>();
                for (keel::usize i = 0u; i < n; ++i) { rp[i] = cp[i].real(); ip[i] = cp[i].imag(); }
            } else {
                const keel::c32 *cp = x.data<keel::c32>();
                keel::f32 *rp = xr.dataMut<keel::f32>(), *ip = xi.dataMut<keel::f32>();
                for (keel::usize i = 0u; i < n; ++i) { rp[i] = cp[i].real(); ip[i] = cp[i].imag(); }
            }
        }
        Value yr = typecast(xr, classname, mr);
        if (info.vt != ValueType::DOUBLE && info.vt != ValueType::SINGLE)
            return yr;
        Value yi = typecast(xi, classname, mr);
        const ValueType outCplx = (info.vt == ValueType::SINGLE) ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
        Value out = Value::forDimsUninit(yr.dims(), outCplx, mr);
        const keel::usize yn = yr.numel();
        if (info.vt == ValueType::SINGLE) {
            const keel::f32 *rp = yr.data<keel::f32>(), *ip = yi.data<keel::f32>();
            keel::c32 *op = out.dataMut<keel::c32>();
            for (keel::usize i = 0u; i < yn; ++i) op[i] = keel::c32(rp[i], ip[i]);
        } else {
            const keel::f64 *rp = yr.data<keel::f64>(), *ip = yi.data<keel::f64>();
            keel::c64 *op = out.dataMut<keel::c64>();
            for (keel::usize i = 0u; i < yn; ++i) op[i] = keel::c64(rp[i], ip[i]);
        }
        return out;
    }

    const keel::usize srcElemSize = elementSize(x.type());
    if (srcElemSize == 0u)
        throw Error("typecast: input type does not have a contiguous byte buffer",
                     0, 0, "typecast", "", "numkit:typecast:badInputType");

    const keel::usize totalBytes = x.numel() * srcElemSize;
    if (totalBytes % info.elemSize != 0u)
        throw Error("typecast: input byte count must be a multiple of the "
                    "destination element size",
                     0, 0, "typecast", "", "numkit:typecast:badSize");
    const keel::usize newCount = totalBytes / info.elemSize;

    keel::usize outRows = 1u;
    keel::usize outCols = newCount;
    if (isEmpty00) {
        outRows = 0u;
        outCols = 0u;
    } else if (xd.ndims() == 2 && xd.cols() == 1u && xd.rows() != 1u) {
        outRows = newCount;
        outCols = 1u;
    }
    Value out = Value::matrix(outRows, outCols, info.vt, mr);
    if (totalBytes > 0u)
        keel::mem_copy(out.rawDataMut(), x.rawData(), totalBytes);
    return out;
}

Value typecast(const Value &x, const Value &datatype, keel::Allocator *mr)
{
    if (!datatype.isText())
        throw Error("typecast: classname must be a char or string",
                    0, 0, "typecast", "", "numkit:typecast:badClass");
    return typecast(x, datatype.toString(), mr);
}

Value swapbytes(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse())
        throw Error("swapbytes: sparse inputs are not supported",
                    0, 0, "swapbytes", "", "numkit:swapbytes:sparseUnsupported");
    switch (x.type()) {
    case ValueType::INT8:    return int8(x, mr);
    case ValueType::UINT8:   return uint8(x, mr);
    case ValueType::INT16:   return swapBytesArray<keel::i16>(x, mr);
    case ValueType::UINT16:  return swapBytesArray<keel::u16>(x, mr);
    case ValueType::INT32:   return swapBytesArray<keel::i32>(x, mr);
    case ValueType::UINT32:  return swapBytesArray<keel::u32>(x, mr);
    case ValueType::INT64:   return swapBytesArray<keel::i64>(x, mr);
    case ValueType::UINT64:  return swapBytesArray<keel::u64>(x, mr);
    case ValueType::SINGLE:  return swapBytesArray<keel::f32>(x, mr);
    case ValueType::DOUBLE:  return swapBytesArray<keel::f64>(x, mr);
    case ValueType::COMPLEX:
        return transformSameType<keel::c64>(x, mr,
            [](const keel::c64 *src, keel::c64 *dst, keel::usize n) {
                for (keel::usize i = 0u; i < n; ++i)
                    dst[i] = keel::c64(keel::byteswap(src[i].real()), keel::byteswap(src[i].imag()));
            });
    case ValueType::COMPLEX_SINGLE:
        return transformSameType<keel::c32>(x, mr,
            [](const keel::c32 *src, keel::c32 *dst, keel::usize n) {
                for (keel::usize i = 0u; i < n; ++i)
                    dst[i] = keel::c32(keel::byteswap(src[i].real()), keel::byteswap(src[i].imag()));
            });
    default:
        throw Error("swapbytes: input must be a real or complex numeric array",
                     0, 0, "swapbytes", "", "numkit:swapbytes:badType");
    }
}

} // namespace numkit
