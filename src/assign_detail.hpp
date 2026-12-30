#pragma once

#include "value_internal.hpp"

namespace numkit {

// ============================================================
// Type-preserving indexed assignment
// ============================================================

// True when `rhs` acts as a single broadcastable scalar element for `dst`
// (in particular, a `1xN` or empty `char` vector is a single scalar element of a `string` array).
inline bool isScalarForDest(const Value &dst, const Value &rhs) noexcept
{
    if (rhs.isScalar())
        return true;
    return dst.type() == ValueType::STRING && rhs.isChar()
        && rhs.dims().ndim() <= 2 && rhs.dims().rows() <= 1u;
}

// Helper: write one element from val into dst array at linear index.
// Converts val to the destination type. COW detach handled by *DataMut().
inline void writeElem(Value &dst, keel::usize idx, const Value &val, keel::usize valIdx)
{
    ValueType t = dst.type();
    switch (t) {
    case ValueType::DOUBLE:
        dst.dataMut<keel::f64>()[idx] = elemAsDouble(val, valIdx);
        break;
    case ValueType::COMPLEX:
        dst.dataMut<keel::c64>()[idx] = readElemAsComplex(val, valIdx);
        break;
    case ValueType::COMPLEX_SINGLE:
        dst.dataMut<keel::c32>()[idx] = readElemAsComplexSingle(val, valIdx);
        break;
    case ValueType::LOGICAL: {
        if (val.isComplex()) // the reference engine errors; don't drop imag silently
            throw numkit::Error("Complex values cannot be converted to logicals.");
        keel::f64 dv = elemAsDouble(val, valIdx);
        if (vm::isLogicalScalar(dst) && idx == 0)
            vm::setLogicalFast(dst, dv != 0.0);
        else
            dst.logicalSpanMut().data()[idx] = keel::as<keel::u8>(dv != 0.0);
        break;
    }
    case ValueType::CHAR:
        dst.dataMut<char>()[idx] = detail::convertBufferElem<char>(elemAsDouble(val, valIdx));
        break;
    case ValueType::CELL:
        if (!val.isCell())
            throw numkit::Error(
                keel::format_small<96>("Conversion to cell from {} is not possible",
                                       mtypeName(val.type())).c_str());
        cells::atMut(dst, idx) = cells::at(val, valIdx);
        break;
    case ValueType::STRING:
        if (val.isString())    strings::copySlot(dst, idx, val, valIdx);
        else if (val.isChar()) strings::elemSet(dst, idx, val.asStringRef());
        else                   strings::elemSet(dst, idx, val.toString());
        break;
    case ValueType::INT8:   dst.dataMut<keel::i8>()[idx]   = keel::round_sat<keel::i8  >(elemAsDouble(val, valIdx)); break;
    case ValueType::INT16:  dst.dataMut<keel::i16>()[idx]  = keel::round_sat<keel::i16 >(elemAsDouble(val, valIdx)); break;
    case ValueType::INT32:  dst.dataMut<keel::i32>()[idx]  = keel::round_sat<keel::i32 >(elemAsDouble(val, valIdx)); break;
    case ValueType::INT64:  dst.dataMut<keel::i64>()[idx]  = keel::round_sat<keel::i64 >(elemAsDouble(val, valIdx)); break;
    case ValueType::UINT8:  dst.dataMut<keel::u8>()[idx]  = keel::round_sat<keel::u8 >(elemAsDouble(val, valIdx)); break;
    case ValueType::UINT16: dst.dataMut<keel::u16>()[idx] = keel::round_sat<keel::u16>(elemAsDouble(val, valIdx)); break;
    case ValueType::UINT32: dst.dataMut<keel::u32>()[idx] = keel::round_sat<keel::u32>(elemAsDouble(val, valIdx)); break;
    case ValueType::UINT64: dst.dataMut<keel::u64>()[idx] = keel::round_sat<keel::u64>(elemAsDouble(val, valIdx)); break;
    case ValueType::SINGLE: dst.dataMut<keel::f32>()[idx] = keel::as<keel::f32>(elemAsDouble(val, valIdx)); break;
    default:
        throw numkit::Error(
            keel::format_small<96>("Indexed assignment not supported for type '{}'",
                                   mtypeName(t)).c_str());
    }
}

// Write a scalar val (broadcast) into dst at linear index.
inline void writeScalar(Value &dst, keel::usize idx, const Value &val)
{
    ValueType t = dst.type();
    switch (t) {
    case ValueType::DOUBLE:
        dst.dataMut<keel::f64>()[idx] = val.toScalar();
        break;
    case ValueType::COMPLEX:
        dst.dataMut<keel::c64>()[idx] = coerce::toComplex(val);
        break;
    case ValueType::COMPLEX_SINGLE:
        dst.dataMut<keel::c32>()[idx] = coerce::toComplexSingle(val);
        break;
    case ValueType::LOGICAL:
        if (val.isComplex()) // the reference engine errors; don't drop imag silently
            throw numkit::Error("Complex values cannot be converted to logicals.");
        if (vm::isLogicalScalar(dst) && idx == 0)
            vm::setLogicalFast(dst, val.toScalar() != 0.0);
        else
            dst.logicalSpanMut().data()[idx] = keel::as<keel::u8>(val.toScalar() != 0.0);
        break;
    case ValueType::CHAR:
        dst.dataMut<char>()[idx] = detail::convertBufferElem<char>(val.toScalar());
        break;
    case ValueType::CELL:
        if (!val.isCell())
            throw numkit::Error(
                keel::format_small<96>("Conversion to cell from {} is not possible",
                                       mtypeName(val.type())).c_str());
        cells::atMut(dst, idx) = cells::at(val, 0);
        break;
    case ValueType::STRING:
        if (val.isString())    strings::copySlot(dst, idx, val, 0);
        else if (val.isChar()) strings::elemSet(dst, idx, val.asStringRef());
        else                   strings::elemSet(dst, idx, val.toString());
        break;
    case ValueType::INT8:   dst.dataMut<keel::i8>()[idx]   = keel::round_sat<keel::i8  >(val.toScalar()); break;
    case ValueType::INT16:  dst.dataMut<keel::i16>()[idx]  = keel::round_sat<keel::i16 >(val.toScalar()); break;
    case ValueType::INT32:  dst.dataMut<keel::i32>()[idx]  = keel::round_sat<keel::i32 >(val.toScalar()); break;
    case ValueType::INT64:  dst.dataMut<keel::i64>()[idx]  = keel::round_sat<keel::i64 >(val.toScalar()); break;
    case ValueType::UINT8:  dst.dataMut<keel::u8>()[idx]  = keel::round_sat<keel::u8 >(val.toScalar()); break;
    case ValueType::UINT16: dst.dataMut<keel::u16>()[idx] = keel::round_sat<keel::u16>(val.toScalar()); break;
    case ValueType::UINT32: dst.dataMut<keel::u32>()[idx] = keel::round_sat<keel::u32>(val.toScalar()); break;
    case ValueType::UINT64: dst.dataMut<keel::u64>()[idx] = keel::round_sat<keel::u64>(val.toScalar()); break;
    case ValueType::SINGLE: dst.dataMut<keel::f32>()[idx] = keel::as<keel::f32>(val.toScalar()); break;
    default:
        throw numkit::Error(
            keel::format_small<96>("Indexed assignment not supported for type '{}'",
                                   mtypeName(t)).c_str());
    }
}

inline constexpr keel::u64 repeatMaskByte8(keel::u8 b) noexcept
{
    keel::u64 v = 0;
    for (keel::usize k = 0; k < 8; ++k)
        v = (v << 8) | keel::as<keel::u64>(b);
    return v;
}

inline constexpr keel::u64 kMask8AllTrue = repeatMaskByte8(1);

template <typename T, ValueType VT>
struct PrimAssignTag {
    using Elem = T;
    static constexpr ValueType kType = VT;

    static T *mutPtr(Value &dst)
    {
        if constexpr (VT == ValueType::DOUBLE)       return dst.dataMut<keel::f64>();
        else if constexpr (VT == ValueType::SINGLE)  return dst.dataMut<keel::f32>();
        else if constexpr (VT == ValueType::LOGICAL) return dst.logicalSpanMut().data();
        else if constexpr (VT == ValueType::CHAR)    return dst.dataMut<char>();
        else if constexpr (VT == ValueType::COMPLEX)        return dst.dataMut<keel::c64>();
        else if constexpr (VT == ValueType::COMPLEX_SINGLE) return dst.dataMut<keel::c32>();
        else if constexpr (VT == ValueType::INT8)    return dst.dataMut<keel::i8>();
        else if constexpr (VT == ValueType::INT16)   return dst.dataMut<keel::i16>();
        else if constexpr (VT == ValueType::INT32)   return dst.dataMut<keel::i32>();
        else if constexpr (VT == ValueType::INT64)   return dst.dataMut<keel::i64>();
        else if constexpr (VT == ValueType::UINT8)   return dst.dataMut<keel::u8>();
        else if constexpr (VT == ValueType::UINT16)  return dst.dataMut<keel::u16>();
        else if constexpr (VT == ValueType::UINT32)  return dst.dataMut<keel::u32>();
        else if constexpr (VT == ValueType::UINT64)  return dst.dataMut<keel::u64>();
    }

    static const T *constPtr(const Value &src)
    {
        if constexpr (VT == ValueType::DOUBLE)       return src.data<keel::f64>();
        else if constexpr (VT == ValueType::SINGLE)  return src.data<keel::f32>();
        else if constexpr (VT == ValueType::LOGICAL) return src.logicalSpan().data();
        else if constexpr (VT == ValueType::CHAR)    return src.data<char>();
        else if constexpr (VT == ValueType::COMPLEX)        return src.data<keel::c64>();
        else if constexpr (VT == ValueType::COMPLEX_SINGLE) return src.data<keel::c32>();
        else if constexpr (VT == ValueType::INT8)    return src.data<keel::i8>();
        else if constexpr (VT == ValueType::INT16)   return src.data<keel::i16>();
        else if constexpr (VT == ValueType::INT32)   return src.data<keel::i32>();
        else if constexpr (VT == ValueType::INT64)   return src.data<keel::i64>();
        else if constexpr (VT == ValueType::UINT8)   return src.data<keel::u8>();
        else if constexpr (VT == ValueType::UINT16)  return src.data<keel::u16>();
        else if constexpr (VT == ValueType::UINT32)  return src.data<keel::u32>();
        else if constexpr (VT == ValueType::UINT64)  return src.data<keel::u64>();
    }

    static void checkSourceType(const Value &val)
    {
        if constexpr (VT == ValueType::LOGICAL) {
            if (val.isComplex())
                throw numkit::Error("Complex values cannot be converted to logicals.");
        }
    }

    static T fromDouble(keel::f64 dv) noexcept
    {
        if constexpr (VT == ValueType::LOGICAL)
            return keel::as<keel::u8>(dv != 0.0);
        else
            return detail::convertBufferElem<T>(dv);
    }

    static T scalarFrom(const Value &val)
    {
        checkSourceType(val);
        if constexpr (VT == ValueType::DOUBLE) {
            return val.toScalar();
        } else if constexpr (VT == ValueType::COMPLEX) {
            return coerce::toComplex(val);
        } else if constexpr (VT == ValueType::COMPLEX_SINGLE) {
            return coerce::toComplexSingle(val);
        } else if constexpr (VT == ValueType::LOGICAL) {
            return keel::as<keel::u8>(val.toScalar() != 0.0);
        } else {
            if (val.type() == VT)
                return *constPtr(val);
            return fromDouble(val.toScalar());
        }
    }

    static T elemFrom(const Value &val, keel::usize idx)
    {
        if constexpr (VT == ValueType::COMPLEX)
            return readElemAsComplex(val, idx);
        else if constexpr (VT == ValueType::COMPLEX_SINGLE)
            return readElemAsComplexSingle(val, idx);
        else
            return fromDouble(elemAsDouble(val, idx));
    }

    template <typename Fn>
    static void withConvertedSource(const Value &rhs, Fn &&fn)
    {
        if (rhs.type() == ValueType::DOUBLE) {
            const keel::f64 *srcD = rhs.data<keel::f64>();
            fn([srcD](keel::usize idx) noexcept { return fromDouble(srcD[idx]); });
        } else {
            fn([&rhs](keel::usize idx) { return elemFrom(rhs, idx); });
        }
    }
};

template <typename Fn>
inline bool dispatchPrimitiveAssign(ValueType t, Fn &&fn)
{
    switch (t) {
    case ValueType::DOUBLE:  fn(PrimAssignTag<keel::f64, ValueType::DOUBLE>{});  return true;
    case ValueType::SINGLE:  fn(PrimAssignTag<keel::f32, ValueType::SINGLE>{});  return true;
    case ValueType::LOGICAL: fn(PrimAssignTag<keel::u8,  ValueType::LOGICAL>{}); return true;
    case ValueType::CHAR:    fn(PrimAssignTag<char,      ValueType::CHAR>{});    return true;
    case ValueType::COMPLEX:        fn(PrimAssignTag<keel::c64, ValueType::COMPLEX>{});        return true;
    case ValueType::COMPLEX_SINGLE: fn(PrimAssignTag<keel::c32, ValueType::COMPLEX_SINGLE>{}); return true;
    case ValueType::INT8:    fn(PrimAssignTag<keel::i8,  ValueType::INT8>{});    return true;
    case ValueType::INT16:   fn(PrimAssignTag<keel::i16, ValueType::INT16>{});   return true;
    case ValueType::INT32:   fn(PrimAssignTag<keel::i32, ValueType::INT32>{});   return true;
    case ValueType::INT64:   fn(PrimAssignTag<keel::i64, ValueType::INT64>{});   return true;
    case ValueType::UINT8:   fn(PrimAssignTag<keel::u8,  ValueType::UINT8>{});   return true;
    case ValueType::UINT16:  fn(PrimAssignTag<keel::u16, ValueType::UINT16>{});  return true;
    case ValueType::UINT32:  fn(PrimAssignTag<keel::u32, ValueType::UINT32>{});  return true;
    case ValueType::UINT64:  fn(PrimAssignTag<keel::u64, ValueType::UINT64>{});  return true;
    default: return false;
    }
}

// Handle assignment into an inline 1x1 logical tag (heap_ == logicalTrueTag / logicalFalseTag)
// without promoting to a heap buffer. Caller has already validated non-scalar count == total.
inline void assignInlineLogicalScalar(Value &dst, keel::usize total, const Value &rhs)
{
    if (total == 0)
        return;
    if (rhs.isComplex())
        throw numkit::Error("Complex values cannot be converted to logicals.");
    const keel::f64 dv = rhs.isScalar() ? rhs.toScalar() : elemAsDouble(rhs, total - 1);
    vm::setLogicalFast(dst, dv != 0.0);
}


} // namespace numkit
