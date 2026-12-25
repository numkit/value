// include/numkit/value/value_type.hpp
#pragma once

#include <keel/core.h>
#include <keel/ref.h>

namespace numkit {

// ============================================================
// ValueType — element type enum
// ============================================================
enum class ValueType : keel::u8 {
    EMPTY,
    DOUBLE,
    COMPLEX,
    COMPLEX_SINGLE,
    LOGICAL,
    CHAR,
    CELL,
    STRUCT,
    FUNC_HANDLE,
    INT8,
    INT16,
    INT32,
    INT64,
    UINT8,
    UINT16,
    UINT32,
    UINT64,
    SINGLE,
    STRING,
    OBJECT,  // class instance (builtin or user classdef)
    CSL,     // comma-separated list — transient value-list produced by c{:} / c{idx} /
             // s.field expansion that splicing contexts flatten. Reuses HeapObject::cellData.
    NONE     // `.nk` explicit `none` value (`isNone() == true`, `isEmpty() == false`).
};

[[nodiscard]] keel::StringRef mtypeName(ValueType t) noexcept;
keel::usize elementSize(ValueType t);
bool isIntegerType(ValueType t);
bool isFloatType(ValueType t); // double or single

[[nodiscard]] constexpr bool isSignedIntegerType(ValueType t) noexcept
{
    return t == ValueType::INT8 || t == ValueType::INT16
        || t == ValueType::INT32 || t == ValueType::INT64;
}

[[nodiscard]] constexpr bool isUnsignedIntegerType(ValueType t) noexcept
{
    return t == ValueType::UINT8 || t == ValueType::UINT16
        || t == ValueType::UINT32 || t == ValueType::UINT64;
}

/// Bit width (8, 16, 32, 64) for integer `ValueType`, or 0 if `t` is not an integer type.
[[nodiscard]] constexpr keel::usize intBitWidth(ValueType t) noexcept
{
    switch (t) {
    case ValueType::INT8:   case ValueType::UINT8:  return 8u;
    case ValueType::INT16:  case ValueType::UINT16: return 16u;
    case ValueType::INT32:  case ValueType::UINT32: return 32u;
    case ValueType::INT64:  case ValueType::UINT64: return 64u;
    default:                                        return 0u;
    }
}

/// Smallest integer `ValueType` capable of holding `bits` bits (`<=8`, `<=16`, `<=32`, else 64).
[[nodiscard]] constexpr ValueType intTypeForBits(keel::usize bits, bool isSigned) noexcept
{
    if (isSigned) {
        if (bits <= 8u)  return ValueType::INT8;
        if (bits <= 16u) return ValueType::INT16;
        if (bits <= 32u) return ValueType::INT32;
        return ValueType::INT64;
    }
    if (bits <= 8u)  return ValueType::UINT8;
    if (bits <= 16u) return ValueType::UINT16;
    if (bits <= 32u) return ValueType::UINT32;
    return ValueType::UINT64;
}

/// Return `[lo, hi]` representable double bounds for integer `ValueType` `t`; false if not integer.
inline bool tryIntTypeRange(ValueType t, keel::f64 &lo, keel::f64 &hi) noexcept
{
    switch (t) {
    case ValueType::INT8:   lo = -128.0;                hi = 127.0;                 return true;
    case ValueType::INT16:  lo = -32768.0;              hi = 32767.0;               return true;
    case ValueType::INT32:  lo = -2147483648.0;         hi = 2147483647.0;          return true;
    case ValueType::INT64:  lo = -9223372036854775808.0; hi = 9223372036854775807.0; return true;
    case ValueType::UINT8:  lo = 0.0;                   hi = 255.0;                 return true;
    case ValueType::UINT16: lo = 0.0;                   hi = 65535.0;               return true;
    case ValueType::UINT32: lo = 0.0;                   hi = 4294967295.0;          return true;
    case ValueType::UINT64: lo = 0.0;                   hi = 18446744073709551615.0; return true;
    default:                lo = 0.0;                   hi = 0.0;                   return false;
    }
}

} // namespace numkit
