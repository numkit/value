// include/numkit/value/value_type.hpp
#pragma once

#include <keel/core.h>

namespace numkit {

// ============================================================
// ValueType — element type enum
// ============================================================
enum class ValueType : keel::u8 {
    EMPTY,
    DOUBLE,
    COMPLEX,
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
    CSL      // comma-separated list — transient value-list produced by c{:} / c{idx} /
             // s.field expansion that splicing contexts flatten. Reuses HeapObject::cellData.
};

const char *mtypeName(ValueType t);
keel::usize elementSize(ValueType t);
bool isIntegerType(ValueType t);
bool isFloatType(ValueType t); // double or single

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
