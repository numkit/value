#pragma once

#include <numkit/value/dims.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/heap_object.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>

#include <keel/algo.h>
#include <keel/bits.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/small_array.h>
#include <keel/string.h>
#include <keel/thread_pool.h>

namespace numkit {

inline keel::usize checkedMulSize(keel::usize a, keel::usize b)
{
    const auto out = keel::checked_mul(a, b);
    if (!out)
        throw numkit::Error("Maximum variable size allowed by the program is exceeded");
    return *out;
}

inline keel::usize checkedMulDims(const keel::usize *dims, keel::i32 nd)
{
    keel::usize total = 1;
    for (keel::i32 i = 0; i < nd; ++i)
        total = checkedMulSize(total, dims[i]);
    return total;
}

template <typename T>
inline T roundSaturateInt(keel::f64 v) noexcept
{
    return keel::round_sat<T>(v);
}

inline char doubleToCharSafe(keel::f64 v) noexcept
{
    return keel::as<char>(keel::round_sat<keel::u8>(v));
}

inline bool isContiguousSubscript(const keel::usize *idx, keel::usize count) noexcept
{
    if (idx == nullptr || count <= 1)
        return true;
    const keel::usize base = idx[0];
    if (idx[count - 1] != base + (count - 1))
        return false;
    for (keel::usize i = 1; i < count; ++i) {
        if (idx[i] != base + i)
            return false;
    }
    return true;
}

inline keel::usize subIdx(const keel::usize *idx, keel::usize k) noexcept
{
    return idx ? idx[k] : k;
}

inline keel::c64 readElemAsComplex(const Value &v, keel::usize idx)
{
    switch (v.type()) {
    case ValueType::COMPLEX:
        return v.complexData()[idx];
    case ValueType::DOUBLE:
    case ValueType::LOGICAL:
    case ValueType::CHAR:
    case ValueType::SINGLE:
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
        return keel::c64(v.elemAsDouble(idx), 0.0);
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as complex from type '{}'",
                                   mtypeName(v.type())).c_str());
    }
}

inline keel::u8 readElemAsLogical(const Value &v, keel::usize idx)
{
    switch (v.type()) {
    case ValueType::LOGICAL:
        return v.logicalData()[idx];
    case ValueType::DOUBLE:
    case ValueType::CHAR:
    case ValueType::SINGLE:
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
        return v.elemAsDouble(idx) != 0.0 ? 1 : 0;
    case ValueType::COMPLEX:
        return (v.complexData()[idx] != keel::c64(0.0, 0.0)) ? 1 : 0;
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as logical from type '{}'",
                                   mtypeName(v.type())).c_str());
    }
}

inline Value allocMatrixForDimsUninit(const Dims &d, ValueType vt, keel::Allocator *mr)
{
    if (d.ndim() <= 2)
        return Value::matrixUninit(d.rows(), d.cols(), vt, mr);
    if (d.ndim() == 3)
        return Value::matrix3dUninit(d.rows(), d.cols(), d.pages(), vt, mr);
    keel::usize buf[Dims::kMaxRank];
    const keel::i32 nd = d.ndim();
    for (keel::i32 i = 0; i < nd; ++i)
        buf[i] = d.dim(i);
    return Value::matrixNDUninit(buf, nd, vt, mr);
}

} // namespace numkit
