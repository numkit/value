#pragma once

#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/dims.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/detail/heap_object.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/vm_fast.hpp>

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
        return v.data<keel::c64>()[idx];
    case ValueType::COMPLEX_SINGLE:
    case ValueType::DOUBLE:
    case ValueType::LOGICAL:
    case ValueType::CHAR:
    case ValueType::SINGLE:
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
        return elemAsComplex(v, idx);
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as complex from type '{}'",
                                   mtypeName(v.type())).c_str());
    }
}

struct ValueInternalAccess
{
    [[nodiscard]] static HeapObject *heap(const Value &v) noexcept { return v.heap_; }
    [[nodiscard]] static HeapObject *&heapMut(Value &v) noexcept { return v.heap_; }
    [[nodiscard]] static keel::f64 scalar(const Value &v) noexcept { return v.scalar_.f64Val; }
    [[nodiscard]] static keel::f64 &scalarMut(Value &v) noexcept { return v.scalar_.f64Val; }
    [[nodiscard]] static bool isHeap(const Value &v) noexcept { return v.isHeap(); }
    [[nodiscard]] static bool isTag(const Value &v) noexcept { return v.isTag(); }
    [[nodiscard]] static bool isInlineScalarTag(const Value &v) noexcept { return v.isInlineScalarTag(); }
    [[nodiscard]] static Value fromHeap(HeapObject *h) noexcept { Value v; v.heap_ = h; return v; }
    static void detach(Value &v) { v.detach(); }
    static bool promoteInlineScalarToHeap(Value &v, keel::Allocator *mr = nullptr) { return v.promoteInlineScalarToHeap(mr); }
    static void releaseHeap(Value &v) noexcept { v.releaseHeap(); }
    [[nodiscard]] static HeapObject *emptyTag() noexcept { return Value::emptyTag(); }
    [[nodiscard]] static HeapObject *deletedTag() noexcept { return Value::deletedTag(); }
    [[nodiscard]] static HeapObject *noneTag() noexcept { return Value::noneTag(); }
    [[nodiscard]] static HeapObject *logicalTrueTag() noexcept { return Value::logicalTrueTag(); }
    [[nodiscard]] static HeapObject *logicalFalseTag() noexcept { return Value::logicalFalseTag(); }
    [[nodiscard]] static Value concatStructs(const Value *elems, keel::usize count, bool vertical,
                                             keel::Allocator *alloc);
    [[nodiscard]] static Value concatObjects(const Value *elems, keel::usize count, bool vertical,
                                             keel::Allocator *alloc);
};

inline keel::c32 readElemAsComplexSingle(const Value &v, keel::usize idx)
{
    if (v.type() == ValueType::COMPLEX_SINGLE)
        return v.data<keel::c32>()[idx];
    const keel::c64 c = readElemAsComplex(v, idx);
    return keel::c32(keel::as<keel::f32>(c.real()), keel::as<keel::f32>(c.imag()));
}

} // namespace numkit
