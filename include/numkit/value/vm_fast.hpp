// include/numkit/value/vm_fast.hpp
//
// Inline hot-path accessors for the bytecode VM, fusion kernels, and internal
// value indexing routines. Isolated from <numkit/value/value.hpp> so general
// L1/L2 toolboxes do not parse HeapObject/DataBuffer internals.
#pragma once

#include <keel/core.h>

#include <numkit/value/detail/heap_object.hpp>
#include <numkit/value/value.hpp>

namespace numkit {

/// Friend bridge giving `numkit::vm` inline access to `Value`'s 16-byte tagged representation.
struct VmValueAccess
{
    static const HeapObject *heapPtr(const Value &v) noexcept { return v.heap_; }
    static HeapObject *&heapRef(Value &v) noexcept { return v.heap_; }
    static keel::f64 scalar(const Value &v) noexcept { return v.scalar_.f64Val; }
    static keel::f64 &scalarRef(Value &v) noexcept { return v.scalar_.f64Val; }
    static void clearScalarBits(Value &v) noexcept { v.scalar_.bits = 0ULL; }
    static bool isHeap(const Value &v) noexcept { return v.isHeap(); }
    static HeapObject *logicalTrueTag() noexcept { return Value::logicalTrueTag(); }
    static HeapObject *logicalFalseTag() noexcept { return Value::logicalFalseTag(); }
    static void releaseHeap(Value &v) noexcept { v.releaseHeap(); }
    static void detach(Value &v) { v.detach(); }
};

namespace vm {

[[nodiscard]] inline bool isDoubleScalar(const Value &v) noexcept
{
    return VmValueAccess::heapPtr(v) == nullptr;
}

[[nodiscard]] inline keel::f64 scalarVal(const Value &v) noexcept
{
    return VmValueAccess::scalar(v);
}

inline void setScalarVal(Value &v, keel::f64 val) noexcept
{
    VmValueAccess::releaseHeap(v);
    VmValueAccess::scalarRef(v) = val;
    VmValueAccess::heapRef(v) = nullptr;
}

inline void setScalarFast(Value &v, keel::f64 val) noexcept
{
    if (VmValueAccess::isHeap(v))
        VmValueAccess::releaseHeap(v);
    VmValueAccess::scalarRef(v) = val;
    VmValueAccess::heapRef(v) = nullptr;
}

inline void setLogicalFast(Value &v, bool val) noexcept
{
    if (VmValueAccess::isHeap(v))
        VmValueAccess::releaseHeap(v);
    VmValueAccess::clearScalarBits(v);
    VmValueAccess::heapRef(v) =
        val ? VmValueAccess::logicalTrueTag() : VmValueAccess::logicalFalseTag();
}

[[nodiscard]] inline bool isLogicalScalar(const Value &v) noexcept
{
    const HeapObject *h = VmValueAccess::heapPtr(v);
    return h == VmValueAccess::logicalTrueTag() || h == VmValueAccess::logicalFalseTag();
}

[[nodiscard]] inline bool isLogicalTrue(const Value &v) noexcept
{
    return VmValueAccess::heapPtr(v) == VmValueAccess::logicalTrueTag();
}

[[nodiscard]] inline bool isLogicalFalse(const Value &v) noexcept
{
    return VmValueAccess::heapPtr(v) == VmValueAccess::logicalFalseTag();
}

[[nodiscard]] inline keel::f64 fastScalarVal(const Value &v) noexcept
{
    const HeapObject *h = VmValueAccess::heapPtr(v);
    if (h == nullptr)
        return VmValueAccess::scalar(v);
    return h == VmValueAccess::logicalTrueTag() ? 1.0 : 0.0;
}

[[nodiscard]] inline bool hasHeap(const Value &v) noexcept
{
    return VmValueAccess::isHeap(v);
}

[[nodiscard]] inline bool isHeapDouble(const Value &v) noexcept
{
    if (!VmValueAccess::isHeap(v))
        return false;
    const HeapObject *h = VmValueAccess::heapPtr(v);
    return h->type == ValueType::DOUBLE && h->isDense();
}

[[nodiscard]] inline bool isHeapType(const Value &v, ValueType vt) noexcept
{
    if (!VmValueAccess::isHeap(v))
        return false;
    const HeapObject *h = VmValueAccess::heapPtr(v);
    return h->type == vt && h->isDense();
}

[[nodiscard]] inline const Dims &heapDims(const Value &v) noexcept
{
    return VmValueAccess::heapPtr(v)->dims;
}

[[nodiscard]] inline keel::i32 heapRefCount(const Value &v) noexcept
{
    if (!VmValueAccess::isHeap(v))
        return 1;
    const HeapObject *h = VmValueAccess::heapPtr(v);
    const keel::i32 rc = h->loadRefCount();
    if (rc > 1)
        return rc;
    if (h->isDense() && h->dense().buffer
        && (!h->dense().buffer->owns() || h->dense().buffer->refCount() > 1
            || h->dense().buffer->isBorrowPinned()))
        return 2;
    return 1;
}

[[nodiscard]] inline const keel::f64 *doubleDataFast(const Value &v) noexcept
{
    return VmValueAccess::heapPtr(v)->dense().buffer->as<keel::f64>();
}

[[nodiscard]] inline keel::f64 *doubleDataMutFast(Value &v)
{
    HeapObject *h = VmValueAccess::heapRef(v);
    if (h->loadRefCount() == 1
        && h->dense().buffer && h->dense().buffer->owns()
        && h->dense().buffer->refCount() == 1
        && !h->dense().buffer->hasActiveSlices()
        && !h->dense().buffer->isBorrowPinned())
        return h->dense().buffer->as<keel::f64>();
    VmValueAccess::detach(v);
    return VmValueAccess::heapRef(v)->dense().buffer->as<keel::f64>();
}

inline void swapHeapBufferUnchecked(Value &a, Value &b) noexcept
{
    HeapObject *ha = VmValueAccess::heapRef(a);
    HeapObject *hb = VmValueAccess::heapRef(b);
    DataBuffer *tmp = ha->dense().buffer;
    ha->dense().buffer = hb->dense().buffer;
    hb->dense().buffer = tmp;
    const keel::usize capTmp = ha->dense().appendCapacity;
    ha->dense().appendCapacity = hb->dense().appendCapacity;
    hb->dense().appendCapacity = capTmp;
}

} // namespace vm

} // namespace numkit
