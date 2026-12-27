// include/numkit/value/detail/heap_object.hpp
#pragma once

#include <numkit/value/detail/data_buffer.hpp>
#include <numkit/value/dims.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

#include <keel/array.h>
#include <keel/hash_map.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <new>

namespace numkit {

struct ObjectState;   // OBJECT instance state (see object.hpp); held by keel::Arc
struct NativePayload; // Native builtin payload (see object.hpp); held by keel::Arc
struct SparseData;    // CSC sparse storage (see sparse_ops.hpp); owned by HeapObject

void destroySparseData(SparseData *sp, keel::Allocator *alloc) noexcept;
SparseData *cloneSparseData(const SparseData *sp, keel::Allocator *alloc);

/// Active storage representation held inside a `HeapObject` union.
enum class StorageKind : keel::u8 {
    Dense = 0,
    Sparse,
    Cell,       // ValueType::CELL, ValueType::STRING, ValueType::CSL
    Struct,     // ValueType::STRUCT
    Object,     // ValueType::OBJECT
    FuncHandle, // ValueType::FUNC_HANDLE
};

struct DensePayload {
    DataBuffer *buffer = nullptr;
    keel::usize appendCapacity = 0u;
};

struct SparsePayload {
    SparseData *data = nullptr;
};

struct CellPayload {
    keel::Array<Value> items;
    explicit CellPayload(keel::Allocator *a) noexcept : items(a) {}
};

struct StructPayload {
    keel::Array<keel::HashMap<keel::String, Value>> elems;
    keel::Array<keel::String> fieldOrder;
    explicit StructPayload(keel::Allocator *a) noexcept : elems(a), fieldOrder(a) {}
};

struct ObjectPayload {
    keel::String className;
    keel::Array<keel::Arc<ObjectState>> states;
    keel::Arc<NativePayload> meta;
    bool isHandle = false;
    explicit ObjectPayload(keel::Allocator *a) noexcept : className(a), states(a) {}
};

struct FuncHandlePayload {
    keel::String name;
    keel::String source;
    keel::Array<Value> captures;
    explicit FuncHandlePayload(keel::Allocator *a) noexcept
        : name(a)
        , source(a)
        , captures(a)
    {}
};

// ============================================================
// HeapObject — ref-counted discriminated union for non-scalar values
//
// Holds dense buffers, sparse matrices, cells/strings/CSLs, structs,
// class instances, or function handles with strict single-arm storage.
// ============================================================
struct HeapObject
{
    detail::RefCount refCount{1};
    ValueType type = ValueType::EMPTY;
    StorageKind kind = StorageKind::Dense;
    bool isRankedMatrix = false;
    keel::u8 explicitRank = 0u;
    Dims dims;
    keel::Allocator *alloc = nullptr; // immutable after creation; outlives HeapObject

    HeapObject(StorageKind k, ValueType t, keel::Allocator *a = nullptr) noexcept;
    ~HeapObject() noexcept;

    HeapObject(const HeapObject &) = delete;
    HeapObject &operator=(const HeapObject &) = delete;

    static HeapObject *create(StorageKind k, ValueType t, keel::Allocator *alloc = nullptr);
    static HeapObject *createDense(ValueType t, keel::Allocator *alloc = nullptr)
    {
        return create(StorageKind::Dense, t, alloc);
    }
    static void destroy(HeapObject *h) noexcept;

    [[nodiscard]] bool isDense() const noexcept { return kind == StorageKind::Dense; }
    [[nodiscard]] bool isSparseStorage() const noexcept { return kind == StorageKind::Sparse; }
    [[nodiscard]] DataBuffer *denseBufferOrNull() const noexcept
    {
        return (kind == StorageKind::Dense) ? dense_.buffer : nullptr;
    }

    [[nodiscard]] DensePayload &dense() noexcept { return dense_; }
    [[nodiscard]] const DensePayload &dense() const noexcept { return dense_; }
    [[nodiscard]] SparsePayload &sparse() noexcept { return sparse_; }
    [[nodiscard]] const SparsePayload &sparse() const noexcept { return sparse_; }
    [[nodiscard]] CellPayload &cells() noexcept { return cells_; }
    [[nodiscard]] const CellPayload &cells() const noexcept { return cells_; }
    [[nodiscard]] StructPayload &structs() noexcept { return structs_; }
    [[nodiscard]] const StructPayload &structs() const noexcept { return structs_; }
    [[nodiscard]] ObjectPayload &object() noexcept { return object_; }
    [[nodiscard]] const ObjectPayload &object() const noexcept { return object_; }
    [[nodiscard]] FuncHandlePayload &funcHandle() noexcept { return func_; }
    [[nodiscard]] const FuncHandlePayload &funcHandle() const noexcept { return func_; }

    void addRef() noexcept { detail::refInc(refCount); }
    bool release() noexcept { return detail::refDecIsZero(refCount); }
    keel::i32 loadRefCount() const noexcept { return detail::refLoadAcquire(refCount); }

    // Deep clone for COW
    HeapObject *clone() const;

private:
    union {
        DensePayload dense_;
        SparsePayload sparse_;
        CellPayload cells_;
        StructPayload structs_;
        ObjectPayload object_;
        FuncHandlePayload func_;
    };
};

class HeapGuard
{
public:
    explicit HeapGuard(HeapObject *h = nullptr) noexcept : h_(h) {}
    ~HeapGuard() noexcept { HeapObject::destroy(h_); }

    HeapGuard(const HeapGuard &) = delete;
    HeapGuard &operator=(const HeapGuard &) = delete;

    HeapObject *get() const noexcept { return h_; }
    HeapObject *operator->() const noexcept { return h_; }
    HeapObject *release() noexcept
    {
        HeapObject *p = h_;
        h_ = nullptr;
        return p;
    }

private:
    HeapObject *h_ = nullptr;
};

} // namespace numkit
