// include/numkit/value/detail/data_buffer.hpp
#pragma once

#include <keel/atomic.h>
#include <keel/memory.h>
#include <keel/smart_ptr.h>

namespace numkit {

namespace detail {

using RefCount = keel::detail::AtomicRefCount;

inline void refInc(RefCount &r) noexcept
{
    keel::discard(keel::detail::arc_inc(r));
}

inline bool refDecIsZero(RefCount &r) noexcept
{
    return keel::detail::arc_dec(r) == 0u;
}

inline keel::i32 refLoadAcquire(const RefCount &r) noexcept
{
#if defined(_MSC_VER) && !defined(__clang__)
    return keel::as<keel::i32>(keel::detail::arc_load(r));
#else
    return keel::as<keel::i32>(__atomic_load_n(&r, __ATOMIC_ACQUIRE));
#endif
}

} // namespace detail

// ============================================================
// DataBuffer — raw memory block with atomic ref-counting
//
// Allocated via a `keel::Allocator*` passed in at construction.
// The same allocator is used for deallocation in the destructor — caller
// must keep it alive while the DataBuffer (and any cloned chain) lives.
//
// nullptr `alloc` is mapped to `keel::default_allocator()` so engine-free
// Value factories (`Value::matrix(..., nullptr)`) work out of the box.
//
// Non-owning mode: construct via the ViewTag ctor to wrap an external
// pointer without ownership; destructor will not deallocate. Used by
// Value::view() for zero-copy borrowing of caller-managed buffers.
// ============================================================
class DataBuffer
{
public:
    struct ViewTag {};
    struct SliceTag {};

    DataBuffer(keel::usize bytes, keel::Allocator *alloc = nullptr);
    /// Non-owning ctor: wraps `external` for `bytes` bytes. Destructor
    /// will not free; caller manages lifetime.
    DataBuffer(ViewTag, void *external, keel::usize bytes) noexcept;
    /// COW slice ctor: borrows `[byteOffset, byteOffset + bytes)` from owning root `backing`.
    DataBuffer(SliceTag, DataBuffer *backing, void *slicePtr, keel::usize bytes,
               keel::Allocator *alloc) noexcept;
    ~DataBuffer() noexcept;

    static DataBuffer *create(keel::usize bytes, keel::Allocator *alloc = nullptr);
    static DataBuffer *createView(void *external, keel::usize bytes);
    static DataBuffer *createSlice(DataBuffer *parent, keel::usize byteOffset,
                                   keel::usize bytes, keel::Allocator *alloc = nullptr);
    static void destroy(DataBuffer *buf) noexcept;

    DataBuffer(const DataBuffer &) = delete;
    DataBuffer &operator=(const DataBuffer &) = delete;

    void *data() noexcept { return data_; }
    const void *data() const noexcept { return data_; }
    template <typename T> T *as() noexcept { return static_cast<T *>(data_); }
    template <typename T> const T *as() const noexcept { return static_cast<const T *>(data_); }
    keel::usize bytes() const noexcept { return bytes_; }
    keel::Allocator *allocator() const noexcept { return alloc_; }
    bool owns() const noexcept { return owns_; }
    bool isSlice() const noexcept { return backing_.load(keel::MemoryOrder::Acquire) != nullptr; }
    bool hasActiveSlices() const noexcept
    {
        return activeSliceCount_.load(keel::MemoryOrder::Acquire) != 0u;
    }
    /// Materialise all active COW slice views into their own owning buffers
    /// before mutating or freeing this parent buffer in-place.
    void detachActiveSlices();

    void addRef() noexcept;
    bool release() noexcept;
    keel::i32 refCount() const noexcept;

    /// Single-threaded element borrow pinning (separate from COW `refCount_`).
    void pinBorrow() noexcept { ++borrowPinCount_; }
    void unpinBorrow() noexcept;
    [[nodiscard]] keel::u32 borrowPinCount() const noexcept { return borrowPinCount_; }
    [[nodiscard]] bool isBorrowPinned() const noexcept { return borrowPinCount_ != 0u; }

private:
    void lockSlices() noexcept;
    void unlockSlices() noexcept;
    static void releaseStructRef(DataBuffer *buf) noexcept;

    void *data_ = nullptr;
    keel::usize bytes_ = 0;
    detail::RefCount refCount_{1};
    detail::RefCount structRefs_{1};
    keel::Allocator *alloc_ = nullptr;
    keel::Atomic<DataBuffer *> backing_{nullptr};
    DataBuffer *prevSlice_ = nullptr;
    DataBuffer *nextSlice_ = nullptr;
    DataBuffer *sliceHead_ = nullptr;
    keel::Atomic<keel::u32> activeSliceCount_{0u};
    keel::u32 borrowPinCount_ = 0u;
    keel::Atomic<keel::u8> sliceLock_{0u};
    bool owns_ = true;
    bool deferredFree_ = false;
};

/// Move-only RAII guard pinning a `DataBuffer` for the lifetime of an element borrow.
class BorrowPinGuard
{
public:
    explicit BorrowPinGuard(DataBuffer *buf = nullptr) noexcept : buf_(buf)
    {
        if (buf_) buf_->pinBorrow();
    }
    ~BorrowPinGuard() noexcept { reset(); }
    BorrowPinGuard(const BorrowPinGuard &) = delete;
    BorrowPinGuard &operator=(const BorrowPinGuard &) = delete;
    BorrowPinGuard(BorrowPinGuard &&o) noexcept : buf_(o.buf_) { o.buf_ = nullptr; }
    BorrowPinGuard &operator=(BorrowPinGuard &&o) noexcept
    {
        if (this != &o) {
            reset();
            buf_ = o.buf_;
            o.buf_ = nullptr;
        }
        return *this;
    }
    void reset(DataBuffer *next = nullptr) noexcept
    {
        if (buf_) buf_->unpinBorrow();
        buf_ = next;
        if (buf_) buf_->pinBorrow();
    }
    [[nodiscard]] DataBuffer *get() const noexcept { return buf_; }
    [[nodiscard]] DataBuffer *release() noexcept
    {
        DataBuffer *b = buf_;
        buf_ = nullptr;
        return b;
    }

private:
    DataBuffer *buf_ = nullptr;
};

} // namespace numkit
