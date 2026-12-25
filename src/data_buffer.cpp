// src/data_buffer.cpp
#include <numkit/value/detail/data_buffer.hpp>
#include <numkit/value/error.hpp>

#include <new>

namespace numkit {

namespace {
constexpr keel::usize bufferAlign(keel::usize bytes) noexcept
{
    return (bytes >= keel::kSimdAlign) ? keel::kSimdAlign : keel::kDefaultAlign;
}
} // namespace

DataBuffer::DataBuffer(keel::usize bytes, keel::Allocator *alloc)
    : bytes_(bytes)
    , refCount_(1)
    , alloc_(alloc ? alloc : keel::default_allocator())
    , owns_(true)
{
    if (bytes > 0) {
        data_ = alloc_->try_alloc_bytes(bytes, bufferAlign(bytes));
        if (!data_)
            throwOutOfMemory(bytes);
    }
}

DataBuffer::DataBuffer(ViewTag, void *external, keel::usize bytes) noexcept
    : data_(external)
    , bytes_(bytes)
    , refCount_(1)
    , structRefs_(1)
    , alloc_(keel::default_allocator())
    , owns_(false)
{}

DataBuffer::DataBuffer(SliceTag, DataBuffer *backing, void *slicePtr, keel::usize bytes,
                       keel::Allocator *alloc) noexcept
    : data_(slicePtr)
    , bytes_(bytes)
    , refCount_(1)
    , structRefs_(1)
    , alloc_(alloc ? alloc : keel::default_allocator())
    , backing_(backing)
    , owns_(false)
{}

DataBuffer::~DataBuffer() noexcept
{
    if (data_ && owns_) {
        alloc_->free_bytes(data_, bytes_, bufferAlign(bytes_));
        data_ = nullptr;
    }
}

void DataBuffer::lockSlices() noexcept
{
    while (sliceLock_.exchange(1u, keel::MemoryOrder::Acquire) != 0u) {
        while (sliceLock_.load(keel::MemoryOrder::Relaxed) != 0u) {
        }
    }
}

void DataBuffer::unlockSlices() noexcept
{
    sliceLock_.store(0u, keel::MemoryOrder::Release);
}

void DataBuffer::releaseStructRef(DataBuffer *buf) noexcept
{
    if (!buf)
        return;
    if (detail::refDecIsZero(buf->structRefs_)) {
        keel::Allocator *a = buf->alloc_;
        buf->~DataBuffer();
        a->free_bytes(buf, sizeof(DataBuffer), alignof(DataBuffer));
    }
}

void DataBuffer::detachActiveSlices()
{
    if (!hasActiveSlices())
        return;
    lockSlices();
    DataBuffer *cur = sliceHead_;
    sliceHead_ = nullptr;
    activeSliceCount_.store(0u, keel::MemoryOrder::Release);
    keel::usize detachedCount = 0u;
    while (cur) {
        DataBuffer *nxt = cur->nextSlice_;
        cur->prevSlice_ = nullptr;
        cur->nextSlice_ = nullptr;
        void *newMem = nullptr;
        if (cur->bytes_ > 0) {
            newMem = cur->alloc_->try_alloc_bytes(cur->bytes_, bufferAlign(cur->bytes_));
            if (!newMem) {
                // Restore remaining list on OOM before throwing
                cur->nextSlice_ = nxt;
                if (nxt) nxt->prevSlice_ = cur;
                sliceHead_ = cur;
                keel::u32 rem = 0u;
                for (DataBuffer *p = cur; p; p = p->nextSlice_) ++rem;
                activeSliceCount_.store(rem, keel::MemoryOrder::Release);
                unlockSlices();
                for (keel::usize k = 0u; k < detachedCount; ++k)
                    releaseStructRef(this);
                throwOutOfMemory(cur->bytes_);
            }
            keel::mem_copy(newMem, cur->data_, cur->bytes_);
        }
        cur->data_ = newMem;
        cur->owns_ = true;
        cur->backing_.store(nullptr, keel::MemoryOrder::Release);
        ++detachedCount;
        cur = nxt;
    }
    unlockSlices();
    for (keel::usize k = 0u; k < detachedCount; ++k)
        releaseStructRef(this);
}

DataBuffer *DataBuffer::create(keel::usize bytes, keel::Allocator *alloc)
{
    keel::Allocator *a = alloc ? alloc : keel::default_allocator();
    void *mem = a->try_alloc_bytes(sizeof(DataBuffer), alignof(DataBuffer));
    if (!mem)
        throwOutOfMemory(sizeof(DataBuffer));
    try {
        return ::new (mem) DataBuffer(bytes, a);
    } catch (...) {
        a->free_bytes(mem, sizeof(DataBuffer), alignof(DataBuffer));
        throw;
    }
}

DataBuffer *DataBuffer::createView(void *external, keel::usize bytes)
{
    keel::Allocator *a = keel::default_allocator();
    void *mem = a->try_alloc_bytes(sizeof(DataBuffer), alignof(DataBuffer));
    if (!mem)
        throwOutOfMemory(sizeof(DataBuffer));
    return ::new (mem) DataBuffer(ViewTag{}, external, bytes);
}

DataBuffer *DataBuffer::createSlice(DataBuffer *parent, keel::usize byteOffset,
                                    keel::usize bytes, keel::Allocator *alloc)
{
    if (!parent || bytes == 0)
        return create(bytes, alloc);

    DataBuffer *root = parent->backing_.load(keel::MemoryOrder::Acquire);
    if (!root)
        root = parent;
    if (!root->owns_ || root->isBorrowPinned() || parent->isBorrowPinned()) {
        // Non-owning external view or borrow-pinned buffer: copy into owning buffer.
        DataBuffer *copyBuf = create(bytes, alloc);
        keel::mem_copy(copyBuf->data(), static_cast<const keel::u8 *>(parent->data()) + byteOffset, bytes);
        return copyBuf;
    }

    keel::Allocator *a = alloc ? alloc : root->alloc_;
    void *mem = a->try_alloc_bytes(sizeof(DataBuffer), alignof(DataBuffer));
    if (!mem)
        throwOutOfMemory(sizeof(DataBuffer));

    root->lockSlices();
    // Re-check if `parent` was materialised concurrently into its own owning buffer.
    if (parent != root && parent->backing_.load(keel::MemoryOrder::Relaxed) == nullptr) {
        root->unlockSlices();
        parent->lockSlices();
        root = parent;
    }
    void *slicePtr = static_cast<keel::u8 *>(parent->data_) + byteOffset;
    auto *s = ::new (mem) DataBuffer(SliceTag{}, root, slicePtr, bytes, a);
    s->nextSlice_ = root->sliceHead_;
    if (root->sliceHead_)
        root->sliceHead_->prevSlice_ = s;
    root->sliceHead_ = s;
    detail::refInc(root->structRefs_);
    root->activeSliceCount_.fetch_add(1u, keel::MemoryOrder::Release);
    root->unlockSlices();
    return s;
}

void DataBuffer::destroy(DataBuffer *buf) noexcept
{
    if (!buf)
        return;
    if (buf->borrowPinCount_ != 0u) {
        buf->deferredFree_ = true;
        return;
    }
    // 1. If this was a parent buffer with surviving slices, materialise them first so
    //    this parent's potentially huge memory block can be freed immediately!
    if (buf->owns_ && buf->hasActiveSlices()) {
        try {
            buf->detachActiveSlices();
        } catch (...) {
            // Best effort if OOM during teardown
        }
    }
    if (buf->data_ && buf->owns_) {
        buf->alloc_->free_bytes(buf->data_, buf->bytes_, bufferAlign(buf->bytes_));
        buf->data_ = nullptr;
        buf->owns_ = false;
    }
    // 2. If this was a slice buffer still linked to its root, unlink and drop root's structRef.
    DataBuffer *root = buf->backing_.load(keel::MemoryOrder::Acquire);
    if (root) {
        root->lockSlices();
        if (buf->backing_.load(keel::MemoryOrder::Relaxed) == root) {
            if (buf->prevSlice_)
                buf->prevSlice_->nextSlice_ = buf->nextSlice_;
            else
                root->sliceHead_ = buf->nextSlice_;
            if (buf->nextSlice_)
                buf->nextSlice_->prevSlice_ = buf->prevSlice_;
            buf->prevSlice_ = nullptr;
            buf->nextSlice_ = nullptr;
            buf->backing_.store(nullptr, keel::MemoryOrder::Release);
            root->activeSliceCount_.fetch_sub(1u, keel::MemoryOrder::Release);
            root->unlockSlices();
            releaseStructRef(root);
        } else {
            root->unlockSlices();
        }
    }
    releaseStructRef(buf);
}

void DataBuffer::addRef() noexcept
{
    detail::refInc(refCount_);
}

bool DataBuffer::release() noexcept
{
    return detail::refDecIsZero(refCount_);
}

keel::i32 DataBuffer::refCount() const noexcept
{
    return detail::refLoadAcquire(refCount_);
}

void DataBuffer::unpinBorrow() noexcept
{
    KEEL_ASSERT(borrowPinCount_ > 0u);
    if (--borrowPinCount_ == 0u && deferredFree_) {
        deferredFree_ = false;
        DataBuffer::destroy(this);
    }
}

} // namespace numkit
