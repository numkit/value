// src/dims.cpp
#include <numkit/value/dims.hpp>
#include <numkit/value/error.hpp>

#include <keel/format.h>
#include <keel/memory.h>

#include <new>

namespace numkit {

Dims::Dims() : heap_(nullptr), nd_(2)
{
    inline_[0] = 0;
    inline_[1] = 0;
    inline_[2] = 1;
    inline_[3] = 1;
}

Dims::Dims(keel::usize r, keel::usize c) : heap_(nullptr), nd_(2)
{
    inline_[0] = r;
    inline_[1] = c;
    inline_[2] = 1;
    inline_[3] = 1;
}

Dims::Dims(keel::usize r, keel::usize c, keel::usize p) : heap_(nullptr), nd_(p == 1u ? 2 : 3)
{
    inline_[0] = r;
    inline_[1] = c;
    inline_[2] = p;
    inline_[3] = 1;
}

Dims::Dims(const keel::usize *dims, keel::i32 nd) : heap_(nullptr)
{
    setND(dims, nd);
}

void Dims::setND(const keel::usize *dims, keel::i32 nd)
{
    while (nd > 2 && dims[nd - 1] == 1u)
        --nd;
    if (nd < 1) nd = 1;
    if (nd > kMaxRank)
        throw numkit::Error(
            keel::format_fixed<96>("Maximum array dimensionality ({}) exceeded", kMaxRank).c_str());
    nd_ = keel::as<keel::u8>(nd);
    for (keel::i32 i = 0; i < kInlineCap; ++i)
        inline_[i] = (i < nd) ? dims[i] : 1;
    if (nd > kInlineCap) {
        const keel::usize extra = keel::as<keel::usize>(nd - kInlineCap);
        heap_ = keel::default_allocator()->try_alloc_array<keel::usize>(extra);
        if (!heap_)
            throwOutOfMemory(extra * sizeof(keel::usize));
        keel::mem_copy(heap_, dims + kInlineCap, extra * sizeof(keel::usize));
    }
}

void Dims::freeHeap() noexcept
{
    if (heap_) {
        const keel::usize extra = keel::as<keel::usize>(nd_ - kInlineCap);
        keel::default_allocator()->free_array(heap_, extra);
        heap_ = nullptr;
    }
}

Dims::Dims(const Dims &o) : heap_(nullptr), nd_(o.nd_)
{
    keel::mem_copy(inline_, o.inline_, sizeof(inline_));
    if (o.heap_) {
        const keel::usize extra = keel::as<keel::usize>(nd_ - kInlineCap);
        heap_ = keel::default_allocator()->try_alloc_array<keel::usize>(extra);
        if (!heap_)
            throwOutOfMemory(extra * sizeof(keel::usize));
        keel::mem_copy(heap_, o.heap_, extra * sizeof(keel::usize));
    }
}

Dims::Dims(Dims &&o) noexcept : heap_(o.heap_), nd_(o.nd_)
{
    keel::mem_copy(inline_, o.inline_, sizeof(inline_));
    o.heap_ = nullptr;
}

Dims &Dims::operator=(const Dims &o)
{
    if (this == &o) return *this;
    freeHeap();
    nd_ = o.nd_;
    keel::mem_copy(inline_, o.inline_, sizeof(inline_));
    if (o.heap_) {
        const keel::usize extra = keel::as<keel::usize>(nd_ - kInlineCap);
        heap_ = keel::default_allocator()->try_alloc_array<keel::usize>(extra);
        if (!heap_)
            throwOutOfMemory(extra * sizeof(keel::usize));
        keel::mem_copy(heap_, o.heap_, extra * sizeof(keel::usize));
    }
    return *this;
}

Dims &Dims::operator=(Dims &&o) noexcept
{
    if (this == &o) return *this;
    freeHeap();
    nd_     = o.nd_;
    keel::mem_copy(inline_, o.inline_, sizeof(inline_));
    heap_   = o.heap_;
    o.heap_ = nullptr;
    return *this;
}

Dims::~Dims()
{
    freeHeap();
}

keel::usize Dims::sub2indChecked(keel::usize r, keel::usize c) const
{
    if (r >= inline_[0] || c >= inline_[1])
        throw numkit::Error(
            keel::format_fixed<96>("Index ({},{}) exceeds dimensions", r + 1, c + 1).c_str());
    return c * inline_[0] + r;
}

keel::usize Dims::sub2indChecked(keel::usize r, keel::usize c, keel::usize p) const
{
    if (r >= inline_[0] || c >= inline_[1] || p >= inline_[2])
        throw numkit::Error("Index exceeds dimensions");
    return p * inline_[0] * inline_[1] + c * inline_[0] + r;
}

bool Dims::operator==(const Dims &o) const noexcept
{
    if (!keel::mem_eq(inline_, o.inline_, sizeof(inline_)))
        return false;
    const keel::i32 n = keel::max(keel::as<keel::i32>(nd_), keel::as<keel::i32>(o.nd_));
    for (keel::i32 i = kInlineCap; i < n; ++i)
        if (dim(i) != o.dim(i)) return false;
    return true;
}

keel::String Dims::toString(keel::Allocator *alloc) const
{
    keel::String s(alloc);
    keel::format_into(s, "{}", dim(0));
    const keel::i32 n = keel::as<keel::i32>(nd_);
    for (keel::i32 k = 1; k < n; ++k)
        keel::format_into(s, "x{}", dim(k));
    return s;
}

keel::i32 Dims::firstNonSingletonDim() const noexcept
{
    const keel::i32 n = ndim();
    for (keel::i32 k = 0; k < n; ++k) {
        if (dim(k) != 1u) return k + 1;
    }
    return 1;
}

keel::usize Dims::firstNonSingletonExtent() const noexcept
{
    const keel::i32 n = ndim();
    for (keel::i32 k = 0; k < n; ++k) {
        if (dim(k) != 1u) return dim(k);
    }
    return numel();
}

keel::usize Dims::trailingProduct(keel::i32 fromDim0Based) const noexcept
{
    const keel::i32 start = keel::max<keel::i32>(0, fromDim0Based);
    const keel::i32 n = ndim();
    keel::usize p = 1u;
    for (keel::i32 k = start; k < n; ++k) {
        p *= dim(k);
    }
    return p;
}

void Dims::toPaddedArray(keel::MutArrayRef<keel::usize> dst, keel::usize pad) const noexcept
{
    const keel::i32 n = ndim();
    for (keel::usize i = 0u; i < dst.size(); ++i) {
        const keel::i32 idx = keel::as<keel::i32>(i);
        dst[i] = (idx < n) ? dim(idx) : pad;
    }
}

Dims Dims::withDim(keel::i32 dim0Based, keel::usize newExtent) const
{
    const keel::i32 rank = keel::max<keel::i32>(dim0Based + 1, ndim());
    if (rank < 1 || rank > kMaxRank)
        throw numkit::Error("Dimensions exceed maximum supported rank");
    keel::usize buf[kMaxRank];
    toPaddedArray(keel::MutArrayRef<keel::usize>(buf, keel::as<keel::usize>(rank)), 1u);
    buf[dim0Based] = newExtent;
    return Dims(buf, rank);
}

Dims Dims::withLeadingDims(keel::ArrayRef<keel::usize> prefix) const
{
    const keel::i32 prefN = keel::as<keel::i32>(prefix.size());
    const keel::i32 rank = keel::max<keel::i32>(ndim(), prefN);
    if (rank < 1 || rank > kMaxRank)
        throw numkit::Error("Dimensions exceed maximum supported rank");
    keel::usize buf[kMaxRank];
    toPaddedArray(keel::MutArrayRef<keel::usize>(buf, keel::as<keel::usize>(rank)), 1u);
    for (keel::usize i = 0u; i < prefix.size(); ++i) {
        buf[i] = prefix[i];
    }
    return Dims(buf, rank);
}

Dims Dims::replaceLeading2(keel::usize d0, keel::usize d1) const
{
    const keel::i32 rank = keel::max<keel::i32>(2, ndim());
    keel::usize buf[kMaxRank];
    toPaddedArray(keel::MutArrayRef<keel::usize>(buf, keel::as<keel::usize>(rank)), 1u);
    buf[0] = d0;
    buf[1] = d1;
    return Dims(buf, rank);
}

} // namespace numkit
