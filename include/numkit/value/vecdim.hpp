#pragma once
// include/numkit/value/vecdim.hpp
//
// Canonical vecdim machinery shared across all reduction families.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value.hpp>

namespace numkit::vecdim {

using DimSet = keel::SmallArray<keel::i32, 8>;

/// Parse the VECTOR form of a dim slot into unique positive integers.
inline DimSet parseDimSet(const Value &a, keel::StringRef fn)
{
    if (!a.dims().isVector()) {
        throw Error(keel::format("{}: dimension argument must be a "
                                 "scalar or a vector of unique positive integers "
                                 "(argument is {}).",
                                 fn, a.dims().toString()),
                    0, 0, fn, "",
                    keel::format_small<96>("numkit:{}:dimNotVector", fn));
    }
    auto scratch = keel::get_scratch();
    const auto av = coerce::viewDouble(a, scratch);
    DimSet set;
    set.reserve(av.size());
    for (keel::f64 v : av)
        set.push_back(argcheck::dimArg(v, fn));
    DimSet sorted = set.clone();
    keel::sort(sorted.begin(), sorted.end());
    for (keel::usize i = 1u; i < sorted.size(); ++i) {
        if (sorted[i] == sorted[i - 1u]) {
            throw Error(keel::format("{}: dimension vector entries "
                                     "must be unique ({} repeats).",
                                     fn, sorted[i]),
                        0, 0, fn, "",
                        keel::format_small<96>("numkit:{}:dimNotUnique", fn));
        }
    }
    return set;
}

/// Real rank of `x` per reference semantics: every array is at least 2-D.
inline keel::i32 realRank(const Value &x) noexcept
{
    return keel::max(2, x.dims().ndim());
}

/// True when every real dimension of `x` is listed in `set`.
inline bool coversAllDims(keel::ArrayRef<keel::i32> set, const Value &x)
{
    const keel::i32 rank = realRank(x);
    keel::SmallArray<char, 16> seen(keel::as<keel::usize>(rank) + 1u, '\0');
    for (keel::i32 d : set) {
        if (d <= rank)
            seen[keel::as<keel::usize>(d)] = 1;
    }
    for (keel::i32 d = 1; d <= rank; ++d) {
        if (!seen[keel::as<keel::usize>(d)])
            return false;
    }
    return true;
}

/// Collapse the listed dims into one trailing reduction dim. Type-preserving.
inline Value collapseDims(const Value &x, keel::ArrayRef<keel::i32> set,
                          keel::Allocator *mr)
{
    const keel::i32 nd = x.dims().ndim();
    keel::SmallArray<char, 16> listed(keel::as<keel::usize>(nd) + 1u, '\0');
    for (keel::i32 d : set) {
        if (d <= nd)
            listed[keel::as<keel::usize>(d)] = 1;
    }
    DimSet order;
    order.reserve(keel::as<keel::usize>(nd));
    keel::usize red = 1u;
    for (keel::i32 d = 1; d <= nd; ++d) {
        if (!listed[keel::as<keel::usize>(d)])
            order.push_back(d);
    }
    for (keel::i32 d = 1; d <= nd; ++d) {
        if (listed[keel::as<keel::usize>(d)]) {
            red *= x.dims().dim(d - 1);
            order.push_back(d);
        }
    }
    bool isIdentity = true;
    for (keel::usize i = 0u; i < order.size(); ++i) {
        if (order[i] != keel::as<keel::i32>(i + 1u)) {
            isIdentity = false;
            break;
        }
    }
    keel::SmallArray<keel::usize, 8> shape;
    for (keel::i32 d = 1; d <= nd; ++d) {
        if (!listed[keel::as<keel::usize>(d)])
            shape.push_back(x.dims().dim(d - 1));
    }
    if (shape.empty())
        shape.push_back(1u);
    shape.push_back(red);
    if (isIdentity)
        return numkit::reshapeDims(x, Dims(shape.data(), keel::as<keel::i32>(shape.size())), mr);
    Value p = numkit::permute(x, keel::ArrayRef<keel::i32>(order.data(), order.size()), mr);
    return numkit::reshapeDims(p, Dims(shape.data(), keel::as<keel::i32>(shape.size())), mr);
}

/// Zero-copy collapse when all active listed dims form one contiguous dim interval.
/// Returns an unset Value when a physical transpose/permute is genuinely required.
inline Value tryCollapseContiguous(const Value &x, keel::ArrayRef<keel::i32> set,
                                  keel::i32 &outRedDim, keel::Allocator *mr)
{
    const keel::i32 nd = x.dims().ndim();
    keel::i32 dLo = nd + 1;
    keel::i32 dHi = 0;
    keel::SmallArray<char, 16> listed(keel::as<keel::usize>(nd) + 1u, '\0');
    for (keel::i32 d : set) {
        if (d >= 1 && d <= nd) {
            listed[keel::as<keel::usize>(d)] = 1;
            if (d < dLo) dLo = d;
            if (d > dHi) dHi = d;
        }
    }
    if (dLo > dHi)
        return Value();

    for (keel::i32 d = dLo; d <= dHi; ++d) {
        if (!listed[keel::as<keel::usize>(d)] && x.dims().dim(d - 1) != 1u)
            return Value();
    }

    keel::usize red = 1u;
    keel::SmallArray<keel::usize, 8> shape;
    for (keel::i32 d = 1; d < dLo; ++d)
        shape.push_back(x.dims().dim(d - 1));
    for (keel::i32 d = dLo; d <= dHi; ++d)
        red *= x.dims().dim(d - 1);
    outRedDim = keel::as<keel::i32>(shape.size()) + 1;
    shape.push_back(red);
    for (keel::i32 d = dHi + 1; d <= nd; ++d)
        shape.push_back(x.dims().dim(d - 1));
    while (shape.size() < 2u)
        shape.push_back(1u);
    return reshapeDims(x, Dims(shape.data(), keel::as<keel::i32>(shape.size())), mr);
}

/// Reshape a reduction result of the collapsed array back to the position-preserving output shape.
inline Value expandReduced(Value reduced, const Value &x, keel::ArrayRef<keel::i32> set,
                           keel::Allocator *mr)
{
    const keel::i32 nd = x.dims().ndim();
    keel::SmallArray<char, 16> listed(keel::as<keel::usize>(nd) + 1u, '\0');
    for (keel::i32 d : set) {
        if (d <= nd)
            listed[keel::as<keel::usize>(d)] = 1;
    }
    keel::SmallArray<keel::usize, 8> shape;
    for (keel::i32 d = 1; d <= nd; ++d)
        shape.push_back(listed[keel::as<keel::usize>(d)] ? 1u : x.dims().dim(d - 1));
    while (shape.size() > 2u && shape.back() == 1u)
        shape.pop_back();
    if (shape.size() == 1u)
        shape.push_back(1u);
    return numkit::reshapeDims(reduced, Dims(shape.data(), keel::as<keel::i32>(shape.size())), mr);
}

/// Parse a dim slot that accepts a positive integer scalar, a vecdim vector, or `'all'`.
inline void parseDimSlot(const Value &x, const Value &a, keel::StringRef fn,
                         keel::i32 &dim, DimSet &vecdimSet)
{
    dim = 0;
    vecdimSet.clear();
    if (a.isEmpty())
        return;
    if (a.isText()) {
        keel::String raw = a.toString();
        keel::String s = raw.clone();
        s.to_ascii_lower_in_place();
        if (s == "all") {
            const keel::i32 rank = realRank(x);
            vecdimSet.reserve(keel::as<keel::usize>(rank));
            for (keel::i32 d = 1; d <= rank; ++d)
                vecdimSet.push_back(d);
            return;
        }
        throw Error(keel::format("{}: unknown flag '{}'", fn, raw),
                    0, 0, fn, "",
                    keel::format_small<96>("numkit:{}:unknownFlag", fn));
    }
    if (a.numel() == 1u) {
        dim = argcheck::dimArg(a, fn);
        return;
    }
    vecdimSet = parseDimSet(a, fn);
}

/// Restore a shape-preserving transform result back to `x`'s original dimension order and shape.
inline Value uncollapseFull(Value collapsedOut, const Value &x,
                            keel::ArrayRef<keel::i32> set,
                            keel::Allocator *mr)
{
    const keel::i32 nd = x.dims().ndim();
    keel::SmallArray<char, 16> listed(keel::as<keel::usize>(nd) + 1u, '\0');
    for (keel::i32 d : set) {
        if (d <= nd)
            listed[keel::as<keel::usize>(d)] = 1;
    }
    DimSet order;
    order.reserve(keel::as<keel::usize>(nd));
    for (keel::i32 d = 1; d <= nd; ++d) {
        if (!listed[keel::as<keel::usize>(d)])
            order.push_back(d);
    }
    for (keel::i32 d = 1; d <= nd; ++d) {
        if (listed[keel::as<keel::usize>(d)])
            order.push_back(d);
    }
    keel::SmallArray<keel::usize, 8> permShape(keel::as<keel::usize>(nd));
    DimSet invOrder(keel::as<keel::usize>(nd));
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::usize ui = keel::as<keel::usize>(i);
        permShape[ui] = x.dims().dim(order[ui] - 1);
        invOrder[keel::as<keel::usize>(order[ui] - 1)] = i + 1;
    }
    Value r = numkit::reshapeDims(collapsedOut, Dims(permShape.data(), keel::as<keel::i32>(permShape.size())), mr);
    return numkit::permute(r, keel::ArrayRef<keel::i32>(invOrder.data(), invOrder.size()), mr);
}

} // namespace numkit::vecdim
