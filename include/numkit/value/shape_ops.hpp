// include/numkit/value/shape_ops.hpp
//
// Pure-function helpers for ND tensor shape ops: broadcasting, strides,
// coord-walking. Used by builtin and DSP ops that need to generalise
// past 2D/3D. Header-only inline so the optimiser can fold the ndim
// branches in 2D/3D fast paths.
//
// All routines use column-major strides (rows = innermost), matching
// the Value layout. Trailing-singleton normalisation is implicit: a
// missing trailing dim is treated as 1.

#pragma once

#include <numkit/value/dims.hpp>

namespace numkit {

// ============================================================
// broadcastDimsND
// ============================================================
inline bool broadcastDimsND(const Dims &a, const Dims &b, Dims &out)
{
    const keel::i32 na = a.ndim();
    const keel::i32 nb = b.ndim();
    const keel::i32 nOut = keel::max(na, nb);

    constexpr keel::i32 kMaxStack = Dims::kMaxRank;
    keel::usize buf[kMaxStack];
    if (nOut > kMaxStack) return false;

    for (keel::i32 i = 0; i < nOut; ++i) {
        const keel::usize da = (i < na) ? a.dim(i) : 1;
        const keel::usize db = (i < nb) ? b.dim(i) : 1;
        if (da != db && da != 1 && db != 1) return false;
        buf[i] = (da == 1u) ? db : da;
    }
    out = Dims(buf, nOut);
    return true;
}

// ============================================================
// broadcastOffsetND
// ============================================================
inline keel::usize broadcastOffsetND(const keel::usize *coords, keel::i32 outNdim,
                                     const Dims &operand)
{
    const keel::i32 nOp = operand.ndim();
    keel::usize off    = 0;
    keel::usize stride = 1;
    for (keel::i32 i = 0; i < outNdim; ++i) {
        const keel::usize opDim = (i < nOp) ? operand.dim(i) : 1;
        const keel::usize c     = (opDim == 1) ? 0 : coords[i];
        off += c * stride;
        stride *= opDim;
    }
    return off;
}

// ============================================================
// computeStridesColMajor
// ============================================================
inline void computeStridesColMajor(const Dims &d, keel::usize *strides)
{
    const keel::i32 n = d.ndim();
    if (n == 0) return;
    strides[0] = 1;
    for (keel::i32 i = 1; i < n; ++i)
        strides[i] = strides[i - 1] * d.dim(i - 1);
}

// ============================================================
// linearizeFromCoords
// ============================================================
inline keel::usize linearizeFromCoords(const keel::usize *coords,
                                       const keel::usize *strides,
                                       keel::i32 nd)
{
    keel::usize off = 0;
    for (keel::i32 i = 0; i < nd; ++i)
        off += coords[i] * strides[i];
    return off;
}

// ============================================================
// incrementCoords
// ============================================================
inline bool incrementCoords(keel::usize *coords, const Dims &d)
{
    const keel::i32 n = d.ndim();
    for (keel::i32 i = 0; i < n; ++i) {
        if (++coords[i] < d.dim(i)) return true;
        coords[i] = 0;
    }
    return false;
}

// ============================================================
// forEachNDPair
// ============================================================
template <typename Fn>
inline void forEachNDPair(const Dims &aDims, const Dims &bDims,
                          const Dims &outDims, Fn &&fn)
{
    if (aDims == bDims && aDims == outDims) {
        const keel::usize n = outDims.numel();
        for (keel::usize i = 0; i < n; ++i) fn(i, i, i);
        return;
    }
    const keel::i32 nd = outDims.ndim();
    keel::usize coords[Dims::kMaxRank] = {0};
    keel::usize outIdx = 0;
    do {
        const keel::usize aOff = broadcastOffsetND(coords, nd, aDims);
        const keel::usize bOff = broadcastOffsetND(coords, nd, bDims);
        fn(outIdx++, aOff, bOff);
    } while (incrementCoords(coords, outDims));
}

// ============================================================
// forEachOuterPage
// ============================================================
template <typename Fn>
inline void forEachOuterPage(const Dims &d, Fn &&fn)
{
    const keel::i32 nd = d.ndim();
    keel::usize outerCount = 1;
    for (keel::i32 i = 2; i < nd; ++i) outerCount *= d.dim(i);
    keel::usize outerCoords[Dims::kMaxRank] = {0};
    for (keel::usize plin = 0; plin < outerCount; ++plin) {
        fn(plin, outerCoords);
        for (keel::i32 i = 2; i < nd; ++i) {
            if (++outerCoords[i - 2] < d.dim(i)) break;
            outerCoords[i - 2] = 0;
        }
    }
}

// ============================================================
// coalesceLeadingColons — find the longest contiguous column-major
// slab prefix when leading subscripts use nullptr to denote ':'.
// ============================================================
inline keel::usize coalesceLeadingColons(const Dims &d,
                                         const keel::usize *const *perDimIdx,
                                         const keel::usize *perDimCount,
                                         keel::i32 nd,
                                         keel::i32 &outStartAxis) noexcept
{
    const keel::i32 dNd = d.ndim();
    keel::i32 startAxis = 0;
    keel::usize contigElems = 1;
    while (startAxis < nd && perDimIdx[startAxis] == nullptr
           && perDimCount[startAxis] == ((startAxis < dNd) ? d.dim(startAxis) : keel::usize{1})) {
        contigElems *= perDimCount[startAxis];
        ++startAxis;
    }
    if (startAxis < nd && perDimIdx[startAxis] == nullptr) {
        contigElems *= perDimCount[startAxis];
        ++startAxis;
    }
    outStartAxis = startAxis;
    return contigElems;
}

// ============================================================
// forEachOuterSlabOffset — walk axes [startAxis .. nd-1] in
// column-major order and pass the linearized base offset in `strides`
// (summed up to `loopN`) to `fn(offset)`.
// ============================================================
template <typename Fn>
inline void forEachOuterSlabOffset(keel::i32 startAxis,
                                   keel::i32 nd,
                                   keel::i32 loopN,
                                   const keel::usize *const *perDimIdx,
                                   const keel::usize *perDimCount,
                                   const keel::usize *strides,
                                   Fn &&fn)
{
    keel::usize coords[Dims::kMaxRank] = {0};
    auto stepOuter = [&]() noexcept -> bool {
        for (keel::i32 a = startAxis; a < nd; ++a) {
            if (++coords[a] < perDimCount[a])
                return true;
            coords[a] = 0;
        }
        return false;
    };
    do {
        keel::usize off = 0;
        for (keel::i32 i = startAxis; i < loopN; ++i) {
            const keel::usize idx = perDimIdx[i] ? perDimIdx[i][coords[i]] : coords[i];
            off += idx * strides[i];
        }
        fn(off);
    } while (stepOuter());
}

// ============================================================
// inferEmptyColonDims — infer target axis extents for ':' axes when
// assigning into an empty array (`A = []; A(:, ..., k) = rhs`).
// ============================================================
inline void inferEmptyColonDims(const Dims &curDims, bool curIsEmpty,
                                const Dims &rhsDims, bool rhsIsScalar, bool rhsIsEmpty,
                                const bool *isColon, const keel::usize *nonColonCounts,
                                keel::i32 nd, keel::usize *need) noexcept
{
    if (!curIsEmpty)
        return;
    if (rhsIsScalar && !(curDims.rows() == 0 && curDims.cols() == 0 && !rhsIsEmpty))
        return;

    keel::i32 nColons = 0;
    keel::usize nonColonProd = 1;
    for (keel::i32 i = 0; i < nd; ++i) {
        if (isColon[i])
            ++nColons;
        else
            nonColonProd *= nonColonCounts[i];
    }
    if (nColons == 0)
        return;

    if (nColons == 1 && nonColonProd == 1 && rhsDims.isVector()) {
        const keel::usize rhsN = rhsDims.numel();
        for (keel::i32 i = 0; i < nd; ++i)
            if (isColon[i])
                need[i] = rhsN;
        return;
    }
    if (nColons == nd) {
        const keel::i32 rhsNd = rhsDims.ndim();
        for (keel::i32 i = 0; i < nd; ++i)
            need[i] = (i < rhsNd) ? rhsDims.dim(i) : 1;
        return;
    }

    keel::usize rCursor = 0;
    keel::i32 colonsLeft = nColons;
    const keel::usize rhsNd = keel::as<keel::usize>(rhsDims.ndim());
    for (keel::i32 i = 0; i < nd; ++i) {
        if (!isColon[i])
            continue;
        while (rCursor < rhsNd
               && rhsDims.dim(keel::as<keel::i32>(rCursor)) == 1
               && (rhsNd - rCursor) > keel::as<keel::usize>(colonsLeft)) {
            ++rCursor;
        }
        --colonsLeft;
        need[i] = (rCursor < rhsNd) ? rhsDims.dim(keel::as<keel::i32>(rCursor++)) : 1;
    }
}

} // namespace numkit
