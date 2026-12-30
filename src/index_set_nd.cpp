#include "value_internal.hpp"
#include "assign_detail.hpp"
#include <numkit/value/sparse_ops.hpp>

namespace numkit {

void indexSet2D(Value &self, const keel::usize *rowIdx, keel::usize nrows,
                        const keel::usize *colIdx, keel::usize ncols,
                        const Value &val)
{
    Value selfCopy;
    const Value &rhs = ((&self) == &val) ? (selfCopy = val, selfCopy) : val;

    if (self.isSparse()) {
        sparseIndexSet2D(self, rowIdx, nrows, colIdx, ncols, rhs);
        return;
    }

    if ((self.type() == ValueType::DOUBLE || self.type() == ValueType::SINGLE) && rhs.isComplex())
        coerce::promoteToComplex(self);

    const keel::usize total = checkedMulSize(nrows, ncols);
    if (!isScalarForDest(self, rhs) && total != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (total == 0)
        return;

    if (vm::isLogicalScalar(self)) {
        assignInlineLogicalScalar(self, total, rhs);
        return;
    }

    auto &d = self.dims();
    const keel::usize dstRows = d.rows();
    const keel::usize dstCols = (d.ndim() > 2 && dstRows > 0) ? (d.numel() / dstRows) : d.cols();

    if (dispatchPrimitiveAssign(self.type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(self);
                if (rowIdx == nullptr && nrows == dstRows && colIdx == nullptr && ncols == dstCols) {
                    keel::fill_n(dst, total, sv);
                } else if (rowIdx == nullptr) {
                    for (keel::usize c = 0; c < ncols; ++c)
                        keel::fill_n(dst + subIdx(colIdx, c) * dstRows, nrows, sv);
                } else {
                    for (keel::usize c = 0; c < ncols; ++c) {
                        T *dc = dst + subIdx(colIdx, c) * dstRows;
                        for (keel::usize r = 0; r < nrows; ++r)
                            dc[rowIdx[r]] = sv;
                    }
                }
                return;
            }
            Tag::checkSourceType(rhs);
            T *dst = Tag::mutPtr(self);
            if (rhs.type() == Tag::kType) {
                const T *src = Tag::constPtr(rhs);
                if (rowIdx == nullptr && nrows == dstRows && colIdx == nullptr && ncols == dstCols) {
                    const keel::usize totalBytes = total * sizeof(T);
                    if (totalBytes >= (keel::usize{1} << 20)) {
                        keel::parallel_for(totalBytes, keel::usize{1} << 19,
                                           [dst, src](keel::usize s, keel::usize e) noexcept {
                                               keel::mem_copy(reinterpret_cast<keel::u8 *>(dst) + s,
                                                              reinterpret_cast<const keel::u8 *>(src) + s,
                                                              e - s);
                                           });
                    } else {
                        keel::mem_copy(dst, src, totalBytes);
                    }
                } else if (nrows == 1 && colIdx == nullptr) {
                    const keel::usize r0 = subIdx(rowIdx, 0);
                    T *dr = dst + r0;
                    for (keel::usize c = 0; c < ncols; ++c)
                        dr[c * dstRows] = src[c];
                } else if (isContiguousSubscript(rowIdx, nrows)) {
                    const keel::usize r0 = rowIdx ? rowIdx[0] : 0;
                    const keel::usize colBytes = nrows * sizeof(T);
                    if (colBytes * ncols >= (keel::usize{1} << 20)
                        && ncols >= 8
                        && isContiguousSubscript(colIdx, ncols)) {
                        const keel::usize c0 = colIdx ? colIdx[0] : 0;
                        if (r0 == 0 && nrows == dstRows) {
                            const keel::usize totalBytes = colBytes * ncols;
                            auto *dstStart = reinterpret_cast<keel::u8 *>(dst + c0 * dstRows);
                            const auto *srcBytes = reinterpret_cast<const keel::u8 *>(src);
                            keel::parallel_for(totalBytes, keel::usize{1} << 19,
                                               [dstStart, srcBytes](keel::usize s, keel::usize e) noexcept {
                                                   keel::mem_copy(dstStart + s, srcBytes + s, e - s);
                                               });
                        } else {
                            const keel::usize grain = keel::max<keel::usize>(1, (keel::usize{1} << 18) / colBytes);
                            keel::parallel_for(ncols, grain,
                                               [=](keel::usize cs, keel::usize ce) noexcept {
                                                   for (keel::usize c = cs; c < ce; ++c) {
                                                       keel::mem_copy(dst + (c0 + c) * dstRows + r0,
                                                                      src + c * nrows,
                                                                      colBytes);
                                                   }
                                               });
                        }
                    } else {
                        for (keel::usize c = 0; c < ncols; ++c) {
                            keel::mem_copy(dst + subIdx(colIdx, c) * dstRows + r0,
                                           src + c * nrows,
                                           colBytes);
                        }
                    }
                } else {
                    keel::usize k = 0;
                    for (keel::usize c = 0; c < ncols; ++c) {
                        T *dc = dst + subIdx(colIdx, c) * dstRows;
                        for (keel::usize r = 0; r < nrows; ++r)
                            dc[rowIdx[r]] = src[k++];
                    }
                }
            } else {
                Tag::withConvertedSource(rhs, [&](auto readSrc) {
                    keel::usize k = 0;
                    for (keel::usize c = 0; c < ncols; ++c) {
                        T *dc = dst + subIdx(colIdx, c) * dstRows;
                        if (rowIdx == nullptr) {
                            for (keel::usize r = 0; r < nrows; ++r)
                                dc[r] = readSrc(k++);
                        } else {
                            for (keel::usize r = 0; r < nrows; ++r)
                                dc[rowIdx[r]] = readSrc(k++);
                        }
                    }
                });
            }
        })) {
        return;
    }

    if (isScalarForDest(self, rhs)) {
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                writeScalar(self, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c)), rhs);
    } else {
        keel::usize k = 0;
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                writeElem(self, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c)), rhs, k++);
    }
}

void indexSet3D(Value &self, const keel::usize *rowIdx, keel::usize nrows,
                        const keel::usize *colIdx, keel::usize ncols,
                        const keel::usize *pageIdx, keel::usize npages,
                        const Value &val)
{
    Value selfCopy;
    const Value &rhs = ((&self) == &val) ? (selfCopy = val, selfCopy) : val;

    if (self.isSparse()) {
        sparseIndexSet2D(self, rowIdx, nrows, colIdx, ncols, rhs);
        return;
    }

    if ((self.type() == ValueType::DOUBLE || self.type() == ValueType::SINGLE) && rhs.isComplex())
        coerce::promoteToComplex(self);

    const keel::usize total = checkedMulSize(checkedMulSize(nrows, ncols), npages);
    if (!rhs.isScalar() && total != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (total == 0)
        return;

    if (vm::isLogicalScalar(self)) {
        assignInlineLogicalScalar(self, total, rhs);
        return;
    }

    auto &d = self.dims();
    if (dispatchPrimitiveAssign(self.type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            const bool fullRows = (rowIdx == nullptr && nrows == d.rows());
            const bool fullPage = fullRows && (colIdx == nullptr && ncols == d.cols());
            const bool fullAll = fullPage && (pageIdx == nullptr && npages == d.pages());

            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(self);
                if (fullAll) {
                    keel::fill_n(dst, total, sv);
                } else if (fullPage) {
                    const keel::usize pageElems = nrows * ncols;
                    for (keel::usize p = 0; p < npages; ++p)
                        keel::fill_n(dst + d.sub2ind(0, 0, subIdx(pageIdx, p)), pageElems, sv);
                } else if (isContiguousSubscript(rowIdx, nrows)) {
                    const keel::usize r0 = rowIdx ? rowIdx[0] : 0;
                    for (keel::usize p = 0; p < npages; ++p) {
                        const keel::usize sp = subIdx(pageIdx, p);
                        for (keel::usize c = 0; c < ncols; ++c)
                            keel::fill_n(dst + d.sub2ind(r0, subIdx(colIdx, c), sp), nrows, sv);
                    }
                } else {
                    for (keel::usize p = 0; p < npages; ++p) {
                        const keel::usize sp = subIdx(pageIdx, p);
                        for (keel::usize c = 0; c < ncols; ++c) {
                            T *dc = dst + d.sub2ind(0, subIdx(colIdx, c), sp);
                            for (keel::usize r = 0; r < nrows; ++r)
                                dc[rowIdx[r]] = sv;
                        }
                    }
                }
                return;
            }
            Tag::checkSourceType(rhs);
            T *dst = Tag::mutPtr(self);
            if (rhs.type() == Tag::kType) {
                const T *src = Tag::constPtr(rhs);
                if (fullAll) {
                    keel::mem_copy(dst, src, total * sizeof(T));
                } else if (fullPage) {
                    const keel::usize pageElems = nrows * ncols;
                    for (keel::usize p = 0; p < npages; ++p)
                        keel::mem_copy(dst + d.sub2ind(0, 0, subIdx(pageIdx, p)),
                                       src + p * pageElems,
                                       pageElems * sizeof(T));
                } else if (isContiguousSubscript(rowIdx, nrows)) {
                    const keel::usize r0 = rowIdx ? rowIdx[0] : 0;
                    const keel::usize colBytes = nrows * sizeof(T);
                    const keel::usize pageBytes = colBytes * ncols;
                    if (pageBytes * npages >= (keel::usize{1} << 19) && npages >= 2
                        && isContiguousSubscript(pageIdx, npages)) {
                        const keel::usize p0 = pageIdx ? pageIdx[0] : 0;
                        const keel::usize grain = keel::max<keel::usize>(1, (keel::usize{1} << 18) / pageBytes);
                        keel::parallel_for(npages, grain,
                                           [=](keel::usize ps, keel::usize pe) noexcept {
                                               for (keel::usize p = ps; p < pe; ++p) {
                                                   const keel::usize sp = p0 + p;
                                                   for (keel::usize c = 0; c < ncols; ++c) {
                                                       keel::mem_copy(dst + d.sub2ind(r0, subIdx(colIdx, c), sp),
                                                                      src + (p * ncols + c) * nrows,
                                                                      colBytes);
                                                   }
                                               }
                                           });
                    } else {
                        for (keel::usize p = 0; p < npages; ++p) {
                            const keel::usize sp = subIdx(pageIdx, p);
                            for (keel::usize c = 0; c < ncols; ++c)
                                keel::mem_copy(dst + d.sub2ind(r0, subIdx(colIdx, c), sp),
                                               src + (p * ncols + c) * nrows,
                                               colBytes);
                        }
                    }
                } else {
                    keel::usize k = 0;
                    for (keel::usize p = 0; p < npages; ++p) {
                        const keel::usize sp = subIdx(pageIdx, p);
                        for (keel::usize c = 0; c < ncols; ++c) {
                            T *dc = dst + d.sub2ind(0, subIdx(colIdx, c), sp);
                            for (keel::usize r = 0; r < nrows; ++r)
                                dc[rowIdx[r]] = src[k++];
                        }
                    }
                }
            } else {
                Tag::withConvertedSource(rhs, [&](auto readSrc) {
                    keel::usize k = 0;
                    for (keel::usize p = 0; p < npages; ++p) {
                        const keel::usize sp = subIdx(pageIdx, p);
                        for (keel::usize c = 0; c < ncols; ++c) {
                            T *dc = dst + d.sub2ind(0, subIdx(colIdx, c), sp);
                            if (rowIdx == nullptr) {
                                for (keel::usize r = 0; r < nrows; ++r)
                                    dc[r] = readSrc(k++);
                            } else {
                                for (keel::usize r = 0; r < nrows; ++r)
                                    dc[rowIdx[r]] = readSrc(k++);
                            }
                        }
                    }
                });
            }
        })) {
        return;
    }

    if (rhs.isScalar()) {
        for (keel::usize p = 0; p < npages; ++p)
            for (keel::usize c = 0; c < ncols; ++c)
                for (keel::usize r = 0; r < nrows; ++r)
                    writeScalar(self, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c), subIdx(pageIdx, p)), rhs);
    } else {
        keel::usize k = 0;
        for (keel::usize p = 0; p < npages; ++p)
            for (keel::usize c = 0; c < ncols; ++c)
                for (keel::usize r = 0; r < nrows; ++r)
                    writeElem(self, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c), subIdx(pageIdx, p)), rhs, k++);
    }
}

void indexSetND(Value &self, const keel::usize *const *perDimIdx,
                        const keel::usize *perDimCount,
                        keel::i32 nd,
                        const Value &val,
                        keel::Allocator *mr)
{
    if (nd <= 0) return;
    if (nd == 1) { indexSet(self, perDimIdx[0], perDimCount[0], val); return; }
    if (nd == 2) {
        indexSet2D(self, perDimIdx[0], perDimCount[0],
                   perDimIdx[1], perDimCount[1], val);
        return;
    }
    if (nd == 3) {
        indexSet3D(self, perDimIdx[0], perDimCount[0],
                   perDimIdx[1], perDimCount[1],
                   perDimIdx[2], perDimCount[2], val);
        return;
    }

    Value selfCopy;
    const Value &rhs = ((&self) == &val) ? (selfCopy = val, selfCopy) : val;

    if ((self.type() == ValueType::DOUBLE || self.type() == ValueType::SINGLE) && rhs.isComplex())
        coerce::promoteToComplex(self, mr);

    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (self.dims().ndim() > kMaxNd)
        throw numkit::Error("indexSetND: target rank exceeds 32");

    // Auto-grow: expand any axis whose largest assignment index exceeds
    // current dim, including new trailing axes (rank goes up). Supports
    // perDimIdx[i] == nullptr (':').
    {
        const keel::i32 curNd = self.dims().ndim();
        const keel::i32 newNd = keel::max(nd, curNd);
        if (newNd > kMaxNd)
            throw numkit::Error("indexSetND: target rank exceeds 32");
        keel::usize need[kMaxNd];
        for (keel::i32 i = 0; i < newNd; ++i)
            need[i] = (i < curNd) ? self.dims().dim(i) : 1;
        bool grow = false;
        for (keel::i32 i = 0; i < nd; ++i) {
            if (perDimIdx[i] == nullptr) {
                if (perDimCount[i] > need[i]) {
                    need[i] = perDimCount[i];
                    grow = true;
                }
                continue;
            }
            for (keel::usize k = 0; k < perDimCount[i]; ++k) {
                if (perDimIdx[i][k] + 1 > need[i]) {
                    need[i] = perDimIdx[i][k] + 1;
                    grow = true;
                }
            }
        }
        if (grow) {
            keel::usize grownTarget = 1;
            for (keel::i32 i = 0; i < nd; ++i)
                grownTarget = checkedMulSize(grownTarget, perDimCount[i]);
            if (!rhs.isScalar() && grownTarget != rhs.numel())
                throw numkit::Error(
                    "Unable to perform assignment because the left and right sides have a different number of elements");
            resizeND(self, need, newNd, mr);
        }
    }

    keel::usize total = 1;
    for (keel::i32 i = 0; i < nd; ++i)
        total = checkedMulSize(total, perDimCount[i]);
    if (!rhs.isScalar() && total != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (total == 0)
        return;

    if (vm::isLogicalScalar(self)) {
        assignInlineLogicalScalar(self, total, rhs);
        return;
    }

    auto &d = self.dims();
    keel::usize dstStrides[kMaxNd];
    computeStridesColMajor(d, dstStrides);
    const keel::i32 dstNd = d.ndim();
    const keel::i32 loopN = keel::min(nd, dstNd);

    keel::i32 startAxis = 0;
    const keel::usize contigElems =
        coalesceLeadingColons(d, perDimIdx, perDimCount, nd, startAxis);

    if (dispatchPrimitiveAssign(self.type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;

            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(self);
                if (startAxis > 0) {
                    forEachOuterSlabOffset(startAxis, nd, loopN, perDimIdx, perDimCount, dstStrides,
                                           [&](keel::usize off) {
                                               keel::fill_n(dst + off, contigElems, sv);
                                           });
                } else {
                    const keel::usize *idx0 = perDimIdx[0];
                    const keel::usize n0 = perDimCount[0];
                    forEachOuterSlabOffset(1, nd, loopN, perDimIdx, perDimCount, dstStrides,
                                           [&](keel::usize off) {
                                               T *dc = dst + off;
                                               for (keel::usize r = 0; r < n0; ++r)
                                                   dc[idx0[r]] = sv;
                                           });
                }
                return;
            }

            Tag::checkSourceType(rhs);
            T *dst = Tag::mutPtr(self);
            if (rhs.type() == Tag::kType) {
                const T *src = Tag::constPtr(rhs);
                keel::usize k = 0;
                if (startAxis > 0) {
                    const keel::usize slabBytes = contigElems * sizeof(T);
                    forEachOuterSlabOffset(startAxis, nd, loopN, perDimIdx, perDimCount, dstStrides,
                                           [&](keel::usize off) {
                                               keel::mem_copy(dst + off, src + k, slabBytes);
                                               k += contigElems;
                                           });
                } else {
                    const keel::usize *idx0 = perDimIdx[0];
                    const keel::usize n0 = perDimCount[0];
                    forEachOuterSlabOffset(1, nd, loopN, perDimIdx, perDimCount, dstStrides,
                                           [&](keel::usize off) {
                                               T *dc = dst + off;
                                               for (keel::usize r = 0; r < n0; ++r)
                                                   dc[idx0[r]] = src[k++];
                                           });
                }
            } else {
                Tag::withConvertedSource(rhs, [&](auto readSrc) {
                    keel::usize k = 0;
                    if (startAxis > 0) {
                        forEachOuterSlabOffset(startAxis, nd, loopN, perDimIdx, perDimCount, dstStrides,
                                               [&](keel::usize off) {
                                                   T *dc = dst + off;
                                                   for (keel::usize r = 0; r < contigElems; ++r)
                                                       dc[r] = readSrc(k++);
                                               });
                    } else {
                        const keel::usize *idx0 = perDimIdx[0];
                        const keel::usize n0 = perDimCount[0];
                        forEachOuterSlabOffset(1, nd, loopN, perDimIdx, perDimCount, dstStrides,
                                               [&](keel::usize off) {
                                                   T *dc = dst + off;
                                                   for (keel::usize r = 0; r < n0; ++r)
                                                       dc[idx0[r]] = readSrc(k++);
                                               });
                    }
                });
            }
        })) {
        return;
    }

    Dims iter(perDimCount, nd);
    keel::usize coords[kMaxNd] = {0};
    if (rhs.isScalar()) {
        do {
            keel::usize off = 0;
            for (keel::i32 i = 0; i < loopN; ++i)
                off += subIdx(perDimIdx[i], coords[i]) * dstStrides[i];
            writeScalar(self, off, rhs);
        } while (incrementCoords(coords, iter));
    } else {
        keel::usize k = 0;
        do {
            keel::usize off = 0;
            for (keel::i32 i = 0; i < loopN; ++i)
                off += subIdx(perDimIdx[i], coords[i]) * dstStrides[i];
            writeElem(self, off, rhs, k++);
        } while (incrementCoords(coords, iter));
    }
}


} // namespace numkit
