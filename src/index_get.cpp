#include "value_internal.hpp"
#include <numkit/value/sparse_ops.hpp>

namespace numkit {

namespace {
inline Value finalizeSlice(const Value &src, Value out, keel::Allocator *mr)
{
    if (src.isRankedMatrix()) {
        out.stampRankedMatrix(keel::as<keel::u8>(keel::max<keel::i32>(2, out.dims().ndim())));
        return out;
    }
    return coerce::narrowComplex(keel::move(out), mr);
}
} // namespace

// Shape rule: column vector source → column result; otherwise → row result.
// CELL: always returns sub-cell (even for count==1), matching MATLAB c(i) semantics.
Value indexGet(const Value &self, const keel::usize *indices, keel::usize count, keel::Allocator *mr)
{
    if (self.isSparse())
        return sparseIndexGet1D(self, indices, count, Dims(), mr);
    // For non-CELL scalar result, return a scalar value (narrow a complex
    // element whose imaginary part is zero — MATLAB: isreal(z(k)) per element).
    if (count == 1 && self.type() != ValueType::CELL)
        return elemAt(self, indices[0], mr);

    // Shape: column vector source → column result
    bool colResult = (self.dims().cols() == 1 && self.dims().rows() > 1);
    keel::usize rr = colResult ? count : 1;
    keel::usize cc = colResult ? 1 : count;

    ValueType t = self.type();
    switch (t) {
    case ValueType::DOUBLE: {
        auto result = Value::matrixUninit(rr, cc, ValueType::DOUBLE, mr);
        keel::f64 *dst = result.dataMut<keel::f64>();
        const keel::f64 *src = self.data<keel::f64>();
        for (keel::usize i = 0; i < count; ++i)
            dst[i] = src[indices[i]];
        return finalizeSlice(self, keel::move(result), mr);
    }
    case ValueType::COMPLEX:
    case ValueType::COMPLEX_SINGLE: {
        auto result = Value::matrixUninit(rr, cc, t, mr);
        const keel::usize es = elementSize(t);
        const auto *src = static_cast<const keel::u8 *>(self.rawData());
        auto *dst = static_cast<keel::u8 *>(result.rawDataMut());
        for (keel::usize i = 0; i < count; ++i)
            keel::mem_copy(dst + i * es, src + indices[i] * es, es);
        return finalizeSlice(self, keel::move(result), mr);
    }
    case ValueType::LOGICAL: {
        auto result = Value::matrixUninit(rr, cc, ValueType::LOGICAL, mr);
        keel::u8 *dst = result.logicalSpanMut().data();
        const keel::u8 *src = self.logicalSpan().data();
        for (keel::usize i = 0; i < count; ++i)
            dst[i] = src[indices[i]];
        return finalizeSlice(self, keel::move(result), mr);
    }
    case ValueType::CHAR: {
        auto result = Value::matrixUninit(1, count, ValueType::CHAR, mr);
        if (count > 0) {
            char *dst = result.dataMut<char>();
            const keel::ArrayRef<char> src = self.span<char>();
            for (keel::usize i = 0; i < count; ++i)
                dst[i] = src[indices[i]];
        }
        return finalizeSlice(self, keel::move(result), mr);
    }
    case ValueType::CELL: {
        auto result = cells::create(rr, cc, mr);
        for (keel::usize i = 0; i < count; ++i)
            cells::atMut(result, i) = cells::at(self, indices[i]);
        return finalizeSlice(self, keel::move(result), mr);
    }
    case ValueType::OBJECT:
        // Object-array slice: gather selected states into the result shape.
        return objects::gather(self, indices, Dims(rr, cc), mr);
    case ValueType::STRING: {
        // String-array slice: copy strings at the requested indices
        // into a fresh string array of the result shape. See BUGS.md #7.
        auto result = strings::array(rr, cc, mr);
        for (keel::usize i = 0; i < count; ++i)
            strings::copySlot(result, i, self, indices[i]);
        return finalizeSlice(self, keel::move(result), mr);
    }
    case ValueType::STRUCT: {
        auto result = structs::createArray(rr, cc, mr);
        if (!ValueInternalAccess::heap(self)->structs().fieldOrder.empty()) {
            ValueInternalAccess::heap(result)->structs().fieldOrder = ValueInternalAccess::heap(self)->structs().fieldOrder.clone(ValueInternalAccess::heap(result)->alloc);
        } else {
            auto fnms = structs::fieldNamesInOrder(self);
            ValueInternalAccess::heap(result)->structs().fieldOrder = fnms.clone(ValueInternalAccess::heap(result)->alloc);
        }
        for (keel::usize i = 0; i < count; ++i) {
            const auto &src = ValueInternalAccess::heap(self)->structs().elems[indices[i]];
            ValueInternalAccess::heap(result)->structs().elems[i] = src.clone(ValueInternalAccess::heap(result)->alloc);
        }
        return finalizeSlice(self, keel::move(result), mr);
    }
    // Typed integer / single: raw memcpy per element, same target type.
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
    case ValueType::SINGLE: {
        keel::usize es = elementSize(t);
        auto result = Value::matrix(rr, cc, t, mr);
        const auto *src = static_cast<const keel::u8 *>(self.rawData());
        auto *dst = static_cast<keel::u8 *>(result.rawDataMut());
        for (keel::usize i = 0; i < count; ++i)
            keel::mem_copy(dst + i * es, src + indices[i] * es, es);
        return finalizeSlice(self, keel::move(result), mr);
    }
    default:
        throw numkit::Error(
            keel::format_small<96>("indexGet not supported for type '{}'", mtypeName(t)).c_str());
    }
}


// Direct 1D/N-D gather with DOUBLE index array: avoids temporary Array<usize>,
// avoids redundant mem_zero, and allocates the final MATLAB shape directly.
Value indexGetByDouble(const Value &self, const Value &idx, keel::Allocator *mr)
{
    if (self.isSparse()) {
        const keel::usize count = idx.numel();
        const keel::f64 *ixd = idx.data<keel::f64>();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto ids = scratch.alloc_slice<keel::usize>(count);
        for (keel::usize i = 0u; i < count; ++i)
            ids[i] = checkedScalarIndex(ixd[i]);
        const bool mvIsNonScalarVec = !self.dims().is3D() && self.dims().ndim() == 2
            && ((self.dims().rows() == 1 && self.dims().cols() > 1)
                || (self.dims().cols() == 1 && self.dims().rows() > 1));
        const bool ixIsVec = !idx.dims().is3D() && idx.dims().ndim() == 2
            && (idx.dims().rows() == 1 || idx.dims().cols() == 1);
        Dims shape = (!mvIsNonScalarVec || !ixIsVec)
            ? idx.dims()
            : Dims((self.dims().cols() == 1 && self.dims().rows() > 1) ? count : 1u,
                   (self.dims().cols() == 1 && self.dims().rows() > 1) ? 1u : count);
        return sparseIndexGet1D(self, ids.data(), count, shape, mr);
    }
    const keel::usize count = idx.numel();
    const bool mvIsNonScalarVec = !self.dims().is3D() && self.dims().ndim() == 2
        && ((self.dims().rows() == 1 && self.dims().cols() > 1)
            || (self.dims().cols() == 1 && self.dims().rows() > 1));
    const bool ixIsVec = !idx.dims().is3D() && idx.dims().ndim() == 2
        && (idx.dims().rows() == 1 || idx.dims().cols() == 1);

    auto allocOut = [&](ValueType vt) -> Value {
        const bool colResult = (self.dims().cols() == 1 && self.dims().rows() > 1);
        const Dims outDims = (!mvIsNonScalarVec || !ixIsVec) ? idx.dims() : Dims(colResult ? count : 1u, colResult ? 1u : count);
        return self.isRankedMatrix() ? Value::rankedMatrixUninit(outDims, vt, keel::as<keel::u8>(keel::max<keel::i32>(2, outDims.ndim())), mr) : Value::forDimsUninit(outDims, vt, mr);
    };

    const keel::f64 *ixd    = idx.data<keel::f64>();
    const keel::usize limit = self.numel();
    const keel::f64 limit_d = keel::as<keel::f64>(limit);
    auto checkSlow = [limit](keel::f64 v) -> keel::usize {
        keel::usize ii = checkedScalarIndex(v);
        if (ii >= limit)
            throw numkit::Error("Index exceeds array dimensions");
        return ii;
    };

    auto gatherRealSpan = [&](auto *dst, const auto *src, keel::usize s, keel::usize e) {
        keel::usize i = s;
        for (; i + 4u <= e; i += 4u) {
            const keel::f64 v0 = ixd[i + 0u];
            const keel::f64 v1 = ixd[i + 1u];
            const keel::f64 v2 = ixd[i + 2u];
            const keel::f64 v3 = ixd[i + 3u];
            const bool ok0 = (v0 >= 1.0 && v0 <= limit_d);
            const bool ok1 = (v1 >= 1.0 && v1 <= limit_d);
            const bool ok2 = (v2 >= 1.0 && v2 <= limit_d);
            const bool ok3 = (v3 >= 1.0 && v3 <= limit_d);
            if (ok0 && ok1 && ok2 && ok3) [[likely]] {
                const keel::usize k0 = keel::as<keel::usize>(v0);
                const keel::usize k1 = keel::as<keel::usize>(v1);
                const keel::usize k2 = keel::as<keel::usize>(v2);
                const keel::usize k3 = keel::as<keel::usize>(v3);
                if ((keel::as<keel::f64>(k0) == v0) &&
                    (keel::as<keel::f64>(k1) == v1) &&
                    (keel::as<keel::f64>(k2) == v2) &&
                    (keel::as<keel::f64>(k3) == v3)) [[likely]] {
                    dst[i + 0u] = src[k0 - 1u];
                    dst[i + 1u] = src[k1 - 1u];
                    dst[i + 2u] = src[k2 - 1u];
                    dst[i + 3u] = src[k3 - 1u];
                    continue;
                }
            }
            dst[i + 0u] = src[checkSlow(v0)];
            dst[i + 1u] = src[checkSlow(v1)];
            dst[i + 2u] = src[checkSlow(v2)];
            dst[i + 3u] = src[checkSlow(v3)];
        }
        for (; i < e; ++i) {
            const keel::f64 v = ixd[i];
            if (v >= 1.0 && v <= limit_d) [[likely]] {
                const keel::usize k = keel::as<keel::usize>(v);
                if (keel::as<keel::f64>(k) == v) [[likely]] {
                    dst[i] = src[k - 1u];
                    continue;
                }
            }
            dst[i] = src[checkSlow(v)];
        }
    };

    if (self.type() == ValueType::DOUBLE) {
        Value result = allocOut(ValueType::DOUBLE);
        const keel::f64 *src = self.data<keel::f64>();
        keel::f64 *dst       = result.dataMut<keel::f64>();
        gatherRealSpan(dst, src, 0u, count);
        return result;
    }
    if (self.type() == ValueType::SINGLE) {
        Value result = allocOut(ValueType::SINGLE);
        const keel::f32 *src = self.data<keel::f32>();
        keel::f32 *dst       = result.dataMut<keel::f32>();
        gatherRealSpan(dst, src, 0u, count);
        return result;
    }
    if (self.type() == ValueType::LOGICAL) {
        Value result = allocOut(ValueType::LOGICAL);
        const keel::u8 *src = self.logicalSpan().data();
        keel::u8 *dst       = result.logicalSpanMut().data();
        gatherRealSpan(dst, src, 0u, count);
        return result;
    }

    auto runComplex1D = [&]<class C, class RealT, ValueType ComplexVT, ValueType RealVT>() -> Value {
        Value result = allocOut(ComplexVT);
        const C *src = self.data<C>();
        C *dst       = result.dataMut<C>();
        bool anyImag = false;
        keel::usize i = 0u;
        for (; i + 4u <= count; i += 4u) {
            const keel::f64 v0 = ixd[i + 0u], v1 = ixd[i + 1u], v2 = ixd[i + 2u], v3 = ixd[i + 3u];
            C c0, c1, c2, c3;
            if ((v0 >= 1.0 && v0 <= limit_d) && (v1 >= 1.0 && v1 <= limit_d) &&
                (v2 >= 1.0 && v2 <= limit_d) && (v3 >= 1.0 && v3 <= limit_d)) [[likely]] {
                const keel::usize k0 = keel::as<keel::usize>(v0), k1 = keel::as<keel::usize>(v1);
                const keel::usize k2 = keel::as<keel::usize>(v2), k3 = keel::as<keel::usize>(v3);
                if ((keel::as<keel::f64>(k0) == v0) && (keel::as<keel::f64>(k1) == v1) &&
                    (keel::as<keel::f64>(k2) == v2) && (keel::as<keel::f64>(k3) == v3)) [[likely]] {
                    c0 = src[k0 - 1u]; c1 = src[k1 - 1u]; c2 = src[k2 - 1u]; c3 = src[k3 - 1u];
                } else {
                    c0 = src[checkSlow(v0)]; c1 = src[checkSlow(v1)];
                    c2 = src[checkSlow(v2)]; c3 = src[checkSlow(v3)];
                }
            } else {
                c0 = src[checkSlow(v0)]; c1 = src[checkSlow(v1)];
                c2 = src[checkSlow(v2)]; c3 = src[checkSlow(v3)];
            }
            if (c0.imag() != RealT{0} || c1.imag() != RealT{0} ||
                c2.imag() != RealT{0} || c3.imag() != RealT{0})
                anyImag = true;
            dst[i + 0u] = c0; dst[i + 1u] = c1; dst[i + 2u] = c2; dst[i + 3u] = c3;
        }
        for (; i < count; ++i) {
            const keel::f64 v = ixd[i];
            keel::usize pos = 0u;
            if (v >= 1.0 && v <= limit_d) [[likely]] {
                const keel::usize k = keel::as<keel::usize>(v);
                pos = (keel::as<keel::f64>(k) == v) ? (k - 1u) : checkSlow(v);
            } else {
                pos = checkSlow(v);
            }
            const C cval = src[pos];
            if (cval.imag() != RealT{0}) anyImag = true;
            dst[i] = cval;
        }
        if (anyImag || self.isRankedMatrix()) return result;
        Value realRes = allocOut(RealVT);
        RealT *o = realRes.dataMut<RealT>();
        for (keel::usize k = 0u; k < count; ++k) o[k] = dst[k].real();
        return realRes;
    };
    if (self.type() == ValueType::COMPLEX_SINGLE)
        return runComplex1D.template operator()<keel::c32, keel::f32, ValueType::COMPLEX_SINGLE, ValueType::SINGLE>();
    return runComplex1D.template operator()<keel::c64, keel::f64, ValueType::COMPLEX, ValueType::DOUBLE>();
}

// 2D slice: extract sub-matrix at given row/col indices (nullptr = full 0..n-1).
Value indexGet2D(const Value &self, const keel::usize *rowIdx, keel::usize nrows,
                          const keel::usize *colIdx, keel::usize ncols,
                          keel::Allocator *mr)
{
    if (self.isSparse())
        return sparseIndexGet2D(self, rowIdx, nrows, colIdx, ncols, mr);
    // Scalar shortcut for non-CELL types
    if (nrows == 1 && ncols == 1 && self.type() != ValueType::CELL) {
        keel::usize idx = self.dims().sub2ind(subIdx(rowIdx, 0), subIdx(colIdx, 0));
        return elemAt(self, idx, mr);
    }

    ValueType t = self.type();

    if (t == ValueType::CELL) {
        auto &d = self.dims();
        auto result = cells::create(nrows, ncols, mr);
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                cells::atMut(result, c * nrows + r) = cells::at(self, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c)));
        return finalizeSlice(self, keel::move(result), mr);
    }
    if (t == ValueType::STRING) {
        auto &d = self.dims();
        auto result = strings::array(nrows, ncols, mr);
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                strings::copySlot(result, c * nrows + r, self, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c)));
        return finalizeSlice(self, keel::move(result), mr);
    }
    if (t == ValueType::STRUCT) {
        auto &d = self.dims();
        auto result = structs::createArray(nrows, ncols, mr);
        if (!ValueInternalAccess::heap(self)->structs().fieldOrder.empty()) {
            ValueInternalAccess::heap(result)->structs().fieldOrder = ValueInternalAccess::heap(self)->structs().fieldOrder.clone(ValueInternalAccess::heap(result)->alloc);
        } else {
            auto fnms = structs::fieldNamesInOrder(self);
            ValueInternalAccess::heap(result)->structs().fieldOrder = fnms.clone(ValueInternalAccess::heap(result)->alloc);
        }
        for (keel::usize c = 0; c < ncols; ++c) {
            for (keel::usize r = 0; r < nrows; ++r) {
                const auto &src = ValueInternalAccess::heap(self)->structs().elems[d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c))];
                ValueInternalAccess::heap(result)->structs().elems[c * nrows + r] = src.clone(ValueInternalAccess::heap(result)->alloc);
            }
        }
        return finalizeSlice(self, keel::move(result), mr);
    }
    if (t == ValueType::OBJECT) {
        auto &d = self.dims();
        keel::SmallArray<keel::usize, 32> src(nrows * ncols, mr ? mr : keel::default_allocator());
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                src[c * nrows + r] = d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c));
        return objects::gather(self, src.data(), Dims(nrows, ncols), mr);
    }

    keel::usize es = elementSize(t);
    if (es == 0)
        throw numkit::Error(
            keel::format_small<96>("indexGet2D not supported for type '{}'", mtypeName(t)).c_str());

    auto &d = self.dims();
    const keel::usize srcRows = d.rows();
    if (nrows == 0 || ncols == 0)
        return finalizeSlice(self, Value::matrixUninit(nrows, ncols, t, mr), mr);

    // Zero-copy COW slice view when selecting contiguous full-height columns `A(:, c0:c1)`!
    if (rowIdx == nullptr && nrows == srcRows && isContiguousSubscript(colIdx, ncols)) {
        const keel::usize c0 = colIdx ? colIdx[0] : 0u;
        return makeSliceView(self, Dims(nrows, ncols), c0 * srcRows, mr);
    }

    auto result = Value::matrixUninit(nrows, ncols, t, mr);

    const auto *src = static_cast<const keel::u8 *>(self.rawData());
    auto *dst = static_cast<keel::u8 *>(result.rawDataMut());

    // Non-contiguous column gather when all rows are selected
    if (rowIdx == nullptr && nrows == srcRows) {
        const keel::usize colBytes = nrows * es;
        const keel::usize totalBytes = colBytes * ncols;
        if (totalBytes >= (keel::usize{1} << 20) && ncols >= 8) {
            keel::parallel_for(ncols, keel::usize{8},
                               [&](keel::usize cs, keel::usize ce) noexcept {
                                   for (keel::usize c = cs; c < ce; ++c) {
                                       const keel::usize sc = subIdx(colIdx, c);
                                       keel::mem_copy(dst + c * colBytes, src + sc * colBytes, colBytes);
                                   }
                               });
        } else {
            for (keel::usize c = 0; c < ncols; ++c) {
                const keel::usize sc = subIdx(colIdx, c);
                keel::mem_copy(dst + c * colBytes, src + sc * colBytes, colBytes);
            }
        }
        return finalizeSlice(self, keel::move(result), mr);
    }

    // Contiguous row-range fast path (e.g. A(r1:r2, :) or A(r1:r2, c1:c2)) for any non-complex POD type
    if (t != ValueType::COMPLEX && t != ValueType::COMPLEX_SINGLE
        && isContiguousSubscript(rowIdx, nrows) && nrows > 1) {
        const keel::usize r0 = rowIdx ? rowIdx[0] : 0;
        const keel::usize colBytes = nrows * es;
        const keel::usize srcStrideBytes = srcRows * es;
        const keel::u8 *srcRowBase = src + r0 * es;
        if (colBytes * ncols >= (keel::usize{1} << 20) && ncols >= 8) {
            const keel::usize grain = keel::max<keel::usize>(1, (keel::usize{1} << 18) / colBytes);
            keel::parallel_for(ncols, grain,
                               [=](keel::usize cs, keel::usize ce) noexcept {
                                   for (keel::usize c = cs; c < ce; ++c) {
                                       const keel::usize sc = subIdx(colIdx, c);
                                       keel::mem_copy(dst + c * colBytes, srcRowBase + sc * srcStrideBytes, colBytes);
                                   }
                               });
        } else {
            for (keel::usize c = 0; c < ncols; ++c) {
                const keel::usize sc = subIdx(colIdx, c);
                keel::mem_copy(dst + c * colBytes, srcRowBase + sc * srcStrideBytes, colBytes);
            }
        }
        return finalizeSlice(self, keel::move(result), mr);
    }

    // Typed double fast path (avoids per-element memcpy call overhead)
    if (t == ValueType::DOUBLE) {
        const keel::f64 *s = self.data<keel::f64>();
        keel::f64 *out = result.dataMut<keel::f64>();
        if (nrows == 1 && colIdx == nullptr) {
            const keel::usize r0 = subIdx(rowIdx, 0);
            const keel::f64 *sr = s + r0;
            for (keel::usize c = 0; c < ncols; ++c)
                out[c] = sr[c * srcRows];
        } else if (nrows * ncols >= 262144 && ncols >= 8) {
            const keel::usize grain = keel::max<keel::usize>(1, 32768 / keel::max<keel::usize>(nrows, 1));
            keel::parallel_for(ncols, grain,
                               [=](keel::usize cs, keel::usize ce) noexcept {
                                   for (keel::usize c = cs; c < ce; ++c) {
                                       const keel::f64 *sc = s + subIdx(colIdx, c) * srcRows;
                                       keel::f64 *dc = out + c * nrows;
                                       for (keel::usize r = 0; r < nrows; ++r)
                                           dc[r] = sc[subIdx(rowIdx, r)];
                                   }
                               });
        } else {
            for (keel::usize c = 0; c < ncols; ++c) {
                const keel::f64 *sc = s + subIdx(colIdx, c) * srcRows;
                keel::f64 *dc = out + c * nrows;
                for (keel::usize r = 0; r < nrows; ++r)
                    dc[r] = sc[subIdx(rowIdx, r)];
            }
        }
        return finalizeSlice(self, keel::move(result), mr);
    }
    if (t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE) {
        auto copyCx2D = [&]<class C, class RealT>() -> Value {
            const C *s = self.data<C>();
            C *out = result.dataMut<C>();
            bool anyImag = false;
            for (keel::usize c = 0; c < ncols; ++c) {
                const C *sc = s + subIdx(colIdx, c) * srcRows;
                C *dc = out + c * nrows;
                for (keel::usize r = 0; r < nrows; ++r) {
                    const C v = sc[subIdx(rowIdx, r)];
                    dc[r] = v;
                    if (v.imag() != RealT{0}) anyImag = true;
                }
            }
            return (anyImag || self.isRankedMatrix()) ? finalizeSlice(self, keel::move(result), mr) : coerce::narrowComplex(keel::move(result), mr);
        };
        return (t == ValueType::COMPLEX_SINGLE)
            ? copyCx2D.template operator()<keel::c32, keel::f32>()
            : copyCx2D.template operator()<keel::c64, keel::f64>();
    }

    for (keel::usize c = 0; c < ncols; ++c) {
        const keel::usize sc = subIdx(colIdx, c);
        for (keel::usize r = 0; r < nrows; ++r)
            keel::mem_copy(dst + (c * nrows + r) * es,
                           src + d.sub2ind(subIdx(rowIdx, r), sc) * es, es);
    }
    return finalizeSlice(self, keel::move(result), mr);   // all-real complex slice -> real
}

// 3D slice: extract sub-array at given row/col/page indices (nullptr = full 0..n-1).
Value indexGet3D(const Value &self, const keel::usize *rowIdx, keel::usize nrows,
                          const keel::usize *colIdx, keel::usize ncols,
                          const keel::usize *pageIdx, keel::usize npages,
                          keel::Allocator *mr)
{
    // Scalar shortcut for non-CELL types
    if (nrows == 1 && ncols == 1 && npages == 1 && self.type() != ValueType::CELL) {
        keel::usize idx = self.dims().sub2ind(subIdx(rowIdx, 0), subIdx(colIdx, 0), subIdx(pageIdx, 0));
        return elemAt(self, idx, mr);
    }

    ValueType t = self.type();

    // MATLAB convention: trailing singleton dims are stripped from a
    // slice (`A(:,:,k)` is 2-D, not [m,n,1]). Middle singletons stay
    // (`A(:,k,:)` is [m,1,p]). Arrays are always ≥ 2-D, so we never
    // strip below 2.
    const bool squeezePage = (npages == 1);

    if (t == ValueType::CELL) {
        auto &d = self.dims();
        auto result = squeezePage ? cells::create(nrows, ncols, mr)
                                  : cells::create3D(nrows, ncols, npages, mr);
        Dims rd(nrows, ncols, npages);
        for (keel::usize p = 0; p < npages; ++p)
            for (keel::usize c = 0; c < ncols; ++c)
                for (keel::usize r = 0; r < nrows; ++r)
                    cells::atMut(result, rd.sub2ind(r, c, p)) =
                        cells::at(self, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c), subIdx(pageIdx, p)));
        return finalizeSlice(self, keel::move(result), mr);
    }
    if (t == ValueType::OBJECT) {
        auto &d = self.dims();
        Dims rd(nrows, ncols, npages);
        keel::SmallArray<keel::usize, 32> src(nrows * ncols * npages, mr ? mr : keel::default_allocator());
        for (keel::usize p = 0; p < npages; ++p)
            for (keel::usize c = 0; c < ncols; ++c)
                for (keel::usize r = 0; r < nrows; ++r)
                    src[rd.sub2ind(r, c, p)] =
                        d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c), subIdx(pageIdx, p));
        Dims resD = squeezePage ? Dims(nrows, ncols) : Dims(nrows, ncols, npages);
        return objects::gather(self, src.data(), resD, mr);
    }

    keel::usize es = elementSize(t);
    if (es == 0)
        throw numkit::Error(
            keel::format_small<96>("indexGet3D not supported for type '{}'", mtypeName(t)).c_str());

    auto &d = self.dims();
    if (nrows == 0 || ncols == 0 || npages == 0) {
        return finalizeSlice(self, squeezePage ? Value::matrixUninit(nrows, ncols, t, mr)
                                               : Value::matrix3dUninit(nrows, ncols, npages, t, mr), mr);
    }

    // Zero-copy COW slice views for contiguous 3-D sub-slabs:
    //  * `A(:, :, p0:p1)` / `A(:, :, p)` (contiguous full pages)
    //  * `A(:, c0:c1, p)` / `A(:, tx, rx)` (contiguous columns within one page!)
    if (rowIdx == nullptr && nrows == d.rows() && isContiguousSubscript(colIdx, ncols)) {
        const keel::usize c0 = colIdx ? colIdx[0] : 0u;
        if (c0 == 0u && ncols == d.cols() && isContiguousSubscript(pageIdx, npages)) {
            const keel::usize p0 = pageIdx ? pageIdx[0] : 0u;
            const Dims sd = squeezePage ? Dims(nrows, ncols) : Dims(nrows, ncols, npages);
            return makeSliceView(self, sd, d.sub2ind(0u, 0u, p0), mr);
        }
        if (npages == 1u) {
            const keel::usize p0 = pageIdx ? pageIdx[0] : 0u;
            return makeSliceView(self, Dims(nrows, ncols), d.sub2ind(0u, c0, p0), mr);
        }
    }

    auto result = squeezePage ? Value::matrixUninit(nrows, ncols, t, mr)
                              : Value::matrix3dUninit(nrows, ncols, npages, t, mr);

    const auto *src = static_cast<const keel::u8 *>(self.rawData());
    auto *dst = static_cast<keel::u8 *>(result.rawDataMut());

    // Contiguous page, column-fiber, or 3-D sub-box fast paths
    if (isContiguousSubscript(rowIdx, nrows)) {
        const keel::usize r0 = rowIdx ? rowIdx[0] : 0;
        const keel::usize colBytes = nrows * es;
        const keel::usize pageBytes = colBytes * ncols;
        const keel::usize totalBytes = pageBytes * npages;
        if (r0 == 0 && nrows == d.rows() && isContiguousSubscript(colIdx, ncols)) {
            const keel::usize c0 = colIdx ? colIdx[0] : 0;
            if (c0 == 0 && ncols == d.cols() && isContiguousSubscript(pageIdx, npages)) {
                const keel::usize p0 = pageIdx ? pageIdx[0] : 0;
                const keel::u8 *srcStart = src + d.sub2ind(0, 0, p0) * es;
                if (totalBytes >= (keel::usize{1} << 20)) {
                    keel::parallel_for(totalBytes, keel::usize{1} << 19,
                                       [dst, srcStart](keel::usize s, keel::usize e) noexcept {
                                           keel::mem_copy(dst + s, srcStart + s, e - s);
                                       });
                } else {
                    keel::mem_copy(dst, srcStart, totalBytes);
                }
                return finalizeSlice(self, keel::move(result), mr);
            }
            if (c0 == 0 && ncols == d.cols()) {
                if (totalBytes >= (keel::usize{1} << 19) && npages >= 2) {
                    const keel::usize grain = keel::max<keel::usize>(1, (keel::usize{1} << 18) / pageBytes);
                    keel::parallel_for(npages, grain,
                                       [=](keel::usize ps, keel::usize pe) noexcept {
                                           for (keel::usize p = ps; p < pe; ++p) {
                                               const keel::usize sp = subIdx(pageIdx, p);
                                               keel::mem_copy(dst + p * pageBytes,
                                                              src + d.sub2ind(0, 0, sp) * es,
                                                              pageBytes);
                                           }
                                       });
                } else {
                    for (keel::usize p = 0; p < npages; ++p) {
                        const keel::usize sp = subIdx(pageIdx, p);
                        keel::mem_copy(dst + p * pageBytes, src + d.sub2ind(0, 0, sp) * es, pageBytes);
                    }
                }
                return finalizeSlice(self, keel::move(result), mr);
            }
        }
        if (totalBytes >= (keel::usize{1} << 19) && npages >= 2) {
            const keel::usize grain = keel::max<keel::usize>(1, (keel::usize{1} << 18) / pageBytes);
            keel::parallel_for(npages, grain,
                               [=](keel::usize ps, keel::usize pe) noexcept {
                                   for (keel::usize p = ps; p < pe; ++p) {
                                       const keel::usize sp = subIdx(pageIdx, p);
                                       for (keel::usize c = 0; c < ncols; ++c) {
                                           const keel::usize sc = subIdx(colIdx, c);
                                           keel::mem_copy(dst + (p * ncols + c) * colBytes,
                                                          src + d.sub2ind(r0, sc, sp) * es,
                                                          colBytes);
                                       }
                                   }
                               });
        } else {
            for (keel::usize p = 0; p < npages; ++p) {
                const keel::usize sp = subIdx(pageIdx, p);
                for (keel::usize c = 0; c < ncols; ++c) {
                    const keel::usize sc = subIdx(colIdx, c);
                    keel::mem_copy(dst + (p * ncols + c) * colBytes,
                                   src + d.sub2ind(r0, sc, sp) * es,
                                   colBytes);
                }
            }
        }
        return finalizeSlice(self, keel::move(result), mr);
    }

    Dims rd(nrows, ncols, npages);
    for (keel::usize p = 0; p < npages; ++p) {
        const keel::usize sp = subIdx(pageIdx, p);
        for (keel::usize c = 0; c < ncols; ++c) {
            const keel::usize sc = subIdx(colIdx, c);
            for (keel::usize r = 0; r < nrows; ++r)
                keel::mem_copy(dst + rd.sub2ind(r, c, p) * es,
                               src + d.sub2ind(subIdx(rowIdx, r), sc, sp) * es, es);
        }
    }
    return finalizeSlice(self, keel::move(result), mr);   // all-real complex slice -> real
}

// ND slice: extract sub-tensor at given per-dim indices.
Value indexGetND(const Value &self, const keel::usize *const *perDimIdx,
                          const keel::usize *perDimCount,
                          keel::i32 nd,
                          keel::Allocator *mr)
{
    if (nd <= 0) return Value();
    if (nd == 1) return indexGet(self, perDimIdx[0], perDimCount[0], mr);
    if (nd == 2)
        return indexGet2D(self, perDimIdx[0], perDimCount[0],
                          perDimIdx[1], perDimCount[1], mr);
    if (nd == 3)
        return indexGet3D(self, perDimIdx[0], perDimCount[0],
                          perDimIdx[1], perDimCount[1],
                          perDimIdx[2], perDimCount[2], mr);

    ValueType t = self.type();
    const bool isCell = (t == ValueType::CELL);
    const bool isObj = (t == ValueType::OBJECT);
    keel::usize es = (isCell || isObj) ? 0 : elementSize(t);
    if (!isCell && !isObj && es == 0)
        throw numkit::Error(
            keel::format_small<96>("indexGetND not supported for type '{}'", mtypeName(t)).c_str());

    // Build output shape from perDimCount; trailing zero-extent dims
    // produce an empty tensor. MATLAB convention: trailing singleton
    // dims are stripped from a slice (so `A(:,:,k,1)` on a 4-D array
    // squeezes to 2-D). Middle singletons stay (`A(:,k,:)` is [m,1,p]).
    // Arrays are always ≥ 2-D, so we never strip below 2.
    keel::usize totalOut = 1;
    for (keel::i32 i = 0; i < nd; ++i) totalOut *= perDimCount[i];
    keel::i32 outNd = nd;
    while (outNd > 2 && perDimCount[outNd - 1] == 1) --outNd;
    if (totalOut == 0) {
        if (isObj)
            return objects::gather(self, nullptr, Dims(perDimCount, outNd), mr);
        return finalizeSlice(self, isCell ? cells::createND(perDimCount, outNd, mr)
                                          : Value::matrixNDUninit(perDimCount, outNd, t, mr), mr);
    }

    // Source strides (column-major) for the existing tensor's actual rank.
    auto &srcDims = self.dims();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    keel::usize srcStrides[kMaxNd];
    if (srcDims.ndim() > kMaxNd)
        throw numkit::Error("indexGetND: source rank exceeds 32");
    computeStridesColMajor(srcDims, srcStrides);
    const keel::i32 srcNd = srcDims.ndim();

    // Bounds check: for any dim i picked from perDimIdx[i], idx < srcDims.dim(i).
    // For dims i beyond the source's actual ndim, the source is implicitly
    // extended with trailing singletons — only idx == 0 is valid.
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::usize lim = (i < srcNd) ? srcDims.dim(i) : 1;
        if (perDimIdx[i] == nullptr) {
            if (perDimCount[i] > lim)
                throw numkit::Error(
                    keel::format_small<128>(
                        "Index exceeds array dimensions (dim {}: {} > {})",
                        i + 1, perDimCount[i], lim).c_str());
            continue;
        }
        for (keel::usize k = 0; k < perDimCount[i]; ++k)
            if (perDimIdx[i][k] >= lim)
                throw numkit::Error(
                    keel::format_small<128>(
                        "Index exceeds array dimensions (dim {}: {} > {})",
                        i + 1, perDimIdx[i][k] + 1, lim).c_str());
    }

    const keel::i32 loopN = keel::min(nd, srcNd);
    // Zero-copy COW slice view for 4D+ contiguous leading-colon slabs (e.g. `A(:,:,:,k)` or `A(:,:,c0:c1,k)`).
    if (!isObj && !isCell) {
        keel::i32 startAx = 0;
        keel::discard(coalesceLeadingColons(srcDims, perDimIdx, perDimCount, nd, startAx));
        if (startAx > 0) {
            bool singleContigSpan = isContiguousSubscript(perDimIdx[startAx], perDimCount[startAx]);
            for (keel::i32 ax = startAx + 1; ax < nd && singleContigSpan; ++ax) {
                if (perDimCount[ax] != 1u)
                    singleContigSpan = false;
            }
            if (singleContigSpan) {
                keel::usize elemOff = 0u;
                for (keel::i32 ax = startAx; ax < loopN; ++ax)
                    elemOff += subIdx(perDimIdx[ax], 0u) * srcStrides[ax];
                return makeSliceView(self, Dims(perDimCount, outNd), elemOff, mr);
            }
        }
    }

    Value result;
    if (!isObj) {
        result = isCell ? cells::createND(perDimCount, outNd, mr)
                        : Value::matrixNDUninit(perDimCount, outNd, t, mr);
    }

    Dims outIter(perDimCount, nd);
    keel::usize coords[kMaxNd] = {0};
    keel::usize outIdx = 0;
    if (isObj) {
        // Object N-D slice: collect source linear offsets, then gather with
        // the per-element value/handle rule into the output-shaped array.
        keel::SmallArray<keel::usize, 32> src(totalOut, mr ? mr : keel::default_allocator());
        do {
            keel::usize srcOff = 0;
            for (keel::i32 i = 0; i < loopN; ++i)
                srcOff += subIdx(perDimIdx[i], coords[i]) * srcStrides[i];
            src[outIdx++] = srcOff;
        } while (incrementCoords(coords, outIter));
        return objects::gather(self, src.data(), Dims(perDimCount, outNd), mr);
    }
    if (isCell) {
        do {
            keel::usize srcOff = 0;
            for (keel::i32 i = 0; i < loopN; ++i)
                srcOff += subIdx(perDimIdx[i], coords[i]) * srcStrides[i];
            cells::atMut(result, outIdx) = cells::at(self, srcOff);
            ++outIdx;
        } while (incrementCoords(coords, outIter));
    } else {
        const auto *src = static_cast<const keel::u8 *>(self.rawData());
        auto *dst = static_cast<keel::u8 *>(result.rawDataMut());

        keel::i32 startAxis = 0;
        const keel::usize contigElems =
            coalesceLeadingColons(srcDims, perDimIdx, perDimCount, nd, startAxis);

        if (startAxis > 0) {
            const keel::usize slabBytes = contigElems * es;
            forEachOuterSlabOffset(startAxis, nd, loopN, perDimIdx, perDimCount, srcStrides,
                                   [&](keel::usize srcOff) {
                                       keel::mem_copy(dst + outIdx * es, src + srcOff * es, slabBytes);
                                       outIdx += contigElems;
                                   });
        } else if (isContiguousSubscript(perDimIdx[0], perDimCount[0])) {
            const keel::usize r0 = perDimIdx[0] ? perDimIdx[0][0] : 0;
            const keel::usize n0 = perDimCount[0];
            const keel::usize colBytes = n0 * es;
            forEachOuterSlabOffset(1, nd, loopN, perDimIdx, perDimCount, srcStrides,
                                   [&](keel::usize baseOff) {
                                       keel::mem_copy(dst + outIdx * es,
                                                      src + (baseOff + r0) * es,
                                                      colBytes);
                                       outIdx += n0;
                                   });
        } else {
            const keel::usize *idx0 = perDimIdx[0];
            const keel::usize n0 = perDimCount[0];
            forEachOuterSlabOffset(1, nd, loopN, perDimIdx, perDimCount, srcStrides,
                                   [&](keel::usize baseOff) {
                                       const keel::u8 *srcCol = src + baseOff * es;
                                       for (keel::usize r = 0; r < n0; ++r) {
                                           keel::mem_copy(dst + outIdx * es, srcCol + idx0[r] * es, es);
                                           ++outIdx;
                                       }
                                   });
        }
    }

    return finalizeSlice(self, keel::move(result), mr);   // all-real complex slice -> real
}


} // namespace numkit
