#include "value_internal.hpp"

namespace numkit {

namespace {

template <typename T>
void gatherMaskedRange(const T *src, const keel::u8 *mask, T *dst, keel::usize s, keel::usize e) noexcept
{
    keel::usize k = 0;
    for (keel::usize i = s; i < e; ++i) {
        if (mask[i])
            dst[k++] = src[i];
    }
}

void gatherMaskedBytes(const keel::u8 *src, const keel::u8 *mask, keel::u8 *dst,
                       keel::usize s, keel::usize e, keel::usize es) noexcept
{
    switch (es) {
    case 8:
        gatherMaskedRange(reinterpret_cast<const keel::u64 *>(src), mask,
                          reinterpret_cast<keel::u64 *>(dst), s, e);
        break;
    case 4:
        gatherMaskedRange(reinterpret_cast<const keel::u32 *>(src), mask,
                          reinterpret_cast<keel::u32 *>(dst), s, e);
        break;
    case 2:
        gatherMaskedRange(reinterpret_cast<const keel::u16 *>(src), mask,
                          reinterpret_cast<keel::u16 *>(dst), s, e);
        break;
    case 1:
        gatherMaskedRange(reinterpret_cast<const keel::u8 *>(src), mask,
                          reinterpret_cast<keel::u8 *>(dst), s, e);
        break;
    case 16:
        gatherMaskedRange(reinterpret_cast<const keel::c64 *>(src), mask,
                          reinterpret_cast<keel::c64 *>(dst), s, e);
        break;
    default: {
        keel::usize k = 0;
        for (keel::usize i = s; i < e; ++i)
            if (mask[i])
                keel::mem_copy(dst + k++ * es, src + i * es, es);
        break;
    }
    }
}

} // namespace

// Logical indexing: extract elements where mask is true → row vector of same type.
static Value logicalIndexImpl(const Value &self, const keel::u8 *mask, keel::usize maskLen, keel::Allocator *mr)
{
    // Check for true values beyond array bounds
    for (keel::usize i = self.numel(); i < maskLen; ++i)
        if (mask[i])
            throw numkit::Error("Index exceeds the number of array elements");
    const keel::usize n = keel::min(maskLen, self.numel());

    const ValueType t = self.type();
    const bool isPod = (t == ValueType::DOUBLE || t == ValueType::COMPLEX ||
                        t == ValueType::COMPLEX_SINGLE || t == ValueType::LOGICAL ||
                        t == ValueType::CHAR || t == ValueType::SINGLE || isIntegerType(t));

    // Parallel two-pass count + typed uninitialized gather for large POD arrays.
    if (isPod && n >= 65536u) {
        constexpr keel::usize kMaxChunks = 64u;
        const keel::usize chunkSize = (n + kMaxChunks - 1u) / kMaxChunks;
        const keel::usize nChunks   = (n + chunkSize - 1u) / chunkSize;
        keel::usize counts[kMaxChunks]{};
        keel::usize offsets[kMaxChunks]{};

        keel::parallel_for(nChunks, 2u, [&](keel::usize c0, keel::usize c1) {
            for (keel::usize c = c0; c < c1; ++c) {
                const keel::usize s = c * chunkSize;
                const keel::usize e = keel::min(n, s + chunkSize);
                keel::usize cnt = 0;
                for (keel::usize i = s; i < e; ++i)
                    cnt += keel::as<keel::usize>(mask[i] != 0u);
                counts[c] = cnt;
            }
        }, 8u);

        keel::usize selected = 0;
        for (keel::usize c = 0; c < nChunks; ++c) {
            offsets[c] = selected;
            selected += counts[c];
        }

        const bool rowResult = (!self.dims().is3D() && self.dims().ndim() <= 2
                                && self.dims().rows() == 1 && self.dims().cols() != 1);
        const keel::usize rr = rowResult ? 1 : selected;
        const keel::usize cc = rowResult ? selected : 1;

        Value result = Value::matrixUninit(rr, cc, t, mr);
        if (selected == 0)
            return result;

        const keel::usize es = elementSize(t);
        const auto *src = static_cast<const keel::u8 *>(self.rawData());
        auto *dst       = static_cast<keel::u8 *>(result.rawDataMut());

        keel::parallel_for(nChunks, 2u, [&](keel::usize c0, keel::usize c1) {
            for (keel::usize c = c0; c < c1; ++c) {
                if (counts[c] == 0) continue;
                const keel::usize s = c * chunkSize;
                const keel::usize e = keel::min(n, s + chunkSize);
                gatherMaskedBytes(src, mask, dst + offsets[c] * es, s, e, es);
            }
        }, 8u);
        return result;
    }

    // Count selected elements
    keel::usize selected = 0;
    for (keel::usize i = 0; i < n; ++i)
        selected += keel::as<keel::usize>(mask[i] != 0u);

    // Shape: 1-D row vector source → row result; all matrices/cols/N-D → column result
    bool rowResult = (!self.dims().is3D() && self.dims().ndim() <= 2
                      && self.dims().rows() == 1 && self.dims().cols() != 1);
    keel::usize rr = rowResult ? 1 : selected;
    keel::usize cc = rowResult ? selected : 1;

    switch (t) {
    case ValueType::DOUBLE: {
        auto result = Value::matrixUninit(rr, cc, ValueType::DOUBLE, mr);
        if (selected > 0)
            gatherMaskedRange(self.data<keel::f64>(), mask, result.dataMut<keel::f64>(), 0, n);
        return result;
    }
    case ValueType::COMPLEX: {
        auto result = createComplexMatrixUninit(rr, cc, mr);
        if (selected > 0)
            gatherMaskedRange(self.data<keel::c64>(), mask, result.dataMut<keel::c64>(), 0, n);
        return result;
    }
    case ValueType::COMPLEX_SINGLE: {
        auto result = createComplexSingleMatrixUninit(rr, cc, mr);
        if (selected > 0)
            gatherMaskedRange(self.data<keel::c32>(), mask, result.dataMut<keel::c32>(), 0, n);
        return result;
    }
    case ValueType::LOGICAL: {
        auto result = Value::matrixUninit(rr, cc, ValueType::LOGICAL, mr);
        if (selected > 0)
            gatherMaskedRange(self.logicalSpan().data(), mask, result.logicalSpanMut().data(), 0, n);
        return result;
    }
    case ValueType::CHAR: {
        auto result = Value::matrixUninit(rr, cc, ValueType::CHAR, mr);
        if (selected > 0)
            gatherMaskedRange(self.data<char>(), mask, result.dataMut<char>(), 0, n);
        return result;
    }
    case ValueType::CELL: {
        auto result = cells::create(rr, cc, mr);
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i])
                cells::atMut(result, k++) = cells::at(self, i);
        return result;
    }
    case ValueType::STRING: {
        auto result = strings::array(rr, cc, mr);
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i])
                strings::copySlot(result, k++, self, i);
        return result;
    }
    case ValueType::STRUCT: {
        auto result = structs::createArray(rr, cc, mr);
        if (!ValueInternalAccess::heap(self)->structs().fieldOrder.empty()) {
            ValueInternalAccess::heap(result)->structs().fieldOrder = ValueInternalAccess::heap(self)->structs().fieldOrder.clone(ValueInternalAccess::heap(result)->alloc);
        } else {
            auto fnms = structs::fieldNamesInOrder(self);
            ValueInternalAccess::heap(result)->structs().fieldOrder = fnms.clone(ValueInternalAccess::heap(result)->alloc);
        }
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i) {
            if (mask[i]) {
                const auto &src = ValueInternalAccess::heap(self)->structs().elems[i];
                ValueInternalAccess::heap(result)->structs().elems[k++] = src.clone(ValueInternalAccess::heap(result)->alloc);
            }
        }
        return result;
    }
    case ValueType::OBJECT: {
        keel::SmallArray<keel::usize, 32> sel(mr ? mr : keel::default_allocator());
        sel.reserve(rr * cc);
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i])
                sel.push_back(i);
        return objects::gather(self, sel.data(), Dims(rr, cc), mr);
    }
    // Typed integer / single: raw memcpy per selected element.
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
    case ValueType::SINGLE: {
        keel::usize es = elementSize(t);
        auto result = Value::matrixUninit(rr, cc, t, mr);
        if (selected > 0)
            gatherMaskedBytes(static_cast<const keel::u8 *>(self.rawData()), mask,
                              static_cast<keel::u8 *>(result.rawDataMut()), 0, n, es);
        return result;
    }
    default:
        throw numkit::Error(
            keel::format_small<96>("logicalIndex not supported for type '{}'", mtypeName(t)).c_str());
    }
}

Value logicalIndex(const Value &self, const keel::u8 *mask, keel::usize maskLen, keel::Allocator *mr)
{
    Value out = logicalIndexImpl(self, mask, maskLen, mr);
    if (self.isRankedMatrix() && !out.isObject())
        out.stampRankedMatrix(2u);
    return out;
}

// ============================================================
// Index resolution — convert Value index to keel::Array<keel::usize> (0-based)
// ============================================================

keel::usize checkedScalarIndex(keel::f64 v)
{
    keel::usize out0 = 0;
    if (!tryIndex0(v, out0))
        throw numkit::Error(
            "Array indices must be positive integers or logical values.");
    return out0;
}

keel::Array<keel::usize> resolveIndices(const Value &idx, keel::usize dimSize,
                                               keel::Allocator *alloc)
{
    keel::Array<keel::usize> out(alloc);
    if (idx.isChar() && idx.numel() == 1 && idx.data<char>()[0] == ':') {
        out.resize(dimSize);
        for (keel::usize i = 0; i < dimSize; ++i)
            out[i] = i;
    } else if (idx.isLogical()) {
        const keel::u8 *m = idx.logicalSpan().data();
        for (keel::usize i = dimSize; i < idx.numel(); ++i)
            if (m[i])
                throw numkit::Error("Index exceeds the number of array elements");
        keel::usize n = keel::min(idx.numel(), dimSize);
        for (keel::usize i = 0; i < n; ++i)
            if (m[i])
                out.push_back(i);
    } else if (vm::isDoubleScalar(idx)) {
        keel::usize ii = checkedScalarIndex(idx.toScalar());
        if (ii >= dimSize)
            throw numkit::Error("Index exceeds array dimensions");
        out.push_back(ii);
    } else if (idx.type() == ValueType::DOUBLE) {
        const keel::usize n = idx.numel();
        const keel::f64 *ixd = idx.data<keel::f64>();
        const keel::f64 limit_d = keel::as<keel::f64>(dimSize);
        out.resize(n);
        keel::usize *dst = out.data();
        for (keel::usize i = 0; i < n; ++i) {
            const keel::f64 v = ixd[i];
            if (v >= 1.0 && v <= limit_d) [[likely]] {
                const keel::usize k = keel::as<keel::usize>(v);
                if (keel::as<keel::f64>(k) == v) [[likely]] {
                    dst[i] = k - 1;
                    continue;
                }
            }
            keel::usize ii = checkedScalarIndex(v);
            if (ii >= dimSize)
                throw numkit::Error("Index exceeds array dimensions");
            dst[i] = ii;
        }
    } else {
        // Any non-logical numeric index: single, integer types, or a
        // char vector (code points) — MATLAB accepts them all. elemAsDouble
        // reads each generically (doubleData() throws "Not a double array" for
        // non-DOUBLE index arrays, e.g. A(int32([1 3]))).
        out.reserve(idx.numel());
        for (keel::usize i = 0; i < idx.numel(); ++i) {
            keel::usize ii = checkedScalarIndex(elemAsDouble(idx, i));
            if (ii >= dimSize)
                throw numkit::Error("Index exceeds array dimensions");
            out.push_back(ii);
        }
    }
    return out;
}

keel::Array<keel::usize> resolveIndicesUnchecked(const Value &idx,
                                                        keel::Allocator *alloc)
{
    keel::Array<keel::usize> out(alloc);
    if (idx.isChar() && idx.numel() == 1 && idx.data<char>()[0] == ':') {
        // Colon in unchecked context — caller must handle this separately
        return out;
    }
    if (idx.isLogical()) {
        const keel::u8 *m = idx.logicalSpan().data();
        for (keel::usize i = 0; i < idx.numel(); ++i)
            if (m[i])
                out.push_back(i);
    } else if (vm::isDoubleScalar(idx) || vm::isLogicalScalar(idx)) {
        out.push_back(checkedScalarIndex(idx.toScalar()));
    } else if (idx.type() == ValueType::DOUBLE) {
        const keel::usize n = idx.numel();
        const keel::f64 *ixd = idx.data<keel::f64>();
        out.resize(n);
        keel::usize *dst = out.data();
        for (keel::usize i = 0; i < n; ++i) {
            keel::usize u0 = 0;
            if (tryIndex0(ixd[i], u0)) [[likely]] {
                dst[i] = u0;
            } else {
                dst[i] = checkedScalarIndex(ixd[i]);
            }
        }
    } else {
        // See resolveIndices: integer/single/char index arrays read via the
        // generic elemAsDouble, not the DOUBLE-only doubleData().
        out.reserve(idx.numel());
        for (keel::usize i = 0; i < idx.numel(); ++i)
            out.push_back(checkedScalarIndex(elemAsDouble(idx, i)));
    }
    return out;
}


// ============================================================
// Type-preserving index deletion
// ============================================================

void indexDelete(Value &self, const keel::usize *indices, keel::usize count, keel::Allocator *mr)
{
    ValueType t = self.type();
    // STRING elements are variable-length strings, not fixed-width bytes, so the
    // memcpy-based path below would silently produce zero-sized output
    // (elementSize(STRING) == 0). Reject up-front alongside the other
    // structurally-incompatible types.
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::EMPTY
        || t == ValueType::STRING)
        throw numkit::Error(
            keel::format_small<96>("Delete indexing not supported for type '{}'", mtypeName(t)).c_str());

    keel::usize n = self.numel();
    keel::Allocator *tmpAlloc = mr ? mr : keel::default_allocator();
    keel::SmallArray<keel::u8, 64> del(n, keel::u8{0}, tmpAlloc);
    for (keel::usize k = 0; k < count; ++k)
        if (indices[k] < n)
            del[indices[k]] = 1;

    keel::usize remaining = 0;
    for (keel::usize i = 0; i < n; ++i)
        if (!del[i])
            ++remaining;
    // MATLAB: 1D delete always produces row vector, except column vectors stay column
    bool isRow = !(self.dims().cols() == 1 && self.dims().rows() > 1);

    if (t == ValueType::CELL) {
        const auto &src = cells::items(self);
        auto result = isRow ? cells::create(1, remaining, mr) : cells::create(remaining, 1, mr);
        MutCellView dst(result);
        keel::usize j = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (!del[i])
                dst[j++] = src[i];
        self = keel::move(result);
        return;
    }

    if (t == ValueType::OBJECT) {
        keel::SmallArray<keel::usize, 64> kept(tmpAlloc);
        kept.reserve(remaining);
        for (keel::usize i = 0; i < n; ++i)
            if (!del[i])
                kept.push_back(i);
        Dims rd = isRow ? Dims(keel::usize{1}, remaining) : Dims(remaining, keel::usize{1});
        self = objects::gather(self, kept.data(), rd, mr);
        return;
    }

    keel::usize es = elementSize(t);
    auto result = isRow ? Value::matrix(1, remaining, t, mr)
                        : Value::matrix(remaining, 1, t, mr);
    if (remaining > 0 && es > 0) {
        const auto *src = static_cast<const keel::u8 *>(self.rawData());
        auto *dst = static_cast<keel::u8 *>(result.rawDataMut());
        keel::usize j = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (!del[i])
                keel::mem_copy(dst + j++ * es, src + i * es, es);
    }
    self = keel::move(result);
}

void indexDelete2D(Value &self, const keel::usize *rowIdx, keel::usize nrows,
                           const keel::usize *colIdx, keel::usize ncols,
                           keel::Allocator *mr)
{
    ValueType t = self.type();
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::EMPTY
        || t == ValueType::STRING)
        throw numkit::Error(
            keel::format_small<96>("Delete indexing not supported for type '{}'", mtypeName(t)).c_str());

    keel::usize R = self.dims().rows(), C = self.dims().cols();
    keel::Allocator *tmpAlloc = mr ? mr : keel::default_allocator();

    if (ncols == C) {
        // Delete rows
        keel::SmallArray<keel::u8, 64> delR(R, keel::u8{0}, tmpAlloc);
        for (keel::usize k = 0; k < nrows; ++k)
            if (rowIdx[k] < R)
                delR[rowIdx[k]] = 1;
        keel::usize newR = 0;
        for (keel::usize r = 0; r < R; ++r)
            if (!delR[r])
                ++newR;

        if (t == ValueType::CELL) {
            const auto &src = cells::items(self);
            auto result = cells::create(newR, C, mr);
            MutCellView dst(result);
            keel::usize ri = 0;
            for (keel::usize r = 0; r < R; ++r)
                if (!delR[r]) {
                    for (keel::usize c = 0; c < C; ++c)
                        dst[c * newR + ri] = src[c * R + r];
                    ri++;
                }
            self = keel::move(result);
        } else if (t == ValueType::OBJECT) {
            keel::SmallArray<keel::usize, 64> kept(tmpAlloc);
            kept.reserve(newR * C);
            for (keel::usize c = 0; c < C; ++c)
                for (keel::usize r = 0; r < R; ++r)
                    if (!delR[r])
                        kept.push_back(c * R + r);
            self = objects::gather(self, kept.data(), Dims(newR, C), mr);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix(newR, C, t, mr);
            if (newR > 0 && es > 0) {
                const auto *src = static_cast<const keel::u8 *>(self.rawData());
                auto *dst = static_cast<keel::u8 *>(result.rawDataMut());
                keel::usize ri = 0;
                for (keel::usize r = 0; r < R; ++r)
                    if (!delR[r]) {
                        for (keel::usize c = 0; c < C; ++c)
                            keel::mem_copy(dst + (c * newR + ri) * es,
                                           src + (c * R + r) * es, es);
                        ri++;
                    }
            }
            self = keel::move(result);
        }
    } else if (nrows == R) {
        // Delete columns
        keel::SmallArray<keel::u8, 64> delC(C, keel::u8{0}, tmpAlloc);
        for (keel::usize k = 0; k < ncols; ++k)
            if (colIdx[k] < C)
                delC[colIdx[k]] = 1;
        keel::usize newC = 0;
        for (keel::usize c = 0; c < C; ++c)
            if (!delC[c])
                ++newC;

        if (t == ValueType::CELL) {
            const auto &src = cells::items(self);
            auto result = cells::create(R, newC, mr);
            MutCellView dst(result);
            keel::usize ci = 0;
            for (keel::usize c = 0; c < C; ++c)
                if (!delC[c]) {
                    for (keel::usize r = 0; r < R; ++r)
                        dst[ci * R + r] = src[c * R + r];
                    ci++;
                }
            self = keel::move(result);
        } else if (t == ValueType::OBJECT) {
            keel::SmallArray<keel::usize, 64> kept(tmpAlloc);
            kept.reserve(R * newC);
            for (keel::usize c = 0; c < C; ++c)
                if (!delC[c])
                    for (keel::usize r = 0; r < R; ++r)
                        kept.push_back(c * R + r);
            self = objects::gather(self, kept.data(), Dims(R, newC), mr);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix(R, newC, t, mr);
            if (newC > 0 && es > 0) {
                const auto *src = static_cast<const keel::u8 *>(self.rawData());
                auto *dst = static_cast<keel::u8 *>(result.rawDataMut());
                keel::usize ci = 0;
                for (keel::usize c = 0; c < C; ++c)
                    if (!delC[c]) {
                        keel::mem_copy(dst + ci * R * es, src + c * R * es, R * es);
                        ci++;
                    }
            }
            self = keel::move(result);
        }
    } else {
        throw numkit::Error(
            "Cannot delete from both rows and columns simultaneously");
    }
}

void indexDelete3D(Value &self, const keel::usize *rowIdx, keel::usize nrows,
                           const keel::usize *colIdx, keel::usize ncols,
                           const keel::usize *pageIdx, keel::usize npages,
                           keel::Allocator *mr)
{
    ValueType t = self.type();
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::EMPTY
        || t == ValueType::STRING)
        throw numkit::Error(
            keel::format_small<96>("Delete indexing not supported for type '{}'", mtypeName(t)).c_str());

    keel::usize R = self.dims().rows(), C = self.dims().cols(), P = self.dims().pages();
    keel::Allocator *tmpAlloc = mr ? mr : keel::default_allocator();

    // Exactly one dimension must be a proper subset; the other two must be fully selected
    bool fullR = (nrows == R), fullC = (ncols == C), fullP = (npages == P);
    keel::i32 partialCount = (!fullR ? 1 : 0) + (!fullC ? 1 : 0) + (!fullP ? 1 : 0);
    if (partialCount != 1)
        throw numkit::Error(
            "3D delete requires exactly one dimension to be partially selected");

    if (!fullP) {
        // Delete pages
        keel::SmallArray<keel::u8, 64> delP(P, keel::u8{0}, tmpAlloc);
        for (keel::usize k = 0; k < npages; ++k)
            if (pageIdx[k] < P) delP[pageIdx[k]] = 1;
        keel::usize newP = 0;
        for (keel::usize p = 0; p < P; ++p)
            if (!delP[p])
                ++newP;

        if (t == ValueType::CELL) {
            auto result = cells::create3D(R, C, newP, mr);
            Dims rd(R, C, newP);
            keel::usize pi = 0;
            for (keel::usize p = 0; p < P; ++p)
                if (!delP[p]) {
                    for (keel::usize c = 0; c < C; ++c)
                        for (keel::usize r = 0; r < R; ++r)
                            cells::atMut(result, rd.sub2ind(r, c, pi)) =
                                cells::at(self, self.dims().sub2ind(r, c, p));
                    pi++;
                }
            self = keel::move(result);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix3d(R, C, newP, t, mr);
            keel::usize sliceBytes = R * C * es;
            const auto *src = static_cast<const keel::u8 *>(self.rawData());
            auto *dst = static_cast<keel::u8 *>(result.rawDataMut());
            keel::usize pi = 0;
            for (keel::usize p = 0; p < P; ++p)
                if (!delP[p])
                    keel::mem_copy(dst + pi++ * sliceBytes, src + p * sliceBytes, sliceBytes);
            self = keel::move(result);
        }
    } else if (!fullR) {
        // Delete rows (across all pages)
        keel::SmallArray<keel::u8, 64> delR(R, keel::u8{0}, tmpAlloc);
        for (keel::usize k = 0; k < nrows; ++k)
            if (rowIdx[k] < R) delR[rowIdx[k]] = 1;
        keel::usize newR = 0;
        for (keel::usize r = 0; r < R; ++r)
            if (!delR[r])
                ++newR;

        if (t == ValueType::CELL) {
            auto result = cells::create3D(newR, C, P, mr);
            Dims rd(newR, C, P);
            for (keel::usize p = 0; p < P; ++p) {
                keel::usize ri = 0;
                for (keel::usize r = 0; r < R; ++r)
                    if (!delR[r]) {
                        for (keel::usize c = 0; c < C; ++c)
                            cells::atMut(result, rd.sub2ind(ri, c, p)) =
                                cells::at(self, self.dims().sub2ind(r, c, p));
                        ri++;
                    }
            }
            self = keel::move(result);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix3d(newR, C, P, t, mr);
            const auto *src = static_cast<const keel::u8 *>(self.rawData());
            auto *dst = static_cast<keel::u8 *>(result.rawDataMut());
            for (keel::usize p = 0; p < P; ++p) {
                keel::usize ri = 0;
                for (keel::usize r = 0; r < R; ++r)
                    if (!delR[r]) {
                        for (keel::usize c = 0; c < C; ++c)
                            keel::mem_copy(
                                dst + (p * newR * C + c * newR + ri) * es,
                                src + (p * R * C + c * R + r) * es, es);
                        ri++;
                    }
            }
            self = keel::move(result);
        }
    } else {
        // Delete columns (across all pages)
        keel::SmallArray<keel::u8, 64> delC(C, keel::u8{0}, tmpAlloc);
        for (keel::usize k = 0; k < ncols; ++k)
            if (colIdx[k] < C) delC[colIdx[k]] = 1;
        keel::usize newC = 0;
        for (keel::usize c = 0; c < C; ++c)
            if (!delC[c])
                ++newC;

        if (t == ValueType::CELL) {
            auto result = cells::create3D(R, newC, P, mr);
            Dims rd(R, newC, P);
            for (keel::usize p = 0; p < P; ++p) {
                keel::usize ci = 0;
                for (keel::usize c = 0; c < C; ++c)
                    if (!delC[c]) {
                        for (keel::usize r = 0; r < R; ++r)
                            cells::atMut(result, rd.sub2ind(r, ci, p)) =
                                cells::at(self, self.dims().sub2ind(r, c, p));
                        ci++;
                    }
            }
            self = keel::move(result);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix3d(R, newC, P, t, mr);
            const auto *src = static_cast<const keel::u8 *>(self.rawData());
            auto *dst = static_cast<keel::u8 *>(result.rawDataMut());
            for (keel::usize p = 0; p < P; ++p) {
                keel::usize ci = 0;
                for (keel::usize c = 0; c < C; ++c)
                    if (!delC[c]) {
                        keel::mem_copy(
                            dst + (p * R * newC + ci * R) * es,
                            src + (p * R * C + c * R) * es, R * es);
                        ci++;
                    }
            }
            self = keel::move(result);
        }
    }
}

void indexDeleteND(Value &self, const keel::usize *const *perDimIdx,
                           const keel::usize *perDimCount,
                           keel::i32 nd,
                           keel::Allocator *mr)
{
    if (nd <= 0) return;
    if (nd == 1) { indexDelete(self, perDimIdx[0], perDimCount[0], mr); return; }
    if (nd == 2) {
        indexDelete2D(self, perDimIdx[0], perDimCount[0],
                      perDimIdx[1], perDimCount[1], mr);
        return;
    }
    if (nd == 3) {
        indexDelete3D(self, perDimIdx[0], perDimCount[0],
                      perDimIdx[1], perDimCount[1],
                      perDimIdx[2], perDimCount[2], mr);
        return;
    }

    ValueType t = self.type();
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::EMPTY
        || t == ValueType::STRING)
        throw numkit::Error(
            keel::format_small<96>("Delete indexing not supported for type '{}'", mtypeName(t)).c_str());

    auto &d = self.dims();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (d.ndim() > kMaxNd)
        throw numkit::Error("indexDeleteND: target rank exceeds 32");
    const keel::i32 srcNd = d.ndim();

    // Find the partial axis. All other axes must be the full range.
    keel::i32 partial = -1;
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::usize lim = (i < srcNd) ? d.dim(i) : 1;
        if (perDimCount[i] != lim) {
            if (partial != -1)
                throw numkit::Error(
                    "ND delete requires exactly one dimension to be partially selected");
            partial = i;
        }
    }
    if (partial == -1)
        throw numkit::Error(
            "ND delete requires exactly one dimension to be partially selected");
    if (partial >= srcNd)
        throw numkit::Error(
            "ND delete: partial axis exceeds source rank");

    keel::Allocator *tmpAlloc = mr ? mr : keel::default_allocator();
    const keel::usize axisLen = d.dim(partial);
    keel::SmallArray<keel::u8, 64> delMask(axisLen, keel::u8{0}, tmpAlloc);
    for (keel::usize k = 0; k < perDimCount[partial]; ++k)
        if (perDimIdx[partial][k] < axisLen)
            delMask[perDimIdx[partial][k]] = 1;
    keel::usize newLen = 0;
    for (keel::usize i = 0; i < axisLen; ++i)
        if (!delMask[i])
            ++newLen;

    keel::usize newShape[kMaxNd];
    for (keel::i32 i = 0; i < srcNd; ++i)
        newShape[i] = (i == partial) ? newLen : d.dim(i);

    const bool isCell = (t == ValueType::CELL);
    const keel::usize es = isCell ? 0 : elementSize(t);
    if (!isCell && es == 0)
        throw numkit::Error(
            keel::format_small<96>("indexDeleteND not supported for type '{}'", mtypeName(t)).c_str());

    Value result = isCell ? cells::createND(newShape, srcNd, mr)
                           : Value::matrixND(newShape, srcNd, t, mr);
    if (newLen == 0) {
        self = keel::move(result);
        return;
    }

    keel::usize srcStrides[kMaxNd], dstStrides[kMaxNd];
    computeStridesColMajor(d, srcStrides);
    Dims newDims(newShape, srcNd);
    computeStridesColMajor(newDims, dstStrides);

    // Per-axis-value compressed-output index.
    keel::SmallArray<keel::usize, 64> remap(axisLen, keel::usize{0}, tmpAlloc);
    {
        keel::usize j = 0;
        for (keel::usize i = 0; i < axisLen; ++i)
            if (!delMask[i]) remap[i] = j++;
    }

    auto *dstRaw = isCell ? nullptr : static_cast<keel::u8 *>(result.rawDataMut());
    const auto *srcRaw = isCell ? nullptr : static_cast<const keel::u8 *>(self.rawData());

    keel::usize coords[kMaxNd] = {0};
    do {
        if (delMask[coords[partial]])
            continue;
        keel::usize srcOff = 0, dstOff = 0;
        for (keel::i32 i = 0; i < srcNd; ++i) {
            srcOff += coords[i] * srcStrides[i];
            const keel::usize dc = (i == partial) ? remap[coords[i]] : coords[i];
            dstOff += dc * dstStrides[i];
        }
        if (isCell)
            cells::atMut(result, dstOff) = cells::at(self, srcOff);
        else
            keel::mem_copy(dstRaw + dstOff * es, srcRaw + srcOff * es, es);
    } while (incrementCoords(coords, d));

    self = keel::move(result);
}


} // namespace numkit
