#include "value_internal.hpp"
#include <numkit/value/sparse_ops.hpp>

namespace numkit {

// 1D slice: extract elements at given linear indices.
Value reshape2D(const Value &self, keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    if (checkedMulSize(rows, cols) != self.numel())
        throw numkit::Error("reshape: number of elements must not change");
    if (self.isSparse())
        return sparseReshape(self, rows, cols, mr);
    if (self.numel() == 1)
        return self;  // 1x1 reshape is a no-op (matrix(1,1,DOUBLE) is inline, no buffer)
    if (self.isObject())
        return objects::reshape(self, Dims(rows, cols), mr);
    if (self.dims().ndim() == 2 && self.dims().rows() == rows && self.dims().cols() == cols
        && (!mr || (ValueInternalAccess::isHeap(self) && ValueInternalAccess::heap(self)->alloc == mr))) {
        return self;
    }
    if (self.type() == ValueType::STRUCT) {
        Value r = structs::createArray(rows, cols, mr);
        ValueInternalAccess::heap(r)->structs().fieldOrder = ValueInternalAccess::heap(self)->structs().fieldOrder.clone(ValueInternalAccess::heap(r)->alloc);
        const auto &src = ValueInternalAccess::heap(self)->structs().elems;
        auto &dst = ValueInternalAccess::heap(r)->structs().elems;
        for (keel::usize i = 0; i < src.size() && i < dst.size(); ++i)
            dst[i] = src[i].clone(ValueInternalAccess::heap(r)->alloc);
        return r;
    }
    if (self.type() == ValueType::CELL || self.type() == ValueType::STRING) {
        Value r = (self.type() == ValueType::CELL) ? cells::create(rows, cols, mr)
                                              : strings::array(rows, cols, mr);
        const auto &src = cells::items(self);
        MutCellView dst(r);
        for (keel::usize i = 0; i < src.size() && i < dst.size(); ++i)
            dst[i] = src[i];
        return r;
    }
    if (ValueInternalAccess::isHeap(self) && ValueInternalAccess::heap(self)->isDense() && ValueInternalAccess::heap(self)->dense().buffer
        && (!mr || ValueInternalAccess::heap(self)->dense().buffer->allocator() == mr)) {
        DataBuffer *srcBuf = ValueInternalAccess::heap(self)->dense().buffer;
        if (srcBuf->owns()) {
            Value r;
            HeapGuard h(HeapObject::createDense(self.type(), mr ? mr : ValueInternalAccess::heap(self)->alloc));
            h->dims = {rows, cols};
            h->dense().buffer = srcBuf;
            srcBuf->addRef();
            ValueInternalAccess::heapMut(r) = h.release();
            return r;
        }
        if (srcBuf->isSlice()) {
            Value r;
            HeapGuard h(HeapObject::createDense(self.type(), mr ? mr : ValueInternalAccess::heap(self)->alloc));
            h->dims = {rows, cols};
            h->dense().buffer = DataBuffer::createSlice(srcBuf, 0u, self.rawBytes(), h->alloc);
            ValueInternalAccess::heapMut(r) = h.release();
            return r;
        }
    }
    Value r = Value::matrixUninit(rows, cols, self.type(), mr);  // numel>1 -> heap-backed
    if (self.rawBytes() > 0)
        keel::mem_copy(r.rawDataMut(), self.rawData(), self.rawBytes());
    return r;
}

Value orientVector(const Value &self, bool asColumn, keel::Allocator *mr)
{
    const keel::usize k = self.numel();
    if (k == 0u)
        return self;
    return reshape2D(self, asColumn ? k : 1u, asColumn ? 1u : k, mr);
}

Value reshapeDims(const Value &self, const Dims &newDims, keel::Allocator *mr)
{
    if (newDims.numel() != self.numel())
        throw numkit::Error("To RESHAPE the number of elements must not change");
    if (newDims.ndim() <= 2)
        return reshape2D(self, newDims.rows(), newDims.cols(), mr);
    if (self.isSparse())
        throw numkit::Error("Sparse arrays are strictly 2-D.");
    if (self.numel() == 1)
        return self;
    if (self.isObject())
        return objects::reshape(self, newDims, mr);
    if (self.dims() == newDims && (!mr || (ValueInternalAccess::isHeap(self) && ValueInternalAccess::heap(self)->alloc == mr)))
        return self;
    if (self.type() == ValueType::CELL || self.type() == ValueType::STRING) {
        keel::usize dbuf[Dims::kMaxRank];
        const keel::i32 nd = newDims.ndim();
        for (keel::i32 i = 0; i < nd; ++i)
            dbuf[i] = newDims.dim(i);
        Value r = (self.type() == ValueType::CELL)
            ? (nd == 3 ? cells::create3D(newDims.rows(), newDims.cols(), newDims.pages(), mr)
                       : cells::createND(dbuf, nd, mr))
            : (nd == 3 ? strings::array3D(newDims.rows(), newDims.cols(), newDims.pages(), mr)
                       : strings::arrayND(dbuf, nd, mr));
        const auto &src = cells::items(self);
        MutCellView dst(r);
        for (keel::usize i = 0; i < src.size() && i < dst.size(); ++i)
            dst[i] = src[i];
        return r;
    }
    if (self.type() == ValueType::STRUCT) {
        Value r = self;
        ValueInternalAccess::detach(r);
        ValueInternalAccess::heap(r)->dims = newDims;
        return r;
    }
    if (ValueInternalAccess::isHeap(self) && ValueInternalAccess::heap(self)->isDense() && ValueInternalAccess::heap(self)->dense().buffer
        && (!mr || ValueInternalAccess::heap(self)->dense().buffer->allocator() == mr)) {
        DataBuffer *srcBuf = ValueInternalAccess::heap(self)->dense().buffer;
        if (srcBuf->owns()) {
            Value r;
            HeapGuard h(HeapObject::createDense(self.type(), mr ? mr : ValueInternalAccess::heap(self)->alloc));
            h->dims = newDims;
            h->dense().buffer = srcBuf;
            srcBuf->addRef();
            ValueInternalAccess::heapMut(r) = h.release();
            return r;
        }
        if (srcBuf->isSlice()) {
            Value r;
            HeapGuard h(HeapObject::createDense(self.type(), mr ? mr : ValueInternalAccess::heap(self)->alloc));
            h->dims = newDims;
            h->dense().buffer = DataBuffer::createSlice(srcBuf, 0u, self.rawBytes(), h->alloc);
            ValueInternalAccess::heapMut(r) = h.release();
            return r;
        }
    }
    Value r = Value::forDimsUninit(newDims, self.type(), mr);
    if (self.rawBytes() > 0)
        keel::mem_copy(r.rawDataMut(), self.rawData(), self.rawBytes());
    return r;
}

Value makeSliceView(const Value &self, const Dims &sliceDims, keel::usize elemOffset, keel::Allocator *mr)
{
    const ValueType t = self.type();
    const keel::usize total = sliceDims.numel();
    if (total == 0)
        return Value::forDimsUninit(sliceDims, t, mr);
    if (total == 1 && t != ValueType::CELL)
        return coerce::narrowComplex(elemAt(self, elemOffset, mr), mr);

    const keel::usize es = elementSize(t);
    if (t == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *csrc = self.data<keel::c32>() + elemOffset;
        bool hasImag = false;
        for (keel::usize i = 0; i < total; ++i) {
            if (csrc[i].imag() != 0.0f) { hasImag = true; break; }
        }
        if (!hasImag) {
            Value realOut = Value::forDimsUninit(sliceDims, ValueType::SINGLE, mr);
            keel::f32 *dst = realOut.dataMut<keel::f32>();
            for (keel::usize i = 0; i < total; ++i) dst[i] = csrc[i].real();
            return realOut;
        }
    } else if (t == ValueType::COMPLEX) {
        const keel::c64 *csrc = self.data<keel::c64>() + elemOffset;
        bool hasImag = false;
        for (keel::usize i = 0; i < total; ++i) {
            if (csrc[i].imag() != 0.0) { hasImag = true; break; }
        }
        if (!hasImag) {
            Value realOut = Value::forDimsUninit(sliceDims, ValueType::DOUBLE, mr);
            keel::f64 *dst = realOut.dataMut<keel::f64>();
            for (keel::usize i = 0; i < total; ++i) dst[i] = csrc[i].real();
            return realOut;
        }
    }

    const keel::usize byteOffset = elemOffset * es;
    const keel::usize sliceBytes = total * es;
    DataBuffer *srcBuf = ValueInternalAccess::isHeap(self) ? ValueInternalAccess::heap(self)->denseBufferOrNull() : nullptr;
    if (total >= 32u && srcBuf && (srcBuf->owns() || srcBuf->isSlice())) {
        Value v;
        HeapGuard h(HeapObject::createDense(t, mr ? mr : ValueInternalAccess::heap(self)->alloc));
        h->dims = sliceDims;
        h->dense().buffer = DataBuffer::createSlice(srcBuf, byteOffset, sliceBytes, h->alloc);
        ValueInternalAccess::heapMut(v) = h.release();
        return v;
    }

    Value copyOut = Value::forDimsUninit(sliceDims, t, mr);
    keel::mem_copy(copyOut.rawDataMut(), static_cast<const keel::u8 *>(self.rawData()) + byteOffset, sliceBytes);
    return copyOut;
}


void resize2D(Value &self, keel::usize newRows, keel::usize newCols, keel::Allocator *mr)
{
    if (ValueInternalAccess::heap(self) == nullptr) {
        keel::f64 v = ValueInternalAccess::scalar(self);
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, 1};
        h->dense().buffer = DataBuffer::create(sizeof(keel::f64), h->alloc);
        *h->dense().buffer->as<keel::f64>() = v;
        ValueInternalAccess::heapMut(self) = h.release();
    }
    if (ValueInternalAccess::heap(self) == ValueInternalAccess::emptyTag() || ValueInternalAccess::heap(self) == ValueInternalAccess::deletedTag()) {
        self = Value::matrix(newRows, newCols, ValueType::DOUBLE, mr);
        return;
    }
    if (!ValueInternalAccess::isHeap(self)) {
        bool lv = vm::isLogicalTrue(self);
        self = Value::matrix(1, 1, ValueType::LOGICAL, mr);
        *self.logicalSpanMut().data() = lv ? 1 : 0;
    }
    if (ValueInternalAccess::heap(self)->dims.ndim() > 3) {
        keel::usize ndBuf[Dims::kMaxRank];
        const keel::i32 nd = ValueInternalAccess::heap(self)->dims.ndim();
        ndBuf[0] = newRows;
        ndBuf[1] = newCols;
        for (keel::i32 k = 2; k < nd; ++k)
            ndBuf[k] = ValueInternalAccess::heap(self)->dims.dim(k);
        resizeND(self, ndBuf, nd, mr);
        return;
    }
    if (ValueInternalAccess::heap(self)->dims.is3D()) {
        resize3D(self, newRows, newCols, ValueInternalAccess::heap(self)->dims.pages(), mr);
        return;
    }
    ValueInternalAccess::detach(self);
    if (!mr)
        mr = ValueInternalAccess::heap(self)->alloc;
    const keel::usize oldR = ValueInternalAccess::heap(self)->dims.rows(), oldC = ValueInternalAccess::heap(self)->dims.cols();
    const keel::usize cr = keel::min(oldR, newRows), cc = keel::min(oldC, newCols);
    if (ValueInternalAccess::heap(self)->type == ValueType::CELL || ValueInternalAccess::heap(self)->type == ValueType::STRING) {
        Value grown = (ValueInternalAccess::heap(self)->type == ValueType::CELL)
                          ? cells::create(newRows, newCols, mr)
                          : strings::array(newRows, newCols, mr);
        if (ValueInternalAccess::heap(self)->type == ValueType::STRING)
            keel::fill(ValueInternalAccess::heap(grown)->cells().items.begin(), ValueInternalAccess::heap(grown)->cells().items.end(), Value());
        {
            auto &dst = ValueInternalAccess::heap(grown)->cells().items;
            const auto &src = ValueInternalAccess::heap(self)->cells().items;
            for (keel::usize c = 0; c < cc; ++c)
                for (keel::usize r = 0; r < cr; ++r)
                    dst[c * newRows + r] = src[c * oldR + r];
        }
        self = keel::move(grown);
        return;
    }
    if (ValueInternalAccess::heap(self)->type == ValueType::STRUCT) {
        Value grown = structs::createArray(newRows, newCols, mr);
        ValueInternalAccess::heap(grown)->structs().fieldOrder = ValueInternalAccess::heap(self)->structs().fieldOrder.clone(ValueInternalAccess::heap(grown)->alloc);
        {
            auto &dst = ValueInternalAccess::heap(grown)->structs().elems;
            const auto &src = ValueInternalAccess::heap(self)->structs().elems;
            auto *cmr = ValueInternalAccess::heap(grown)->alloc;
            for (keel::usize c = 0; c < cc; ++c)
                for (keel::usize r = 0; r < cr; ++r)
                    dst[c * newRows + r] = src[c * oldR + r].clone(cmr);
            for (keel::usize i = 0; i < dst.size(); ++i)
                for (const auto &fn : ValueInternalAccess::heap(self)->structs().fieldOrder)
                    if (!dst[i].contains(fn))
                        dst[i].put(fn.clone(cmr), Value::matrix(0, 0, ValueType::DOUBLE, cmr));
        }
        self = keel::move(grown);
        return;
    }
    const keel::usize es = elementSize(ValueInternalAccess::heap(self)->type);
    if (es == 0)
        throw numkit::Error(
            keel::format_small<96>("Cannot resize array of type '{}'", mtypeName(ValueInternalAccess::heap(self)->type)).c_str());
    const keel::usize nb = checkedMulSize(checkedMulSize(newRows, newCols), es);
    auto *nb2 = (nb > 0) ? DataBuffer::create(nb, mr) : nullptr;
    if (nb > 0)
        keel::mem_set(nb2->data(), keel::u8{0}, nb);
    DataBuffer *oldBuf = ValueInternalAccess::heap(self)->dense().buffer;
    if (oldBuf && nb2 && cr > 0 && cc > 0) {
        const keel::u8 *s = oldBuf->as<keel::u8>();
        keel::u8 *d = nb2->as<keel::u8>();
        for (keel::usize c = 0; c < cc; ++c)
            keel::mem_copy(d + c * newRows * es, s + c * oldR * es, cr * es);
    }
    if (oldBuf && oldBuf->release())
        DataBuffer::destroy(oldBuf);
    ValueInternalAccess::heap(self)->dense().buffer = nb2;
    ValueInternalAccess::heap(self)->dims = {newRows, newCols};
    ValueInternalAccess::heap(self)->dense().appendCapacity = 0;
}

void resize3D(Value &self, keel::usize nr, keel::usize nc, keel::usize np, keel::Allocator *mr)
{
    if (np <= 1 && (!ValueInternalAccess::isHeap(self) || ValueInternalAccess::heap(self)->dims.ndim() <= 2)) {
        resize2D(self, nr, nc, mr);
        return;
    }
    if (ValueInternalAccess::heap(self) == nullptr) {
        keel::f64 v = ValueInternalAccess::scalar(self);
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, 1};
        h->dense().buffer = DataBuffer::create(sizeof(keel::f64), h->alloc);
        *h->dense().buffer->as<keel::f64>() = v;
        ValueInternalAccess::heapMut(self) = h.release();
    }
    if (ValueInternalAccess::heap(self) == ValueInternalAccess::emptyTag() || ValueInternalAccess::heap(self) == ValueInternalAccess::deletedTag()) {
        self = Value::matrix3d(nr, nc, np, ValueType::DOUBLE, mr);
        return;
    }
    if (!ValueInternalAccess::isHeap(self)) {
        bool lv = vm::isLogicalTrue(self);
        self = Value::matrix(1, 1, ValueType::LOGICAL, mr);
        *self.logicalSpanMut().data() = lv ? 1 : 0;
    }
    ValueInternalAccess::detach(self);
    if (!mr)
        mr = ValueInternalAccess::heap(self)->alloc;
    const keel::usize oR = ValueInternalAccess::heap(self)->dims.rows(), oC = ValueInternalAccess::heap(self)->dims.cols(),
                 oP = ValueInternalAccess::heap(self)->dims.dim(2);
    const keel::usize cr = keel::min(oR, nr), cc = keel::min(oC, nc), cp = keel::min(oP, np);
    if (ValueInternalAccess::heap(self)->type == ValueType::CELL || ValueInternalAccess::heap(self)->type == ValueType::STRING) {
        Value grown = (ValueInternalAccess::heap(self)->type == ValueType::CELL)
                          ? cells::create3D(nr, nc, np, mr)
                          : strings::array3D(nr, nc, np, mr);
        if (ValueInternalAccess::heap(self)->type == ValueType::STRING)
            keel::fill(ValueInternalAccess::heap(grown)->cells().items.begin(), ValueInternalAccess::heap(grown)->cells().items.end(), Value());
        {
            auto &dst = ValueInternalAccess::heap(grown)->cells().items;
            const auto &src = ValueInternalAccess::heap(self)->cells().items;
            for (keel::usize p = 0; p < cp; ++p)
                for (keel::usize c = 0; c < cc; ++c)
                    for (keel::usize r = 0; r < cr; ++r)
                        dst[p * nr * nc + c * nr + r] = src[p * oR * oC + c * oR + r];
        }
        self = keel::move(grown);
        return;
    }
    const keel::usize es = elementSize(ValueInternalAccess::heap(self)->type);
    if (es == 0)
        throw numkit::Error(
            keel::format_small<96>("Cannot resize array of type '{}'", mtypeName(ValueInternalAccess::heap(self)->type)).c_str());
    const keel::usize nb = checkedMulSize(checkedMulSize(checkedMulSize(nr, nc), np), es);
    auto *nb2 = (nb > 0) ? DataBuffer::create(nb, mr) : nullptr;
    if (nb > 0)
        keel::mem_set(nb2->data(), keel::u8{0}, nb);
    DataBuffer *oldBuf = ValueInternalAccess::heap(self)->dense().buffer;
    if (oldBuf && nb2 && cr > 0 && cc > 0 && cp > 0) {
        const keel::u8 *s = oldBuf->as<keel::u8>();
        keel::u8 *d = nb2->as<keel::u8>();
        for (keel::usize p = 0; p < cp; ++p)
            for (keel::usize c = 0; c < cc; ++c)
                keel::mem_copy(d + (p * nr * nc + c * nr) * es,
                               s + (p * oR * oC + c * oR) * es,
                               cr * es);
    }
    if (oldBuf && oldBuf->release())
        DataBuffer::destroy(oldBuf);
    ValueInternalAccess::heap(self)->dense().buffer = nb2;
    ValueInternalAccess::heap(self)->dims = (np <= 1) ? Dims{nr, nc} : Dims{nr, nc, np};
    ValueInternalAccess::heap(self)->dense().appendCapacity = 0;
}

void resizeND(Value &self, const keel::usize *newDims, keel::i32 nd, keel::Allocator *mr)
{
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (nd <= 0 || nd > kMaxNd)
        throw numkit::Error("resizeND: rank out of range");
    if (nd == 1) { resize2D(self, newDims[0], 1, mr); return; }
    if (nd == 2) { resize2D(self, newDims[0], newDims[1], mr); return; }
    if (nd == 3) { resize3D(self, newDims[0], newDims[1], newDims[2], mr); return; }

    // Promote scalar (no heap_) to a 1×1 DOUBLE array so the rest can
    // assume heap_ is set and detach() is meaningful.
    if (ValueInternalAccess::heap(self) == nullptr) {
        keel::f64 v = ValueInternalAccess::scalar(self);
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, 1};
        h->dense().buffer = DataBuffer::create(sizeof(keel::f64), h->alloc);
        *h->dense().buffer->as<keel::f64>() = v;
        ValueInternalAccess::heapMut(self) = h.release();
    }
    // Empty (tag) → fresh DOUBLE heap with the requested shape; no
    // existing data to preserve. Same path is used for the auto-grow
    // case `A(i,j,k,l) = v` when A doesn't exist yet.
    if (ValueInternalAccess::heap(self) == ValueInternalAccess::emptyTag() || ValueInternalAccess::heap(self) == ValueInternalAccess::deletedTag()) {
        self = Value::matrixND(newDims, nd, ValueType::DOUBLE, mr);
        return;
    }
    if (!ValueInternalAccess::isHeap(self)) {
        bool lv = vm::isLogicalTrue(self);
        self = Value::matrix(1, 1, ValueType::LOGICAL, mr);
        *self.logicalSpanMut().data() = lv ? 1 : 0;
    }
    ValueInternalAccess::detach(self);
    if (!mr) mr = ValueInternalAccess::heap(self)->alloc;

    const ValueType t = ValueInternalAccess::heap(self)->type;
    const Dims oldDims = ValueInternalAccess::heap(self)->dims;
    const keel::i32 oldNd = oldDims.ndim();

    const keel::usize newTotal = checkedMulDims(newDims, nd);

    keel::usize oldStrides[kMaxNd], newStrides[kMaxNd];
    computeStridesColMajor(oldDims, oldStrides);
    Dims newD(newDims, nd);
    computeStridesColMajor(newD, newStrides);

    const keel::i32 commonNd = keel::min(nd, oldNd);
    keel::usize commonDims[kMaxNd];
    keel::usize commonTotal = 1;
    for (keel::i32 i = 0; i < commonNd; ++i) {
        commonDims[i] = keel::min(oldDims.dim(i), newDims[i]);
        commonTotal *= commonDims[i];
    }

    if (t == ValueType::CELL || t == ValueType::STRING) {
        auto newArr = (t == ValueType::CELL)
                          ? cells::createND(newDims, nd, mr)
                          : strings::arrayND(newDims, nd, mr);
        if (t == ValueType::STRING)
            keel::fill(ValueInternalAccess::heap(newArr)->cells().items.begin(), ValueInternalAccess::heap(newArr)->cells().items.end(), Value());
        if (commonTotal > 0) {
            auto &dst = ValueInternalAccess::heap(newArr)->cells().items;
            const auto &src = ValueInternalAccess::heap(self)->cells().items;
            Dims commonD(commonDims, commonNd);
            keel::usize coords[kMaxNd] = {0};
            do {
                keel::usize oldOff = 0, newOff = 0;
                for (keel::i32 i = 0; i < commonNd; ++i) {
                    oldOff += coords[i] * oldStrides[i];
                    newOff += coords[i] * newStrides[i];
                }
                dst[newOff] = src[oldOff];
            } while (incrementCoords(coords, commonD));
        }
        self = keel::move(newArr);
        return;
    }

    const keel::usize es = elementSize(t);
    if (es == 0)
        throw numkit::Error(
            keel::format_small<96>("resizeND not supported for type '{}'", mtypeName(t)).c_str());

    const keel::usize nb = checkedMulSize(newTotal, es);
    auto *nb2 = (nb > 0) ? DataBuffer::create(nb, mr) : nullptr;
    if (nb > 0)
        keel::mem_set(nb2->data(), keel::u8{0}, nb);
    DataBuffer *oldBuf = ValueInternalAccess::heap(self)->dense().buffer;
    if (oldBuf && nb2 && commonTotal > 0) {
        const keel::u8 *src = oldBuf->as<keel::u8>();
        keel::u8 *dst = nb2->as<keel::u8>();
        Dims commonD(commonDims, commonNd);
        keel::usize coords[kMaxNd] = {0};
        do {
            keel::usize oldOff = 0, newOff = 0;
            for (keel::i32 i = 0; i < commonNd; ++i) {
                oldOff += coords[i] * oldStrides[i];
                newOff += coords[i] * newStrides[i];
            }
            keel::mem_copy(dst + newOff * es, src + oldOff * es, es);
        } while (incrementCoords(coords, commonD));
    }
    if (oldBuf && oldBuf->release())
        DataBuffer::destroy(oldBuf);
    ValueInternalAccess::heap(self)->dense().buffer = nb2;
    ValueInternalAccess::heap(self)->dims = newD;
    ValueInternalAccess::heap(self)->dense().appendCapacity = 0;
}

void ensureSize(Value &self, keel::usize idx, keel::Allocator *mr)
{
    if (ValueInternalAccess::heap(self) == ValueInternalAccess::emptyTag() || ValueInternalAccess::heap(self) == ValueInternalAccess::deletedTag() || (ValueInternalAccess::heap(self) == nullptr && idx > 0)) {
        keel::f64 old = (ValueInternalAccess::heap(self) == nullptr) ? ValueInternalAccess::scalar(self) : 0.0;
        self = Value::matrix(1, idx + 1, ValueType::DOUBLE, mr);
        if (old != 0.0)
            ValueInternalAccess::heap(self)->dense().buffer->as<keel::f64>()[0] = old;
        return;
    }
    if (vm::isLogicalScalar(self) && idx > 0) {
        const bool old = vm::isLogicalTrue(self);
        self = Value::matrix(1, idx + 1, ValueType::LOGICAL, mr);
        if (old)
            ValueInternalAccess::heap(self)->dense().buffer->as<keel::u8>()[0] = 1;
        return;
    }
    keel::usize need = idx + 1;
    if (need > self.numel()) {
        bool isColVec = (self.dims().cols() == 1 && self.dims().rows() != 1);
        if (isColVec)
            resize2D(self, need, 1, mr); // preserve column vector shape
        else if (self.dims().isVector() || self.dims().rows() <= 1)
            resize2D(self, 1, need, mr);
        else
            throw numkit::Error("Index exceeds array dimensions");
    }
}

void appendScalar(Value &self, keel::f64 v, keel::Allocator *mr)
{
    keel::usize oldN = self.numel(), newN = oldN + 1;

    // Empty → fresh 1-element heap double with headroom.
    if (self.isEmpty()) {
        if (!mr && ValueInternalAccess::isHeap(self))
            mr = ValueInternalAccess::heap(self)->alloc;
        ValueInternalAccess::releaseHeap(self);
        keel::usize cap = 8;
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, 1};
        h->dense().buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->dense().appendCapacity = cap;
        keel::f64 *d = h->dense().buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = v;
        ValueInternalAccess::heapMut(self) = h.release();
        return;
    }

    // Inline scalar → promote to a 2-element heap double with headroom.
    if (ValueInternalAccess::heap(self) == nullptr) {
        keel::f64 old = ValueInternalAccess::scalar(self);
        keel::usize cap = keel::max(keel::usize(8), newN * 2);
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, newN};
        h->dense().buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->dense().appendCapacity = cap;
        keel::f64 *d = h->dense().buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = old;
        d[1] = v;
        ValueInternalAccess::heapMut(self) = h.release();
        return;
    }
    if (!ValueInternalAccess::isHeap(self) || !ValueInternalAccess::heap(self)->isDense())
        throw numkit::Error("Cannot append");
    ValueInternalAccess::detach(self);
    if (!mr)
        mr = ValueInternalAccess::heap(self)->alloc;
    keel::usize cap = ValueInternalAccess::heap(self)->dense().appendCapacity;
    DataBuffer *oldBuf = ValueInternalAccess::heap(self)->dense().buffer;
    if (!cap && oldBuf)
        cap = oldBuf->bytes() / sizeof(keel::f64);
    if (newN <= cap && oldBuf) {
        oldBuf->as<keel::f64>()[oldN] = v;
        ValueInternalAccess::heap(self)->dims = {1, newN};
        return;
    }
    keel::usize nc = keel::max(newN, cap * 2);
    if (nc < 8)
        nc = 8;
    auto *nb = DataBuffer::create(nc * sizeof(keel::f64), mr);
    keel::f64 *d = nb->as<keel::f64>();
    keel::zero_n(d, nc);
    if (oldN > 0 && oldBuf)
        keel::copy_n(oldBuf->as<keel::f64>(), oldN, d);
    d[oldN] = v;
    if (oldBuf && oldBuf->release())
        DataBuffer::destroy(oldBuf);
    ValueInternalAccess::heap(self)->dense().buffer = nb;
    ValueInternalAccess::heap(self)->dims = {1, newN};
    ValueInternalAccess::heap(self)->dense().appendCapacity = nc;
}

void appendScalarCol(Value &self, keel::f64 v, keel::Allocator *mr)
{
    // Column twin of appendScalar: same buffer/growth mechanics, but the
    // dims stay {newN, 1} — a column vector grows DOWN, not right.
    keel::usize oldN = self.numel(), newN = oldN + 1;

    if (self.isEmpty()) {
        if (!mr && ValueInternalAccess::isHeap(self))
            mr = ValueInternalAccess::heap(self)->alloc;
        ValueInternalAccess::releaseHeap(self);
        keel::usize cap = 8;
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {newN, 1};
        h->dense().buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->dense().appendCapacity = cap;
        keel::f64 *d = h->dense().buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = v;
        ValueInternalAccess::heapMut(self) = h.release();
        return;
    }
    if (ValueInternalAccess::heap(self) == nullptr) {
        keel::f64 old = ValueInternalAccess::scalar(self);
        keel::usize cap = keel::max(keel::usize(8), newN * 2);
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {newN, 1};
        h->dense().buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->dense().appendCapacity = cap;
        keel::f64 *d = h->dense().buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = old;
        d[1] = v;
        ValueInternalAccess::heapMut(self) = h.release();
        return;
    }
    if (!ValueInternalAccess::isHeap(self) || !ValueInternalAccess::heap(self)->isDense())
        throw numkit::Error("Cannot append");
    ValueInternalAccess::detach(self);
    if (!mr)
        mr = ValueInternalAccess::heap(self)->alloc;
    keel::usize cap = ValueInternalAccess::heap(self)->dense().appendCapacity;
    DataBuffer *oldBuf = ValueInternalAccess::heap(self)->dense().buffer;
    if (!cap && oldBuf)
        cap = oldBuf->bytes() / sizeof(keel::f64);
    if (newN <= cap && oldBuf) {
        oldBuf->as<keel::f64>()[oldN] = v;
        ValueInternalAccess::heap(self)->dims = {newN, 1};
        return;
    }
    keel::usize nc = keel::max(newN, cap * 2);
    if (nc < 8)
        nc = 8;
    auto *nb = DataBuffer::create(nc * sizeof(keel::f64), mr);
    keel::f64 *d = nb->as<keel::f64>();
    keel::zero_n(d, nc);
    if (oldN > 0 && oldBuf)
        keel::copy_n(oldBuf->as<keel::f64>(), oldN, d);
    d[oldN] = v;
    if (oldBuf && oldBuf->release())
        DataBuffer::destroy(oldBuf);
    ValueInternalAccess::heap(self)->dense().buffer = nb;
    ValueInternalAccess::heap(self)->dense().appendCapacity = nc;
    ValueInternalAccess::heap(self)->dims = {newN, 1};
}


} // namespace numkit
