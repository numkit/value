#include "value_internal.hpp"
#include <numkit/value/sparse_ops.hpp>

namespace numkit {

// 1D slice: extract elements at given linear indices.
Value Value::reshape(keel::usize rows, keel::usize cols, keel::Allocator *mr) const
{
    if (checkedMulSize(rows, cols) != numel())
        throw numkit::Error("reshape: number of elements must not change");
    if (isSparse())
        return sparseReshape(*this, rows, cols, mr);
    if (numel() == 1)
        return *this;  // 1x1 reshape is a no-op (matrix(1,1,DOUBLE) is inline, no buffer)
    if (isObject())
        return objectReshape(Dims(rows, cols), mr);
    if (dims().ndim() == 2 && dims().rows() == rows && dims().cols() == cols
        && (!mr || (isHeap() && heap_->alloc == mr))) {
        return *this;
    }
    if (type() == ValueType::STRUCT) {
        Value r = Value::structArray(rows, cols, mr);
        r.heap_->structs().fieldOrder = heap_->structs().fieldOrder.clone(r.heap_->alloc);
        const auto &src = heap_->structs().elems;
        auto &dst = r.heap_->structs().elems;
        for (keel::usize i = 0; i < src.size() && i < dst.size(); ++i)
            dst[i] = src[i].clone(r.heap_->alloc);
        return r;
    }
    if (type() == ValueType::CELL || type() == ValueType::STRING) {
        Value r = (type() == ValueType::CELL) ? Value::cell(rows, cols, mr)
                                              : Value::stringArray(rows, cols, mr);
        const auto &src = cellDataVec();
        auto &dst = r.cellDataVec();
        for (keel::usize i = 0; i < src.size() && i < dst.size(); ++i)
            dst[i] = src[i];
        return r;
    }
    if (isHeap() && heap_->isDense() && heap_->dense().buffer
        && (!mr || heap_->dense().buffer->allocator() == mr)) {
        DataBuffer *srcBuf = heap_->dense().buffer;
        if (srcBuf->owns()) {
            Value r;
            HeapGuard h(HeapObject::createDense(type(), mr ? mr : heap_->alloc));
            h->dims = {rows, cols};
            h->dense().buffer = srcBuf;
            srcBuf->addRef();
            r.heap_ = h.release();
            return r;
        }
        if (srcBuf->isSlice()) {
            Value r;
            HeapGuard h(HeapObject::createDense(type(), mr ? mr : heap_->alloc));
            h->dims = {rows, cols};
            h->dense().buffer = DataBuffer::createSlice(srcBuf, 0u, rawBytes(), h->alloc);
            r.heap_ = h.release();
            return r;
        }
    }
    Value r = Value::matrixUninit(rows, cols, type(), mr);  // numel>1 -> heap-backed
    if (rawBytes() > 0)
        keel::mem_copy(r.rawDataMut(), rawData(), rawBytes());
    return r;
}

Value Value::orientVector(bool asColumn, keel::Allocator *mr) const
{
    const keel::usize k = numel();
    if (k == 0u)
        return *this;
    return reshape(asColumn ? k : 1u, asColumn ? 1u : k, mr);
}

Value Value::reshapeDims(const Dims &newDims, keel::Allocator *mr) const
{
    if (newDims.numel() != numel())
        throw numkit::Error("To RESHAPE the number of elements must not change");
    if (newDims.ndim() <= 2)
        return reshape(newDims.rows(), newDims.cols(), mr);
    if (isSparse())
        throw numkit::Error("Sparse arrays are strictly 2-D.");
    if (numel() == 1)
        return *this;
    if (isObject())
        return objectReshape(newDims, mr);
    if (dims() == newDims && (!mr || (isHeap() && heap_->alloc == mr)))
        return *this;
    if (type() == ValueType::CELL || type() == ValueType::STRING) {
        keel::usize dbuf[Dims::kMaxRank];
        const keel::i32 nd = newDims.ndim();
        for (keel::i32 i = 0; i < nd; ++i)
            dbuf[i] = newDims.dim(i);
        Value r = (type() == ValueType::CELL)
            ? (nd == 3 ? Value::cell3D(newDims.rows(), newDims.cols(), newDims.pages(), mr)
                       : Value::cellND(dbuf, nd, mr))
            : (nd == 3 ? Value::stringArray3D(newDims.rows(), newDims.cols(), newDims.pages(), mr)
                       : Value::stringArrayND(dbuf, nd, mr));
        const auto &src = cellDataVec();
        auto &dst = r.cellDataVec();
        for (keel::usize i = 0; i < src.size() && i < dst.size(); ++i)
            dst[i] = src[i];
        return r;
    }
    if (type() == ValueType::STRUCT) {
        Value r = *this;
        r.detach();
        r.heap_->dims = newDims;
        return r;
    }
    if (isHeap() && heap_->isDense() && heap_->dense().buffer
        && (!mr || heap_->dense().buffer->allocator() == mr)) {
        DataBuffer *srcBuf = heap_->dense().buffer;
        if (srcBuf->owns()) {
            Value r;
            HeapGuard h(HeapObject::createDense(type(), mr ? mr : heap_->alloc));
            h->dims = newDims;
            h->dense().buffer = srcBuf;
            srcBuf->addRef();
            r.heap_ = h.release();
            return r;
        }
        if (srcBuf->isSlice()) {
            Value r;
            HeapGuard h(HeapObject::createDense(type(), mr ? mr : heap_->alloc));
            h->dims = newDims;
            h->dense().buffer = DataBuffer::createSlice(srcBuf, 0u, rawBytes(), h->alloc);
            r.heap_ = h.release();
            return r;
        }
    }
    Value r = Value::forDimsUninit(newDims, type(), mr);
    if (rawBytes() > 0)
        keel::mem_copy(r.rawDataMut(), rawData(), rawBytes());
    return r;
}

Value Value::makeSliceView(const Dims &sliceDims, keel::usize elemOffset, keel::Allocator *mr) const
{
    const ValueType t = type();
    const keel::usize total = sliceDims.numel();
    if (total == 0)
        return Value::forDimsUninit(sliceDims, t, mr);
    if (total == 1 && t != ValueType::CELL)
        return narrowComplex(elemAt(elemOffset, mr), mr);

    const keel::usize es = elementSize(t);
    if (t == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *csrc = complexSingleData() + elemOffset;
        bool hasImag = false;
        for (keel::usize i = 0; i < total; ++i) {
            if (csrc[i].imag() != 0.0f) { hasImag = true; break; }
        }
        if (!hasImag) {
            Value realOut = Value::forDimsUninit(sliceDims, ValueType::SINGLE, mr);
            keel::f32 *dst = realOut.singleDataMut();
            for (keel::usize i = 0; i < total; ++i) dst[i] = csrc[i].real();
            return realOut;
        }
    } else if (t == ValueType::COMPLEX) {
        const keel::c64 *csrc = complexData() + elemOffset;
        bool hasImag = false;
        for (keel::usize i = 0; i < total; ++i) {
            if (csrc[i].imag() != 0.0) { hasImag = true; break; }
        }
        if (!hasImag) {
            Value realOut = Value::forDimsUninit(sliceDims, ValueType::DOUBLE, mr);
            keel::f64 *dst = realOut.doubleDataMut();
            for (keel::usize i = 0; i < total; ++i) dst[i] = csrc[i].real();
            return realOut;
        }
    }

    const keel::usize byteOffset = elemOffset * es;
    const keel::usize sliceBytes = total * es;
    DataBuffer *srcBuf = isHeap() ? heap_->denseBufferOrNull() : nullptr;
    if (total >= 32u && srcBuf && (srcBuf->owns() || srcBuf->isSlice())) {
        Value v;
        HeapGuard h(HeapObject::createDense(t, mr ? mr : heap_->alloc));
        h->dims = sliceDims;
        h->dense().buffer = DataBuffer::createSlice(srcBuf, byteOffset, sliceBytes, h->alloc);
        v.heap_ = h.release();
        return v;
    }

    Value copyOut = Value::forDimsUninit(sliceDims, t, mr);
    keel::mem_copy(copyOut.rawDataMut(), static_cast<const char *>(rawData()) + byteOffset, sliceBytes);
    return copyOut;
}


void Value::resize(keel::usize newRows, keel::usize newCols, keel::Allocator *mr)
{
    if (heap_ == nullptr) {
        keel::f64 v = scalar_;
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, 1};
        h->dense().buffer = DataBuffer::create(sizeof(keel::f64), h->alloc);
        *h->dense().buffer->as<keel::f64>() = v;
        heap_ = h.release();
    }
    if (heap_ == emptyTag() || heap_ == deletedTag()) {
        *this = matrix(newRows, newCols, ValueType::DOUBLE, mr);
        return;
    }
    if (!isHeap()) {
        bool lv = vm::isLogicalTrue(*this);
        *this = matrix(1, 1, ValueType::LOGICAL, mr);
        *logicalDataMut() = lv ? 1 : 0;
    }
    if (heap_->dims.ndim() > 3) {
        keel::usize ndBuf[Dims::kMaxRank];
        const keel::i32 nd = heap_->dims.ndim();
        ndBuf[0] = newRows;
        ndBuf[1] = newCols;
        for (keel::i32 k = 2; k < nd; ++k)
            ndBuf[k] = heap_->dims.dim(k);
        resizeND(ndBuf, nd, mr);
        return;
    }
    if (heap_->dims.is3D()) {
        resize3d(newRows, newCols, heap_->dims.pages(), mr);
        return;
    }
    detach();
    if (!mr)
        mr = heap_->alloc;
    const keel::usize oldR = heap_->dims.rows(), oldC = heap_->dims.cols();
    const keel::usize cr = keel::min(oldR, newRows), cc = keel::min(oldC, newCols);
    if (heap_->type == ValueType::CELL || heap_->type == ValueType::STRING) {
        Value grown = (heap_->type == ValueType::CELL)
                          ? Value::cell(newRows, newCols, mr)
                          : Value::stringArray(newRows, newCols, mr);
        if (heap_->type == ValueType::STRING)
            keel::fill(grown.heap_->cells().items.begin(), grown.heap_->cells().items.end(), Value());
        {
            auto &dst = grown.heap_->cells().items;
            const auto &src = heap_->cells().items;
            for (keel::usize c = 0; c < cc; ++c)
                for (keel::usize r = 0; r < cr; ++r)
                    dst[c * newRows + r] = src[c * oldR + r];
        }
        *this = keel::move(grown);
        return;
    }
    if (heap_->type == ValueType::STRUCT) {
        Value grown = Value::structArray(newRows, newCols, mr);
        grown.heap_->structs().fieldOrder = heap_->structs().fieldOrder.clone(grown.heap_->alloc);
        {
            auto &dst = grown.heap_->structs().elems;
            const auto &src = heap_->structs().elems;
            auto *cmr = grown.heap_->alloc;
            for (keel::usize c = 0; c < cc; ++c)
                for (keel::usize r = 0; r < cr; ++r)
                    dst[c * newRows + r] = src[c * oldR + r].clone(cmr);
            for (keel::usize i = 0; i < dst.size(); ++i)
                for (const auto &fn : heap_->structs().fieldOrder)
                    if (!dst[i].contains(fn))
                        dst[i].put(fn.clone(cmr), Value::matrix(0, 0, ValueType::DOUBLE, cmr));
        }
        *this = keel::move(grown);
        return;
    }
    const keel::usize es = elementSize(heap_->type);
    if (es == 0)
        throw numkit::Error(
            keel::format_small<96>("Cannot resize array of type '{}'", mtypeName(heap_->type)).c_str());
    const keel::usize nb = checkedMulSize(checkedMulSize(newRows, newCols), es);
    auto *nb2 = (nb > 0) ? DataBuffer::create(nb, mr) : nullptr;
    if (nb > 0)
        keel::mem_set(nb2->data(), keel::u8{0}, nb);
    DataBuffer *oldBuf = heap_->dense().buffer;
    if (oldBuf && nb2 && cr > 0 && cc > 0) {
        const char *s = oldBuf->as<char>();
        char *d = nb2->as<char>();
        for (keel::usize c = 0; c < cc; ++c)
            keel::mem_copy(d + c * newRows * es, s + c * oldR * es, cr * es);
    }
    if (oldBuf && oldBuf->release())
        DataBuffer::destroy(oldBuf);
    heap_->dense().buffer = nb2;
    heap_->dims = {newRows, newCols};
    heap_->dense().appendCapacity = 0;
}

void Value::resize3d(keel::usize nr, keel::usize nc, keel::usize np, keel::Allocator *mr)
{
    if (np <= 1 && (!isHeap() || heap_->dims.ndim() <= 2)) {
        resize(nr, nc, mr);
        return;
    }
    if (heap_ == nullptr) {
        keel::f64 v = scalar_;
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, 1};
        h->dense().buffer = DataBuffer::create(sizeof(keel::f64), h->alloc);
        *h->dense().buffer->as<keel::f64>() = v;
        heap_ = h.release();
    }
    if (heap_ == emptyTag() || heap_ == deletedTag()) {
        *this = matrix3d(nr, nc, np, ValueType::DOUBLE, mr);
        return;
    }
    if (!isHeap()) {
        bool lv = vm::isLogicalTrue(*this);
        *this = matrix(1, 1, ValueType::LOGICAL, mr);
        *logicalDataMut() = lv ? 1 : 0;
    }
    detach();
    if (!mr)
        mr = heap_->alloc;
    const keel::usize oR = heap_->dims.rows(), oC = heap_->dims.cols(),
                 oP = heap_->dims.dim(2);
    const keel::usize cr = keel::min(oR, nr), cc = keel::min(oC, nc), cp = keel::min(oP, np);
    if (heap_->type == ValueType::CELL || heap_->type == ValueType::STRING) {
        Value grown = (heap_->type == ValueType::CELL)
                          ? Value::cell3D(nr, nc, np, mr)
                          : Value::stringArray3D(nr, nc, np, mr);
        if (heap_->type == ValueType::STRING)
            keel::fill(grown.heap_->cells().items.begin(), grown.heap_->cells().items.end(), Value());
        {
            auto &dst = grown.heap_->cells().items;
            const auto &src = heap_->cells().items;
            for (keel::usize p = 0; p < cp; ++p)
                for (keel::usize c = 0; c < cc; ++c)
                    for (keel::usize r = 0; r < cr; ++r)
                        dst[p * nr * nc + c * nr + r] = src[p * oR * oC + c * oR + r];
        }
        *this = keel::move(grown);
        return;
    }
    const keel::usize es = elementSize(heap_->type);
    if (es == 0)
        throw numkit::Error(
            keel::format_small<96>("Cannot resize array of type '{}'", mtypeName(heap_->type)).c_str());
    const keel::usize nb = checkedMulSize(checkedMulSize(checkedMulSize(nr, nc), np), es);
    auto *nb2 = (nb > 0) ? DataBuffer::create(nb, mr) : nullptr;
    if (nb > 0)
        keel::mem_set(nb2->data(), keel::u8{0}, nb);
    DataBuffer *oldBuf = heap_->dense().buffer;
    if (oldBuf && nb2 && cr > 0 && cc > 0 && cp > 0) {
        const char *s = oldBuf->as<char>();
        char *d = nb2->as<char>();
        for (keel::usize p = 0; p < cp; ++p)
            for (keel::usize c = 0; c < cc; ++c)
                keel::mem_copy(d + (p * nr * nc + c * nr) * es,
                               s + (p * oR * oC + c * oR) * es,
                               cr * es);
    }
    if (oldBuf && oldBuf->release())
        DataBuffer::destroy(oldBuf);
    heap_->dense().buffer = nb2;
    heap_->dims = (np <= 1) ? Dims{nr, nc} : Dims{nr, nc, np};
    heap_->dense().appendCapacity = 0;
}

void Value::resizeND(const keel::usize *newDims, keel::i32 nd, keel::Allocator *mr)
{
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (nd <= 0 || nd > kMaxNd)
        throw numkit::Error("resizeND: rank out of range");
    if (nd == 1) { resize(newDims[0], 1, mr); return; }
    if (nd == 2) { resize(newDims[0], newDims[1], mr); return; }
    if (nd == 3) { resize3d(newDims[0], newDims[1], newDims[2], mr); return; }

    // Promote scalar (no heap_) to a 1×1 DOUBLE array so the rest can
    // assume heap_ is set and detach() is meaningful.
    if (heap_ == nullptr) {
        keel::f64 v = scalar_;
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, 1};
        h->dense().buffer = DataBuffer::create(sizeof(keel::f64), h->alloc);
        *h->dense().buffer->as<keel::f64>() = v;
        heap_ = h.release();
    }
    // Empty (tag) → fresh DOUBLE heap with the requested shape; no
    // existing data to preserve. Same path is used for the auto-grow
    // case `A(i,j,k,l) = v` when A doesn't exist yet.
    if (heap_ == emptyTag() || heap_ == deletedTag()) {
        *this = matrixND(newDims, nd, ValueType::DOUBLE, mr);
        return;
    }
    if (!isHeap()) {
        bool lv = vm::isLogicalTrue(*this);
        *this = matrix(1, 1, ValueType::LOGICAL, mr);
        *logicalDataMut() = lv ? 1 : 0;
    }
    detach();
    if (!mr) mr = heap_->alloc;

    const ValueType t = heap_->type;
    const Dims oldDims = heap_->dims;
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
                          ? Value::cellND(newDims, nd, mr)
                          : Value::stringArrayND(newDims, nd, mr);
        if (t == ValueType::STRING)
            keel::fill(newArr.heap_->cells().items.begin(), newArr.heap_->cells().items.end(), Value());
        if (commonTotal > 0) {
            auto &dst = newArr.heap_->cells().items;
            const auto &src = heap_->cells().items;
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
        *this = keel::move(newArr);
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
    DataBuffer *oldBuf = heap_->dense().buffer;
    if (oldBuf && nb2 && commonTotal > 0) {
        const char *src = oldBuf->as<char>();
        char *dst = nb2->as<char>();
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
    heap_->dense().buffer = nb2;
    heap_->dims = newD;
    heap_->dense().appendCapacity = 0;
}

void Value::ensureSize(keel::usize idx, keel::Allocator *mr)
{
    if (heap_ == emptyTag() || heap_ == deletedTag() || (heap_ == nullptr && idx > 0)) {
        keel::f64 old = (heap_ == nullptr) ? scalar_ : 0.0;
        *this = matrix(1, idx + 1, ValueType::DOUBLE, mr);
        if (old != 0.0)
            heap_->dense().buffer->as<keel::f64>()[0] = old;
        return;
    }
    if (vm::isLogicalScalar(*this) && idx > 0) {
        const bool old = vm::isLogicalTrue(*this);
        *this = matrix(1, idx + 1, ValueType::LOGICAL, mr);
        if (old)
            heap_->dense().buffer->as<keel::u8>()[0] = 1;
        return;
    }
    keel::usize need = idx + 1;
    if (need > numel()) {
        bool isColVec = (dims().cols() == 1 && dims().rows() != 1);
        if (isColVec)
            resize(need, 1, mr); // preserve column vector shape
        else if (dims().isVector() || dims().rows() <= 1)
            resize(1, need, mr);
        else
            throw numkit::Error("Index exceeds array dimensions");
    }
}

void Value::appendScalar(keel::f64 v, keel::Allocator *mr)
{
    keel::usize oldN = numel(), newN = oldN + 1;

    // Empty → fresh 1-element heap double with headroom.
    if (isEmpty()) {
        if (!mr && isHeap())
            mr = heap_->alloc;
        releaseHeap();
        keel::usize cap = 8;
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, 1};
        h->dense().buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->dense().appendCapacity = cap;
        keel::f64 *d = h->dense().buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = v;
        heap_ = h.release();
        return;
    }

    // Inline scalar → promote to a 2-element heap double with headroom.
    if (heap_ == nullptr) {
        keel::f64 old = scalar_;
        keel::usize cap = keel::max(keel::usize(8), newN * 2);
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {1, newN};
        h->dense().buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->dense().appendCapacity = cap;
        keel::f64 *d = h->dense().buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = old;
        d[1] = v;
        heap_ = h.release();
        return;
    }
    if (!isHeap() || !heap_->isDense())
        throw numkit::Error("Cannot append");
    detach();
    if (!mr)
        mr = heap_->alloc;
    keel::usize cap = heap_->dense().appendCapacity;
    DataBuffer *oldBuf = heap_->dense().buffer;
    if (!cap && oldBuf)
        cap = oldBuf->bytes() / sizeof(keel::f64);
    if (newN <= cap && oldBuf) {
        oldBuf->as<keel::f64>()[oldN] = v;
        heap_->dims = {1, newN};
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
    heap_->dense().buffer = nb;
    heap_->dims = {1, newN};
    heap_->dense().appendCapacity = nc;
}

void Value::appendScalarCol(keel::f64 v, keel::Allocator *mr)
{
    // Column twin of appendScalar: same buffer/growth mechanics, but the
    // dims stay {newN, 1} — a column vector grows DOWN, not right.
    keel::usize oldN = numel(), newN = oldN + 1;

    if (isEmpty()) {
        if (!mr && isHeap())
            mr = heap_->alloc;
        releaseHeap();
        keel::usize cap = 8;
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {newN, 1};
        h->dense().buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->dense().appendCapacity = cap;
        keel::f64 *d = h->dense().buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = v;
        heap_ = h.release();
        return;
    }
    if (heap_ == nullptr) {
        keel::f64 old = scalar_;
        keel::usize cap = keel::max(keel::usize(8), newN * 2);
        HeapGuard h(HeapObject::createDense(ValueType::DOUBLE, mr));
        h->dims = {newN, 1};
        h->dense().buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->dense().appendCapacity = cap;
        keel::f64 *d = h->dense().buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = old;
        d[1] = v;
        heap_ = h.release();
        return;
    }
    if (!isHeap() || !heap_->isDense())
        throw numkit::Error("Cannot append");
    detach();
    if (!mr)
        mr = heap_->alloc;
    keel::usize cap = heap_->dense().appendCapacity;
    DataBuffer *oldBuf = heap_->dense().buffer;
    if (!cap && oldBuf)
        cap = oldBuf->bytes() / sizeof(keel::f64);
    if (newN <= cap && oldBuf) {
        oldBuf->as<keel::f64>()[oldN] = v;
        heap_->dims = {newN, 1};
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
    heap_->dense().buffer = nb;
    heap_->dense().appendCapacity = nc;
    heap_->dims = {newN, 1};
}


} // namespace numkit
