#include "value_internal.hpp"
#include <numkit/value/object.hpp>
#include <numkit/value/sparse_ops.hpp>

namespace numkit {

const Dims Value::sScalarDims{1, 1};
const Dims Value::sEmptyDims{};

// MATLAB-style empty: 0×0 DOUBLE matrix with a real HeapObject (NOT
// the emptyTag sentinel). isEmpty() == true, isUnset() == false.
// Used as the canonical default for optional `const Value &` arguments
// in toolboxes/ public API.
const Value Value::Empty = Value::matrix(0, 0, ValueType::DOUBLE, nullptr);

Value Value::deleted()
{
    Value v;
    v.heap_ = deletedTag();
    return v;
}
Value::Value()
    : scalar_{}
    , heap_(emptyTag())
{}
Value::~Value() noexcept
{
    releaseHeap();
}
Value::Value(const Value &o)
    : scalar_(o.scalar_)
    , heap_(o.heap_)
{
    if (o.isHeap()) {
        DataBuffer *buf = heap_->denseBufferOrNull();
        if (buf && buf->isBorrowPinned()) [[unlikely]] {
            heap_ = heap_->clone();
        } else {
            heap_->addRef();
        }
    }
}
Value &Value::operator=(const Value &o)
{
    if (this != &o) {
        // Capture and retain/clone source BEFORE releasing `*this`: `o` may live
        // inside `*this`'s heap storage (e.g., `v = v.cellAt(0)`).
        const ScalarStorage newScalar = o.scalar_;
        HeapObject *newHeap = o.heap_;
        if (o.isHeap()) {
            DataBuffer *buf = newHeap->denseBufferOrNull();
            if (buf && buf->isBorrowPinned()) [[unlikely]] {
                newHeap = newHeap->clone();
            } else {
                newHeap->addRef();
            }
        }
        releaseHeap();
        scalar_ = newScalar;
        heap_ = newHeap;
    }
    return *this;
}
Value::Value(Value &&o) noexcept
    : scalar_(o.scalar_)
    , heap_(o.heap_)
{
    o.heap_ = emptyTag();
    o.scalar_.bits = 0ULL;
}
Value &Value::operator=(Value &&o) noexcept
{
    if (this != &o) {
        // Detach source state before releasing `*this` so moving a child
        // element out of `*this` stays valid after `releaseHeap()`.
        const ScalarStorage newScalar = o.scalar_;
        HeapObject *newHeap = o.heap_;
        o.heap_ = emptyTag();
        o.scalar_.bits = 0ULL;
        releaseHeap();
        scalar_ = newScalar;
        heap_ = newHeap;
    }
    return *this;
}
void Value::swap(Value &o) noexcept
{
    keel::swap(scalar_.bits, o.scalar_.bits);
    keel::swap(heap_, o.heap_);
}
void Value::releaseHeap() noexcept
{
    if (isHeap()) {
        if (heap_->release())
            HeapObject::destroy(heap_);
    }
    heap_ = emptyTag();
}
void Value::detach()
{
    if (!isHeap())
        return;
    DataBuffer *buf = heap_->denseBufferOrNull();
    if (buf && buf->hasActiveSlices()
        && heap_->loadRefCount() == 1 && buf->owns() && buf->refCount() == 1
        && !buf->isBorrowPinned()) {
        buf->detachActiveSlices();
    }
    // Views (non-owning buffers wrapped via Value::view / COW slice), reshaped values
    // sharing a DataBuffer (buffer->refCount() > 1), and borrow-pinned buffers must clone.
    const bool isSharedOrView =
        buf && (!buf->owns() || buf->refCount() > 1 || buf->hasActiveSlices()
                || buf->isBorrowPinned());
    if (!isSharedOrView && heap_->loadRefCount() <= 1)
        return;
    HeapObject *c = heap_->clone();
    releaseHeap();
    heap_ = c;
}
bool Value::promoteInlineScalarToHeap(keel::Allocator *alloc)
{
    if (!isInlineScalarTag())
        return false;
    const ValueType vt = type();
    const keel::usize es = elementSize(vt);
    HeapGuard h(HeapObject::createDense(vt, alloc));
    h->dims = {1u, 1u};
    DataBuffer *buf = DataBuffer::create(es, h->alloc);
    if (const void *src = rawData())
        keel::mem_copy(buf->data(), src, es);
    h->dense().buffer = buf;
    scalar_.bits = 0ULL;
    heap_ = h.release();
    return true;
}
DataBuffer *Value::detachForElementBorrow()
{
    if (isInlineScalarTag())
        promoteInlineScalarToHeap(nullptr);
    if (!isHeap() || !heap_->isDense())
        throw numkit::Error("Cannot borrow element from non-dense value");
    DataBuffer *buf = heap_->dense().buffer;
    if (!buf)
        throw numkit::Error("Cannot borrow element from empty buffer");
    if (buf->hasActiveSlices()
        && heap_->loadRefCount() == 1 && buf->owns() && buf->refCount() == 1) {
        buf->detachActiveSlices();
    }
    // Intentionally ignore `buf->isBorrowPinned()` so dual borrows like
    // `swap(&m[1], &m[2])` pin and address the same underlying buffer.
    const bool mustClone = (heap_->loadRefCount() > 1) || !buf->owns()
                        || (buf->refCount() > 1) || buf->hasActiveSlices();
    if (mustClone) {
        HeapObject *c = heap_->clone();
        releaseHeap();
        heap_ = c;
        buf = heap_->dense().buffer;
    }
    return buf;
}
void Value::pinBorrowBuffer(DataBuffer *buf) noexcept { if (buf) buf->pinBorrow(); }
void Value::unpinBorrowBuffer(DataBuffer *buf) noexcept { if (buf) buf->unpinBorrow(); }
void *Value::pinnedBufferData(DataBuffer *buf) noexcept { return buf ? buf->data() : nullptr; }
bool Value::hasUniquePinnedBuffer(const DataBuffer *buf) const noexcept
{
    return isHeap() && heap_->loadRefCount() == 1 && buf != nullptr
        && heap_->denseBufferOrNull() == buf && buf->owns()
        && buf->refCount() == 1 && !buf->hasActiveSlices();
}
HeapObject *Value::mutableHeap()
{
    detach();
    return heap_;
}

// ── Ergonomic ctors / view ─────────────────────────────────────
// Shared between Value(initializer_list) / Value(Span) / Value(vector)
// / Value(array). Allocates a 1×count row of `type` and memcpy's the
// source bytes in. count=0 returns an empty 1×0 matrix.
Value Value::makeContiguous(const void *src, keel::usize count,
                            ValueType type, keel::usize elemSize,
                            keel::Allocator *mr)
{
    Value v = Value::matrix(1, count, type, mr);
    if (count > 0 && src != nullptr) {
        keel::mem_copy(v.rawDataMut(), src, count * elemSize);
    }
    return v;
}

void Value::throwRankMismatch(keel::i32 actualRank, keel::usize requestedRank)
{
    keel::SmallString<128> msg;
    keel::format_into(msg, "Value::asMdRef: rank mismatch (value has ndim={}, requested Rank={})",
                      actualRank, requestedRank);
    throw numkit::Error(msg.c_str());
}

Value::Value(std::initializer_list<keel::f64> il, keel::Allocator *mr)
    : Value()
{
    *this = makeContiguous(il.begin(), il.size(),
                            ValueType::DOUBLE, sizeof(keel::f64), mr);
}

Value Value::view(const void *data, ValueType type, Dims dims)
{
    Value v;
    HeapGuard h(HeapObject::createDense(type, keel::default_allocator()));
    h->dims = keel::move(dims);
    const keel::usize bytes = h->dims.numel() * elementSize(type);
    h->dense().buffer = DataBuffer::createView(const_cast<void *>(data), bytes);
    v.heap_ = h.release();
    return v;
}

Value Value::none() noexcept
{
    Value m;
    m.scalar_.bits = 0ULL;
    m.heap_ = noneTag();
    return m;
}
Value Value::scalar(keel::f64 v, keel::Allocator *)
{
    Value m;
    m.scalar_.f64Val = v;
    m.heap_ = nullptr;
    return m;
}
Value Value::singleScalar(keel::f32 v, keel::Allocator *) noexcept
{
    Value m;
    m.scalar_.bits = 0ULL;
    m.scalar_.f32Val = v;
    m.heap_ = singleTag();
    return m;
}
Value Value::logicalScalar(bool v, keel::Allocator *)
{
    Value m;
    m.scalar_.bits = 0ULL;
    m.heap_ = v ? logicalTrueTag() : logicalFalseTag();
    return m;
}
static inline void zeroBufferFast(void *ptr, keel::usize bytes) noexcept
{
    if (bytes >= (keel::usize{1} << 20)) {
        char *dst = static_cast<char *>(ptr);
        keel::parallel_for(bytes, keel::usize{1} << 19,
                           [dst](keel::usize s, keel::usize e) noexcept {
                               keel::mem_zero(dst + s, e - s);
                           });
    } else {
        keel::mem_zero(ptr, bytes);
    }
}


Value Value::matrix(keel::usize rows, keel::usize cols, ValueType t, keel::Allocator *mr)
{
    if (rows == 1 && cols == 1 && t == ValueType::DOUBLE)
        return scalar(0.0, mr);
    const keel::usize total = checkedMulSize(rows, cols);
    const keel::usize bytes = checkedMulSize(total, elementSize(t));
    Value m;
    HeapGuard h(HeapObject::createDense(t, mr));
    h->dims = {rows, cols};
    if (bytes > 0) {
        DataBuffer *buf = DataBuffer::create(bytes, h->alloc);
        h->dense().buffer = buf;
        zeroBufferFast(buf->data(), bytes);
    }
    m.heap_ = h.release();
    return m;
}
Value Value::matrixUninit(keel::usize rows, keel::usize cols, ValueType t, keel::Allocator *mr)
{
    if (rows == 1 && cols == 1 && t == ValueType::DOUBLE)
        return scalar(0.0, mr);
    const keel::usize total = checkedMulSize(rows, cols);
    const keel::usize bytes = checkedMulSize(total, elementSize(t));
    Value m;
    HeapGuard h(HeapObject::createDense(t, mr));
    h->dims = {rows, cols};
    if (bytes > 0)
        h->dense().buffer = DataBuffer::create(bytes, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::matrix3d(keel::usize rows, keel::usize cols, keel::usize pages, ValueType t, keel::Allocator *mr)
{
    const keel::usize total = checkedMulSize(checkedMulSize(rows, cols), pages);
    const keel::usize bytes = checkedMulSize(total, elementSize(t));
    Value m;
    HeapGuard h(HeapObject::createDense(t, mr));
    h->dims = {rows, cols, pages};
    if (bytes > 0) {
        DataBuffer *buf = DataBuffer::create(bytes, h->alloc);
        h->dense().buffer = buf;
        zeroBufferFast(buf->data(), bytes);
    }
    m.heap_ = h.release();
    return m;
}
Value Value::matrix3dUninit(keel::usize rows, keel::usize cols, keel::usize pages, ValueType t, keel::Allocator *mr)
{
    const keel::usize total = checkedMulSize(checkedMulSize(rows, cols), pages);
    const keel::usize bytes = checkedMulSize(total, elementSize(t));
    Value m;
    HeapGuard h(HeapObject::createDense(t, mr));
    h->dims = {rows, cols, pages};
    if (bytes > 0)
        h->dense().buffer = DataBuffer::create(bytes, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::matrixND(const keel::usize *dims, keel::i32 nd, ValueType t, keel::Allocator *mr)
{
    if (nd <= 0) return Value();
    if (nd == 1)
        return matrix(dims[0], 1, t, mr);
    if (nd == 2)
        return matrix(dims[0], dims[1], t, mr);
    if (nd == 3)
        return matrix3d(dims[0], dims[1], dims[2], t, mr);
    // nd >= 4 — go through the ND Dims ctor. Heap allocation in Dims only
    // kicks in for nd > kInlineCap (4); 4D stays fully inline.
    Dims newDims(dims, nd);
    const keel::usize total = checkedMulDims(dims, nd);
    const keel::usize bytes = checkedMulSize(total, elementSize(t));
    Value m;
    HeapGuard h(HeapObject::createDense(t, mr));
    h->dims = keel::move(newDims);
    if (bytes > 0) {
        DataBuffer *buf = DataBuffer::create(bytes, h->alloc);
        h->dense().buffer = buf;
        zeroBufferFast(buf->data(), bytes);
    }
    m.heap_ = h.release();
    return m;
}
Value Value::matrixNDUninit(const keel::usize *dims, keel::i32 nd, ValueType t, keel::Allocator *mr)
{
    if (nd <= 0) return Value();
    if (nd == 1)
        return matrixUninit(dims[0], 1, t, mr);
    if (nd == 2)
        return matrixUninit(dims[0], dims[1], t, mr);
    if (nd == 3)
        return matrix3dUninit(dims[0], dims[1], dims[2], t, mr);
    Dims newDims(dims, nd);
    const keel::usize total = checkedMulDims(dims, nd);
    const keel::usize bytes = checkedMulSize(total, elementSize(t));
    Value m;
    HeapGuard h(HeapObject::createDense(t, mr));
    h->dims = keel::move(newDims);
    if (bytes > 0)
        h->dense().buffer = DataBuffer::create(bytes, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::fromString(keel::StringRef s, keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::createDense(ValueType::CHAR, mr));
    h->dims = {1, s.size()};
    if (!s.empty()) {
        DataBuffer *buf = DataBuffer::create(s.size(), h->alloc);
        h->dense().buffer = buf;
        keel::mem_copy(buf->data(), s.data(), s.size());
    }
    m.heap_ = h.release();
    return m;
}

Value Value::complexScalar(keel::c64 v, keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::createDense(ValueType::COMPLEX, mr));
    h->dims = {1, 1};
    DataBuffer *buf = DataBuffer::create(sizeof(keel::c64), h->alloc);
    *buf->as<keel::c64>() = v;
    h->dense().buffer = buf;
    m.heap_ = h.release();
    return m;
}
Value Value::complexScalar(keel::f64 re, keel::f64 im, keel::Allocator *mr)
{
    return complexScalar(keel::c64(re, im), mr);
}
Value Value::complexSingleScalar(keel::c32 v, keel::Allocator *)
{
    Value m;
    m.scalar_.bits = 0ULL;
    m.scalar_.c32Val = v;
    m.heap_ = complexSingleTag();
    return m;
}
Value Value::complexSingleScalar(keel::f32 re, keel::f32 im, keel::Allocator *mr)
{
    return complexSingleScalar(keel::c32(re, im), mr);
}

Value Value::rankedMatrixUninit(const Dims &d, ValueType t, keel::u8 logicalRank, keel::Allocator *mr)
{
    const keel::u8 effRank = keel::max<keel::u8>(
        keel::u8{2}, logicalRank != 0u ? logicalRank : keel::as<keel::u8>(keel::max<keel::i32>(2, d.ndim())));
    if (t == ValueType::STRING || t == ValueType::CELL || t == ValueType::STRUCT) {
        Value m = forDims(d, t, mr);
        m.heap_->isRankedMatrix = true;
        m.heap_->explicitRank = effRank;
        return m;
    }
    const keel::usize es = elementSize(t);
    if (es == 0u)
        throw numkit::Error(
            keel::format_small<96>("rankedMatrix: unsupported element type '{}'", mtypeName(t)).c_str());
    const keel::usize total = d.numel();
    const keel::usize bytes = checkedMulSize(total, es);
    Value m;
    HeapGuard h(HeapObject::createDense(t, mr));
    h->isRankedMatrix = true;
    h->explicitRank = effRank;
    h->dims = d;
    if (bytes > 0u)
        h->dense().buffer = DataBuffer::create(bytes, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::rankedMatrix(const Dims &d, ValueType t, keel::u8 logicalRank, keel::Allocator *mr)
{
    Value m = rankedMatrixUninit(d, t, logicalRank, mr);
    if (m.heap_->isDense()) {
        if (DataBuffer *buf = m.heap_->dense().buffer)
            zeroBufferFast(buf->data(), buf->bytes());
    }
    return m;
}
Value Value::rankedMatrix(keel::usize rows, keel::usize cols, ValueType t, keel::Allocator *mr)
{
    keel::discard(checkedMulSize(rows, cols));
    return rankedMatrix(Dims{rows, cols}, t, 2u, mr);
}
Value Value::rankedMatrixUninit(keel::usize rows, keel::usize cols, ValueType t, keel::Allocator *mr)
{
    keel::discard(checkedMulSize(rows, cols));
    return rankedMatrixUninit(Dims{rows, cols}, t, 2u, mr);
}
bool Value::isRankedMatrix() const noexcept
{
    return isHeap() && heap_->isRankedMatrix;
}
keel::u8 Value::explicitRank() const noexcept
{
    return (isHeap() && heap_->isRankedMatrix) ? heap_->explicitRank : 0u;
}
void Value::stampRankedMatrix(keel::u8 logicalRank)
{
    if (isNone() || isUnset() || isDeleted())
        throw numkit::Error("Cannot stamp empty/none value as .nk matrix");
    if (!isHeap())
        promoteInlineScalarToHeap(nullptr);
    const keel::u8 effRank = keel::max<keel::u8>(
        keel::u8{2},
        logicalRank != 0u ? logicalRank : keel::as<keel::u8>(keel::max<keel::i32>(2, heap_->dims.ndim())));
    if (heap_->isRankedMatrix && heap_->explicitRank == effRank)
        return;
    if (heap_->loadRefCount() > 1) {
        HeapObject *c = heap_->clone();
        releaseHeap();
        heap_ = c;
    }
    heap_->isRankedMatrix = true;
    heap_->explicitRank = effRank;
}

ValueType Value::type() const
{
    if (heap_ == nullptr)              return ValueType::DOUBLE;
    if (heap_ == emptyTag() || heap_ == deletedTag()) return ValueType::EMPTY;
    if (heap_ == noneTag())            return ValueType::NONE;
    if (heap_ == logicalTrueTag() || heap_ == logicalFalseTag()) return ValueType::LOGICAL;
    if (heap_ == singleTag())          return ValueType::SINGLE;
    if (heap_ == complexSingleTag())   return ValueType::COMPLEX_SINGLE;
    if (heap_ == int8Tag())            return ValueType::INT8;
    if (heap_ == int16Tag())           return ValueType::INT16;
    if (heap_ == int32Tag())           return ValueType::INT32;
    if (heap_ == int64Tag())           return ValueType::INT64;
    if (heap_ == uint8Tag())           return ValueType::UINT8;
    if (heap_ == uint16Tag())          return ValueType::UINT16;
    if (heap_ == uint32Tag())          return ValueType::UINT32;
    if (heap_ == uint64Tag())          return ValueType::UINT64;
    return heap_->type;
}
const Dims &Value::dims() const
{
    if (isInlineScalarTag())
        return sScalarDims;
    if (isTag())
        return sEmptyDims;
    return heap_->dims;
}
keel::usize Value::numel() const
{
    return dims().numel();
}
bool Value::isScalar() const
{
    if (isInlineScalarTag())
        return true;
    if (isTag())
        return false;
    return heap_->dims.isScalar();
}
bool Value::isEmpty() const
{
    if (heap_ == emptyTag() || heap_ == deletedTag())
        return true;
    if (heap_ == noneTag() || isInlineScalarTag())
        return false;
    return heap_->type == ValueType::EMPTY || heap_->dims.isEmpty();
}
bool Value::isNumeric() const
{
    ValueType t = type();
    return t == ValueType::DOUBLE || t == ValueType::SINGLE
           || t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE
           || isIntegerType(t);
}
bool Value::isComplex() const
{
    const ValueType t = type();
    return t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE;
}
bool Value::isLogical() const
{
    return type() == ValueType::LOGICAL;
}
bool Value::isChar() const
{
    return type() == ValueType::CHAR;
}
bool Value::isCell() const
{
    return type() == ValueType::CELL;
}
bool Value::isCsl() const
{
    return type() == ValueType::CSL;
}
bool Value::isStruct() const
{
    return type() == ValueType::STRUCT;
}
bool Value::isFuncHandle() const
{
    return type() == ValueType::FUNC_HANDLE;
}
bool Value::isString() const
{
    return type() == ValueType::STRING;
}
bool Value::isObject() const
{
    return type() == ValueType::OBJECT;
}
bool Value::isSparse() const noexcept
{
    return isHeap() && heap_->isSparseStorage();
}
bool Value::isUniquelyOwnedDense() const noexcept
{
    DataBuffer *buf = isHeap() ? heap_->denseBufferOrNull() : nullptr;
    return buf != nullptr
        && heap_->loadRefCount() == 1
        && buf->owns()
        && buf->refCount() == 1
        && !buf->hasActiveSlices()
        && !buf->isBorrowPinned();
}
bool Value::isUniquelyOwnedDense(ValueType expectedType) const noexcept
{
    return isUniquelyOwnedDense() && heap_->type == expectedType;
}

const void *Value::rawData() const
{
    if (heap_ == nullptr)            return &scalar_.f64Val;
    if (heap_ == logicalTrueTag())   { static const keel::u8 t = 1; return &t; }
    if (heap_ == logicalFalseTag())  { static const keel::u8 f = 0; return &f; }
    if (heap_ == singleTag())        return &scalar_.f32Val;
    if (heap_ == complexSingleTag()) return &scalar_.c32Val;
    if (heap_ == int8Tag())          return &scalar_.i8Val;
    if (heap_ == int16Tag())         return &scalar_.i16Val;
    if (heap_ == int32Tag())         return &scalar_.i32Val;
    if (heap_ == int64Tag())         return &scalar_.i64Val;
    if (heap_ == uint8Tag())         return &scalar_.u8Val;
    if (heap_ == uint16Tag())        return &scalar_.u16Val;
    if (heap_ == uint32Tag())        return &scalar_.u32Val;
    if (heap_ == uint64Tag())        return &scalar_.u64Val;
    if (isTag())                     return nullptr;
    DataBuffer *buf = heap_->denseBufferOrNull();
    return buf ? buf->data() : nullptr;
}
keel::usize Value::rawBytes() const
{
    if (isInlineScalarTag())
        return elementSize(type());
    if (isTag())
        return 0;
    DataBuffer *buf = heap_->denseBufferOrNull();
    if (!buf)
        return 0;
    const keel::usize es = elementSize(heap_->type);
    if (es > 0)
        return keel::min(heap_->dims.numel() * es, buf->bytes());
    return buf->bytes();
}

namespace {

keel::usize deepBytesDepth(const Value &val, keel::i32 depth)
{
    if (depth > 32)
        return 0u;
    if (val.isSparse()) {
        const SparseData *sp = SparseValueAccess::constData(val);
        if (sp == nullptr)
            return 0u;
        const auto cscBytes = [](const auto &mat, keel::usize elemSz) noexcept -> keel::usize {
            return mat.col_ptr.size() * sizeof(keel::i64) +
                   mat.row_idx.size() * sizeof(keel::i64) +
                   mat.values.size() * elemSz;
        };
        if (sp->isLogical())
            return cscBytes(sp->logicalMat(), sizeof(keel::u8));
        if (sp->isComplex())
            return cscBytes(sp->complexMat(), sizeof(keel::c64));
        return cscBytes(sp->doubleMat(), sp->isSingle ? sizeof(keel::f32) : sizeof(keel::f64));
    }
    if (val.isString()) {
        keel::usize total = 0u;
        const keel::usize n = val.numel();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!strings::isMissing(val, i))
                total += strings::elemRef(val, i).size();
        }
        return total;
    }
    if (val.isStruct()) {
        // Field names are the struct's own metadata, stored once for the
        // whole array.
        keel::usize total = 0u;
        const auto order = structs::fieldNamesInOrder(val);
        for (const auto &nm : order)
            total += nm.size();
        ConstStructView sv(val);
        const keel::usize n = sv.count();
        for (keel::usize e = 0u; e < n; ++e) {
            const auto &fm = sv.elem(e);
            for (const auto &nm : order) {
                if (const Value *vp = fm.get(nm))
                    total += deepBytesDepth(*vp, depth + 1);
            }
        }
        return total;
    }
    if (val.isCell()) {
        ConstCellView cv(val);
        keel::usize total = 0u;
        const keel::usize n = cv.size();
        for (keel::usize i = 0u; i < n; ++i)
            total += deepBytesDepth(cv[i], depth + 1);
        return total;
    }
    if (val.isObject()) {
        ConstObjectView ov(val);
        keel::usize total = 0u;
        const keel::usize n = ov.count();
        for (keel::usize i = 0u; i < n; ++i) {
            const ObjectState *st = ov.stateAt(i);
            if (st == nullptr || st->deleted)
                continue;
            if (st->native)
                total += st->native->deepBytes();
            for (auto entry : st->props) {
                total += entry.key.size() + deepBytesDepth(entry.value, depth + 1);
            }
        }
        return total;
    }
    return val.rawBytes();
}

} // namespace

keel::usize Value::deepBytes() const
{
    // Structs/cells/objects have no flat buffer (rawBytes() == 0), so their
    // reported size must be the sum of everything they contain, recursively,
    // plus their own schema — mirroring MATLAB's whos.
    return deepBytesDepth(*this, 0);
}


bool Value::sharesStorageWith(const Value &other) const noexcept
{
    if (!isHeap() || !other.isHeap())
        return false;
    if (heap_ == other.heap_)
        return true;
    if (type() == other.type() && isComplex() == other.isComplex()
        && (isNumeric() || isLogical() || isChar()) && rawData() != nullptr) {
        return rawData() == other.rawData();
    }
    return isObject() && other.isObject() && objects::stateConst(*this) != nullptr
        && objects::stateConst(*this) == objects::stateConst(other);
}

void *Value::rawDataMut()
{
    if (heap_ == nullptr)
        return &scalar_.f64Val;
    if (isInlineScalarTag()) {
        promoteInlineScalarToHeap(nullptr);
        return heap_->dense().buffer ? heap_->dense().buffer->data() : nullptr;
    }
    if (!isHeap())
        return nullptr;
    detach();
    DataBuffer *buf = heap_->denseBufferOrNull();
    return buf ? buf->data() : nullptr;
}

} // namespace numkit
