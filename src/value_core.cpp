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
    : scalar_(0.0)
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
    if (o.isHeap())
        heap_->addRef();
}
Value &Value::operator=(const Value &o)
{
    if (this != &o) {
        // Capture and retain source BEFORE releasing `*this`: `o` may live
        // inside `*this`'s heap storage (e.g., `v = v.cellAt(0)`).
        const keel::f64 newScalar = o.scalar_;
        HeapObject *newHeap = o.heap_;
        if (o.isHeap())
            newHeap->addRef();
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
    o.scalar_ = 0.0;
}
Value &Value::operator=(Value &&o) noexcept
{
    if (this != &o) {
        // Detach source state before releasing `*this` so moving a child
        // element out of `*this` stays valid after `releaseHeap()`.
        const keel::f64 newScalar = o.scalar_;
        HeapObject *newHeap = o.heap_;
        o.heap_ = emptyTag();
        o.scalar_ = 0.0;
        releaseHeap();
        scalar_ = newScalar;
        heap_ = newHeap;
    }
    return *this;
}
void Value::swap(Value &o) noexcept
{
    keel::swap(scalar_, o.scalar_);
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
    if (heap_->buffer && heap_->buffer->hasActiveSlices()
        && heap_->loadRefCount() == 1 && heap_->buffer->owns() && heap_->buffer->refCount() == 1) {
        heap_->buffer->detachActiveSlices();
    }
    // Views (non-owning buffers wrapped via Value::view / COW slice) and reshaped values
    // sharing a DataBuffer (buffer->refCount() > 1) must clone unconditionally.
    const bool isSharedOrView =
        heap_->buffer && (!heap_->buffer->owns() || heap_->buffer->refCount() > 1
                          || heap_->buffer->hasActiveSlices());
    if (!isSharedOrView && heap_->loadRefCount() <= 1)
        return;
    HeapObject *c = heap_->clone();
    releaseHeap();
    heap_ = c;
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
    HeapGuard h(HeapObject::create(keel::default_allocator()));
    h->type = type;
    h->dims = keel::move(dims);
    const keel::usize bytes = h->dims.numel() * elementSize(type);
    h->buffer = DataBuffer::createView(const_cast<void *>(data), bytes);
    v.heap_ = h.release();
    return v;
}

Value Value::scalar(keel::f64 v, keel::Allocator *)
{
    Value m;
    m.scalar_ = v;
    m.heap_ = nullptr;
    return m;
}
Value Value::logicalScalar(bool v, keel::Allocator *)
{
    Value m;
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
    HeapGuard h(HeapObject::create(mr));
    h->type = t;
    h->dims = {rows, cols};
    if (bytes > 0) {
        h->buffer = DataBuffer::create(bytes, h->alloc);
        zeroBufferFast(h->buffer->data(), bytes);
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
    HeapGuard h(HeapObject::create(mr));
    h->type = t;
    h->dims = {rows, cols};
    if (bytes > 0)
        h->buffer = DataBuffer::create(bytes, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::matrix3d(keel::usize rows, keel::usize cols, keel::usize pages, ValueType t, keel::Allocator *mr)
{
    const keel::usize total = checkedMulSize(checkedMulSize(rows, cols), pages);
    const keel::usize bytes = checkedMulSize(total, elementSize(t));
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = t;
    h->dims = {rows, cols, pages};
    if (bytes > 0) {
        h->buffer = DataBuffer::create(bytes, h->alloc);
        zeroBufferFast(h->buffer->data(), bytes);
    }
    m.heap_ = h.release();
    return m;
}
Value Value::matrix3dUninit(keel::usize rows, keel::usize cols, keel::usize pages, ValueType t, keel::Allocator *mr)
{
    const keel::usize total = checkedMulSize(checkedMulSize(rows, cols), pages);
    const keel::usize bytes = checkedMulSize(total, elementSize(t));
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = t;
    h->dims = {rows, cols, pages};
    if (bytes > 0)
        h->buffer = DataBuffer::create(bytes, h->alloc);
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
    HeapGuard h(HeapObject::create(mr));
    h->type = t;
    h->dims = keel::move(newDims);
    if (bytes > 0) {
        h->buffer = DataBuffer::create(bytes, h->alloc);
        zeroBufferFast(h->buffer->data(), bytes);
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
    HeapGuard h(HeapObject::create(mr));
    h->type = t;
    h->dims = keel::move(newDims);
    if (bytes > 0)
        h->buffer = DataBuffer::create(bytes, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::fromString(keel::StringRef s, keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::CHAR;
    h->dims = {1, s.size()};
    if (!s.empty()) {
        h->buffer = DataBuffer::create(s.size(), h->alloc);
        keel::mem_copy(h->buffer->data(), s.data(), s.size());
    }
    m.heap_ = h.release();
    return m;
}
Value Value::cell(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    const keel::usize total = checkedMulSize(rows, cols);
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::CELL;
    h->dims = {rows, cols};
    h->cellData = h->allocNew<keel::Array<Value>>(total, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::cell3D(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    const keel::usize total = checkedMulSize(checkedMulSize(rows, cols), pages);
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::CELL;
    h->dims = {rows, cols, pages};
    h->cellData = h->allocNew<keel::Array<Value>>(total, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::cellND(const keel::usize *dims, keel::i32 nd, keel::Allocator *mr)
{
    if (nd <= 0) return cell(0, 0, mr);
    if (nd == 1) return cell(dims[0], 1, mr);
    if (nd == 2) return cell(dims[0], dims[1], mr);
    if (nd == 3) return cell3D(dims[0], dims[1], dims[2], mr);
    Dims newDims(dims, nd);
    const keel::usize total = checkedMulDims(dims, nd);
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::CELL;
    h->dims = keel::move(newDims);
    h->cellData = h->allocNew<keel::Array<Value>>(total, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::csl(keel::usize n, keel::Allocator *mr)
{
    // A comma-separated list is stored exactly like a 1xn cell (shared cellData
    // backing); only the type tag distinguishes it. Producers fill the slots via
    // cslAt()/cellAt(); splicing contexts read cslCount() + cslAt().
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::CSL;
    h->dims = {1, n};
    h->cellData = h->allocNew<keel::Array<Value>>(n, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value collapseCsl(Value v)
{
    if (!v.isCsl())
        return v;  // pass-through: a non-CSL value is already a single value
    keel::usize n = v.cslCount();
    if (n == 1)
        return keel::move(v.cslAt(0));  // unwrap the sole element
    if (n == 0) {
        throw numkit::Error(
            "Insufficient number of values: a comma-separated list expanded to 0 "
            "values where 1 is required");
    }
    throw numkit::Error(
        keel::format_small<128>(
            "Too many values: a comma-separated list expanded to {} values where 1 is required",
            n).c_str());
}

Value Value::stringScalar(keel::StringRef s, keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::STRING;
    h->dims = {1, 1};
    h->cellData = h->allocNew<keel::Array<Value>>(1, Value::fromString(s, h->alloc), h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::stringMissing(keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::STRING;
    h->dims = {1, 1};
    h->cellData = h->allocNew<keel::Array<Value>>(1, Value(), h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::stringArray(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    const keel::usize total = checkedMulSize(rows, cols);
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::STRING;
    h->dims = {rows, cols};
    // Initialize with empty strings
    h->cellData = h->allocNew<keel::Array<Value>>(total, Value::fromString("", h->alloc), h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::stringArray3D(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    const keel::usize total = checkedMulSize(checkedMulSize(rows, cols), pages);
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::STRING;
    h->dims = {rows, cols, pages};
    h->cellData = h->allocNew<keel::Array<Value>>(total, Value::fromString("", h->alloc), h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::stringArrayND(const keel::usize *dims, keel::i32 nd, keel::Allocator *mr)
{
    if (nd <= 0) return stringArray(0, 0, mr);
    if (nd == 1) return stringArray(dims[0], 1, mr);
    if (nd == 2) return stringArray(dims[0], dims[1], mr);
    if (nd == 3) return stringArray3D(dims[0], dims[1], dims[2], mr);
    Dims newDims(dims, nd);
    const keel::usize total = checkedMulDims(dims, nd);
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::STRING;
    h->dims = keel::move(newDims);
    h->cellData = h->allocNew<keel::Array<Value>>(total, Value::fromString("", h->alloc), h->alloc);
    m.heap_ = h.release();
    return m;
}

Value Value::structure(keel::Allocator *mr)
{
    return structArray(1, 1, mr);
}

Value Value::structArray(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    const keel::usize n = checkedMulSize(rows, cols);
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::STRUCT;
    h->dims = {rows, cols};
    h->structArray = h->allocNew<keel::Array<keel::HashMap<keel::String, Value>>>(h->alloc);
    h->structArray->reserve(n);
    for (keel::usize i = 0; i < n; ++i)
        h->structArray->push_back(keel::HashMap<keel::String, Value>(h->alloc));
    h->fieldOrder = h->allocNew<keel::Array<keel::String>>(h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::funcHandle(keel::StringRef name, keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::FUNC_HANDLE;
    h->dims = {1, 1};
    h->funcName = h->allocNew<keel::String>(name, h->alloc);
    m.heap_ = h.release();
    return m;
}
Value Value::object(keel::StringRef className,
                    keel::Arc<ObjectState> state, bool isHandle,
                    keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::OBJECT;
    h->dims = {1, 1}; // scalar object = 1×1 array of one state
    h->objClass = h->allocNew<keel::String>(className, h->alloc);
    if (state && state->className.empty())
        state->className = keel::String::from(className, h->alloc);
    h->objStates.push_back(keel::move(state));
    h->objIsHandle = isHandle;
    m.heap_ = h.release();
    return m;
}
Value Value::objectArray(keel::StringRef className, const Dims &dims,
                         keel::Array<keel::Arc<ObjectState>> states, bool isHandle,
                         keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::OBJECT;
    h->dims = dims;
    h->objClass = h->allocNew<keel::String>(className, h->alloc);
    for (auto &s : states) {
        if (s && s->className.empty())
            s->className = keel::String::from(className, h->alloc);
    }
    if (states.allocator() == h->alloc) {
        h->objStates = keel::move(states);
    } else {
        h->objStates.reserve(states.size());
        for (auto &s : states)
            h->objStates.push_back(keel::move(s));
    }
    h->objIsHandle = isHandle;
    m.heap_ = h.release();
    return m;
}

Value Value::complexScalar(keel::c64 v, keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::COMPLEX;
    h->dims = {1, 1};
    h->buffer = DataBuffer::create(sizeof(keel::c64), h->alloc);
    *h->buffer->as<keel::c64>() = v;
    m.heap_ = h.release();
    return m;
}
Value Value::complexScalar(keel::f64 re, keel::f64 im, keel::Allocator *mr)
{
    return complexScalar(keel::c64(re, im), mr);
}
Value Value::complexMatrix(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    return matrix(rows, cols, ValueType::COMPLEX, mr);
}
Value Value::complexMatrixUninit(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    return matrixUninit(rows, cols, ValueType::COMPLEX, mr);
}
Value Value::complexSingleScalar(keel::c32 v, keel::Allocator *mr)
{
    Value m;
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::COMPLEX_SINGLE;
    h->dims = {1, 1};
    h->buffer = DataBuffer::create(sizeof(keel::c32), h->alloc);
    *h->buffer->as<keel::c32>() = v;
    m.heap_ = h.release();
    return m;
}
Value Value::complexSingleScalar(keel::f32 re, keel::f32 im, keel::Allocator *mr)
{
    return complexSingleScalar(keel::c32(re, im), mr);
}
Value Value::complexSingleMatrix(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    return matrix(rows, cols, ValueType::COMPLEX_SINGLE, mr);
}
Value Value::complexSingleMatrixUninit(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    return matrixUninit(rows, cols, ValueType::COMPLEX_SINGLE, mr);
}

ValueType Value::type() const
{
    if (heap_ == nullptr)
        return ValueType::DOUBLE;
    if (heap_ == emptyTag() || heap_ == deletedTag())
        return ValueType::EMPTY;
    if (heap_ == logicalTrueTag() || heap_ == logicalFalseTag())
        return ValueType::LOGICAL;
    return heap_->type;
}
const Dims &Value::dims() const
{
    if (heap_ == nullptr)
        return sScalarDims;
    if (heap_ == emptyTag() || heap_ == deletedTag())
        return sEmptyDims;
    if (heap_ == logicalTrueTag() || heap_ == logicalFalseTag())
        return sScalarDims;
    return heap_->dims;
}
keel::usize Value::numel() const
{
    return dims().numel();
}
bool Value::isScalar() const
{
    if (heap_ == nullptr || heap_ == logicalTrueTag() || heap_ == logicalFalseTag())
        return true;
    if (heap_ == emptyTag() || heap_ == deletedTag())
        return false;
    return heap_->dims.isScalar();
}
bool Value::isEmpty() const
{
    if (heap_ == emptyTag() || heap_ == deletedTag())
        return true;
    if (heap_ == nullptr || heap_ == logicalTrueTag() || heap_ == logicalFalseTag())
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
keel::usize Value::cslCount() const
{
    return (isHeap() && heap_->cellData) ? heap_->cellData->size() : 0;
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
    return isHeap() && heap_->sparseData != nullptr;
}
bool Value::isUniquelyOwnedDense() const noexcept
{
    return isHeap() && heap_->sparseData == nullptr
        && heap_->loadRefCount() == 1
        && heap_->buffer != nullptr
        && heap_->buffer->owns()
        && heap_->buffer->refCount() == 1
        && !heap_->buffer->hasActiveSlices();
}
bool Value::isUniquelyOwnedDense(ValueType expectedType) const noexcept
{
    return isUniquelyOwnedDense() && heap_->type == expectedType;
}

const void *Value::rawData() const
{
    if (heap_ == nullptr)
        return &scalar_;
    if (heap_ == logicalTrueTag()) {
        static const keel::u8 t = 1;
        return &t;
    }
    if (heap_ == logicalFalseTag()) {
        static const keel::u8 f = 0;
        return &f;
    }
    if (isTag())
        return nullptr;
    return heap_->buffer ? heap_->buffer->data() : nullptr;
}
keel::usize Value::rawBytes() const
{
    if (heap_ == nullptr)
        return sizeof(keel::f64);
    if (heap_ == logicalTrueTag() || heap_ == logicalFalseTag())
        return sizeof(keel::u8);
    if (isTag())
        return 0;
    if (!heap_->buffer)
        return 0;
    const keel::usize es = elementSize(heap_->type);
    if (es > 0)
        return keel::min(heap_->dims.numel() * es, heap_->buffer->bytes());
    return heap_->buffer->bytes();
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
        if (sp->isLogical)
            return cscBytes(sp->l, sizeof(keel::u8));
        if (sp->isComplex)
            return cscBytes(sp->c, sizeof(keel::c64));
        return cscBytes(sp->d, sp->isSingle ? sizeof(keel::f32) : sizeof(keel::f64));
    }
    if (val.isString()) {
        keel::usize total = 0u;
        const keel::usize n = val.numel();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!val.stringIsMissing(i))
                total += val.stringElemRef(i).size();
        }
        return total;
    }
    if (val.isStruct()) {
        // Field names are the struct's own metadata, stored once for the
        // whole array.
        keel::usize total = 0u;
        const auto order = val.fieldNamesInOrder();
        for (const auto &nm : order)
            total += nm.size();
        const keel::usize n = val.numel();
        const bool arr = val.isStructArray();
        for (keel::usize e = 0u; e < n; ++e) {
            const auto &fm = arr ? val.structArrayElem(e) : val.structFields();
            for (const auto &nm : order) {
                if (const Value *vp = fm.get(nm))
                    total += deepBytesDepth(*vp, depth + 1);
            }
        }
        return total;
    }
    if (val.isCell()) {
        keel::usize total = 0u;
        const keel::usize n = val.numel();
        for (keel::usize i = 0u; i < n; ++i)
            total += deepBytesDepth(val.cellAt(i), depth + 1);
        return total;
    }
    if (val.isObject()) {
        keel::usize total = 0u;
        const keel::usize n = val.objectCount();
        for (keel::usize i = 0u; i < n; ++i) {
            const ObjectState *st = val.objectStateAt(i);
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


void *Value::rawDataMut()
{
    if (heap_ == nullptr)
        return &scalar_;
    if (!isHeap())
        return nullptr;
    detach();
    return heap_->buffer ? heap_->buffer->data() : nullptr;
}

} // namespace numkit
