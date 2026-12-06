#include <numkit/value/shape_ops.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/object.hpp> // ObjectState (deepCopy) for object arrays

#include <keel/algo.h>
#include <keel/bits.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/small_array.h>
#include <keel/string.h>
#include <keel/thread_pool.h>


namespace numkit {

namespace {

inline keel::usize checkedMulSize(keel::usize a, keel::usize b)
{
    const auto out = keel::checked_mul(a, b);
    if (!out)
        throw numkit::Error("Maximum variable size allowed by the program is exceeded");
    return *out;
}

inline keel::usize checkedMulDims(const keel::usize *dims, keel::i32 nd)
{
    keel::usize total = 1;
    for (keel::i32 i = 0; i < nd; ++i)
        total = checkedMulSize(total, dims[i]);
    return total;
}

template <typename T>
inline T roundSaturateInt(keel::f64 v) noexcept
{
    return keel::round_sat<T>(v);
}

inline char doubleToCharSafe(keel::f64 v) noexcept
{
    return keel::as<char>(keel::round_sat<keel::u8>(v));
}

} // namespace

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
        releaseHeap();
        scalar_ = o.scalar_;
        heap_ = o.heap_;
        if (isHeap())
            heap_->addRef();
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
        releaseHeap();
        scalar_ = o.scalar_;
        heap_ = o.heap_;
        o.heap_ = emptyTag();
        o.scalar_ = 0.0;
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

static inline bool isContiguousSubscript(const keel::usize *idx, keel::usize count) noexcept
{
    if (idx == nullptr || count <= 1)
        return true;
    const keel::usize base = idx[0];
    if (idx[count - 1] != base + (count - 1))
        return false;
    for (keel::usize i = 1; i < count; ++i) {
        if (idx[i] != base + i)
            return false;
    }
    return true;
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
keel::StringRef Value::stringElemRef(keel::usize i) const
{
    if (!isHeap() || heap_->type != ValueType::STRING || !heap_->cellData || i >= heap_->cellData->size())
        return {};
    return (*heap_->cellData)[i].asStringRef();
}
keel::String Value::stringElem(keel::usize i, keel::Allocator *alloc) const
{
    return keel::String(stringElemRef(i), alloc);
}
void Value::stringElemSet(keel::usize i, keel::StringRef s)
{
    if (!isHeap() || heap_->type != ValueType::STRING || !heap_->cellData)
        throw numkit::Error("Not a string array");
    detach();
    if (i >= heap_->cellData->size())
        heap_->cellData->resize(i + 1, Value::fromString("", heap_->alloc));
    (*heap_->cellData)[i] = Value::fromString(s, heap_->alloc);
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
// ============================================================
// Colon range: start:step:stop → row vector
// ============================================================
keel::usize Value::colonCount(keel::f64 start, keel::f64 step, keel::f64 stop)
{
    if (keel::is_nan(start) || keel::is_nan(step) || keel::is_nan(stop))
        return 0; // MATLAB: NaN in colon produces empty
    if (keel::is_inf(start) || keel::is_inf(stop))
        throw numkit::Error("Maximum variable size allowed by the program is exceeded");
    if (step == 0.0)
        throw numkit::Error("Colon step cannot be zero");
    if (keel::is_inf(step))
        return (step > 0 && stop >= start) || (step < 0 && stop <= start) ? 1 : 0;
    if ((step > 0 && stop < start) || (step < 0 && stop > start))
        return 0;
    // FP-noise tolerance: scale-relative epsilon. Avoids dropping the
    // last element when (stop-start)/step lands a few ULP shy of an
    // integer (e.g. 0:0.1:1 gives 11, not 10), without overshooting on
    // clean integer steps (e.g. 1:2:10 gives 5, not 6 — see Value's
    // own gtest and MATLAB parity).
    const keel::f64 rng = (stop - start) / step;
    const keel::f64 tol = 3.0 * keel::Limits<keel::f64>::kEpsilon
                           * keel::max(keel::abs(start), keel::abs(stop))
                           / keel::abs(step);
    keel::f64 n = keel::floor(rng + tol) + 1;
    if (n < 0)
        n = 0;
    keel::f64 last = start + (n - 1) * step;
    // Trim only when truly past the stop (beyond tol).
    if (step > 0 && last > stop + tol * keel::abs(step))
        n--;
    if (step < 0 && last < stop - tol * keel::abs(step))
        n--;
    if (n < 0)
        n = 0;
    return keel::as<keel::usize>(n);
}

Value Value::colonRange(keel::f64 start, keel::f64 stop, keel::Allocator *mr)
{
    return colonRange(start, 1.0, stop, mr);
}

Value Value::colonRange(keel::f64 start, keel::f64 step, keel::f64 stop, keel::Allocator *mr)
{
    keel::usize count = Value::colonCount(start, step, stop);
    auto result = Value::matrix(1, count, ValueType::DOUBLE, mr);
    if (count > 0) {
        keel::f64 *d = result.doubleDataMut();
        for (keel::usize i = 0; i < count; ++i)
            d[i] = start + keel::as<keel::f64>(i) * step;
        if (count >= 2) {
            keel::f64 last = start + keel::as<keel::f64>(count - 1) * step;
            if ((step > 0 && last > stop) || (step < 0 && last < stop))
                d[count - 1] = stop;
        }
    }
    return result;
}

Value Value::colonRangeTyped(keel::f64 start, keel::f64 stop, ValueType t,
                              keel::Allocator *mr)
{
    return colonRangeTyped(start, 1.0, stop, t, mr);
}

Value Value::colonRangeTyped(keel::f64 start, keel::f64 step, keel::f64 stop,
                              ValueType t, keel::Allocator *mr)
{
    if (t == ValueType::DOUBLE)
        return colonRange(start, step, stop, mr);
    keel::usize count = Value::colonCount(start, step, stop);
    Value result = Value::matrix(1, count, t, mr);
    if (count == 0) return result;
    auto write_loop = [&](auto *dp, auto /*tag*/) {
        using T = keel::RemovePointer<decltype(dp)>;
        for (keel::usize i = 0; i < count; ++i)
            dp[i] = static_cast<T>(start + keel::as<keel::f64>(i) * step);
        if (count >= 2) {
            keel::f64 last = start + keel::as<keel::f64>(count - 1) * step;
            if ((step > 0 && last > stop) || (step < 0 && last < stop))
                dp[count - 1] = static_cast<T>(stop);
        }
    };
    switch (t) {
      case ValueType::CHAR: {
        char *cp = result.charDataMut();
        for (keel::usize i = 0; i < count; ++i) {
            keel::f64 v = keel::floor(start + keel::as<keel::f64>(i) * step);
            if (v < 0.0) v = 0.0;
            else if (v > 255.0) v = 255.0;
            cp[i] = keel::as<char>(keel::as<keel::u8>(v));
        }
        break;
      }
      case ValueType::SINGLE:  write_loop(result.singleDataMut(),  keel::f32{});    break;
      case ValueType::LOGICAL: write_loop(result.logicalDataMut(), keel::u8{});  break;
      case ValueType::INT8:    write_loop(result.int8DataMut(),    keel::i8{});   break;
      case ValueType::INT16:   write_loop(result.int16DataMut(),   keel::i16{});  break;
      case ValueType::INT32:   write_loop(result.int32DataMut(),   keel::i32{});  break;
      case ValueType::INT64:   write_loop(result.int64DataMut(),   keel::i64{});  break;
      case ValueType::UINT8:   write_loop(result.uint8DataMut(),   keel::u8{});  break;
      case ValueType::UINT16:  write_loop(result.uint16DataMut(),  keel::u16{}); break;
      case ValueType::UINT32:  write_loop(result.uint32DataMut(),  keel::u32{}); break;
      case ValueType::UINT64:  write_loop(result.uint64DataMut(),  keel::u64{}); break;
      default:
        throw numkit::Error("colonRangeTyped: unsupported output type");
    }
    return result;
}

// ============================================================
// Concat helpers: type promotion and element access
// ============================================================

// Type promotion order for concatenation. An INTEGER operand dominates: MATLAB
// R2025b returns the class of the FIRST integer operand, casting every other
// operand (double / logical / a different integer class / the real part of a
// complex) to it with round-half-away + saturate — it is NOT an error. With no
// integer present: COMPLEX > DOUBLE > LOGICAL. (char / cell / complex have their
// own dedicated concat paths before this is reached; single stays unsupported.)
static ValueType promoteNumericType(const Value *elems, keel::usize count)
{
    bool hasDouble = false;
    bool hasSingle = false;
    bool hasComplex = false;
    bool hasInt = false;
    ValueType firstInt = ValueType::DOUBLE;
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        const ValueType t = elems[i].type();
        if (isIntegerType(t)) {
            if (!hasInt) { hasInt = true; firstInt = t; }
            continue;
        }
        switch (t) {
        case ValueType::COMPLEX:
            hasComplex = true;
            break;
        case ValueType::SINGLE:
            hasSingle = true;
            break;
        case ValueType::DOUBLE:
            hasDouble = true;
            break;
        case ValueType::LOGICAL:
            break;
        default:
            throw numkit::Error(
                keel::format_small<96>("Concatenation not supported for type '{}'",
                                       mtypeName(elems[i].type())).c_str());
        }
    }
    if (hasInt)
        return firstInt;          // integer class dominates (cast the rest)
    if (hasComplex)
        return ValueType::COMPLEX;
    if (hasSingle)
        return ValueType::SINGLE;
    if (hasDouble)
        return ValueType::DOUBLE;
    return ValueType::LOGICAL; // all-logical stays logical
}

// Cast a DOUBLE working buffer to an integer class with MATLAB's conversion
// (round half away from zero, then saturate to the class range). Used to finish
// an integer concatenation that was computed in double precision.
static Value castConcatToInteger(const Value &d, ValueType vt,
                                 keel::Allocator *mr)
{
    const auto &dd = d.dims();
    keel::usize dBuf[Dims::kMaxRank];
    const keel::i32 nd = dd.ndim();
    for (keel::i32 i = 0; i < nd; ++i)
        dBuf[i] = dd.dim(i);
    Value r = Value::matrixND(dBuf, nd, vt, mr);
    const keel::usize n = d.numel();
    const keel::f64 *src = d.doubleData();
    auto fill = [&](auto *dst) {
        using T = keel::RemovePointer<keel::RemoveCvRef<decltype(dst)>>;
        for (keel::usize i = 0; i < n; ++i)
            dst[i] = roundSaturateInt<T>(src[i]);
    };
    switch (vt) {
    case ValueType::INT8:   fill(r.int8DataMut());   break;
    case ValueType::INT16:  fill(r.int16DataMut());  break;
    case ValueType::INT32:  fill(r.int32DataMut());  break;
    case ValueType::INT64:  fill(r.int64DataMut());  break;
    case ValueType::UINT8:  fill(r.uint8DataMut());  break;
    case ValueType::UINT16: fill(r.uint16DataMut()); break;
    case ValueType::UINT32: fill(r.uint32DataMut()); break;
    case ValueType::UINT64: fill(r.uint64DataMut()); break;
    default: break;
    }
    return r;
}

// Read one element as double. Supports every numeric ValueType plus CHAR
// (returns the character's ASCII value) and LOGICAL (0/1). COMPLEX
// contributes the real part only, matching MATLAB's double(complex).
keel::f64 Value::elemAsDouble(keel::usize idx) const
{
    switch (type()) {
    case ValueType::DOUBLE:  return doubleData()[idx];
    case ValueType::LOGICAL: return keel::as<keel::f64>(logicalData()[idx]);
    case ValueType::COMPLEX: return complexData()[idx].real();
    case ValueType::CHAR:
        return keel::as<keel::f64>(keel::as<keel::u8>(charData()[idx]));
    case ValueType::SINGLE:  return keel::as<keel::f64>(singleData()[idx]);
    case ValueType::INT8:    return keel::as<keel::f64>(int8Data()[idx]);
    case ValueType::INT16:   return keel::as<keel::f64>(int16Data()[idx]);
    case ValueType::INT32:   return keel::as<keel::f64>(int32Data()[idx]);
    case ValueType::INT64:   return keel::as<keel::f64>(int64Data()[idx]);
    case ValueType::UINT8:   return keel::as<keel::f64>(uint8Data()[idx]);
    case ValueType::UINT16:  return keel::as<keel::f64>(uint16Data()[idx]);
    case ValueType::UINT32:  return keel::as<keel::f64>(uint32Data()[idx]);
    case ValueType::UINT64:  return keel::as<keel::f64>(uint64Data()[idx]);
    case ValueType::OBJECT: {
        const auto *st = objectStateAt(idx);
        if (st && st->native)
            return st->native->asDouble();
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as double from type '{}'",
                                   mtypeName(type())).c_str());
    }
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as double from type '{}'",
                                   mtypeName(type())).c_str());
    }
}

// Read one element as keel::c64. Real-only types contribute zero
// imaginary part, matching MATLAB's real→complex promotion rule.
static keel::c64 readElemAsComplex(const Value &v, keel::usize idx)
{
    switch (v.type()) {
    case ValueType::COMPLEX:
        return v.complexData()[idx];
    case ValueType::DOUBLE:
    case ValueType::LOGICAL:
    case ValueType::CHAR:
    case ValueType::SINGLE:
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
        return keel::c64(v.elemAsDouble(idx), 0.0);
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as complex from type '{}'",
                                   mtypeName(v.type())).c_str());
    }
}

// Read one element as uint8_t logical. Every real numeric type is
// accepted — any non-zero is true. Matches MATLAB so concatenation
// of mixed-type arrays into a logical result behaves uniformly.
static keel::u8 readElemAsLogical(const Value &v, keel::usize idx)
{
    switch (v.type()) {
    case ValueType::LOGICAL:
        return v.logicalData()[idx];
    case ValueType::DOUBLE:
    case ValueType::CHAR:
    case ValueType::SINGLE:
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
        return v.elemAsDouble(idx) != 0.0 ? 1 : 0;
    case ValueType::COMPLEX:
        return (v.complexData()[idx] != keel::c64(0.0, 0.0)) ? 1 : 0;
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as logical from type '{}'",
                                   mtypeName(v.type())).c_str());
    }
}

// Get dimensions for a concat element: rows, cols, outer slice product (axes >= 2).
// Scalars are treated as 1×1×1.
static void getElemDims(const Value &v, keel::usize &r, keel::usize &c, keel::usize &p)
{
    if (v.isScalar()) {
        r = c = p = 1;
    } else {
        auto &d = v.dims();
        r = d.rows();
        c = d.cols();
        p = 1;
        for (keel::i32 k = 2; k < d.ndim(); ++k)
            p *= d.dim(k);
    }
}

// Validate and accumulate one dimension (rows or pages) that must match across elements.
// First non-empty element sets the value; subsequent must agree (broadcast 1 allowed).
static void matchDim(keel::usize &out, keel::usize elem, bool &set)
{
    if (!set) {
        out = elem;
        set = true;
    } else if (out != elem && elem != 1 && out != 1) {
        throw numkit::Error(
            "Dimensions of arrays being concatenated are not consistent");
    }
    if (elem > 1)
        out = elem;
}

// Validate and compute higher dimensions (axes >= 2) across non-empty concat operands.
// Returns maxNdim (>= 2) and populates higherDims[2..maxNdim-1].
static keel::i32 collectHigherDims(const Value *elems, keel::usize count, keel::usize (&higherDims)[Dims::kMaxRank])
{
    keel::i32 maxNd = 2;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty())
            maxNd = keel::max(maxNd, elems[i].dims().ndim());
    if (maxNd > Dims::kMaxRank)
        throw numkit::Error("Maximum array dimensionality exceeded");
    for (keel::i32 k = 2; k < maxNd; ++k) {
        keel::usize dk = 1;
        bool set = false;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            const keel::usize ed = elems[i].isScalar() ? 1 : elems[i].dims().dim(k);
            matchDim(dk, ed, set);
        }
        higherDims[k] = dk;
    }
    return maxNd;
}

// Copy elements from source into a column-major destination buffer.
// Template avoids duplicating the loop structure for double vs keel::c64.
template<typename T, typename ReadFunc>
static void copyBlock(T *dst, keel::usize dstRows, keel::usize dstCols,
                      const Value &src, keel::usize srcRows, keel::usize srcCols, keel::usize srcPages,
                      keel::usize rowOff, keel::usize colOff, keel::usize pages,
                      ReadFunc read)
{
    keel::usize dstSlice = dstRows * dstCols;
    keel::usize srcSlice = srcRows * srcCols;
    for (keel::usize p = 0; p < pages; ++p) {
        const keel::usize sp = (srcPages <= 1) ? 0 : p;
        for (keel::usize c = 0; c < srcCols; ++c)
            for (keel::usize r = 0; r < srcRows; ++r)
                dst[(rowOff + r) + (colOff + c) * dstRows + p * dstSlice] =
                    read(src, r + c * srcRows + sp * srcSlice);
    }
}

// ============================================================
// Horizontal concatenation: [a, b, c]
// Concatenates along dimension 2 (columns).
// Rows and pages must match across all elements.
// ============================================================
// Concatenate struct operands (probed R2025b): every non-empty operand
// must be a struct (anything else is a conversion error:
// "Conversion to struct from <class> is not possible"); the field SETS
// must match (order-insensitive — the result keeps the FIRST operand's
// field order; mismatch is the reference's structFieldBad diagnostic);
// empties are neutral. Struct arrays concatenate element-wise with the
// usual dimension rules.
Value Value::concatStructs(const Value *elems, keel::usize count, bool vertical,
                           keel::Allocator *mr)
{
    if (!mr)
        mr = keel::default_allocator();
    keel::SmallArray<const Value *, 8> ops(mr);
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        if (!elems[i].isStruct())
            throw numkit::Error(
                keel::format_small<128>("Conversion to struct from {} is not possible",
                                        mtypeName(elems[i].type())).c_str());
        ops.push_back(&elems[i]);
    }
    if (ops.empty())
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    const keel::Array<keel::String> fields0 = ops[0]->fieldNamesInOrder();
    {
        keel::Array<keel::String> sorted0 = fields0.clone(mr);
        keel::sort(sorted0);
        for (keel::usize k = 1; k < ops.size(); ++k) {
            keel::Array<keel::String> fk = ops[k]->fieldNamesInOrder();
            keel::sort(fk);
            bool same = (fk.size() == sorted0.size());
            if (same) {
                for (keel::usize j = 0; j < fk.size(); ++j) {
                    if (fk[j] != sorted0[j]) {
                        same = false;
                        break;
                    }
                }
            }
            if (!same)
                throw numkit::Error(
                    "Names of fields in structure arrays being concatenated "
                    "do not match. Concatenation of structure arrays "
                    "requires that these arrays have the same set of "
                    "fields.");
        }
    }

    auto srcElem = [](const Value &v, keel::usize flat) -> const keel::HashMap<keel::String, Value> & {
        return v.isStructArray() ? v.structArrayElem(flat) : v.structFields();
    };

    keel::usize totalA = 0, b = 0;
    bool bSet = false;
    for (const Value *op : ops) {
        const keel::usize r = op->dims().rows(), c = op->dims().cols();
        totalA += vertical ? r : c;
        if (op->numel() == 0) {
            b = keel::max(b, vertical ? c : r);
        } else {
            const keel::usize other = vertical ? c : r;
            if (bSet && b != other)
                throw numkit::Error(
                    "Dimensions of arrays being concatenated are not "
                    "consistent");
            b = other;
            bSet = true;
        }
    }
    // Shape: vertical → (totalA × b); horizontal → (b × totalA).
    const keel::usize rows = vertical ? totalA : b;
    const keel::usize cols = vertical ? b : totalA;
    Value out = Value::structArray(rows, cols, mr);
    keel::usize off = 0;
    for (const Value *op : ops) {
        const keel::usize r = op->dims().rows(), c = op->dims().cols();
        for (keel::usize cc = 0; cc < c; ++cc) {
            for (keel::usize rr = 0; rr < r; ++rr) {
                const keel::usize src = cc * r + rr;
                const keel::usize dst = vertical ? cc * rows + (off + rr)
                                            : (off + cc) * rows + rr;
                const auto &m = srcElem(*op, src);
                for (const keel::String &name : fields0) {
                    if (const Value *vp = m.get(name))
                        out.setField(dst, name, *vp);
                }
            }
        }
        off += vertical ? r : c;
    }
    return out;
}

// Concatenate object elements (all the same class) into a 1×N row
// (vertical=false) or N×1 column object array, applying the per-element
// value/handle rule (value classes deep-copy, handle classes alias).
// Throws if objects are mixed with non-objects or different classes.
Value Value::concatObjects(const Value *elems, keel::usize count, bool vertical,
                           keel::Allocator *mr)
{
    if (!mr)
        mr = keel::default_allocator();
    keel::StringRef clsName;
    bool handle = false;
    const NativePayload *protoNative = nullptr;
    for (keel::usize i = 0; i < count; ++i) {
        if (!elems[i].isEmpty() && elems[i].isObject()) {
            clsName = elems[i].objectClassNameRef();
            handle = elems[i].objectIsHandle();
            if (const ObjectState *st = elems[i].objectStateConst())
                protoNative = st->native.get();
            break;
        }
    }
    const bool canPromoteNumeric =
        protoNative && (protoNative->fromScalarDouble(0.0, mr) != nullptr);

    keel::Array<Value> promotedStorage(mr);
    promotedStorage.reserve(count);
    keel::SmallArray<const Value *, 8> ops(mr);
    ops.reserve(count);

    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        if (!elems[i].isObject()) {
            if (canPromoteNumeric && (elems[i].isNumeric() || elems[i].isLogical())) {
                const keel::usize n = elems[i].numel();
                keel::Array<keel::Arc<ObjectState>> states(mr);
                states.reserve(n);
                for (keel::usize k = 0; k < n; ++k) {
                    auto st = keel::make_arc_in<ObjectState>(mr, mr);
                    st->native = protoNative->fromScalarDouble(elems[i].elemAt(k).toScalar(), mr);
                    states.push_back(keel::move(st));
                }
                promotedStorage.push_back(
                    Value::objectArray(clsName, elems[i].dims(), keel::move(states), handle, mr));
                continue;
            }
            throw numkit::Error(
                "Cannot concatenate an object with a non-object value");
        }
        const keel::StringRef otherCls = elems[i].objectClassNameRef();
        if (otherCls != clsName) {
            auto isGraphicsCls = [](keel::StringRef c) {
                return c.starts_with("matlab.graphics.") || c.starts_with("matlab.ui.");
            };
            if (isGraphicsCls(clsName) && isGraphicsCls(otherCls)) {
                clsName = "matlab.graphics.Graphics";
            } else {
                throw numkit::Error(
                    "Cannot concatenate objects of different classes");
            }
        }
    }
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::OBJECT;
    h->objClass = h->allocNew<keel::String>(clsName, h->alloc);
    h->objIsHandle = handle;
    auto pushState = [&](const keel::Arc<ObjectState> &st) {
        h->objStates.push_back((handle || !st) ? st : st->deepCopy(mr));
    };
    // Gather the non-empty object operands (column-major storage + dims).
    keel::usize promIdx = 0;
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        if (elems[i].isObject())
            ops.push_back(&elems[i]);
        else
            ops.push_back(&promotedStorage[promIdx++]);
    }

    if (!vertical) {
        // horzcat: operands share #rows; result is R×(Σcols). Column-major
        // layout makes this a straight append of each operand's states.
        keel::usize rows = ops.empty() ? 0 : ops[0]->heap_->dims.rows();
        keel::usize cols = 0;
        for (const Value *o : ops) {
            if (o->heap_->dims.rows() != rows)
                throw numkit::Error(
                    "Dimensions of arrays being concatenated are not consistent");
            cols += o->heap_->dims.cols();
            for (const auto &st : o->heap_->objStates)
                pushState(st);
        }
        h->dims = Dims(rows, cols);
    } else {
        // vertcat: operands share #cols; result is (Σrows)×C. Column-major
        // requires interleaving each operand's j-th column in turn.
        keel::usize cols = ops.empty() ? 0 : ops[0]->heap_->dims.cols();
        keel::usize rows = 0;
        for (const Value *o : ops) {
            if (o->heap_->dims.cols() != cols)
                throw numkit::Error(
                    "Dimensions of arrays being concatenated are not consistent");
            rows += o->heap_->dims.rows();
        }
        for (keel::usize j = 0; j < cols; ++j)
            for (const Value *o : ops) {
                keel::usize orow = o->heap_->dims.rows();
                for (keel::usize r = 0; r < orow; ++r)
                    pushState(o->heap_->objStates[j * orow + r]);
            }
        h->dims = Dims(rows, cols);
    }
    Value out;
    out.heap_ = h.release();
    return out;
}

Value Value::horzcat(const Value *elems, keel::usize count, keel::Allocator *mr)
{
    // OBJECT concatenation: [a b] of same-class objects → a 1×N row array.
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isObject())
            return concatObjects(elems, count, /*vertical=*/false, mr);

    // STRUCT concatenation: same field set → struct array (probed R2025b).
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isStruct())
            return concatStructs(elems, count, /*vertical=*/false, mr);

    // String array horzcat: ["a", "b", "c"] → 1×3 string
    bool hasString = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::STRING) {
            hasString = true;
            break;
        }
    if (hasString) {
        keel::usize totalCols = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            if (elems[i].isString())
                totalCols += elems[i].dims().cols();
            else
                totalCols += 1; // scalar char or other → one string element
        }
        auto result = Value::stringArray(1, totalCols);
        keel::usize pos = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            if (elems[i].isString()) {
                for (keel::usize j = 0; j < elems[i].numel(); ++j)
                    result.stringElemSet(pos++, elems[i].stringElem(j));
            } else {
                result.stringElemSet(pos++, elems[i].toString());
            }
        }
        return result;
    }

    // Char concatenation path
    bool hasChar = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::CHAR) {
            hasChar = true;
            break;
        }

    if (hasChar) {
        keel::usize rows = 0, totalCols = 0;
        bool rowsSet = false, multiRow = false, sameRows = true;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty()) continue;
            keel::usize eR = elems[i].dims().rows();
            keel::usize eC = elems[i].dims().cols();
            if (eR > 1) multiRow = true;
            if (!rowsSet) { rows = eR; rowsSet = true; }
            else if (rows != eR) sameRows = false;
            totalCols += eC;
        }
        keel::String result(mr);
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            if (elems[i].type() == ValueType::CHAR) {
                result.append(keel::StringRef(elems[i].charData(), elems[i].numel()));
            } else if (elems[i].isScalar()) {
                result.push_back(keel::as<char>(keel::round_i32(elems[i].toScalar())));
            } else {
                // Non-scalar double/logical: convert each element to char
                const keel::f64 *d = elems[i].doubleData();
                for (keel::usize k = 0; k < elems[i].numel(); ++k)
                    result.push_back(keel::as<char>(keel::round_i32(d[k])));
            }
        }
        if (multiRow && sameRows && rows > 1 && rows * totalCols == result.size()) {
            Value out = Value::matrix(rows, totalCols, ValueType::CHAR, mr);
            keel::mem_copy(out.charDataMut(), result.data(), result.size());
            return out;
        }
        return Value::fromString(result, mr);
    }

    // Cell horzcat: [c1, c2] concatenates cell contents side by side
    // (MATLAB semantics; was a "Concatenation not supported" error).
    bool hasCellH = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::CELL) {
            hasCellH = true;
            break;
        }
    if (hasCellH) {
        keel::usize totalCols = 0, rows = 0;
        bool rowsSet = false;
        for (keel::usize i = 0; i < count; ++i) {
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            totalCols += eC;
            if (elems[i].isEmpty()) {
                rows = keel::max(rows, eR);
            } else {
                matchDim(rows, eR, rowsSet);
            }
        }
        auto result = Value::cell(rows, totalCols, mr);
        keel::usize colOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty() || elems[i].type() != ValueType::CELL)
                continue;
            keel::usize eR = elems[i].dims().rows();
            keel::usize eC = elems[i].dims().cols();
            for (keel::usize c = 0; c < eC; ++c)
                for (keel::usize r = 0; r < eR; ++r)
                    result.cellAt((colOff + c) * rows + r) =
                        elems[i].cellAt(c * eR + r);
            colOff += eC;
        }
        return result;
    }

    // Collect dimensions
    keel::usize totalCols = 0, emptyCols = 0, rows = 0, pages = 1;
    bool rowsSet = false, pagesSet = false;

    for (keel::usize i = 0; i < count; ++i) {
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);
        if (elems[i].isEmpty()) {
            // Mirror of the vertcat empty rule (probed R2025b): empties
            // add 0 columns and participate with MAX height —
            // [zeros(0,2), zeros(0,2)] is 0x4, [zeros(3,0), 5] is 3x1.
            emptyCols += eC;
            if (!rowsSet)
                rows = keel::max(rows, eR);
            pages = keel::max(pages, eP);
        } else {
            totalCols += eC;
            matchDim(rows, eR, rowsSet);
            matchDim(pages, eP, pagesSet);
        }
    }
    if (!rowsSet)
        totalCols += emptyCols;
    if (totalCols == 0) {
        // All-empty concat returns a PROPER empty (never an unset Value —
        // the old fallthrough left the assignment target unbound).
        return Value::matrix(rows, 0, ValueType::DOUBLE, mr);
    }
    // rows can only still be 0 for an ALL-empty concat with columns
    // (e.g. [zeros(0,1), zeros(0,1)] -> 0x2): MATLAB keeps the 0 height.

    keel::usize outDimsBuf[Dims::kMaxRank] = {0};
    const keel::i32 outNd = collectHigherDims(elems, count, outDimsBuf);
    outDimsBuf[0] = rows;
    outDimsBuf[1] = totalCols;
    pages = 1;
    for (keel::i32 k = 2; k < outNd; ++k)
        pages = checkedMulSize(pages, outDimsBuf[k]);

    ValueType outType = promoteNumericType(elems, count);
    // Integer output is computed in DOUBLE then cast (round+saturate) at the
    // end — the elemAsDouble copy path already reads every operand class.
    const bool intOut = isIntegerType(outType);
    const ValueType workType = intOut ? ValueType::DOUBLE : outType;
    bool anySingle = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && (elems[i].type() == ValueType::SINGLE || elems[i].isSingleComplex()))
            anySingle = true;

    auto result = (outNd > 3)  ? Value::matrixND(outDimsBuf, outNd, workType, mr)
                : (pages > 1) ? Value::matrix3d(rows, totalCols, pages, workType, mr)
                              : Value::matrix(rows, totalCols, workType, mr);
    if (workType == ValueType::COMPLEX && anySingle)
        result.setSingleComplex(true);

    keel::usize colOff = 0;
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);

        if (workType == ValueType::COMPLEX)
            copyBlock(result.complexDataMut(), rows, totalCols,
                      elems[i], eR, eC, eP, 0, colOff, pages, readElemAsComplex);
        else if (workType == ValueType::SINGLE)
            copyBlock(result.singleDataMut(), rows, totalCols,
                      elems[i], eR, eC, eP, 0, colOff, pages, [](const Value &v, keel::usize i) { return keel::as<keel::f32>(v.elemAsDouble(i)); });
        else if (workType == ValueType::LOGICAL)
            copyBlock(result.logicalDataMut(), rows, totalCols,
                      elems[i], eR, eC, eP, 0, colOff, pages, readElemAsLogical);
        else
            copyBlock(result.doubleDataMut(), rows, totalCols,
                      elems[i], eR, eC, eP, 0, colOff, pages, [](const Value &v, keel::usize i) { return v.elemAsDouble(i); });
        colOff += eC;
    }
    return intOut ? castConcatToInteger(result, outType, mr) : result;
}

// ============================================================
// Vertical concatenation: [a; b; c]
// Concatenates along dimension 1 (rows).
// Columns and pages must match across all elements.
// ============================================================
Value Value::vertcat(const Value *elems, keel::usize count, keel::Allocator *mr)
{
    // OBJECT concatenation: [a; b] of same-class objects → an N×1 column.
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isObject())
            return concatObjects(elems, count, /*vertical=*/true, mr);

    // STRUCT concatenation: same field set → struct array (probed R2025b).
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isStruct())
            return concatStructs(elems, count, /*vertical=*/true, mr);

    keel::usize totalRows = 0, emptyRows = 0, cols = 0, pages = 1;
    bool colsSet = false, pagesSet = false;
    bool hasCell = false;

    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isCell())
            hasCell = true;
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);
        if (elems[i].isEmpty()) {
            // MATLAB (probed R2025b): empties contribute 0 rows and
            // participate with MAX width — [zeros(0,1); zeros(0,3)] is a
            // legal 0x3, [[ ]; [ ]] is 0x0. They used to be skipped
            // entirely, so an all-empty concat fell through to an UNSET
            // Value() that never bound its assignment target
            // (bugs/closed/lang/vertcat-all-empty).
            emptyRows += eR;
            if (!colsSet)
                cols = keel::max(cols, eC);
            pages = keel::max(pages, eP);
        } else {
            totalRows += eR;
            matchDim(cols, eC, colsSet);
            matchDim(pages, eP, pagesSet);
        }
    }
    if (!colsSet)
        totalRows += emptyRows;
    if (totalRows == 0) {
        // All-empty concat returns a PROPER empty, never an unset Value.
        if (hasCell)
            return Value::matrix(0, cols, ValueType::CELL, mr);
        return Value::matrix(0, cols, ValueType::DOUBLE, mr);
    }

    // Char vertcat
    bool hasChar = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::CHAR) {
            hasChar = true;
            break;
        }
    if (hasChar) {
        auto result = Value::matrix(totalRows, cols, ValueType::CHAR, mr);
        char *dst = result.charDataMut();
        keel::usize rowOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            if (elems[i].type() == ValueType::CHAR) {
                const char *src = elems[i].charData();
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        dst[c * totalRows + rowOff + r] = src[c * eR + r];
            } else {
                // Double/logical to char conversion
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        dst[c * totalRows + rowOff + r] =
                            keel::as<char>(keel::round_i32(
                                elems[i].elemAsDouble(c * eR + r)));
            }
            rowOff += eR;
        }
        return result;
    }

    // Cell vertcat: combine rows into a 2D cell (column-major)
    if (hasCell) {
        auto result = Value::cell(totalRows, cols, mr);
        keel::usize rowOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR = elems[i].dims().rows();
            keel::usize eC = elems[i].dims().cols();
            for (keel::usize c = 0; c < eC; ++c)
                for (keel::usize r = 0; r < eR; ++r)
                    result.cellAt((c) * totalRows + (rowOff + r)) =
                        elems[i].cellAt(c * eR + r);
            rowOff += eR;
        }
        return result;
    }

    // String-array vertcat: 2-D literal `["a","b"; "c","d"]` lands here.
    // Each row arg is a 1×N (or M×N) string; stack into a (sum-rows)×N
    // string array. Char operands auto-promote to single-element strings.
    // See BUGS.md #8.
    bool hasString = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::STRING) {
            hasString = true;
            break;
        }
    if (hasString) {
        auto result = Value::stringArray(totalRows, cols, mr);
        keel::usize rowOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            if (elems[i].type() == ValueType::STRING) {
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        result.stringElemSet((c) * totalRows + (rowOff + r),
                                              elems[i].stringElem(c * eR + r));
            } else if (elems[i].isChar() || elems[i].isScalar()) {
                // single char / numeric scalar → broadcast 1 string per cell.
                const keel::String s = elems[i].toString();
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        result.stringElemSet((c) * totalRows + (rowOff + r), s);
            } else {
                throw numkit::Error(
                    "String concatenation: row element must be string, char, or scalar");
            }
            rowOff += eR;
        }
        return result;
    }

    keel::usize outDimsBuf[Dims::kMaxRank] = {0};
    const keel::i32 outNd = collectHigherDims(elems, count, outDimsBuf);
    outDimsBuf[0] = totalRows;
    outDimsBuf[1] = cols;
    pages = 1;
    for (keel::i32 k = 2; k < outNd; ++k)
        pages = checkedMulSize(pages, outDimsBuf[k]);

    ValueType outType = promoteNumericType(elems, count);
    // Integer output computed in DOUBLE then cast (round+saturate) — see horzcat.
    const bool intOut = isIntegerType(outType);
    const ValueType workType = intOut ? ValueType::DOUBLE : outType;
    bool anySingle = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && (elems[i].type() == ValueType::SINGLE || elems[i].isSingleComplex()))
            anySingle = true;

    auto result = (outNd > 3)  ? Value::matrixND(outDimsBuf, outNd, workType, mr)
                : (pages > 1) ? Value::matrix3d(totalRows, cols, pages, workType, mr)
                              : Value::matrix(totalRows, cols, workType, mr);
    if (workType == ValueType::COMPLEX && anySingle)
        result.setSingleComplex(true);

    keel::usize rowOff = 0;
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);

        if (workType == ValueType::COMPLEX)
            copyBlock(result.complexDataMut(), totalRows, cols,
                      elems[i], eR, eC, eP, rowOff, 0, pages, readElemAsComplex);
        else if (workType == ValueType::SINGLE)
            copyBlock(result.singleDataMut(), totalRows, cols,
                      elems[i], eR, eC, eP, rowOff, 0, pages, [](const Value &v, keel::usize i) { return keel::as<keel::f32>(v.elemAsDouble(i)); });
        else if (workType == ValueType::LOGICAL)
            copyBlock(result.logicalDataMut(), totalRows, cols,
                      elems[i], eR, eC, eP, rowOff, 0, pages, readElemAsLogical);
        else
            copyBlock(result.doubleDataMut(), totalRows, cols,
                      elems[i], eR, eC, eP, rowOff, 0, pages, [](const Value &v, keel::usize i) { return v.elemAsDouble(i); });
        rowOff += eR;
    }
    return intOut ? castConcatToInteger(result, outType, mr) : result;
}

// ============================================================
// Type-preserving indexing
// ============================================================

// Helper: create a scalar Value of the same type as this array at linear index.
Value Value::elemAt(keel::usize idx, keel::Allocator *mr) const
{
    ValueType t = type();
    switch (t) {
    case ValueType::DOUBLE:
        return Value::scalar(doubleData()[idx], mr);
    case ValueType::COMPLEX: {
        // A complex element whose imaginary part is zero narrows to real (MATLAB
        // isreal(z(k)) per element). Covers VM/TW scalar-index fast paths too.
        Value s = Value::complexScalar(complexData()[idx], mr);
        s.setSingleComplex(isSingleComplex());
        return narrowComplex(keel::move(s), mr);
    }
    case ValueType::LOGICAL:
        return Value::logicalScalar(logicalData()[idx] != 0, mr);
    case ValueType::CHAR: {
        const char ch = charData()[idx];
        return Value::fromString(keel::StringRef(&ch, 1), mr);
    }
    case ValueType::CELL:
        return cellAt(idx);
    case ValueType::OBJECT: {
        // Object-array element → a 1×1 scalar object (value/handle rule).
        keel::usize s = idx;
        return objectGather(&s, Dims(1, 1), mr);
    }
    case ValueType::STRING:
        // String-array element access — return a 1×1 string scalar
        // holding the string at the linear index. See BUGS.md #7.
        return Value::stringScalar(stringElem(idx), mr);
    case ValueType::STRUCT: {
        // s(i) on a struct → a 1×1 struct holding the i-th element's
        // fields. With AoS storage there's no fast-path: even for a
        // size-1 array we copy element[0]'s fields into a new struct so
        // mutation paths (`s(1).x = ...`) operate on a fresh map.
        Value out = Value::structure(mr);
        if (heap_->fieldOrder && out.heap_->fieldOrder)
            *out.heap_->fieldOrder = heap_->fieldOrder->clone(out.heap_->alloc);
        (*out.heap_->structArray)[0] = (*heap_->structArray)[idx].clone(out.heap_->alloc);
        return out;
    }
    // Typed integer / single return a 1×1 array of the same type so the
    // user's type sticks through indexing. Raw memcpy from the source
    // buffer keeps the representation byte-exact.
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
    case ValueType::SINGLE: {
        keel::usize es = elementSize(t);
        Value r = Value::matrix(1, 1, t, mr);
        keel::mem_copy(r.rawDataMut(),
                       static_cast<const char *>(rawData()) + idx * es, es);
        return r;
    }
    default:
        throw numkit::Error(
            keel::format_small<96>("elemAt not supported for type '{}'", mtypeName(t)).c_str());
    }
}

// 1D slice: extract elements at given linear indices.
Value Value::reshape(keel::usize rows, keel::usize cols, keel::Allocator *mr) const
{
    if (checkedMulSize(rows, cols) != numel())
        throw numkit::Error("reshape: number of elements must not change");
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
        if (heap_->fieldOrder && r.heap_->fieldOrder)
            *r.heap_->fieldOrder = heap_->fieldOrder->clone(r.heap_->alloc);
        const auto &src = *heap_->structArray;
        auto &dst = *r.heap_->structArray;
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
    if (isHeap() && heap_->buffer && (!mr || heap_->buffer->allocator() == mr)) {
        if (heap_->buffer->owns()) {
            Value r;
            HeapGuard h(HeapObject::create(mr ? mr : heap_->alloc));
            h->type = type();
            h->dims = {rows, cols};
            h->isSingleComplex = isSingleComplex();
            h->buffer = heap_->buffer;
            h->buffer->addRef();
            r.heap_ = h.release();
            return r;
        }
        if (heap_->buffer->isSlice()) {
            Value r;
            HeapGuard h(HeapObject::create(mr ? mr : heap_->alloc));
            h->type = type();
            h->dims = {rows, cols};
            h->isSingleComplex = isSingleComplex();
            h->buffer = DataBuffer::createSlice(heap_->buffer, 0u, rawBytes(), h->alloc);
            r.heap_ = h.release();
            return r;
        }
    }
    Value r = Value::matrixUninit(rows, cols, type(), mr);  // numel>1 -> heap-backed
    r.setSingleComplex(isSingleComplex());
    if (rawBytes() > 0)
        keel::mem_copy(r.rawDataMut(), rawData(), rawBytes());
    return r;
}

static Value allocMatrixForDimsUninit(const Dims &d, ValueType vt, keel::Allocator *mr)
{
    if (d.ndim() <= 2)
        return Value::matrixUninit(d.rows(), d.cols(), vt, mr);
    if (d.ndim() == 3)
        return Value::matrix3dUninit(d.rows(), d.cols(), d.pages(), vt, mr);
    keel::usize buf[Dims::kMaxRank];
    const keel::i32 nd = d.ndim();
    for (keel::i32 i = 0; i < nd; ++i)
        buf[i] = d.dim(i);
    return Value::matrixNDUninit(buf, nd, vt, mr);
}

Value Value::reshapeDims(const Dims &newDims, keel::Allocator *mr) const
{
    if (newDims.numel() != numel())
        throw numkit::Error("To RESHAPE the number of elements must not change");
    if (newDims.ndim() <= 2)
        return reshape(newDims.rows(), newDims.cols(), mr);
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
    if (isHeap() && heap_->buffer && (!mr || heap_->buffer->allocator() == mr)) {
        if (heap_->buffer->owns()) {
            Value r;
            HeapGuard h(HeapObject::create(mr ? mr : heap_->alloc));
            h->type = type();
            h->dims = newDims;
            h->isSingleComplex = isSingleComplex();
            h->buffer = heap_->buffer;
            h->buffer->addRef();
            r.heap_ = h.release();
            return r;
        }
        if (heap_->buffer->isSlice()) {
            Value r;
            HeapGuard h(HeapObject::create(mr ? mr : heap_->alloc));
            h->type = type();
            h->dims = newDims;
            h->isSingleComplex = isSingleComplex();
            h->buffer = DataBuffer::createSlice(heap_->buffer, 0u, rawBytes(), h->alloc);
            r.heap_ = h.release();
            return r;
        }
    }
    Value r = allocMatrixForDimsUninit(newDims, type(), mr);
    r.setSingleComplex(isSingleComplex());
    if (rawBytes() > 0)
        keel::mem_copy(r.rawDataMut(), rawData(), rawBytes());
    return r;
}

Value Value::makeSliceView(const Dims &sliceDims, keel::usize elemOffset, keel::Allocator *mr) const
{
    const ValueType t = type();
    const keel::usize total = sliceDims.numel();
    if (total == 0) {
        Value empty = allocMatrixForDimsUninit(sliceDims, t, mr);
        empty.setSingleComplex(isSingleComplex());
        return empty;
    }
    if (total == 1 && t != ValueType::CELL)
        return narrowComplex(elemAt(elemOffset, mr), mr);

    const keel::usize es = elementSize(t);
    if (t == ValueType::COMPLEX) {
        const keel::c64 *csrc = complexData() + elemOffset;
        bool hasImag = false;
        for (keel::usize i = 0; i < total; ++i) {
            if (csrc[i].imag() != 0.0) {
                hasImag = true;
                break;
            }
        }
        if (!hasImag) {
            const ValueType rt = isSingleComplex() ? ValueType::SINGLE : ValueType::DOUBLE;
            Value realOut = allocMatrixForDimsUninit(sliceDims, rt, mr);
            if (rt == ValueType::SINGLE) {
                keel::f32 *dst = realOut.singleDataMut();
                for (keel::usize i = 0; i < total; ++i)
                    dst[i] = keel::as<keel::f32>(csrc[i].real());
            } else {
                keel::f64 *dst = realOut.doubleDataMut();
                for (keel::usize i = 0; i < total; ++i)
                    dst[i] = csrc[i].real();
            }
            return realOut;
        }
    }

    const keel::usize byteOffset = elemOffset * es;
    const keel::usize sliceBytes = total * es;
    if (total >= 32u && isHeap() && heap_->buffer
        && (heap_->buffer->owns() || heap_->buffer->isSlice())) {
        Value v;
        HeapGuard h(HeapObject::create(mr ? mr : heap_->alloc));
        h->type = t;
        h->dims = sliceDims;
        h->isSingleComplex = isSingleComplex();
        h->buffer = DataBuffer::createSlice(heap_->buffer, byteOffset, sliceBytes, h->alloc);
        v.heap_ = h.release();
        return v;
    }

    Value copyOut = allocMatrixForDimsUninit(sliceDims, t, mr);
    copyOut.setSingleComplex(isSingleComplex());
    keel::mem_copy(copyOut.rawDataMut(), static_cast<const char *>(rawData()) + byteOffset, sliceBytes);
    return copyOut;
}

// MATLAB narrows a complex result with an all-zero imaginary part back to a real
// double (declared in value.hpp). No-op unless COMPLEX with every imaginary
// component exactly zero (a NaN imaginary part keeps it complex).
Value narrowComplex(Value v, keel::Allocator *mr)
{
    if (v.type() != ValueType::COMPLEX) return v;
    const keel::c64 *d = v.complexData();
    const keel::usize n = v.numel();
    for (keel::usize i = 0; i < n; ++i)
        if (d[i].imag() != 0.0) return v;          // genuinely complex (NaN imag too)
    const Dims &dm = v.dims();
    const keel::i32 nd = dm.ndim();
    keel::usize dimsBuf[Dims::kMaxRank];
    for (keel::i32 i = 0; i < nd; ++i) dimsBuf[i] = dm.dim(i);
    if (v.isSingleComplex()) {
        Value r = Value::matrixNDUninit(dimsBuf, nd, ValueType::SINGLE, mr);
        keel::f32 *o = r.singleDataMut();
        for (keel::usize i = 0; i < n; ++i) o[i] = keel::as<keel::f32>(d[i].real());
        return r;
    }
    Value r = Value::matrixNDUninit(dimsBuf, nd, ValueType::DOUBLE, mr);
    keel::f64 *o = r.doubleDataMut();
    for (keel::usize i = 0; i < n; ++i) o[i] = d[i].real();
    return r;
}

// Shape rule: column vector source → column result; otherwise → row result.
// CELL: always returns sub-cell (even for count==1), matching MATLAB c(i) semantics.
Value Value::indexGet(const keel::usize *indices, keel::usize count, keel::Allocator *mr) const
{
    // For non-CELL scalar result, return a scalar value (narrow a complex
    // element whose imaginary part is zero — MATLAB: isreal(z(k)) per element).
    if (count == 1 && type() != ValueType::CELL)
        return narrowComplex(elemAt(indices[0], mr), mr);

    // Shape: column vector source → column result
    bool colResult = (dims().cols() == 1 && dims().rows() > 1);
    keel::usize rr = colResult ? count : 1;
    keel::usize cc = colResult ? 1 : count;

    ValueType t = type();
    switch (t) {
    case ValueType::DOUBLE: {
        auto result = Value::matrixUninit(rr, cc, ValueType::DOUBLE, mr);
        keel::f64 *dst = result.doubleDataMut();
        const keel::f64 *src = doubleData();
        for (keel::usize i = 0; i < count; ++i)
            dst[i] = src[indices[i]];
        return result;
    }
    case ValueType::COMPLEX: {
        auto result = Value::complexMatrixUninit(rr, cc, mr);
        result.setSingleComplex(isSingleComplex());
        keel::c64 *dst = result.complexDataMut();
        const keel::c64 *src = complexData();
        for (keel::usize i = 0; i < count; ++i)
            dst[i] = src[indices[i]];
        return narrowComplex(keel::move(result), mr);   // all-real slice -> real
    }
    case ValueType::LOGICAL: {
        auto result = Value::matrixUninit(rr, cc, ValueType::LOGICAL, mr);
        keel::u8 *dst = result.logicalDataMut();
        const keel::u8 *src = logicalData();
        for (keel::usize i = 0; i < count; ++i)
            dst[i] = src[indices[i]];
        return result;
    }
    case ValueType::CHAR: {
        auto result = Value::matrixUninit(1, count, ValueType::CHAR, mr);
        if (count > 0) {
            char *dst = result.charDataMut();
            const char *src = charData();
            for (keel::usize i = 0; i < count; ++i)
                dst[i] = src[indices[i]];
        }
        return result;
    }
    case ValueType::CELL: {
        auto result = Value::cell(rr, cc, mr);
        for (keel::usize i = 0; i < count; ++i)
            result.cellAt(i) = cellAt(indices[i]);
        return result;
    }
    case ValueType::OBJECT:
        // Object-array slice: gather selected states into the result shape.
        return objectGather(indices, Dims(rr, cc), mr);
    case ValueType::STRING: {
        // String-array slice: copy strings at the requested indices
        // into a fresh string array of the result shape. See BUGS.md #7.
        auto result = Value::stringArray(rr, cc, mr);
        for (keel::usize i = 0; i < count; ++i)
            result.stringElemSet(i, stringElem(indices[i]));
        return result;
    }
    case ValueType::STRUCT: {
        auto result = Value::structArray(rr, cc, mr);
        if (result.heap_->fieldOrder) {
            if (heap_->fieldOrder && !heap_->fieldOrder->empty()) {
                *result.heap_->fieldOrder = heap_->fieldOrder->clone(result.heap_->alloc);
            } else {
                auto fnms = fieldNamesInOrder();
                *result.heap_->fieldOrder = fnms.clone(result.heap_->alloc);
            }
        }
        for (keel::usize i = 0; i < count; ++i) {
            const auto &src = (*heap_->structArray)[indices[i]];
            (*result.heap_->structArray)[i] = src.clone(result.heap_->alloc);
        }
        return result;
    }
    // Typed integer / single: raw memcpy per element, same target type.
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
    case ValueType::SINGLE: {
        keel::usize es = elementSize(t);
        auto result = Value::matrix(rr, cc, t, mr);
        const char *src = static_cast<const char *>(rawData());
        char *dst = static_cast<char *>(result.rawDataMut());
        for (keel::usize i = 0; i < count; ++i)
            keel::mem_copy(dst + i * es, src + indices[i] * es, es);
        return result;
    }
    default:
        throw numkit::Error(
            keel::format_small<96>("indexGet not supported for type '{}'", mtypeName(t)).c_str());
    }
}

static inline keel::usize subIdx(const keel::usize *idx, keel::usize k) noexcept
{
    return idx ? idx[k] : k;
}

// Direct 1D/N-D gather with DOUBLE index array: avoids temporary Array<usize>,
// avoids redundant mem_zero, and allocates the final MATLAB shape directly.
Value Value::indexGetByDouble(const Value &idx, keel::Allocator *mr) const
{
    const keel::usize count = idx.numel();
    const bool mvIsNonScalarVec = !dims().is3D() && dims().ndim() == 2
        && ((dims().rows() == 1 && dims().cols() > 1)
            || (dims().cols() == 1 && dims().rows() > 1));
    const bool ixIsVec = !idx.dims().is3D() && idx.dims().ndim() == 2
        && (idx.dims().rows() == 1 || idx.dims().cols() == 1);

    auto allocOut = [&](ValueType vt) -> Value {
        if (!mvIsNonScalarVec || !ixIsVec)
            return allocMatrixForDimsUninit(idx.dims(), vt, mr);
        const bool colResult = (dims().cols() == 1 && dims().rows() > 1);
        return Value::matrixUninit(colResult ? count : 1u, colResult ? 1u : count, vt, mr);
    };

    const keel::f64 *ixd    = idx.doubleData();
    const keel::usize limit = numel();
    const keel::f64 limit_d = keel::as<keel::f64>(limit);
    auto checkSlow = [limit](keel::f64 v) -> keel::usize {
        keel::usize ii = Value::checkedScalarIndex(v);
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

    if (type() == ValueType::DOUBLE) {
        Value result = allocOut(ValueType::DOUBLE);
        const keel::f64 *src = doubleData();
        keel::f64 *dst       = result.doubleDataMut();
        gatherRealSpan(dst, src, 0u, count);
        return result;
    }
    if (type() == ValueType::SINGLE) {
        Value result = allocOut(ValueType::SINGLE);
        const keel::f32 *src = singleData();
        keel::f32 *dst       = result.singleDataMut();
        gatherRealSpan(dst, src, 0u, count);
        return result;
    }
    if (type() == ValueType::LOGICAL) {
        Value result = allocOut(ValueType::LOGICAL);
        const keel::u8 *src = logicalData();
        keel::u8 *dst       = result.logicalDataMut();
        gatherRealSpan(dst, src, 0u, count);
        return result;
    }

    Value result = allocOut(ValueType::COMPLEX);
    result.setSingleComplex(isSingleComplex());
    const keel::c64 *src = complexData();
    keel::c64 *dst       = result.complexDataMut();
    bool anyImag = false;
    keel::usize i = 0u;
    for (; i + 4u <= count; i += 4u) {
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
                const keel::c64 c0 = src[k0 - 1u];
                const keel::c64 c1 = src[k1 - 1u];
                const keel::c64 c2 = src[k2 - 1u];
                const keel::c64 c3 = src[k3 - 1u];
                if (c0.imag() != 0.0 || c1.imag() != 0.0 || c2.imag() != 0.0 || c3.imag() != 0.0)
                    anyImag = true;
                dst[i + 0u] = c0;
                dst[i + 1u] = c1;
                dst[i + 2u] = c2;
                dst[i + 3u] = c3;
                continue;
            }
        }
        const keel::c64 c0 = src[checkSlow(v0)];
        const keel::c64 c1 = src[checkSlow(v1)];
        const keel::c64 c2 = src[checkSlow(v2)];
        const keel::c64 c3 = src[checkSlow(v3)];
        if (c0.imag() != 0.0 || c1.imag() != 0.0 || c2.imag() != 0.0 || c3.imag() != 0.0)
            anyImag = true;
        dst[i + 0u] = c0;
        dst[i + 1u] = c1;
        dst[i + 2u] = c2;
        dst[i + 3u] = c3;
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
        const keel::c64 cval = src[pos];
        if (cval.imag() != 0.0) anyImag = true;
        dst[i] = cval;
    }
    if (anyImag) return result;
    if (isSingleComplex()) {
        Value realRes = allocOut(ValueType::SINGLE);
        keel::f32 *o = realRes.singleDataMut();
        for (keel::usize k = 0u; k < count; ++k) o[k] = keel::as<keel::f32>(dst[k].real());
        return realRes;
    }
    Value realRes = allocOut(ValueType::DOUBLE);
    keel::f64 *o = realRes.doubleDataMut();
    for (keel::usize k = 0u; k < count; ++k) o[k] = dst[k].real();
    return realRes;
}

// 2D slice: extract sub-matrix at given row/col indices (nullptr = full 0..n-1).
Value Value::indexGet2D(const keel::usize *rowIdx, keel::usize nrows,
                          const keel::usize *colIdx, keel::usize ncols,
                          keel::Allocator *mr) const
{
    // Scalar shortcut for non-CELL types
    if (nrows == 1 && ncols == 1 && type() != ValueType::CELL) {
        keel::usize idx = dims().sub2ind(subIdx(rowIdx, 0), subIdx(colIdx, 0));
        return narrowComplex(elemAt(idx, mr), mr);
    }

    ValueType t = type();

    if (t == ValueType::CELL) {
        auto &d = dims();
        auto result = Value::cell(nrows, ncols, mr);
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                result.cellAt(c * nrows + r) = cellAt(d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c)));
        return result;
    }
    if (t == ValueType::STRING) {
        // String 2-D slice: copy strings element-by-element. STRING
        // elements live in cellData, not a contiguous byte buffer, so the
        // memcpy fast path doesn't apply. See BUGS.md #7.
        auto &d = dims();
        auto result = Value::stringArray(nrows, ncols, mr);
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                result.stringElemSet(c * nrows + r,
                                      stringElem(d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c))));
        return result;
    }
    if (t == ValueType::STRUCT) {
        auto &d = dims();
        auto result = Value::structArray(nrows, ncols, mr);
        if (result.heap_->fieldOrder) {
            if (heap_->fieldOrder && !heap_->fieldOrder->empty()) {
                *result.heap_->fieldOrder = heap_->fieldOrder->clone(result.heap_->alloc);
            } else {
                auto fnms = fieldNamesInOrder();
                *result.heap_->fieldOrder = fnms.clone(result.heap_->alloc);
            }
        }
        for (keel::usize c = 0; c < ncols; ++c) {
            for (keel::usize r = 0; r < nrows; ++r) {
                const auto &src = (*heap_->structArray)[d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c))];
                (*result.heap_->structArray)[c * nrows + r] = src.clone(result.heap_->alloc);
            }
        }
        return result;
    }
    if (t == ValueType::OBJECT) {
        auto &d = dims();
        keel::SmallArray<keel::usize, 32> src(nrows * ncols, mr ? mr : keel::default_allocator());
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                src[c * nrows + r] = d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c));
        return objectGather(src.data(), Dims(nrows, ncols), mr);
    }

    keel::usize es = elementSize(t);
    if (es == 0)
        throw numkit::Error(
            keel::format_small<96>("indexGet2D not supported for type '{}'", mtypeName(t)).c_str());

    auto &d = dims();
    const keel::usize srcRows = d.rows();
    if (nrows == 0 || ncols == 0) {
        auto empty = Value::matrixUninit(nrows, ncols, t, mr);
        empty.setSingleComplex(isSingleComplex());
        return empty;
    }

    // Zero-copy COW slice view when selecting contiguous full-height columns `A(:, c0:c1)`!
    if (rowIdx == nullptr && nrows == srcRows && isContiguousSubscript(colIdx, ncols)) {
        const keel::usize c0 = colIdx ? colIdx[0] : 0u;
        return makeSliceView(Dims(nrows, ncols), c0 * srcRows, mr);
    }

    auto result = Value::matrixUninit(nrows, ncols, t, mr);
    result.setSingleComplex(isSingleComplex());

    const char *src = static_cast<const char *>(rawData());
    char *dst = static_cast<char *>(result.rawDataMut());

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
        return narrowComplex(keel::move(result), mr);
    }

    // Contiguous row-range fast path (e.g. A(r1:r2, :) or A(r1:r2, c1:c2)) for any POD type
    if (t != ValueType::COMPLEX && isContiguousSubscript(rowIdx, nrows) && nrows > 1) {
        const keel::usize r0 = rowIdx ? rowIdx[0] : 0;
        const keel::usize colBytes = nrows * es;
        const keel::usize srcStrideBytes = srcRows * es;
        const char *srcRowBase = src + r0 * es;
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
        return result;
    }

    // Typed double fast path (avoids per-element memcpy call overhead)
    if (t == ValueType::DOUBLE) {
        const keel::f64 *s = doubleData();
        keel::f64 *out = result.doubleDataMut();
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
        return result;
    }
    if (t == ValueType::COMPLEX) {
        const keel::c64 *s = complexData();
        keel::c64 *out = result.complexDataMut();
        bool anyImag = false;
        for (keel::usize c = 0; c < ncols; ++c) {
            const keel::c64 *sc = s + subIdx(colIdx, c) * srcRows;
            keel::c64 *dc = out + c * nrows;
            for (keel::usize r = 0; r < nrows; ++r) {
                keel::c64 v = sc[subIdx(rowIdx, r)];
                dc[r] = v;
                if (v.imag() != 0.0)
                    anyImag = true;
            }
        }
        return anyImag ? result : narrowComplex(keel::move(result), mr);
    }

    for (keel::usize c = 0; c < ncols; ++c) {
        const keel::usize sc = subIdx(colIdx, c);
        for (keel::usize r = 0; r < nrows; ++r)
            keel::mem_copy(dst + (c * nrows + r) * es,
                           src + d.sub2ind(subIdx(rowIdx, r), sc) * es, es);
    }
    return narrowComplex(keel::move(result), mr);   // all-real complex slice -> real
}

// 3D slice: extract sub-array at given row/col/page indices (nullptr = full 0..n-1).
Value Value::indexGet3D(const keel::usize *rowIdx, keel::usize nrows,
                          const keel::usize *colIdx, keel::usize ncols,
                          const keel::usize *pageIdx, keel::usize npages,
                          keel::Allocator *mr) const
{
    // Scalar shortcut for non-CELL types
    if (nrows == 1 && ncols == 1 && npages == 1 && type() != ValueType::CELL) {
        keel::usize idx = dims().sub2ind(subIdx(rowIdx, 0), subIdx(colIdx, 0), subIdx(pageIdx, 0));
        return narrowComplex(elemAt(idx, mr), mr);
    }

    ValueType t = type();

    // MATLAB convention: trailing singleton dims are stripped from a
    // slice (`A(:,:,k)` is 2-D, not [m,n,1]). Middle singletons stay
    // (`A(:,k,:)` is [m,1,p]). Arrays are always ≥ 2-D, so we never
    // strip below 2.
    const bool squeezePage = (npages == 1);

    if (t == ValueType::CELL) {
        auto &d = dims();
        auto result = squeezePage ? Value::cell(nrows, ncols, mr)
                                  : Value::cell3D(nrows, ncols, npages, mr);
        Dims rd(nrows, ncols, npages);
        for (keel::usize p = 0; p < npages; ++p)
            for (keel::usize c = 0; c < ncols; ++c)
                for (keel::usize r = 0; r < nrows; ++r)
                    result.cellAt(rd.sub2ind(r, c, p)) =
                        cellAt(d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c), subIdx(pageIdx, p)));
        return result;
    }
    if (t == ValueType::OBJECT) {
        auto &d = dims();
        Dims rd(nrows, ncols, npages);
        keel::SmallArray<keel::usize, 32> src(nrows * ncols * npages, mr ? mr : keel::default_allocator());
        for (keel::usize p = 0; p < npages; ++p)
            for (keel::usize c = 0; c < ncols; ++c)
                for (keel::usize r = 0; r < nrows; ++r)
                    src[rd.sub2ind(r, c, p)] =
                        d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c), subIdx(pageIdx, p));
        Dims resD = squeezePage ? Dims(nrows, ncols) : Dims(nrows, ncols, npages);
        return objectGather(src.data(), resD, mr);
    }

    keel::usize es = elementSize(t);
    if (es == 0)
        throw numkit::Error(
            keel::format_small<96>("indexGet3D not supported for type '{}'", mtypeName(t)).c_str());

    auto &d = dims();
    if (nrows == 0 || ncols == 0 || npages == 0) {
        auto empty = squeezePage ? Value::matrixUninit(nrows, ncols, t, mr)
                                 : Value::matrix3dUninit(nrows, ncols, npages, t, mr);
        empty.setSingleComplex(isSingleComplex());
        return empty;
    }

    // Zero-copy COW slice views for contiguous 3-D sub-slabs:
    //  * `A(:, :, p0:p1)` / `A(:, :, p)` (contiguous full pages)
    //  * `A(:, c0:c1, p)` / `A(:, tx, rx)` (contiguous columns within one page!)
    if (rowIdx == nullptr && nrows == d.rows() && isContiguousSubscript(colIdx, ncols)) {
        const keel::usize c0 = colIdx ? colIdx[0] : 0u;
        if (c0 == 0u && ncols == d.cols() && isContiguousSubscript(pageIdx, npages)) {
            const keel::usize p0 = pageIdx ? pageIdx[0] : 0u;
            const Dims sd = squeezePage ? Dims(nrows, ncols) : Dims(nrows, ncols, npages);
            return makeSliceView(sd, d.sub2ind(0u, 0u, p0), mr);
        }
        if (npages == 1u) {
            const keel::usize p0 = pageIdx ? pageIdx[0] : 0u;
            return makeSliceView(Dims(nrows, ncols), d.sub2ind(0u, c0, p0), mr);
        }
    }

    auto result = squeezePage ? Value::matrixUninit(nrows, ncols, t, mr)
                              : Value::matrix3dUninit(nrows, ncols, npages, t, mr);
    result.setSingleComplex(isSingleComplex());

    const char *src = static_cast<const char *>(rawData());
    char *dst = static_cast<char *>(result.rawDataMut());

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
                const char *srcStart = src + d.sub2ind(0, 0, p0) * es;
                if (totalBytes >= (keel::usize{1} << 20)) {
                    keel::parallel_for(totalBytes, keel::usize{1} << 19,
                                       [dst, srcStart](keel::usize s, keel::usize e) noexcept {
                                           keel::mem_copy(dst + s, srcStart + s, e - s);
                                       });
                } else {
                    keel::mem_copy(dst, srcStart, totalBytes);
                }
                return narrowComplex(keel::move(result), mr);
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
                return narrowComplex(keel::move(result), mr);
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
        return narrowComplex(keel::move(result), mr);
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
    return narrowComplex(keel::move(result), mr);   // all-real complex slice -> real
}

// ND slice: extract sub-tensor at given per-dim indices.
Value Value::indexGetND(const keel::usize *const *perDimIdx,
                          const keel::usize *perDimCount,
                          keel::i32 nd,
                          keel::Allocator *mr) const
{
    if (nd <= 0) return Value();
    if (nd == 1) return indexGet(perDimIdx[0], perDimCount[0], mr);
    if (nd == 2)
        return indexGet2D(perDimIdx[0], perDimCount[0],
                          perDimIdx[1], perDimCount[1], mr);
    if (nd == 3)
        return indexGet3D(perDimIdx[0], perDimCount[0],
                          perDimIdx[1], perDimCount[1],
                          perDimIdx[2], perDimCount[2], mr);

    ValueType t = type();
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
            return objectGather(nullptr, Dims(perDimCount, outNd), mr);
        Value empty = isCell ? Value::cellND(perDimCount, outNd, mr)
                             : Value::matrixNDUninit(perDimCount, outNd, t, mr);
        empty.setSingleComplex(isSingleComplex());
        return empty;
    }

    // Source strides (column-major) for the existing tensor's actual rank.
    auto &srcDims = dims();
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
        (void)coalesceLeadingColons(srcDims, perDimIdx, perDimCount, nd, startAx);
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
                return makeSliceView(Dims(perDimCount, outNd), elemOff, mr);
            }
        }
    }

    Value result;
    if (!isObj) {
        result = isCell ? Value::cellND(perDimCount, outNd, mr)
                        : Value::matrixNDUninit(perDimCount, outNd, t, mr);
        result.setSingleComplex(isSingleComplex());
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
        return objectGather(src.data(), Dims(perDimCount, outNd), mr);
    }
    if (isCell) {
        do {
            keel::usize srcOff = 0;
            for (keel::i32 i = 0; i < loopN; ++i)
                srcOff += subIdx(perDimIdx[i], coords[i]) * srcStrides[i];
            result.cellAt(outIdx) = cellAt(srcOff);
            ++outIdx;
        } while (incrementCoords(coords, outIter));
    } else {
        const char *src = static_cast<const char *>(rawData());
        char *dst = static_cast<char *>(result.rawDataMut());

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
                                       const char *srcCol = src + baseOff * es;
                                       for (keel::usize r = 0; r < n0; ++r) {
                                           keel::mem_copy(dst + outIdx * es, srcCol + idx0[r] * es, es);
                                           ++outIdx;
                                       }
                                   });
        }
    }

    return narrowComplex(keel::move(result), mr);   // all-real complex slice -> real
}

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

void gatherMaskedBytes(const char *src, const keel::u8 *mask, char *dst,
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
Value Value::logicalIndex(const keel::u8 *mask, keel::usize maskLen, keel::Allocator *mr) const
{
    // Check for true values beyond array bounds
    for (keel::usize i = numel(); i < maskLen; ++i)
        if (mask[i])
            throw numkit::Error("Index exceeds the number of array elements");
    const keel::usize n = keel::min(maskLen, numel());

    const ValueType t = type();
    const bool isPod = (t == ValueType::DOUBLE || t == ValueType::COMPLEX ||
                        t == ValueType::LOGICAL || t == ValueType::CHAR ||
                        t == ValueType::SINGLE || isIntegerType(t));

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

        const bool rowResult = (!dims().is3D() && dims().ndim() <= 2
                                && dims().rows() == 1 && dims().cols() != 1);
        const keel::usize rr = rowResult ? 1 : selected;
        const keel::usize cc = rowResult ? selected : 1;

        Value result = (t == ValueType::COMPLEX)
                           ? Value::complexMatrixUninit(rr, cc, mr)
                           : Value::matrixUninit(rr, cc, t, mr);
        if (t == ValueType::COMPLEX)
            result.setSingleComplex(isSingleComplex());
        if (selected == 0)
            return result;

        const keel::usize es = elementSize(t);
        const char *src = static_cast<const char *>(rawData());
        char *dst       = static_cast<char *>(result.rawDataMut());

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
    bool rowResult = (!dims().is3D() && dims().ndim() <= 2
                      && dims().rows() == 1 && dims().cols() != 1);
    keel::usize rr = rowResult ? 1 : selected;
    keel::usize cc = rowResult ? selected : 1;

    switch (t) {
    case ValueType::DOUBLE: {
        auto result = Value::matrixUninit(rr, cc, ValueType::DOUBLE, mr);
        if (selected > 0)
            gatherMaskedRange(doubleData(), mask, result.doubleDataMut(), 0, n);
        return result;
    }
    case ValueType::COMPLEX: {
        auto result = Value::complexMatrixUninit(rr, cc, mr);
        result.setSingleComplex(isSingleComplex());
        if (selected > 0)
            gatherMaskedRange(complexData(), mask, result.complexDataMut(), 0, n);
        return result;
    }
    case ValueType::LOGICAL: {
        auto result = Value::matrixUninit(rr, cc, ValueType::LOGICAL, mr);
        if (selected > 0)
            gatherMaskedRange(logicalData(), mask, result.logicalDataMut(), 0, n);
        return result;
    }
    case ValueType::CHAR: {
        auto result = Value::matrixUninit(rr, cc, ValueType::CHAR, mr);
        if (selected > 0)
            gatherMaskedRange(charData(), mask, result.charDataMut(), 0, n);
        return result;
    }
    case ValueType::CELL: {
        auto result = Value::cell(rr, cc, mr);
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i])
                result.cellAt(k++) = cellAt(i);
        return result;
    }
    case ValueType::STRING: {
        auto result = Value::stringArray(rr, cc, mr);
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i])
                result.stringElemSet(k++, stringElem(i));
        return result;
    }
    case ValueType::STRUCT: {
        auto result = Value::structArray(rr, cc, mr);
        if (result.heap_->fieldOrder) {
            if (heap_->fieldOrder && !heap_->fieldOrder->empty()) {
                *result.heap_->fieldOrder = heap_->fieldOrder->clone(result.heap_->alloc);
            } else {
                auto fnms = fieldNamesInOrder();
                *result.heap_->fieldOrder = fnms.clone(result.heap_->alloc);
            }
        }
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i) {
            if (mask[i]) {
                const auto &src = (*heap_->structArray)[i];
                (*result.heap_->structArray)[k++] = src.clone(result.heap_->alloc);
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
        return objectGather(sel.data(), Dims(rr, cc), mr);
    }
    // Typed integer / single: raw memcpy per selected element.
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
    case ValueType::SINGLE: {
        keel::usize es = elementSize(t);
        auto result = Value::matrixUninit(rr, cc, t, mr);
        if (selected > 0)
            gatherMaskedBytes(static_cast<const char *>(rawData()), mask,
                              static_cast<char *>(result.rawDataMut()), 0, n, es);
        return result;
    }
    default:
        throw numkit::Error(
            keel::format_small<96>("logicalIndex not supported for type '{}'", mtypeName(t)).c_str());
    }
}

// ============================================================
// Index resolution — convert Value index to keel::Array<keel::usize> (0-based)
// ============================================================

keel::usize Value::checkedScalarIndex(keel::f64 v)
{
    keel::usize out0 = 0;
    if (!tryIndex0(v, out0))
        throw numkit::Error(
            "Array indices must be positive integers or logical values.");
    return out0;
}

keel::Array<keel::usize> Value::resolveIndices(const Value &idx, keel::usize dimSize,
                                               keel::Allocator *alloc)
{
    keel::Array<keel::usize> out(alloc);
    if (idx.isChar() && idx.numel() == 1 && idx.charData()[0] == ':') {
        out.resize(dimSize);
        for (keel::usize i = 0; i < dimSize; ++i)
            out[i] = i;
    } else if (idx.isLogical()) {
        const keel::u8 *m = idx.logicalData();
        for (keel::usize i = dimSize; i < idx.numel(); ++i)
            if (m[i])
                throw numkit::Error("Index exceeds the number of array elements");
        keel::usize n = keel::min(idx.numel(), dimSize);
        for (keel::usize i = 0; i < n; ++i)
            if (m[i])
                out.push_back(i);
    } else if (idx.isDoubleScalar()) {
        keel::usize ii = Value::checkedScalarIndex(idx.toScalar());
        if (ii >= dimSize)
            throw numkit::Error("Index exceeds array dimensions");
        out.push_back(ii);
    } else if (idx.type() == ValueType::DOUBLE) {
        const keel::usize n = idx.numel();
        const keel::f64 *ixd = idx.doubleData();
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
            keel::usize ii = Value::checkedScalarIndex(v);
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
            keel::usize ii = Value::checkedScalarIndex(idx.elemAsDouble(i));
            if (ii >= dimSize)
                throw numkit::Error("Index exceeds array dimensions");
            out.push_back(ii);
        }
    }
    return out;
}

keel::Array<keel::usize> Value::resolveIndicesUnchecked(const Value &idx,
                                                        keel::Allocator *alloc)
{
    keel::Array<keel::usize> out(alloc);
    if (idx.isChar() && idx.numel() == 1 && idx.charData()[0] == ':') {
        // Colon in unchecked context — caller must handle this separately
        return out;
    }
    if (idx.isLogical()) {
        const keel::u8 *m = idx.logicalData();
        for (keel::usize i = 0; i < idx.numel(); ++i)
            if (m[i])
                out.push_back(i);
    } else if (idx.isDoubleScalar() || idx.isLogicalScalar()) {
        out.push_back(Value::checkedScalarIndex(idx.toScalar()));
    } else if (idx.type() == ValueType::DOUBLE) {
        const keel::usize n = idx.numel();
        const keel::f64 *ixd = idx.doubleData();
        out.resize(n);
        keel::usize *dst = out.data();
        for (keel::usize i = 0; i < n; ++i) {
            keel::usize u0 = 0;
            if (tryIndex0(ixd[i], u0)) [[likely]] {
                dst[i] = u0;
            } else {
                dst[i] = Value::checkedScalarIndex(ixd[i]);
            }
        }
    } else {
        // See resolveIndices: integer/single/char index arrays read via the
        // generic elemAsDouble, not the DOUBLE-only doubleData().
        out.reserve(idx.numel());
        for (keel::usize i = 0; i < idx.numel(); ++i)
            out.push_back(Value::checkedScalarIndex(idx.elemAsDouble(i)));
    }
    return out;
}

// ============================================================
// Type-preserving indexed assignment
// ============================================================

// Helper: write one element from val into dst array at linear index.
// Converts val to the destination type. COW detach handled by *DataMut().
static void writeElem(Value &dst, keel::usize idx, const Value &val, keel::usize valIdx)
{
    ValueType t = dst.type();
    switch (t) {
    case ValueType::DOUBLE:
        dst.doubleDataMut()[idx] = val.elemAsDouble(valIdx);
        break;
    case ValueType::COMPLEX:
        dst.complexDataMut()[idx] = readElemAsComplex(val, valIdx);
        break;
    case ValueType::LOGICAL: {
        if (val.type() == ValueType::COMPLEX) // the reference engine errors; don't drop imag silently
            throw numkit::Error("keel::c64 values cannot be converted to logicals.");
        keel::f64 dv = val.elemAsDouble(valIdx);
        if (dst.isLogicalScalar() && idx == 0)
            dst.setLogicalFast(dv != 0.0);
        else
            dst.logicalDataMut()[idx] = keel::as<keel::u8>(dv != 0.0);
        break;
    }
    case ValueType::CHAR:
        dst.charDataMut()[idx] = doubleToCharSafe(val.elemAsDouble(valIdx));
        break;
    case ValueType::CELL:
        dst.cellAt(idx) = val.cellAt(valIdx);
        break;
    case ValueType::STRING:
        if (val.isString())      dst.stringElemSet(idx, val.stringElemRef(valIdx));
        else if (val.isChar())   dst.stringElemSet(idx, val.toString());
        else                     dst.stringElemSet(idx, val.toString());
        break;
    case ValueType::INT8:   dst.int8DataMut()[idx]   = roundSaturateInt<keel::i8  >(val.elemAsDouble(valIdx)); break;
    case ValueType::INT16:  dst.int16DataMut()[idx]  = roundSaturateInt<keel::i16 >(val.elemAsDouble(valIdx)); break;
    case ValueType::INT32:  dst.int32DataMut()[idx]  = roundSaturateInt<keel::i32 >(val.elemAsDouble(valIdx)); break;
    case ValueType::INT64:  dst.int64DataMut()[idx]  = roundSaturateInt<keel::i64 >(val.elemAsDouble(valIdx)); break;
    case ValueType::UINT8:  dst.uint8DataMut()[idx]  = roundSaturateInt<keel::u8 >(val.elemAsDouble(valIdx)); break;
    case ValueType::UINT16: dst.uint16DataMut()[idx] = roundSaturateInt<keel::u16>(val.elemAsDouble(valIdx)); break;
    case ValueType::UINT32: dst.uint32DataMut()[idx] = roundSaturateInt<keel::u32>(val.elemAsDouble(valIdx)); break;
    case ValueType::UINT64: dst.uint64DataMut()[idx] = roundSaturateInt<keel::u64>(val.elemAsDouble(valIdx)); break;
    case ValueType::SINGLE: dst.singleDataMut()[idx] = keel::as<keel::f32>(val.elemAsDouble(valIdx)); break;
    default:
        throw numkit::Error(
            keel::format_small<96>("Indexed assignment not supported for type '{}'",
                                   mtypeName(t)).c_str());
    }
}

// Write a scalar val (broadcast) into dst at linear index.
static void writeScalar(Value &dst, keel::usize idx, const Value &val)
{
    ValueType t = dst.type();
    switch (t) {
    case ValueType::DOUBLE:
        dst.doubleDataMut()[idx] = val.toScalar();
        break;
    case ValueType::COMPLEX:
        dst.complexDataMut()[idx] = val.toComplex();
        break;
    case ValueType::LOGICAL:
        if (val.type() == ValueType::COMPLEX) // the reference engine errors; don't drop imag silently
            throw numkit::Error("keel::c64 values cannot be converted to logicals.");
        if (dst.isLogicalScalar() && idx == 0)
            dst.setLogicalFast(val.toScalar() != 0.0);
        else
            dst.logicalDataMut()[idx] = keel::as<keel::u8>(val.toScalar() != 0.0);
        break;
    case ValueType::CHAR:
        dst.charDataMut()[idx] = doubleToCharSafe(val.toScalar());
        break;
    case ValueType::CELL:
        dst.cellAt(idx) = val.isCell() ? val.cellAt(0) : val;
        break;
    case ValueType::STRING:
        if (val.isString())     dst.stringElemSet(idx, val.stringElemRef(0));
        else if (val.isChar())  dst.stringElemSet(idx, val.toString());
        else                    dst.stringElemSet(idx, val.toString());
        break;
    case ValueType::INT8:   dst.int8DataMut()[idx]   = roundSaturateInt<keel::i8  >(val.toScalar()); break;
    case ValueType::INT16:  dst.int16DataMut()[idx]  = roundSaturateInt<keel::i16 >(val.toScalar()); break;
    case ValueType::INT32:  dst.int32DataMut()[idx]  = roundSaturateInt<keel::i32 >(val.toScalar()); break;
    case ValueType::INT64:  dst.int64DataMut()[idx]  = roundSaturateInt<keel::i64 >(val.toScalar()); break;
    case ValueType::UINT8:  dst.uint8DataMut()[idx]  = roundSaturateInt<keel::u8 >(val.toScalar()); break;
    case ValueType::UINT16: dst.uint16DataMut()[idx] = roundSaturateInt<keel::u16>(val.toScalar()); break;
    case ValueType::UINT32: dst.uint32DataMut()[idx] = roundSaturateInt<keel::u32>(val.toScalar()); break;
    case ValueType::UINT64: dst.uint64DataMut()[idx] = roundSaturateInt<keel::u64>(val.toScalar()); break;
    case ValueType::SINGLE: dst.singleDataMut()[idx] = keel::as<keel::f32>(val.toScalar()); break;
    default:
        throw numkit::Error(
            keel::format_small<96>("Indexed assignment not supported for type '{}'",
                                   mtypeName(t)).c_str());
    }
}

namespace {

constexpr keel::u64 repeatMaskByte8(keel::u8 b) noexcept
{
    keel::u64 v = 0;
    for (keel::usize k = 0; k < 8; ++k)
        v = (v << 8) | keel::as<keel::u64>(b);
    return v;
}

constexpr keel::u64 kMask8AllTrue = repeatMaskByte8(1);

template <typename T, ValueType VT>
struct PrimAssignTag {
    using Elem = T;
    static constexpr ValueType kType = VT;

    static T *mutPtr(Value &dst)
    {
        if constexpr (VT == ValueType::DOUBLE)       return dst.doubleDataMut();
        else if constexpr (VT == ValueType::SINGLE)  return dst.singleDataMut();
        else if constexpr (VT == ValueType::LOGICAL) return dst.logicalDataMut();
        else if constexpr (VT == ValueType::CHAR)    return dst.charDataMut();
        else if constexpr (VT == ValueType::COMPLEX) return dst.complexDataMut();
        else if constexpr (VT == ValueType::INT8)    return dst.int8DataMut();
        else if constexpr (VT == ValueType::INT16)   return dst.int16DataMut();
        else if constexpr (VT == ValueType::INT32)   return dst.int32DataMut();
        else if constexpr (VT == ValueType::INT64)   return dst.int64DataMut();
        else if constexpr (VT == ValueType::UINT8)   return dst.uint8DataMut();
        else if constexpr (VT == ValueType::UINT16)  return dst.uint16DataMut();
        else if constexpr (VT == ValueType::UINT32)  return dst.uint32DataMut();
        else if constexpr (VT == ValueType::UINT64)  return dst.uint64DataMut();
    }

    static const T *constPtr(const Value &src)
    {
        if constexpr (VT == ValueType::DOUBLE)       return src.doubleData();
        else if constexpr (VT == ValueType::SINGLE)  return src.singleData();
        else if constexpr (VT == ValueType::LOGICAL) return src.logicalData();
        else if constexpr (VT == ValueType::CHAR)    return src.charData();
        else if constexpr (VT == ValueType::COMPLEX) return src.complexData();
        else if constexpr (VT == ValueType::INT8)    return src.int8Data();
        else if constexpr (VT == ValueType::INT16)   return src.int16Data();
        else if constexpr (VT == ValueType::INT32)   return src.int32Data();
        else if constexpr (VT == ValueType::INT64)   return src.int64Data();
        else if constexpr (VT == ValueType::UINT8)   return src.uint8Data();
        else if constexpr (VT == ValueType::UINT16)  return src.uint16Data();
        else if constexpr (VT == ValueType::UINT32)  return src.uint32Data();
        else if constexpr (VT == ValueType::UINT64)  return src.uint64Data();
    }

    static void checkSourceType(const Value &val)
    {
        if constexpr (VT == ValueType::LOGICAL) {
            if (val.type() == ValueType::COMPLEX)
                throw numkit::Error("keel::c64 values cannot be converted to logicals.");
        }
    }

    static T fromDouble(keel::f64 dv) noexcept
    {
        if constexpr (VT == ValueType::DOUBLE)       return dv;
        else if constexpr (VT == ValueType::SINGLE)  return keel::as<keel::f32>(dv);
        else if constexpr (VT == ValueType::COMPLEX) return keel::c64(dv, 0.0);
        else if constexpr (VT == ValueType::LOGICAL) return keel::as<keel::u8>(dv != 0.0);
        else if constexpr (VT == ValueType::CHAR)    return doubleToCharSafe(dv);
        else                                         return roundSaturateInt<T>(dv);
    }

    static T scalarFrom(const Value &val)
    {
        checkSourceType(val);
        if constexpr (VT == ValueType::DOUBLE) {
            return val.toScalar();
        } else if constexpr (VT == ValueType::COMPLEX) {
            return val.toComplex();
        } else if constexpr (VT == ValueType::LOGICAL) {
            return keel::as<keel::u8>(val.toScalar() != 0.0);
        } else {
            if (val.type() == VT)
                return *constPtr(val);
            return fromDouble(val.toScalar());
        }
    }

    static T elemFrom(const Value &val, keel::usize idx)
    {
        if constexpr (VT == ValueType::COMPLEX)
            return readElemAsComplex(val, idx);
        else
            return fromDouble(val.elemAsDouble(idx));
    }

    template <typename Fn>
    static void withConvertedSource(const Value &rhs, Fn &&fn)
    {
        if (rhs.type() == ValueType::DOUBLE) {
            const keel::f64 *srcD = rhs.doubleData();
            fn([srcD](keel::usize idx) noexcept { return fromDouble(srcD[idx]); });
        } else {
            fn([&rhs](keel::usize idx) { return elemFrom(rhs, idx); });
        }
    }
};

template <typename Fn>
bool dispatchPrimitiveAssign(ValueType t, Fn &&fn)
{
    switch (t) {
    case ValueType::DOUBLE:  fn(PrimAssignTag<keel::f64, ValueType::DOUBLE>{});  return true;
    case ValueType::SINGLE:  fn(PrimAssignTag<keel::f32, ValueType::SINGLE>{});  return true;
    case ValueType::LOGICAL: fn(PrimAssignTag<keel::u8,  ValueType::LOGICAL>{}); return true;
    case ValueType::CHAR:    fn(PrimAssignTag<char,      ValueType::CHAR>{});    return true;
    case ValueType::COMPLEX: fn(PrimAssignTag<keel::c64, ValueType::COMPLEX>{}); return true;
    case ValueType::INT8:    fn(PrimAssignTag<keel::i8,  ValueType::INT8>{});    return true;
    case ValueType::INT16:   fn(PrimAssignTag<keel::i16, ValueType::INT16>{});   return true;
    case ValueType::INT32:   fn(PrimAssignTag<keel::i32, ValueType::INT32>{});   return true;
    case ValueType::INT64:   fn(PrimAssignTag<keel::i64, ValueType::INT64>{});   return true;
    case ValueType::UINT8:   fn(PrimAssignTag<keel::u8,  ValueType::UINT8>{});   return true;
    case ValueType::UINT16:  fn(PrimAssignTag<keel::u16, ValueType::UINT16>{});  return true;
    case ValueType::UINT32:  fn(PrimAssignTag<keel::u32, ValueType::UINT32>{});  return true;
    case ValueType::UINT64:  fn(PrimAssignTag<keel::u64, ValueType::UINT64>{});  return true;
    default: return false;
    }
}

// Handle assignment into an inline 1x1 logical tag (heap_ == logicalTrueTag / logicalFalseTag)
// without promoting to a heap buffer. Caller has already validated non-scalar count == total.
inline void assignInlineLogicalScalar(Value &dst, keel::usize total, const Value &rhs)
{
    if (total == 0)
        return;
    if (rhs.type() == ValueType::COMPLEX)
        throw numkit::Error("keel::c64 values cannot be converted to logicals.");
    const keel::f64 dv = rhs.isScalar() ? rhs.toScalar() : rhs.elemAsDouble(total - 1);
    dst.setLogicalFast(dv != 0.0);
}

template <typename Tag>
void maskedFillScalar(typename Tag::Elem *dst, const keel::u8 *mask,
                      keel::usize n, typename Tag::Elem sv) noexcept
{
    keel::usize i = 0;
    for (; i + 8 <= n; i += 8) {
        keel::u64 w = 0;
        keel::mem_copy(&w, mask + i, sizeof(keel::u64));
        if (w == 0)
            continue;
        if (w == kMask8AllTrue) {
            keel::fill_n(dst + i, keel::usize{8}, sv);
            continue;
        }
        for (keel::usize u = 0; u < 8; ++u)
            dst[i + u] = (mask[i + u] != 0) ? sv : dst[i + u];
    }
    for (; i < n; ++i)
        dst[i] = (mask[i] != 0) ? sv : dst[i];
}

inline keel::usize countMaskTrue(const keel::u8 *mask, keel::usize n) noexcept
{
    keel::usize count = 0;
    keel::usize i = 0;
    for (; i + 8 <= n; i += 8) {
        keel::u64 w = 0;
        keel::mem_copy(&w, mask + i, sizeof(keel::u64));
        if (w == 0)
            continue;
        if (w == kMask8AllTrue) {
            count += 8;
            continue;
        }
        for (keel::usize u = 0; u < 8; ++u)
            count += (mask[i + u] != 0) ? keel::usize{1} : keel::usize{0};
    }
    for (; i < n; ++i)
        count += (mask[i] != 0) ? keel::usize{1} : keel::usize{0};
    return count;
}

template <typename IdxFn>
void scatterNonPrimitive1D(Value &dst, keel::usize count, const Value &rhs, IdxFn &&idxAt)
{
    if (dst.type() == ValueType::CELL) {
        if (rhs.isScalar()) {
            const Value &elem = rhs.isCell() ? rhs.cellAt(0) : rhs;
            for (keel::usize k = 0; k < count; ++k)
                dst.cellAt(idxAt(k)) = elem;
        } else {
            for (keel::usize k = 0; k < count; ++k)
                dst.cellAt(idxAt(k)) = rhs.cellAt(k);
        }
        return;
    }

    if (dst.type() == ValueType::STRING) {
        if (rhs.isScalar()) {
            if (rhs.isString()) {
                const keel::StringRef s = rhs.stringElemRef(0);
                for (keel::usize k = 0; k < count; ++k)
                    dst.stringElemSet(idxAt(k), s);
            } else {
                const keel::String s = rhs.toString();
                for (keel::usize k = 0; k < count; ++k)
                    dst.stringElemSet(idxAt(k), s);
            }
        } else if (rhs.isString()) {
            for (keel::usize k = 0; k < count; ++k)
                dst.stringElemSet(idxAt(k), rhs.stringElemRef(k));
        } else {
            for (keel::usize k = 0; k < count; ++k)
                writeElem(dst, idxAt(k), rhs, k);
        }
        return;
    }

    if (rhs.isScalar()) {
        for (keel::usize k = 0; k < count; ++k)
            writeScalar(dst, idxAt(k), rhs);
    } else {
        for (keel::usize k = 0; k < count; ++k)
            writeElem(dst, idxAt(k), rhs, k);
    }
}

} // namespace

void Value::elemSet(keel::usize idx, const Value &val)
{
    // Promote double/single->complex if assigning complex value
    if ((type() == ValueType::DOUBLE || type() == ValueType::SINGLE) && val.isComplex())
        promoteToComplex();
    writeScalar(*this, idx, val);
}

void Value::indexSet(const keel::usize *indices, keel::usize count, const Value &val)
{
    if (this == &val && indices == nullptr && count == numel())
        return;
    Value selfCopy;
    const Value &rhs = (this == &val) ? (selfCopy = val, selfCopy) : val;

    if ((type() == ValueType::DOUBLE || type() == ValueType::SINGLE) && rhs.isComplex())
        promoteToComplex();

    if (!rhs.isScalar() && count != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (count == 0)
        return;

    if (isLogicalScalar()) {
        assignInlineLogicalScalar(*this, count, rhs);
        return;
    }

    if (dispatchPrimitiveAssign(type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(*this);
                if (indices == nullptr) {
                    keel::fill_n(dst, count, sv);
                } else {
                    for (keel::usize k = 0; k < count; ++k)
                        dst[indices[k]] = sv;
                }
                return;
            }
            Tag::checkSourceType(rhs);
            T *dst = Tag::mutPtr(*this);
            if (rhs.type() == Tag::kType) {
                const T *src = Tag::constPtr(rhs);
                if (indices == nullptr) {
                    keel::mem_copy(dst, src, count * sizeof(T));
                } else {
                    for (keel::usize k = 0; k < count; ++k)
                        dst[indices[k]] = src[k];
                }
            } else {
                Tag::withConvertedSource(rhs, [&](auto readSrc) {
                    if (indices == nullptr) {
                        for (keel::usize k = 0; k < count; ++k)
                            dst[k] = readSrc(k);
                    } else {
                        for (keel::usize k = 0; k < count; ++k)
                            dst[indices[k]] = readSrc(k);
                    }
                });
            }
        })) {
        return;
    }

    scatterNonPrimitive1D(*this, count, rhs,
                          [indices](keel::usize k) noexcept { return subIdx(indices, k); });
}

void Value::indexSetByDouble(const Value &idx, const Value &val, keel::Allocator *mr)
{
    Value idxCopy;
    const Value &ix = (this == &idx) ? (idxCopy = idx, idxCopy) : idx;
    Value valCopy;
    const Value &rhs = (this == &val) ? (valCopy = val, valCopy) : val;

    const keel::usize count = ix.numel();
    const keel::f64 *ixd = ix.doubleData();

    // Pass 1: validate every 1-based index and find max 0-based offset before mutating *this.
    keel::usize maxIdx = 0;
    keel::usize i = 0;
    for (; i + 4 <= count; i += 4) {
        const keel::f64 v0 = ixd[i + 0];
        const keel::f64 v1 = ixd[i + 1];
        const keel::f64 v2 = ixd[i + 2];
        const keel::f64 v3 = ixd[i + 3];
        keel::usize k0 = 0, k1 = 0, k2 = 0, k3 = 0;
        if (tryIndex0(v0, k0) && tryIndex0(v1, k1) &&
            tryIndex0(v2, k2) && tryIndex0(v3, k3)) [[likely]] {
            const keel::usize m01 = (k0 > k1) ? k0 : k1;
            const keel::usize m23 = (k2 > k3) ? k2 : k3;
            const keel::usize m = (m01 > m23) ? m01 : m23;
            if (m > maxIdx) maxIdx = m;
            continue;
        }
        k0 = Value::checkedScalarIndex(v0);
        k1 = Value::checkedScalarIndex(v1);
        k2 = Value::checkedScalarIndex(v2);
        k3 = Value::checkedScalarIndex(v3);
        maxIdx = keel::max(maxIdx, keel::max(keel::max(k0, k1), keel::max(k2, k3)));
    }
    for (; i < count; ++i) {
        keel::usize k = 0;
        if (!tryIndex0(ixd[i], k)) [[unlikely]]
            k = Value::checkedScalarIndex(ixd[i]);
        if (k > maxIdx) maxIdx = k;
    }

    if (!rhs.isScalar() && count != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (count == 0)
        return;

    if ((isUnset() || isDeleted()) && rhs.isCell())
        *this = Value::cell(0, 0, mr);
    if (isEmpty() || maxIdx >= numel())
        ensureSize(maxIdx, mr);

    if ((type() == ValueType::DOUBLE || type() == ValueType::SINGLE) && rhs.isComplex())
        promoteToComplex(mr);

    if (isLogicalScalar()) {
        assignInlineLogicalScalar(*this, count, rhs);
        return;
    }

    // Pass 2: every ixd[k] is now guaranteed to be an exact integer in [1, numel()].
    if (dispatchPrimitiveAssign(type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(*this);
                keel::usize k = 0;
                for (; k + 4 <= count; k += 4) {
                    const keel::usize i0 = keel::as<keel::usize>(ixd[k + 0]) - 1;
                    const keel::usize i1 = keel::as<keel::usize>(ixd[k + 1]) - 1;
                    const keel::usize i2 = keel::as<keel::usize>(ixd[k + 2]) - 1;
                    const keel::usize i3 = keel::as<keel::usize>(ixd[k + 3]) - 1;
                    dst[i0] = sv;
                    dst[i1] = sv;
                    dst[i2] = sv;
                    dst[i3] = sv;
                }
                for (; k < count; ++k)
                    dst[keel::as<keel::usize>(ixd[k]) - 1] = sv;
                return;
            }
            Tag::checkSourceType(rhs);
            T *dst = Tag::mutPtr(*this);
            if (rhs.type() == Tag::kType) {
                const T *src = Tag::constPtr(rhs);
                keel::usize k = 0;
                for (; k + 4 <= count; k += 4) {
                    dst[keel::as<keel::usize>(ixd[k + 0]) - 1] = src[k + 0];
                    dst[keel::as<keel::usize>(ixd[k + 1]) - 1] = src[k + 1];
                    dst[keel::as<keel::usize>(ixd[k + 2]) - 1] = src[k + 2];
                    dst[keel::as<keel::usize>(ixd[k + 3]) - 1] = src[k + 3];
                }
                for (; k < count; ++k)
                    dst[keel::as<keel::usize>(ixd[k]) - 1] = src[k];
            } else {
                Tag::withConvertedSource(rhs, [&](auto readSrc) {
                    for (keel::usize k = 0; k < count; ++k)
                        dst[keel::as<keel::usize>(ixd[k]) - 1] = readSrc(k);
                });
            }
        })) {
        return;
    }

    scatterNonPrimitive1D(*this, count, rhs,
                          [ixd](keel::usize k) noexcept { return keel::as<keel::usize>(ixd[k]) - 1; });
}

void Value::indexSet1D(const Value &idx, const Value &val, keel::Allocator *mr)
{
    if (!val.isStruct() && !isStruct()) {
        if (idx.isLogical()) {
            logicalIndexSet(idx.logicalData(), idx.numel(), val, mr);
            return;
        }
        if (idx.type() == ValueType::DOUBLE) {
            indexSetByDouble(idx, val, mr);
            return;
        }
    }
    if (idx.type() == ValueType::EMPTY) {
        if (!val.isScalar() && val.numel() != 0)
            throw numkit::Error(
                "Unable to perform assignment because the left and right sides have a different number of elements");
        return;
    }
    if (!idx.isNumeric() && !idx.isChar()) {
        auto msg = keel::format("Invalid index type: {}", mtypeName(idx.type()));
        throw numkit::Error(msg.c_str());
    }
    auto indices = Value::resolveIndicesUnchecked(idx, mr);
    if (!val.isScalar() && val.numel() != indices.size())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (!indices.empty()) {
        if ((isUnset() || isDeleted()) && val.isCell())
            *this = Value::cell(0, 0, mr);
        keel::usize maxIdx = 0;
        for (keel::usize u : indices)
            maxIdx = keel::max(maxIdx, u);
        if (isEmpty() || maxIdx >= numel())
            ensureSize(maxIdx, mr);
    }
    indexSet(indices.data(), indices.size(), val);
}

void Value::logicalIndexSet(const keel::u8 *mask, keel::usize maskLen,
                            const Value &val, keel::Allocator *mr)
{
    Value selfCopy;
    const Value &rhs = (this == &val) ? (selfCopy = val, selfCopy) : val;

    // Check if any true entry in mask extends beyond current numel() (auto-grow).
    const keel::usize oldN = numel();
    if (maskLen > oldN) {
        keel::usize maxTruePlusOne = 0;
        for (keel::usize i = maskLen; i > oldN; --i) {
            if (mask[i - 1] != 0) {
                maxTruePlusOne = i;
                break;
            }
        }
        if (maxTruePlusOne > 0) {
            if (!rhs.isScalar()) {
                const keel::usize selected = countMaskTrue(mask, maxTruePlusOne);
                if (selected != rhs.numel())
                    throw numkit::Error(
                        "Unable to perform assignment because the left and right sides have a different number of elements");
            }
            if ((isUnset() || isDeleted()) && rhs.isCell())
                *this = Value::cell(0, 0, mr);
            if (isChar() && rhs.isChar()) {
                const bool isColVec = (dims().cols() == 1 && dims().rows() > 1);
                if (isColVec)
                    resize(maxTruePlusOne, 1, mr);
                else if (dims().isVector() || dims().rows() <= 1)
                    resize(1, maxTruePlusOne, mr);
                else
                    throw numkit::Error("Index exceeds array dimensions");
            } else {
                ensureSize(maxTruePlusOne - 1, mr);
            }
        }
    }

    const keel::usize n = keel::min(maskLen, numel());

    if ((type() == ValueType::DOUBLE || type() == ValueType::SINGLE) && rhs.isComplex())
        promoteToComplex(mr);

    if (rhs.isScalar()) {
        if (n == 0)
            return;
        if (isLogicalScalar()) {
            if (mask[0] != 0)
                assignInlineLogicalScalar(*this, 1, rhs);
            return;
        }
        if (dispatchPrimitiveAssign(type(), [&](auto tag) {
                using Tag = decltype(tag);
                using T = typename Tag::Elem;
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(*this);
                maskedFillScalar<Tag>(dst, mask, n, sv);
            })) {
            return;
        }
        if (type() == ValueType::CELL) {
            for (keel::usize i = 0; i < n; ++i)
                if (mask[i] != 0)
                    cellAt(i) = rhs;
            return;
        }
        if (type() == ValueType::STRING) {
            if (rhs.isString()) {
                const keel::StringRef s = rhs.stringElemRef(0);
                for (keel::usize i = 0; i < n; ++i)
                    if (mask[i] != 0)
                        stringElemSet(i, s);
            } else {
                const keel::String s = rhs.toString();
                for (keel::usize i = 0; i < n; ++i)
                    if (mask[i] != 0)
                        stringElemSet(i, s);
            }
            return;
        }
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i] != 0)
                writeScalar(*this, i, rhs);
        return;
    }

    // Non-scalar RHS: count selected elements first and validate count.
    const keel::usize selected = countMaskTrue(mask, n);
    if (selected != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (selected == 0)
        return;

    if (isLogicalScalar()) {
        assignInlineLogicalScalar(*this, 1, rhs);
        return;
    }

    if (dispatchPrimitiveAssign(type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            Tag::checkSourceType(rhs);
            T *dst = Tag::mutPtr(*this);
            keel::usize k = 0;
            if (rhs.type() == Tag::kType) {
                const T *src = Tag::constPtr(rhs);
                const bool noMaskAlias =
                    (static_cast<const void *>(dst) != static_cast<const void *>(mask));
                keel::usize i = 0;
                for (; i + 8 <= n; i += 8) {
                    keel::u64 w = 0;
                    keel::mem_copy(&w, mask + i, sizeof(keel::u64));
                    if (w == 0)
                        continue;
                    if (w == kMask8AllTrue && noMaskAlias) {
                        keel::mem_copy(dst + i, src + k, 8 * sizeof(T));
                        k += 8;
                        continue;
                    }
                    for (keel::usize u = 0; u < 8; ++u)
                        if (mask[i + u] != 0)
                            dst[i + u] = src[k++];
                }
                for (; i < n; ++i)
                    if (mask[i] != 0)
                        dst[i] = src[k++];
            } else {
                Tag::withConvertedSource(rhs, [&](auto readSrc) {
                    for (keel::usize i = 0; i < n; ++i)
                        if (mask[i] != 0)
                            dst[i] = readSrc(k++);
                });
            }
        })) {
        return;
    }

    if (type() == ValueType::CELL) {
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i] != 0)
                cellAt(i) = rhs.cellAt(k++);
        return;
    }
    if (type() == ValueType::STRING && rhs.isString()) {
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i] != 0)
                stringElemSet(i, rhs.stringElemRef(k++));
        return;
    }
    keel::usize k = 0;
    for (keel::usize i = 0; i < n; ++i)
        if (mask[i] != 0)
            writeElem(*this, i, rhs, k++);
}

void Value::indexSet2D(const keel::usize *rowIdx, keel::usize nrows,
                        const keel::usize *colIdx, keel::usize ncols,
                        const Value &val)
{
    Value selfCopy;
    const Value &rhs = (this == &val) ? (selfCopy = val, selfCopy) : val;

    if ((type() == ValueType::DOUBLE || type() == ValueType::SINGLE) && rhs.isComplex())
        promoteToComplex();

    const keel::usize total = checkedMulSize(nrows, ncols);
    if (!rhs.isScalar() && total != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (total == 0)
        return;

    if (isLogicalScalar()) {
        assignInlineLogicalScalar(*this, total, rhs);
        return;
    }

    auto &d = dims();
    const keel::usize dstRows = d.rows();
    const keel::usize dstCols = (d.ndim() > 2 && dstRows > 0) ? (d.numel() / dstRows) : d.cols();

    if (dispatchPrimitiveAssign(type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(*this);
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
            T *dst = Tag::mutPtr(*this);
            if (rhs.type() == Tag::kType) {
                const T *src = Tag::constPtr(rhs);
                if (rowIdx == nullptr && nrows == dstRows && colIdx == nullptr && ncols == dstCols) {
                    const keel::usize totalBytes = total * sizeof(T);
                    if (totalBytes >= (keel::usize{1} << 20)) {
                        keel::parallel_for(totalBytes, keel::usize{1} << 19,
                                           [dst, src](keel::usize s, keel::usize e) noexcept {
                                               keel::mem_copy(reinterpret_cast<char *>(dst) + s,
                                                              reinterpret_cast<const char *>(src) + s,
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
                            char *dstStart = reinterpret_cast<char *>(dst + c0 * dstRows);
                            const char *srcBytes = reinterpret_cast<const char *>(src);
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

    if (rhs.isScalar()) {
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                writeScalar(*this, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c)), rhs);
    } else {
        keel::usize k = 0;
        for (keel::usize c = 0; c < ncols; ++c)
            for (keel::usize r = 0; r < nrows; ++r)
                writeElem(*this, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c)), rhs, k++);
    }
}

void Value::indexSet3D(const keel::usize *rowIdx, keel::usize nrows,
                        const keel::usize *colIdx, keel::usize ncols,
                        const keel::usize *pageIdx, keel::usize npages,
                        const Value &val)
{
    Value selfCopy;
    const Value &rhs = (this == &val) ? (selfCopy = val, selfCopy) : val;

    if ((type() == ValueType::DOUBLE || type() == ValueType::SINGLE) && rhs.isComplex())
        promoteToComplex();

    const keel::usize total = checkedMulSize(checkedMulSize(nrows, ncols), npages);
    if (!rhs.isScalar() && total != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (total == 0)
        return;

    if (isLogicalScalar()) {
        assignInlineLogicalScalar(*this, total, rhs);
        return;
    }

    auto &d = dims();
    if (dispatchPrimitiveAssign(type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            const bool fullRows = (rowIdx == nullptr && nrows == d.rows());
            const bool fullPage = fullRows && (colIdx == nullptr && ncols == d.cols());
            const bool fullAll = fullPage && (pageIdx == nullptr && npages == d.pages());

            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(*this);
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
            T *dst = Tag::mutPtr(*this);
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
                    writeScalar(*this, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c), subIdx(pageIdx, p)), rhs);
    } else {
        keel::usize k = 0;
        for (keel::usize p = 0; p < npages; ++p)
            for (keel::usize c = 0; c < ncols; ++c)
                for (keel::usize r = 0; r < nrows; ++r)
                    writeElem(*this, d.sub2ind(subIdx(rowIdx, r), subIdx(colIdx, c), subIdx(pageIdx, p)), rhs, k++);
    }
}

void Value::indexSetND(const keel::usize *const *perDimIdx,
                        const keel::usize *perDimCount,
                        keel::i32 nd,
                        const Value &val,
                        keel::Allocator *mr)
{
    if (nd <= 0) return;
    if (nd == 1) { indexSet(perDimIdx[0], perDimCount[0], val); return; }
    if (nd == 2) {
        indexSet2D(perDimIdx[0], perDimCount[0],
                   perDimIdx[1], perDimCount[1], val);
        return;
    }
    if (nd == 3) {
        indexSet3D(perDimIdx[0], perDimCount[0],
                   perDimIdx[1], perDimCount[1],
                   perDimIdx[2], perDimCount[2], val);
        return;
    }

    Value selfCopy;
    const Value &rhs = (this == &val) ? (selfCopy = val, selfCopy) : val;

    if ((type() == ValueType::DOUBLE || type() == ValueType::SINGLE) && rhs.isComplex())
        promoteToComplex(mr);

    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (dims().ndim() > kMaxNd)
        throw numkit::Error("indexSetND: target rank exceeds 32");

    // Auto-grow: expand any axis whose largest assignment index exceeds
    // current dim, including new trailing axes (rank goes up). Supports
    // perDimIdx[i] == nullptr (':').
    {
        const keel::i32 curNd = dims().ndim();
        const keel::i32 newNd = keel::max(nd, curNd);
        if (newNd > kMaxNd)
            throw numkit::Error("indexSetND: target rank exceeds 32");
        keel::usize need[kMaxNd];
        for (keel::i32 i = 0; i < newNd; ++i)
            need[i] = (i < curNd) ? dims().dim(i) : 1;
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
            resizeND(need, newNd, mr);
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

    if (isLogicalScalar()) {
        assignInlineLogicalScalar(*this, total, rhs);
        return;
    }

    auto &d = dims();
    keel::usize dstStrides[kMaxNd];
    computeStridesColMajor(d, dstStrides);
    const keel::i32 dstNd = d.ndim();
    const keel::i32 loopN = keel::min(nd, dstNd);

    keel::i32 startAxis = 0;
    const keel::usize contigElems =
        coalesceLeadingColons(d, perDimIdx, perDimCount, nd, startAxis);

    if (dispatchPrimitiveAssign(type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;

            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(*this);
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
            T *dst = Tag::mutPtr(*this);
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
            writeScalar(*this, off, rhs);
        } while (incrementCoords(coords, iter));
    } else {
        keel::usize k = 0;
        do {
            keel::usize off = 0;
            for (keel::i32 i = 0; i < loopN; ++i)
                off += subIdx(perDimIdx[i], coords[i]) * dstStrides[i];
            writeElem(*this, off, rhs, k++);
        } while (incrementCoords(coords, iter));
    }
}

// ============================================================
// Type-preserving index deletion
// ============================================================

void Value::indexDelete(const keel::usize *indices, keel::usize count, keel::Allocator *mr)
{
    ValueType t = type();
    // STRING elements are variable-length strings, not fixed-width bytes, so the
    // memcpy-based path below would silently produce zero-sized output
    // (elementSize(STRING) == 0). Reject up-front alongside the other
    // structurally-incompatible types.
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::EMPTY
        || t == ValueType::STRING)
        throw numkit::Error(
            keel::format_small<96>("Delete indexing not supported for type '{}'", mtypeName(t)).c_str());

    keel::usize n = numel();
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
    bool isRow = !(dims().cols() == 1 && dims().rows() > 1);

    if (t == ValueType::CELL) {
        auto &src = cellDataVec();
        auto result = isRow ? Value::cell(1, remaining, mr) : Value::cell(remaining, 1, mr);
        auto &dst = result.cellDataVec();
        keel::usize j = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (!del[i])
                dst[j++] = src[i];
        *this = keel::move(result);
        return;
    }

    if (t == ValueType::OBJECT) {
        keel::SmallArray<keel::usize, 64> kept(tmpAlloc);
        kept.reserve(remaining);
        for (keel::usize i = 0; i < n; ++i)
            if (!del[i])
                kept.push_back(i);
        Dims rd = isRow ? Dims(keel::usize{1}, remaining) : Dims(remaining, keel::usize{1});
        *this = objectGather(kept.data(), rd, mr);
        return;
    }

    keel::usize es = elementSize(t);
    const bool sc = isSingleComplex();
    auto result = isRow ? Value::matrix(1, remaining, t, mr)
                        : Value::matrix(remaining, 1, t, mr);
    result.setSingleComplex(sc);
    if (remaining > 0 && es > 0) {
        const char *src = static_cast<const char *>(rawData());
        char *dst = static_cast<char *>(result.rawDataMut());
        keel::usize j = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (!del[i])
                keel::mem_copy(dst + j++ * es, src + i * es, es);
    }
    *this = keel::move(result);
}

void Value::indexDelete2D(const keel::usize *rowIdx, keel::usize nrows,
                           const keel::usize *colIdx, keel::usize ncols,
                           keel::Allocator *mr)
{
    ValueType t = type();
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::EMPTY
        || t == ValueType::STRING)
        throw numkit::Error(
            keel::format_small<96>("Delete indexing not supported for type '{}'", mtypeName(t)).c_str());

    keel::usize R = dims().rows(), C = dims().cols();
    const bool sc = isSingleComplex();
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
            auto &src = cellDataVec();
            auto result = Value::cell(newR, C, mr);
            auto &dst = result.cellDataVec();
            keel::usize ri = 0;
            for (keel::usize r = 0; r < R; ++r)
                if (!delR[r]) {
                    for (keel::usize c = 0; c < C; ++c)
                        dst[c * newR + ri] = src[c * R + r];
                    ri++;
                }
            *this = keel::move(result);
        } else if (t == ValueType::OBJECT) {
            keel::SmallArray<keel::usize, 64> kept(tmpAlloc);
            kept.reserve(newR * C);
            for (keel::usize c = 0; c < C; ++c)
                for (keel::usize r = 0; r < R; ++r)
                    if (!delR[r])
                        kept.push_back(c * R + r);
            *this = objectGather(kept.data(), Dims(newR, C), mr);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix(newR, C, t, mr);
            result.setSingleComplex(sc);
            if (newR > 0 && es > 0) {
                const char *src = static_cast<const char *>(rawData());
                char *dst = static_cast<char *>(result.rawDataMut());
                keel::usize ri = 0;
                for (keel::usize r = 0; r < R; ++r)
                    if (!delR[r]) {
                        for (keel::usize c = 0; c < C; ++c)
                            keel::mem_copy(dst + (c * newR + ri) * es,
                                           src + (c * R + r) * es, es);
                        ri++;
                    }
            }
            *this = keel::move(result);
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
            auto &src = cellDataVec();
            auto result = Value::cell(R, newC, mr);
            auto &dst = result.cellDataVec();
            keel::usize ci = 0;
            for (keel::usize c = 0; c < C; ++c)
                if (!delC[c]) {
                    for (keel::usize r = 0; r < R; ++r)
                        dst[ci * R + r] = src[c * R + r];
                    ci++;
                }
            *this = keel::move(result);
        } else if (t == ValueType::OBJECT) {
            keel::SmallArray<keel::usize, 64> kept(tmpAlloc);
            kept.reserve(R * newC);
            for (keel::usize c = 0; c < C; ++c)
                if (!delC[c])
                    for (keel::usize r = 0; r < R; ++r)
                        kept.push_back(c * R + r);
            *this = objectGather(kept.data(), Dims(R, newC), mr);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix(R, newC, t, mr);
            result.setSingleComplex(sc);
            if (newC > 0 && es > 0) {
                const char *src = static_cast<const char *>(rawData());
                char *dst = static_cast<char *>(result.rawDataMut());
                keel::usize ci = 0;
                for (keel::usize c = 0; c < C; ++c)
                    if (!delC[c]) {
                        keel::mem_copy(dst + ci * R * es, src + c * R * es, R * es);
                        ci++;
                    }
            }
            *this = keel::move(result);
        }
    } else {
        throw numkit::Error(
            "Cannot delete from both rows and columns simultaneously");
    }
}

void Value::indexDelete3D(const keel::usize *rowIdx, keel::usize nrows,
                           const keel::usize *colIdx, keel::usize ncols,
                           const keel::usize *pageIdx, keel::usize npages,
                           keel::Allocator *mr)
{
    ValueType t = type();
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::EMPTY
        || t == ValueType::STRING)
        throw numkit::Error(
            keel::format_small<96>("Delete indexing not supported for type '{}'", mtypeName(t)).c_str());

    keel::usize R = dims().rows(), C = dims().cols(), P = dims().pages();
    const bool sc = isSingleComplex();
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
            auto result = Value::cell3D(R, C, newP, mr);
            Dims rd(R, C, newP);
            keel::usize pi = 0;
            for (keel::usize p = 0; p < P; ++p)
                if (!delP[p]) {
                    for (keel::usize c = 0; c < C; ++c)
                        for (keel::usize r = 0; r < R; ++r)
                            result.cellAt(rd.sub2ind(r, c, pi)) =
                                cellAt(dims().sub2ind(r, c, p));
                    pi++;
                }
            *this = keel::move(result);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix3d(R, C, newP, t, mr);
            result.setSingleComplex(sc);
            keel::usize sliceBytes = R * C * es;
            const char *src = static_cast<const char *>(rawData());
            char *dst = static_cast<char *>(result.rawDataMut());
            keel::usize pi = 0;
            for (keel::usize p = 0; p < P; ++p)
                if (!delP[p])
                    keel::mem_copy(dst + pi++ * sliceBytes, src + p * sliceBytes, sliceBytes);
            *this = keel::move(result);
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
            auto result = Value::cell3D(newR, C, P, mr);
            Dims rd(newR, C, P);
            for (keel::usize p = 0; p < P; ++p) {
                keel::usize ri = 0;
                for (keel::usize r = 0; r < R; ++r)
                    if (!delR[r]) {
                        for (keel::usize c = 0; c < C; ++c)
                            result.cellAt(rd.sub2ind(ri, c, p)) =
                                cellAt(dims().sub2ind(r, c, p));
                        ri++;
                    }
            }
            *this = keel::move(result);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix3d(newR, C, P, t, mr);
            result.setSingleComplex(sc);
            const char *src = static_cast<const char *>(rawData());
            char *dst = static_cast<char *>(result.rawDataMut());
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
            *this = keel::move(result);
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
            auto result = Value::cell3D(R, newC, P, mr);
            Dims rd(R, newC, P);
            for (keel::usize p = 0; p < P; ++p) {
                keel::usize ci = 0;
                for (keel::usize c = 0; c < C; ++c)
                    if (!delC[c]) {
                        for (keel::usize r = 0; r < R; ++r)
                            result.cellAt(rd.sub2ind(r, ci, p)) =
                                cellAt(dims().sub2ind(r, c, p));
                        ci++;
                    }
            }
            *this = keel::move(result);
        } else {
            keel::usize es = elementSize(t);
            auto result = Value::matrix3d(R, newC, P, t, mr);
            result.setSingleComplex(sc);
            const char *src = static_cast<const char *>(rawData());
            char *dst = static_cast<char *>(result.rawDataMut());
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
            *this = keel::move(result);
        }
    }
}

void Value::indexDeleteND(const keel::usize *const *perDimIdx,
                           const keel::usize *perDimCount,
                           keel::i32 nd,
                           keel::Allocator *mr)
{
    if (nd <= 0) return;
    if (nd == 1) { indexDelete(perDimIdx[0], perDimCount[0], mr); return; }
    if (nd == 2) {
        indexDelete2D(perDimIdx[0], perDimCount[0],
                      perDimIdx[1], perDimCount[1], mr);
        return;
    }
    if (nd == 3) {
        indexDelete3D(perDimIdx[0], perDimCount[0],
                      perDimIdx[1], perDimCount[1],
                      perDimIdx[2], perDimCount[2], mr);
        return;
    }

    ValueType t = type();
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE || t == ValueType::EMPTY
        || t == ValueType::STRING)
        throw numkit::Error(
            keel::format_small<96>("Delete indexing not supported for type '{}'", mtypeName(t)).c_str());

    auto &d = dims();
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

    const bool sc = isSingleComplex();
    Value result = isCell ? Value::cellND(newShape, srcNd, mr)
                           : Value::matrixND(newShape, srcNd, t, mr);
    result.setSingleComplex(sc);
    if (newLen == 0) {
        *this = keel::move(result);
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

    char *dstRaw = isCell ? nullptr : static_cast<char *>(result.rawDataMut());
    const char *srcRaw = isCell ? nullptr : static_cast<const char *>(rawData());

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
            result.cellAt(dstOff) = cellAt(srcOff);
        else
            keel::mem_copy(dstRaw + dstOff * es, srcRaw + srcOff * es, es);
    } while (incrementCoords(coords, d));

    *this = keel::move(result);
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
    return t == ValueType::DOUBLE || t == ValueType::SINGLE || t == ValueType::COMPLEX || t == ValueType::INT8
           || t == ValueType::INT16 || t == ValueType::INT32 || t == ValueType::INT64 || t == ValueType::UINT8
           || t == ValueType::UINT16 || t == ValueType::UINT32 || t == ValueType::UINT64;
}
bool Value::isComplex() const
{
    return type() == ValueType::COMPLEX;
}
bool Value::isSingleComplex() const
{
    return isHeap() && heap_->type == ValueType::COMPLEX && heap_->isSingleComplex;
}
void Value::setSingleComplex(bool v)
{
    if (isHeap() && heap_->type == ValueType::COMPLEX) {
        detach();
        heap_->isSingleComplex = v;
    }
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
keel::StringRef Value::objectClassNameRef() const
{
    if (isObject() && heap_->objClass)
        return heap_->objClass->as_ref();
    return {};
}
keel::String Value::objectClassName(keel::Allocator *alloc) const
{
    return keel::String(objectClassNameRef(), alloc);
}
bool Value::objectIsHandle() const
{
    return isObject() && heap_->objIsHandle;
}
keel::usize Value::objectCount() const
{
    return isObject() ? heap_->objStates.size() : 0;
}
const ObjectState *Value::objectStateConst() const
{
    return (isObject() && !heap_->objStates.empty()) ? heap_->objStates.front().get()
                                                     : nullptr;
}
ObjectState *Value::objectStateMut()
{
    if (!isObject() || heap_->objStates.empty())
        return nullptr;
    detach(); // COW: applies the value/handle clone rule before mutation
    return heap_->objStates.front().get();
}
const ObjectState *Value::objectStateAt(keel::usize i) const
{
    return (isObject() && i < heap_->objStates.size()) ? heap_->objStates[i].get()
                                                       : nullptr;
}
ObjectState *Value::objectStateMutAt(keel::usize i)
{
    if (!isObject() || i >= heap_->objStates.size())
        return nullptr;
    detach(); // COW before mutation (value/handle rule applies per element)
    return heap_->objStates[i].get();
}
keel::Arc<ObjectState> Value::objectStateArcAt(keel::usize i) const
{
    return (isObject() && i < heap_->objStates.size()) ? heap_->objStates[i]
                                                       : keel::Arc<ObjectState>{};
}

Value Value::objectGather(const keel::usize *srcLinear, const Dims &resultDims,
                          keel::Allocator *mr) const
{
    if (!isObject())
        return Value();
    if (!mr)
        mr = heap_->alloc ? heap_->alloc : keel::default_allocator();
    const bool handle = heap_->objIsHandle;
    const keel::usize n = resultDims.numel();
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::OBJECT;
    h->objClass = h->allocNew<keel::String>(heap_->objClass ? heap_->objClass->as_ref() : keel::StringRef{}, h->alloc);
    h->objIsHandle = handle;
    h->dims = resultDims;
    h->objStates.reserve(n);
    keel::StringRef gatheredConcrete;
    bool allConcrete = (n > 0);
    for (keel::usize k = 0; k < n; ++k) {
        keel::usize s = srcLinear[k];
        if (s >= heap_->objStates.size())
            throw numkit::Error("Index exceeds the number of array elements.");
        const auto &src = heap_->objStates[s];
        // value class → independent copy (safe to mutate); handle → alias.
        h->objStates.push_back((handle || !src) ? src : src->deepCopy(mr));
        if (allConcrete) {
            const keel::StringRef cc = (src && src->native) ? src->native->concreteClassName() : keel::StringRef{};
            if (cc.empty()) {
                allConcrete = false;
            } else if (gatheredConcrete.empty()) {
                gatheredConcrete = cc;
            } else if (gatheredConcrete != cc) {
                allConcrete = false;
            }
        }
    }
    if (allConcrete && !gatheredConcrete.empty())
        *h->objClass = keel::String(gatheredConcrete, h->alloc);
    Value out;
    out.heap_ = h.release();
    return out;
}

Value Value::objectSubArray(keel::ArrayRef<keel::usize> idxs,
                            keel::Allocator *mr) const
{
    if (!isObject())
        return Value();
    bool colResult = (dims().cols() == 1 && dims().rows() > 1);
    Dims d = (idxs.size() == 1) ? Dims(1, 1)
           : (colResult ? Dims(idxs.size(), keel::usize{1}) : Dims(keel::usize{1}, idxs.size()));
    return objectGather(idxs.data(), d, mr);
}

Value Value::objectReshape(const Dims &newDims, keel::Allocator *mr) const
{
    if (!isObject())
        return Value();
    // Identity gather (column-major order preserved) into the new shape.
    const keel::usize n = heap_->objStates.size();
    keel::SmallArray<keel::usize, 32> idx(n, mr ? mr : keel::default_allocator());
    for (keel::usize i = 0; i < n; ++i)
        idx[i] = i;
    return objectGather(idx.data(), newDims, mr);
}

Value Value::objectConcatN(const Value *parts, keel::usize count, const Dims &outDims,
                           keel::Allocator *mr)
{
    if (!mr)
        mr = keel::default_allocator();
    keel::StringRef clsName;
    bool found = false, handle = false;
    for (keel::usize i = 0; i < count; ++i) {
        if (parts[i].isEmpty())
            continue;
        if (!parts[i].isObject())
            throw numkit::Error("Cannot concatenate an object with a non-object value");
        if (!found) {
            clsName = parts[i].objectClassNameRef();
            handle = parts[i].objectIsHandle();
            found = true;
        } else {
            const keel::StringRef otherCls = parts[i].objectClassNameRef();
            if (otherCls != clsName) {
                auto isGraphicsCls = [](keel::StringRef c) {
                    return c.starts_with("matlab.graphics.") || c.starts_with("matlab.ui.");
                };
                if (isGraphicsCls(clsName) && isGraphicsCls(otherCls)) {
                    clsName = "matlab.graphics.Graphics";
                } else {
                    throw numkit::Error("Cannot concatenate objects of different classes");
                }
            }
        }
    }
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::OBJECT;
    h->objClass = h->allocNew<keel::String>(clsName, h->alloc);
    h->objIsHandle = handle;
    h->dims = outDims;
    for (keel::usize i = 0; i < count; ++i) {
        if (!parts[i].isObject())
            continue;
        for (const auto &st : parts[i].heap_->objStates)
            h->objStates.push_back((handle || !st) ? st : st->deepCopy(mr));
    }
    Value out;
    out.heap_ = h.release();
    return out;
}

Value Value::objectTranspose(keel::Allocator *mr) const
{
    if (!isObject())
        return Value();
    const keel::usize R = heap_->dims.rows(), C = heap_->dims.cols();
    keel::SmallArray<keel::usize, 32> src(R * C, mr ? mr : keel::default_allocator());
    // result is C×R; result(i,j) [col-major k=j*C+i] = src(j,i) [k=i*R+j].
    for (keel::usize j = 0; j < R; ++j)     // result columns
        for (keel::usize i = 0; i < C; ++i) // result rows
            src[j * C + i] = i * R + j;
    return objectGather(src.data(), Dims(C, R), mr);
}

// Make *this a fresh empty (0×0) object array of `proto`'s class, if it is
// not already an object. Shared by the slice-assign entry points.
void Value::objectEnsureArrayLike(const Value &proto, keel::Allocator *mr)
{
    if (isObject())
        return;
    const keel::StringRef protoCls = proto.objectClassNameRef();
    HeapGuard h(HeapObject::create(mr));
    h->type = ValueType::OBJECT;
    h->objClass = h->allocNew<keel::String>(protoCls, h->alloc);
    h->objIsHandle = proto.objectIsHandle();
    h->dims = Dims(keel::usize{0}, keel::usize{0}); // 0×0; `{0,0}` would pick the ptr ctor
    Value fresh;
    fresh.heap_ = h.release();
    *this = keel::move(fresh);
}

void Value::objectAssignLinear(keel::ArrayRef<keel::usize> pos, const Value &rhs,
                               const Value &fill, keel::Allocator *mr)
{
    if (!mr)
        mr = (isHeap() && heap_->alloc) ? heap_->alloc
                                        : (rhs.isHeap() && rhs.heap_->alloc
                                               ? rhs.heap_->alloc
                                               : keel::default_allocator());
    objectEnsureArrayLike(rhs, mr);
    detach(); // HeapObject-level COW before in-place growth/store
    const bool handle = heap_->objIsHandle;
    auto sharedOf = [](const Value &v) -> keel::Arc<ObjectState> {
        return (v.isObject() && !v.heap_->objStates.empty()) ? v.heap_->objStates.front()
                                                             : keel::Arc<ObjectState>{};
    };
    auto indep = [&](const keel::Arc<ObjectState> &s) {
        return s ? s->deepCopy(mr) : s; // independent default for gaps
    };
    // RHS feeds one element per target, or a scalar broadcast to all.
    const keel::usize rn = rhs.isObject() ? rhs.objectCount() : 0;
    const bool broadcast = (rn == 1);
    if (!broadcast && rn != pos.size())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a "
            "different number of elements.");
    auto rhsSlot = [&](keel::usize k) -> keel::Arc<ObjectState> {
        const auto &sp = rhs.heap_->objStates[broadcast ? 0 : k];
        return handle ? sp : (sp ? sp->deepCopy(mr) : sp); // alias vs deep copy
    };

    keel::usize maxPos = 0;
    for (keel::usize p : pos)
        maxPos = keel::max(maxPos, p + 1);
    auto &states = heap_->objStates;
    if (maxPos > states.size()) {
        // Out-of-bounds linear growth is only defined for a vector (or empty);
        // growing a proper matrix via a single linear index is ambiguous.
        if (heap_->dims.rows() > 1 && heap_->dims.cols() > 1)
            throw numkit::Error(
                "Unable to grow a 2-D object array via a single linear index");
        const bool col = heap_->dims.cols() == 1 && heap_->dims.rows() > 1;
        keel::Arc<ObjectState> fillState = sharedOf(fill);
        while (states.size() < maxPos)
            states.push_back(indep(fillState));
        heap_->dims = col ? Dims(states.size(), keel::usize{1}) : Dims(keel::usize{1}, states.size());
    }
    for (keel::usize k = 0; k < pos.size(); ++k)
        states[pos[k]] = rhsSlot(k);
}

void Value::objectAssignND(keel::ArrayRef<keel::Array<keel::usize>> perDim,
                           const Value &rhs, const Value &fill,
                           keel::Allocator *mr)
{
    if (!mr)
        mr = (isHeap() && heap_->alloc) ? heap_->alloc
                                        : (rhs.isHeap() && rhs.heap_->alloc
                                               ? rhs.heap_->alloc
                                               : keel::default_allocator());
    objectEnsureArrayLike(rhs, mr);
    detach();
    const bool handle = heap_->objIsHandle;
    auto sharedOf = [](const Value &v) -> keel::Arc<ObjectState> {
        return (v.isObject() && !v.heap_->objStates.empty()) ? v.heap_->objStates.front()
                                                             : keel::Arc<ObjectState>{};
    };
    auto indep = [&](const keel::Arc<ObjectState> &s) {
        return s ? s->deepCopy(mr) : s;
    };

    const keel::i32 curNd = heap_->dims.ndim();
    const keel::i32 nd = keel::max(keel::as<keel::i32>(perDim.size()), curNd);
    keel::SmallArray<keel::usize, Dims::kMaxRank> newSize(keel::as<keel::usize>(nd), mr);
    for (keel::i32 d = 0; d < nd; ++d) {
        keel::usize cur = (d < curNd) ? heap_->dims.dim(d) : 1;
        keel::usize need = 1;
        if (d < keel::as<keel::i32>(perDim.size()))
            for (keel::usize v : perDim[keel::as<keel::usize>(d)])
                need = keel::max(need, v + 1);
        newSize[keel::as<keel::usize>(d)] = keel::max(cur, need);
    }
    Dims newDims(newSize.data(), nd);

    keel::usize ntargets = 1;
    for (const auto &l : perDim)
        ntargets *= l.size();
    const keel::usize rn = rhs.isObject() ? rhs.objectCount() : 0;
    const bool broadcast = (rn == 1);
    if (!broadcast && rn != ntargets)
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a "
            "different number of elements.");
    auto rhsSlot = [&](keel::usize k) -> keel::Arc<ObjectState> {
        const auto &sp = rhs.heap_->objStates[broadcast ? 0 : k];
        return handle ? sp : (sp ? sp->deepCopy(mr) : sp);
    };

    if (!(newDims == heap_->dims)) {
        // Re-layout into the grown shape: default-fill, then move each old
        // element from its old column-major slot to its new one.
        keel::Array<keel::Arc<ObjectState>> neu(newDims.numel(), heap_->alloc);
        keel::Arc<ObjectState> fillState = sharedOf(fill);
        for (auto &s : neu)
            s = indep(fillState);
        keel::usize oldStr[Dims::kMaxRank];
        keel::usize newStr[Dims::kMaxRank];
        computeStridesColMajor(heap_->dims, oldStr);
        computeStridesColMajor(newDims, newStr);
        const keel::usize oldN = heap_->objStates.size();
        for (keel::usize k = 0; k < oldN; ++k) {
            keel::usize newLin = 0;
            for (keel::i32 d = 0; d < curNd; ++d)
                newLin += ((k / oldStr[d]) % heap_->dims.dim(d)) * newStr[d];
            neu[newLin] = keel::move(heap_->objStates[k]);
        }
        heap_->objStates = keel::move(neu);
        heap_->dims = newDims;
    }

    if (ntargets == 0)
        return;
    keel::usize str[Dims::kMaxRank];
    computeStridesColMajor(heap_->dims, str);
    const keel::i32 pnd = keel::as<keel::i32>(perDim.size());
    keel::SmallArray<keel::usize, Dims::kMaxRank> counts(keel::as<keel::usize>(pnd), mr);
    for (keel::i32 d = 0; d < pnd; ++d)
        counts[keel::as<keel::usize>(d)] = perDim[keel::as<keel::usize>(d)].size();
    Dims iter(counts.data(), pnd);
    keel::SmallArray<keel::usize, Dims::kMaxRank> coords(keel::as<keel::usize>(pnd), keel::usize{0}, mr);
    keel::usize k = 0;
    do {
        keel::usize lin = 0;
        for (keel::i32 d = 0; d < pnd; ++d)
            lin += perDim[keel::as<keel::usize>(d)][coords[keel::as<keel::usize>(d)]] * str[d];
        heap_->objStates[lin] = rhsSlot(k++);
    } while (incrementCoords(coords.data(), iter));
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

keel::usize Value::deepBytes() const
{
    // Structs/cells have no flat buffer (rawBytes() == 0), so their reported
    // size must be the sum of everything they contain, recursively, plus
    // their own schema — mirroring MATLAB's whos.
    if (isStruct()) {
        // Field names are the struct's own metadata, stored once for the
        // whole array.
        keel::usize total = 0;
        const auto order = fieldNamesInOrder();
        for (const auto &nm : order)
            total += nm.size();
        const keel::usize n = numel();
        const bool arr = isStructArray();
        for (keel::usize e = 0; e < n; ++e) {
            const auto &fm = arr ? structArrayElem(e) : structFields();
            for (const auto &nm : order) {
                if (const Value *vp = fm.get(nm))
                    total += vp->deepBytes();
            }
        }
        return total;
    }
    if (isCell()) {
        keel::usize total = 0;
        const keel::usize n = numel();
        for (keel::usize i = 0; i < n; ++i)
            total += cellAt(i).deepBytes();
        return total;
    }
    return rawBytes();
}

const keel::f64 *Value::doubleData() const
{
    if (heap_ == nullptr)
        return &scalar_;
    if (isTag())
        throw numkit::Error("Not a double array");
    if (heap_->type != ValueType::DOUBLE)
        throw numkit::Error("Not a double array");
    return heap_->buffer ? heap_->buffer->as<keel::f64>() : nullptr;
}
const keel::u8 *Value::logicalData() const
{
    if (heap_ == logicalTrueTag()) {
        static const keel::u8 t = 1;
        return &t;
    }
    if (heap_ == logicalFalseTag()) {
        static const keel::u8 f = 0;
        return &f;
    }
    if (!isHeap() || heap_->type != ValueType::LOGICAL)
        throw numkit::Error("Not a logical array");
    return heap_->buffer ? heap_->buffer->as<keel::u8>() : nullptr;
}
const char *Value::charData() const
{
    if (!isHeap() || heap_->type != ValueType::CHAR)
        throw numkit::Error("Not a char array");
    return heap_->buffer ? heap_->buffer->as<char>() : nullptr;
}
keel::f64 Value::toScalar() const
{
    if (heap_ == nullptr)
        return scalar_;
    if (heap_ == logicalTrueTag())
        return 1.0;
    if (heap_ == logicalFalseTag())
        return 0.0;
    if (isHeap() && heap_->type == ValueType::OBJECT && heap_->dims.isScalar()) {
        const auto *st = objectStateConst();
        if (st && st->native)
            return st->native->asDouble();
    }
    if (!isHeap() || !heap_->buffer)
        throw numkit::Error(
            keel::format_small<96>("Cannot convert {} to scalar", mtypeName(type())).c_str());
    auto *h = heap_;
    if (h->type == ValueType::DOUBLE && h->dims.isScalar())
        return *h->buffer->as<keel::f64>();
    if (h->type == ValueType::COMPLEX && h->dims.isScalar()) {
        auto c = *h->buffer->as<keel::c64>();
        if (c.imag() != 0.0)
            throw numkit::Error(
                "Cannot convert complex with nonzero imaginary part to double scalar");
        return c.real();
    }
    if (h->type == ValueType::LOGICAL && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::u8>();
    if (h->type == ValueType::CHAR && h->dims.isScalar())
        return (keel::f64) (keel::u8) *h->buffer->as<char>();
    if (h->type == ValueType::SINGLE && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::f32>();
    if (h->type == ValueType::INT8 && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::i8>();
    if (h->type == ValueType::INT16 && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::i16>();
    if (h->type == ValueType::INT32 && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::i32>();
    if (h->type == ValueType::INT64 && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::i64>();
    if (h->type == ValueType::UINT8 && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::u8>();
    if (h->type == ValueType::UINT16 && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::u16>();
    if (h->type == ValueType::UINT32 && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::u32>();
    if (h->type == ValueType::UINT64 && h->dims.isScalar())
        return (keel::f64) *h->buffer->as<keel::u64>();
    if (h->type == ValueType::OBJECT && h->dims.isScalar()) {
        const auto *st = objectStateConst();
        if (st && st->native)
            return st->native->asDouble();
    }
    throw numkit::Error(
        keel::format_small<96>("Cannot convert {} to scalar", mtypeName(type())).c_str());
}
bool Value::toBool() const
{
    // MATLAB: a NaN in a conditional ("if"/"while"/logical()) is an error,
    // "NaN values cannot be converted to logicals." — NOT silently true/false.
    auto nanErr = [] {
        throw numkit::Error("NaN values cannot be converted to logicals.");
    };
    if (heap_ == nullptr) {
        if (keel::is_nan(scalar_))
            nanErr();
        return scalar_ != 0.0;
    }
    if (heap_ == logicalTrueTag())
        return true;
    if (heap_ == logicalFalseTag())
        return false;
    if (heap_ == emptyTag() || heap_ == deletedTag())
        throw numkit::Error("Cannot convert empty to bool");
    auto *h = heap_;
    if (h->type == ValueType::LOGICAL && h->dims.isScalar() && h->buffer)
        return *h->buffer->as<keel::u8>() != 0;
    if (h->type == ValueType::DOUBLE && h->dims.isScalar() && h->buffer) {
        keel::f64 v = *h->buffer->as<keel::f64>();
        if (keel::is_nan(v))
            nanErr();
        return v != 0.0;
    }
    if (h->type == ValueType::COMPLEX && h->dims.isScalar() && h->buffer) {
        auto c = *h->buffer->as<keel::c64>();
        if (keel::is_nan(c.real()) || keel::is_nan(c.imag()))
            nanErr();
        return c.real() != 0.0 || c.imag() != 0.0;
    }
    if (h->type == ValueType::DOUBLE && h->buffer) {
        const keel::f64 *dd = h->buffer->as<keel::f64>();
        keel::usize n = h->dims.numel();
        bool hasZero = false;
        for (keel::usize i = 0; i < n; ++i) {
            if (keel::is_nan(dd[i])) // scan all — `if [0 NaN]` errors in MATLAB
                nanErr();
            if (dd[i] == 0.0)
                hasZero = true;
        }
        return n > 0 && !hasZero;
    }
    if (h->type == ValueType::LOGICAL && h->buffer) {
        const keel::u8 *ld = h->buffer->as<keel::u8>();
        keel::usize n = h->dims.numel();
        for (keel::usize i = 0; i < n; ++i)
            if (!ld[i])
                return false;
        return n > 0;
    }
    if (h->type == ValueType::COMPLEX && h->buffer) {
        const keel::c64 *cd = h->buffer->as<keel::c64>();
        keel::usize n = h->dims.numel();
        bool hasZero = false;
        for (keel::usize i = 0; i < n; ++i) {
            if (keel::is_nan(cd[i].real()) || keel::is_nan(cd[i].imag()))
                nanErr();
            if (cd[i].real() == 0.0 && cd[i].imag() == 0.0)
                hasZero = true;
        }
        return n > 0 && !hasZero;
    }
    // Any other numeric type (single / int* / uint* / char): scalar → nonzero,
    // array → ALL elements nonzero, matching MATLAB's `if`/`while`
    // scalar-context truth (same rule as the DOUBLE path above). Without
    // this, `if uint8(...)`, `if single(...)`, even `if int8(5)` threw.
    if (h->buffer
        && (isIntegerType(h->type) || h->type == ValueType::SINGLE
            || h->type == ValueType::CHAR)) {
        keel::usize n = h->dims.numel();
        bool hasZero = false;
        for (keel::usize i = 0; i < n; ++i) {
            keel::f64 v = elemAsDouble(i);
            if (keel::is_nan(v))
                nanErr();
            if (v == 0.0)
                hasZero = true;
        }
        return n > 0 && !hasZero;
    }
    throw numkit::Error(
        keel::format_small<96>("Cannot convert {} to bool", mtypeName(type())).c_str());
}
keel::StringRef Value::asStringRef() const
{
    if (isHeap() && heap_->type == ValueType::CHAR) {
        if (heap_->buffer)
            return keel::StringRef(heap_->buffer->as<char>(),
                                   heap_->dims.numel());
        return {}; // empty string (1x0 char)
    }
    if (isHeap() && heap_->type == ValueType::STRING) {
        if (heap_->cellData && !heap_->cellData->empty())
            return (*heap_->cellData)[0].asStringRef();
        return {};
    }
    if (isHeap() && heap_->type == ValueType::FUNC_HANDLE && heap_->funcName)
        return heap_->funcName->as_ref();
    throw numkit::Error("Not a char array");
}
keel::String Value::toString(keel::Allocator *alloc) const
{
    return keel::String(asStringRef(), alloc);
}
keel::StringRef Value::funcHandleNameRef() const
{
    if (isHeap() && heap_->funcName)
        return heap_->funcName->as_ref();
    return {};
}
keel::String Value::funcHandleName(keel::Allocator *alloc) const
{
    return keel::String(funcHandleNameRef(), alloc);
}
keel::StringRef Value::funcHandleSourceRef() const
{
    if (isHeap() && heap_->funcSource)
        return heap_->funcSource->as_ref();
    return {};
}
keel::String Value::funcHandleSource(keel::Allocator *alloc) const
{
    return keel::String(funcHandleSourceRef(), alloc);
}
void Value::setFuncHandleSource(keel::StringRef source)
{
    if (!isHeap()) return;
    detach();
    heap_->allocDelete(heap_->funcSource);
    heap_->funcSource = heap_->allocNew<keel::String>(source, heap_->alloc);
}
keel::usize Value::funcHandleCaptureCount() const
{
    if (isHeap() && heap_->type == ValueType::FUNC_HANDLE && heap_->cellData)
        return heap_->cellData->size();
    return 0;
}
const Value &Value::funcHandleCapture(keel::usize i) const
{
    if (!isHeap() || heap_->type != ValueType::FUNC_HANDLE || !heap_->cellData
        || i >= heap_->cellData->size())
        throw numkit::Error("funcHandleCapture: index out of range");
    return (*heap_->cellData)[i];
}
void Value::setFuncHandleCaptures(const Value *captures, keel::usize count)
{
    if (!isHeap() || heap_->type != ValueType::FUNC_HANDLE)
        return;
    detach();
    heap_->allocDelete(heap_->cellData);
    if (count > 0 && captures) {
        heap_->cellData = heap_->allocNew<keel::Array<Value>>(
            keel::ArrayRef<Value>(captures, count), heap_->alloc);
    }
}

const keel::c64 *Value::complexData() const
{
    if (!isHeap() || heap_->type != ValueType::COMPLEX)
        throw numkit::Error("Not a complex array");
    return heap_->buffer ? heap_->buffer->as<keel::c64>() : nullptr;
}
keel::c64 Value::toComplex() const
{
    if (heap_ == nullptr)
        return keel::c64(scalar_, 0.0);
    if (heap_ == logicalTrueTag())
        return keel::c64(1.0, 0.0);
    if (heap_ == logicalFalseTag())
        return keel::c64(0.0, 0.0);
    if (!isHeap() || !heap_->buffer)
        throw numkit::Error("Cannot convert to complex");
    if (heap_->type == ValueType::COMPLEX && heap_->dims.isScalar())
        return *heap_->buffer->as<keel::c64>();
    if (heap_->dims.isScalar() && (isNumeric() || isLogical() || isChar()))
        return keel::c64(toScalar(), 0.0);
    throw numkit::Error("Cannot convert to complex");
}
keel::c64 Value::complexElem(keel::usize i) const
{
    if (i >= numel())
        throw numkit::Error("keel::c64 index out of bounds");
    return complexData()[i];
}
keel::c64 Value::complexElem(keel::usize r, keel::usize c) const
{
    return complexData()[dims().sub2indChecked(r, c)];
}

keel::f64 *Value::doubleDataMut()
{
    if (heap_ == nullptr)
        return &scalar_;
    if (!isHeap() || heap_->type != ValueType::DOUBLE)
        throw numkit::Error("Not a double array");
    detach();
    return heap_->buffer ? heap_->buffer->as<keel::f64>() : nullptr;
}
keel::u8 *Value::logicalDataMut()
{
    if (!isHeap() || heap_->type != ValueType::LOGICAL)
        throw numkit::Error("Not a logical array");
    detach();
    return heap_->buffer ? heap_->buffer->as<keel::u8>() : nullptr;
}
char *Value::charDataMut()
{
    if (!isHeap() || heap_->type != ValueType::CHAR)
        throw numkit::Error("Not a char array");
    detach();
    return heap_->buffer ? heap_->buffer->as<char>() : nullptr;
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
keel::c64 *Value::complexDataMut()
{
    if (!isHeap() || heap_->type != ValueType::COMPLEX)
        throw numkit::Error("Not a complex array");
    detach();
    return heap_->buffer ? heap_->buffer->as<keel::c64>() : nullptr;
}

#define NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(CType, ConstFn, MutFn, VType, ErrLabel) \
    const CType *Value::ConstFn() const                                             \
    {                                                                               \
        if (!isHeap() || heap_->type != ValueType::VType)                           \
            throw numkit::Error("Not a " ErrLabel " array");                   \
        return heap_->buffer ? heap_->buffer->as<CType>()    \
                             : nullptr;                                             \
    }                                                                               \
    CType *Value::MutFn()                                                           \
    {                                                                               \
        if (!isHeap() || heap_->type != ValueType::VType)                           \
            throw numkit::Error("Not a " ErrLabel " array");                   \
        detach();                                                                   \
        return heap_->buffer ? heap_->buffer->as<CType>()          \
                             : nullptr;                                             \
    }

NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::f32,    singleData, singleDataMut, SINGLE, "single")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::i8,   int8Data,   int8DataMut,   INT8,   "int8")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::i16,  int16Data,  int16DataMut,  INT16,  "int16")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::i32,  int32Data,  int32DataMut,  INT32,  "int32")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::i64,  int64Data,  int64DataMut,  INT64,  "int64")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::u8,  uint8Data,  uint8DataMut,  UINT8,  "uint8")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::u16, uint16Data, uint16DataMut, UINT16, "uint16")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::u32, uint32Data, uint32DataMut, UINT32, "uint32")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::u64, uint64Data, uint64DataMut, UINT64, "uint64")

#undef NUMKIT_DEFINE_TYPED_DATA_ACCESSORS

void Value::promoteToComplex(keel::Allocator *mr)
{
    ValueType t = type();
    if (t == ValueType::COMPLEX)
        return;
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE)
        throw numkit::Error("Can only promote double or single to complex");
    keel::usize n = numel();
    if (heap_ == nullptr) {
        keel::f64 v = scalar_;
        *this = complexScalar(keel::c64(v, 0.0), mr);
        return;
    }
    if (!isHeap())
        throw numkit::Error("Cannot promote to complex");
    detach(); // COW: ensure we have our own copy before mutating
    if (!mr)
        mr = heap_->alloc;
    auto *newBuf = DataBuffer::create(n * sizeof(keel::c64), mr);
    keel::c64 *dst = newBuf->as<keel::c64>();
    if (n > 0 && heap_->buffer) {
        if (t == ValueType::SINGLE) {
            const keel::f32 *src = heap_->buffer->as<keel::f32>();
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = keel::c64(keel::as<keel::f64>(src[i]), 0.0);
        } else {
            const keel::f64 *src = heap_->buffer->as<keel::f64>();
            for (keel::usize i = 0; i < n; ++i)
                dst[i] = keel::c64(src[i], 0.0);
        }
    }
    if (heap_->buffer && heap_->buffer->release())
        DataBuffer::destroy(heap_->buffer);
    heap_->buffer = newBuf;
    heap_->type = ValueType::COMPLEX;
    if (t == ValueType::SINGLE)
        heap_->isSingleComplex = true;
}

keel::f64 Value::operator()(keel::usize i) const
{
    if (i >= numel())
        throw numkit::Error("Index out of bounds");
    return doubleData()[i];
}
keel::f64 Value::operator()(keel::usize r, keel::usize c) const
{
    return doubleData()[dims().sub2indChecked(r, c)];
}
keel::f64 Value::operator()(keel::usize r, keel::usize c, keel::usize p) const
{
    return doubleData()[dims().sub2indChecked(r, c, p)];
}
keel::f64 &Value::elem(keel::usize i)
{
    if (i >= numel())
        throw numkit::Error("Index out of bounds");
    return doubleDataMut()[i];
}
keel::f64 &Value::elem(keel::usize r, keel::usize c)
{
    return doubleDataMut()[dims().sub2indChecked(r, c)];
}
keel::f64 &Value::elem(keel::usize r, keel::usize c, keel::usize p)
{
    return doubleDataMut()[dims().sub2indChecked(r, c, p)];
}

char Value::charElem(keel::usize i) const
{
    if (i >= numel())
        throw numkit::Error("Char index out of bounds");
    return charData()[i];
}
char &Value::charElemMut(keel::usize i)
{
    if (i >= numel())
        throw numkit::Error("Char index out of bounds");
    return charDataMut()[i];
}

keel::String Value::charRow(keel::usize r, keel::Allocator *alloc) const
{
    if (type() != ValueType::CHAR)
        throw numkit::Error("charRow: value is not a char array");
    auto &d = dims();
    if (r >= d.rows())
        throw numkit::Error("charRow: row index out of bounds");
    const char *cd = charData();
    keel::usize R = d.rows(), C = d.cols();
    keel::String s = keel::String::with_capacity(C, alloc);
    for (keel::usize c = 0; c < C; ++c)
        s.push_back(cd[c * R + r]);
    return s;
}

void Value::resize(keel::usize newRows, keel::usize newCols, keel::Allocator *mr)
{
    if (heap_ == nullptr) {
        keel::f64 v = scalar_;
        HeapGuard h(HeapObject::create(mr));
        h->type = ValueType::DOUBLE;
        h->dims = {1, 1};
        h->buffer = DataBuffer::create(sizeof(keel::f64), h->alloc);
        *h->buffer->as<keel::f64>() = v;
        heap_ = h.release();
    }
    if (heap_ == emptyTag() || heap_ == deletedTag()) {
        *this = matrix(newRows, newCols, ValueType::DOUBLE, mr);
        return;
    }
    if (!isHeap()) {
        bool lv = isLogicalTrue();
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
        if (heap_->cellData) {
            auto &dst = *grown.heap_->cellData;
            const auto &src = *heap_->cellData;
            for (keel::usize c = 0; c < cc; ++c)
                for (keel::usize r = 0; r < cr; ++r)
                    dst[c * newRows + r] = src[c * oldR + r];
        }
        *this = keel::move(grown);
        return;
    }
    if (heap_->type == ValueType::STRUCT) {
        Value grown = Value::structArray(newRows, newCols, mr);
        if (heap_->fieldOrder && grown.heap_->fieldOrder)
            *grown.heap_->fieldOrder = heap_->fieldOrder->clone(grown.heap_->alloc);
        if (heap_->structArray) {
            auto &dst = *grown.heap_->structArray;
            const auto &src = *heap_->structArray;
            auto *cmr = grown.heap_->alloc;
            for (keel::usize c = 0; c < cc; ++c)
                for (keel::usize r = 0; r < cr; ++r)
                    dst[c * newRows + r] = src[c * oldR + r].clone(cmr);
            if (heap_->fieldOrder) {
                for (keel::usize i = 0; i < dst.size(); ++i)
                    for (const auto &fn : *heap_->fieldOrder)
                        if (!dst[i].contains(fn))
                            dst[i].put(fn.clone(cmr), Value::matrix(0, 0, ValueType::DOUBLE, cmr));
            }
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
    if (nb > 0) {
        // CHAR arrays fill with spaces; everything else with zeros
        keel::u8 fill = (heap_->type == ValueType::CHAR) ? keel::as<keel::u8>(' ') : keel::u8{0};
        keel::mem_set(nb2->data(), fill, nb);
    }
    if (heap_->buffer && nb2 && cr > 0 && cc > 0) {
        const char *s = heap_->buffer->as<char>();
        char *d = nb2->as<char>();
        for (keel::usize c = 0; c < cc; ++c)
            keel::mem_copy(d + c * newRows * es, s + c * oldR * es, cr * es);
    }
    if (heap_->buffer && heap_->buffer->release())
        DataBuffer::destroy(heap_->buffer);
    heap_->buffer = nb2;
    heap_->dims = {newRows, newCols};
    heap_->appendCapacity = 0;
}

void Value::resize3d(keel::usize nr, keel::usize nc, keel::usize np, keel::Allocator *mr)
{
    if (np <= 1 && (!isHeap() || heap_->dims.ndim() <= 2)) {
        resize(nr, nc, mr);
        return;
    }
    if (heap_ == nullptr) {
        keel::f64 v = scalar_;
        HeapGuard h(HeapObject::create(mr));
        h->type = ValueType::DOUBLE;
        h->dims = {1, 1};
        h->buffer = DataBuffer::create(sizeof(keel::f64), h->alloc);
        *h->buffer->as<keel::f64>() = v;
        heap_ = h.release();
    }
    if (heap_ == emptyTag() || heap_ == deletedTag()) {
        *this = matrix3d(nr, nc, np, ValueType::DOUBLE, mr);
        return;
    }
    if (!isHeap()) {
        bool lv = isLogicalTrue();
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
        if (heap_->cellData) {
            auto &dst = *grown.heap_->cellData;
            const auto &src = *heap_->cellData;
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
    if (nb > 0) {
        keel::u8 fill = (heap_->type == ValueType::CHAR) ? keel::as<keel::u8>(' ') : keel::u8{0};
        keel::mem_set(nb2->data(), fill, nb);
    }
    if (heap_->buffer && nb2 && cr > 0 && cc > 0 && cp > 0) {
        const char *s = heap_->buffer->as<char>();
        char *d = nb2->as<char>();
        for (keel::usize p = 0; p < cp; ++p)
            for (keel::usize c = 0; c < cc; ++c)
                keel::mem_copy(d + (p * nr * nc + c * nr) * es,
                               s + (p * oR * oC + c * oR) * es,
                               cr * es);
    }
    if (heap_->buffer && heap_->buffer->release())
        DataBuffer::destroy(heap_->buffer);
    heap_->buffer = nb2;
    heap_->dims = (np <= 1) ? Dims{nr, nc} : Dims{nr, nc, np};
    heap_->appendCapacity = 0;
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
        HeapGuard h(HeapObject::create(mr));
        h->type = ValueType::DOUBLE;
        h->dims = {1, 1};
        h->buffer = DataBuffer::create(sizeof(keel::f64), h->alloc);
        *h->buffer->as<keel::f64>() = v;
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
        bool lv = isLogicalTrue();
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
        if (commonTotal > 0 && heap_->cellData) {
            auto &dst = *newArr.heap_->cellData;
            const auto &src = *heap_->cellData;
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
    if (nb > 0) {
        const keel::u8 fill = (t == ValueType::CHAR) ? keel::as<keel::u8>(' ') : keel::u8{0};
        keel::mem_set(nb2->data(), fill, nb);
    }
    if (heap_->buffer && nb2 && commonTotal > 0) {
        const char *src = heap_->buffer->as<char>();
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
    if (heap_->buffer && heap_->buffer->release())
        DataBuffer::destroy(heap_->buffer);
    heap_->buffer = nb2;
    heap_->dims = newD;
    heap_->appendCapacity = 0;
}

void Value::ensureSize(keel::usize idx, keel::Allocator *mr)
{
    if (heap_ == emptyTag() || heap_ == deletedTag() || (heap_ == nullptr && idx > 0)) {
        keel::f64 old = (heap_ == nullptr) ? scalar_ : 0.0;
        *this = matrix(1, idx + 1, ValueType::DOUBLE, mr);
        if (old != 0.0)
            heap_->buffer->as<keel::f64>()[0] = old;
        return;
    }
    if (isLogicalScalar() && idx > 0) {
        const bool old = isLogicalTrue();
        *this = matrix(1, idx + 1, ValueType::LOGICAL, mr);
        if (old)
            heap_->buffer->as<keel::u8>()[0] = 1;
        return;
    }
    keel::usize need = idx + 1;
    if (need > numel()) {
        bool isColVec = (dims().cols() == 1 && dims().rows() > 1);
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
        HeapGuard h(HeapObject::create(mr));
        h->type = ValueType::DOUBLE;
        h->dims = {1, 1};
        h->buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->appendCapacity = cap;
        keel::f64 *d = h->buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = v;
        heap_ = h.release();
        return;
    }

    // Inline scalar → promote to a 2-element heap double with headroom.
    if (heap_ == nullptr) {
        keel::f64 old = scalar_;
        keel::usize cap = keel::max(keel::usize(8), newN * 2);
        HeapGuard h(HeapObject::create(mr));
        h->type = ValueType::DOUBLE;
        h->dims = {1, newN};
        h->buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->appendCapacity = cap;
        keel::f64 *d = h->buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = old;
        d[1] = v;
        heap_ = h.release();
        return;
    }
    if (!isHeap())
        throw numkit::Error("Cannot append");
    detach();
    if (!mr)
        mr = heap_->alloc;
    keel::usize cap = heap_->appendCapacity;
    if (!cap && heap_->buffer)
        cap = heap_->buffer->bytes() / sizeof(keel::f64);
    if (newN <= cap && heap_->buffer) {
        heap_->buffer->as<keel::f64>()[oldN] = v;
        heap_->dims = {1, newN};
        return;
    }
    keel::usize nc = keel::max(newN, cap * 2);
    if (nc < 8)
        nc = 8;
    auto *nb = DataBuffer::create(nc * sizeof(keel::f64), mr);
    keel::f64 *d = nb->as<keel::f64>();
    keel::zero_n(d, nc);
    if (oldN > 0 && heap_->buffer)
        keel::copy_n(heap_->buffer->as<keel::f64>(), oldN, d);
    d[oldN] = v;
    if (heap_->buffer && heap_->buffer->release())
        DataBuffer::destroy(heap_->buffer);
    heap_->buffer = nb;
    heap_->dims = {1, newN};
    heap_->appendCapacity = nc;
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
        HeapGuard h(HeapObject::create(mr));
        h->type = ValueType::DOUBLE;
        h->dims = {newN, 1};
        h->buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->appendCapacity = cap;
        keel::f64 *d = h->buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = v;
        heap_ = h.release();
        return;
    }
    if (heap_ == nullptr) {
        keel::f64 old = scalar_;
        keel::usize cap = keel::max(keel::usize(8), newN * 2);
        HeapGuard h(HeapObject::create(mr));
        h->type = ValueType::DOUBLE;
        h->dims = {newN, 1};
        h->buffer = DataBuffer::create(cap * sizeof(keel::f64), h->alloc);
        h->appendCapacity = cap;
        keel::f64 *d = h->buffer->as<keel::f64>();
        keel::mem_zero(d, cap * sizeof(keel::f64));
        d[0] = old;
        d[1] = v;
        heap_ = h.release();
        return;
    }
    if (!isHeap())
        throw numkit::Error("Cannot append");
    detach();
    if (!mr)
        mr = heap_->alloc;
    keel::usize cap = heap_->appendCapacity;
    if (!cap && heap_->buffer)
        cap = heap_->buffer->bytes() / sizeof(keel::f64);
    if (newN <= cap && heap_->buffer) {
        heap_->buffer->as<keel::f64>()[oldN] = v;
        heap_->dims = {newN, 1};
        return;
    }
    keel::usize nc = keel::max(newN, cap * 2);
    if (nc < 8)
        nc = 8;
    auto *nb = DataBuffer::create(nc * sizeof(keel::f64), mr);
    keel::f64 *d = nb->as<keel::f64>();
    keel::zero_n(d, nc);
    if (oldN > 0 && heap_->buffer)
        keel::copy_n(heap_->buffer->as<keel::f64>(), oldN, d);
    d[oldN] = v;
    if (heap_->buffer && heap_->buffer->release())
        DataBuffer::destroy(heap_->buffer);
    heap_->buffer = nb;
    heap_->appendCapacity = nc;
    heap_->dims = {newN, 1};
}

Value &Value::cellAt(keel::usize i)
{
    if (!isHeap() || !heap_->cellData)
        throw numkit::Error("Not a cell");
    if (i >= heap_->cellData->size())
        throw numkit::Error("Cell index out of bounds");
    detach(); // COW: ensure we have our own copy before mutation
    return (*heap_->cellData)[i];
}
const Value &Value::cellAt(keel::usize i) const
{
    if (!isHeap() || !heap_->cellData)
        throw numkit::Error("Not a cell");
    if (i >= heap_->cellData->size())
        throw numkit::Error("Cell index out of bounds");
    return (*heap_->cellData)[i];
}
keel::Array<Value> &Value::cellDataVec()
{
    if (!isHeap() || !heap_->cellData)
        throw numkit::Error("Not a cell");
    detach(); // COW
    return *heap_->cellData;
}
const keel::Array<Value> &Value::cellDataVec() const
{
    if (!isHeap() || !heap_->cellData)
        throw numkit::Error("Not a cell");
    return *heap_->cellData;
}

Value &Value::field(keel::StringRef n)
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray)
        throw numkit::Error("Not a struct");
    if (heap_->structArray->size() != 1)
        throw numkit::Error(
            keel::format_small<192>(
                "Cannot dot-index a non-scalar struct array directly; "
                "use s(i).{} or arrayfun.", n).c_str());
    detach();
    // BUG #15: append to insertion-order tracker BEFORE auto-create.
    auto &m = (*heap_->structArray)[0];
    if (Value *vp = m.get(n))
        return *vp;
    if (heap_->fieldOrder)
        heap_->fieldOrder->push_back(keel::String(n, heap_->alloc));
    return *m.try_insert(keel::String(n, heap_->alloc), Value()).value;
}
const Value &Value::field(keel::StringRef n) const
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray)
        throw numkit::Error("Not a struct");
    if (heap_->structArray->size() != 1)
        throw numkit::Error(
            keel::format_small<192>(
                "Cannot dot-index a non-scalar struct array directly; "
                "use s(i).{} or arrayfun.", n).c_str());
    const auto &m = (*heap_->structArray)[0];
    if (const Value *vp = m.get(n))
        return *vp;
    throw numkit::Error(keel::format_small<128>("Field not found: {}", n).c_str());
}
bool Value::hasField(keel::StringRef n) const
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray)
        return false;
    if (heap_->structArray->empty()) {
        if (heap_->fieldOrder) {
            for (const auto &f : *heap_->fieldOrder)
                if (f == n) return true;
        }
        return false;
    }
    return (*heap_->structArray)[0].contains(n);
}
keel::HashMap<keel::String, Value> &Value::structFields()
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray
        || heap_->structArray->size() != 1)
        throw numkit::Error("structFields() is only valid for a 1×1 struct");
    detach();
    return (*heap_->structArray)[0];
}
const keel::HashMap<keel::String, Value> &Value::structFields() const
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray
        || heap_->structArray->size() != 1)
        throw numkit::Error("structFields() is only valid for a 1×1 struct");
    return (*heap_->structArray)[0];
}

bool Value::isStructArray() const
{
    // Multi-element struct array (numel > 1). Single struct (numel == 1)
    // returns false to preserve existing call-site semantics that
    // distinguish "scalar struct" from "array".
    return isHeap() && heap_->type == ValueType::STRUCT && heap_->structArray
           && heap_->structArray->size() > 1;
}

void Value::growStructArrayTo(keel::usize idx, keel::Allocator *mr)
{
    if (!mr) {
        mr = (isHeap() && heap_->alloc) ? heap_->alloc
                                        : keel::default_allocator();
    }
    if (isEmpty() || !isHeap() || heap_->type != ValueType::STRUCT
        || !heap_->structArray) {
        *this = Value::structArray(0, 0, mr);
    }
    if (idx < numel())
        return;

    const keel::usize newSize = idx + 1;
    const bool isCol = (dims().cols() == 1 && dims().rows() > 1);
    const keel::usize newRows = isCol ? newSize : 1;
    const keel::usize newCols = isCol ? 1       : newSize;

    detach();
    const keel::usize oldSize = heap_->structArray->size();
    heap_->dims = Dims(newRows, newCols);
    if (!heap_->fieldOrder)
        heap_->fieldOrder = heap_->allocNew<keel::Array<keel::String>>(heap_->alloc);
    if (newSize > heap_->structArray->capacity())
        heap_->structArray->reserve(keel::max(newSize, heap_->structArray->capacity() * 2));
    for (keel::usize k = oldSize; k < newSize; ++k) {
        heap_->structArray->push_back(keel::HashMap<keel::String, Value>(heap_->alloc));
        auto &dst = heap_->structArray->back();
        for (const auto &fn : *heap_->fieldOrder)
            dst.try_insert(fn.clone(heap_->alloc), Value());
    }
}
keel::usize Value::growStructArrayND(const keel::usize *coords, keel::i32 nd,
                                keel::Allocator *mr)
{
    if (nd <= 0 || nd > Dims::kMaxRank)
        throw numkit::Error("struct-array subscript rank out of range");
    if (!mr) {
        mr = (isHeap() && heap_->alloc) ? heap_->alloc
                                        : keel::default_allocator();
    }
    if (isEmpty() || !isHeap() || heap_->type != ValueType::STRUCT
        || !heap_->structArray) {
        *this = Value::structArray(0, 0, mr);
    }

    const Dims oldD = dims();
    const keel::i32 oldNd = oldD.ndim();
    const keel::i32 newNd = keel::max(nd, oldNd);

    keel::usize need[Dims::kMaxRank];
    for (keel::i32 i = 0; i < newNd; ++i)
        need[i] = (i < oldNd) ? oldD.dim(i) : 1;
    bool grow = (newNd != oldNd);
    for (keel::i32 i = 0; i < nd; ++i)
        if (coords[i] + 1 > need[i]) {
            need[i] = coords[i] + 1;
            grow = true;
        }

    // Column-major linear index of `coords` within the (grown) shape.
    auto linearIn = [&](const keel::usize *dimsArr) {
        keel::usize lin = 0, stride = 1;
        for (keel::i32 i = 0; i < nd; ++i) {
            lin += coords[i] * stride;
            stride *= dimsArr[i];
        }
        return lin;
    };

    if (!grow)
        return linearIn(need); // `need` == current dims here

    // Build a fresh struct heap with the N-D shape `need` and copy the
    // existing elements to their column-major positions in the new shape.
    const keel::usize newTotal = checkedMulDims(need, newNd);

    Value grown;
    {
        HeapGuard h(HeapObject::create(mr));
        h->type = ValueType::STRUCT;
        h->dims = Dims(need, newNd);
        h->structArray = h->allocNew<keel::Array<keel::HashMap<keel::String, Value>>>(h->alloc);
        h->structArray->reserve(newTotal);
        for (keel::usize i = 0; i < newTotal; ++i)
            h->structArray->push_back(keel::HashMap<keel::String, Value>(h->alloc));
        h->fieldOrder = h->allocNew<keel::Array<keel::String>>(h->alloc);
        grown.heap_ = h.release();
    }
    keel::usize oldStride[Dims::kMaxRank], newStride[Dims::kMaxRank];
    keel::usize s = 1;
    for (keel::i32 i = 0; i < oldNd; ++i) { oldStride[i] = s; s *= oldD.dim(i); }
    s = 1;
    for (keel::i32 i = 0; i < newNd; ++i) { newStride[i] = s; s *= need[i]; }
    const keel::usize oldTotal = numel();
    const Value &self = *this; // read via const → no spurious COW detach of the discarded array
    for (keel::usize lin = 0; lin < oldTotal; ++lin) {
        keel::usize rem = lin, newLin = 0;
        for (keel::i32 i = 0; i < oldNd; ++i) {
            keel::usize c = (rem / oldStride[i]) % oldD.dim(i);
            newLin += c * newStride[i];
        }
        grown.structArrayElem(newLin) = self.structArrayElem(lin).clone(grown.heap_->alloc);
    }
    if (isHeap() && heap_->fieldOrder && grown.heap_ && grown.heap_->fieldOrder) {
        *grown.heap_->fieldOrder = heap_->fieldOrder->clone(grown.heap_->alloc);
        for (keel::usize k = 0; k < newTotal; ++k) {
            auto &dst = (*grown.heap_->structArray)[k];
            for (const auto &fn : *grown.heap_->fieldOrder)
                dst.try_insert(fn.clone(grown.heap_->alloc), Value());
        }
    }
    *this = keel::move(grown);
    return linearIn(need);
}

keel::usize Value::growCellTo(const keel::usize *coords, keel::i32 nd, keel::Allocator *mr)
{
    if (nd <= 0 || nd > Dims::kMaxRank)
        throw numkit::Error("cell subscript rank out of range");
    if (!mr) {
        mr = (isHeap() && heap_->alloc) ? heap_->alloc
                                        : keel::default_allocator();
    }
    if (isUnset() || isEmpty())
        *this = Value::cell(0, 0, mr);
    if (!isCell())
        throw numkit::Error("Cell contents indexing on a non-cell value");

    auto linearIn = [&](const Dims &d) {
        keel::usize lin = 0, stride = 1;
        for (keel::i32 i = 0; i < nd; ++i) {
            lin += coords[i] * stride;
            stride *= d.dim(i);
        }
        return lin;
    };

    if (nd == 1) {
        // 1-D: preserve row/column orientation, grow in-place (amortized O(1)).
        keel::usize i = coords[0];
        if (i >= numel()) {
            const bool isCol = (dims().cols() == 1 && dims().rows() > 1);
            detach();
            const keel::usize newSize = i + 1;
            heap_->dims = isCol ? Dims(newSize, 1) : Dims(1, newSize);
            if (newSize > heap_->cellData->capacity())
                heap_->cellData->reserve(keel::max(newSize, heap_->cellData->capacity() * 2));
            heap_->cellData->resize(newSize);
        }
        return i;
    }

    const Dims oldD = dims();
    const keel::i32 oldNd = oldD.ndim();
    const keel::i32 newNd = keel::max(nd, oldNd);
    keel::usize need[Dims::kMaxRank];
    for (keel::i32 i = 0; i < newNd; ++i)
        need[i] = (i < oldNd) ? oldD.dim(i) : 1;
    bool grow = (newNd != oldNd);
    for (keel::i32 i = 0; i < nd; ++i)
        if (coords[i] + 1 > need[i]) {
            need[i] = coords[i] + 1;
            grow = true;
        }
    if (!grow)
        return linearIn(oldD);

    // Rebuild via cellND (Value::resize delegates 2-D/3-D to the
    // buffer-only path which would corrupt a cell, so don't route through
    // it). Copy existing contents to their column-major positions.
    Value grown = Value::cellND(need, newNd, mr);
    keel::usize oldStride[Dims::kMaxRank], newStride[Dims::kMaxRank];
    keel::usize s = 1;
    for (keel::i32 i = 0; i < oldNd; ++i) { oldStride[i] = s; s *= oldD.dim(i); }
    s = 1;
    for (keel::i32 i = 0; i < newNd; ++i) { newStride[i] = s; s *= need[i]; }
    const keel::usize oldTotal = numel();
    const Value &self = *this; // read via const → no spurious COW detach
    for (keel::usize lin = 0; lin < oldTotal; ++lin) {
        keel::usize rem = lin, newLin = 0;
        for (keel::i32 i = 0; i < oldNd; ++i) {
            keel::usize c = (rem / oldStride[i]) % oldD.dim(i);
            newLin += c * newStride[i];
        }
        grown.cellAt(newLin) = self.cellAt(lin);
    }
    *this = keel::move(grown);
    return linearIn(dims());
}
keel::HashMap<keel::String, Value> &Value::structArrayElem(keel::usize i)
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray)
        throw numkit::Error("Not a struct");
    if (i >= heap_->structArray->size())
        throw numkit::Error("struct array index out of range");
    detach();
    return (*heap_->structArray)[i];
}
const keel::HashMap<keel::String, Value> &Value::structArrayElem(keel::usize i) const
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray)
        throw numkit::Error("Not a struct");
    if (i >= heap_->structArray->size())
        throw numkit::Error("struct array index out of range");
    return (*heap_->structArray)[i];
}

// ── BUG #15: insertion-order helpers ───────────────────────────
namespace {
inline void appendIfNew(keel::Array<keel::String> *order,
                        keel::StringRef name,
                        keel::Allocator *alloc)
{
    if (!order) return;
    for (const auto &n : *order)
        if (n == name) return;
    order->push_back(keel::String(name, alloc));
}

inline keel::FixedString<64> fmtGeneral(keel::f64 v) noexcept
{
    keel::FixedString<64> out;
    const keel::usize len = keel::format_f64_general(v, 6, false, out.inline_buffer(), 63);
    out.set_inline_size(len);
    return out;
}
} // namespace

void Value::setField(keel::usize linearIdx, keel::StringRef name, const Value &v)
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray)
        throw numkit::Error("Not a struct");
    if (linearIdx >= heap_->structArray->size())
        throw numkit::Error("struct array index out of range");
    detach();
    // After detach heap_ may differ; re-fetch via heap_.
    appendIfNew(heap_->fieldOrder, name, heap_->alloc);
    if (heap_->structArray->size() > 1) {
        for (keel::usize k = 0; k < heap_->structArray->size(); ++k) {
            if (k != linearIdx && !(*heap_->structArray)[k].contains(name))
                (*heap_->structArray)[k].put(keel::String(name, heap_->alloc), Value());
        }
    }
    if (Value *vp = (*heap_->structArray)[linearIdx].get(name))
        *vp = v;
    else
        (*heap_->structArray)[linearIdx].put(keel::String(name, heap_->alloc), v);
}

void Value::setFieldAll(keel::StringRef name, const Value &v)
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray)
        throw numkit::Error("Not a struct");
    detach();
    appendIfNew(heap_->fieldOrder, name, heap_->alloc);
    for (auto &m : *heap_->structArray) {
        if (Value *vp = m.get(name))
            *vp = v;
        else
            m.put(keel::String(name, heap_->alloc), v);
    }
}

void Value::removeField(keel::StringRef name)
{
    if (!isHeap() || heap_->type != ValueType::STRUCT || !heap_->structArray)
        return;
    detach();
    for (auto &m : *heap_->structArray)
        m.remove(name);
    if (heap_->fieldOrder) {
        auto &v = *heap_->fieldOrder;
        for (keel::usize i = 0; i < v.size(); ++i) {
            if (v[i] == name) {
                v.erase(i);
                break;
            }
        }
    }
}

keel::Array<keel::String> Value::fieldNamesInOrder(keel::Allocator *alloc) const
{
    keel::Allocator *dstAlloc = alloc ? alloc : keel::default_allocator();
    keel::Array<keel::String> out(dstAlloc);
    if (!isHeap() || heap_->type != ValueType::STRUCT) return out;
    if (heap_->fieldOrder && !heap_->fieldOrder->empty()) {
        out = heap_->fieldOrder->clone(dstAlloc);
        if (heap_->structArray && !heap_->structArray->empty()
            && (*heap_->structArray)[0].size() > out.size()) {
            keel::Array<keel::String> extra(dstAlloc);
            for (const auto &entry : (*heap_->structArray)[0]) {
                bool seen = false;
                for (const auto &existing : out) {
                    if (existing == entry.key) {
                        seen = true;
                        break;
                    }
                }
                if (!seen)
                    extra.push_back(entry.key.clone(dstAlloc));
            }
            keel::sort(extra);
            for (auto &e : extra)
                out.push_back(keel::move(e));
        }
        return out;
    }
    // Fallback: derive from element-0 map (alphabetical) for legacy
    // structs created via raw map insertion (no setField call).
    if (heap_->structArray && !heap_->structArray->empty()) {
        out.reserve((*heap_->structArray)[0].size());
        for (const auto &entry : (*heap_->structArray)[0])
            out.push_back(entry.key.clone(dstAlloc));
        keel::sort(out);
    }
    return out;
}

keel::String Value::debugString(keel::Allocator *alloc) const
{
    keel::String os(alloc);
    ValueType t = type();
    keel::format_into(os, "{} [{}x{}", mtypeName(t), dims().rows(), dims().cols());
    if (dims().is3D())
        keel::format_into(os, "x{}", dims().pages());
    os.push_back(']');
    if (t == ValueType::DOUBLE && numel() <= 20 && numel() > 0) {
        os.append(" = ");
        const keel::f64 *dd = doubleData();
        if (isScalar()) {
            os.append(fmtGeneral(dd[0]));
        } else {
            os.push_back('[');
            for (keel::usize i = 0; i < numel(); ++i) {
                if (i)
                    os.append(", ");
                os.append(fmtGeneral(dd[i]));
            }
            os.push_back(']');
        }
    }
    if (t == ValueType::COMPLEX && numel() <= 20 && numel() > 0 && isHeap() && heap_->buffer) {
        os.append(" = ");
        const keel::c64 *cd = complexData();
        if (isScalar()) {
            os.append(fmtGeneral(cd[0].real()));
            if (cd[0].imag() >= 0)
                os.push_back('+');
            os.append(fmtGeneral(cd[0].imag()));
            os.push_back('i');
        } else {
            os.push_back('[');
            for (keel::usize i = 0; i < numel(); ++i) {
                if (i)
                    os.append(", ");
                os.append(fmtGeneral(cd[i].real()));
                if (cd[i].imag() >= 0)
                    os.push_back('+');
                os.append(fmtGeneral(cd[i].imag()));
                os.push_back('i');
            }
            os.push_back(']');
        }
    }
    if (t == ValueType::LOGICAL && numel() > 0) {
        os.append(" = ");
        if (isScalar())
            os.append(toBool() ? "true" : "false");
        else if (isHeap() && heap_->buffer) {
            const keel::u8 *ld = logicalData();
            os.push_back('[');
            for (keel::usize i = 0; i < numel(); ++i) {
                if (i)
                    os.append(", ");
                os.push_back(ld[i] ? '1' : '0');
            }
            os.push_back(']');
        }
    }
    if (t == ValueType::CHAR && isHeap() && heap_->buffer)
        keel::format_into(os, " = '{}'", asStringRef());
    if (t == ValueType::STRING) {
        if (isScalar())
            keel::format_into(os, " = \"{}\"", asStringRef());
        else if (isHeap() && heap_->cellData) {
            os.append(" [");
            for (keel::usize i = 0; i < heap_->cellData->size() && i < 10; ++i) {
                if (i)
                    os.append(", ");
                keel::format_into(os, "\"{}\"", (*heap_->cellData)[i].asStringRef());
            }
            os.push_back(']');
        }
    }
    if (t == ValueType::FUNC_HANDLE)
        keel::format_into(os, " = @{}", funcHandleNameRef());
    if (t == ValueType::CELL && isHeap() && heap_->cellData) {
        os.append(" {");
        for (keel::usize i = 0; i < heap_->cellData->size() && i < 10; ++i) {
            if (i)
                os.append(", ");
            os.append((*heap_->cellData)[i].debugString());
        }
        if (heap_->cellData->size() > 10)
            os.append(", ...");
        os.push_back('}');
    }
    return os;
}

// ============================================================
// Display formatting
// ============================================================

static keel::String fmtDouble(keel::f64 v)
{
    if (keel::is_nan(v)) return keel::String::from("NaN");
    if (keel::is_inf(v)) return keel::String::from(v > 0 ? "Inf" : "-Inf");
    if (v == 0.0) return keel::String::from("0");
    // Integer check
    if (keel::abs(v) < 1e15 && v == keel::as<keel::f64>(keel::floor_i64(v)))
        return keel::format("{}", keel::as<keel::i64>(v));
    return keel::String::from(fmtGeneral(v));
}

static keel::String fmtComplex(const keel::c64 &c)
{
    keel::String os;
    if (c.real() != 0.0 || c.imag() == 0.0)
        os.append(fmtDouble(c.real()));
    if (c.imag() != 0.0) {
        if (c.real() != 0.0 && c.imag() > 0) os.append(" + ");
        else if (c.real() != 0.0 && c.imag() < 0) os.append(" - ");
        keel::f64 ai = keel::abs(c.imag());
        if (ai == 1.0) {
            os.push_back('i');
        } else {
            os.append(fmtDouble(ai));
            os.push_back('i');
        }
    }
    return os;
}

keel::String Value::formatDisplay(keel::StringRef name, keel::Allocator *alloc) const
{
    keel::String os(alloc);

    if (!name.empty())
        keel::format_into(os, "{} =\n", name);

    ValueType t = type();

    switch (t) {
    case ValueType::DOUBLE: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n", fmtDouble(toScalar()));
        } else if (isEmpty()) {
            os.append("     []\n");
        } else {
            auto &d = dims();
            const keel::usize R = d.rows(), C = d.cols();
            const keel::i32 nd = d.ndim();
            const keel::f64 *base0 = doubleData();
            forEachOuterPage(d, [&](keel::usize plin, const keel::usize *outerCoords) {
                if (nd >= 3) {
                    os.append("\n(:,:");
                    for (keel::i32 i = 2; i < nd; ++i)
                        keel::format_into(os, ",{}", outerCoords[i - 2] + 1);
                    os.append(") =\n\n");
                }
                const keel::f64 *page = base0 + plin * R * C;
                keel::Array<keel::String> cells(R * C);
                keel::SmallArray<keel::usize, 32> colWidth(C, keel::usize{0});
                for (keel::usize r = 0; r < R; ++r) {
                    for (keel::usize c = 0; c < C; ++c) {
                        keel::String cell = fmtDouble(page[c * R + r]);
                        colWidth[c] = keel::max(colWidth[c], cell.size());
                        cells[r * C + c] = keel::move(cell);
                    }
                }
                for (keel::usize r = 0; r < R; ++r) {
                    os.append("   ");
                    for (keel::usize c = 0; c < C; ++c) {
                        const keel::String &cell = cells[r * C + c];
                        keel::usize pad = colWidth[c] > cell.size()
                                         ? colWidth[c] - cell.size()
                                         : 0;
                        for (keel::usize i = 0; i < pad + 1; ++i) os.push_back(' ');
                        os.append(cell);
                    }
                    os.push_back('\n');
                }
            });
        }
        break;
    }
    case ValueType::CHAR: {
        auto &d = dims();
        if (d.rows() <= 1) {
            keel::format_into(os, "   '{}'\n", asStringRef());
        } else {
            for (keel::usize r = 0; r < d.rows(); ++r)
                keel::format_into(os, "   '{}'\n", charRow(r));
        }
        break;
    }
    case ValueType::STRING:
        if (isScalar()) {
            keel::format_into(os, "   \"{}\"\n", asStringRef());
        } else {
            auto &d = dims();
            keel::format_into(os, "  {}x{} string array\n", d.rows(), d.cols());
            for (keel::usize i = 0; i < numel() && i < 20; ++i)
                keel::format_into(os, "    \"{}\"\n", stringElemRef(i));
        }
        break;
    case ValueType::LOGICAL: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n", toBool() ? "1" : "0");
        } else {
            auto &d = dims();
            for (keel::usize p = 0; p < d.pages(); ++p) {
                if (d.is3D())
                    keel::format_into(os, "\n(:,:,{}) =\n\n", p + 1);
                for (keel::usize r = 0; r < d.rows(); ++r) {
                    os.append("   ");
                    for (keel::usize c = 0; c < d.cols(); ++c) {
                        keel::usize idx = d.is3D() ? (p * d.rows() * d.cols() + c * d.rows() + r)
                                              : d.sub2ind(r, c);
                        os.append(logicalData()[idx] ? " 1" : " 0");
                    }
                    os.push_back('\n');
                }
            }
        }
        break;
    }
    case ValueType::COMPLEX: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n", fmtComplex(toComplex()));
        } else {
            auto &d = dims();
            const keel::usize R = d.rows(), C = d.cols();
            keel::Array<keel::String> cells(R * C);
            keel::SmallArray<keel::usize, 32> colWidth(C, keel::usize{0});
            for (keel::usize r = 0; r < R; ++r) {
                for (keel::usize c = 0; c < C; ++c) {
                    keel::String cell = fmtComplex(complexElem(r, c));
                    colWidth[c] = keel::max(colWidth[c], cell.size());
                    cells[r * C + c] = keel::move(cell);
                }
            }
            for (keel::usize r = 0; r < R; ++r) {
                os.append("   ");
                for (keel::usize c = 0; c < C; ++c) {
                    const keel::String &cell = cells[r * C + c];
                    keel::usize pad = colWidth[c] > cell.size()
                                     ? colWidth[c] - cell.size()
                                     : 0;
                    for (keel::usize i = 0; i < pad + 1; ++i) os.push_back(' ');
                    os.append(cell);
                }
                os.push_back('\n');
            }
        }
        break;
    }
    case ValueType::SINGLE: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n", fmtGeneral(keel::as<keel::f64>(*singleData())));
        } else if (isEmpty()) {
            os.append("     []\n");
        } else {
            auto &d = dims();
            const keel::f32 *fd = singleData();
            for (keel::usize p = 0; p < d.pages(); ++p) {
                if (d.is3D())
                    keel::format_into(os, "\n(:,:,{}) =\n\n", p + 1);
                for (keel::usize r = 0; r < d.rows(); ++r) {
                    os.append("   ");
                    for (keel::usize c = 0; c < d.cols(); ++c) {
                        keel::usize idx = d.is3D() ? d.sub2ind(r, c, p) : d.sub2ind(r, c);
                        keel::format_into(os, " {}", fmtGeneral(keel::as<keel::f64>(fd[idx])));
                    }
                    os.push_back('\n');
                }
            }
        }
        break;
    }
    case ValueType::INT8:
    case ValueType::INT16:
    case ValueType::INT32:
    case ValueType::INT64:
    case ValueType::UINT8:
    case ValueType::UINT16:
    case ValueType::UINT32:
    case ValueType::UINT64: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n", keel::as<keel::i64>(toScalar()));
        } else if (isEmpty()) {
            os.append("     []\n");
        } else {
            auto &d = dims();
            for (keel::usize p = 0; p < d.pages(); ++p) {
                if (d.is3D())
                    keel::format_into(os, "\n(:,:,{}) =\n\n", p + 1);
                for (keel::usize r = 0; r < d.rows(); ++r) {
                    os.append("   ");
                    for (keel::usize c = 0; c < d.cols(); ++c) {
                        keel::usize idx = d.is3D() ? d.sub2ind(r, c, p) : d.sub2ind(r, c);
                        const void *raw = rawData();
                        keel::i64 val = 0;
                        switch (t) {
                        case ValueType::INT8:   val = static_cast<const keel::i8*>(raw)[idx]; break;
                        case ValueType::INT16:  val = static_cast<const keel::i16*>(raw)[idx]; break;
                        case ValueType::INT32:  val = static_cast<const keel::i32*>(raw)[idx]; break;
                        case ValueType::INT64:  val = static_cast<const keel::i64*>(raw)[idx]; break;
                        case ValueType::UINT8:  val = static_cast<const keel::u8*>(raw)[idx]; break;
                        case ValueType::UINT16: val = static_cast<const keel::u16*>(raw)[idx]; break;
                        case ValueType::UINT32: val = static_cast<const keel::u32*>(raw)[idx]; break;
                        case ValueType::UINT64: val = keel::as<keel::i64>(static_cast<const keel::u64*>(raw)[idx]); break;
                        default: break;
                        }
                        keel::format_into(os, " {}", val);
                    }
                    os.push_back('\n');
                }
            }
        }
        break;
    }
    case ValueType::STRUCT: {
        const auto names = fieldNamesInOrder();
        if (isStructArray()) {
            const auto &d = dims();
            keel::format_into(os, "  {}x{} struct array with fields:\n\n", d.rows(), d.cols());
            if (numel() > 0) {
                for (const auto &k : names)
                    keel::format_into(os, "    {}\n", k);
            }
        } else {
            os.append("  struct with fields:\n\n");
            if (numel() > 0) {
                const auto &m = structArrayElem(0);
                for (const auto &k : names) {
                    if (const Value *vp = m.get(k))
                        keel::format_into(os, "    {}: {}\n", k, vp->debugString());
                }
            }
        }
        break;
    }
    case ValueType::FUNC_HANDLE:
        keel::format_into(os, "   @{}\n", funcHandleNameRef());
        break;
    case ValueType::CELL: {
        auto &d = dims();
        keel::format_into(os, "  {{{}x{}", d.rows(), d.cols());
        if (d.is3D()) keel::format_into(os, "x{}", d.pages());
        os.append(" cell}\n");
        for (keel::usize i = 0; i < numel() && i < 20; ++i)
            keel::format_into(os, "    {{{}}}: {}\n", i + 1, cellAt(i).debugString());
        if (numel() > 20)
            keel::format_into(os, "    ... ({} more)\n", numel() - 20);
        break;
    }
    case ValueType::EMPTY:
        os.append("     []\n");
        break;
    default:
        keel::format_into(os, "   {}\n", debugString());
        break;
    }

    os.push_back('\n');
    return os;
}

} // namespace numkit