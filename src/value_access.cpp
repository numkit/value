#include "value_internal.hpp"
#include <numkit/value/sparse_ops.hpp>

namespace numkit {


// Read one element as double. COMPLEX / COMPLEX_SINGLE contribute real part.
keel::f64 elemAsDouble(const Value &v, keel::usize idx)
{
    if (v.isSparse()) {
        if (idx >= v.numel())
            throw numkit::Error("Index out of bounds");
        return SparseValueAccess::elemDouble(v, idx % v.dims().rows(), idx / v.dims().rows());
    }
    switch (v.type()) {
    case ValueType::DOUBLE:         return v.doubleData()[idx];
    case ValueType::LOGICAL:        return keel::as<keel::f64>(v.logicalData()[idx]);
    case ValueType::COMPLEX:        return v.complexData()[idx].real();
    case ValueType::COMPLEX_SINGLE: return keel::as<keel::f64>(v.complexSingleData()[idx].real());
    case ValueType::CHAR:
        return keel::as<keel::f64>(keel::as<keel::u8>(v.charData()[idx]));
    case ValueType::SINGLE:  return keel::as<keel::f64>(v.singleData()[idx]);
    case ValueType::INT8:    return keel::as<keel::f64>(v.int8Data()[idx]);
    case ValueType::INT16:   return keel::as<keel::f64>(v.int16Data()[idx]);
    case ValueType::INT32:   return keel::as<keel::f64>(v.int32Data()[idx]);
    case ValueType::INT64:   return keel::as<keel::f64>(v.int64Data()[idx]);
    case ValueType::UINT8:   return keel::as<keel::f64>(v.uint8Data()[idx]);
    case ValueType::UINT16:  return keel::as<keel::f64>(v.uint16Data()[idx]);
    case ValueType::UINT32:  return keel::as<keel::f64>(v.uint32Data()[idx]);
    case ValueType::UINT64:  return keel::as<keel::f64>(v.uint64Data()[idx]);
    case ValueType::OBJECT: {
        const auto *st = objects::stateAt(v, idx);
        if (st && st->native)
            return st->native->asDouble();
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as double from type '{}'",
                                   mtypeName(v.type())).c_str());
    }
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as double from type '{}'",
                                   mtypeName(v.type())).c_str());
    }
}

// ============================================================
// Type-preserving indexing
// ============================================================

// Helper: create a scalar Value of the same type as this array at linear index.
Value elemAt(const Value &v, keel::usize idx, keel::Allocator *mr)
{
    if (v.isSparse()) {
        if (idx >= v.numel())
            throw numkit::Error("Index out of bounds");
        const SparseData *sd = SparseValueAccess::constData(v);
        const keel::usize r = idx % v.dims().rows();
        const keel::usize c = idx / v.dims().rows();
        if (sd->isLogical())
            return Value::logicalScalar(SparseValueAccess::elemDouble(v, r, c) != 0.0, mr);
        if (sd->isComplex())
            return narrowComplex(Value::complexScalar(SparseValueAccess::elemComplex(v, r, c), mr), mr);
        return Value::scalar(SparseValueAccess::elemDouble(v, r, c), mr);
    }
    ValueType t = v.type();
    switch (t) {
    case ValueType::DOUBLE:
        return Value::scalar(v.doubleData()[idx], mr);
    case ValueType::COMPLEX:
        return narrowComplex(Value::complexScalar(v.complexData()[idx], mr), mr);
    case ValueType::COMPLEX_SINGLE:
        return narrowComplex(Value::complexSingleScalar(v.complexSingleData()[idx], mr), mr);
    case ValueType::LOGICAL:
        return Value::logicalScalar(v.logicalData()[idx] != 0, mr);
    case ValueType::CHAR: {
        const char ch = v.charData()[idx];
        return Value::fromString(keel::StringRef(&ch, 1), mr);
    }
    case ValueType::CELL:
        return cells::at(v, idx);
    case ValueType::OBJECT: {
        // Object-array element → a 1×1 scalar object (value/handle rule).
        keel::usize s = idx;
        return objects::gather(v, &s, Dims(1, 1), mr);
    }
    case ValueType::STRING:
        return strings::isMissing(v, idx)
            ? strings::missing(mr)
            : strings::scalar(strings::elemRef(v, idx), mr);
    case ValueType::STRUCT: {
        Value out = Value::structure(mr);
        HeapObject *oh = ValueInternalAccess::heap(out);
        HeapObject *vh = ValueInternalAccess::heap(v);
        oh->structs().fieldOrder = vh->structs().fieldOrder.clone(oh->alloc);
        oh->structs().elems[0] = vh->structs().elems[idx].clone(oh->alloc);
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
                       static_cast<const char *>(v.rawData()) + idx * es, es);
        return r;
    }
    default:
        throw numkit::Error(
            keel::format_small<96>("elemAt not supported for type '{}'", mtypeName(t)).c_str());
    }
}


template <class C, class RealT, ValueType TargetVT>
static Value narrowComplexTyped(Value v, const C *d, keel::Allocator *mr)
{
    const keel::usize n = v.numel();
    for (keel::usize i = 0; i < n; ++i)
        if (d[i].imag() != RealT{0}) return v;
    const Dims &dm = v.dims();
    const keel::i32 nd = dm.ndim();
    keel::usize dimsBuf[Dims::kMaxRank];
    for (keel::i32 i = 0; i < nd; ++i) dimsBuf[i] = dm.dim(i);
    Value r = Value::matrixNDUninit(dimsBuf, nd, TargetVT, mr);
    RealT *o = r.dataMut<RealT>();
    for (keel::usize i = 0; i < n; ++i) o[i] = d[i].real();
    return r;
}

// Narrow complex result with all-zero imaginary part back to real (DOUBLE/SINGLE).
Value narrowComplex(Value v, keel::Allocator *mr)
{
    if (v.type() == ValueType::COMPLEX)
        return narrowComplexTyped<keel::c64, keel::f64, ValueType::DOUBLE>(keel::move(v), v.complexData(), mr);
    if (v.type() == ValueType::COMPLEX_SINGLE)
        return narrowComplexTyped<keel::c32, keel::f32, ValueType::SINGLE>(keel::move(v), v.complexSingleData(), mr);
    return v;
}


const keel::f64 *Value::doubleData() const
{
    if (heap_ == nullptr)
        return &scalar_;
    if (isTag())
        throw numkit::Error("Not a double array");
    if (heap_->type != ValueType::DOUBLE || !heap_->isDense())
        throw numkit::Error("Not a double array");
    return heap_->dense().buffer ? heap_->dense().buffer->as<keel::f64>() : nullptr;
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
    if (!isHeap() || heap_->type != ValueType::LOGICAL || !heap_->isDense())
        throw numkit::Error("Not a logical array");
    return heap_->dense().buffer ? heap_->dense().buffer->as<keel::u8>() : nullptr;
}
const char *Value::charData() const
{
    if (!isHeap() || heap_->type != ValueType::CHAR || !heap_->isDense())
        throw numkit::Error("Not a char array");
    return heap_->dense().buffer ? heap_->dense().buffer->as<char>() : nullptr;
}
keel::f64 Value::toScalar() const
{
    if (heap_ == nullptr)
        return scalar_;
    if (heap_ == logicalTrueTag())
        return 1.0;
    if (heap_ == logicalFalseTag())
        return 0.0;
    if (isSparse()) {
        if (numel() != 1u)
            throw numkit::Error("Matrix must be scalar");
        return SparseValueAccess::elemDouble(*this, 0u, 0u);
    }
    if (isHeap() && heap_->type == ValueType::OBJECT && heap_->dims.isScalar()) {
        const auto *st = objects::stateConst(*this);
        if (st && st->native)
            return st->native->asDouble();
    }
    DataBuffer *buf = isHeap() ? heap_->denseBufferOrNull() : nullptr;
    if (!buf || !heap_->dims.isScalar())
        throw numkit::Error(
            keel::format_small<96>("Cannot convert {} to scalar", mtypeName(type())).c_str());
    switch (heap_->type) {
    case ValueType::DOUBLE:  return *buf->as<keel::f64>();
    case ValueType::LOGICAL: return keel::as<keel::f64>(*buf->as<keel::u8>());
    case ValueType::CHAR:    return keel::as<keel::f64>(keel::as<keel::u8>(*buf->as<char>()));
    case ValueType::SINGLE:  return keel::as<keel::f64>(*buf->as<keel::f32>());
    case ValueType::INT8:    return keel::as<keel::f64>(*buf->as<keel::i8>());
    case ValueType::INT16:   return keel::as<keel::f64>(*buf->as<keel::i16>());
    case ValueType::INT32:   return keel::as<keel::f64>(*buf->as<keel::i32>());
    case ValueType::INT64:   return keel::as<keel::f64>(*buf->as<keel::i64>());
    case ValueType::UINT8:   return keel::as<keel::f64>(*buf->as<keel::u8>());
    case ValueType::UINT16:  return keel::as<keel::f64>(*buf->as<keel::u16>());
    case ValueType::UINT32:  return keel::as<keel::f64>(*buf->as<keel::u32>());
    case ValueType::UINT64:  return keel::as<keel::f64>(*buf->as<keel::u64>());
    case ValueType::COMPLEX: {
        const auto c = *buf->as<keel::c64>();
        if (c.imag() != 0.0)
            throw numkit::Error("Cannot convert complex with nonzero imaginary part to double scalar");
        return c.real();
    }
    case ValueType::COMPLEX_SINGLE: {
        const auto c = *buf->as<keel::c32>();
        if (c.imag() != 0.0f)
            throw numkit::Error("Cannot convert complex with nonzero imaginary part to double scalar");
        return keel::as<keel::f64>(c.real());
    }
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot convert {} to scalar", mtypeName(type())).c_str());
    }
}
keel::c64 Value::toComplexScalar() const
{
    if (heap_ == nullptr)
        return keel::c64(scalar_, 0.0);
    if (heap_ == logicalTrueTag())
        return keel::c64(1.0, 0.0);
    if (heap_ == logicalFalseTag())
        return keel::c64(0.0, 0.0);
    if (isSparse()) {
        if (numel() != 1u)
            throw numkit::Error("Matrix must be scalar");
        return SparseValueAccess::elemComplex(*this, 0u, 0u);
    }
    if (isHeap() && heap_->isDense() && heap_->dims.isScalar() && heap_->dense().buffer) {
        if (heap_->type == ValueType::COMPLEX)
            return *heap_->dense().buffer->as<keel::c64>();
        if (heap_->type == ValueType::COMPLEX_SINGLE) {
            const auto c = *heap_->dense().buffer->as<keel::c32>();
            return keel::c64(keel::as<keel::f64>(c.real()), keel::as<keel::f64>(c.imag()));
        }
    }
    return keel::c64(toScalar(), 0.0);
}

template <class C>
static bool complexArrayToBool(const C *cd, keel::usize n)
{
    bool hasZero = false;
    for (keel::usize i = 0; i < n; ++i) {
        if (keel::is_nan(cd[i].real()) || keel::is_nan(cd[i].imag()))
            throw numkit::Error("NaN values cannot be converted to logicals.");
        if (cd[i].imag() != decltype(cd[i].imag()){0})
            throw numkit::Error("Complex values cannot be converted to logicals.");
        if (cd[i].real() == 0 && cd[i].imag() == 0)
            hasZero = true;
    }
    return n > 0 && !hasZero;
}

bool Value::toBool() const
{
    // NaN in a conditional is an error (never silently true/false).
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
    DataBuffer *buf = h->denseBufferOrNull();
    if (buf) {
        if (h->type == ValueType::LOGICAL && h->dims.isScalar())
            return *buf->as<keel::u8>() != 0;
        if (h->type == ValueType::COMPLEX)
            return complexArrayToBool(buf->as<keel::c64>(), h->dims.numel());
        if (h->type == ValueType::COMPLEX_SINGLE)
            return complexArrayToBool(buf->as<keel::c32>(), h->dims.numel());
        if (h->type == ValueType::DOUBLE) {
            const keel::f64 *dd = buf->as<keel::f64>();
            keel::usize n = h->dims.numel();
            bool hasZero = false;
            for (keel::usize i = 0; i < n; ++i) {
                if (keel::is_nan(dd[i])) nanErr();
                if (dd[i] == 0.0) hasZero = true;
            }
            return n > 0 && !hasZero;
        }
        if (h->type == ValueType::LOGICAL) {
            const keel::u8 *ld = buf->as<keel::u8>();
            keel::usize n = h->dims.numel();
            for (keel::usize i = 0; i < n; ++i)
                if (!ld[i]) return false;
            return n > 0;
        }
        // Single / int* / uint* / char: array -> ALL elements nonzero.
        if (isIntegerType(h->type) || h->type == ValueType::SINGLE || h->type == ValueType::CHAR) {
            keel::usize n = h->dims.numel();
            bool hasZero = false;
            for (keel::usize i = 0; i < n; ++i) {
                keel::f64 v = elemAsDouble(*this, i);
                if (keel::is_nan(v)) nanErr();
                if (v == 0.0) hasZero = true;
            }
            return n > 0 && !hasZero;
        }
    }
    throw numkit::Error(
        keel::format_small<96>("Cannot convert {} to bool", mtypeName(type())).c_str());
}
keel::StringRef Value::asStringRef() const
{
    if (isHeap() && heap_->type == ValueType::CHAR && heap_->isDense()) {
        if (heap_->dense().buffer)
            return keel::StringRef(heap_->dense().buffer->as<char>(),
                                   heap_->dims.numel());
        return {}; // empty string (1x0 char)
    }
    if (isHeap() && heap_->type == ValueType::STRING && heap_->kind == StorageKind::Cell) {
        if (!heap_->cells().items.empty())
            return heap_->cells().items[0].asStringRef();
        return {};
    }
    if (isHeap() && heap_->kind == StorageKind::FuncHandle)
        return heap_->funcHandle().name.as_ref();
    throw numkit::Error("Not a char array");
}
keel::String Value::toString(keel::Allocator *alloc) const
{
    return keel::String(asStringRef(), alloc);
}
ConstFuncHandleView::ConstFuncHandleView(const Value &v) noexcept
{
    if (ValueInternalAccess::isHeap(v)) {
        const HeapObject *h = ValueInternalAccess::heap(v);
        if (h->kind == StorageKind::FuncHandle)
            heap_ = h;
    }
}

keel::StringRef ConstFuncHandleView::nameRef() const
{
    return heap_ ? heap_->funcHandle().name.as_ref() : keel::StringRef{};
}

keel::String ConstFuncHandleView::name(keel::Allocator *alloc) const
{
    return keel::String(nameRef(), alloc);
}

keel::StringRef ConstFuncHandleView::sourceRef() const
{
    return heap_ ? heap_->funcHandle().source.as_ref() : keel::StringRef{};
}

keel::String ConstFuncHandleView::source(keel::Allocator *alloc) const
{
    return keel::String(sourceRef(), alloc);
}

keel::usize ConstFuncHandleView::captureCount() const noexcept
{
    return heap_ ? heap_->funcHandle().captures.size() : 0u;
}

const Value &ConstFuncHandleView::capture(keel::usize i) const
{
    if (!heap_ || i >= heap_->funcHandle().captures.size())
        throw numkit::Error("funcHandleCapture: index out of range");
    return heap_->funcHandle().captures[i];
}

MutFuncHandleView::MutFuncHandleView(Value &v)
{
    if (ValueInternalAccess::isHeap(v)
        && ValueInternalAccess::heap(v)->kind == StorageKind::FuncHandle) {
        ValueInternalAccess::detach(v);
        heap_ = ValueInternalAccess::heap(v);
    }
}

keel::StringRef MutFuncHandleView::nameRef() const
{
    return heap_ ? heap_->funcHandle().name.as_ref() : keel::StringRef{};
}

keel::StringRef MutFuncHandleView::sourceRef() const
{
    return heap_ ? heap_->funcHandle().source.as_ref() : keel::StringRef{};
}

keel::usize MutFuncHandleView::captureCount() const noexcept
{
    return heap_ ? heap_->funcHandle().captures.size() : 0u;
}

const Value &MutFuncHandleView::capture(keel::usize i) const
{
    if (!heap_ || i >= heap_->funcHandle().captures.size())
        throw numkit::Error("funcHandleCapture: index out of range");
    return heap_->funcHandle().captures[i];
}

void MutFuncHandleView::setSource(keel::StringRef source)
{
    if (!heap_)
        return;
    heap_->funcHandle().source = keel::String(source, heap_->alloc);
}

void MutFuncHandleView::setCaptures(const Value *captures, keel::usize count)
{
    if (!heap_)
        return;
    auto &caps = heap_->funcHandle().captures;
    caps.clear();
    if (count > 0u && captures) {
        caps.reserve(count);
        for (keel::usize i = 0u; i < count; ++i)
            caps.push_back(captures[i]);
    }
}

namespace fn_handle {

Value create(keel::StringRef name, keel::Allocator *mr)
{
    HeapGuard h(HeapObject::create(StorageKind::FuncHandle, ValueType::FUNC_HANDLE, mr));
    h->dims = {1, 1};
    h->funcHandle().name = keel::String(name, h->alloc);
    return ValueInternalAccess::fromHeap(h.release());
}

keel::StringRef nameRef(const Value &v)
{
    return ConstFuncHandleView(v).nameRef();
}

keel::String name(const Value &v, keel::Allocator *alloc)
{
    return ConstFuncHandleView(v).name(alloc);
}

keel::StringRef sourceRef(const Value &v)
{
    return ConstFuncHandleView(v).sourceRef();
}

keel::String source(const Value &v, keel::Allocator *alloc)
{
    return ConstFuncHandleView(v).source(alloc);
}

void setSource(Value &v, keel::StringRef source)
{
    MutFuncHandleView(v).setSource(source);
}

keel::usize captureCount(const Value &v)
{
    return ConstFuncHandleView(v).captureCount();
}

const Value &capture(const Value &v, keel::usize i)
{
    return ConstFuncHandleView(v).capture(i);
}

void setCaptures(Value &v, const Value *captures, keel::usize count)
{
    MutFuncHandleView(v).setCaptures(captures, count);
}

} // namespace fn_handle

const keel::c64 *Value::complexData() const
{
    if (!isHeap() || heap_->type != ValueType::COMPLEX || !heap_->isDense())
        throw numkit::Error("Not a complex array");
    return heap_->dense().buffer ? heap_->dense().buffer->as<keel::c64>() : nullptr;
}
keel::c64 Value::toComplex() const
{
    if (heap_ == nullptr)
        return keel::c64(scalar_, 0.0);
    if (heap_ == logicalTrueTag())
        return keel::c64(1.0, 0.0);
    if (heap_ == logicalFalseTag())
        return keel::c64(0.0, 0.0);
    if (isSparse()) {
        if (numel() != 1u)
            throw numkit::Error("Matrix must be scalar");
        return SparseValueAccess::elemComplex(*this, 0u, 0u);
    }
    DataBuffer *buf = isHeap() ? heap_->denseBufferOrNull() : nullptr;
    if (!buf)
        throw numkit::Error("Cannot convert to complex");
    if (heap_->type == ValueType::COMPLEX && heap_->dims.isScalar())
        return *buf->as<keel::c64>();
    if (heap_->type == ValueType::COMPLEX_SINGLE && heap_->dims.isScalar()) {
        const auto c = *buf->as<keel::c32>();
        return keel::c64(keel::as<keel::f64>(c.real()), keel::as<keel::f64>(c.imag()));
    }
    if (heap_->dims.isScalar() && (isNumeric() || isLogical() || isChar()))
        return keel::c64(toScalar(), 0.0);
    throw numkit::Error("Cannot convert to complex");
}
keel::c32 Value::toComplexSingle() const
{
    if (isHeap() && heap_->type == ValueType::COMPLEX_SINGLE && heap_->isDense()
        && heap_->dims.isScalar() && heap_->dense().buffer)
        return *heap_->dense().buffer->as<keel::c32>();
    const keel::c64 c = toComplex();
    return keel::c32(keel::as<keel::f32>(c.real()), keel::as<keel::f32>(c.imag()));
}
keel::c64 complexElem(const Value &v, keel::usize i)
{
    if (i >= v.numel())
        throw numkit::Error("Complex index out of bounds");
    if (v.isSparse())
        return SparseValueAccess::elemComplex(v, i % v.dims().rows(), i / v.dims().rows());
    return v.complexData()[i];
}
keel::c64 complexElem(const Value &v, keel::usize r, keel::usize c)
{
    if (v.isSparse()) {
        v.dims().sub2indChecked(r, c);
        return SparseValueAccess::elemComplex(v, r, c);
    }
    return v.complexData()[v.dims().sub2indChecked(r, c)];
}
keel::c32 complexSingleElem(const Value &v, keel::usize i)
{
    if (i >= v.numel())
        throw numkit::Error("Complex index out of bounds");
    return v.complexSingleData()[i];
}
keel::c32 complexSingleElem(const Value &v, keel::usize r, keel::usize c)
{
    return v.complexSingleData()[v.dims().sub2indChecked(r, c)];
}
keel::c64 elemAsComplex(const Value &v, keel::usize i)
{
    if (v.type() == ValueType::COMPLEX) return complexElem(v, i);
    if (v.type() == ValueType::COMPLEX_SINGLE) {
        const auto c = complexSingleElem(v, i);
        return keel::c64(keel::as<keel::f64>(c.real()), keel::as<keel::f64>(c.imag()));
    }
    return keel::c64(elemAsDouble(v, i), 0.0);
}

keel::f64 *Value::doubleDataMut()
{
    if (heap_ == nullptr)
        return &scalar_;
    if (!isHeap() || heap_->type != ValueType::DOUBLE || !heap_->isDense())
        throw numkit::Error("Not a double array");
    detach();
    return heap_->dense().buffer ? heap_->dense().buffer->as<keel::f64>() : nullptr;
}
keel::u8 *Value::logicalDataMut()
{
    if (!isHeap() || heap_->type != ValueType::LOGICAL || !heap_->isDense())
        throw numkit::Error("Not a logical array");
    detach();
    return heap_->dense().buffer ? heap_->dense().buffer->as<keel::u8>() : nullptr;
}
char *Value::charDataMut()
{
    if (!isHeap() || heap_->type != ValueType::CHAR || !heap_->isDense())
        throw numkit::Error("Not a char array");
    detach();
    return heap_->dense().buffer ? heap_->dense().buffer->as<char>() : nullptr;
}

keel::c64 *Value::complexDataMut()
{
    if (!isHeap() || heap_->type != ValueType::COMPLEX || !heap_->isDense())
        throw numkit::Error("Not a complex array");
    detach();
    return heap_->dense().buffer ? heap_->dense().buffer->as<keel::c64>() : nullptr;
}

#define NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(CType, ConstFn, MutFn, VType, ErrLabel) \
    const CType *Value::ConstFn() const                                             \
    {                                                                               \
        if (!isHeap() || heap_->type != ValueType::VType || !heap_->isDense())      \
            throw numkit::Error("Not a " ErrLabel " array");                        \
        return heap_->dense().buffer ? heap_->dense().buffer->as<CType>()           \
                                     : nullptr;                                     \
    }                                                                               \
    CType *Value::MutFn()                                                           \
    {                                                                               \
        if (!isHeap() || heap_->type != ValueType::VType || !heap_->isDense())      \
            throw numkit::Error("Not a " ErrLabel " array");                        \
        detach();                                                                   \
        return heap_->dense().buffer ? heap_->dense().buffer->as<CType>()           \
                                     : nullptr;                                     \
    }

NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::f32, singleData,        singleDataMut,        SINGLE,         "single")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::c32, complexSingleData, complexSingleDataMut, COMPLEX_SINGLE, "single complex")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::i8,  int8Data,          int8DataMut,          INT8,           "int8")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::i16,  int16Data,  int16DataMut,  INT16,  "int16")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::i32,  int32Data,  int32DataMut,  INT32,  "int32")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::i64,  int64Data,  int64DataMut,  INT64,  "int64")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::u8,  uint8Data,  uint8DataMut,  UINT8,  "uint8")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::u16, uint16Data, uint16DataMut, UINT16, "uint16")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::u32, uint32Data, uint32DataMut, UINT32, "uint32")
NUMKIT_DEFINE_TYPED_DATA_ACCESSORS(keel::u64, uint64Data, uint64DataMut, UINT64, "uint64")

#undef NUMKIT_DEFINE_TYPED_DATA_ACCESSORS

void promoteToComplex(Value &v, keel::Allocator *mr)
{
    const ValueType t = v.type();
    if (t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE)
        return;
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE)
        throw numkit::Error("Can only promote double or single to complex");
    const keel::usize n = v.numel();
    if (ValueInternalAccess::heap(v) == nullptr) {
        v = Value::complexScalar(keel::c64(ValueInternalAccess::scalar(v), 0.0), mr);
        return;
    }
    if (!ValueInternalAccess::isHeap(v) || !ValueInternalAccess::heap(v)->isDense())
        throw numkit::Error("Cannot promote to complex");
    ValueInternalAccess::detach(v);
    HeapObject *vh = ValueInternalAccess::heap(v);
    if (!mr)
        mr = vh->alloc;
    const bool isS = (t == ValueType::SINGLE);
    auto *newBuf = DataBuffer::create(n * (isS ? sizeof(keel::c32) : sizeof(keel::c64)), mr);
    DataBuffer *oldBuf = vh->dense().buffer;
    if (n > 0 && oldBuf) {
        if (isS) {
            const keel::f32 *src = oldBuf->as<keel::f32>();
            keel::c32 *dst = newBuf->as<keel::c32>();
            for (keel::usize i = 0; i < n; ++i) dst[i] = keel::c32(src[i], 0.0f);
        } else {
            const keel::f64 *src = oldBuf->as<keel::f64>();
            keel::c64 *dst = newBuf->as<keel::c64>();
            for (keel::usize i = 0; i < n; ++i) dst[i] = keel::c64(src[i], 0.0);
        }
    }
    if (oldBuf && oldBuf->release())
        DataBuffer::destroy(oldBuf);
    vh->dense().buffer = newBuf;
    vh->type = isS ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
}

keel::f64 doubleElem(const Value &v, keel::usize i) {
    if (i >= v.numel()) throw numkit::Error("Index out of bounds");
    if (v.isSparse()) return SparseValueAccess::elemDouble(v, i % v.dims().rows(), i / v.dims().rows());
    return v.doubleData()[i];
}
keel::f64 doubleElem(const Value &v, keel::usize r, keel::usize c) {
    if (v.isSparse()) {
        v.dims().sub2indChecked(r, c);
        return SparseValueAccess::elemDouble(v, r, c);
    }
    return v.doubleData()[v.dims().sub2indChecked(r, c)];
}
keel::f64 doubleElem(const Value &v, keel::usize r, keel::usize c, keel::usize p) {
    if (v.isSparse()) {
        v.dims().sub2indChecked(r, c, p);
        return p == 0u ? SparseValueAccess::elemDouble(v, r, c) : 0.0;
    }
    return v.doubleData()[v.dims().sub2indChecked(r, c, p)];
}
keel::f64 &doubleElemMut(Value &v, keel::usize i) {
    if (i >= v.numel()) throw numkit::Error("Index out of bounds");
    return v.doubleDataMut()[i];
}
keel::f64 &doubleElemMut(Value &v, keel::usize r, keel::usize c) { return v.doubleDataMut()[v.dims().sub2indChecked(r, c)]; }
keel::f64 &doubleElemMut(Value &v, keel::usize r, keel::usize c, keel::usize p) { return v.doubleDataMut()[v.dims().sub2indChecked(r, c, p)]; }

char charElem(const Value &v, keel::usize i) {
    if (i >= v.numel()) throw numkit::Error("Char index out of bounds");
    return v.charData()[i];
}
char &charElemMut(Value &v, keel::usize i) {
    if (i >= v.numel()) throw numkit::Error("Char index out of bounds");
    return v.charDataMut()[i];
}

keel::String charRow(const Value &v, keel::usize r, keel::Allocator *alloc)
{
    if (v.type() != ValueType::CHAR)
        throw numkit::Error("charRow: value is not a char array");
    auto &d = v.dims();
    if (r >= d.rows())
        throw numkit::Error("charRow: row index out of bounds");
    const char *cd = v.charData();
    keel::usize R = d.rows(), C = d.cols();
    keel::String s = keel::String::with_capacity(C, alloc);
    for (keel::usize c = 0; c < C; ++c)
        s.push_back(cd[c * R + r]);
    return s;
}

Value Value::forDims(const Dims &d, ValueType t, keel::Allocator *alloc)
{
    const keel::i32 nd = d.ndim();
    if (t == ValueType::STRING) {
        if (nd >= 4) {
            keel::usize buf[Dims::kMaxRank];
            for (keel::i32 i = 0; i < nd; ++i) buf[i] = d.dim(i);
            return strings::arrayND(buf, nd, alloc);
        }
        if (nd == 3) return strings::array3D(d.rows(), d.cols(), d.pages(), alloc);
        return strings::array(d.rows(), d.cols(), alloc);
    }
    if (t == ValueType::CELL) {
        if (nd >= 4) {
            keel::usize buf[Dims::kMaxRank];
            for (keel::i32 i = 0; i < nd; ++i) buf[i] = d.dim(i);
            return cells::createND(buf, nd, alloc);
        }
        if (nd == 3) return cells::create3D(d.rows(), d.cols(), d.pages(), alloc);
        return cells::create(d.rows(), d.cols(), alloc);
    }
    if (nd >= 4) {
        keel::usize buf[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i) buf[i] = d.dim(i);
        return matrixND(buf, nd, t, alloc);
    }
    if (nd == 3) return matrix3d(d.rows(), d.cols(), d.pages(), t, alloc);
    return matrix(d.rows(), d.cols(), t, alloc);
}

Value Value::forDimsUninit(const Dims &d, ValueType t, keel::Allocator *alloc)
{
    const keel::i32 nd = d.ndim();
    if (nd >= 4) {
        keel::usize buf[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i) buf[i] = d.dim(i);
        return matrixNDUninit(buf, nd, t, alloc);
    }
    if (nd == 3) return matrix3dUninit(d.rows(), d.cols(), d.pages(), t, alloc);
    return matrixUninit(d.rows(), d.cols(), t, alloc);
}

Value fromIndices0Based(const Dims &d, keel::ArrayRef<keel::usize> idx, keel::Allocator *alloc)
{
    const keel::usize n = d.numel();
    if (n == 0u) return Value::forDims(d, ValueType::DOUBLE, alloc);
    Value out = Value::forDimsUninit(d, ValueType::DOUBLE, alloc);
    keel::f64 *dst = out.doubleDataMut();
    const keel::usize *src = idx.data();
    for (keel::usize i = 0u; i < n; ++i)
        dst[i] = keel::index_0_to_1_f64(src[i]);
    return out;
}

Value fromIndices0Based(keel::ArrayRef<keel::usize> idx, bool asRow, keel::Allocator *alloc)
{
    const keel::usize n = idx.size();
    return fromIndices0Based(Dims(asRow ? 1u : n, asRow ? n : 1u), idx, alloc);
}

} // namespace numkit
