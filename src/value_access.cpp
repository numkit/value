#include "value_internal.hpp"

namespace numkit {


// Read one element as double. COMPLEX / COMPLEX_SINGLE contribute real part.
keel::f64 Value::elemAsDouble(keel::usize idx) const
{
    switch (type()) {
    case ValueType::DOUBLE:         return doubleData()[idx];
    case ValueType::LOGICAL:        return keel::as<keel::f64>(logicalData()[idx]);
    case ValueType::COMPLEX:        return complexData()[idx].real();
    case ValueType::COMPLEX_SINGLE: return keel::as<keel::f64>(complexSingleData()[idx].real());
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
    case ValueType::COMPLEX:
        return narrowComplex(Value::complexScalar(complexData()[idx], mr), mr);
    case ValueType::COMPLEX_SINGLE:
        return narrowComplex(Value::complexSingleScalar(complexSingleData()[idx], mr), mr);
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
    if (!isHeap() || !heap_->buffer || !heap_->dims.isScalar())
        throw numkit::Error(
            keel::format_small<96>("Cannot convert {} to scalar", mtypeName(type())).c_str());
    auto *h = heap_;
    switch (h->type) {
    case ValueType::DOUBLE:  return *h->buffer->as<keel::f64>();
    case ValueType::LOGICAL: return keel::as<keel::f64>(*h->buffer->as<keel::u8>());
    case ValueType::CHAR:    return keel::as<keel::f64>(keel::as<keel::u8>(*h->buffer->as<char>()));
    case ValueType::SINGLE:  return keel::as<keel::f64>(*h->buffer->as<keel::f32>());
    case ValueType::INT8:    return keel::as<keel::f64>(*h->buffer->as<keel::i8>());
    case ValueType::INT16:   return keel::as<keel::f64>(*h->buffer->as<keel::i16>());
    case ValueType::INT32:   return keel::as<keel::f64>(*h->buffer->as<keel::i32>());
    case ValueType::INT64:   return keel::as<keel::f64>(*h->buffer->as<keel::i64>());
    case ValueType::UINT8:   return keel::as<keel::f64>(*h->buffer->as<keel::u8>());
    case ValueType::UINT16:  return keel::as<keel::f64>(*h->buffer->as<keel::u16>());
    case ValueType::UINT32:  return keel::as<keel::f64>(*h->buffer->as<keel::u32>());
    case ValueType::UINT64:  return keel::as<keel::f64>(*h->buffer->as<keel::u64>());
    case ValueType::COMPLEX: {
        const auto c = *h->buffer->as<keel::c64>();
        if (c.imag() != 0.0)
            throw numkit::Error("Cannot convert complex with nonzero imaginary part to double scalar");
        return c.real();
    }
    case ValueType::COMPLEX_SINGLE: {
        const auto c = *h->buffer->as<keel::c32>();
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
    if (isHeap() && heap_->type == ValueType::COMPLEX && heap_->dims.isScalar() && heap_->buffer)
        return *heap_->buffer->as<keel::c64>();
    if (isHeap() && heap_->type == ValueType::COMPLEX_SINGLE && heap_->dims.isScalar() && heap_->buffer) {
        const auto c = *heap_->buffer->as<keel::c32>();
        return keel::c64(keel::as<keel::f64>(c.real()), keel::as<keel::f64>(c.imag()));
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
    if (h->type == ValueType::LOGICAL && h->dims.isScalar() && h->buffer)
        return *h->buffer->as<keel::u8>() != 0;
    if (h->type == ValueType::COMPLEX && h->buffer)
        return complexArrayToBool(h->buffer->as<keel::c64>(), h->dims.numel());
    if (h->type == ValueType::COMPLEX_SINGLE && h->buffer)
        return complexArrayToBool(h->buffer->as<keel::c32>(), h->dims.numel());
    if (h->type == ValueType::DOUBLE && h->buffer) {
        const keel::f64 *dd = h->buffer->as<keel::f64>();
        keel::usize n = h->dims.numel();
        bool hasZero = false;
        for (keel::usize i = 0; i < n; ++i) {
            if (keel::is_nan(dd[i])) nanErr();
            if (dd[i] == 0.0) hasZero = true;
        }
        return n > 0 && !hasZero;
    }
    if (h->type == ValueType::LOGICAL && h->buffer) {
        const keel::u8 *ld = h->buffer->as<keel::u8>();
        keel::usize n = h->dims.numel();
        for (keel::usize i = 0; i < n; ++i)
            if (!ld[i]) return false;
        return n > 0;
    }
    // Single / int* / uint* / char: array -> ALL elements nonzero (reference engine scalar-context truth).
    if (h->buffer
        && (isIntegerType(h->type) || h->type == ValueType::SINGLE || h->type == ValueType::CHAR)) {
        keel::usize n = h->dims.numel();
        bool hasZero = false;
        for (keel::usize i = 0; i < n; ++i) {
            keel::f64 v = elemAsDouble(i);
            if (keel::is_nan(v)) nanErr();
            if (v == 0.0) hasZero = true;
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
    if (heap_->type == ValueType::COMPLEX_SINGLE && heap_->dims.isScalar()) {
        const auto c = *heap_->buffer->as<keel::c32>();
        return keel::c64(keel::as<keel::f64>(c.real()), keel::as<keel::f64>(c.imag()));
    }
    if (heap_->dims.isScalar() && (isNumeric() || isLogical() || isChar()))
        return keel::c64(toScalar(), 0.0);
    throw numkit::Error("Cannot convert to complex");
}
keel::c32 Value::toComplexSingle() const
{
    if (isHeap() && heap_->type == ValueType::COMPLEX_SINGLE && heap_->dims.isScalar() && heap_->buffer)
        return *heap_->buffer->as<keel::c32>();
    const keel::c64 c = toComplex();
    return keel::c32(keel::as<keel::f32>(c.real()), keel::as<keel::f32>(c.imag()));
}
keel::c64 Value::complexElem(keel::usize i) const
{
    if (i >= numel())
        throw numkit::Error("Complex index out of bounds");
    return complexData()[i];
}
keel::c64 Value::complexElem(keel::usize r, keel::usize c) const
{
    return complexData()[dims().sub2indChecked(r, c)];
}
keel::c32 Value::complexSingleElem(keel::usize i) const
{
    if (i >= numel())
        throw numkit::Error("Complex index out of bounds");
    return complexSingleData()[i];
}
keel::c32 Value::complexSingleElem(keel::usize r, keel::usize c) const
{
    return complexSingleData()[dims().sub2indChecked(r, c)];
}
keel::c64 Value::elemAsComplex(keel::usize i) const
{
    if (type() == ValueType::COMPLEX) return complexElem(i);
    if (type() == ValueType::COMPLEX_SINGLE) {
        const auto c = complexSingleElem(i);
        return keel::c64(keel::as<keel::f64>(c.real()), keel::as<keel::f64>(c.imag()));
    }
    return keel::c64(elemAsDouble(i), 0.0);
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

void Value::promoteToComplex(keel::Allocator *mr)
{
    const ValueType t = type();
    if (t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE)
        return;
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE)
        throw numkit::Error("Can only promote double or single to complex");
    const keel::usize n = numel();
    if (heap_ == nullptr) {
        *this = complexScalar(keel::c64(scalar_, 0.0), mr);
        return;
    }
    if (!isHeap())
        throw numkit::Error("Cannot promote to complex");
    detach();
    if (!mr)
        mr = heap_->alloc;
    const bool isS = (t == ValueType::SINGLE);
    auto *newBuf = DataBuffer::create(n * (isS ? sizeof(keel::c32) : sizeof(keel::c64)), mr);
    if (n > 0 && heap_->buffer) {
        if (isS) {
            const keel::f32 *src = heap_->buffer->as<keel::f32>();
            keel::c32 *dst = newBuf->as<keel::c32>();
            for (keel::usize i = 0; i < n; ++i) dst[i] = keel::c32(src[i], 0.0f);
        } else {
            const keel::f64 *src = heap_->buffer->as<keel::f64>();
            keel::c64 *dst = newBuf->as<keel::c64>();
            for (keel::usize i = 0; i < n; ++i) dst[i] = keel::c64(src[i], 0.0);
        }
    }
    if (heap_->buffer && heap_->buffer->release())
        DataBuffer::destroy(heap_->buffer);
    heap_->buffer = newBuf;
    heap_->type = isS ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
}

keel::f64 Value::operator()(keel::usize i) const {
    if (i >= numel()) throw numkit::Error("Index out of bounds");
    return doubleData()[i];
}
keel::f64 Value::operator()(keel::usize r, keel::usize c) const { return doubleData()[dims().sub2indChecked(r, c)]; }
keel::f64 Value::operator()(keel::usize r, keel::usize c, keel::usize p) const { return doubleData()[dims().sub2indChecked(r, c, p)]; }
keel::f64 &Value::elem(keel::usize i) {
    if (i >= numel()) throw numkit::Error("Index out of bounds");
    return doubleDataMut()[i];
}
keel::f64 &Value::elem(keel::usize r, keel::usize c) { return doubleDataMut()[dims().sub2indChecked(r, c)]; }
keel::f64 &Value::elem(keel::usize r, keel::usize c, keel::usize p) { return doubleDataMut()[dims().sub2indChecked(r, c, p)]; }

char Value::charElem(keel::usize i) const {
    if (i >= numel()) throw numkit::Error("Char index out of bounds");
    return charData()[i];
}
char &Value::charElemMut(keel::usize i) {
    if (i >= numel()) throw numkit::Error("Char index out of bounds");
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

Value Value::forDims(const Dims &d, ValueType t, keel::Allocator *alloc)
{
    const keel::i32 nd = d.ndim();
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

Value Value::fromIndices0Based(const Dims &d, keel::ArrayRef<keel::usize> idx, keel::Allocator *alloc)
{
    const keel::usize n = d.numel();
    if (n == 0u) return forDims(d, ValueType::DOUBLE, alloc);
    Value out = forDimsUninit(d, ValueType::DOUBLE, alloc);
    keel::f64 *dst = out.doubleDataMut();
    const keel::usize *src = idx.data();
    for (keel::usize i = 0u; i < n; ++i)
        dst[i] = keel::index_0_to_1_f64(src[i]);
    return out;
}

Value Value::fromIndices0Based(keel::ArrayRef<keel::usize> idx, bool asRow, keel::Allocator *alloc)
{
    const keel::usize n = idx.size();
    return fromIndices0Based(Dims(asRow ? 1u : n, asRow ? n : 1u), idx, alloc);
}

template <class Src>
static void copyCastDouble(const Src *s, keel::f64 *dst, keel::usize n) noexcept
{
    for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<keel::f64>(s[i]);
}

void Value::copyAsDouble(keel::f64 *dst) const
{
    const keel::usize n = numel();
    if (n == 0u) return;
    switch (type()) {
    case ValueType::DOUBLE:  keel::copy_n(doubleData(), n, dst); return;
    case ValueType::SINGLE:  copyCastDouble(singleData(), dst, n); return;
    case ValueType::INT8:    copyCastDouble(int8Data(), dst, n); return;
    case ValueType::INT16:   copyCastDouble(int16Data(), dst, n); return;
    case ValueType::INT32:   copyCastDouble(int32Data(), dst, n); return;
    case ValueType::INT64:   copyCastDouble(int64Data(), dst, n); return;
    case ValueType::UINT8:   copyCastDouble(uint8Data(), dst, n); return;
    case ValueType::UINT16:  copyCastDouble(uint16Data(), dst, n); return;
    case ValueType::UINT32:  copyCastDouble(uint32Data(), dst, n); return;
    case ValueType::UINT64:  copyCastDouble(uint64Data(), dst, n); return;
    case ValueType::LOGICAL: {
        const keel::u8 *s = logicalData();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = (s[i] != 0u) ? 1.0 : 0.0;
        return;
    }
    case ValueType::CHAR: {
        const char *s = charData();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<keel::f64>(keel::as<keel::u8>(s[i]));
        return;
    }
    case ValueType::COMPLEX: {
        const keel::c64 *s = complexData();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = s[i].real();
        return;
    }
    case ValueType::COMPLEX_SINGLE: {
        const keel::c32 *s = complexSingleData();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<keel::f64>(s[i].real());
        return;
    }
    default:
        for (keel::usize i = 0u; i < n; ++i) dst[i] = elemAsDouble(i);
        return;
    }
}

template <class C, class RealT>
static void copyAsComplexTyped(const Value &v, C *dst)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    if (v.type() == ValueType::COMPLEX) {
        if constexpr (keel::IsSame<C, keel::c64>) {
            keel::copy_n(v.complexData(), n, dst);
        } else {
            const keel::c64 *s = v.complexData();
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = C(keel::as<RealT>(s[i].real()), keel::as<RealT>(s[i].imag()));
        }
        return;
    }
    if (v.type() == ValueType::COMPLEX_SINGLE) {
        if constexpr (keel::IsSame<C, keel::c32>) {
            keel::copy_n(v.complexSingleData(), n, dst);
        } else {
            const keel::c32 *s = v.complexSingleData();
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = C(keel::as<RealT>(s[i].real()), keel::as<RealT>(s[i].imag()));
        }
        return;
    }
    if (v.type() == ValueType::DOUBLE) {
        const keel::f64 *s = v.doubleData();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = C(keel::as<RealT>(s[i]), RealT{0});
        return;
    }
    if (v.type() == ValueType::SINGLE) {
        const keel::f32 *s = v.singleData();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = C(keel::as<RealT>(s[i]), RealT{0});
        return;
    }
    auto scratch = keel::get_scratch();
    const auto dv = v.viewDouble(scratch);
    for (keel::usize i = 0u; i < n; ++i) dst[i] = C(keel::as<RealT>(dv[i]), RealT{0});
}

void Value::copyAsComplex(keel::c64 *dst) const
{
    copyAsComplexTyped<keel::c64, keel::f64>(*this, dst);
}
void Value::copyAsComplexSingle(keel::c32 *dst) const
{
    copyAsComplexTyped<keel::c32, keel::f32>(*this, dst);
}

void Value::copyAsSingle(keel::MutArrayRef<keel::f32> dst) const
{
    const keel::usize n = keel::min(numel(), dst.size());
    if (n == 0u) return;
    keel::f32 *od = dst.data();
    if (type() == ValueType::SINGLE) {
        keel::copy_n(singleData(), n, od);
        return;
    }
    auto scratch = keel::get_scratch();
    const auto dv = viewDouble(scratch);
    for (keel::usize i = 0u; i < n; ++i) od[i] = keel::as<keel::f32>(dv[i]);
}

void Value::copyAsLogicalBytes(keel::MutArrayRef<keel::u8> dst) const
{
    const keel::usize n = keel::min(numel(), dst.size());
    if (n == 0u) return;
    keel::u8 *od = dst.data();
    if (type() == ValueType::LOGICAL) {
        const keel::u8 *s = logicalData();
        for (keel::usize i = 0u; i < n; ++i) od[i] = (s[i] != 0u) ? 1u : 0u;
        return;
    }
    if (type() == ValueType::UINT8) {
        const keel::u8 *s = uint8Data();
        for (keel::usize i = 0u; i < n; ++i) od[i] = (s[i] != 0u) ? 1u : 0u;
        return;
    }
    auto scratch = keel::get_scratch();
    const auto dv = viewDouble(scratch);
    for (keel::usize i = 0u; i < n; ++i) od[i] = (dv[i] != 0.0) ? 1u : 0u;
}

void Value::copyAsInt32(keel::MutArrayRef<keel::i32> dst) const
{
    const keel::usize n = keel::min(numel(), dst.size());
    if (n == 0u) return;
    keel::i32 *od = dst.data();
    if (type() == ValueType::INT32) {
        keel::copy_n(int32Data(), n, od);
        return;
    }
    auto scratch = keel::get_scratch();
    const auto dv = viewDouble(scratch);
    for (keel::usize i = 0u; i < n; ++i) od[i] = keel::as<keel::i32>(dv[i]);
}

keel::ArrayRef<keel::f64> Value::viewDouble(keel::ArenaTemp &scratch) const
{
    const keel::usize n = numel();
    if (n == 0u) return {};
    if (type() == ValueType::DOUBLE)
        return keel::ArrayRef<keel::f64>(doubleData(), n);
    auto buf = scratch.alloc_slice<keel::f64>(n);
    copyAsDouble(buf.data());
    return buf.as_ref();
}

keel::ArrayRef<keel::c64> Value::viewComplex(keel::ArenaTemp &scratch) const
{
    const keel::usize n = numel();
    if (n == 0u) return {};
    if (type() == ValueType::COMPLEX)
        return keel::ArrayRef<keel::c64>(complexData(), n);
    auto buf = scratch.alloc_slice<keel::c64>(n);
    copyAsComplex(buf.data());
    return buf.as_ref();
}

keel::ArrayRef<keel::c32> Value::viewComplexSingle(keel::ArenaTemp &scratch) const
{
    const keel::usize n = numel();
    if (n == 0u) return {};
    if (type() == ValueType::COMPLEX_SINGLE)
        return keel::ArrayRef<keel::c32>(complexSingleData(), n);
    auto buf = scratch.alloc_slice<keel::c32>(n);
    copyAsComplexSingle(buf.data());
    return buf.as_ref();
}

} // namespace numkit
