#include "value_internal.hpp"

namespace numkit {

keel::StringRef Value::stringElemRef(keel::usize i) const
{
    if (!isHeap() || heap_->type != ValueType::STRING || heap_->kind != StorageKind::Cell)
        return {};
    const auto &items = heap_->cells().items;
    if (i >= items.size() || !items[i].isChar())
        return {};
    return items[i].asStringRef();
}
keel::String Value::stringElem(keel::usize i, keel::Allocator *alloc) const
{
    return keel::String(stringElemRef(i), alloc);
}
void Value::stringElemSet(keel::usize i, keel::StringRef s)
{
    if (!isHeap() || heap_->type != ValueType::STRING || heap_->kind != StorageKind::Cell)
        throw numkit::Error("Not a string array");
    detach();
    auto &items = heap_->cells().items;
    if (i >= items.size())
        items.resize(i + 1, Value());
    items[i] = Value::fromString(s, heap_->alloc);
}
bool Value::stringIsMissing(keel::usize i) const noexcept
{
    if (!isHeap() || heap_->type != ValueType::STRING || heap_->kind != StorageKind::Cell)
        return false;
    const auto &items = heap_->cells().items;
    return i < items.size() && !items[i].isChar();
}
void Value::stringSetMissing(keel::usize i)
{
    if (!isHeap() || heap_->type != ValueType::STRING || heap_->kind != StorageKind::Cell)
        throw numkit::Error("Not a string array");
    detach();
    auto &items = heap_->cells().items;
    if (i >= items.size())
        items.resize(i + 1, Value());
    items[i] = Value();
}
void Value::copyStringSlot(keel::usize dstIdx, const Value &src, keel::usize srcIdx)
{
    if (src.stringIsMissing(srcIdx))
        stringSetMissing(dstIdx);
    else
        stringElemSet(dstIdx, src.stringElemRef(srcIdx));
}

Value &Value::cellAt(keel::usize i)
{
    if (!isHeap() || heap_->kind != StorageKind::Cell)
        throw numkit::Error("Not a cell");
    if (i >= heap_->cells().items.size())
        throw numkit::Error("Cell index out of bounds");
    detach(); // COW: ensure we have our own copy before mutation
    return heap_->cells().items[i];
}
const Value &Value::cellAt(keel::usize i) const
{
    if (!isHeap() || heap_->kind != StorageKind::Cell)
        throw numkit::Error("Not a cell");
    if (i >= heap_->cells().items.size())
        throw numkit::Error("Cell index out of bounds");
    return heap_->cells().items[i];
}
keel::Array<Value> &Value::cellDataVec()
{
    if (!isHeap() || heap_->kind != StorageKind::Cell)
        throw numkit::Error("Not a cell");
    detach(); // COW
    return heap_->cells().items;
}
const keel::Array<Value> &Value::cellDataVec() const
{
    if (!isHeap() || heap_->kind != StorageKind::Cell)
        throw numkit::Error("Not a cell");
    return heap_->cells().items;
}

Value &Value::field(keel::StringRef n)
{
    if (!isHeap() || heap_->kind != StorageKind::Struct)
        throw numkit::Error("Not a struct");
    if (heap_->structs().elems.size() != 1)
        throw numkit::Error(
            keel::format_small<192>(
                "Cannot dot-index a non-scalar struct array directly; "
                "use s(i).{} or arrayfun.", n).c_str());
    detach();
    auto &m = heap_->structs().elems[0];
    if (Value *vp = m.get(n))
        return *vp;
    heap_->structs().fieldOrder.push_back(keel::String(n, heap_->alloc));
    return *m.try_insert(keel::String(n, heap_->alloc), Value()).value;
}
const Value &Value::field(keel::StringRef n) const
{
    if (!isHeap() || heap_->kind != StorageKind::Struct)
        throw numkit::Error("Not a struct");
    if (heap_->structs().elems.size() != 1)
        throw numkit::Error(
            keel::format_small<192>(
                "Cannot dot-index a non-scalar struct array directly; "
                "use s(i).{} or arrayfun.", n).c_str());
    const auto &m = heap_->structs().elems[0];
    if (const Value *vp = m.get(n))
        return *vp;
    throw numkit::Error(keel::format_small<128>("Field not found: {}", n).c_str());
}
bool Value::hasField(keel::StringRef n) const
{
    if (!isHeap() || heap_->kind != StorageKind::Struct)
        return false;
    if (heap_->structs().elems.empty()) {
        for (const auto &f : heap_->structs().fieldOrder)
            if (f == n) return true;
        return false;
    }
    return heap_->structs().elems[0].contains(n);
}
keel::HashMap<keel::String, Value> &Value::structFields()
{
    if (!isHeap() || heap_->kind != StorageKind::Struct
        || heap_->structs().elems.size() != 1)
        throw numkit::Error("structFields() is only valid for a 1×1 struct");
    detach();
    return heap_->structs().elems[0];
}
const keel::HashMap<keel::String, Value> &Value::structFields() const
{
    if (!isHeap() || heap_->kind != StorageKind::Struct
        || heap_->structs().elems.size() != 1)
        throw numkit::Error("structFields() is only valid for a 1×1 struct");
    return heap_->structs().elems[0];
}

bool Value::isStructArray() const
{
    return isHeap() && heap_->kind == StorageKind::Struct
           && heap_->structs().elems.size() > 1;
}

void Value::growStructArrayTo(keel::usize idx, keel::Allocator *mr)
{
    if (!mr) {
        mr = (isHeap() && heap_->alloc) ? heap_->alloc
                                        : keel::default_allocator();
    }
    if (isEmpty() || !isHeap() || heap_->kind != StorageKind::Struct) {
        *this = Value::structArray(0, 0, mr);
    }
    if (idx < numel())
        return;

    const keel::usize newSize = idx + 1;
    const bool isCol = (dims().cols() == 1 && dims().rows() > 1);
    const keel::usize newRows = isCol ? newSize : 1;
    const keel::usize newCols = isCol ? 1       : newSize;

    detach();
    auto &elems = heap_->structs().elems;
    const auto &order = heap_->structs().fieldOrder;
    const keel::usize oldSize = elems.size();
    heap_->dims = Dims(newRows, newCols);
    if (newSize > elems.capacity())
        elems.reserve(keel::max(newSize, elems.capacity() * 2));
    for (keel::usize k = oldSize; k < newSize; ++k) {
        elems.push_back(keel::HashMap<keel::String, Value>(heap_->alloc));
        auto &dst = elems.back();
        for (const auto &fn : order)
            dst.try_insert(fn.clone(heap_->alloc), Value::Empty);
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
    if (isEmpty() || !isHeap() || heap_->kind != StorageKind::Struct) {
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
        HeapGuard h(HeapObject::create(StorageKind::Struct, ValueType::STRUCT, mr));
        h->dims = Dims(need, newNd);
        auto &ge = h->structs().elems;
        ge.reserve(newTotal);
        for (keel::usize i = 0; i < newTotal; ++i)
            ge.push_back(keel::HashMap<keel::String, Value>(h->alloc));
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
    if (isHeap() && heap_->kind == StorageKind::Struct) {
        grown.heap_->structs().fieldOrder = heap_->structs().fieldOrder.clone(grown.heap_->alloc);
        auto &ge = grown.heap_->structs().elems;
        for (keel::usize k = 0; k < newTotal; ++k) {
            auto &dst = ge[k];
            for (const auto &fn : grown.heap_->structs().fieldOrder)
                dst.try_insert(fn.clone(grown.heap_->alloc), Value::Empty);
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
            auto &items = heap_->cells().items;
            if (newSize > items.capacity())
                items.reserve(keel::max(newSize, items.capacity() * 2));
            items.resize(newSize);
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
    if (!isHeap() || heap_->kind != StorageKind::Struct)
        throw numkit::Error("Not a struct");
    if (i >= heap_->structs().elems.size())
        throw numkit::Error("struct array index out of range");
    detach();
    return heap_->structs().elems[i];
}
const keel::HashMap<keel::String, Value> &Value::structArrayElem(keel::usize i) const
{
    if (!isHeap() || heap_->kind != StorageKind::Struct)
        throw numkit::Error("Not a struct");
    if (i >= heap_->structs().elems.size())
        throw numkit::Error("struct array index out of range");
    return heap_->structs().elems[i];
}

// ── BUG #15: insertion-order helpers ───────────────────────────
namespace {
inline void appendIfNew(keel::Array<keel::String> &order,
                        keel::StringRef name,
                        keel::Allocator *alloc)
{
    for (const auto &n : order)
        if (n == name) return;
    order.push_back(keel::String(name, alloc));
}

} // namespace

void Value::setField(keel::usize linearIdx, keel::StringRef name, const Value &v)
{
    if (!isHeap() || heap_->kind != StorageKind::Struct)
        throw numkit::Error("Not a struct");
    if (linearIdx >= heap_->structs().elems.size())
        throw numkit::Error("struct array index out of range");
    detach();
    // After detach heap_ may differ; re-fetch via heap_.
    auto &st = heap_->structs();
    appendIfNew(st.fieldOrder, name, heap_->alloc);
    if (st.elems.size() > 1) {
        for (keel::usize k = 0; k < st.elems.size(); ++k) {
            if (k != linearIdx && !st.elems[k].contains(name))
                st.elems[k].put(keel::String(name, heap_->alloc), Value::Empty);
        }
    }
    if (Value *vp = st.elems[linearIdx].get(name))
        *vp = v;
    else
        st.elems[linearIdx].put(keel::String(name, heap_->alloc), v);
}

void Value::setFieldAll(keel::StringRef name, const Value &v)
{
    if (!isHeap() || heap_->kind != StorageKind::Struct)
        throw numkit::Error("Not a struct");
    detach();
    auto &st = heap_->structs();
    appendIfNew(st.fieldOrder, name, heap_->alloc);
    for (auto &m : st.elems) {
        if (Value *vp = m.get(name))
            *vp = v;
        else
            m.put(keel::String(name, heap_->alloc), v);
    }
}

void Value::removeField(keel::StringRef name)
{
    if (!isHeap() || heap_->kind != StorageKind::Struct)
        return;
    detach();
    auto &st = heap_->structs();
    for (auto &m : st.elems)
        m.remove(name);
    for (keel::usize i = 0; i < st.fieldOrder.size(); ++i) {
        if (st.fieldOrder[i] == name) {
            st.fieldOrder.erase(i);
            break;
        }
    }
}

keel::Array<keel::String> Value::fieldNamesInOrder(keel::Allocator *alloc) const
{
    keel::Allocator *dstAlloc = alloc ? alloc : keel::default_allocator();
    keel::Array<keel::String> out(dstAlloc);
    if (!isHeap() || heap_->kind != StorageKind::Struct) return out;
    const auto &st = heap_->structs();
    if (!st.fieldOrder.empty()) {
        out = st.fieldOrder.clone(dstAlloc);
        if (!st.elems.empty() && st.elems[0].size() > out.size()) {
            keel::Array<keel::String> extra(dstAlloc);
            for (const auto &entry : st.elems[0]) {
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
    if (!st.elems.empty()) {
        out.reserve(st.elems[0].size());
        for (const auto &entry : st.elems[0])
            out.push_back(entry.key.clone(dstAlloc));
        keel::sort(out);
    }
    return out;
}

const Value *Value::tryField(keel::StringRef name) const noexcept
{
    if (!isHeap() || heap_->kind != StorageKind::Struct || heap_->structs().elems.size() != 1u) {
        return nullptr;
    }
    return heap_->structs().elems[0].get(name);
}

const Value *Value::tryFieldIgnoreCase(keel::StringRef name) const noexcept
{
    if (const Value *exact = tryField(name)) {
        return exact;
    }
    if (!isHeap() || heap_->kind != StorageKind::Struct || heap_->structs().elems.size() != 1u) {
        return nullptr;
    }
    const auto &st = heap_->structs();
    const auto &m = st.elems[0];
    for (const auto &k : st.fieldOrder) {
        if (k.as_ref().equals_ignore_ascii_case(name)) {
            return m.get(k);
        }
    }
    for (const auto &entry : m) {
        if (entry.key.as_ref().equals_ignore_ascii_case(name)) {
            return &entry.value;
        }
    }
    return nullptr;
}

void Value::mergeStructFields(const Value &src, bool skipEmpty)
{
    if (!src.isStruct()) return;
    const auto names = src.fieldNamesInOrder();
    for (keel::usize i = 0u; i < names.size(); ++i) {
        const Value &v = src.field(names[i]);
        if (!skipEmpty || !v.isEmpty()) {
            field(names[i]) = v;
        }
    }
}

void Value::mergeStructFields(const Value &src, keel::ArrayRef<const char *const> allowedNames,
                              bool skipEmpty)
{
    if (!src.isStruct()) return;
    for (keel::usize i = 0u; i < allowedNames.size(); ++i) {
        const char *name = allowedNames[i];
        if (const Value *vp = src.tryField(name)) {
            if (!skipEmpty || !vp->isEmpty()) {
                field(name) = *vp;
            }
        }
    }
}

Value Value::structureWithFields(keel::ArrayRef<const char *const> names, const Value &fill,
                                 keel::Allocator *alloc)
{
    Value s = Value::structure(alloc);
    for (keel::usize i = 0u; i < names.size(); ++i) {
        s.field(names[i]) = fill;
    }
    return s;
}

} // namespace numkit
