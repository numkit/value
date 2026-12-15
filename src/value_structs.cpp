// src/value_structs.cpp
//
// Struct array factories, zero-cost ConstStructView/MutStructView, and numkit::structs ops.

#include "value_internal.hpp"

namespace numkit {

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

// ============================================================
// ConstStructView
// ============================================================

ConstStructView::ConstStructView(const Value &v) noexcept
{
    if (ValueInternalAccess::isHeap(v)) {
        const HeapObject *h = ValueInternalAccess::heap(v);
        if (h->kind == StorageKind::Struct) {
            heap_ = h;
            valid_ = true;
            const auto &el = h->structs().elems;
            elems_ = keel::ArrayRef<keel::HashMap<keel::String, Value>>(el.data(), el.size());
        }
    }
}

const keel::HashMap<keel::String, Value> &ConstStructView::elem(keel::usize i) const
{
    if (!valid_)
        throw numkit::Error("Not a struct");
    if (i >= elems_.size())
        throw numkit::Error("struct array index out of range");
    return elems_[i];
}

const keel::HashMap<keel::String, Value> &ConstStructView::scalarFields() const
{
    if (!valid_ || elems_.size() != 1u)
        throw numkit::Error("structFields() is only valid for a 1×1 struct");
    return elems_[0u];
}

bool ConstStructView::hasField(keel::StringRef n) const noexcept
{
    if (!valid_)
        return false;
    if (elems_.empty()) {
        for (const auto &f : heap_->structs().fieldOrder)
            if (f == n) return true;
        return false;
    }
    return elems_[0u].contains(n);
}

const Value &ConstStructView::field(keel::StringRef n) const
{
    if (!valid_)
        throw numkit::Error("Not a struct");
    if (elems_.size() != 1u)
        throw numkit::Error(
            keel::format_small<192>(
                "Cannot dot-index a non-scalar struct array directly; "
                "use s(i).{} or arrayfun.", n).c_str());
    if (const Value *vp = elems_[0u].get(n))
        return *vp;
    throw numkit::Error(keel::format_small<128>("Field not found: {}", n).c_str());
}

const Value *ConstStructView::tryFieldIgnoreCase(keel::StringRef name) const noexcept
{
    if (const Value *exact = tryField(name))
        return exact;
    if (!valid_ || elems_.size() != 1u)
        return nullptr;
    const auto &st = heap_->structs();
    const auto &m = st.elems[0u];
    for (const auto &k : st.fieldOrder) {
        if (k.as_ref().equals_ignore_ascii_case(name))
            return m.get(k);
    }
    for (const auto &entry : m) {
        if (entry.key.as_ref().equals_ignore_ascii_case(name))
            return &entry.value;
    }
    return nullptr;
}

// ============================================================
// MutStructView
// ============================================================

MutStructView::MutStructView(Value &v)
{
    if (ValueInternalAccess::isHeap(v)
        && ValueInternalAccess::heap(v)->kind == StorageKind::Struct) {
        ValueInternalAccess::detach(v);
        heap_ = ValueInternalAccess::heap(v);
        auto &el = heap_->structs().elems;
        elems_ = keel::MutArrayRef<keel::HashMap<keel::String, Value>>(el.data(), el.size());
    }
}

keel::HashMap<keel::String, Value> &MutStructView::elem(keel::usize i)
{
    if (!heap_)
        throw numkit::Error("Not a struct");
    if (i >= elems_.size())
        throw numkit::Error("struct array index out of range");
    return elems_[i];
}

keel::HashMap<keel::String, Value> &MutStructView::scalarFields()
{
    if (!heap_ || elems_.size() != 1u)
        throw numkit::Error("structFields() is only valid for a 1×1 struct");
    return elems_[0u];
}

Value &MutStructView::field(keel::StringRef n)
{
    if (!heap_)
        throw numkit::Error("Not a struct");
    if (elems_.size() != 1u)
        throw numkit::Error(
            keel::format_small<192>(
                "Cannot dot-index a non-scalar struct array directly; "
                "use s(i).{} or arrayfun.", n).c_str());
    auto &m = elems_[0u];
    if (Value *vp = m.get(n))
        return *vp;
    heap_->structs().fieldOrder.push_back(keel::String(n, heap_->alloc));
    return *m.try_insert(keel::String(n, heap_->alloc), Value()).value;
}

void MutStructView::setField(keel::usize linearIdx, keel::StringRef name, const Value &v)
{
    if (!heap_)
        throw numkit::Error("Not a struct");
    if (linearIdx >= elems_.size())
        throw numkit::Error("struct array index out of range");
    auto &st = heap_->structs();
    appendIfNew(st.fieldOrder, name, heap_->alloc);
    if (st.elems.size() > 1u) {
        for (keel::usize k = 0u; k < st.elems.size(); ++k) {
            if (k != linearIdx && !st.elems[k].contains(name))
                st.elems[k].put(keel::String(name, heap_->alloc), Value::Empty);
        }
    }
    if (Value *vp = st.elems[linearIdx].get(name))
        *vp = v;
    else
        st.elems[linearIdx].put(keel::String(name, heap_->alloc), v);
}

void MutStructView::setFieldAll(keel::StringRef name, const Value &v)
{
    if (!heap_)
        throw numkit::Error("Not a struct");
    auto &st = heap_->structs();
    appendIfNew(st.fieldOrder, name, heap_->alloc);
    for (auto &m : st.elems) {
        if (Value *vp = m.get(name))
            *vp = v;
        else
            m.put(keel::String(name, heap_->alloc), v);
    }
}

void MutStructView::removeField(keel::StringRef name)
{
    if (!heap_)
        return;
    auto &st = heap_->structs();
    for (auto &m : st.elems)
        m.remove(name);
    for (keel::usize i = 0u; i < st.fieldOrder.size(); ++i) {
        if (st.fieldOrder[i] == name) {
            st.fieldOrder.erase(i);
            break;
        }
    }
}

void MutStructView::mergeFields(const Value &src, bool skipEmpty)
{
    if (!src.isStruct())
        return;
    const auto names = structs::fieldNamesInOrder(src);
    ConstStructView sv(src);
    for (keel::usize i = 0u; i < names.size(); ++i) {
        const Value &v = sv.field(names[i]);
        if (!skipEmpty || !v.isEmpty())
            field(names[i]) = v;
    }
}

void MutStructView::mergeFields(const Value &src, keel::ArrayRef<const char *const> allowedNames,
                                bool skipEmpty)
{
    if (!src.isStruct())
        return;
    ConstStructView sv(src);
    for (keel::usize i = 0u; i < allowedNames.size(); ++i) {
        const char *name = allowedNames[i];
        if (const Value *vp = sv.tryField(name)) {
            if (!skipEmpty || !vp->isEmpty())
                field(name) = *vp;
        }
    }
}

// ============================================================
// numkit::structs
// ============================================================

namespace structs {

Value create(keel::Allocator *mr)
{
    return createArray(1u, 1u, mr);
}

Value createArray(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    const keel::usize n = checkedMulSize(rows, cols);
    HeapGuard h(HeapObject::create(StorageKind::Struct, ValueType::STRUCT, mr));
    h->dims = {rows, cols};
    auto &elems = h->structs().elems;
    elems.reserve(n);
    for (keel::usize i = 0u; i < n; ++i)
        elems.push_back(keel::HashMap<keel::String, Value>(h->alloc));
    return ValueInternalAccess::fromHeap(h.release());
}

Value createWithFields(keel::ArrayRef<const char *const> names, const Value &fill,
                       keel::Allocator *alloc)
{
    Value s = create(alloc);
    MutStructView mv(s);
    for (keel::usize i = 0u; i < names.size(); ++i)
        mv.field(names[i]) = fill;
    return s;
}

const Value &field(const Value &v, keel::StringRef name)
{
    return ConstStructView(v).field(name);
}

Value &fieldMut(Value &v, keel::StringRef name)
{
    return MutStructView(v).field(name);
}

bool hasField(const Value &v, keel::StringRef name)
{
    return ConstStructView(v).hasField(name);
}

const Value *tryField(const Value &v, keel::StringRef name) noexcept
{
    return ConstStructView(v).tryField(name);
}

const Value *tryFieldIgnoreCase(const Value &v, keel::StringRef name) noexcept
{
    return ConstStructView(v).tryFieldIgnoreCase(name);
}

const keel::HashMap<keel::String, Value> &fields(const Value &v)
{
    return ConstStructView(v).scalarFields();
}

keel::HashMap<keel::String, Value> &fieldsMut(Value &v)
{
    return MutStructView(v).scalarFields();
}

void setField(Value &v, keel::usize linearIdx, keel::StringRef name, const Value &val)
{
    MutStructView(v).setField(linearIdx, name, val);
}

void setFieldAll(Value &v, keel::StringRef name, const Value &val)
{
    MutStructView(v).setFieldAll(name, val);
}

void removeField(Value &v, keel::StringRef name)
{
    MutStructView(v).removeField(name);
}

keel::Array<keel::String> fieldNamesInOrder(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *dstAlloc = alloc ? alloc : keel::default_allocator();
    keel::Array<keel::String> out(dstAlloc);
    if (!ValueInternalAccess::isHeap(v)
        || ValueInternalAccess::heap(v)->kind != StorageKind::Struct)
        return out;
    const auto &st = ValueInternalAccess::heap(v)->structs();
    if (!st.fieldOrder.empty()) {
        out = st.fieldOrder.clone(dstAlloc);
        if (!st.elems.empty() && st.elems[0u].size() > out.size()) {
            keel::Array<keel::String> extra(dstAlloc);
            for (const auto &entry : st.elems[0u]) {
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
        out.reserve(st.elems[0u].size());
        for (const auto &entry : st.elems[0u])
            out.push_back(entry.key.clone(dstAlloc));
        keel::sort(out);
    }
    return out;
}

void mergeFields(Value &dst, const Value &src, bool skipEmpty)
{
    MutStructView(dst).mergeFields(src, skipEmpty);
}

void mergeFields(Value &dst, const Value &src, keel::ArrayRef<const char *const> allowedNames,
                 bool skipEmpty)
{
    MutStructView(dst).mergeFields(src, allowedNames, skipEmpty);
}

bool isArray(const Value &v)
{
    return ValueInternalAccess::isHeap(v)
        && ValueInternalAccess::heap(v)->kind == StorageKind::Struct
        && ValueInternalAccess::heap(v)->structs().elems.size() > 1u;
}

const keel::HashMap<keel::String, Value> &arrayElem(const Value &v, keel::usize i)
{
    return ConstStructView(v).elem(i);
}

keel::HashMap<keel::String, Value> &arrayElemMut(Value &v, keel::usize i)
{
    return MutStructView(v).elem(i);
}

void growArrayTo(Value &v, keel::usize idx, keel::Allocator *mr)
{
    if (!mr) {
        mr = (ValueInternalAccess::isHeap(v) && ValueInternalAccess::heap(v)->alloc)
            ? ValueInternalAccess::heap(v)->alloc
            : keel::default_allocator();
    }
    if (v.isEmpty() || !ValueInternalAccess::isHeap(v)
        || ValueInternalAccess::heap(v)->kind != StorageKind::Struct) {
        v = createArray(0u, 0u, mr);
    }
    if (idx < v.numel())
        return;

    const keel::usize newSize = idx + 1u;
    const bool isCol = (v.dims().cols() == 1u && v.dims().rows() > 1u);
    const keel::usize newRows = isCol ? newSize : 1u;
    const keel::usize newCols = isCol ? 1u      : newSize;

    ValueInternalAccess::detach(v);
    HeapObject *h = ValueInternalAccess::heap(v);
    auto &elems = h->structs().elems;
    const auto &order = h->structs().fieldOrder;
    const keel::usize oldSize = elems.size();
    h->dims = Dims(newRows, newCols);
    if (newSize > elems.capacity())
        elems.reserve(keel::max(newSize, elems.capacity() * 2u));
    for (keel::usize k = oldSize; k < newSize; ++k) {
        elems.push_back(keel::HashMap<keel::String, Value>(h->alloc));
        auto &dst = elems.back();
        for (const auto &fn : order)
            dst.try_insert(fn.clone(h->alloc), Value::Empty);
    }
}

keel::usize growArrayND(Value &v, const keel::usize *coords, keel::i32 nd,
                        keel::Allocator *mr)
{
    if (nd <= 0 || nd > Dims::kMaxRank)
        throw numkit::Error("struct-array subscript rank out of range");
    if (!mr) {
        mr = (ValueInternalAccess::isHeap(v) && ValueInternalAccess::heap(v)->alloc)
            ? ValueInternalAccess::heap(v)->alloc
            : keel::default_allocator();
    }
    if (v.isEmpty() || !ValueInternalAccess::isHeap(v)
        || ValueInternalAccess::heap(v)->kind != StorageKind::Struct) {
        v = createArray(0u, 0u, mr);
    }

    const Dims oldD = v.dims();
    const keel::i32 oldNd = oldD.ndim();
    const keel::i32 newNd = keel::max(nd, oldNd);

    keel::usize need[Dims::kMaxRank];
    for (keel::i32 i = 0; i < newNd; ++i)
        need[i] = (i < oldNd) ? oldD.dim(i) : 1u;
    bool grow = (newNd != oldNd);
    for (keel::i32 i = 0; i < nd; ++i)
        if (coords[i] + 1u > need[i]) {
            need[i] = coords[i] + 1u;
            grow = true;
        }

    auto linearIn = [&](const keel::usize *dimsArr) {
        keel::usize lin = 0u, stride = 1u;
        for (keel::i32 i = 0; i < nd; ++i) {
            lin += coords[i] * stride;
            stride *= dimsArr[i];
        }
        return lin;
    };

    if (!grow)
        return linearIn(need);

    const keel::usize newTotal = checkedMulDims(need, newNd);

    Value grown;
    {
        HeapGuard h(HeapObject::create(StorageKind::Struct, ValueType::STRUCT, mr));
        h->dims = Dims(need, newNd);
        auto &ge = h->structs().elems;
        ge.reserve(newTotal);
        for (keel::usize i = 0u; i < newTotal; ++i)
            ge.push_back(keel::HashMap<keel::String, Value>(h->alloc));
        grown = ValueInternalAccess::fromHeap(h.release());
    }
    keel::usize oldStride[Dims::kMaxRank], newStride[Dims::kMaxRank];
    keel::usize s = 1u;
    for (keel::i32 i = 0; i < oldNd; ++i) { oldStride[i] = s; s *= oldD.dim(i); }
    s = 1u;
    for (keel::i32 i = 0; i < newNd; ++i) { newStride[i] = s; s *= need[i]; }
    const keel::usize oldTotal = v.numel();
    ConstStructView sv(v); // read via const view -> no spurious COW detach
    MutStructView gv(grown);
    HeapObject *gh = ValueInternalAccess::heap(grown);
    for (keel::usize lin = 0u; lin < oldTotal; ++lin) {
        keel::usize rem = lin, newLin = 0u;
        for (keel::i32 i = 0; i < oldNd; ++i) {
            keel::usize c = (rem / oldStride[i]) % oldD.dim(i);
            newLin += c * newStride[i];
        }
        gv.elem(newLin) = sv.elem(lin).clone(gh->alloc);
    }
    if (ValueInternalAccess::isHeap(v)
        && ValueInternalAccess::heap(v)->kind == StorageKind::Struct) {
        gh->structs().fieldOrder = ValueInternalAccess::heap(v)->structs().fieldOrder.clone(gh->alloc);
        auto &ge = gh->structs().elems;
        for (keel::usize k = 0u; k < newTotal; ++k) {
            auto &dst = ge[k];
            for (const auto &fn : gh->structs().fieldOrder)
                dst.try_insert(fn.clone(gh->alloc), Value::Empty);
        }
    }
    v = keel::move(grown);
    return linearIn(need);
}

} // namespace structs

} // namespace numkit
