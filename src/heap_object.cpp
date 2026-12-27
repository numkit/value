// src/heap_object.cpp
#include "value_internal.hpp"
#include <numkit/value/detail/heap_object.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/vm_fast.hpp>

#include <keel/hash_set.h>

namespace numkit {

HeapObject::HeapObject(StorageKind k, ValueType t, keel::Allocator *a) noexcept
    : type(t)
    , kind(k)
    , alloc(a ? a : keel::default_allocator())
{
    switch (kind) {
    case StorageKind::Dense:
        ::new (&dense_) DensePayload{};
        break;
    case StorageKind::Sparse:
        ::new (&sparse_) SparsePayload{};
        break;
    case StorageKind::Cell:
        ::new (&cells_) CellPayload(alloc);
        break;
    case StorageKind::Struct:
        ::new (&structs_) StructPayload(alloc);
        break;
    case StorageKind::Object:
        ::new (&object_) ObjectPayload(alloc);
        break;
    case StorageKind::FuncHandle:
        ::new (&func_) FuncHandlePayload(alloc);
        break;
    }
}

HeapObject *HeapObject::create(StorageKind k, ValueType t, keel::Allocator *alloc)
{
    keel::Allocator *a = alloc ? alloc : keel::default_allocator();
    void *mem = a->try_alloc_bytes(sizeof(HeapObject), alignof(HeapObject));
    if (!mem)
        throwOutOfMemory(sizeof(HeapObject));
    return ::new (mem) HeapObject(k, t, a);
}

void HeapObject::destroy(HeapObject *h) noexcept
{
    if (!h)
        return;
    keel::Allocator *a = h->alloc ? h->alloc : keel::default_allocator();
    h->~HeapObject();
    a->free_bytes(h, sizeof(HeapObject), alignof(HeapObject));
}

HeapObject::~HeapObject() noexcept
{
    switch (kind) {
    case StorageKind::Dense:
        if (dense_.buffer) {
            if (dense_.buffer->release())
                DataBuffer::destroy(dense_.buffer);
            dense_.buffer = nullptr;
        }
        dense_.~DensePayload();
        break;
    case StorageKind::Sparse:
        if (sparse_.data) {
            destroySparseData(sparse_.data, alloc);
            sparse_.data = nullptr;
        }
        sparse_.~SparsePayload();
        break;
    case StorageKind::Cell:
        cells_.~CellPayload();
        break;
    case StorageKind::Struct:
        structs_.~StructPayload();
        break;
    case StorageKind::Object:
        object_.~ObjectPayload();
        break;
    case StorageKind::FuncHandle:
        func_.~FuncHandlePayload();
        break;
    }
}

HeapObject *HeapObject::clone() const
{
    keel::Allocator *ca = alloc ? alloc : keel::default_allocator();
    HeapGuard h(HeapObject::create(kind, type, ca));
    h->isRankedMatrix = isRankedMatrix;
    h->explicitRank = explicitRank;
    h->dims = dims;
    switch (kind) {
    case StorageKind::Dense:
        if (dense_.buffer) {
            const keel::usize es = elementSize(type);
            const keel::usize copyBytes =
                (es > 0) ? keel::min(dims.numel() * es, dense_.buffer->bytes()) : dense_.buffer->bytes();
            if (copyBytes > 0) {
                h->dense_.buffer = DataBuffer::create(copyBytes, ca);
                keel::mem_copy(h->dense_.buffer->data(), dense_.buffer->data(), copyBytes);
            }
        }
        break;
    case StorageKind::Sparse:
        if (sparse_.data)
            h->sparse_.data = cloneSparseData(sparse_.data, ca);
        break;
    case StorageKind::Cell:
        h->cells_.items = cells_.items.clone(ca);
        break;
    case StorageKind::Struct:
        h->structs_.elems = structs_.elems.clone(ca);
        h->structs_.fieldOrder = structs_.fieldOrder.clone(ca);
        break;
    case StorageKind::Object:
        h->object_.className = object_.className.clone(ca);
        h->object_.isHandle = object_.isHandle;
        h->object_.meta = (object_.isHandle || !object_.meta)
                              ? object_.meta
                              : object_.meta->clone(ca);
        h->object_.states.reserve(object_.states.size());
        for (const auto &st : object_.states) {
            if (object_.isHandle || !st)
                h->object_.states.push_back(st);
            else
                h->object_.states.push_back(st->deepCopy(ca));
        }
        break;
    case StorageKind::FuncHandle:
        h->func_.name = func_.name.clone(ca);
        h->func_.source = func_.source.clone(ca);
        h->func_.captures = func_.captures.clone(ca);
        break;
    }
    return h.release();
}

Value Value::materializeForThreadSend() const
{
    if (!isHeap())
        return *this;
    keel::Allocator *global = keel::default_allocator();
    if (heap_->kind == StorageKind::Dense) {
        DataBuffer *buf = heap_->dense().buffer;
        const bool needClone = (heap_->alloc != global)
            || (buf != nullptr && (!buf->owns() || buf->isSlice()
                                   || buf->isBorrowPinned()
                                   || buf->allocator() != global));
        if (!needClone)
            return *this;
        HeapGuard h(HeapObject::createDense(heap_->type, global));
        h->isRankedMatrix = heap_->isRankedMatrix;
        h->explicitRank = heap_->explicitRank;
        h->dims = heap_->dims;
        if (buf != nullptr) {
            const keel::usize es = elementSize(heap_->type);
            const keel::usize copyBytes =
                (es > 0u) ? keel::min(heap_->dims.numel() * es, buf->bytes()) : buf->bytes();
            if (copyBytes > 0u) {
                h->dense().buffer = DataBuffer::create(copyBytes, global);
                keel::mem_copy(h->dense().buffer->data(), buf->data(), copyBytes);
            }
        }
        Value out;
        out.heap_ = h.release();
        return out;
    }
    if (heap_->kind == StorageKind::Cell) {
        const auto &srcItems = heap_->cells().items;
        bool needClone = (heap_->alloc != global);
        keel::Array<Value> cloned(global);
        if (!needClone) {
            for (keel::usize i = 0u; i < srcItems.size(); ++i) {
                Value c = srcItems[i].materializeForThreadSend();
                if (c.heap_ != srcItems[i].heap_) {
                    needClone = true;
                    cloned.reserve(srcItems.size());
                    for (keel::usize j = 0u; j < i; ++j) cloned.push_back(srcItems[j]);
                }
                if (needClone) cloned.push_back(keel::move(c));
            }
        } else {
            cloned.reserve(srcItems.size());
            for (keel::usize i = 0u; i < srcItems.size(); ++i)
                cloned.push_back(srcItems[i].materializeForThreadSend());
        }
        if (!needClone) return *this;
        HeapGuard h(HeapObject::create(StorageKind::Cell, heap_->type, global));
        h->isRankedMatrix = heap_->isRankedMatrix;
        h->explicitRank = heap_->explicitRank;
        h->dims = heap_->dims;
        h->cells().items = keel::move(cloned);
        Value out;
        out.heap_ = h.release();
        return out;
    }
    if (heap_->kind == StorageKind::Struct) {
        const auto &srcElems = heap_->structs().elems;
        HeapGuard h(HeapObject::create(StorageKind::Struct, heap_->type, global));
        h->isRankedMatrix = heap_->isRankedMatrix;
        h->explicitRank = heap_->explicitRank;
        h->dims = heap_->dims;
        h->structs().fieldOrder = heap_->structs().fieldOrder.clone(global);
        h->structs().elems.reserve(srcElems.size());
        bool changed = (heap_->alloc != global);
        for (const auto &fm : srcElems) {
            keel::HashMap<keel::String, Value> nm(global);
            for (auto entry : fm) {
                Value mv = entry.value.materializeForThreadSend();
                if (mv.heap_ != entry.value.heap_) changed = true;
                nm.put(entry.key.clone(global), keel::move(mv));
            }
            h->structs().elems.push_back(keel::move(nm));
        }
        if (!changed) return *this;
        Value out;
        out.heap_ = h.release();
        return out;
    }
    return *this;
}

void findUnreachableHandleCycles(ObjectState *liveHead,
                                 keel::ArrayRef<keel::Arc<ObjectState>> finalizerRefs,
                                 keel::Array<keel::Arc<ObjectState>> &outGarbage,
                                 keel::Allocator *scratchAlloc)
{
    if (!liveHead && finalizerRefs.empty())
        return;

    keel::Allocator *sa = scratchAlloc ? scratchAlloc : keel::default_allocator();
    keel::HashMap<const HeapObject *, keel::i32> heapTrialRef(sa);
    keel::HashMap<ObjectState *, keel::i32> stateTrialRef(sa);
    keel::HashMap<ObjectState *, keel::Arc<ObjectState>> stateArc(sa);

    for (const auto &arc : finalizerRefs) {
        if (!arc || arc->deleted)
            continue;
        ObjectState *st = arc.get();
        if (!stateTrialRef.contains(st)) {
            const keel::i32 baseRefs = keel::as<keel::i32>(arc.use_count())
                                     - (st->hasFinalizerRef ? 1 : 0);
            stateTrialRef.put(st, baseRefs);
            stateArc.put(st, arc);
        }
    }

    // Pass 1: Subtract internal references originating from tracked ObjectStates.
    keel::Array<const Value *> workValues(sa);
    auto pushProps = [&](const ObjectState *st) {
        for (auto entry : st->props)
            workValues.push_back(&entry.value);
    };

    for (ObjectState *u = liveHead; u; u = u->gcNext) {
        if (!u->deleted)
            pushProps(u);
    }

    while (!workValues.empty()) {
        const Value *vp = workValues.back();
        workValues.pop_back();
        if (!vp || !ValueInternalAccess::isHeap(*vp))
            continue;
        const HeapObject *h = ValueInternalAccess::heap(*vp);
        if (h->kind != StorageKind::Cell && h->kind != StorageKind::Struct
            && h->kind != StorageKind::Object && h->kind != StorageKind::FuncHandle) {
            continue;
        }
        keel::i32 *hRef = heapTrialRef.get(h);
        if (!hRef) {
            hRef = heapTrialRef.try_insert(h, h->loadRefCount()).value;
        }
        if (--(*hRef) != 0)
            continue;

        switch (h->kind) {
        case StorageKind::Cell:
            for (const Value &elem : h->cells().items)
                workValues.push_back(&elem);
            break;
        case StorageKind::Struct:
            for (const auto &fmap : h->structs().elems) {
                for (auto entry : fmap)
                    workValues.push_back(&entry.value);
            }
            break;
        case StorageKind::FuncHandle:
            for (const Value &cap : h->funcHandle().captures)
                workValues.push_back(&cap);
            break;
        case StorageKind::Object:
            for (const auto &arc : h->object().states) {
                if (!arc)
                    continue;
                ObjectState *st = arc.get();
                keel::i32 *sRef = stateTrialRef.get(st);
                if (!sRef) {
                    const keel::i32 baseRefs = keel::as<keel::i32>(arc.use_count())
                                             - (st->hasFinalizerRef ? 1 : 0);
                    sRef = stateTrialRef.try_insert(st, baseRefs).value;
                    stateArc.put(st, arc);
                }
                const keel::i32 rem = --(*sRef);
                if (rem == 0 && !h->object().isHandle && !st->deleted) {
                    pushProps(st);
                }
            }
            break;
        default:
            break;
        }
    }

    // Pass 2: Rescue every ObjectState reachable from any externally-held root.
    keel::HashSet<const ObjectState *> rescuedStates(sa);
    keel::HashSet<const HeapObject *> visitedHeaps(sa);
    keel::Array<const ObjectState *> rescueStack(sa);

    for (ObjectState *u = liveHead; u; u = u->gcNext) {
        const keel::i32 *rp = stateTrialRef.get(u);
        if (!rp || *rp > 0) {
            if (rescuedStates.insert(u))
                rescueStack.push_back(u);
        }
    }
    for (const auto &arc : finalizerRefs) {
        if (!arc)
            continue;
        ObjectState *u = arc.get();
        const keel::i32 *rp = stateTrialRef.get(u);
        if (!rp || *rp > 0) {
            if (rescuedStates.insert(u))
                rescueStack.push_back(u);
        }
    }

    while (!rescueStack.empty() || !workValues.empty()) {
        while (!rescueStack.empty()) {
            const ObjectState *st = rescueStack.back();
            rescueStack.pop_back();
            if (!st->deleted)
                pushProps(st);
        }
        while (!workValues.empty()) {
            const Value *vp = workValues.back();
            workValues.pop_back();
            if (!vp || !ValueInternalAccess::isHeap(*vp))
                continue;
            const HeapObject *h = ValueInternalAccess::heap(*vp);
            if (h->kind != StorageKind::Cell && h->kind != StorageKind::Struct
                && h->kind != StorageKind::Object && h->kind != StorageKind::FuncHandle) {
                continue;
            }
            if (!visitedHeaps.insert(h))
                continue;
            switch (h->kind) {
            case StorageKind::Cell:
                for (const Value &elem : h->cells().items)
                    workValues.push_back(&elem);
                break;
            case StorageKind::Struct:
                for (const auto &fmap : h->structs().elems) {
                    for (auto entry : fmap)
                        workValues.push_back(&entry.value);
                }
                break;
            case StorageKind::FuncHandle:
                for (const Value &cap : h->funcHandle().captures)
                    workValues.push_back(&cap);
                break;
            case StorageKind::Object:
                for (const auto &arc : h->object().states) {
                    if (arc && rescuedStates.insert(arc.get()))
                        rescueStack.push_back(arc.get());
                }
                break;
            default:
                break;
            }
        }
    }

    // Pass 3: Emit provably unreachable handle ObjectStates.
    keel::HashSet<const ObjectState *> emitted(sa);
    for (ObjectState *u = liveHead; u; u = u->gcNext) {
        if (u->deleted || rescuedStates.contains(u))
            continue;
        const keel::i32 *rp = stateTrialRef.get(u);
        if (rp && *rp <= 0) {
            if (const auto *ap = stateArc.get(u); ap && *ap && emitted.insert(u))
                outGarbage.push_back(*ap);
        }
    }
    for (const auto &arc : finalizerRefs) {
        if (!arc || arc->deleted || rescuedStates.contains(arc.get()))
            continue;
        const keel::i32 *rp = stateTrialRef.get(arc.get());
        if (rp && *rp <= 0 && emitted.insert(arc.get()))
            outGarbage.push_back(arc);
    }
}

} // namespace numkit
