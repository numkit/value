// src/heap_object.cpp
#include <numkit/value/detail/heap_object.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/vm_fast.hpp>

#include <keel/hash_set.h>

namespace numkit {

HeapObject *HeapObject::create(keel::Allocator *alloc)
{
    keel::Allocator *a = alloc ? alloc : keel::default_allocator();
    void *mem = a->try_alloc_bytes(sizeof(HeapObject), alignof(HeapObject));
    if (!mem)
        throwOutOfMemory(sizeof(HeapObject));
    return ::new (mem) HeapObject(a);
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
    if (buffer) {
        if (buffer->release())
            DataBuffer::destroy(buffer);
    }
    allocDelete(cellData);
    allocDelete(structArray);
    allocDelete(fieldOrder);
    allocDelete(funcName);
    allocDelete(funcSource);
    allocDelete(objClass);
    if (sparseData) {
        destroySparseData(sparseData, alloc);
        sparseData = nullptr;
    }
}

HeapObject *HeapObject::clone() const
{
    keel::Allocator *ca = alloc ? alloc : keel::default_allocator();
    HeapGuard h(HeapObject::create(ca));
    h->type = type;
    h->dims = dims;
    if (buffer) {
        const keel::usize es = elementSize(type);
        const keel::usize copyBytes =
            (es > 0) ? keel::min(dims.numel() * es, buffer->bytes()) : buffer->bytes();
        if (copyBytes > 0) {
            h->buffer = DataBuffer::create(copyBytes, ca);
            keel::mem_copy(h->buffer->data(), buffer->data(), copyBytes);
        }
    }
    if (cellData)
        h->cellData = h->allocNew<keel::Array<Value>>(cellData->clone(ca));
    if (structArray)
        h->structArray = h->allocNew<keel::Array<keel::HashMap<keel::String, Value>>>(structArray->clone(ca));
    if (fieldOrder)
        h->fieldOrder = h->allocNew<keel::Array<keel::String>>(fieldOrder->clone(ca));
    if (funcName)
        h->funcName = h->allocNew<keel::String>(funcName->clone(ca));
    if (funcSource)
        h->funcSource = h->allocNew<keel::String>(funcSource->clone(ca));
    if (objClass) {
        h->objClass = h->allocNew<keel::String>(objClass->clone(ca));
        h->objIsHandle = objIsHandle;
        h->objMeta = (objIsHandle || !objMeta) ? objMeta : objMeta->clone(ca);
        h->objStates.reserve(objStates.size());
        for (const auto &st : objStates) {
            if (objIsHandle || !st)
                h->objStates.push_back(st);
            else
                h->objStates.push_back(st->deepCopy(ca));
        }
    }
    if (sparseData)
        h->sparseData = cloneSparseData(sparseData, ca);
    return h.release();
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
        if (!vp || !vp->isHeap())
            continue;
        const HeapObject *h = vp->heap_;
        if (h->type != ValueType::CELL && h->type != ValueType::CSL
            && h->type != ValueType::STRUCT && h->type != ValueType::OBJECT) {
            continue;
        }
        keel::i32 *hRef = heapTrialRef.get(h);
        if (!hRef) {
            hRef = heapTrialRef.try_insert(h, h->loadRefCount()).value;
        }
        if (--(*hRef) != 0)
            continue;

        if ((h->type == ValueType::CELL || h->type == ValueType::CSL) && h->cellData) {
            for (const Value &elem : *h->cellData)
                workValues.push_back(&elem);
        } else if (h->type == ValueType::STRUCT && h->structArray) {
            for (const auto &fmap : *h->structArray) {
                for (auto entry : fmap)
                    workValues.push_back(&entry.value);
            }
        } else if (h->type == ValueType::OBJECT) {
            for (const auto &arc : h->objStates) {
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
                if (rem == 0 && !h->objIsHandle && !st->deleted) {
                    pushProps(st);
                }
            }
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
            if (!vp || !vp->isHeap())
                continue;
            const HeapObject *h = vp->heap_;
            if (h->type != ValueType::CELL && h->type != ValueType::CSL
                && h->type != ValueType::STRUCT && h->type != ValueType::OBJECT) {
                continue;
            }
            if (!visitedHeaps.insert(h))
                continue;
            if ((h->type == ValueType::CELL || h->type == ValueType::CSL) && h->cellData) {
                for (const Value &elem : *h->cellData)
                    workValues.push_back(&elem);
            } else if (h->type == ValueType::STRUCT && h->structArray) {
                for (const auto &fmap : *h->structArray) {
                    for (auto entry : fmap)
                        workValues.push_back(&entry.value);
                }
            } else if (h->type == ValueType::OBJECT) {
                for (const auto &arc : h->objStates) {
                    if (arc && rescuedStates.insert(arc.get()))
                        rescueStack.push_back(arc.get());
                }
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
