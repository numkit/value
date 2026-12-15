#include "value_internal.hpp"

namespace numkit {

// Concatenate object elements (all the same class) into a 1×N row
// (vertical=false) or N×1 column object array, applying the per-element
// value/handle rule (value classes deep-copy, handle classes alias).
// Throws if objects are mixed with non-objects or different classes.
Value ValueInternalAccess::concatObjects(const Value *elems, keel::usize count, bool vertical,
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
                    st->native = protoNative->fromScalarDouble(elemAt(elems[i], k).toScalar(), mr);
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
    HeapGuard h(HeapObject::create(StorageKind::Object, ValueType::OBJECT, mr));
    h->object().className = keel::String(clsName, h->alloc);
    h->object().isHandle = handle;
    auto pushState = [&](const keel::Arc<ObjectState> &st) {
        h->object().states.push_back((handle || !st) ? st : st->deepCopy(mr));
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
            for (const auto &st : o->heap_->object().states)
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
                    pushState(o->heap_->object().states[j * orow + r]);
            }
        h->dims = Dims(rows, cols);
    }
    Value out;
    out.heap_ = h.release();
    return out;
}


keel::StringRef Value::objectClassNameRef() const
{
    if (isObject())
        return heap_->object().className.as_ref();
    return {};
}
keel::String Value::objectClassName(keel::Allocator *alloc) const
{
    return keel::String(objectClassNameRef(), alloc);
}
bool Value::objectIsHandle() const
{
    return isObject() && heap_->object().isHandle;
}
keel::usize Value::objectCount() const
{
    return isObject() ? heap_->object().states.size() : 0;
}
const ObjectState *Value::objectStateConst() const
{
    return (isObject() && !heap_->object().states.empty())
        ? heap_->object().states.front().get()
        : nullptr;
}
ObjectState *Value::objectStateMut()
{
    if (!isObject() || heap_->object().states.empty())
        return nullptr;
    detach(); // COW: applies the value/handle clone rule before mutation
    return heap_->object().states.front().get();
}
const ObjectState *Value::objectStateAt(keel::usize i) const
{
    return (isObject() && i < heap_->object().states.size())
        ? heap_->object().states[i].get()
        : nullptr;
}
ObjectState *Value::objectStateMutAt(keel::usize i)
{
    if (!isObject() || i >= heap_->object().states.size())
        return nullptr;
    detach(); // COW before mutation (value/handle rule applies per element)
    return heap_->object().states[i].get();
}
keel::Arc<ObjectState> Value::objectStateArcAt(keel::usize i) const
{
    return (isObject() && i < heap_->object().states.size())
        ? heap_->object().states[i]
        : keel::Arc<ObjectState>{};
}
void Value::setObjectMeta(keel::Arc<NativePayload> meta)
{
    if (!isObject())
        return;
    detach();
    heap_->object().meta = keel::move(meta);
}
const NativePayload *Value::objectMetaConst() const noexcept
{
    return (isObject() && heap_->object().meta) ? heap_->object().meta.get() : nullptr;
}

Value Value::objectGather(const keel::usize *srcLinear, const Dims &resultDims,
                          keel::Allocator *mr) const
{
    if (!isObject())
        return Value();
    if (!mr)
        mr = heap_->alloc ? heap_->alloc : keel::default_allocator();
    const bool handle = heap_->object().isHandle;
    const keel::usize n = resultDims.numel();
    HeapGuard h(HeapObject::create(StorageKind::Object, ValueType::OBJECT, mr));
    h->object().className = keel::String(heap_->object().className.as_ref(), h->alloc);
    h->object().isHandle = handle;
    h->object().meta = (handle || !heap_->object().meta)
        ? heap_->object().meta
        : heap_->object().meta->clone(mr);
    h->dims = resultDims;
    h->object().states.reserve(n);
    keel::StringRef gatheredConcrete;
    bool allConcrete = (n > 0);
    for (keel::usize k = 0; k < n; ++k) {
        keel::usize s = srcLinear[k];
        if (s >= heap_->object().states.size())
            throw numkit::Error("Index exceeds the number of array elements.");
        const auto &src = heap_->object().states[s];
        // value class → independent copy (safe to mutate); handle → alias.
        h->object().states.push_back((handle || !src) ? src : src->deepCopy(mr));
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
        h->object().className = keel::String(gatheredConcrete, h->alloc);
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
    const keel::usize n = heap_->object().states.size();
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
    HeapGuard h(HeapObject::create(StorageKind::Object, ValueType::OBJECT, mr));
    h->object().className = keel::String(clsName, h->alloc);
    h->object().isHandle = handle;
    for (keel::usize i = 0; i < count; ++i) {
        if (parts[i].isObject() && parts[i].heap_->object().meta) {
            h->object().meta = (handle)
                ? parts[i].heap_->object().meta
                : parts[i].heap_->object().meta->clone(mr);
            break;
        }
    }
    h->dims = outDims;
    for (keel::usize i = 0; i < count; ++i) {
        if (!parts[i].isObject())
            continue;
        for (const auto &st : parts[i].heap_->object().states)
            h->object().states.push_back((handle || !st) ? st : st->deepCopy(mr));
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
    HeapGuard h(HeapObject::create(StorageKind::Object, ValueType::OBJECT, mr));
    h->object().className = keel::String(protoCls, h->alloc);
    h->object().isHandle = proto.objectIsHandle();
    h->object().meta = (h->object().isHandle || !proto.heap_->object().meta)
        ? proto.heap_->object().meta
        : proto.heap_->object().meta->clone(mr);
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
    const bool handle = heap_->object().isHandle;
    auto sharedOf = [](const Value &v) -> keel::Arc<ObjectState> {
        return (v.isObject() && !v.heap_->object().states.empty())
            ? v.heap_->object().states.front()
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
        const auto &sp = rhs.heap_->object().states[broadcast ? 0 : k];
        return handle ? sp : (sp ? sp->deepCopy(mr) : sp); // alias vs deep copy
    };

    keel::usize maxPos = 0;
    for (keel::usize p : pos)
        maxPos = keel::max(maxPos, p + 1);
    auto &states = heap_->object().states;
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
    const bool handle = heap_->object().isHandle;
    auto sharedOf = [](const Value &v) -> keel::Arc<ObjectState> {
        return (v.isObject() && !v.heap_->object().states.empty())
            ? v.heap_->object().states.front()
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
        const auto &sp = rhs.heap_->object().states[broadcast ? 0 : k];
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
        const keel::usize oldN = heap_->object().states.size();
        for (keel::usize k = 0; k < oldN; ++k) {
            keel::usize newLin = 0;
            for (keel::i32 d = 0; d < curNd; ++d)
                newLin += ((k / oldStr[d]) % heap_->dims.dim(d)) * newStr[d];
            neu[newLin] = keel::move(heap_->object().states[k]);
        }
        heap_->object().states = keel::move(neu);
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
        heap_->object().states[lin] = rhsSlot(k++);
    } while (incrementCoords(coords.data(), iter));
}


} // namespace numkit
