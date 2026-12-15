#include "value_internal.hpp"

namespace numkit {

namespace {

// Make `v` a fresh empty (0x0) object array of `proto`'s class, if it is
// not already an object. Shared by the slice-assign entry points.
void ensureObjectArrayLike(Value &v, const Value &proto, keel::Allocator *mr)
{
    if (v.isObject())
        return;
    const keel::StringRef protoCls = objects::classNameRef(proto);
    HeapGuard h(HeapObject::create(StorageKind::Object, ValueType::OBJECT, mr));
    h->object().className = keel::String(protoCls, h->alloc);
    h->object().isHandle = objects::isHandle(proto);
    const HeapObject *ph = ValueInternalAccess::heap(proto);
    h->object().meta = (h->object().isHandle || !ph->object().meta)
        ? ph->object().meta
        : ph->object().meta->clone(mr);
    h->dims = Dims(keel::usize{0}, keel::usize{0}); // 0x0; `{0,0}` would pick the ptr ctor
    v = ValueInternalAccess::fromHeap(h.release());
}

} // namespace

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
            clsName = objects::classNameRef(elems[i]);
            handle = objects::isHandle(elems[i]);
            if (const ObjectState *st = objects::stateConst(elems[i]))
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
                    objects::createArray(clsName, elems[i].dims(), keel::move(states), handle, mr));
                continue;
            }
            throw numkit::Error(
                "Cannot concatenate an object with a non-object value");
        }
        const keel::StringRef otherCls = objects::classNameRef(elems[i]);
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


    ConstObjectView::ConstObjectView(const Value &v) noexcept
    {
        if (!v.isObject())
            return;
        const HeapObject *h = ValueInternalAccess::heap(v);
        valid_ = true;
        className_ = h->object().className.as_ref();
        isHandle_ = h->object().isHandle;
        meta_ = h->object().meta ? h->object().meta.get() : nullptr;
        const auto &st = h->object().states;
        states_ = keel::ArrayRef<keel::Arc<ObjectState>>(st.data(), st.size());
    }

    MutObjectView::MutObjectView(Value &v)
    {
        if (!v.isObject())
            return;
        ValueInternalAccess::detach(v);
        heap_ = ValueInternalAccess::heap(v);
        auto &st = heap_->object().states;
        states_ = keel::MutArrayRef<keel::Arc<ObjectState>>(st.data(), st.size());
    }

    void MutObjectView::setMeta(keel::Arc<NativePayload> meta)
    {
        if (heap_)
            heap_->object().meta = keel::move(meta);
    }

namespace objects {

Value create(keel::StringRef className,
             keel::Arc<ObjectState> state, bool isHandle,
             keel::Allocator *mr)
{
    HeapGuard h(HeapObject::create(StorageKind::Object, ValueType::OBJECT, mr));
    h->dims = {1, 1};
    h->object().className = keel::String(className, h->alloc);
    if (state && state->className.empty())
        state->className = keel::String::from(className, h->alloc);
    h->object().states.push_back(keel::move(state));
    h->object().isHandle = isHandle;
    return ValueInternalAccess::fromHeap(h.release());
}

Value createArray(keel::StringRef className, const Dims &dims,
                  keel::Array<keel::Arc<ObjectState>> states, bool isHandle,
                  keel::Allocator *mr)
{
    HeapGuard h(HeapObject::create(StorageKind::Object, ValueType::OBJECT, mr));
    h->dims = dims;
    h->object().className = keel::String(className, h->alloc);
    for (auto &s : states) {
        if (s && s->className.empty())
            s->className = keel::String::from(className, h->alloc);
    }
    if (states.allocator() == h->alloc) {
        h->object().states = keel::move(states);
    } else {
        h->object().states.reserve(states.size());
        for (auto &s : states)
            h->object().states.push_back(keel::move(s));
    }
    h->object().isHandle = isHandle;
    return ValueInternalAccess::fromHeap(h.release());
}

keel::StringRef classNameRef(const Value &v)
{
    if (v.isObject())
        return ValueInternalAccess::heap(v)->object().className.as_ref();
    return {};
}
keel::String className(const Value &v, keel::Allocator *alloc)
{
    return keel::String(classNameRef(v), alloc);
}
bool isHandle(const Value &v)
{
    return v.isObject() && ValueInternalAccess::heap(v)->object().isHandle;
}
keel::usize count(const Value &v)
{
    return v.isObject() ? ValueInternalAccess::heap(v)->object().states.size() : 0u;
}
const ObjectState *stateConst(const Value &v)
{
    return ConstObjectView(v).stateConst();
}
ObjectState *stateMut(Value &v)
{
    return MutObjectView(v).stateMut();
}
const ObjectState *stateAt(const Value &v, keel::usize i)
{
    return ConstObjectView(v).stateAt(i);
}
ObjectState *stateMutAt(Value &v, keel::usize i)
{
    return MutObjectView(v).stateMutAt(i);
}
keel::Arc<ObjectState> stateArcAt(const Value &v, keel::usize i)
{
    return ConstObjectView(v).stateArcAt(i);
}
void setMeta(Value &v, keel::Arc<NativePayload> meta)
{
    MutObjectView(v).setMeta(keel::move(meta));
}
const NativePayload *metaConst(const Value &v) noexcept
{
    return ConstObjectView(v).metaConst();
}

Value gather(const Value &v, const keel::usize *srcLinear, const Dims &resultDims,
             keel::Allocator *mr)
{
    if (!v.isObject())
        return Value();
    const HeapObject *vh = ValueInternalAccess::heap(v);
    if (!mr)
        mr = vh->alloc ? vh->alloc : keel::default_allocator();
    const bool handle = vh->object().isHandle;
    const keel::usize n = resultDims.numel();
    HeapGuard h(HeapObject::create(StorageKind::Object, ValueType::OBJECT, mr));
    h->object().className = keel::String(vh->object().className.as_ref(), h->alloc);
    h->object().isHandle = handle;
    h->object().meta = (handle || !vh->object().meta)
        ? vh->object().meta
        : vh->object().meta->clone(mr);
    h->dims = resultDims;
    h->object().states.reserve(n);
    keel::StringRef gatheredConcrete;
    bool allConcrete = (n > 0);
    for (keel::usize k = 0; k < n; ++k) {
        keel::usize s = srcLinear[k];
        if (s >= vh->object().states.size())
            throw numkit::Error("Index exceeds the number of array elements.");
        const auto &src = vh->object().states[s];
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
    return ValueInternalAccess::fromHeap(h.release());
}

Value subArray(const Value &v, keel::ArrayRef<keel::usize> idxs,
               keel::Allocator *mr)
{
    if (!v.isObject())
        return Value();
    bool colResult = (v.dims().cols() == 1 && v.dims().rows() > 1);
    Dims d = (idxs.size() == 1) ? Dims(1, 1)
           : (colResult ? Dims(idxs.size(), keel::usize{1}) : Dims(keel::usize{1}, idxs.size()));
    return gather(v, idxs.data(), d, mr);
}

Value reshape(const Value &v, const Dims &newDims, keel::Allocator *mr)
{
    if (!v.isObject())
        return Value();
    const HeapObject *vh = ValueInternalAccess::heap(v);
    // Identity gather (column-major order preserved) into the new shape.
    const keel::usize n = vh->object().states.size();
    keel::SmallArray<keel::usize, 32> idx(n, mr ? mr : keel::default_allocator());
    for (keel::usize i = 0; i < n; ++i)
        idx[i] = i;
    return gather(v, idx.data(), newDims, mr);
}

Value concatN(const Value *parts, keel::usize count, const Dims &outDims,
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
            clsName = classNameRef(parts[i]);
            handle = isHandle(parts[i]);
            found = true;
        } else {
            const keel::StringRef otherCls = classNameRef(parts[i]);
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
        if (parts[i].isObject()) {
            const HeapObject *ph = ValueInternalAccess::heap(parts[i]);
            if (ph->object().meta) {
                h->object().meta = (handle)
                    ? ph->object().meta
                    : ph->object().meta->clone(mr);
                break;
            }
        }
    }
    h->dims = outDims;
    for (keel::usize i = 0; i < count; ++i) {
        if (!parts[i].isObject())
            continue;
        for (const auto &st : ValueInternalAccess::heap(parts[i])->object().states)
            h->object().states.push_back((handle || !st) ? st : st->deepCopy(mr));
    }
    return ValueInternalAccess::fromHeap(h.release());
}

Value transpose(const Value &v, keel::Allocator *mr)
{
    if (!v.isObject())
        return Value();
    const HeapObject *vh = ValueInternalAccess::heap(v);
    const keel::usize R = vh->dims.rows(), C = vh->dims.cols();
    keel::SmallArray<keel::usize, 32> src(R * C, mr ? mr : keel::default_allocator());
    // result is C×R; result(i,j) [col-major k=j*C+i] = src(j,i) [k=i*R+j].
    for (keel::usize j = 0; j < R; ++j)     // result columns
        for (keel::usize i = 0; i < C; ++i) // result rows
            src[j * C + i] = i * R + j;
    return gather(v, src.data(), Dims(C, R), mr);
}

void assignLinear(Value &v, keel::ArrayRef<keel::usize> pos, const Value &rhs,
                  const Value &fill, keel::Allocator *mr)
{
    const HeapObject *vh0 = ValueInternalAccess::isHeap(v) ? ValueInternalAccess::heap(v) : nullptr;
    const HeapObject *rh0 = ValueInternalAccess::isHeap(rhs) ? ValueInternalAccess::heap(rhs) : nullptr;
    if (!mr)
        mr = (vh0 && vh0->alloc) ? vh0->alloc
                                 : ((rh0 && rh0->alloc) ? rh0->alloc : keel::default_allocator());
    ensureObjectArrayLike(v, rhs, mr);
    ValueInternalAccess::detach(v); // HeapObject-level COW before in-place growth/store
    HeapObject *vh = ValueInternalAccess::heap(v);
    const bool handle = vh->object().isHandle;
    auto sharedOf = [](const Value &val) -> keel::Arc<ObjectState> {
        return (val.isObject() && !ValueInternalAccess::heap(val)->object().states.empty())
            ? ValueInternalAccess::heap(val)->object().states.front()
            : keel::Arc<ObjectState>{};
    };
    auto indep = [&](const keel::Arc<ObjectState> &s) {
        return s ? s->deepCopy(mr) : s; // independent default for gaps
    };
    // RHS feeds one element per target, or a scalar broadcast to all.
    const keel::usize rn = rhs.isObject() ? count(rhs) : 0u;
    const bool broadcast = (rn == 1);
    if (!broadcast && rn != pos.size())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a "
            "different number of elements.");
    auto rhsSlot = [&](keel::usize k) -> keel::Arc<ObjectState> {
        const auto &sp = ValueInternalAccess::heap(rhs)->object().states[broadcast ? 0 : k];
        return handle ? sp : (sp ? sp->deepCopy(mr) : sp); // alias vs deep copy
    };

    keel::usize maxPos = 0;
    for (keel::usize p : pos)
        maxPos = keel::max(maxPos, p + 1);
    auto &states = vh->object().states;
    if (maxPos > states.size()) {
        // Out-of-bounds linear growth is only defined for a vector (or empty);
        // growing a proper matrix via a single linear index is ambiguous.
        if (vh->dims.rows() > 1 && vh->dims.cols() > 1)
            throw numkit::Error(
                "Unable to grow a 2-D object array via a single linear index");
        const bool col = vh->dims.cols() == 1 && vh->dims.rows() > 1;
        keel::Arc<ObjectState> fillState = sharedOf(fill);
        while (states.size() < maxPos)
            states.push_back(indep(fillState));
        vh->dims = col ? Dims(states.size(), keel::usize{1}) : Dims(keel::usize{1}, states.size());
    }
    for (keel::usize k = 0; k < pos.size(); ++k)
        states[pos[k]] = rhsSlot(k);
}

void assignND(Value &v, keel::ArrayRef<keel::Array<keel::usize>> perDim,
              const Value &rhs, const Value &fill,
              keel::Allocator *mr)
{
    const HeapObject *vh0 = ValueInternalAccess::isHeap(v) ? ValueInternalAccess::heap(v) : nullptr;
    const HeapObject *rh0 = ValueInternalAccess::isHeap(rhs) ? ValueInternalAccess::heap(rhs) : nullptr;
    if (!mr)
        mr = (vh0 && vh0->alloc) ? vh0->alloc
                                 : ((rh0 && rh0->alloc) ? rh0->alloc : keel::default_allocator());
    ensureObjectArrayLike(v, rhs, mr);
    ValueInternalAccess::detach(v);
    HeapObject *vh = ValueInternalAccess::heap(v);
    const bool handle = vh->object().isHandle;
    auto sharedOf = [](const Value &val) -> keel::Arc<ObjectState> {
        return (val.isObject() && !ValueInternalAccess::heap(val)->object().states.empty())
            ? ValueInternalAccess::heap(val)->object().states.front()
            : keel::Arc<ObjectState>{};
    };
    auto indep = [&](const keel::Arc<ObjectState> &s) {
        return s ? s->deepCopy(mr) : s;
    };

    const keel::i32 curNd = vh->dims.ndim();
    const keel::i32 nd = keel::max(keel::as<keel::i32>(perDim.size()), curNd);
    keel::SmallArray<keel::usize, Dims::kMaxRank> newSize(keel::as<keel::usize>(nd), mr);
    for (keel::i32 d = 0; d < nd; ++d) {
        keel::usize cur = (d < curNd) ? vh->dims.dim(d) : 1;
        keel::usize need = 1;
        if (d < keel::as<keel::i32>(perDim.size()))
            for (keel::usize p : perDim[keel::as<keel::usize>(d)])
                need = keel::max(need, p + 1);
        newSize[keel::as<keel::usize>(d)] = keel::max(cur, need);
    }
    Dims newDims(newSize.data(), nd);

    keel::usize ntargets = 1;
    for (const auto &l : perDim)
        ntargets *= l.size();
    const keel::usize rn = rhs.isObject() ? count(rhs) : 0u;
    const bool broadcast = (rn == 1);
    if (!broadcast && rn != ntargets)
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a "
            "different number of elements.");
    auto rhsSlot = [&](keel::usize k) -> keel::Arc<ObjectState> {
        const auto &sp = ValueInternalAccess::heap(rhs)->object().states[broadcast ? 0 : k];
        return handle ? sp : (sp ? sp->deepCopy(mr) : sp);
    };

    if (!(newDims == vh->dims)) {
        // Re-layout into the grown shape: default-fill, then move each old
        // element from its old column-major slot to its new one.
        keel::Array<keel::Arc<ObjectState>> neu(newDims.numel(), vh->alloc);
        keel::Arc<ObjectState> fillState = sharedOf(fill);
        for (auto &s : neu)
            s = indep(fillState);
        keel::usize oldStr[Dims::kMaxRank];
        keel::usize newStr[Dims::kMaxRank];
        computeStridesColMajor(vh->dims, oldStr);
        computeStridesColMajor(newDims, newStr);
        const keel::usize oldN = vh->object().states.size();
        for (keel::usize k = 0; k < oldN; ++k) {
            keel::usize newLin = 0;
            for (keel::i32 d = 0; d < curNd; ++d)
                newLin += ((k / oldStr[d]) % vh->dims.dim(d)) * newStr[d];
            neu[newLin] = keel::move(vh->object().states[k]);
        }
        vh->object().states = keel::move(neu);
        vh->dims = newDims;
    }

    if (ntargets == 0)
        return;
    keel::usize str[Dims::kMaxRank];
    computeStridesColMajor(vh->dims, str);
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
        vh->object().states[lin] = rhsSlot(k++);
    } while (incrementCoords(coords.data(), iter));
}

} // namespace objects


} // namespace numkit
