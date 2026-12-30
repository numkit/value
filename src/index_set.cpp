#include "value_internal.hpp"
#include "assign_detail.hpp"
#include <numkit/value/sparse_ops.hpp>

namespace numkit {

namespace {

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
        if (!rhs.isCell())
            throw numkit::Error(
                keel::format_small<96>("Conversion to cell from {} is not possible",
                                       mtypeName(rhs.type())).c_str());
        if (rhs.isScalar()) {
            const Value &elem = cells::at(rhs, 0);
            for (keel::usize k = 0; k < count; ++k)
                cells::atMut(dst, idxAt(k)) = elem;
        } else {
            for (keel::usize k = 0; k < count; ++k)
                cells::atMut(dst, idxAt(k)) = cells::at(rhs, k);
        }
        return;
    }

    if (dst.type() == ValueType::STRING) {
        if (isScalarForDest(dst, rhs)) {
            if (rhs.isString()) {
                for (keel::usize k = 0; k < count; ++k)
                    strings::copySlot(dst, idxAt(k), rhs, 0);
            } else if (rhs.isChar()) {
                const keel::StringRef sr = rhs.asStringRef();
                for (keel::usize k = 0; k < count; ++k)
                    strings::elemSet(dst, idxAt(k), sr);
            } else {
                const keel::String s = rhs.toString();
                for (keel::usize k = 0; k < count; ++k)
                    strings::elemSet(dst, idxAt(k), s);
            }
        } else if (rhs.isString()) {
            for (keel::usize k = 0; k < count; ++k)
                strings::copySlot(dst, idxAt(k), rhs, k);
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

void elemSet(Value &self, keel::usize idx, const Value &val)
{
    // Promote double/single->complex if assigning complex value
    if ((self.type() == ValueType::DOUBLE || self.type() == ValueType::SINGLE) && val.isComplex())
        coerce::promoteToComplex(self);
    writeScalar(self, idx, val);
}

void indexSet(Value &self, const keel::usize *indices, keel::usize count, const Value &val)
{
    if ((&self) == &val && indices == nullptr && count == self.numel())
        return;
    Value selfCopy;
    const Value &rhs = ((&self) == &val) ? (selfCopy = val, selfCopy) : val;

    if (self.isSparse()) {
        sparseIndexSet1D(self, indices, count, rhs);
        return;
    }

    if ((self.type() == ValueType::DOUBLE || self.type() == ValueType::SINGLE) && rhs.isComplex())
        coerce::promoteToComplex(self);

    if (!isScalarForDest(self, rhs) && count != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (count == 0)
        return;

    if (vm::isLogicalScalar(self)) {
        assignInlineLogicalScalar(self, count, rhs);
        return;
    }

    if (dispatchPrimitiveAssign(self.type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(self);
                if (indices == nullptr) {
                    keel::fill_n(dst, count, sv);
                } else {
                    for (keel::usize k = 0; k < count; ++k)
                        dst[indices[k]] = sv;
                }
                return;
            }
            Tag::checkSourceType(rhs);
            T *dst = Tag::mutPtr(self);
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

    scatterNonPrimitive1D(self, count, rhs,
                          [indices](keel::usize k) noexcept { return subIdx(indices, k); });
}

void indexSetByDouble(Value &self, const Value &idx, const Value &val, keel::Allocator *mr)
{
    Value idxCopy;
    const Value &ix = ((&self) == &idx) ? (idxCopy = idx, idxCopy) : idx;
    Value valCopy;
    const Value &rhs = ((&self) == &val) ? (valCopy = val, valCopy) : val;

    if (self.isSparse()) {
        const keel::usize count = ix.numel();
        const keel::f64 *ixd = ix.data<keel::f64>();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto ids = scratch.alloc_slice<keel::usize>(count);
        for (keel::usize k = 0u; k < count; ++k)
            ids[k] = checkedScalarIndex(ixd[k]);
        sparseIndexSet1D(self, ids.data(), count, rhs, mr);
        return;
    }

    const keel::usize count = ix.numel();
    const keel::f64 *ixd = ix.data<keel::f64>();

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
        k0 = checkedScalarIndex(v0);
        k1 = checkedScalarIndex(v1);
        k2 = checkedScalarIndex(v2);
        k3 = checkedScalarIndex(v3);
        maxIdx = keel::max(maxIdx, keel::max(keel::max(k0, k1), keel::max(k2, k3)));
    }
    for (; i < count; ++i) {
        keel::usize k = 0;
        if (!tryIndex0(ixd[i], k)) [[unlikely]]
            k = checkedScalarIndex(ixd[i]);
        if (k > maxIdx) maxIdx = k;
    }

    if (!isScalarForDest(self, rhs) && count != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (count == 0)
        return;

    if ((self.isUnset() || self.isDeleted()) && rhs.isCell())
        self = cells::create(0, 0, mr);
    if (self.isEmpty() || maxIdx >= self.numel())
        ensureSize(self, maxIdx, mr);

    if ((self.type() == ValueType::DOUBLE || self.type() == ValueType::SINGLE) && rhs.isComplex())
        coerce::promoteToComplex(self, mr);

    if (vm::isLogicalScalar(self)) {
        assignInlineLogicalScalar(self, count, rhs);
        return;
    }

    // Pass 2: every ixd[k] is now guaranteed to be an exact integer in [1, numel()].
    if (dispatchPrimitiveAssign(self.type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            if (rhs.isScalar()) {
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(self);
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
            T *dst = Tag::mutPtr(self);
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

    scatterNonPrimitive1D(self, count, rhs,
                          [ixd](keel::usize k) noexcept { return keel::as<keel::usize>(ixd[k]) - 1; });
}

void indexSet1D(Value &self, const Value &idx, const Value &val, keel::Allocator *mr)
{
    if (!val.isStruct() && !self.isStruct()) {
        if (idx.isLogical()) {
            if (idx.isSparse()) {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                auto mask = scratch.alloc_slice<keel::u8>(idx.numel());
                coerce::copyAsLogicalBytes(idx, mask);
                logicalIndexSet(self, mask.data(), idx.numel(), val, mr);
                return;
            }
            logicalIndexSet(self, idx.logicalSpan().data(), idx.numel(), val, mr);
            return;
        }
        if (idx.type() == ValueType::DOUBLE) {
            indexSetByDouble(self, idx, val, mr);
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
    auto indices = resolveIndicesUnchecked(idx, mr);
    if (!isScalarForDest(self, val) && val.numel() != indices.size())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (!indices.empty()) {
        if ((self.isUnset() || self.isDeleted()) && val.isCell())
            self = cells::create(0, 0, mr);
        keel::usize maxIdx = 0;
        for (keel::usize u : indices)
            maxIdx = keel::max(maxIdx, u);
        if (self.isEmpty() || maxIdx >= self.numel())
            ensureSize(self, maxIdx, mr);
    }
    indexSet(self, indices.data(), indices.size(), val);
}

void logicalIndexSet(Value &self, const keel::u8 *mask, keel::usize maskLen,
                            const Value &val, keel::Allocator *mr)
{
    Value selfCopy;
    const Value &rhs = ((&self) == &val) ? (selfCopy = val, selfCopy) : val;

    if (self.isSparse()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> ids(scratch.allocator());
        for (keel::usize i = 0u; i < maskLen; ++i)
            if (mask[i] != 0u)
                ids.push_back(i);
        sparseIndexSet1D(self, ids.data(), ids.size(), rhs, mr);
        return;
    }

    // Check if any true entry in mask extends beyond current numel() (auto-grow).
    const keel::usize oldN = self.numel();
    if (maskLen > oldN) {
        keel::usize maxTruePlusOne = 0;
        for (keel::usize i = maskLen; i > oldN; --i) {
            if (mask[i - 1] != 0) {
                maxTruePlusOne = i;
                break;
            }
        }
        if (maxTruePlusOne > 0) {
            if (!isScalarForDest(self, rhs)) {
                const keel::usize selected = countMaskTrue(mask, maxTruePlusOne);
                if (selected != rhs.numel())
                    throw numkit::Error(
                        "Unable to perform assignment because the left and right sides have a different number of elements");
            }
            if ((self.isUnset() || self.isDeleted()) && rhs.isCell())
                self = cells::create(0, 0, mr);
            if (self.isChar() && rhs.isChar()) {
                const bool isColVec = (self.dims().cols() == 1 && self.dims().rows() > 1);
                if (isColVec)
                    resize2D(self, maxTruePlusOne, 1, mr);
                else if (self.dims().isVector() || self.dims().rows() <= 1)
                    resize2D(self, 1, maxTruePlusOne, mr);
                else
                    throw numkit::Error("Index exceeds array dimensions");
            } else {
                ensureSize(self, maxTruePlusOne - 1, mr);
            }
        }
    }

    const keel::usize n = keel::min(maskLen, self.numel());

    if ((self.type() == ValueType::DOUBLE || self.type() == ValueType::SINGLE) && rhs.isComplex())
        coerce::promoteToComplex(self, mr);

    if (rhs.isScalar()) {
        if (n == 0)
            return;
        if (vm::isLogicalScalar(self)) {
            if (mask[0] != 0)
                assignInlineLogicalScalar(self, 1, rhs);
            return;
        }
        if (dispatchPrimitiveAssign(self.type(), [&](auto tag) {
                using Tag = decltype(tag);
                using T = typename Tag::Elem;
                const T sv = Tag::scalarFrom(rhs);
                T *dst = Tag::mutPtr(self);
                maskedFillScalar<Tag>(dst, mask, n, sv);
            })) {
            return;
        }
        if (self.type() == ValueType::CELL) {
            for (keel::usize i = 0; i < n; ++i)
                if (mask[i] != 0)
                    cells::atMut(self, i) = rhs;
            return;
        }
        if (self.type() == ValueType::STRING) {
            if (rhs.isString()) {
                for (keel::usize i = 0; i < n; ++i)
                    if (mask[i] != 0)
                        strings::copySlot(self, i, rhs, 0);
            } else {
                const keel::String s = rhs.toString();
                for (keel::usize i = 0; i < n; ++i)
                    if (mask[i] != 0)
                        strings::elemSet(self, i, s);
            }
            return;
        }
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i] != 0)
                writeScalar(self, i, rhs);
        return;
    }

    // Non-scalar RHS: count selected elements first and validate count.
    const keel::usize selected = countMaskTrue(mask, n);
    if (selected != rhs.numel())
        throw numkit::Error(
            "Unable to perform assignment because the left and right sides have a different number of elements");
    if (selected == 0)
        return;

    if (vm::isLogicalScalar(self)) {
        assignInlineLogicalScalar(self, 1, rhs);
        return;
    }

    if (dispatchPrimitiveAssign(self.type(), [&](auto tag) {
            using Tag = decltype(tag);
            using T = typename Tag::Elem;
            Tag::checkSourceType(rhs);
            T *dst = Tag::mutPtr(self);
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

    if (self.type() == ValueType::CELL) {
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i] != 0)
                cells::atMut(self, i) = cells::at(rhs, k++);
        return;
    }
    if (self.type() == ValueType::STRING && rhs.isString()) {
        keel::usize k = 0;
        for (keel::usize i = 0; i < n; ++i)
            if (mask[i] != 0)
                strings::copySlot(self, i, rhs, k++);
        return;
    }
    keel::usize k = 0;
    for (keel::usize i = 0; i < n; ++i)
        if (mask[i] != 0)
            writeElem(self, i, rhs, k++);
}


} // namespace numkit
