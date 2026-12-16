#include "value_internal.hpp"
#include <numkit/value/datatypes.hpp>
#include <numkit/value/sparse_ops.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <keel/tensor_layout.h>

namespace numkit {

namespace {

void validatePermOrder(const keel::i32 *perm, keel::usize n, keel::i32 arrNdims, keel::StringRef fn)
{
    if (n == 0u) {
        throw Error(keel::format("{}: perm vector must not be empty", fn),
                    0, 0, fn, "", keel::format("numkit:{}:emptyPerm", fn));
    }
    if (keel::as<keel::i32>(n) < arrNdims) {
        throw Error(keel::format("{}: order must have at least {} elements", fn, arrNdims),
                    0, 0, fn, "", keel::format("numkit:{}:tooFewDims", fn));
    }
    if (n > Dims::kMaxRank) {
        throw Error(keel::format("{}: perm length exceeds 32", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));
    }
    keel::i32 sorted[Dims::kMaxRank];
    for (keel::usize i = 0u; i < n; ++i) sorted[i] = perm[i];
    keel::sort(sorted, sorted + n);
    for (keel::usize i = 0u; i < n; ++i) {
        if (sorted[i] != keel::as<keel::i32>(i + 1u)) {
            throw Error(keel::format("{}: perm must be a permutation of 1..N", fn),
                        0, 0, fn, "", keel::format("numkit:{}:badPerm", fn));
        }
    }
}

void copyCellOrStringElem(Value &dst, keel::usize dstIdx, const Value &src, keel::usize srcIdx)
{
    if (src.type() == ValueType::STRING)
        strings::elemSet(dst, dstIdx, strings::elem(src, srcIdx));
    else
        cells::atMut(dst, dstIdx) = cells::at(src, srcIdx);
}

bool typeHasMissing(ValueType t) noexcept
{
    return t == ValueType::DOUBLE || t == ValueType::SINGLE;
}

} // namespace

Value permute(const Value &v, keel::ArrayRef<keel::i32> order1Based, keel::Allocator *alloc)
{
    const keel::usize n = order1Based.size();
    const auto &dd = v.dims();
    validatePermOrder(order1Based.data(), n, dd.ndim(), "permute");
    const keel::i32 inNd = keel::max<keel::i32>(dd.ndim(), keel::as<keel::i32>(n));
    if (inNd > Dims::kMaxRank) {
        throw Error("permute: rank exceeds 32",
                    0, 0, "permute", "", "numkit:permute:tooManyDims");
    }

    keel::i32 p[Dims::kMaxRank];
    keel::usize p0[Dims::kMaxRank];
    keel::usize inDims[Dims::kMaxRank];
    keel::usize outDimsArr[Dims::kMaxRank];
    for (keel::i32 i = 0; i < inNd; ++i) {
        p[i] = (i < keel::as<keel::i32>(n)) ? order1Based[keel::as<keel::usize>(i)] : (i + 1);
        p0[i] = keel::as<keel::usize>(p[i] - 1);
    }
    for (keel::i32 i = 0; i < inNd; ++i) inDims[i] = dd.dim(i);
    for (keel::i32 k = 0; k < inNd; ++k) outDimsArr[k] = inDims[p[k] - 1];

    if (v.isObject()) {
        Dims outDimsObj(outDimsArr, inNd);
        if (v.numel() == 0u)
            return objects::gather(v, nullptr, outDimsObj, alloc);
        keel::usize inStrides[Dims::kMaxRank];
        computeStridesColMajor(Dims(inDims, inNd), inStrides);
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        keel::Array<keel::usize> map(v.numel(), scratch.allocator());
        keel::usize outCoords[Dims::kMaxRank] = {0};
        keel::usize dstOff = 0u;
        do {
            keel::usize srcOff = 0u;
            for (keel::i32 k = 0; k < inNd; ++k)
                srcOff += outCoords[k] * inStrides[p[k] - 1];
            map[dstOff++] = srcOff;
        } while (incrementCoords(outCoords, outDimsObj));
        return objects::gather(v, map.data(), outDimsObj, alloc);
    }

    const ValueType t = v.type();
    if (t == ValueType::STRING || t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE) {
        throw Error(keel::format("permute: does not support type '{}'", mtypeName(t)),
                    0, 0, "permute", "", "numkit:permute:type");
    }

    if (t == ValueType::CELL) {
        if (inNd > 2) {
            throw Error("permute: cell array rank > 2 not supported",
                        0, 0, "permute", "", "numkit:permute:cellND");
        }
        Value r = cells::create(outDimsArr[0], inNd >= 2 ? outDimsArr[1] : 1u, alloc);
        if (v.numel() == 0u) return r;
        keel::usize inStrides[Dims::kMaxRank];
        computeStridesColMajor(Dims(inDims, inNd), inStrides);
        keel::usize outCoords[Dims::kMaxRank] = {0};
        Dims outDimsObj(outDimsArr, inNd);
        keel::usize dstOff = 0u;
        do {
            keel::usize srcOff = 0u;
            for (keel::i32 k = 0; k < inNd; ++k)
                srcOff += outCoords[k] * inStrides[p[k] - 1];
            cells::atMut(r, dstOff) = cells::at(v, srcOff);
            ++dstOff;
        } while (incrementCoords(outCoords, outDimsObj));
        return r;
    }

    bool isExactIdentity = (inNd == dd.ndim());
    for (keel::i32 k = 0; k < inNd && isExactIdentity; ++k) {
        if (p[k] != k + 1) isExactIdentity = false;
    }
    if (isExactIdentity) return v;

    Value r = Value::matrixNDUninit(outDimsArr, inNd, t, alloc);
    if (v.numel() == 0u) return r;

    keel::permute_bytes_nd(
        v.rawData(), r.rawDataMut(),
        keel::ArrayRef<keel::usize>(inDims, keel::as<keel::usize>(inNd)),
        keel::ArrayRef<keel::usize>(p0, keel::as<keel::usize>(inNd)),
        elementSize(t), alloc);
    return r;
}

Value ipermute(const Value &v, keel::ArrayRef<keel::i32> order1Based, keel::Allocator *alloc)
{
    const keel::usize n = order1Based.size();
    validatePermOrder(order1Based.data(), n, v.dims().ndim(), "ipermute");
    keel::i32 inv[Dims::kMaxRank];
    for (keel::usize i = 0u; i < n; ++i)
        inv[order1Based[i] - 1] = keel::as<keel::i32>(i + 1u);
    return permute(v, keel::ArrayRef<keel::i32>(inv, n), alloc);
}

Value flip(const Value &v, keel::i32 dim1Based, keel::Allocator *alloc)
{
    keel::i32 axis = 0;
    const auto &d = v.dims();
    if (dim1Based <= 0) {
        for (keel::i32 i = 0; i < d.ndim(); ++i) {
            if (d.dim(i) > 1u) {
                axis = i;
                break;
            }
        }
    } else {
        axis = dim1Based - 1;
    }

    if (v.isSparse())
        return sparseFlip(v, axis, alloc);

    const ValueType t = v.type();
    if (t == ValueType::CELL || t == ValueType::STRING) {
        if (d.ndim() > 2) {
            throw Error("flip: cell/string arrays support up to 2-D",
                        0, 0, "flip", "", "numkit:flip:cellRank");
        }
        const keel::usize R = d.rows(), C = d.cols();
        Value r = (t == ValueType::STRING) ? strings::array(R, C, alloc) : cells::create(R, C, alloc);
        if (v.numel() == 0u) return r;
        const keel::usize flipDim = (axis == 0) ? R : ((axis == 1) ? C : 1u);
        if (axis > 1 || flipDim <= 1u) {
            for (keel::usize i = 0u; i < v.numel(); ++i) copyCellOrStringElem(r, i, v, i);
            return r;
        }
        for (keel::usize c = 0u; c < C; ++c) {
            for (keel::usize rr = 0u; rr < R; ++rr) {
                const keel::usize outIdx = c * R + rr;
                const keel::usize srcIdx = (axis == 0) ? (c * R + (R - 1u - rr))
                                                       : ((C - 1u - c) * R + rr);
                copyCellOrStringElem(r, outIdx, v, srcIdx);
            }
        }
        return r;
    }

    if (v.isObject()) {
        const keel::i32 nd = d.ndim();
        const keel::usize flipDim = (axis < nd) ? d.dim(axis) : 1u;
        const keel::usize total = d.numel();
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        keel::Array<keel::usize> map(total, scratch.allocator());
        if (flipDim <= 1u) {
            for (keel::usize i = 0u; i < total; ++i) map[i] = i;
        } else {
            keel::usize B = 1u;
            for (keel::i32 i = 0; i < axis; ++i) B *= d.dim(i);
            keel::usize O = 1u;
            for (keel::i32 i = axis + 1; i < nd; ++i) O *= d.dim(i);
            for (keel::usize o = 0u; o < O; ++o) {
                const keel::usize outerBase = o * flipDim * B;
                for (keel::usize i = 0u; i < flipDim; ++i) {
                    for (keel::usize b = 0u; b < B; ++b)
                        map[outerBase + i * B + b] = outerBase + (flipDim - 1u - i) * B + b;
                }
            }
        }
        return objects::gather(v, map.data(), d, alloc);
    }

    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE) {
        throw Error(keel::format("flip: ND fallback does not support type '{}'", mtypeName(t)),
                    0, 0, "flip", "", "numkit:flip:typeND");
    }

    const keel::i32 nd = d.ndim();
    if (nd > Dims::kMaxRank) {
        throw Error("flip: rank exceeds 32", 0, 0, "flip", "", "numkit:flip:tooManyDims");
    }

    keel::usize outDimArr[Dims::kMaxRank];
    for (keel::i32 i = 0; i < nd; ++i) outDimArr[i] = d.dim(i);
    Value r = Value::matrixNDUninit(outDimArr, nd, t, alloc);
    if (v.numel() == 0u) return r;

    const keel::usize flipDim = (axis < nd) ? d.dim(axis) : 1u;
    keel::usize B = 1u;
    for (keel::i32 i = 0; i < axis; ++i) B *= d.dim(i);
    keel::usize O = 1u;
    for (keel::i32 i = axis + 1; i < nd; ++i) O *= d.dim(i);

    keel::flip_bytes_bno(v.rawData(), r.rawDataMut(), B, flipDim, O, elementSize(t));
    return r;
}

Value shiftdim(const Value &v, keel::i32 n, keel::Allocator *alloc)
{
    if (n == 0) return v;

    const auto &d = v.dims();
    const keel::i32 nd = d.ndim();

    if (n > 0) {
        const keel::i32 eff = (nd > 0) ? (n % nd) : 0;
        if (eff == 0) return v;
        keel::i32 perm[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i)
            perm[i] = ((i + eff) % nd) + 1;
        return permute(v, keel::ArrayRef<keel::i32>(perm, keel::as<keel::usize>(nd)), alloc);
    }

    const keel::i32 k = -n;
    const keel::i32 newN = nd + k;
    if (newN > Dims::kMaxRank) {
        throw Error("shiftdim: rank exceeds 32",
                    0, 0, "shiftdim", "", "numkit:shiftdim:tooManyDims");
    }
    keel::usize newDims[Dims::kMaxRank];
    for (keel::i32 i = 0; i < k; ++i) newDims[i] = 1u;
    for (keel::i32 i = 0; i < nd; ++i) newDims[k + i] = d.dim(i);
    return reshapeDims(v, Dims(newDims, newN), alloc);
}

ShiftDimAuto shiftdimAuto(const Value &v, keel::Allocator *alloc)
{
    const auto &d = v.dims();
    const keel::i32 nd = d.ndim();
    keel::i32 k = 0;
    while (k < nd && d.dim(k) == 1u) ++k;
    if (k == 0) return { v, 0 };
    if (k == nd) k = nd - 1;
    if (k <= 0) return { v, 0 };

    Value y = shiftdim(v, k, alloc);
    const auto &yd = y.dims();
    const keel::i32 ny = yd.ndim();
    keel::i32 newN = ny;
    while (newN > 2 && yd.dim(newN - 1) == 1u) --newN;
    if (newN < ny) {
        keel::usize trimmed[Dims::kMaxRank];
        for (keel::i32 i = 0; i < newN; ++i) trimmed[i] = yd.dim(i);
        y = reshapeDims(y, Dims(trimmed, newN), alloc);
    }
    return { keel::move(y), k };
}

Value standardizeMissing(const Value &v, const Value &indicator, keel::Allocator *alloc)
{
    const keel::usize n = v.numel();
    const ValueType T = v.type();
    const ValueType IT = indicator.type();
    const bool indNum = indicator.isNumeric() || indicator.isLogical();

    auto collectTextIndicators = [&](keel::Array<keel::String> &inds, keel::Allocator *salloc) -> bool {
        if (indicator.isChar()) {
            if (indicator.dims().dim(0) > 1u && !indicator.isEmpty()) return false;
            inds.push_back(indicator.toString(salloc));
            return true;
        }
        if (indicator.isString()) {
            for (keel::usize i = 0u; i < indicator.numel(); ++i) {
                if (!strings::isMissing(indicator, i))
                    inds.push_back(keel::String(strings::elemRef(indicator, i), salloc));
            }
            return true;
        }
        if (indicator.isCell()) {
            for (keel::usize i = 0u; i < indicator.numel(); ++i) {
                const Value &el = cells::at(indicator, i);
                if (!el.isText()) return false;
                if (!(el.isString() && strings::isMissing(el, 0u)))
                    inds.push_back(el.toString(salloc));
            }
            return true;
        }
        return false;
    };

    if (T == ValueType::STRING || T == ValueType::CELL) {
        keel::ArenaTemp scratch = keel::get_scratch(alloc);
        keel::Array<keel::String> inds(scratch.allocator());
        if (!collectTextIndicators(inds, scratch.allocator())) {
            throw Error(keel::format("standardizeMissing: indicator must be text for {} inputs (got {})",
                                     mtypeName(T), mtypeName(IT)),
                        0, 0, "standardizeMissing", "", "numkit:standardizeMissing:indicatorsText");
        }
        Value out = Value::like(v, T, alloc);
        auto matchesTextInd = [&](keel::StringRef s) -> bool {
            for (const auto &ind : inds)
                if (s == ind.as_ref()) return true;
            return false;
        };
        if (T == ValueType::STRING) {
            for (keel::usize i = 0u; i < n; ++i) {
                if (strings::isMissing(v, i) || matchesTextInd(strings::elemRef(v, i)))
                    strings::setMissing(out, i);
                else
                    strings::elemSet(out, i, strings::elemRef(v, i));
            }
        } else {
            for (keel::usize i = 0u; i < n; ++i) {
                const Value &el = cells::at(v, i);
                if (el.isText() && !(el.isString() && strings::isMissing(el, 0u)) && matchesTextInd(el.asStringRef()))
                    cells::atMut(out, i) = Value::matrix(0u, 0u, ValueType::CHAR, alloc);
                else
                    cells::atMut(out, i) = el;
            }
        }
        return out;
    }

    if (T == ValueType::CHAR) {
        const bool charRow = (IT == ValueType::CHAR) &&
                             (indicator.numel() == 0u || indicator.dims().dim(0) <= 1u);
        if (!charRow) {
            throw Error("standardizeMissing: second argument must be a "
                        "character row vector for char inputs",
                        0, 0, "standardizeMissing", "",
                        "numkit:standardizeMissing:indicatorsChar");
        }
        return v;
    }
    if (!indNum) {
        throw Error(keel::format("standardizeMissing: second argument must be numeric or "
                                 "logical (got {})", mtypeName(IT)),
                    0, 0, "standardizeMissing", "",
                    "numkit:standardizeMissing:indicatorsDouble");
    }

    if (!typeHasMissing(T)) {
        const bool intLike = (T != ValueType::SINGLE && T != ValueType::DOUBLE);
        const bool compat = (IT == ValueType::DOUBLE) || indicator.isLogical() ||
                            (intLike && IT == T);
        if (!compat) {
            throw Error(keel::format("standardizeMissing: second argument must be double for {} inputs",
                                     mtypeName(T)),
                        0, 0, "standardizeMissing", "",
                        "numkit:standardizeMissing:indicatorsIntegerLogical");
        }
        return v;
    }
    if (T == ValueType::SINGLE &&
        !(IT == ValueType::DOUBLE || IT == ValueType::SINGLE || indicator.isLogical())) {
        throw Error("standardizeMissing: second argument must be single or "
                    "double for single inputs",
                    0, 0, "standardizeMissing", "",
                    "numkit:standardizeMissing:indicatorsDouble");
    }

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    keel::Array<keel::f64> indVals(scratch.allocator());
    if (!indicator.isEmpty()) {
        indVals.reserve(indicator.numel());
        const keel::ArrayRef<keel::f64> iv = coerce::viewDouble(indicator, scratch);
        for (keel::f64 val : iv) {
            if (!keel::is_nan(val)) indVals.push_back(val);
        }
    }

    Value out = Value::like(v, T, alloc);
    if (n == 0u) return out;

    if (T == ValueType::DOUBLE) {
        const keel::f64 *src = v.data<keel::f64>();
        keel::f64 *dst = out.dataMut<keel::f64>();
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f64 val = src[i];
            bool hit = false;
            for (keel::f64 ind : indVals) {
                if (val == ind) { hit = true; break; }
            }
            dst[i] = hit ? keel::kNaN : val;
        }
    } else {
        const keel::f32 *src = v.data<keel::f32>();
        keel::f32 *dst = out.dataMut<keel::f32>();
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f32 val = src[i];
            bool hit = false;
            for (keel::f64 ind : indVals) {
                if (val == keel::as<keel::f32>(ind)) { hit = true; break; }
            }
            dst[i] = hit ? keel::kNaNF : val;
        }
    }
    return out;
}

} // namespace numkit
