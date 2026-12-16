// src/tensor_tile_flip.cpp
//
// Pure L0 flip, fliplr, flipud, rot90, repmat, and repelem operations over numkit::Value.

#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/sparse_ops.hpp>
#include "tensor_internal.hpp"

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tensor_layout.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {

namespace {

void rot90Bytes2D(const void *src, void *dst,
                  keel::usize srcRows, keel::usize srcCols,
                  keel::i32 kMod4, keel::usize elemSize) noexcept
{
    if (!src || !dst || srcRows == 0u || srcCols == 0u || elemSize == 0u)
        return;
    keel::i32 km = kMod4 % 4;
    if (km < 0) km += 4;
    if (km == 0) {
        keel::mem_copy(dst, src, srcRows * srcCols * elemSize);
        return;
    }
    const auto *s = static_cast<const keel::u8 *>(src);
    auto *d = static_cast<keel::u8 *>(dst);
    if (km == 1) {
        for (keel::usize c = 0u; c < srcCols; ++c) {
            for (keel::usize rr = 0u; rr < srcRows; ++rr) {
                keel::mem_copy(
                    d + (rr * srcCols + (srcCols - 1u - c)) * elemSize,
                    s + (c * srcRows + rr) * elemSize,
                    elemSize);
            }
        }
    } else if (km == 2) {
        for (keel::usize c = 0u; c < srcCols; ++c) {
            for (keel::usize rr = 0u; rr < srcRows; ++rr) {
                keel::mem_copy(
                    d + ((srcCols - 1u - c) * srcRows + (srcRows - 1u - rr)) * elemSize,
                    s + (c * srcRows + rr) * elemSize,
                    elemSize);
            }
        }
    } else {
        for (keel::usize c = 0u; c < srcCols; ++c) {
            for (keel::usize rr = 0u; rr < srcRows; ++rr) {
                keel::mem_copy(
                    d + ((srcRows - 1u - rr) * srcCols + c) * elemSize,
                    s + (c * srcRows + rr) * elemSize,
                    elemSize);
            }
        }
    }
}

void repmat3DF64(const keel::f64 *src, keel::usize R, keel::usize C, keel::usize P,
                 keel::usize m, keel::usize n, keel::usize p, keel::f64 *dst) noexcept
{
    const keel::usize outR = R * m;
    const keel::usize outC = C * n;
    for (keel::usize tp = 0u; tp < p; ++tp) {
        for (keel::usize pp = 0u; pp < P; ++pp) {
            const keel::f64 *srcPage = src + pp * R * C;
            keel::f64 *dstPage = dst + (tp * P + pp) * outR * outC;
            for (keel::usize c = 0u; c < C; ++c) {
                const keel::f64 *srcCol = srcPage + c * R;
                for (keel::usize tm = 0u; tm < m; ++tm) {
                    keel::mem_copy(dstPage + c * outR + tm * R, srcCol, R * sizeof(keel::f64));
                }
            }
            for (keel::usize tn = 1u; tn < n; ++tn) {
                keel::mem_copy(dstPage + tn * C * outR, dstPage, C * outR * sizeof(keel::f64));
            }
        }
    }
}

keel::Array<keel::usize> repelemMap(const Value &counts, keel::usize dimLen, keel::ArenaTemp &arena)
{
    keel::Array<keel::usize> map(arena.allocator());
    auto checkCount = [](keel::f64 c) -> keel::usize {
        if (!(c >= 0.0) || keel::floor(c) != c)
            throw Error("repelem: replication counts must be nonnegative integers",
                        0, 0, "repelem", "", "numkit:repelem:badCount");
        return keel::as<keel::usize>(c);
    };
    if (counts.isScalar()) {
        const keel::usize rep = checkCount(argcheck::expectedReal(counts, 2, "counts", "repelem"));
        map.reserve(dimLen * rep);
        for (keel::usize i = 0u; i < dimLen; ++i)
            for (keel::usize k = 0u; k < rep; ++k) map.push_back(i);
        return map;
    }
    if (!counts.isNumeric() || counts.isComplex())
        throw Error("repelem: count vector must be real numeric",
                    0, 0, "repelem", "", "numkit:repelem:type");
    if (counts.numel() != dimLen)
        throw Error("repelem: count vector length must equal the dimension size",
                    0, 0, "repelem", "", "numkit:repelem:countLen");
    const keel::ArrayRef<keel::f64> cd = coerce::viewDouble(counts, arena);
    for (keel::usize i = 0u; i < dimLen; ++i) {
        const keel::usize rep = checkCount(cd[i]);
        for (keel::usize k = 0u; k < rep; ++k) map.push_back(i);
    }
    return map;
}

Value repelem2DByMap(const Value &x,
                     keel::ArrayRef<keel::usize> rowMap,
                     keel::ArrayRef<keel::usize> colMap,
                     keel::Allocator *mr)
{
    if (x.isSparse())
        return sparseRepelem(x, rowMap, colMap, mr);
    const ValueType t = x.type();
    const keel::usize R = x.dims().rows();
    const keel::usize outR = rowMap.size(), outC = colMap.size();
    if (tensor_detail::isCellOrString(t)) {
        Value r = tensor_detail::makeCellOrString(t, outR, outC, mr);
        if (outR == 0u || outC == 0u) return r;
        for (keel::usize oc = 0u; oc < outC; ++oc) {
            const keel::usize srcCol = colMap[oc];
            for (keel::usize orow = 0u; orow < outR; ++orow)
                tensor_detail::copyCellElem(r, oc * outR + orow, x, srcCol * R + rowMap[orow]);
        }
        return r;
    }
    if (x.isObject()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> map(outR * outC, scratch.allocator());
        for (keel::usize oc = 0u; oc < outC; ++oc) {
            const keel::usize srcCol = colMap[oc];
            for (keel::usize orow = 0u; orow < outR; ++orow)
                map[oc * outR + orow] = srcCol * R + rowMap[orow];
        }
        return objects::gather(x, map.data(), Dims(outR, outC), mr);
    }
    const keel::usize es = elementSize(t);
    if (es == 0u)
        throw Error(keel::format("repelem: unsupported input type '{}'", mtypeName(t)),
                    0, 0, "repelem", "", "numkit:repelem:type");
    auto r = Value::matrix(outR, outC, t, mr);
    if (outR == 0u || outC == 0u) return r;
    const auto *src = static_cast<const keel::u8 *>(x.rawData());
    auto *dst = static_cast<keel::u8 *>(r.rawDataMut());
    for (keel::usize oc = 0u; oc < outC; ++oc) {
        const keel::usize srcCol = colMap[oc];
        for (keel::usize orow = 0u; orow < outR; ++orow)
            keel::mem_copy(dst + (oc * outR + orow) * es,
                           src + (srcCol * R + rowMap[orow]) * es, es);
    }
    return r;
}

} // namespace

Value flipCellStr(const Value &x, keel::i32 axis, keel::StringRef fn, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error(keel::format("{}: cell/string arrays support up to 2-D", fn),
                    0, 0, fn, "", keel::format("numkit:{}:cellRank", fn));
    const keel::usize R = d.rows(), C = d.cols();
    Value r = tensor_detail::makeCellOrString(x.type(), R, C, mr);
    if (x.numel() == 0u) return r;
    const keel::usize flipDim = (axis == 0) ? R : ((axis == 1) ? C : 1u);
    if (axis > 1 || flipDim <= 1u) {
        for (keel::usize i = 0u; i < x.numel(); ++i)
            tensor_detail::copyCellElem(r, i, x, i);
        return r;
    }
    for (keel::usize c = 0u; c < C; ++c) {
        for (keel::usize rr = 0u; rr < R; ++rr) {
            const keel::usize outIdx = c * R + rr;
            const keel::usize srcIdx = (axis == 0) ? (c * R + (R - 1u - rr))
                                                   : ((C - 1u - c) * R + rr);
            tensor_detail::copyCellElem(r, outIdx, x, srcIdx);
        }
    }
    return r;
}

Value flipNDAlongAxis(const Value &x, keel::i32 axis, keel::StringRef fn, keel::Allocator *mr)
{
    const ValueType t = x.type();
    if (tensor_detail::isCellOrString(t)) return flipCellStr(x, axis, fn, mr);
    if (x.isObject()) {
        const auto &d = x.dims();
        const keel::i32 nd = d.ndim();
        const keel::usize flipDim = (axis < nd) ? d.dim(axis) : 1u;
        const keel::usize total = d.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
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
                for (keel::usize i = 0u; i < flipDim; ++i)
                    for (keel::usize b = 0u; b < B; ++b)
                        map[outerBase + i * B + b] = outerBase + (flipDim - 1u - i) * B + b;
            }
        }
        return objects::gather(x, map.data(), d, mr);
    }
    if (t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE)
        throw Error(keel::format("{}: ND fallback does not support type '{}'", fn, mtypeName(t)),
                    0, 0, fn, "", keel::format("numkit:{}:typeND", fn));
    const auto &d = x.dims();
    const keel::i32 nd = d.ndim();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (nd > kMaxNd)
        throw Error(keel::format("{}: rank exceeds 32", fn),
                    0, 0, fn, "", keel::format("numkit:{}:tooManyDims", fn));

    keel::usize outDimArr[kMaxNd];
    for (keel::i32 i = 0; i < nd; ++i) outDimArr[i] = d.dim(i);
    auto r = Value::matrixNDUninit(outDimArr, nd, t, mr);
    if (x.numel() == 0u) return r;

    const keel::usize flipDim = (axis < nd) ? d.dim(axis) : 1u;
    keel::usize B = 1u;
    for (keel::i32 i = 0; i < axis; ++i) B *= d.dim(i);
    keel::usize O = 1u;
    for (keel::i32 i = axis + 1; i < nd; ++i) O *= d.dim(i);

    keel::flip_bytes_bno(x.rawData(), r.rawDataMut(), B, flipDim, O, elementSize(t));
    return r;
}

Value flip(const Value &x, const Value &dim, keel::Allocator *mr)
{
    const keel::i32 d = (!dim.isUnset() && !dim.isEmpty())
        ? argcheck::dimArg(dim, "flip")
        : 0;
    return coerce::narrowComplex(flip(x, d, mr), mr);
}

Value fliplr(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse()) return sparseFlip(x, 1, mr);
    const auto &dd = x.dims();
    if (tensor_detail::isCellOrString(x.type())) return flipCellStr(x, 1, "fliplr", mr);
    if (x.isObject() || dd.ndim() >= 4) return flipNDAlongAxis(x, 1, "fliplr", mr);

    const ValueType t = x.type();
    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1u;
    auto r = dd.is3D() ? Value::matrix3dUninit(R, C, P, t, mr)
                       : Value::matrixUninit(R, C, t, mr);
    if (x.numel() == 0u) return r;

    keel::flip_bytes_bno(x.rawData(), r.rawDataMut(), R, C, P, elementSize(t));
    return coerce::narrowComplex(r, mr);
}

Value flipud(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse()) return sparseFlip(x, 0, mr);
    const auto &dd = x.dims();
    if (tensor_detail::isCellOrString(x.type())) return flipCellStr(x, 0, "flipud", mr);
    if (x.isObject() || dd.ndim() >= 4) return flipNDAlongAxis(x, 0, "flipud", mr);

    const ValueType t = x.type();
    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1u;
    auto r = dd.is3D() ? Value::matrix3dUninit(R, C, P, t, mr)
                       : Value::matrixUninit(R, C, t, mr);
    if (x.numel() == 0u) return r;

    keel::flip_bytes_bno(x.rawData(), r.rawDataMut(), 1u, R, C * P, elementSize(t));
    return coerce::narrowComplex(r, mr);
}

Value rot90CellStr(const Value &x, keel::i32 kMod, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("rot90: cell/string arrays support up to 2-D",
                    0, 0, "rot90", "", "numkit:rot90:cellRank");
    const keel::usize R = d.rows(), C = d.cols();
    const ValueType t = x.type();
    if (kMod == 0 || kMod == 2) {
        Value r = tensor_detail::makeCellOrString(t, R, C, mr);
        if (x.numel() == 0u) return r;
        for (keel::usize c = 0u; c < C; ++c) {
            for (keel::usize rr = 0u; rr < R; ++rr) {
                const keel::usize outIdx = c * R + rr;
                const keel::usize srcIdx = (kMod == 0)
                    ? (c * R + rr)
                    : ((C - 1u - c) * R + (R - 1u - rr));
                tensor_detail::copyCellElem(r, outIdx, x, srcIdx);
            }
        }
        return r;
    }
    Value r = tensor_detail::makeCellOrString(t, C, R, mr);
    if (x.numel() == 0u) return r;
    for (keel::usize c = 0u; c < C; ++c) {
        for (keel::usize rr = 0u; rr < R; ++rr) {
            const keel::usize srcIdx = c * R + rr;
            const keel::usize outIdx = (kMod == 1)
                ? ((C - 1u - c) + rr * C)
                : (c + (R - 1u - rr) * C);
            tensor_detail::copyCellElem(r, outIdx, x, srcIdx);
        }
    }
    return r;
}

Value rot90(const Value &x, keel::i32 k, keel::Allocator *mr)
{
    keel::i32 kMod = k % 4;
    if (kMod < 0) kMod += 4;

    if (x.isSparse()) return sparseRot90(x, kMod, mr);
    if (tensor_detail::isCellOrString(x.type())) return rot90CellStr(x, kMod, mr);

    const auto &dd = x.dims();
    const keel::i32 nd = dd.ndim();
    const keel::usize R = dd.rows(), C = dd.cols();

    if (x.isObject() && nd < 4) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> map(R * C, scratch.allocator());
        Dims outD = (kMod == 1 || kMod == 3) ? Dims(C, R) : Dims(R, C);
        for (keel::usize c = 0u; c < C; ++c) {
            for (keel::usize rr = 0u; rr < R; ++rr) {
                if (kMod == 0)
                    map[c * R + rr] = c * R + rr;
                else if (kMod == 2)
                    map[c * R + rr] = (C - 1u - c) * R + (R - 1u - rr);
                else if (kMod == 1)
                    map[(C - 1u - c) + rr * C] = c * R + rr;
                else
                    map[c + (R - 1u - rr) * C] = c * R + rr;
            }
        }
        return objects::gather(x, map.data(), outD, mr);
    }

    if (nd >= 4) {
        const ValueType t = x.type();
        if (t == ValueType::CELL || t == ValueType::STRUCT || t == ValueType::STRING
            || t == ValueType::FUNC_HANDLE)
            throw Error(keel::format("rot90: ND fallback does not support type '{}'", mtypeName(t)),
                        0, 0, "rot90", "", "numkit:rot90:typeND");
        constexpr keel::i32 kMaxNd = Dims::kMaxRank;
        if (nd > kMaxNd)
            throw Error("rot90: rank exceeds 32",
                        0, 0, "rot90", "", "numkit:rot90:tooManyDims");
        keel::usize outDims[kMaxNd];
        outDims[0] = (kMod == 1 || kMod == 3) ? C : R;
        outDims[1] = (kMod == 1 || kMod == 3) ? R : C;
        for (keel::i32 i = 2; i < nd; ++i) outDims[i] = dd.dim(i);
        auto r = Value::matrixND(outDims, nd, t, mr);
        if (x.numel() == 0u) return r;
        const keel::usize es = elementSize(t);
        const keel::u8 *src = static_cast<const keel::u8 *>(x.rawData());
        keel::u8 *dst = static_cast<keel::u8 *>(r.rawDataMut());
        const keel::usize pageElems = R * C;
        if (kMod == 0) {
            keel::mem_copy(dst, src, x.numel() * es);
        } else {
            forEachOuterPage(dd, [&](keel::usize pp, const keel::usize *) {
                rot90Bytes2D(src + pp * pageElems * es,
                             dst + pp * pageElems * es, R, C, kMod, es);
            });
        }
        return r;
    }

    const keel::usize P = dd.is3D() ? dd.pages() : 1u;
    const bool is3D = dd.is3D();
    const ValueType t = x.type();
    const keel::usize es = elementSize(t);
    const bool swapDims = (kMod == 1 || kMod == 3);
    const keel::usize outR = swapDims ? C : R;
    const keel::usize outC = swapDims ? R : C;
    auto r = is3D ? Value::matrix3d(outR, outC, P, t, mr)
                  : Value::matrix(outR, outC, t, mr);
    if (x.numel() == 0u) return r;

    const keel::u8 *src = static_cast<const keel::u8 *>(x.rawData());
    keel::u8 *dst = static_cast<keel::u8 *>(r.rawDataMut());
    for (keel::usize pp = 0u; pp < P; ++pp) {
        rot90Bytes2D(src + pp * R * C * es,
                     dst + pp * R * C * es,
                     R, C, kMod, es);
    }
    return r;
}

Value rot90(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::i32 kVal = (!k.isUnset() && !k.isEmpty())
        ? argcheck::expectedInteger(argcheck::expectedReal(k, 2, "k", "rot90"), 2, "k", "rot90")
        : 1;
    return coerce::narrowComplex(rot90(x, kVal, mr), mr);
}

Value repmat(const Value &x, keel::usize m, keel::usize n, keel::usize p, keel::Allocator *mr)
{
    if (x.isSparse()) {
        const keel::usize tiles[3] = {m, n, p};
        return sparseRepmat(x, keel::ArrayRef<keel::usize>(tiles, p > 1u ? 3u : 2u), mr);
    }
    const ValueType t = x.type();
    if (t != ValueType::DOUBLE) {
        const keel::usize tiles[3] = {m, n, p};
        const keel::usize nd = (p > 1u || x.dims().is3D()) ? 3u : 2u;
        return repmatND(x, keel::ArrayRef<keel::usize>(tiles, nd), mr);
    }
    const auto &dd = x.dims();
    const keel::usize R = dd.rows(), C = dd.cols();
    const keel::usize P = dd.is3D() ? dd.pages() : 1u;
    const keel::usize outR = R * m, outC = C * n, outP = P * p;
    const bool out3D = (outP > 1u) || dd.is3D();

    auto r = out3D ? Value::matrix3d(outR, outC, outP, ValueType::DOUBLE, mr)
                   : Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    if (R == 0u || C == 0u || P == 0u || m == 0u || n == 0u || p == 0u)
        return r;

    repmat3DF64(x.data<keel::f64>(), R, C, P, m, n, p, r.dataMut<keel::f64>());
    return r;
}

Value repmatND(const Value &x, keel::ArrayRef<keel::usize> tiles, keel::Allocator *mr)
{
    if (x.isSparse())
        return sparseRepmat(x, tiles, mr);
    const ValueType t = x.type();
    if (t == ValueType::FUNC_HANDLE)
        throw Error(keel::format("repmat: ND repmat does not support type '{}'", mtypeName(t)),
                    0, 0, "repmat", "", "numkit:repmat:typeND");

    const auto &inDims = x.dims();
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    const keel::i32 ntiles = keel::as<keel::i32>(tiles.size());
    keel::i32 outNdim = keel::max(inDims.ndim(), ntiles);
    if (outNdim > kMaxNd)
        throw Error("repmat: rank exceeds 32",
                    0, 0, "repmat", "", "numkit:repmat:tooManyDims");
    if (outNdim < 1) outNdim = 1;

    if (x.isObject()) {
        keel::usize inDP[kMaxNd], tilesP[kMaxNd], outD[kMaxNd];
        for (keel::i32 i = 0; i < outNdim; ++i) {
            inDP[i] = (i < inDims.ndim()) ? inDims.dim(i) : 1u;
            tilesP[i] = (i < ntiles) ? tiles[keel::as<keel::usize>(i)] : 1u;
            outD[i] = inDP[i] * tilesP[i];
        }
        Dims outDims(outD, outNdim);
        const keel::usize total = outDims.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> srcMap(total, keel::usize{0}, scratch.allocator());
        if (x.numel() > 0u && total > 0u) {
            keel::usize outStrides[kMaxNd], srcStrides[kMaxNd];
            computeStridesColMajor(outDims, outStrides);
            computeStridesColMajor(inDims, srcStrides);
            for (keel::i32 i = inDims.ndim(); i < outNdim; ++i) srcStrides[i] = 0u;
            for (keel::usize outIdx = 0u; outIdx < total; ++outIdx) {
                keel::usize rem = outIdx, srcIdx = 0u;
                for (keel::i32 d = outNdim - 1; d >= 0; --d) {
                    const keel::usize coord = rem / outStrides[d];
                    rem -= coord * outStrides[d];
                    if (d < inDims.ndim())
                        srcIdx += (coord % inDP[d]) * srcStrides[d];
                }
                srcMap[outIdx] = srcIdx;
            }
        }
        return objects::gather(x, srcMap.data(), outDims, mr);
    }

    if (t == ValueType::STRING || t == ValueType::CELL || t == ValueType::STRUCT) {
        keel::usize inDP[kMaxNd], tilesP[kMaxNd], outD[kMaxNd];
        for (keel::i32 i = 0; i < outNdim; ++i) {
            inDP[i]   = (i < inDims.ndim()) ? inDims.dim(i) : 1u;
            tilesP[i] = (i < ntiles)        ? tiles[keel::as<keel::usize>(i)] : 1u;
            outD[i]   = inDP[i] * tilesP[i];
        }
        keel::i32 effNdim = outNdim;
        while (effNdim > 2 && outD[effNdim - 1] == 1u) --effNdim;
        Value r;
        if (t == ValueType::STRING) {
            if (effNdim <= 2)
                r = strings::array(outD[0], effNdim >= 2 ? outD[1] : 1u, mr);
            else if (effNdim == 3)
                r = strings::array3D(outD[0], outD[1], outD[2], mr);
            else
                throw Error("repmat: ND > 3 not supported for string",
                            0, 0, "repmat", "", "numkit:repmat:tooManyDimsStr");
        } else if (t == ValueType::CELL) {
            if (effNdim <= 2)
                r = cells::create(outD[0], effNdim >= 2 ? outD[1] : 1u, mr);
            else
                throw Error("repmat: ND > 2 not supported for cell",
                            0, 0, "repmat", "", "numkit:repmat:tooManyDimsCell");
        } else {
            if (effNdim <= 2) {
                r = structs::createArray(outD[0], effNdim >= 2 ? outD[1] : 1u, mr);
            } else {
                r = structs::createArray(0u, 0u, mr);
                keel::usize maxCoords[kMaxNd];
                bool anyZero = false;
                for (keel::i32 i = 0; i < effNdim; ++i) {
                    if (outD[i] == 0u) { anyZero = true; break; }
                    maxCoords[i] = outD[i] - 1u;
                }
                if (!anyZero)
                    structs::growArrayND(r, maxCoords, effNdim, mr);
            }
        }
        if (x.numel() == 0u || r.numel() == 0u) return r;

        keel::usize outStrides[kMaxNd], srcStrides[kMaxNd];
        computeStridesColMajor(r.dims(), outStrides);
        computeStridesColMajor(inDims, srcStrides);
        for (keel::i32 i = inDims.ndim(); i < outNdim; ++i) srcStrides[i] = 0u;

        const keel::Array<keel::String> structFieldsOrder =
            (t == ValueType::STRUCT) ? structs::fieldNamesInOrder(x) : keel::Array<keel::String>(mr);

        const keel::usize total = r.numel();
        for (keel::usize outIdx = 0u; outIdx < total; ++outIdx) {
            keel::usize rem = outIdx, srcIdx = 0u;
            for (keel::i32 d = outNdim - 1; d >= 0; --d) {
                const keel::usize coord = rem / outStrides[d];
                rem -= coord * outStrides[d];
                if (d < inDims.ndim())
                    srcIdx += (coord % inDP[d]) * srcStrides[d];
            }
            if (t == ValueType::STRING) {
                strings::elemSet(r, outIdx, strings::elem(x, srcIdx));
            } else if (t == ValueType::CELL) {
                cells::atMut(r, outIdx) = cells::at(x, srcIdx);
            } else {
                const auto &srcFields = structs::isArray(x) ? structs::arrayElem(x, srcIdx) : structs::fields(x);
                for (const auto &fname : structFieldsOrder) {
                    if (const Value *val = srcFields.get(fname))
                        structs::setField(r, outIdx, fname, *val);
                }
            }
        }
        return r;
    }

    keel::usize inDimPadded[kMaxNd], tilesPadded[kMaxNd], outDim[kMaxNd];
    for (keel::i32 i = 0; i < outNdim; ++i) {
        inDimPadded[i] = (i < inDims.ndim()) ? inDims.dim(i) : 1u;
        tilesPadded[i] = (i < ntiles) ? tiles[keel::as<keel::usize>(i)] : 1u;
        outDim[i] = inDimPadded[i] * tilesPadded[i];
    }

    auto r = Value::matrixND(outDim, outNdim, t, mr);
    if (r.numel() == 0u || x.numel() == 0u) return r;

    const keel::usize es = elementSize(t);
    const keel::u8 *src = static_cast<const keel::u8 *>(x.rawData());
    keel::u8 *dst = static_cast<keel::u8 *>(r.rawDataMut());

    if (outNdim == 1) {
        for (keel::usize k = 0u; k < tilesPadded[0]; ++k)
            keel::mem_copy(dst + k * inDimPadded[0] * es, src, inDimPadded[0] * es);
        return r;
    }

    keel::usize outStrides[kMaxNd], srcStrides[kMaxNd];
    computeStridesColMajor(r.dims(), outStrides);
    computeStridesColMajor(inDims, srcStrides);
    for (keel::i32 i = inDims.ndim(); i < outNdim; ++i) srcStrides[i] = 0u;

    keel::usize outerDimsArr[kMaxNd];
    for (keel::i32 i = 1; i < outNdim; ++i) outerDimsArr[i - 1] = outDim[i];
    Dims outerIter(outerDimsArr, outNdim - 1);

    keel::usize outerCoords[kMaxNd] = {0};
    do {
        keel::usize srcOff = 0u, dstOff = 0u;
        for (keel::i32 i = 1; i < outNdim; ++i) {
            const keel::usize oc = outerCoords[i - 1];
            const keel::usize inDimI = inDimPadded[i];
            srcOff += (oc % inDimI) * srcStrides[i];
            dstOff += oc * outStrides[i];
        }
        for (keel::usize k = 0u; k < tilesPadded[0]; ++k)
            keel::mem_copy(dst + (dstOff + k * inDimPadded[0]) * es,
                           src + srcOff * es,
                           inDimPadded[0] * es);
    } while (incrementCoords(outerCoords, outerIter));

    return r;
}

Value repmat(const Value &x, const Value &reps, keel::ArrayRef<Value> extraReps, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> tiles(scratch.allocator());
    auto tileOf = [](keel::f64 d, keel::i32 argPos) {
        argcheck::expectedNonNegative(
            argcheck::expectedInteger(d, argPos, "tile", "repmat"), argPos, "tile", "repmat");
        return keel::as<keel::usize>(d);
    };

    if (extraReps.empty()) {
        const keel::usize k = reps.numel();
        if (k == 0u)
            throw Error("repmat: tile vector must not be empty",
                        0, 0, "repmat", "", "numkit:repmat:badTileVec");
        if (k == 1u) {
            const keel::usize s = tileOf(reps.toScalar(), 2);
            tiles.assign({s, s});
        } else {
            argcheck::arrayDimReal(reps, "repmat");
            const keel::ArrayRef<keel::f64> rv = coerce::viewDouble(reps, scratch);
            tiles.reserve(k);
            for (keel::usize i = 0u; i < k; ++i)
                tiles.push_back(tileOf(rv[i], 2));
        }
    } else {
        tiles.reserve(1u + extraReps.size());
        tiles.push_back(tileOf(argcheck::expectedReal(reps, 2, "tile", "repmat"), 2));
        for (keel::usize i = 0u; i < extraReps.size(); ++i) {
            const keel::i32 pos = keel::as<keel::i32>(i + 3u);
            tiles.push_back(tileOf(argcheck::expectedReal(extraReps[i], pos, "tile", "repmat"), pos));
        }
    }

    const auto &inDims = x.dims();
    const keel::i32 outNdim = keel::max(inDims.ndim(), keel::as<keel::i32>(tiles.size()));
    if (outNdim <= 3 && tiles.size() <= 3u && x.type() == ValueType::DOUBLE && !x.isSparse()) {
        const keel::usize m = tiles[0];
        const keel::usize n = (tiles.size() >= 2u) ? tiles[1] : 1u;
        const keel::usize p = (tiles.size() >= 3u) ? tiles[2] : 1u;
        return coerce::narrowComplex(repmat(x, m, n, p, mr), mr);
    }
    return coerce::narrowComplex(repmatND(x, keel::ArrayRef<keel::usize>(tiles.data(), tiles.size()), mr), mr);
}

Value repelem(const Value &x, keel::usize n, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2 || (d.rows() != 1u && d.cols() != 1u && !x.isScalar()))
        throw Error("repelem: 1-arg form requires a vector input",
                    0, 0, "repelem", "", "numkit:repelem:notVector");
    keel::ArenaTemp arena = keel::get_scratch(mr);
    const bool isCol = (d.cols() == 1u && d.rows() != 1u);
    keel::Array<keel::usize> singleMap(1u, keel::usize{0}, arena.allocator());
    const keel::usize inN = x.numel();
    keel::Array<keel::usize> vecMap(inN * n, arena.allocator());
    for (keel::usize i = 0u; i < inN; ++i)
        for (keel::usize k = 0u; k < n; ++k) vecMap[i * n + k] = i;
    return isCol
        ? repelem2DByMap(x, vecMap.as_ref(), singleMap.as_ref(), mr)
        : repelem2DByMap(x, singleMap.as_ref(), vecMap.as_ref(), mr);
}

Value repelem(const Value &x, keel::usize m, keel::usize n, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("repelem: 3-arg form is 2-D only",
                    0, 0, "repelem", "", "numkit:repelem:rank");
    const keel::usize R = d.rows(), C = d.cols();
    keel::ArenaTemp arena = keel::get_scratch(mr);
    keel::Array<keel::usize> rMap(R * m, arena.allocator()), cMap(C * n, arena.allocator());
    for (keel::usize i = 0u; i < R; ++i)
        for (keel::usize k = 0u; k < m; ++k) rMap[i * m + k] = i;
    for (keel::usize j = 0u; j < C; ++j)
        for (keel::usize k = 0u; k < n; ++k) cMap[j * n + k] = j;
    return repelem2DByMap(x, rMap.as_ref(), cMap.as_ref(), mr);
}

Value repelem(const Value &x, const Value &counts, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2 || (d.rows() != 1u && d.cols() != 1u && !x.isScalar()))
        throw Error("repelem: vector-count form requires a vector input",
                    0, 0, "repelem", "", "numkit:repelem:notVector");
    keel::ArenaTemp arena = keel::get_scratch(mr);
    auto vecMap = repelemMap(counts, x.numel(), arena);
    keel::Array<keel::usize> singleMap(1u, keel::usize{0}, arena.allocator());
    const bool isCol = (d.cols() == 1u && d.rows() != 1u);
    return isCol
        ? repelem2DByMap(x, vecMap.as_ref(), singleMap.as_ref(), mr)
        : repelem2DByMap(x, singleMap.as_ref(), vecMap.as_ref(), mr);
}

Value repelem(const Value &x, const Value &rCounts, const Value &cCounts, keel::Allocator *mr)
{
    if (cCounts.isUnset())
        return repelem(x, rCounts, mr);
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("repelem: 3-arg form is 2-D only",
                    0, 0, "repelem", "", "numkit:repelem:rank");
    keel::ArenaTemp arena = keel::get_scratch(mr);
    auto rowMap = repelemMap(rCounts, d.rows(), arena);
    auto colMap = repelemMap(cCounts, d.cols(), arena);
    return repelem2DByMap(x, rowMap.as_ref(), colMap.as_ref(), mr);
}

Value transpose2D(const Value &x, keel::StringRef fnName, keel::Allocator *mr)
{
    if (x.dims().is3D() || x.dims().ndim() > 3)
        throw Error("transpose is not defined for N-D arrays",
                    0, 0, fnName, "", "numkit:transpose:3DInput");
    if (x.isSparse())
        return sparseTranspose(x, false, mr);
    const keel::usize rows = x.dims().rows(), cols = x.dims().cols();
    const ValueType t = x.type();

    if (t == ValueType::COMPLEX && x.isScalar())
        return Value::complexScalar(coerce::toComplex(x), mr);
    if (t == ValueType::COMPLEX_SINGLE && x.isScalar())
        return Value::complexSingleScalar(coerce::toComplexSingle(x), mr);

    if (t == ValueType::CELL) {
        auto r = cells::create(cols, rows, mr);
        for (keel::usize i = 0u; i < rows; ++i)
            for (keel::usize j = 0u; j < cols; ++j)
                cells::atMut(r, i * cols + j) = cells::at(x, j * rows + i);
        return r;
    }
    if (t == ValueType::OBJECT)
        return objects::transpose(x, mr);
    if (t == ValueType::STRING) {
        if (x.isScalar())
            return x;
        auto r = strings::array(cols, rows, mr);
        for (keel::usize i = 0u; i < rows; ++i)
            for (keel::usize j = 0u; j < cols; ++j)
                strings::elemSet(r, i * cols + j, strings::elem(x, j * rows + i));
        return r;
    }
    if (t == ValueType::STRUCT) {
        if (!structs::isArray(x))
            return x;
        auto r = structs::createArray(cols, rows, mr);
        for (const auto &fn : structs::fieldNamesInOrder(x))
            structs::setFieldAll(r, fn, Value());
        for (keel::usize i = 0u; i < rows; ++i)
            for (keel::usize j = 0u; j < cols; ++j)
                for (auto entry : structs::arrayElem(x, j * rows + i))
                    structs::setField(r, i * cols + j, entry.key, entry.value);
        return r;
    }
    if (t == ValueType::FUNC_HANDLE)
        throw Error("Transpose not supported for this type",
                    0, 0, fnName, "", "numkit:transpose:unsupportedType");
    if (t == ValueType::DOUBLE && x.isScalar())
        return Value::scalar(x.toScalar(), mr);

    const keel::usize es = elementSize(t);
    auto r = Value::matrixUninit(cols, rows, t, mr);
    if (rows > 0u && cols > 0u)
        keel::transpose_bytes_2d(x.rawData(), r.rawDataMut(), rows, cols, es);
    return r;
}

} // namespace numkit
