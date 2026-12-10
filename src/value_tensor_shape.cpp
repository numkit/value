// src/value_tensor_shape.cpp
//
// Pure L0 reshape, squeeze, shiftdim, permute, ipermute, cat/horzcat/vertcat,
// sub2ind, and ind2sub operations over numkit::Value.

#include <numkit/value/tensor_ops.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tensor_layout.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit {

namespace {

void validateReshapeArgs(const Value &x, keel::ArrayRef<keel::usize> dims)
{
    keel::usize newNumel = 1u;
    keel::String dimsDesc;
    for (keel::usize i = 0u; i < dims.size(); ++i) {
        newNumel *= dims[i];
        if (i) dimsDesc.push_back('x');
        keel::format_into(dimsDesc, "{}", dims[i]);
    }
    if (newNumel != x.numel())
        throw Error(keel::format("reshape: cannot reshape {} elements into {} ({} elements): the "
                                 "element count must not change — use [] to infer "
                                 "one dimension.",
                                 x.numel(), dimsDesc, newNumel),
                    0, 0, "reshape", "", "numkit:reshape:elementCountMismatch");
}

keel::Array<keel::usize> parseReshapeDims(const Value &x, keel::ArrayRef<Value> sizeArgs,
                                          keel::ArenaTemp &scratch)
{
    keel::Array<keel::usize> dims(scratch.allocator());
    if (sizeArgs.size() == 1u && !sizeArgs[0].isScalar() && !sizeArgs[0].isEmpty()) {
        argcheck::reshapeSizeReal(sizeArgs[0], "reshape");
        const keel::ArrayRef<keel::f64> sv = sizeArgs[0].viewDouble(scratch);
        dims.reserve(sv.size());
        for (keel::usize i = 0u; i < sv.size(); ++i)
            dims.push_back(argcheck::reshapeSize(sv[i], "reshape"));
    } else {
        const keel::usize dimCount = sizeArgs.size();
        dims.assign(dimCount, 1u);
        keel::i32 inferPos = -1;
        keel::usize knownProd = 1u;
        for (keel::usize i = 0u; i < dimCount; ++i) {
            if (sizeArgs[i].isEmpty()) {
                if (inferPos >= 0)
                    throw Error("reshape: only one size dimension may be "
                                "inferred with []; found a second one.",
                                0, 0, "reshape", "", "numkit:reshape:multipleInferred");
                inferPos = keel::as<keel::i32>(i);
            } else {
                dims[i] = argcheck::reshapeSize(
                    argcheck::reshapeSizeArg(sizeArgs[i], "reshape"), "reshape");
                knownProd *= dims[i];
            }
        }
        if (inferPos >= 0) {
            if (knownProd == 0u || x.numel() % knownProd != 0u)
                throw Error(keel::format("reshape: product of known dimensions ({}) "
                                         "does not divide the total number of elements ({}).",
                                         knownProd, x.numel()),
                            0, 0, "reshape", "", "numkit:reshape:notDivisible");
            dims[keel::as<keel::usize>(inferPos)] = x.numel() / knownProd;
        }
    }
    stripTrailingOnes(dims);
    return dims;
}

keel::Array<keel::i32> permFromValue(const Value &v, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> dv = v.viewDouble(scratch);
    keel::Array<keel::i32> p(mr);
    p.reserve(dv.size());
    for (keel::usize i = 0u; i < dv.size(); ++i)
        p.push_back(keel::as<keel::i32>(dv[i]));
    return p;
}

inline ValueType promoteCatOutType(const Value *values, keel::usize count, const char *ctxMsg)
{
    bool hasObj = false, hasCell = false, hasChar = false, hasInt = false;
    bool hasComplex = false, hasSingle = false, hasDouble = false, hasLogical = false;
    ValueType firstInt = ValueType::DOUBLE;
    for (keel::usize i = 0u; i < count; ++i) {
        const ValueType t = values[i].type();
        if (t == ValueType::OBJECT) { hasObj = true; continue; }
        if (t == ValueType::CELL) { hasCell = true; continue; }
        if (t == ValueType::STRING || t == ValueType::STRUCT || t == ValueType::FUNC_HANDLE)
            throw Error(keel::format("cat: {} does not support type '{}'", ctxMsg, mtypeName(t)),
                        0, 0, "cat", "", "numkit:cat:type");
        if (t == ValueType::CHAR) { hasChar = true; continue; }
        if (isIntegerType(t)) {
            if (!hasInt) { hasInt = true; firstInt = t; }
            else if (t != firstInt)
                throw Error("cat: cannot concatenate different integer classes",
                            0, 0, "cat", "", "numkit:cat:typeMismatch");
            continue;
        }
        if (t == ValueType::COMPLEX)        hasComplex = true;
        else if (t == ValueType::COMPLEX_SINGLE) { hasComplex = true; hasSingle = true; }
        else if (t == ValueType::SINGLE)    hasSingle = true;
        else if (t == ValueType::DOUBLE)    hasDouble = true;
        else if (t == ValueType::LOGICAL)   hasLogical = true;
    }
    if (hasObj)  return ValueType::OBJECT;
    if (hasCell) return ValueType::CELL;
    if (hasChar) {
        if (hasLogical)
            throw Error("cat: conversion to char from logical is not possible",
                        0, 0, "cat", "", "numkit:cat:charLogical");
        return ValueType::CHAR;
    }
    if (hasInt) {
        if (hasComplex || hasSingle)
            throw Error("cat: cannot combine integer with complex or single values",
                        0, 0, "cat", "", "numkit:cat:intMixed");
        return firstInt;
    }
    if (hasComplex) return hasSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    if (hasSingle)  return ValueType::SINGLE;
    if (hasDouble)  return ValueType::DOUBLE;
    return hasLogical ? ValueType::LOGICAL : ValueType::DOUBLE;
}

inline Value castCatOperand(const Value &v, ValueType outType, keel::Allocator *alloc)
{
    if (v.type() == outType) return v;
    if (outType == ValueType::COMPLEX || outType == ValueType::COMPLEX_SINGLE) {
        Value r = cast(v, outType == ValueType::COMPLEX_SINGLE ? "single" : "double", alloc);
        r.promoteToComplex(alloc);
        return outType == ValueType::COMPLEX_SINGLE ? narrowDoubleToSingleIf(r, true, alloc) : r;
    }
    return cast(v, mtypeName(outType), alloc);
}

Value catDim3(const Value *values, keel::usize count, keel::Allocator *mr)
{
    if (count == 0u) return Value();

    const ValueType outType = promoteCatOutType(values, count, "dim 3");
    keel::usize R = 0u, C = 0u;
    bool anchored = false;
    keel::usize totalPages = 0u;
    for (keel::usize i = 0u; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0u) continue;
        const auto &dd = v.dims();
        if (!anchored) {
            R = dd.rows();
            C = dd.cols();
            anchored = true;
        } else if (dd.rows() != R || dd.cols() != C) {
            throw Error("cat: dim 3 inputs must agree on rows and cols",
                        0, 0, "cat", "", "numkit:cat:badDims");
        }
        totalPages += dd.is3D() ? dd.pages() : 1u;
    }
    if (!anchored) return Value();

    if (outType == ValueType::OBJECT)
        return Value::objectConcatN(values, count, Dims(R, C, totalPages), mr);

    const bool isCell = (outType == ValueType::CELL);
    Value r = isCell ? Value::cell3D(R, C, totalPages, mr)
                     : Value::matrix3dUninit(R, C, totalPages, outType, mr);
    if (isCell) {
        keel::usize pageOff = 0u;
        for (keel::usize i = 0u; i < count; ++i) {
            const auto &v = values[i];
            if (v.isEmpty() || v.numel() == 0u) continue;
            const keel::usize P = v.dims().is3D() ? v.dims().pages() : 1u;
            const keel::usize base = pageOff * R * C;
            const keel::usize n = R * C * P;
            if (v.isCell()) {
                for (keel::usize e = 0u; e < n; ++e) r.cellAt(base + e) = v.cellAt(e);
            } else {
                for (keel::usize e = 0u; e < n; ++e) r.cellAt(base + e) = v;
            }
            pageOff += P;
        }
        return r;
    }
    const keel::usize es = elementSize(outType);
    char *dst = static_cast<char *>(r.rawDataMut());
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize pageOff = 0u;
    for (keel::usize i = 0u; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0u) continue;
        const Value cv = castCatOperand(v, outType, scratch.allocator());
        const keel::usize P = v.dims().is3D() ? v.dims().pages() : 1u;
        keel::mem_copy(dst + pageOff * R * C * es,
                       static_cast<const char *>(cv.rawData()), R * C * P * es);
        pageOff += P;
    }
    return r;
}

Value catND(keel::i32 dim, const Value *values, keel::usize count, keel::Allocator *mr)
{
    if (count == 0u) return Value();
    const keel::i32 k = dim - 1;

    keel::i32 outNdim = dim;
    for (keel::usize i = 0u; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0u) continue;
        outNdim = keel::max(outNdim, v.dims().ndim());
    }
    constexpr keel::i32 kMaxNd = Dims::kMaxRank;
    if (outNdim > kMaxNd)
        throw Error("cat: rank exceeds 32",
                    0, 0, "cat", "", "numkit:cat:tooManyDims");

    const ValueType outType = promoteCatOutType(values, count, "ND cat");
    if (outType == ValueType::CELL || outType == ValueType::OBJECT)
        throw Error(keel::format("cat: ND cat does not support type '{}'", mtypeName(outType)),
                    0, 0, "cat", "", "numkit:cat:typeND");

    keel::usize outDim[kMaxNd];
    for (keel::i32 j = 0; j < outNdim; ++j) outDim[j] = 0u;
    bool anchored = false;

    for (keel::usize i = 0u; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0u) continue;
        const auto &d = v.dims();
        if (!anchored) {
            for (keel::i32 j = 0; j < outNdim; ++j)
                outDim[j] = (j < d.ndim()) ? d.dim(j) : 1u;
            anchored = true;
        } else {
            for (keel::i32 j = 0; j < outNdim; ++j) {
                const keel::usize vd = (j < d.ndim()) ? d.dim(j) : 1u;
                if (j == k) {
                    outDim[j] += vd;
                } else if (vd != outDim[j]) {
                    throw Error(keel::format("cat: dim {} inputs must agree on all axes except dim {}", dim, dim),
                                0, 0, "cat", "", "numkit:cat:badDims");
                }
            }
        }
    }
    if (!anchored) return Value();

    keel::usize B = 1u;
    for (keel::i32 j = 0; j < k; ++j) B *= outDim[j];
    keel::usize O = 1u;
    for (keel::i32 j = k + 1; j < outNdim; ++j) O *= outDim[j];

    auto result = Value::matrixNDUninit(outDim, outNdim, outType, mr);
    if (B == 0u || O == 0u || outDim[k] == 0u) return result;

    const keel::usize es = elementSize(outType);
    void *dst = result.rawDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize accumK = 0u;
    for (keel::usize i = 0u; i < count; ++i) {
        const auto &v = values[i];
        if (v.isEmpty() || v.numel() == 0u) continue;
        const Value cv = castCatOperand(v, outType, scratch.allocator());
        const auto &d = v.dims();
        const keel::usize inputDimK = (k < d.ndim()) ? d.dim(k) : 1u;
        if (inputDimK == 0u) continue;
        keel::concat_bytes_bno(cv.rawData(), dst, B, inputDimK, outDim[k], O, accumK, es);
        accumK += inputDimK;
    }
    return result;
}

} // namespace

Value reshape(const Value &x, keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    const keel::usize shape[3] = {rows, cols, pages};
    validateReshapeArgs(x, keel::ArrayRef<keel::usize>(shape, pages > 0u ? 3u : 2u));

    DimsArg d{rows, cols, pages};
    if (x.isObject()) {
        Dims nd = (d.pages > 0u) ? Dims(d.rows, d.cols, d.pages) : Dims(d.rows, d.cols);
        return x.objectReshape(nd, mr);
    }

    if (x.type() == ValueType::CELL || x.type() == ValueType::STRING) {
        const bool is3D = d.pages > 0u;
        Value r = (x.type() == ValueType::CELL)
            ? (is3D ? Value::cell3D(d.rows, d.cols, d.pages, mr)
                    : Value::cell(d.rows, d.cols, mr))
            : (is3D ? Value::stringArray3D(d.rows, d.cols, d.pages, mr)
                    : Value::stringArray(d.rows, d.cols, mr));
        const auto &src = x.cellDataVec();
        auto &dst = r.cellDataVec();
        for (keel::usize i = 0u; i < src.size() && i < dst.size(); ++i)
            dst[i] = src[i];
        return r;
    }

    Dims newDims = (d.pages > 0u) ? Dims(d.rows, d.cols, d.pages) : Dims(d.rows, d.cols);
    return x.reshapeDims(newDims, mr);
}

Value reshapeND(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr)
{
    const keel::usize nDims = dims.size();
    validateReshapeArgs(x, dims);
    return x.reshapeDims(Dims(dims.data(), keel::as<keel::i32>(nDims)), mr);
}

Value reshape(const Value &x, keel::ArrayRef<keel::usize> dims, keel::Allocator *mr)
{
    return reshapeND(x, dims, mr);
}

Value reshape(const Value &x, const Value &dim1, keel::ArrayRef<Value> moreDims, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> sizeArgs(scratch.allocator());
    sizeArgs.reserve(1u + moreDims.size());
    sizeArgs.push_back(dim1);
    for (const auto &d : moreDims)
        sizeArgs.push_back(d);
    keel::Array<keel::usize> dims = parseReshapeDims(x, sizeArgs.as_ref(), scratch);
    return reshape(x, keel::ArrayRef<keel::usize>(dims.data(), dims.size()), mr);
}

Value squeeze(const Value &x, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    keel::i32 nd = dd.ndim();
    while (nd > 2 && dd.dim(nd - 1) == 1u)
        --nd;

    if (nd <= 2)
        return reshape(x, dd.rows(), dd.cols(), 0u, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto kept = keel::Array<keel::usize>(scratch.allocator());
    kept.reserve(keel::as<keel::usize>(nd));
    for (keel::i32 i = 0; i < nd; ++i) {
        const keel::usize d = dd.dim(i);
        if (d != 1u) kept.push_back(d);
    }
    while (kept.size() < 2u) kept.push_back(1u);

    return reshape(x, keel::ArrayRef<keel::usize>(kept.data(), kept.size()), mr);
}

Value shiftdim(const Value &x, keel::i32 n, keel::Allocator *mr)
{
    return x.shiftdim(n, mr);
}

ShiftDimAuto shiftdimAuto(const Value &x, keel::Allocator *mr)
{
    auto res = x.shiftdimAuto(mr);
    return {keel::move(res.first), res.second};
}

void shiftdim(const Value &x, const Value &n, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!n.isUnset() && !n.isEmpty()) {
        const keel::i32 nVal = argcheck::expectedInteger(
            argcheck::expectedReal(n, 2, "n", "shiftdim"), 2, "n", "shiftdim");
        if (!outs.empty())
            outs[0] = shiftdim(x, nVal, mr);
        if (outs.size() > 1u)
            outs[1] = Value::scalar(keel::as<keel::f64>(nVal), mr);
        return;
    }
    auto res = shiftdimAuto(x, mr);
    if (!outs.empty())
        outs[0] = keel::move(res.v);
    if (outs.size() > 1u)
        outs[1] = Value::scalar(keel::as<keel::f64>(res.dropped), mr);
}

Value permute(const Value &x, keel::ArrayRef<keel::i32> perm, keel::Allocator *mr)
{
    return x.permute(perm, mr);
}

Value ipermute(const Value &x, keel::ArrayRef<keel::i32> perm, keel::Allocator *mr)
{
    return x.ipermute(perm, mr);
}

Value permute(const Value &x, const Value &order, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = permFromValue(order, scratch.allocator());
    return permute(x, keel::ArrayRef<keel::i32>(perm.data(), perm.size()), mr);
}

Value ipermute(const Value &x, const Value &order, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto perm = permFromValue(order, scratch.allocator());
    return ipermute(x, keel::ArrayRef<keel::i32>(perm.data(), perm.size()), mr);
}

Value horzcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (values.empty())
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    return Value::horzcat(values.data(), values.size(), mr);
}

Value vertcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (values.empty())
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    return Value::vertcat(values.data(), values.size(), mr);
}

Value cat(keel::i32 dim, keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (dim < 1)
        throw Error("cat: dim must be a positive integer",
                    0, 0, "cat", "", "numkit:cat:badDim");
    switch (dim) {
    case 1: return vertcat(values, mr);
    case 2: return horzcat(values, mr);
    case 3: return catDim3(values.data(), values.size(), mr);
    default: return catND(dim, values.data(), values.size(), mr);
    }
}

Value cat(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 2u, "cat");
    const keel::i32 dim = argcheck::dimArg(args[0], "cat");
    return cat(dim, args.slice(1u), mr);
}

Value sub2ind(const Value &siz, keel::ArrayRef<Value> subs, keel::Allocator *mr)
{
    const keel::usize nDims = siz.numel();
    if (nDims == 0u)
        throw Error("sub2ind: siz must not be empty",
                    0, 0, "sub2ind", "", "numkit:sub2ind:badSiz");
    if (subs.empty())
        throw Error("sub2ind: requires at least 1 subscript",
                    0, 0, "sub2ind", "", "numkit:sub2ind:nargin");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto dims = keel::Array<keel::usize>(nDims, scratch.allocator());
    const keel::ArrayRef<keel::f64> sizV = siz.viewDouble(scratch);
    for (keel::usize i = 0u; i < nDims; ++i)
        dims[i] = keel::as<keel::usize>(sizV[i]);

    const keel::usize nSubs = subs.size();
    if (nSubs > nDims)
        throw Error("sub2ind: too many subscript arrays for given siz",
                    0, 0, "sub2ind", "", "numkit:sub2ind:tooManySubs");

    const Value &shapeRef = subs[0];
    const keel::usize outN = shapeRef.numel();
    for (keel::usize a = 0u; a < nSubs; ++a)
        if (subs[a].numel() != outN)
            throw Error("sub2ind: subscript arrays must be the same size",
                        0, 0, "sub2ind", "", "numkit:sub2ind:shape");

    keel::Array<keel::ArrayRef<keel::f64>> subViews(nSubs, scratch.allocator());
    for (keel::usize d = 0u; d < nSubs; ++d)
        subViews[d] = subs[d].viewDouble(scratch);

    auto r = (shapeRef.isScalar())
                ? Value::scalar(0.0, mr)
                : Value::matrix(shapeRef.dims().rows(), shapeRef.dims().cols(),
                                ValueType::DOUBLE, mr);
    keel::f64 *dst = r.doubleDataMut();
    auto strideOfDim = [&](keel::usize d) {
        keel::usize s = 1u;
        for (keel::usize i = 0u; i < d && i < nDims; ++i) s *= dims[i];
        return s;
    };
    keel::Array<keel::usize> dimBounds(nSubs, scratch.allocator());
    for (keel::usize d = 0u; d < nSubs; ++d) {
        if (d + 1u < nSubs) {
            dimBounds[d] = dims[d];
        } else {
            keel::usize b = 1u;
            for (keel::usize i = d; i < nDims; ++i) b *= dims[i];
            dimBounds[d] = b;
        }
    }
    for (keel::usize k = 0u; k < outN; ++k) {
        keel::usize lin = 0u;
        for (keel::usize d = 0u; d < nSubs; ++d) {
            const keel::f64 sd = subs[d].isScalar() ? subs[d].toScalar() : subViews[d][k];
            if (!keel::is_finite(sd) || sd < 1.0 || keel::floor(sd) != sd ||
                keel::as<keel::usize>(sd) > dimBounds[d]) {
                throw Error("sub2ind: subscript out of range",
                            0, 0, "sub2ind", "", "numkit:sub2ind:indexOutOfRange");
            }
            const keel::usize idx = keel::as<keel::usize>(sd) - 1u;
            lin += idx * strideOfDim(d);
        }
        dst[k] = keel::as<keel::f64>(lin + 1u);
    }
    return r;
}

keel::Array<Value> ind2sub(const Value &siz, const Value &ind, keel::usize nout, keel::Allocator *mr)
{
    const keel::usize nDims = siz.numel();
    if (nDims == 0u)
        throw Error("ind2sub: siz must not be empty",
                    0, 0, "ind2sub", "", "numkit:ind2sub:badSiz");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto dims = keel::Array<keel::usize>(nDims, scratch.allocator());
    const keel::ArrayRef<keel::f64> sizV = siz.viewDouble(scratch);
    for (keel::usize i = 0u; i < nDims; ++i)
        dims[i] = keel::as<keel::usize>(sizV[i]);

    const keel::usize outDims = (nout == 0u) ? nDims : nout;
    const keel::usize outN = ind.numel();

    auto effDim = [&](keel::usize d) -> keel::usize {
        if (d + 1u < outDims) return d < nDims ? dims[d] : 1u;
        keel::usize r = 1u;
        for (keel::usize i = d; i < nDims; ++i) r *= dims[i];
        return r ? r : 1u;
    };
    keel::Array<keel::usize> stride(outDims, scratch.allocator());
    {
        keel::usize s = 1u;
        for (keel::usize d = 0u; d < outDims; ++d) {
            stride[d] = s;
            s *= effDim(d);
        }
    }

    auto makeLike = [&]() {
        return ind.isScalar()
                   ? Value::scalar(0.0, mr)
                   : Value::matrix(ind.dims().rows(), ind.dims().cols(), ValueType::DOUBLE, mr);
    };
    keel::Array<Value> rs(mr);
    rs.reserve(outDims);
    for (keel::usize i = 0u; i < outDims; ++i) rs.push_back(makeLike());

    const keel::ArrayRef<keel::f64> indV = ind.isScalar() ? keel::ArrayRef<keel::f64>{} : ind.viewDouble(scratch);
    for (keel::usize k = 0u; k < outN; ++k) {
        const keel::f64 iv = ind.isScalar() ? ind.toScalar() : indV[k];
        const keel::usize lin = keel::as<keel::usize>(iv) - 1u;
        for (keel::usize d = 0u; d < outDims; ++d) {
            const keel::usize v = (d + 1u < outDims)
                                 ? (lin / stride[d]) % effDim(d)
                                 : (lin / stride[d]);
            rs[d].doubleDataMut()[k] = keel::as<keel::f64>(v + 1u);
        }
    }
    return rs;
}

void ind2sub(const Value &siz, const Value &ind, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::Array<Value> rs = ind2sub(siz, ind, keel::max<keel::usize>(outs.size(), 1u), mr);
    for (keel::usize i = 0u; i < rs.size() && i < outs.size(); ++i)
        outs[i] = keel::move(rs[i]);
}

} // namespace numkit
