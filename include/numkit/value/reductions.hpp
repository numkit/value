#pragma once
// include/numkit/value/reductions.hpp
//
// Shared reduce-along-dim infrastructure over `numkit::Value` + `keel::vmath`.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/vmath.h>

#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit {

inline keel::i32 firstNonSingletonDim(const Value &x)
{
    const auto &d = x.dims();
    const keel::i32 nd = d.ndim();
    for (keel::i32 i = 0; i < nd; ++i) {
        if (d.dim(i) != 1u) return i + 1;
    }
    return 1;
}

inline keel::i32 validateDim(const Value &x, keel::i32 dim, keel::StringRef fn)
{
    if (dim < 1) {
        throw Error(keel::format("{}: dim must be a positive integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badDim", fn));
    }
    const keel::i32 nd = x.dims().ndim();
    if (dim > nd)
        return nd + 1;
    return dim;
}

inline DimsArg outShapeForDim(const Value &x, keel::i32 dim)
{
    const auto &d = x.dims();
    DimsArg o{d.rows(), d.cols(), d.is3D() ? d.pages() : 0u};
    switch (dim) {
    case 1: o.rows = 1u; break;
    case 2: o.cols = 1u; break;
    case 3: o.pages = (o.pages == 0u) ? 0u : 1u; break;
    default: break;
    }
    return o;
}

struct BnoExtent {
    keel::usize B = 1u;
    keel::usize N = 1u;
    keel::usize O = 1u;
};

inline Value makeFilledReductionScalar(ValueType t, keel::f64 fillVal, keel::Allocator *mr)
{
    if (t == ValueType::DOUBLE) return Value::scalar(fillVal, mr);
    if (t == ValueType::LOGICAL) return Value::logicalScalar(fillVal != 0.0, mr);
    if (t == ValueType::COMPLEX) return Value::complexScalar(keel::c64(fillVal, 0.0), mr);
    if (t == ValueType::COMPLEX_SINGLE)
        return Value::complexSingleScalar(keel::as<keel::f32>(fillVal), 0.0f, mr);
    Value v = Value::matrix(1u, 1u, t, mr);
    indexSet(v, nullptr, 1u, Value::scalar(fillVal, mr));
    return v;
}

inline Value emptyReductionResult(const Value &x, keel::i32 dimArg, ValueType outType,
                                  keel::f64 fillVal, keel::Allocator *mr)
{
    const auto &dd = x.dims();
    if (dimArg <= 0 && dd.ndim() <= 2 && dd.rows() == 0u && dd.cols() == 0u)
        return makeFilledReductionScalar(outType, fillVal, mr);

    const keel::i32 redDim = (dimArg <= 0) ? firstNonSingletonDim(x) : dimArg;
    const keel::i32 nd = keel::max<keel::i32>(2, dd.ndim());
    keel::usize outDims[Dims::kMaxRank];
    for (keel::i32 i = 0; i < nd; ++i)
        outDims[i] = (i + 1 == redDim) ? 1u : dd.dim(i);

    Value out = Value::matrixND(outDims, nd, outType, mr);
    const keel::usize n = out.numel();
    if (n > 0u && fillVal != 0.0) {
        if (outType == ValueType::DOUBLE)
            keel::fill_n(out.dataMut<keel::f64>(), n, fillVal);
        else if (outType == ValueType::SINGLE)
            keel::fill_n(out.dataMut<keel::f32>(), n, keel::as<keel::f32>(fillVal));
        else if (outType == ValueType::LOGICAL)
            keel::fill_n(out.logicalSpanMut().data(), n, keel::u8{1u});
        else
            indexSet(out, nullptr, n, Value::scalar(fillVal, mr));
    }
    return out;
}

inline BnoExtent bnoExtentForDim(const Dims &d, keel::i32 dim) noexcept
{
    const keel::i32 nd = d.ndim();
    if (dim < 1 || dim > nd)
        return BnoExtent{d.numel(), 1u, 1u};
    const keel::i32 axis = dim - 1;
    keel::usize b = 1u;
    for (keel::i32 i = 0; i < axis; ++i) b *= d.dim(i);
    keel::usize o = 1u;
    for (keel::i32 i = axis + 1; i < nd; ++i) o *= d.dim(i);
    return BnoExtent{b, d.dim(axis), o};
}

inline keel::usize sliceLenForDim(const Value &x, keel::i32 dim)
{
    const auto &d = x.dims();
    switch (dim) {
    case 1: return d.rows();
    case 2: return d.cols();
    case 3: return d.is3D() ? d.pages() : 1u;
    default: return 1u;
    }
}

namespace detail_reductions {

template <typename VisitFn>
void forEachSliceBNO(const Value &x, keel::usize B, keel::usize sliceLen,
                     keel::usize O, VisitFn &&visit, keel::Allocator *mr = nullptr)
{
    if (B == 0u || O == 0u) return;
    if (sliceLen == 0u) {
        keel::vmath::for_each_slice_bno<keel::f64>(
            nullptr, B, 0u, O, keel::forward<VisitFn>(visit), mr);
        return;
    }
    keel::ArenaTemp srcScratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> srcView = coerce::viewDouble(x, srcScratch);
    keel::vmath::for_each_slice_bno<keel::f64>(
        srcView.data(), B, sliceLen, O, keel::forward<VisitFn>(visit), mr);
}

} // namespace detail_reductions

template <typename F>
void forEachSlice(const Value &x, keel::i32 dim, F &&f, keel::Allocator *mr = nullptr)
{
    const auto &d = x.dims();
    const keel::usize R = d.rows(), C = d.cols(), P = d.is3D() ? d.pages() : 1u;
    if (dim == 1) {
        detail_reductions::forEachSliceBNO(x, 1u, R, C * P, keel::forward<F>(f), mr);
    } else if (dim == 2) {
        detail_reductions::forEachSliceBNO(x, R, C, P, keel::forward<F>(f), mr);
    } else if (dim == 3) {
        detail_reductions::forEachSliceBNO(x, R * C, P, 1u, keel::forward<F>(f), mr);
    }
}

inline keel::Array<keel::usize> outShapeForDimND(const Value &x, keel::i32 dim,
                                                 keel::Allocator *mr = nullptr)
{
    const auto &d = x.dims();
    keel::Array<keel::usize> shape(d.ndim(), mr);
    for (keel::i32 i = 0; i < d.ndim(); ++i)
        shape[i] = (i + 1 == dim) ? 1u : d.dim(i);
    return shape;
}

template <typename F>
void forEachSliceND(const Value &x, keel::i32 dim, keel::f64 *dst, F &&f,
                    keel::Allocator *mr = nullptr)
{
    const auto &d = x.dims();
    const keel::i32 redAxis = dim - 1;
    const keel::usize sliceLen = d.dim(redAxis);
    keel::usize B = 1u;
    for (keel::i32 i = 0; i < redAxis; ++i) B *= d.dim(i);
    keel::usize O = 1u;
    for (keel::i32 i = redAxis + 1; i < d.ndim(); ++i) O *= d.dim(i);

    detail_reductions::forEachSliceBNO(x, B, sliceLen, O,
        [&](keel::usize outIdx, keel::f64 *slice, keel::usize n) {
            dst[outIdx] = f(outIdx, slice, n);
        }, mr);
}

template <typename F>
Value applyAlongDim(const Value &x, keel::i32 dim, F &&f, keel::Allocator *mr = nullptr)
{
    if (x.isEmpty() && x.dims().ndim() < 4)
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isScalar() || (x.dims().isVector() && (dim <= 0 || dim == firstNonSingletonDim(x)))) {
        const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
        keel::Array<keel::f64> buf(xv.size(), scratch.allocator());
        keel::mem_copy(buf.data(), xv.data(), xv.size() * sizeof(keel::f64));
        return Value::scalar(f(keel::usize{0u}, buf.data(), buf.size()), mr);
    }
    if (dim > x.dims().ndim()) {
        Value out = createForDimsUninit(x.dims(), ValueType::DOUBLE, mr);
        keel::f64 *dst = out.dataMut<keel::f64>();
        const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
        const keel::usize n = xv.size();
        for (keel::usize i = 0u; i < n; ++i) {
            keel::f64 v = xv[i];
            dst[i] = f(i, &v, keel::usize{1u});
        }
        return out;
    }
    if (x.dims().ndim() >= 4 && dim >= 1 && dim <= x.dims().ndim()) {
        auto shape = outShapeForDimND(x, dim, scratch.allocator());
        Value out = Value::matrixNDUninit(shape.data(),
                                          keel::as<keel::i32>(shape.size()),
                                          ValueType::DOUBLE, mr);
        forEachSliceND(x, dim, out.dataMut<keel::f64>(), keel::forward<F>(f), scratch.allocator());
        return out;
    }
    auto outShape = outShapeForDim(x, dim);
    Value out = createMatrixUninit(outShape, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    forEachSlice(x, dim, [&](keel::usize outIdx, keel::f64 *slice, keel::usize n) {
        dst[outIdx] = f(outIdx, slice, n);
    }, scratch.allocator());
    return out;
}

inline keel::i32 resolveDim(const Value &x, keel::i32 explicitDim, keel::StringRef fn)
{
    if (explicitDim > 0) return validateDim(x, explicitDim, fn);
    return firstNonSingletonDim(x);
}

inline keel::usize compactNonNan(keel::f64 *data, keel::usize n)
{
    return keel::vmath::compact_non_nan(data, n);
}

} // namespace numkit
