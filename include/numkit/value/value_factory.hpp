#pragma once
// include/numkit/value/value_factory.hpp
//
// Pure L0 Value shape factories (zero SIMD / Engine dependencies).

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>

namespace numkit {

/// 2D/3D shape descriptor for createMatrix (pages == 0 -> 2D).
struct DimsArg
{
    keel::usize rows = 1u, cols = 1u, pages = 0u;
};

/// Create a zero-initialized matrix / 3-D array with the given dimensions and element type.
[[nodiscard]] inline Value createMatrix(DimsArg d, ValueType type, keel::Allocator *mr = nullptr)
{
    if (d.pages > 0u)
        return Value::matrix3d(d.rows, d.cols, d.pages, type, mr);
    return Value::matrix(d.rows, d.cols, type, mr);
}

/// Create an uninitialized POD numeric/logical/char matrix / 3-D array.
[[nodiscard]] inline Value createMatrixUninit(DimsArg d, ValueType type, keel::Allocator *mr = nullptr)
{
    if (d.pages > 0u)
        return Value::matrix3dUninit(d.rows, d.cols, d.pages, type, mr);
    return Value::matrixUninit(d.rows, d.cols, type, mr);
}

/// Allocate a Value with the given Dims, picking the rank-appropriate ctor.
[[nodiscard]] inline Value createForDims(const Dims &d, ValueType type, keel::Allocator *mr = nullptr)
{
    return Value::forDims(d, type, mr);
}

[[nodiscard]] inline Value createForDimsUninit(const Dims &d, ValueType type, keel::Allocator *mr = nullptr)
{
    return Value::forDimsUninit(d, type, mr);
}

/// Allocate a Value with the same shape as `src` and element type `type`.
[[nodiscard]] inline Value createLike(const Value &src, ValueType type, keel::Allocator *mr = nullptr)
{
    return Value::like(src, type, mr);
}

[[nodiscard]] inline Value createLikeUninit(const Value &src, ValueType type, keel::Allocator *mr = nullptr)
{
    return Value::likeUninit(src, type, mr);
}

/// Construct a DOUBLE Value from typed contiguous buffer `src`.
template <class Src>
    requires(keel::IsIntegral<keel::RemoveCvRef<Src>> && !keel::IsSame<keel::RemoveCvRef<Src>, bool>)
         || keel::IsFloatingPoint<keel::RemoveCvRef<Src>>
[[nodiscard]] inline Value fromBufferDouble(const Dims &d, keel::ArrayRef<Src> src, keel::Allocator *mr = nullptr)
{
    return Value::fromBuffer(d, src, ValueType::DOUBLE, mr);
}

template <class Src>
[[nodiscard]] inline Value fromVectorDouble(keel::ArrayRef<Src> src, bool asRow = false, keel::Allocator *mr = nullptr)
{
    return fromBufferDouble(Dims(asRow ? 1u : src.size(), asRow ? src.size() : 1u), src, mr);
}

/// Construct a 1-based DOUBLE Value from 0-based index buffer `idx`.
[[nodiscard]] inline Value fromIndices0Based(const Dims &d, keel::ArrayRef<keel::usize> idx, keel::Allocator *mr = nullptr)
{
    return Value::fromIndices0Based(d, idx, mr);
}

[[nodiscard]] inline Value fromIndices0Based(keel::ArrayRef<keel::usize> idx, bool asRow = false, keel::Allocator *mr = nullptr)
{
    return Value::fromIndices0Based(idx, asRow, mr);
}

template <class Idx>
    requires(keel::IsIntegral<keel::RemoveCvRef<Idx>> && !keel::IsSame<keel::RemoveCvRef<Idx>, bool>
             && !keel::IsSame<keel::RemoveCvRef<Idx>, keel::usize>
             && (sizeof(Idx) == 4 || sizeof(Idx) == 8))
[[nodiscard]] inline Value fromIndices0Based(const Dims &d, keel::ArrayRef<Idx> idx, keel::Allocator *mr = nullptr)
{
    const keel::usize n = d.numel();
    if (n == 0u) return Value::forDims(d, ValueType::DOUBLE, mr);
    Value out = Value::forDimsUninit(d, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    const Idx *src = idx.data();
    for (keel::usize i = 0u; i < n; ++i)
        dst[i] = keel::index_0_to_1_f64(keel::as<keel::usize>(src[i]));
    return out;
}

template <class Idx>
    requires(keel::IsIntegral<keel::RemoveCvRef<Idx>> && !keel::IsSame<keel::RemoveCvRef<Idx>, bool>
             && !keel::IsSame<keel::RemoveCvRef<Idx>, keel::usize>
             && (sizeof(Idx) == 4 || sizeof(Idx) == 8))
[[nodiscard]] inline Value fromIndices0Based(keel::ArrayRef<Idx> idx, bool asRow = false, keel::Allocator *mr = nullptr)
{
    const keel::usize n = idx.size();
    return fromIndices0Based(Dims(asRow ? 1u : n, asRow ? n : 1u), idx, mr);
}

} // namespace numkit
