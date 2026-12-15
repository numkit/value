#pragma once
// include/numkit/value/value_factory.hpp
//
// Pure L0 Value shape factories (zero SIMD / Engine dependencies).

#include <keel/core.h>
#include <keel/function_ref.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>

namespace numkit {

namespace detail {

template <class Dst, class Src>
inline Dst convertBufferElem(const Src &v) noexcept
{
    using CleanSrc = keel::RemoveCvRef<Src>;
    if constexpr (keel::IsSame<CleanSrc, keel::c64> || keel::IsSame<CleanSrc, keel::c32>) {
        if constexpr (keel::IsSame<Dst, keel::c64>) return keel::c64(keel::as<keel::f64>(v.real()), keel::as<keel::f64>(v.imag()));
        else if constexpr (keel::IsSame<Dst, keel::c32>) return keel::c32(keel::as<keel::f32>(v.real()), keel::as<keel::f32>(v.imag()));
        else if constexpr (keel::IsFloatingPoint<Dst>) return keel::as<Dst>(v.real());
        else if constexpr (keel::IsSame<Dst, char>) return static_cast<char>(keel::round_saturate<keel::u8>(v.real()));
        else return keel::round_saturate<Dst>(v.real());
    } else {
        if constexpr (keel::IsSame<Dst, keel::c64>) return keel::c64(keel::as<keel::f64>(v), 0.0);
        else if constexpr (keel::IsSame<Dst, keel::c32>) return keel::c32(keel::as<keel::f32>(v), 0.0f);
        else if constexpr (keel::IsFloatingPoint<Dst>) return keel::as<Dst>(v);
        else if constexpr (keel::IsSame<Dst, char>) {
            if constexpr (keel::IsFloatingPoint<CleanSrc>)
                return static_cast<char>(keel::round_saturate<keel::u8>(v));
            else
                return static_cast<char>(v);
        } else if constexpr (keel::IsSame<CleanSrc, Dst>) {
            return v;
        } else if constexpr (keel::IsSame<CleanSrc, bool>) {
            return v ? Dst{1} : Dst{0};
        } else if constexpr (keel::IsFloatingPoint<CleanSrc>) {
            return keel::round_saturate<Dst>(v);
        } else if constexpr (keel::IsUnsigned<Dst>) {
            if constexpr (!keel::IsUnsigned<CleanSrc>) {
                if (v <= CleanSrc{0}) return Dst{0};
            }
            const keel::u64 uv = keel::as<keel::u64>(v);
            if (uv >= keel::as<keel::u64>(keel::Limits<Dst>::kMax)) return keel::Limits<Dst>::kMax;
            return keel::as<Dst>(uv);
        } else {
            if constexpr (keel::IsUnsigned<CleanSrc>) {
                const keel::u64 uv = keel::as<keel::u64>(v);
                if (uv >= keel::as<keel::u64>(keel::Limits<Dst>::kMax)) return keel::Limits<Dst>::kMax;
                return keel::as<Dst>(uv);
            } else {
                const keel::i64 sv = keel::as<keel::i64>(v);
                if (sv <= keel::as<keel::i64>(keel::Limits<Dst>::kMin)) return keel::Limits<Dst>::kMin;
                if (sv >= keel::as<keel::i64>(keel::Limits<Dst>::kMax)) return keel::Limits<Dst>::kMax;
                return keel::as<Dst>(sv);
            }
        }
    }
}

} // namespace detail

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

template <class T>
    requires detail::is_native_value_elem_v<T>
[[nodiscard]] inline Value createMatrixTyped(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr)
{
    return Value::matrix(rows, cols, detail::value_type_for<T>::type, mr);
}

template <class T>
    requires detail::is_native_value_elem_v<T>
[[nodiscard]] inline Value createMatrixUninitTyped(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr)
{
    return Value::matrixUninit(rows, cols, detail::value_type_for<T>::type, mr);
}

[[nodiscard]] inline Value createComplexMatrix(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr)
{
    return Value::matrix(rows, cols, ValueType::COMPLEX, mr);
}

[[nodiscard]] inline Value createComplexMatrixUninit(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr)
{
    return Value::matrixUninit(rows, cols, ValueType::COMPLEX, mr);
}

[[nodiscard]] inline Value createComplexSingleMatrix(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr)
{
    return Value::matrix(rows, cols, ValueType::COMPLEX_SINGLE, mr);
}

[[nodiscard]] inline Value createComplexSingleMatrixUninit(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr)
{
    return Value::matrixUninit(rows, cols, ValueType::COMPLEX_SINGLE, mr);
}

/// Construct an identity / ones-diagonal `rows x cols` matrix of class `t`.
[[nodiscard]] Value createEye(keel::usize rows, keel::usize cols, ValueType t = ValueType::DOUBLE,
                              keel::Allocator *mr = nullptr);

[[nodiscard]] inline Value createEye(keel::usize n, ValueType t = ValueType::DOUBLE,
                                     keel::Allocator *mr = nullptr)
{
    return createEye(n, n, t, mr);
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

template <class T>
    requires detail::is_native_value_elem_v<T>
[[nodiscard]] inline Value fromRow(keel::ArrayRef<T> src, keel::Allocator *mr = nullptr)
{
    constexpr ValueType vt = detail::value_type_for<T>::type;
    const keel::usize n = src.size();
    if (n == 0u) return Value::matrix(1u, 0u, vt, mr);
    Value out = Value::matrixUninit(1u, n, vt, mr);
    keel::mem_copy(out.rawDataMut(), src.data(), n * sizeof(T));
    return out;
}

template <class T>
    requires detail::is_native_value_elem_v<T>
[[nodiscard]] inline Value fromCol(keel::ArrayRef<T> src, keel::Allocator *mr = nullptr)
{
    constexpr ValueType vt = detail::value_type_for<T>::type;
    const keel::usize n = src.size();
    if (n == 0u) return Value::matrix(0u, 1u, vt, mr);
    Value out = Value::matrixUninit(n, 1u, vt, mr);
    keel::mem_copy(out.rawDataMut(), src.data(), n * sizeof(T));
    return out;
}

/// Construct a Value of shape `d` and class `target` by converting contiguous elements from `src`.
template <class Src>
[[nodiscard]] inline Value fromBuffer(const Dims &d, keel::ArrayRef<Src> src, ValueType target,
                                      keel::Allocator *mr = nullptr)
{
    using CleanSrc = keel::RemoveCvRef<Src>;
    const keel::usize n = d.numel();
    if (n == 0u) return Value::forDims(d, target, mr);
    Value out = Value::forDimsUninit(d, target, mr);
    const Src *s = src.data();
    auto fillTarget = [&]<class Dst>(Dst *od) {
        if constexpr (keel::IsSame<CleanSrc, Dst>) {
            keel::mem_copy(od, s, n * sizeof(Dst));
        } else {
            for (keel::usize i = 0u; i < n; ++i)
                od[i] = detail::convertBufferElem<Dst>(s[i]);
        }
    };
    switch (target) {
    case ValueType::DOUBLE:         fillTarget(out.dataMut<keel::f64>()); break;
    case ValueType::SINGLE:         fillTarget(out.dataMut<keel::f32>()); break;
    case ValueType::COMPLEX:        fillTarget(out.dataMut<keel::c64>()); break;
    case ValueType::COMPLEX_SINGLE: fillTarget(out.dataMut<keel::c32>()); break;
    case ValueType::LOGICAL: {
        keel::u8 *od = out.logicalSpanMut().data();
        for (keel::usize i = 0u; i < n; ++i) {
            if constexpr (keel::IsSame<CleanSrc, keel::c64> || keel::IsSame<CleanSrc, keel::c32>)
                od[i] = (s[i].real() != 0 || s[i].imag() != 0) ? 1u : 0u;
            else
                od[i] = (s[i] != CleanSrc{0}) ? 1u : 0u;
        }
        break;
    }
    case ValueType::INT8:   fillTarget(out.dataMut<keel::i8>()); break;
    case ValueType::INT16:  fillTarget(out.dataMut<keel::i16>()); break;
    case ValueType::INT32:  fillTarget(out.dataMut<keel::i32>()); break;
    case ValueType::INT64:  fillTarget(out.dataMut<keel::i64>()); break;
    case ValueType::UINT8:  fillTarget(out.dataMut<keel::u8>()); break;
    case ValueType::UINT16: fillTarget(out.dataMut<keel::u16>()); break;
    case ValueType::UINT32: fillTarget(out.dataMut<keel::u32>()); break;
    case ValueType::UINT64: fillTarget(out.dataMut<keel::u64>()); break;
    case ValueType::CHAR:   fillTarget(out.dataMut<char>()); break;
    default:
        break;
    }
    return out;
}

/// Construct a 1-D row (`asRow=true`) or column (`asRow=false`) Value from contiguous `src`.
template <class Src>
[[nodiscard]] inline Value fromVector(keel::ArrayRef<Src> src, bool asRow = false,
                                      ValueType target = ValueType::DOUBLE, keel::Allocator *mr = nullptr)
{
    const keel::usize n = src.size();
    return fromBuffer(Dims(asRow ? 1u : n, asRow ? n : 1u), src, target, mr);
}

/// Construct a `rows x cols` diagonal matrix from `diag` converting entries into `target`.
template <class Src>
[[nodiscard]] inline Value fromDiag(keel::ArrayRef<Src> diag, keel::usize rows, keel::usize cols,
                                    ValueType target, keel::Allocator *mr = nullptr)
{
    using CleanSrc = keel::RemoveCvRef<Src>;
    const keel::usize k = keel::min(diag.size(), keel::min(rows, cols));
    if (k == 0u) return Value::matrix(rows, cols, target, mr);
    const Src *s = diag.data();
    if (rows == 1u && cols == 1u) {
        if (target == ValueType::DOUBLE)
            return Value::scalar(detail::convertBufferElem<keel::f64>(s[0]), mr);
        if (target == ValueType::LOGICAL) {
            if constexpr (keel::IsSame<CleanSrc, keel::c64>)
                return Value::logicalScalar(s[0].real() != 0.0 || s[0].imag() != 0.0, mr);
            else if constexpr (keel::IsSame<CleanSrc, keel::c32>)
                return Value::logicalScalar(s[0].real() != 0.0f || s[0].imag() != 0.0f, mr);
            else
                return Value::logicalScalar(s[0] != CleanSrc{0}, mr);
        }
    }
    Value out = Value::matrix(rows, cols, target, mr);
    auto fillDiag = [&]<class Dst>(Dst *od) {
        for (keel::usize i = 0u; i < k; ++i)
            od[i + i * rows] = detail::convertBufferElem<Dst>(s[i]);
    };
    switch (target) {
    case ValueType::DOUBLE:         fillDiag(out.dataMut<keel::f64>()); break;
    case ValueType::SINGLE:         fillDiag(out.dataMut<keel::f32>()); break;
    case ValueType::COMPLEX:        fillDiag(out.dataMut<keel::c64>()); break;
    case ValueType::COMPLEX_SINGLE: fillDiag(out.dataMut<keel::c32>()); break;
    case ValueType::LOGICAL: {
        keel::u8 *od = out.logicalSpanMut().data();
        for (keel::usize i = 0u; i < k; ++i) {
            if constexpr (keel::IsSame<CleanSrc, keel::c64> || keel::IsSame<CleanSrc, keel::c32>)
                od[i + i * rows] = (s[i].real() != 0 || s[i].imag() != 0) ? 1u : 0u;
            else
                od[i + i * rows] = (s[i] != CleanSrc{0}) ? 1u : 0u;
        }
        break;
    }
    case ValueType::INT8:   fillDiag(out.dataMut<keel::i8>()); break;
    case ValueType::INT16:  fillDiag(out.dataMut<keel::i16>()); break;
    case ValueType::INT32:  fillDiag(out.dataMut<keel::i32>()); break;
    case ValueType::INT64:  fillDiag(out.dataMut<keel::i64>()); break;
    case ValueType::UINT8:  fillDiag(out.dataMut<keel::u8>()); break;
    case ValueType::UINT16: fillDiag(out.dataMut<keel::u16>()); break;
    case ValueType::UINT32: fillDiag(out.dataMut<keel::u32>()); break;
    case ValueType::UINT64: fillDiag(out.dataMut<keel::u64>()); break;
    case ValueType::CHAR:   fillDiag(out.dataMut<char>()); break;
    default:
        break;
    }
    return out;
}

template <class T>
    requires detail::is_native_value_elem_v<T>
[[nodiscard]] inline Value fromDiag(keel::ArrayRef<T> diag, keel::usize rows, keel::usize cols,
                                    keel::Allocator *mr = nullptr)
{
    return fromDiag(diag, rows, cols, detail::value_type_for<T>::type, mr);
}

template <class T>
    requires detail::is_native_value_elem_v<T>
[[nodiscard]] inline Value fromDiag(keel::ArrayRef<T> diag, keel::Allocator *mr = nullptr)
{
    return fromDiag(diag, diag.size(), diag.size(), detail::value_type_for<T>::type, mr);
}

/// Construct a `rows x cols` DOUBLE diagonal matrix from `diag` (missing entries zeroed).
[[nodiscard]] inline Value fromDiagRect(keel::ArrayRef<keel::f64> diag, keel::usize rows, keel::usize cols,
                                        keel::Allocator *mr = nullptr)
{
    return fromDiag(diag, rows, cols, ValueType::DOUBLE, mr);
}

/// Construct a DOUBLE Value from typed contiguous buffer `src`.
template <class Src>
    requires(keel::IsIntegral<keel::RemoveCvRef<Src>> && !keel::IsSame<keel::RemoveCvRef<Src>, bool>)
         || keel::IsFloatingPoint<keel::RemoveCvRef<Src>>
[[nodiscard]] inline Value fromBufferDouble(const Dims &d, keel::ArrayRef<Src> src, keel::Allocator *mr = nullptr)
{
    return fromBuffer(d, src, ValueType::DOUBLE, mr);
}

template <class Src>
[[nodiscard]] inline Value fromVectorDouble(keel::ArrayRef<Src> src, bool asRow = false, keel::Allocator *mr = nullptr)
{
    return fromBufferDouble(Dims(asRow ? 1u : src.size(), asRow ? src.size() : 1u), src, mr);
}

/// Construct a 1-based DOUBLE Value from 0-based index buffer `idx`.
[[nodiscard]] Value fromIndices0Based(const Dims &d, keel::ArrayRef<keel::usize> idx, keel::Allocator *mr = nullptr);
[[nodiscard]] Value fromIndices0Based(keel::ArrayRef<keel::usize> idx, bool asRow = false, keel::Allocator *mr = nullptr);

/// Construct a 1-based permutation vector (`asMatrix=false`) or matrix (`asMatrix=true`) from 0-based `perm`.
[[nodiscard]] Value fromPerm0(keel::ArrayRef<keel::usize> perm, bool asMatrix,
                              bool singleMatrix = false, keel::Allocator *mr = nullptr);

/// Populate `outs[0 .. min(outs.size(), count) - 1]` by invoking `fn(idx)`.
void fillOutputs(keel::MutArrayRef<Value> outs, keel::usize count,
                 keel::FunctionRef<Value(keel::usize idx)> fn);

/// Populate multi-output `size()`-style dimension scalars (`outs[i] = dims[i]` or `1`).
void fillDimsOutputs(keel::ArrayRef<keel::usize> dims, keel::usize nargout,
                     keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

template <class Idx>
    requires(keel::IsIntegral<keel::RemoveCvRef<Idx>> && !keel::IsSame<keel::RemoveCvRef<Idx>, bool>
             && !keel::IsSame<keel::RemoveCvRef<Idx>, keel::usize>
             && (sizeof(Idx) == 4 || sizeof(Idx) == 8))
[[nodiscard]] inline Value fromIndices0Based(const Dims &d, keel::ArrayRef<Idx> idx, keel::Allocator *mr = nullptr)
{
    const keel::usize n = d.numel();
    if (n == 0u) return Value::forDims(d, ValueType::DOUBLE, mr);
    Value out = Value::forDimsUninit(d, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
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
