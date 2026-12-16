#include "value_internal.hpp"
#include <numkit/value/coercions.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/sparse_ops.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/math.h>

namespace numkit {

namespace {

template <typename Fn>
bool scanRealRaw(const Value &src, Fn &&fn)
{
    const keel::usize n = src.numel();
    switch (src.type()) {
    case ValueType::DOUBLE:  return fn(src.data<keel::f64>(), n);
    case ValueType::SINGLE:  return fn(src.data<keel::f32>(), n);
    case ValueType::LOGICAL: return fn(src.logicalSpan().data(), n);
    case ValueType::CHAR:    return fn(reinterpret_cast<const keel::u8 *>(src.data<char>()), n);
    case ValueType::INT8:    return fn(src.data<keel::i8>(), n);
    case ValueType::INT16:   return fn(src.data<keel::i16>(), n);
    case ValueType::INT32:   return fn(src.data<keel::i32>(), n);
    case ValueType::INT64:   return fn(src.data<keel::i64>(), n);
    case ValueType::UINT8:   return fn(src.data<keel::u8>(), n);
    case ValueType::UINT16:  return fn(src.data<keel::u16>(), n);
    case ValueType::UINT32:  return fn(src.data<keel::u32>(), n);
    case ValueType::UINT64:  return fn(src.data<keel::u64>(), n);
    default:                 return false;
    }
}

template <typename T>
inline bool exactNonnegU64(T v, keel::u64 &out) noexcept
{
    if constexpr (keel::IsFloatingPoint<T>) {
        if (!keel::is_finite(v) || !(v >= T{0}) || keel::floor(v) != v) return false;
        const keel::f64 d = keel::as<keel::f64>(v);
        if (d >= 18446744073709551616.0) return false;
        out = keel::as<keel::u64>(d);
        return true;
    } else if constexpr (keel::IsUnsigned<T>) {
        out = keel::as<keel::u64>(v);
        return true;
    } else {
        if (v < T{0}) return false;
        out = keel::as<keel::u64>(v);
        return true;
    }
}

} // namespace

namespace coerce {

bool tryCopyIndices1BasedTo0Based(const Value &v,
                                  keel::MutArrayRef<keel::usize> dst,
                                  keel::usize max1Based)
{
    const keel::usize n = v.numel();
    if (dst.size() < n) return false;
    const keel::u64 lim = keel::as<keel::u64>(max1Based);
    return scanRealRaw(v, [&](const auto *s, keel::usize len) -> bool {
        for (keel::usize i = 0u; i < len; ++i) {
            keel::u64 uv = 0ULL;
            if (!exactNonnegU64(s[i], uv) || uv < 1ULL || uv > lim) return false;
            dst[i] = keel::as<keel::usize>(uv - 1ULL);
        }
        return true;
    });
}

bool tryCopyIndices0Based(const Value &v,
                          keel::MutArrayRef<keel::usize> dst,
                          keel::usize maxExclusive)
{
    const keel::usize n = v.numel();
    if (dst.size() < n) return false;
    const keel::u64 lim = keel::as<keel::u64>(maxExclusive);
    return scanRealRaw(v, [&](const auto *s, keel::usize len) -> bool {
        for (keel::usize i = 0u; i < len; ++i) {
            keel::u64 uv = 0ULL;
            if (!exactNonnegU64(s[i], uv) || uv >= lim) return false;
            dst[i] = keel::as<keel::usize>(uv);
        }
        return true;
    });
}

bool tryCopyBits01(const Value &v, keel::MutArrayRef<keel::u8> dst)
{
    const keel::usize n = v.numel();
    if (dst.size() < n) return false;
    return scanRealRaw(v, [&](const auto *s, keel::usize len) -> bool {
        using ElemT = keel::RemoveCvRef<decltype(s[0])>;
        for (keel::usize i = 0u; i < len; ++i) {
            const ElemT x = s[i];
            if (x != ElemT{0} && x != ElemT{1}) return false;
            dst[i] = (x != ElemT{0}) ? keel::u8{1} : keel::u8{0};
        }
        return true;
    });
}

bool tryCopyPositiveU64(const Value &v, keel::MutArrayRef<keel::u64> dst)
{
    const keel::usize n = v.numel();
    if (dst.size() < n) return false;
    return scanRealRaw(v, [&](const auto *s, keel::usize len) -> bool {
        for (keel::usize i = 0u; i < len; ++i) {
            keel::u64 uv = 0ULL;
            if (!exactNonnegU64(s[i], uv) || uv == 0ULL) return false;
            dst[i] = uv;
        }
        return true;
    });
}

keel::ArrayRef<keel::f32> viewSingle(const Value &v, keel::ArenaTemp &scratch)
{
    const keel::usize n = v.numel();
    if (n == 0u) return {};
    if (v.type() == ValueType::SINGLE)
        return keel::ArrayRef<keel::f32>(v.data<keel::f32>(), n);
    auto buf = scratch.alloc_slice<keel::f32>(n);
    copyAsSingle(v, buf);
    return buf.as_ref();
}

keel::ArrayRef<keel::u8> viewLogicalBytes(const Value &v, keel::ArenaTemp &scratch)
{
    const keel::usize n = v.numel();
    if (n == 0u) return {};
    if (v.type() == ValueType::LOGICAL) {
        const keel::u8 *s = v.logicalSpan().data();
        bool binary = true;
        for (keel::usize i = 0u; i < n; ++i) {
            if (s[i] > 1u) {
                binary = false;
                break;
            }
        }
        if (binary) return keel::ArrayRef<keel::u8>(s, n);
    }
    auto buf = scratch.alloc_slice<keel::u8>(n);
    copyAsLogicalBytes(v, buf);
    return buf.as_ref();
}

keel::ArrayRef<keel::i32> viewInt32(const Value &v, keel::ArenaTemp &scratch)
{
    const keel::usize n = v.numel();
    if (n == 0u) return {};
    if (v.type() == ValueType::INT32)
        return keel::ArrayRef<keel::i32>(v.data<keel::i32>(), n);
    auto buf = scratch.alloc_slice<keel::i32>(n);
    copyAsInt32(v, buf);
    return buf.as_ref();
}

keel::Array<keel::f64> toDoubleArray(const Value &v, keel::Allocator *alloc)
{
    auto out = keel::Array<keel::f64>::uninit(v.numel(), alloc);
    copyAsDouble(v, out.as_mut_ref());
    return out;
}

keel::Array<keel::f32> toSingleArray(const Value &v, keel::Allocator *alloc)
{
    auto out = keel::Array<keel::f32>::uninit(v.numel(), alloc);
    copyAsSingle(v, out.as_mut_ref());
    return out;
}

keel::Array<keel::c64> toComplexArray(const Value &v, keel::Allocator *alloc)
{
    auto out = keel::Array<keel::c64>::uninit(v.numel(), alloc);
    copyAsComplex(v, out.as_mut_ref());
    return out;
}

keel::Array<keel::u8> toLogicalArray(const Value &v, keel::Allocator *alloc)
{
    auto out = keel::Array<keel::u8>::uninit(v.numel(), alloc);
    copyAsLogicalBytes(v, out.as_mut_ref());
    return out;
}

keel::Array<keel::i32> toInt32Array(const Value &v, keel::Allocator *alloc)
{
    auto out = keel::Array<keel::i32>::uninit(v.numel(), alloc);
    copyAsInt32(v, out.as_mut_ref());
    return out;
}

} // namespace coerce

Value createEye(keel::usize rows, keel::usize cols, ValueType t, keel::Allocator *alloc)
{
    const keel::usize k = keel::min(rows, cols);
    if (k == 0u) return Value::matrix(rows, cols, t, alloc);
    if (rows == 1u && cols == 1u) {
        if (t == ValueType::DOUBLE) return Value::scalar(1.0, alloc);
        if (t == ValueType::LOGICAL) return Value::logicalScalar(true, alloc);
    }
    Value out = Value::matrix(rows, cols, t, alloc);
    auto fillOne = [&]<class Dst>(Dst *od, Dst one) {
        for (keel::usize i = 0u; i < k; ++i)
            od[i + i * rows] = one;
    };
    switch (t) {
    case ValueType::DOUBLE:         fillOne(out.dataMut<keel::f64>(), 1.0); break;
    case ValueType::SINGLE:         fillOne(out.dataMut<keel::f32>(), 1.0f); break;
    case ValueType::COMPLEX:        fillOne(out.dataMut<keel::c64>(), keel::c64(1.0, 0.0)); break;
    case ValueType::COMPLEX_SINGLE: fillOne(out.dataMut<keel::c32>(), keel::c32(1.0f, 0.0f)); break;
    case ValueType::LOGICAL:        fillOne(out.logicalSpanMut().data(), keel::u8{1}); break;
    case ValueType::INT8:           fillOne(out.dataMut<keel::i8>(), keel::i8{1}); break;
    case ValueType::INT16:          fillOne(out.dataMut<keel::i16>(), keel::i16{1}); break;
    case ValueType::INT32:          fillOne(out.dataMut<keel::i32>(), keel::i32{1}); break;
    case ValueType::INT64:          fillOne(out.dataMut<keel::i64>(), keel::i64{1}); break;
    case ValueType::UINT8:          fillOne(out.dataMut<keel::u8>(), keel::u8{1}); break;
    case ValueType::UINT16:         fillOne(out.dataMut<keel::u16>(), keel::u16{1}); break;
    case ValueType::UINT32:         fillOne(out.dataMut<keel::u32>(), keel::u32{1}); break;
    case ValueType::UINT64:         fillOne(out.dataMut<keel::u64>(), keel::u64{1}); break;
    default:
        throw numkit::Error("createEye: unsupported element type");
    }
    return out;
}

Value diagCol(const Value &v, keel::Allocator *alloc)
{
    const Dims &d = v.dims();
    if (d.ndim() > 2)
        throw numkit::Error("diagCol: input must be 2-D");
    const ValueType vt = v.type();
    const keel::usize es = elementSize(vt);
    if (es == 0u)
        throw numkit::Error("diagCol: unsupported element type");
    const keel::usize m = d.rows();
    const keel::usize n = d.cols();
    const keel::usize k = keel::min(m, n);
    if (m == 0u && n == 0u) return Value::like(v, alloc);
    if (k == 0u) return Value::matrix(0u, 1u, vt, alloc);
    if (k == 1u) {
        if (vt == ValueType::DOUBLE) return Value::scalar(v.data<keel::f64>()[0], alloc);
        if (vt == ValueType::LOGICAL) return Value::logicalScalar(v.logicalSpan().data()[0] != 0u, alloc);
    }
    Value out = Value::matrixUninit(k, 1u, vt, alloc);
    const auto *src = static_cast<const keel::u8 *>(v.rawData());
    auto *dst = static_cast<keel::u8 *>(out.rawDataMut());
    for (keel::usize i = 0u; i < k; ++i)
        keel::mem_copy(dst + i * es, src + (i + i * m) * es, es);
    return out;
}

Value sliceCols(const Value &v, keel::usize firstCol, keel::usize numCols, keel::Allocator *alloc)
{
    const Dims &d = v.dims();
    if (d.ndim() > 2)
        throw numkit::Error("sliceCols: input must be 2-D");
    const ValueType vt = v.type();
    const keel::usize es = elementSize(vt);
    if (es == 0u)
        throw numkit::Error("sliceCols: unsupported element type");
    const keel::usize m = d.rows();
    const keel::usize n = d.cols();
    if (firstCol > n || numCols > n - firstCol)
        throw numkit::Error("sliceCols: column range out of bounds");
    if (m == 0u || numCols == 0u) return Value::matrix(m, numCols, vt, alloc);
    if (m == 1u && numCols == 1u) {
        if (vt == ValueType::DOUBLE) return Value::scalar(v.data<keel::f64>()[firstCol], alloc);
        if (vt == ValueType::LOGICAL) return Value::logicalScalar(v.logicalSpan().data()[firstCol] != 0u, alloc);
    }
    Value out = Value::matrixUninit(m, numCols, vt, alloc);
    const auto *src = static_cast<const keel::u8 *>(v.rawData());
    keel::mem_copy(out.rawDataMut(), src + firstCol * m * es, m * numCols * es);
    return out;
}

Value sliceBlock(const Value &v, keel::usize rows, keel::usize cols, keel::Allocator *alloc)
{
    const Dims &d = v.dims();
    if (d.ndim() > 2)
        throw numkit::Error("sliceBlock: input must be 2-D");
    const ValueType vt = v.type();
    const keel::usize es = elementSize(vt);
    if (es == 0u)
        throw numkit::Error("sliceBlock: unsupported element type");
    const keel::usize m = d.rows();
    const keel::usize n = d.cols();
    if (rows > m || cols > n)
        throw numkit::Error("sliceBlock: block size out of bounds");
    if (rows == m && cols == n) return v;
    if (rows == m) return sliceCols(v, 0u, cols, alloc);
    if (rows == 0u || cols == 0u) return Value::matrix(rows, cols, vt, alloc);
    if (rows == 1u && cols == 1u) {
        if (vt == ValueType::DOUBLE) return Value::scalar(v.data<keel::f64>()[0], alloc);
        if (vt == ValueType::LOGICAL) return Value::logicalScalar(v.logicalSpan().data()[0] != 0u, alloc);
    }
    Value out = Value::matrixUninit(rows, cols, vt, alloc);
    const auto *src = static_cast<const keel::u8 *>(v.rawData());
    auto *dst = static_cast<keel::u8 *>(out.rawDataMut());
    for (keel::usize c = 0u; c < cols; ++c)
        keel::mem_copy(dst + c * rows * es, src + c * m * es, rows * es);
    return out;
}

namespace coerce {

Value convertSaturateRound(const Value &src, ValueType targetType, keel::Allocator *alloc)
{
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    return fromBuffer(src.dims(), viewDouble(src, scratch), targetType, alloc);
}

} // namespace coerce

Value fromPerm0(keel::ArrayRef<keel::usize> perm, bool asMatrix,
                bool singleMatrix, keel::Allocator *alloc)
{
    if (!asMatrix)
        return fromIndices0Based(perm, /*asRow=*/true, alloc);
    const keel::usize n = perm.size();
    const ValueType vt = singleMatrix ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0u) return Value::matrix(0u, 0u, vt, alloc);
    if (n == 1u && perm[0] == 0u) {
        return createEye(1u, 1u, vt, alloc);
    }
    Value P = Value::matrix(n, n, vt, alloc);
    if (singleMatrix) {
        keel::f32 *pd = P.dataMut<keel::f32>();
        for (keel::usize k = 0u; k < n; ++k) {
            if (perm[k] < n) pd[perm[k] + k * n] = 1.0f;
        }
    } else {
        keel::f64 *pd = P.dataMut<keel::f64>();
        for (keel::usize k = 0u; k < n; ++k) {
            if (perm[k] < n) pd[perm[k] + k * n] = 1.0;
        }
    }
    return P;
}

Value permMatrixToRowVec1(const Value &v, keel::Allocator *alloc)
{
    const Dims &d = v.dims();
    if (d.ndim() > 2 || d.rows() != d.cols())
        throw numkit::Error("permMatrixToRowVec1: input must be a square 2-D matrix");
    const keel::usize n = d.rows();
    if (n == 0u) return Value::matrix(1u, 0u, ValueType::DOUBLE, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::ArrayRef<keel::f64> pv = coerce::viewDouble(v, scratch);
    Value p = Value::matrix(1u, n, ValueType::DOUBLE, alloc);
    keel::f64 *out = p.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < n; ++i) {
        keel::usize col = 0u;
        keel::f64 best = -1.0;
        for (keel::usize j = 0u; j < n; ++j) {
            const keel::f64 val = pv[j * n + i];
            if (val > best) { best = val; col = j; }
        }
        out[i] = keel::as<keel::f64>(col + 1u);
    }
    return p;
}

void fillOutputs(keel::MutArrayRef<Value> outs, keel::usize count,
                 keel::FunctionRef<Value(keel::usize idx)> fn)
{
    const keel::usize n = keel::min(outs.size(), count);
    for (keel::usize i = 0u; i < n; ++i)
        outs[i] = fn(i);
}

Value indexRows(const Value &v, const keel::usize *rowIds, keel::usize rowCount, keel::Allocator *alloc)
{
    const keel::usize cols = v.dims().cols();
    if (cols == 0u) return Value::matrix(rowCount, 0u, v.type(), alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    auto allCols = scratch.alloc_slice<keel::usize>(cols);
    for (keel::usize c = 0u; c < cols; ++c) allCols[c] = c;
    return indexGet2D(v, rowIds, rowCount, allCols.data(), cols, alloc);
}

Value indexCols(const Value &v, const keel::usize *colIds, keel::usize colCount, keel::Allocator *alloc)
{
    const keel::usize rows = v.dims().rows();
    if (rows == 0u) return Value::matrix(0u, colCount, v.type(), alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    auto allRows = scratch.alloc_slice<keel::usize>(rows);
    for (keel::usize r = 0u; r < rows; ++r) allRows[r] = r;
    return indexGet2D(v, allRows.data(), rows, colIds, colCount, alloc);
}

void fillDimsOutputs(keel::ArrayRef<keel::usize> dims, keel::usize nargout,
                     keel::MutArrayRef<Value> outs, keel::Allocator *alloc)
{
    const keel::usize k = keel::min(nargout, outs.size());
    for (keel::usize i = 0u; i < k; ++i) {
        const keel::usize d = (i < dims.size()) ? dims[i] : 1u;
        outs[i] = Value::scalar(keel::as<keel::f64>(d), alloc);
    }
}

template <class Src>
static void copyCastDouble(const Src *s, keel::f64 *dst, keel::usize n) noexcept
{
    for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<keel::f64>(s[i]);
}

namespace coerce {

void copyAsDouble(const Value &v, keel::f64 *dst)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    if (v.isSparse()) {
        sparseCopyAsDouble(v, dst);
        return;
    }
    switch (v.type()) {
    case ValueType::DOUBLE:  keel::copy_n(v.data<keel::f64>(), n, dst); return;
    case ValueType::SINGLE:  copyCastDouble(v.data<keel::f32>(), dst, n); return;
    case ValueType::INT8:    copyCastDouble(v.data<keel::i8>(), dst, n); return;
    case ValueType::INT16:   copyCastDouble(v.data<keel::i16>(), dst, n); return;
    case ValueType::INT32:   copyCastDouble(v.data<keel::i32>(), dst, n); return;
    case ValueType::INT64:   copyCastDouble(v.data<keel::i64>(), dst, n); return;
    case ValueType::UINT8:   copyCastDouble(v.data<keel::u8>(), dst, n); return;
    case ValueType::UINT16:  copyCastDouble(v.data<keel::u16>(), dst, n); return;
    case ValueType::UINT32:  copyCastDouble(v.data<keel::u32>(), dst, n); return;
    case ValueType::UINT64:  copyCastDouble(v.data<keel::u64>(), dst, n); return;
    case ValueType::LOGICAL: {
        const keel::u8 *s = v.logicalSpan().data();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = (s[i] != 0u) ? 1.0 : 0.0;
        return;
    }
    case ValueType::CHAR: {
        const keel::ArrayRef<char> s = v.span<char>();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<keel::f64>(keel::as<keel::u8>(s[i]));
        return;
    }
    case ValueType::COMPLEX: {
        const keel::c64 *s = v.data<keel::c64>();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = s[i].real();
        return;
    }
    case ValueType::COMPLEX_SINGLE: {
        const keel::c32 *s = v.data<keel::c32>();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<keel::f64>(s[i].real());
        return;
    }
    default:
        for (keel::usize i = 0u; i < n; ++i) dst[i] = elemAsDouble(v, i);
        return;
    }
}

template <class C, class RealT>
static void copyAsComplexTyped(const Value &v, C *dst)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    if (v.isSparse()) {
        if constexpr (keel::IsSame<C, keel::c64>) {
            sparseCopyAsComplex(v, dst);
        } else {
            auto scratch = keel::get_scratch();
            auto tmp = scratch.alloc_slice<keel::c64>(n);
            sparseCopyAsComplex(v, tmp.data());
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = C(keel::as<RealT>(tmp[i].real()), keel::as<RealT>(tmp[i].imag()));
        }
        return;
    }
    if (v.type() == ValueType::COMPLEX) {
        if constexpr (keel::IsSame<C, keel::c64>) {
            keel::copy_n(v.data<keel::c64>(), n, dst);
        } else {
            const keel::c64 *s = v.data<keel::c64>();
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = C(keel::as<RealT>(s[i].real()), keel::as<RealT>(s[i].imag()));
        }
        return;
    }
    if (v.type() == ValueType::COMPLEX_SINGLE) {
        if constexpr (keel::IsSame<C, keel::c32>) {
            keel::copy_n(v.data<keel::c32>(), n, dst);
        } else {
            const keel::c32 *s = v.data<keel::c32>();
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = C(keel::as<RealT>(s[i].real()), keel::as<RealT>(s[i].imag()));
        }
        return;
    }
    if (v.type() == ValueType::DOUBLE) {
        const keel::f64 *s = v.data<keel::f64>();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = C(keel::as<RealT>(s[i]), RealT{0});
        return;
    }
    if (v.type() == ValueType::SINGLE) {
        const keel::f32 *s = v.data<keel::f32>();
        for (keel::usize i = 0u; i < n; ++i) dst[i] = C(keel::as<RealT>(s[i]), RealT{0});
        return;
    }
    auto scratch = keel::get_scratch();
    const auto dv = viewDouble(v, scratch);
    for (keel::usize i = 0u; i < n; ++i) dst[i] = C(keel::as<RealT>(dv[i]), RealT{0});
}

void copyAsComplex(const Value &v, keel::c64 *dst)
{
    copyAsComplexTyped<keel::c64, keel::f64>(v, dst);
}
void copyAsComplexSingle(const Value &v, keel::c32 *dst)
{
    copyAsComplexTyped<keel::c32, keel::f32>(v, dst);
}

void copyAsSingle(const Value &v, keel::MutArrayRef<keel::f32> dst)
{
    const keel::usize n = keel::min(v.numel(), dst.size());
    if (n == 0u) return;
    keel::f32 *od = dst.data();
    if (v.type() == ValueType::SINGLE && !v.isSparse()) {
        keel::copy_n(v.data<keel::f32>(), n, od);
        return;
    }
    auto scratch = keel::get_scratch();
    const auto dv = viewDouble(v, scratch);
    for (keel::usize i = 0u; i < n; ++i) od[i] = keel::as<keel::f32>(dv[i]);
}

void copyAsLogicalBytes(const Value &v, keel::MutArrayRef<keel::u8> dst)
{
    const keel::usize n = keel::min(v.numel(), dst.size());
    if (n == 0u) return;
    keel::u8 *od = dst.data();
    if (v.isSparse()) {
        sparseCopyAsLogicalBytes(v, od, n);
        return;
    }
    if (v.type() == ValueType::LOGICAL) {
        const keel::u8 *s = v.logicalSpan().data();
        for (keel::usize i = 0u; i < n; ++i) od[i] = (s[i] != 0u) ? 1u : 0u;
        return;
    }
    if (v.type() == ValueType::UINT8) {
        const keel::u8 *s = v.data<keel::u8>();
        for (keel::usize i = 0u; i < n; ++i) od[i] = (s[i] != 0u) ? 1u : 0u;
        return;
    }
    auto scratch = keel::get_scratch();
    const auto dv = viewDouble(v, scratch);
    for (keel::usize i = 0u; i < n; ++i) od[i] = (dv[i] != 0.0) ? 1u : 0u;
}

void copyAsInt32(const Value &v, keel::MutArrayRef<keel::i32> dst)
{
    const keel::usize n = keel::min(v.numel(), dst.size());
    if (n == 0u) return;
    keel::i32 *od = dst.data();
    if (v.type() == ValueType::INT32 && !v.isSparse()) {
        keel::copy_n(v.data<keel::i32>(), n, od);
        return;
    }
    auto scratch = keel::get_scratch();
    const auto dv = viewDouble(v, scratch);
    for (keel::usize i = 0u; i < n; ++i) od[i] = keel::as<keel::i32>(dv[i]);
}

keel::ArrayRef<keel::f64> viewDouble(const Value &v, keel::ArenaTemp &scratch)
{
    const keel::usize n = v.numel();
    if (n == 0u) return {};
    if (v.type() == ValueType::DOUBLE && !v.isSparse())
        return keel::ArrayRef<keel::f64>(v.data<keel::f64>(), n);
    auto buf = scratch.alloc_slice<keel::f64>(n);
    copyAsDouble(v, buf.data());
    return buf.as_ref();
}

keel::ArrayRef<keel::c64> viewComplex(const Value &v, keel::ArenaTemp &scratch)
{
    const keel::usize n = v.numel();
    if (n == 0u) return {};
    if (v.type() == ValueType::COMPLEX && !v.isSparse())
        return keel::ArrayRef<keel::c64>(v.data<keel::c64>(), n);
    auto buf = scratch.alloc_slice<keel::c64>(n);
    copyAsComplex(v, buf.data());
    return buf.as_ref();
}

keel::ArrayRef<keel::c32> viewComplexSingle(const Value &v, keel::ArenaTemp &scratch)
{
    const keel::usize n = v.numel();
    if (n == 0u) return {};
    if (v.type() == ValueType::COMPLEX_SINGLE && !v.isSparse())
        return keel::ArrayRef<keel::c32>(v.data<keel::c32>(), n);
    auto buf = scratch.alloc_slice<keel::c32>(n);
    copyAsComplexSingle(v, buf.data());
    return buf.as_ref();
}

} // namespace coerce

} // namespace numkit
