#include <numkit/value/value.hpp>

#include <keel/math.h>

namespace numkit {

namespace {

template <typename Fn>
bool scanRealRaw(const Value &src, Fn &&fn)
{
    const keel::usize n = src.numel();
    switch (src.type()) {
    case ValueType::DOUBLE:  return fn(src.doubleData(), n);
    case ValueType::SINGLE:  return fn(src.singleData(), n);
    case ValueType::LOGICAL: return fn(src.logicalData(), n);
    case ValueType::CHAR:    return fn(reinterpret_cast<const keel::u8 *>(src.charData()), n);
    case ValueType::INT8:    return fn(src.int8Data(), n);
    case ValueType::INT16:   return fn(src.int16Data(), n);
    case ValueType::INT32:   return fn(src.int32Data(), n);
    case ValueType::INT64:   return fn(src.int64Data(), n);
    case ValueType::UINT8:   return fn(src.uint8Data(), n);
    case ValueType::UINT16:  return fn(src.uint16Data(), n);
    case ValueType::UINT32:  return fn(src.uint32Data(), n);
    case ValueType::UINT64:  return fn(src.uint64Data(), n);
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

bool Value::tryCopyIndices1BasedTo0Based(keel::MutArrayRef<keel::usize> dst,
                                        keel::usize max1Based) const
{
    const keel::usize n = numel();
    if (dst.size() < n) return false;
    const keel::u64 lim = keel::as<keel::u64>(max1Based);
    return scanRealRaw(*this, [&](const auto *s, keel::usize len) -> bool {
        for (keel::usize i = 0u; i < len; ++i) {
            keel::u64 uv = 0ULL;
            if (!exactNonnegU64(s[i], uv) || uv < 1ULL || uv > lim) return false;
            dst[i] = keel::as<keel::usize>(uv - 1ULL);
        }
        return true;
    });
}

bool Value::tryCopyIndices0Based(keel::MutArrayRef<keel::usize> dst,
                                 keel::usize maxExclusive) const
{
    const keel::usize n = numel();
    if (dst.size() < n) return false;
    const keel::u64 lim = keel::as<keel::u64>(maxExclusive);
    return scanRealRaw(*this, [&](const auto *s, keel::usize len) -> bool {
        for (keel::usize i = 0u; i < len; ++i) {
            keel::u64 uv = 0ULL;
            if (!exactNonnegU64(s[i], uv) || uv >= lim) return false;
            dst[i] = keel::as<keel::usize>(uv);
        }
        return true;
    });
}

bool Value::tryCopyBits01(keel::MutArrayRef<keel::u8> dst) const
{
    const keel::usize n = numel();
    if (dst.size() < n) return false;
    return scanRealRaw(*this, [&](const auto *s, keel::usize len) -> bool {
        using ElemT = keel::RemoveCvRef<decltype(s[0])>;
        for (keel::usize i = 0u; i < len; ++i) {
            const ElemT v = s[i];
            if (v != ElemT{0} && v != ElemT{1}) return false;
            dst[i] = (v != ElemT{0}) ? keel::u8{1} : keel::u8{0};
        }
        return true;
    });
}

bool Value::tryCopyPositiveU64(keel::MutArrayRef<keel::u64> dst) const
{
    const keel::usize n = numel();
    if (dst.size() < n) return false;
    return scanRealRaw(*this, [&](const auto *s, keel::usize len) -> bool {
        for (keel::usize i = 0u; i < len; ++i) {
            keel::u64 uv = 0ULL;
            if (!exactNonnegU64(s[i], uv) || uv == 0ULL) return false;
            dst[i] = uv;
        }
        return true;
    });
}

keel::ArrayRef<keel::f32> Value::viewSingle(keel::ArenaTemp &scratch) const
{
    const keel::usize n = numel();
    if (n == 0u) return {};
    if (type() == ValueType::SINGLE)
        return keel::ArrayRef<keel::f32>(singleData(), n);
    auto buf = scratch.alloc_slice<keel::f32>(n);
    copyAsSingle(buf);
    return buf.as_ref();
}

keel::ArrayRef<keel::u8> Value::viewLogicalBytes(keel::ArenaTemp &scratch) const
{
    const keel::usize n = numel();
    if (n == 0u) return {};
    if (type() == ValueType::LOGICAL) {
        const keel::u8 *s = logicalData();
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
    copyAsLogicalBytes(buf);
    return buf.as_ref();
}

keel::ArrayRef<keel::i32> Value::viewInt32(keel::ArenaTemp &scratch) const
{
    const keel::usize n = numel();
    if (n == 0u) return {};
    if (type() == ValueType::INT32)
        return keel::ArrayRef<keel::i32>(int32Data(), n);
    auto buf = scratch.alloc_slice<keel::i32>(n);
    copyAsInt32(buf);
    return buf.as_ref();
}

keel::Array<keel::f64> Value::toDoubleArray(keel::Allocator *alloc) const
{
    auto out = keel::Array<keel::f64>::uninit(numel(), alloc);
    copyAsDouble(out.as_mut_ref());
    return out;
}

keel::Array<keel::f32> Value::toSingleArray(keel::Allocator *alloc) const
{
    auto out = keel::Array<keel::f32>::uninit(numel(), alloc);
    copyAsSingle(out.as_mut_ref());
    return out;
}

keel::Array<keel::c64> Value::toComplexArray(keel::Allocator *alloc) const
{
    auto out = keel::Array<keel::c64>::uninit(numel(), alloc);
    copyAsComplex(out.as_mut_ref());
    return out;
}

keel::Array<keel::u8> Value::toLogicalArray(keel::Allocator *alloc) const
{
    auto out = keel::Array<keel::u8>::uninit(numel(), alloc);
    copyAsLogicalBytes(out.as_mut_ref());
    return out;
}

keel::Array<keel::i32> Value::toInt32Array(keel::Allocator *alloc) const
{
    auto out = keel::Array<keel::i32>::uninit(numel(), alloc);
    copyAsInt32(out.as_mut_ref());
    return out;
}

Value Value::eye(keel::usize rows, keel::usize cols, ValueType t, keel::Allocator *alloc)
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
    case ValueType::DOUBLE:  fillOne(out.doubleDataMut(), 1.0); break;
    case ValueType::SINGLE:  fillOne(out.singleDataMut(), 1.0f); break;
    case ValueType::COMPLEX: fillOne(out.complexDataMut(), keel::c64(1.0, 0.0)); break;
    case ValueType::LOGICAL: fillOne(out.logicalDataMut(), keel::u8{1}); break;
    case ValueType::INT8:    fillOne(out.int8DataMut(), keel::i8{1}); break;
    case ValueType::INT16:   fillOne(out.int16DataMut(), keel::i16{1}); break;
    case ValueType::INT32:   fillOne(out.int32DataMut(), keel::i32{1}); break;
    case ValueType::INT64:   fillOne(out.int64DataMut(), keel::i64{1}); break;
    case ValueType::UINT8:   fillOne(out.uint8DataMut(), keel::u8{1}); break;
    case ValueType::UINT16:  fillOne(out.uint16DataMut(), keel::u16{1}); break;
    case ValueType::UINT32:  fillOne(out.uint32DataMut(), keel::u32{1}); break;
    case ValueType::UINT64:  fillOne(out.uint64DataMut(), keel::u64{1}); break;
    default:
        throw numkit::Error("Value::eye: unsupported element type");
    }
    return out;
}

Value Value::diagCol(keel::Allocator *alloc) const
{
    const Dims &d = dims();
    if (d.ndim() > 2)
        throw numkit::Error("Value::diagCol: input must be 2-D");
    const ValueType vt = type();
    const keel::usize es = elementSize(vt);
    if (es == 0u)
        throw numkit::Error("Value::diagCol: unsupported element type");
    const keel::usize m = d.rows();
    const keel::usize n = d.cols();
    const keel::usize k = keel::min(m, n);
    if (m == 0u && n == 0u) return like(*this, alloc);
    if (k == 0u) {
        Value out = matrix(0u, 1u, vt, alloc);
        if (isComplex() && isSingleComplex()) out.setSingleComplex(true);
        return out;
    }
    if (k == 1u) {
        if (vt == ValueType::DOUBLE) return scalar(doubleData()[0], alloc);
        if (vt == ValueType::LOGICAL) return logicalScalar(logicalData()[0] != 0u, alloc);
    }
    Value out = matrixUninit(k, 1u, vt, alloc);
    if (isComplex() && isSingleComplex()) out.setSingleComplex(true);
    const auto *src = static_cast<const keel::u8 *>(rawData());
    auto *dst = static_cast<keel::u8 *>(out.rawDataMut());
    for (keel::usize i = 0u; i < k; ++i)
        keel::mem_copy(dst + i * es, src + (i + i * m) * es, es);
    return out;
}

Value Value::sliceCols(keel::usize firstCol, keel::usize numCols, keel::Allocator *alloc) const
{
    const Dims &d = dims();
    if (d.ndim() > 2)
        throw numkit::Error("Value::sliceCols: input must be 2-D");
    const ValueType vt = type();
    const keel::usize es = elementSize(vt);
    if (es == 0u)
        throw numkit::Error("Value::sliceCols: unsupported element type");
    const keel::usize m = d.rows();
    const keel::usize n = d.cols();
    if (firstCol > n || numCols > n - firstCol)
        throw numkit::Error("Value::sliceCols: column range out of bounds");
    if (m == 0u || numCols == 0u) {
        Value out = matrix(m, numCols, vt, alloc);
        if (isComplex() && isSingleComplex()) out.setSingleComplex(true);
        return out;
    }
    if (m == 1u && numCols == 1u) {
        if (vt == ValueType::DOUBLE) return scalar(doubleData()[firstCol], alloc);
        if (vt == ValueType::LOGICAL) return logicalScalar(logicalData()[firstCol] != 0u, alloc);
    }
    Value out = matrixUninit(m, numCols, vt, alloc);
    if (isComplex() && isSingleComplex()) out.setSingleComplex(true);
    const auto *src = static_cast<const keel::u8 *>(rawData());
    keel::mem_copy(out.rawDataMut(), src + firstCol * m * es, m * numCols * es);
    return out;
}

Value Value::sliceBlock(keel::usize rows, keel::usize cols, keel::Allocator *alloc) const
{
    const Dims &d = dims();
    if (d.ndim() > 2)
        throw numkit::Error("Value::sliceBlock: input must be 2-D");
    const ValueType vt = type();
    const keel::usize es = elementSize(vt);
    if (es == 0u)
        throw numkit::Error("Value::sliceBlock: unsupported element type");
    const keel::usize m = d.rows();
    const keel::usize n = d.cols();
    if (rows > m || cols > n)
        throw numkit::Error("Value::sliceBlock: block size out of bounds");
    if (rows == m && cols == n) return *this;
    if (rows == m) return sliceCols(0u, cols, alloc);
    if (rows == 0u || cols == 0u) {
        Value out = matrix(rows, cols, vt, alloc);
        if (isComplex() && isSingleComplex()) out.setSingleComplex(true);
        return out;
    }
    if (rows == 1u && cols == 1u) {
        if (vt == ValueType::DOUBLE) return scalar(doubleData()[0], alloc);
        if (vt == ValueType::LOGICAL) return logicalScalar(logicalData()[0] != 0u, alloc);
    }
    Value out = matrixUninit(rows, cols, vt, alloc);
    if (isComplex() && isSingleComplex()) out.setSingleComplex(true);
    const auto *src = static_cast<const keel::u8 *>(rawData());
    auto *dst = static_cast<keel::u8 *>(out.rawDataMut());
    for (keel::usize c = 0u; c < cols; ++c)
        keel::mem_copy(dst + c * rows * es, src + c * m * es, rows * es);
    return out;
}

Value Value::convertSaturateRound(const Value &src, ValueType targetType, keel::Allocator *alloc)
{
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    return fromBuffer(src.dims(), src.viewDouble(scratch), targetType, alloc);
}

Value Value::fromPerm0(keel::ArrayRef<keel::usize> perm, bool asMatrix,
                       bool singleMatrix, keel::Allocator *alloc)
{
    if (!asMatrix)
        return fromIndices0Based(perm, /*asRow=*/true, alloc);
    const keel::usize n = perm.size();
    const ValueType vt = singleMatrix ? ValueType::SINGLE : ValueType::DOUBLE;
    if (n == 0u) return matrix(0u, 0u, vt, alloc);
    if (n == 1u && perm[0] == 0u) {
        return eye(1u, 1u, vt, alloc);
    }
    Value P = matrix(n, n, vt, alloc);
    if (singleMatrix) {
        keel::f32 *pd = P.singleDataMut();
        for (keel::usize k = 0u; k < n; ++k) {
            if (perm[k] < n) pd[perm[k] + k * n] = 1.0f;
        }
    } else {
        keel::f64 *pd = P.doubleDataMut();
        for (keel::usize k = 0u; k < n; ++k) {
            if (perm[k] < n) pd[perm[k] + k * n] = 1.0;
        }
    }
    return P;
}

Value Value::permMatrixToRowVec1(keel::Allocator *alloc) const
{
    const Dims &d = dims();
    if (d.ndim() > 2 || d.rows() != d.cols())
        throw numkit::Error("Value::permMatrixToRowVec1: input must be a square 2-D matrix");
    const keel::usize n = d.rows();
    if (n == 0u) return matrix(1u, 0u, ValueType::DOUBLE, alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::ArrayRef<keel::f64> pv = viewDouble(scratch);
    Value p = matrix(1u, n, ValueType::DOUBLE, alloc);
    keel::f64 *out = p.doubleDataMut();
    for (keel::usize i = 0u; i < n; ++i) {
        keel::usize col = 0u;
        keel::f64 best = -1.0;
        for (keel::usize j = 0u; j < n; ++j) {
            const keel::f64 v = pv[j * n + i];
            if (v > best) { best = v; col = j; }
        }
        out[i] = keel::as<keel::f64>(col + 1u);
    }
    return p;
}

Value Value::unwrapSingletonCells() const
{
    Value u = *this;
    while (u.isCell() && u.numel() == 1u) {
        Value inner = u.cellAt(0u);
        u = keel::move(inner);
    }
    return u;
}

Value Value::cellFromGrid(keel::usize rows, keel::usize cols, keel::Allocator *alloc,
                          keel::FunctionRef<Value(keel::usize r, keel::usize c)> fn)
{
    Value out = cell(rows, cols, alloc);
    for (keel::usize c = 0u; c < cols; ++c) {
        for (keel::usize r = 0u; r < rows; ++r) {
            out.cellAt(c * rows + r) = fn(r, c);
        }
    }
    return out;
}

void Value::forEachCell(keel::FunctionRef<void(keel::usize idx, const Value &elem)> fn) const
{
    if (!isCell())
        throw numkit::Error("Value::forEachCell: expected a cell array");
    const keel::usize n = numel();
    for (keel::usize i = 0u; i < n; ++i)
        fn(i, cellAt(i));
}

void Value::fillOutputs(keel::MutArrayRef<Value> outs, keel::usize count,
                        keel::FunctionRef<Value(keel::usize idx)> fn)
{
    const keel::usize n = keel::min(outs.size(), count);
    for (keel::usize i = 0u; i < n; ++i)
        outs[i] = fn(i);
}

Value Value::indexRows(const keel::usize *rowIds, keel::usize rowCount, keel::Allocator *alloc) const
{
    const keel::usize cols = dims().cols();
    if (cols == 0u) return matrix(rowCount, 0u, type(), alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    auto allCols = scratch.alloc_slice<keel::usize>(cols);
    for (keel::usize c = 0u; c < cols; ++c) allCols[c] = c;
    return indexGet2D(rowIds, rowCount, allCols.data(), cols, alloc);
}

Value Value::indexCols(const keel::usize *colIds, keel::usize colCount, keel::Allocator *alloc) const
{
    const keel::usize rows = dims().rows();
    if (rows == 0u) return matrix(0u, colCount, type(), alloc);
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    auto allRows = scratch.alloc_slice<keel::usize>(rows);
    for (keel::usize r = 0u; r < rows; ++r) allRows[r] = r;
    return indexGet2D(allRows.data(), rows, colIds, colCount, alloc);
}

void Value::fillDimsOutputs(keel::ArrayRef<keel::usize> dims, keel::usize nargout,
                            keel::MutArrayRef<Value> outs, keel::Allocator *alloc)
{
    const keel::usize k = keel::min(nargout, outs.size());
    for (keel::usize i = 0u; i < k; ++i) {
        const keel::usize d = (i < dims.size()) ? dims[i] : 1u;
        outs[i] = scalar(keel::as<keel::f64>(d), alloc);
    }
}

} // namespace numkit
