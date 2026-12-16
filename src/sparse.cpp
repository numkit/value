#include <numkit/value/sparse_ops.hpp>

#include <keel/algo.h>
#include <keel/math.h>
#include <numkit/value/coercions.hpp>
#include <numkit/value/detail/heap_object.hpp>
#include <numkit/value/error.hpp>

namespace numkit {

void destroySparseData(SparseData *sd, keel::Allocator *alloc) noexcept
{
    if (!sd)
        return;
    keel::Allocator *a = alloc ? alloc : keel::default_allocator();
    sd->~SparseData();
    a->free_bytes(sd, sizeof(SparseData), alignof(SparseData));
}

template <typename T>
SparseData *cloneActiveSparseMat(const keel::sparse::SparseMatrix<T> &m,
                                 keel::usize nzmax, bool isSingle, keel::Allocator *a)
{
    keel::sparse::SparseMatrix<T> copy(a);
    copy.rows = m.rows;
    copy.cols = m.cols;
    copy.col_ptr = m.col_ptr.clone(a);
    copy.row_idx = m.row_idx.clone(a);
    copy.values = m.values.clone(a);
    void *mem = a->try_alloc_bytes(sizeof(SparseData), alignof(SparseData));
    if (!mem)
        throwOutOfMemory(sizeof(SparseData));
    if constexpr (keel::IsSame<T, keel::u8>)
        return ::new (mem) SparseData(keel::move(copy), nzmax);
    else
        return ::new (mem) SparseData(keel::move(copy), nzmax, isSingle);
}

SparseData *cloneSparseData(const SparseData *src, keel::Allocator *alloc)
{
    if (!src)
        return nullptr;
    keel::Allocator *a = alloc ? alloc : keel::default_allocator();
    switch (src->kind()) {
    case SparseKind::Logical:
        return cloneActiveSparseMat(src->logicalMat(), src->nzmax, false, a);
    case SparseKind::Complex:
        return cloneActiveSparseMat(src->complexMat(), src->nzmax, src->isSingle, a);
    case SparseKind::Double:
        return cloneActiveSparseMat(src->doubleMat(), src->nzmax, src->isSingle, a);
    }
    return nullptr;
}

namespace {

keel::Allocator *pickAlloc(keel::Allocator *a) noexcept
{
    return a ? a : keel::default_allocator();
}

template <typename T>
HeapObject *allocSparseHeap(keel::sparse::SparseMatrix<T> mat, ValueType vt,
                            bool /*isLogical*/, bool /*isComplex*/,
                            keel::usize nzmax, keel::Allocator *alloc)
{
    keel::Allocator *a = mat.allocator() ? mat.allocator() : pickAlloc(alloc);
    HeapGuard hg(HeapObject::create(StorageKind::Sparse, vt, a));
    hg->dims = Dims(mat.rows, mat.cols);
    const keel::usize nnz = mat.nnz();
    const keel::usize cap = keel::max<keel::usize>(keel::max<keel::usize>(nzmax, nnz), keel::usize{1});
    void *mem = a->try_alloc_bytes(sizeof(SparseData), alignof(SparseData));
    if (!mem)
        throwOutOfMemory(sizeof(SparseData));
    hg->sparse().data = ::new (mem) SparseData(keel::move(mat), cap);
    return hg.release();
}

template <typename T>
T binarySearchCol(const keel::sparse::SparseMatrix<T> &m, keel::usize row, keel::usize col) noexcept
{
    if (col >= m.cols || row >= m.rows)
        return T(0);
    keel::i64 lo = m.col_ptr[col];
    keel::i64 hi = m.col_ptr[col + 1u];
    while (lo < hi) {
        keel::i64 mid = lo + (hi - lo) / 2;
        keel::usize mr = keel::as<keel::usize>(m.row_idx[keel::as<keel::usize>(mid)]);
        if (mr < row)
            lo = mid + 1;
        else if (mr > row)
            hi = mid;
        else
            return m.values[keel::as<keel::usize>(mid)];
    }
    return T(0);
}

bool c64Eq(keel::c64 a, keel::c64 b, bool nanEq) noexcept
{
    if (nanEq) {
        bool ar = keel::is_nan(a.real()), br = keel::is_nan(b.real());
        bool ai = keel::is_nan(a.imag()), bi = keel::is_nan(b.imag());
        bool rMatch = (ar && br) || (!ar && !br && a.real() == b.real());
        bool iMatch = (ai && bi) || (!ai && !bi && a.imag() == b.imag());
        return rMatch && iMatch;
    }
    return a.real() == b.real() && a.imag() == b.imag();
}

bool f64Eq(keel::f64 a, keel::f64 b, bool nanEq) noexcept
{
    if (nanEq && keel::is_nan(a) && keel::is_nan(b))
        return true;
    return a == b;
}

} // namespace

keel::usize sparseNnz(const Value &v)
{
    return sparseCountNnz(v);
}

keel::usize sparseNzmax(const Value &v)
{
    if (!v.isSparse())
        return v.numel();
    const SparseData *sd = SparseValueAccess::constData(v);
    return sd ? sd->nzmax : 0u;
}

Value toFull(const Value &v, keel::Allocator *alloc)
{
    return SparseValueAccess::toFull(v, alloc);
}

SparseData *SparseValueAccess::mutableData(Value &v)
{
    return v.isSparse() ? v.mutableHeap()->sparse().data : nullptr;
}

const SparseData *SparseValueAccess::constData(const Value &v)
{
    return v.isSparse() ? v.heap_->sparse().data : nullptr;
}

Value SparseValueAccess::makeDouble(keel::sparse::SparseMatrix<keel::f64> mat,
                                    keel::usize nzmax, keel::Allocator *alloc)
{
    Value out;
    out.heap_ = allocSparseHeap(keel::move(mat), ValueType::DOUBLE, false, false, nzmax, alloc);
    return out;
}

Value SparseValueAccess::makeComplex(keel::sparse::SparseMatrix<keel::c64> mat,
                                     keel::usize nzmax, keel::Allocator *alloc)
{
    Value out;
    out.heap_ = allocSparseHeap(keel::move(mat), ValueType::COMPLEX, false, true, nzmax, alloc);
    return out;
}

Value SparseValueAccess::makeLogical(keel::sparse::SparseMatrix<keel::u8> mat,
                                     keel::usize nzmax, keel::Allocator *alloc)
{
    Value out;
    out.heap_ = allocSparseHeap(keel::move(mat), ValueType::LOGICAL, true, false, nzmax, alloc);
    return out;
}

keel::sparse::SparseMatrix<keel::f64> SparseValueAccess::asDouble(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (v.isSparse()) {
        const SparseData *sd = constData(v);
        if (sd->isLogical())
            return keel::sparse::cast<keel::f64>(sd->logicalMat(), a);
        if (sd->isComplex())
            throw Error("Complex sparse matrix cannot be converted directly to real double.",
                        0, 0, "sparse", "", "numkit:sparse:complexToReal");
        return keel::sparse::cast<keel::f64>(sd->doubleMat(), a);
    }
    if (!v.isNumeric() && !v.isLogical() && !v.isChar())
        throw Error("Cannot convert non-numeric value to sparse double.",
                    0, 0, "sparse", "", "numkit:sparse:invalidType");
    if (v.dims().ndim() > 2)
        throw Error("Sparse arrays are strictly 2-D.",
                    0, 0, "sparse", "", "numkit:sparse:ndNotSupported");
    keel::usize m = v.dims().rows();
    keel::usize n = v.dims().cols();
    if (v.numel() == 0u)
        return keel::sparse::from_dense<keel::f64>(nullptr, m, n, m, a);
    keel::ArenaTemp scratch = keel::get_scratch(a);
    auto dv = coerce::viewDouble(v, scratch);
    return keel::sparse::from_dense<keel::f64>(dv.data(), m, n, m, a);
}

keel::sparse::SparseMatrix<keel::c64> SparseValueAccess::asComplex(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (v.isSparse()) {
        const SparseData *sd = constData(v);
        if (sd->isComplex())
            return keel::sparse::cast<keel::c64>(sd->complexMat(), a);
        if (sd->isLogical())
            return keel::sparse::cast<keel::c64>(sd->logicalMat(), a);
        return keel::sparse::cast<keel::c64>(sd->doubleMat(), a);
    }
    if (v.dims().ndim() > 2)
        throw Error("Sparse arrays are strictly 2-D.",
                    0, 0, "sparse", "", "numkit:sparse:ndNotSupported");
    keel::usize m = v.dims().rows();
    keel::usize n = v.dims().cols();
    if (v.numel() == 0u)
        return keel::sparse::from_dense<keel::c64>(nullptr, m, n, m, a);
    keel::ArenaTemp scratch = keel::get_scratch(a);
    auto cv = coerce::viewComplex(v, scratch);
    return keel::sparse::from_dense<keel::c64>(cv.data(), m, n, m, a);
}

keel::sparse::SparseMatrix<keel::u8> SparseValueAccess::asLogical(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (v.isSparse()) {
        const SparseData *sd = constData(v);
        if (sd->isLogical())
            return keel::sparse::cast<keel::u8>(sd->logicalMat(), a);
        if (sd->isComplex()) {
            keel::sparse::SparseMatrix<keel::u8> out;
            out.rows = sd->complexMat().rows;
            out.cols = sd->complexMat().cols;
            out.col_ptr = keel::Array<keel::i64>(a);
            out.col_ptr.resize(out.cols + 1u, 0);
            out.row_idx = keel::Array<keel::i64>(a);
            out.values = keel::Array<keel::u8>(a);
            for (keel::usize j = 0; j < out.cols; ++j) {
                for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p) {
                    keel::c64 z = sd->complexMat().values[keel::as<keel::usize>(p)];
                    if (z.real() != 0.0 || z.imag() != 0.0) {
                        out.row_idx.push_back(sd->complexMat().row_idx[keel::as<keel::usize>(p)]);
                        out.values.push_back(1);
                    }
                }
                out.col_ptr[j + 1u] = keel::as<keel::i64>(out.row_idx.size());
            }
            return out;
        }
        return keel::sparse::cast<keel::u8>(sd->doubleMat(), a);
    }
    if (v.dims().ndim() > 2)
        throw Error("Sparse arrays are strictly 2-D.",
                    0, 0, "sparse", "", "numkit:sparse:ndNotSupported");
    keel::usize m = v.dims().rows();
    keel::usize n = v.dims().cols();
    if (v.numel() == 0u)
        return keel::sparse::from_dense<keel::u8>(nullptr, m, n, m, a);
    keel::ArenaTemp scratch = keel::get_scratch(a);
    auto lv = coerce::viewLogicalBytes(v, scratch);
    return keel::sparse::from_dense<keel::u8>(lv.data(), m, n, m, a);
}

Value SparseValueAccess::toFull(const Value &v, keel::Allocator *alloc)
{
    if (!v.isSparse())
        return v;
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = constData(v);
    Dims d = v.dims();
    keel::usize m = d.rows();
    keel::usize n = d.cols();
    if (sd->isLogical()) {
        Value out = Value::matrix(m, n, ValueType::LOGICAL, a);
        if (m > 0u && n > 0u)
            keel::sparse::to_dense(sd->logicalMat(), out.logicalSpanMut().data(), m);
        return out;
    }
    if (sd->isComplex()) {
        Value out = Value::matrix(m, n, ValueType::COMPLEX, a);
        if (m > 0u && n > 0u)
            keel::sparse::to_dense(sd->complexMat(), out.dataMut<keel::c64>(), m);
        return coerce::narrowDoubleToSingleIf(out, sd->isSingle, a);
    }
    Value out = Value::matrix(m, n, ValueType::DOUBLE, a);
    if (m > 0u && n > 0u)
        keel::sparse::to_dense(sd->doubleMat(), out.dataMut<keel::f64>(), m);
    return coerce::narrowDoubleToSingleIf(out, sd->isSingle, a);
}

keel::f64 SparseValueAccess::elemDouble(const Value &v, keel::usize row, keel::usize col)
{
    const SparseData *sd = constData(v);
    if (!sd)
        return 0.0;
    if (sd->isLogical())
        return binarySearchCol(sd->logicalMat(), row, col) != 0 ? 1.0 : 0.0;
    if (sd->isComplex())
        return binarySearchCol(sd->complexMat(), row, col).real();
    return binarySearchCol(sd->doubleMat(), row, col);
}

keel::c64 SparseValueAccess::elemComplex(const Value &v, keel::usize row, keel::usize col)
{
    const SparseData *sd = constData(v);
    if (!sd)
        return keel::c64(0.0, 0.0);
    if (sd->isComplex())
        return binarySearchCol(sd->complexMat(), row, col);
    if (sd->isLogical())
        return keel::c64(binarySearchCol(sd->logicalMat(), row, col) != 0 ? 1.0 : 0.0, 0.0);
    return keel::c64(binarySearchCol(sd->doubleMat(), row, col), 0.0);
}

Value SparseValueAccess::buildFromTripletArrays(keel::usize outM, keel::usize outN,
                                                bool isLogical, bool isComplex,
                                                const keel::Array<keel::i64> &ri,
                                                const keel::Array<keel::i64> &ci,
                                                const keel::Array<keel::c64> &cv,
                                                keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (isLogical) {
        keel::Array<keel::u8> lv(a);
        lv.resize(cv.size(), 1);
        for (keel::usize k = 0; k < cv.size(); ++k)
            lv[k] = (cv[k].real() != 0.0 || cv[k].imag() != 0.0) ? 1 : 0;
        return makeLogical(triplets<keel::u8>(outM, outN, ri.as_ref(), ci.as_ref(), lv.as_ref(), a), 0u, a);
    }
    if (isComplex)
        return makeComplex(triplets<keel::c64>(outM, outN, ri.as_ref(), ci.as_ref(), cv.as_ref(), a), 0u, a);
    keel::Array<keel::f64> dv(a);
    dv.resize(cv.size());
    for (keel::usize k = 0; k < cv.size(); ++k)
        dv[k] = cv[k].real();
    return makeDouble(triplets<keel::f64>(outM, outN, ri.as_ref(), ci.as_ref(), dv.as_ref(), a), 0u, a);
}

void SparseValueAccess::appendSparseTriplets(const Value &v, keel::Array<keel::i64> &rows,
                                             keel::Array<keel::i64> &cols, keel::Array<keel::c64> &vals,
                                             keel::usize colOffset, keel::usize rowOffset,
                                             bool &outHasComplex)
{
    const SparseData *sd = constData(v);
    if (!sd)
        return;
    if (sd->isComplex()) {
        outHasComplex = true;
        for (keel::usize j = 0; j < sd->complexMat().cols; ++j) {
            for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p) {
                rows.push_back(keel::as<keel::i64>(rowOffset) + sd->complexMat().row_idx[keel::as<keel::usize>(p)]);
                cols.push_back(keel::as<keel::i64>(colOffset + j));
                vals.push_back(sd->complexMat().values[keel::as<keel::usize>(p)]);
            }
        }
    } else if (sd->isLogical()) {
        for (keel::usize j = 0; j < sd->logicalMat().cols; ++j) {
            for (keel::i64 p = sd->logicalMat().col_ptr[j]; p < sd->logicalMat().col_ptr[j + 1u]; ++p) {
                rows.push_back(keel::as<keel::i64>(rowOffset) + sd->logicalMat().row_idx[keel::as<keel::usize>(p)]);
                cols.push_back(keel::as<keel::i64>(colOffset + j));
                vals.push_back(keel::c64(sd->logicalMat().values[keel::as<keel::usize>(p)] ? 1.0 : 0.0, 0.0));
            }
        }
    } else {
        for (keel::usize j = 0; j < sd->doubleMat().cols; ++j) {
            for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p) {
                rows.push_back(keel::as<keel::i64>(rowOffset) + sd->doubleMat().row_idx[keel::as<keel::usize>(p)]);
                cols.push_back(keel::as<keel::i64>(colOffset + j));
                vals.push_back(keel::c64(sd->doubleMat().values[keel::as<keel::usize>(p)], 0.0));
            }
        }
    }
}

void sparseCopyAsDouble(const Value &v, keel::f64 *dst)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    keel::fill_n(dst, n, 0.0);
    const SparseData *sd = SparseValueAccess::constData(v);
    if (!sd) return;
    const keel::usize m = v.dims().rows(), cols = v.dims().cols();
    if (sd->isLogical()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->logicalMat().col_ptr[j]; p < sd->logicalMat().col_ptr[j + 1u]; ++p)
                if (sd->logicalMat().values[keel::as<keel::usize>(p)] != 0)
                    dst[j * m + keel::as<keel::usize>(sd->logicalMat().row_idx[keel::as<keel::usize>(p)])] = 1.0;
    } else if (sd->isComplex()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p)
                dst[j * m + keel::as<keel::usize>(sd->complexMat().row_idx[keel::as<keel::usize>(p)])] =
                    sd->complexMat().values[keel::as<keel::usize>(p)].real();
    } else {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p)
                dst[j * m + keel::as<keel::usize>(sd->doubleMat().row_idx[keel::as<keel::usize>(p)])] =
                    sd->doubleMat().values[keel::as<keel::usize>(p)];
    }
}

void sparseCopyAsComplex(const Value &v, keel::c64 *dst)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    keel::fill_n(dst, n, keel::c64(0.0, 0.0));
    const SparseData *sd = SparseValueAccess::constData(v);
    if (!sd) return;
    const keel::usize m = v.dims().rows(), cols = v.dims().cols();
    if (sd->isLogical()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->logicalMat().col_ptr[j]; p < sd->logicalMat().col_ptr[j + 1u]; ++p)
                if (sd->logicalMat().values[keel::as<keel::usize>(p)] != 0)
                    dst[j * m + keel::as<keel::usize>(sd->logicalMat().row_idx[keel::as<keel::usize>(p)])] = keel::c64(1.0, 0.0);
    } else if (sd->isComplex()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p)
                dst[j * m + keel::as<keel::usize>(sd->complexMat().row_idx[keel::as<keel::usize>(p)])] =
                    sd->complexMat().values[keel::as<keel::usize>(p)];
    } else {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p)
                dst[j * m + keel::as<keel::usize>(sd->doubleMat().row_idx[keel::as<keel::usize>(p)])] =
                    keel::c64(sd->doubleMat().values[keel::as<keel::usize>(p)], 0.0);
    }
}

void sparseCopyAsLogicalBytes(const Value &v, keel::u8 *dst, keel::usize maxCount)
{
    const keel::usize n = keel::min(v.numel(), maxCount);
    if (n == 0u) return;
    keel::mem_zero(dst, n);
    const SparseData *sd = SparseValueAccess::constData(v);
    if (!sd) return;
    const keel::usize m = v.dims().rows(), cols = v.dims().cols();
    if (sd->isLogical()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->logicalMat().col_ptr[j]; p < sd->logicalMat().col_ptr[j + 1u]; ++p) {
                keel::usize idx = j * m + keel::as<keel::usize>(sd->logicalMat().row_idx[keel::as<keel::usize>(p)]);
                if (idx < n && sd->logicalMat().values[keel::as<keel::usize>(p)] != 0) dst[idx] = 1u;
            }
    } else if (sd->isComplex()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p) {
                keel::usize idx = j * m + keel::as<keel::usize>(sd->complexMat().row_idx[keel::as<keel::usize>(p)]);
                keel::c64 z = sd->complexMat().values[keel::as<keel::usize>(p)];
                if (idx < n && (z.real() != 0.0 || z.imag() != 0.0)) dst[idx] = 1u;
            }
    } else {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p) {
                keel::usize idx = j * m + keel::as<keel::usize>(sd->doubleMat().row_idx[keel::as<keel::usize>(p)]);
                if (idx < n && sd->doubleMat().values[keel::as<keel::usize>(p)] != 0.0) dst[idx] = 1u;
            }
    }
}

keel::usize sparseCountNnz(const Value &v)
{
    if (!v.isSparse()) return 0u;
    const SparseData *sd = SparseValueAccess::constData(v);
    if (!sd) return 0u;
    if (sd->isLogical()) return sd->logicalMat().nnz();
    if (sd->isComplex()) return sd->complexMat().nnz();
    return sd->doubleMat().nnz();
}

Value sparseNonzeros(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    if (!sd) return Value::matrix(0u, 1u, ValueType::DOUBLE, a);
    auto makeVec = [a](ValueType vt, const void *src, keel::usize cnt, keel::usize elemSz) {
        Value out = Value::matrixUninit(cnt, 1u, vt, a);
        if (cnt > 0u) keel::mem_copy(out.rawDataMut(), src, cnt * elemSz);
        return out;
    };
    if (sd->isLogical()) {
        keel::Array<keel::u8> vals(a);
        for (keel::u8 x : sd->logicalMat().values)
            if (x != 0) vals.push_back(1);
        return makeVec(ValueType::LOGICAL, vals.data(), vals.size(), sizeof(keel::u8));
    }
    if (sd->isComplex()) {
        keel::Array<keel::c64> vals(a);
        for (keel::c64 z : sd->complexMat().values)
            if (z.real() != 0.0 || z.imag() != 0.0) vals.push_back(z);
        return makeVec(ValueType::COMPLEX, vals.data(), vals.size(), sizeof(keel::c64));
    }
    keel::Array<keel::f64> vals(a);
    for (keel::f64 d : sd->doubleMat().values)
        if (d != 0.0) vals.push_back(d);
    return makeVec(ValueType::DOUBLE, vals.data(), vals.size(), sizeof(keel::f64));
}

void sparseFind(const Value &v, keel::usize kLimit, bool findLast,
                Value &outI, Value &outJ, Value &outV, keel::usize nargout,
                keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    keel::Array<keel::f64> rIdx(a), cIdx(a), dVals(a);
    keel::Array<keel::c64> cVals(a);
    keel::Array<keel::u8> lVals(a);
    const keel::usize cols = v.dims().cols();
    if (sd->isLogical()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->logicalMat().col_ptr[j]; p < sd->logicalMat().col_ptr[j + 1u]; ++p) {
                keel::usize pu = keel::as<keel::usize>(p);
                if (sd->logicalMat().values[pu] != 0) {
                    rIdx.push_back(keel::as<keel::f64>(sd->logicalMat().row_idx[pu] + 1));
                    cIdx.push_back(keel::as<keel::f64>(j + 1u));
                    lVals.push_back(1);
                }
            }
    } else if (sd->isComplex()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p) {
                keel::usize pu = keel::as<keel::usize>(p);
                keel::c64 z = sd->complexMat().values[pu];
                if (z.real() != 0.0 || z.imag() != 0.0) {
                    rIdx.push_back(keel::as<keel::f64>(sd->complexMat().row_idx[pu] + 1));
                    cIdx.push_back(keel::as<keel::f64>(j + 1u));
                    cVals.push_back(z);
                }
            }
    } else {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p) {
                keel::usize pu = keel::as<keel::usize>(p);
                keel::f64 d = sd->doubleMat().values[pu];
                if (d != 0.0) {
                    rIdx.push_back(keel::as<keel::f64>(sd->doubleMat().row_idx[pu] + 1));
                    cIdx.push_back(keel::as<keel::f64>(j + 1u));
                    dVals.push_back(d);
                }
            }
    }

    const keel::usize total = rIdx.size();
    keel::usize start = 0u, count = total;
    if (kLimit > 0u && kLimit < total) {
        count = kLimit;
        start = findLast ? (total - kLimit) : 0u;
    }
    const bool isRowVec = (v.dims().rows() == 1u && v.dims().cols() > 1u);
    Dims outDims = count == 0u
        ? (v.dims().rows() == 1u && v.dims().cols() != 1u
               ? Dims(keel::usize{1u}, keel::usize{0u})
               : Dims(keel::usize{0u}, keel::usize{1u}))
        : (isRowVec ? Dims(keel::usize{1u}, count) : Dims(count, keel::usize{1u}));

    auto makeFindOut = [a, &outDims, count](ValueType vt, const void *src, keel::usize elemSz) {
        Value out = Value::forDimsUninit(outDims, vt, a);
        if (count > 0u) keel::mem_copy(out.rawDataMut(), src, count * elemSz);
        return out;
    };

    if (nargout <= 1u) {
        const keel::f64 rowsD = keel::as<keel::f64>(v.dims().rows());
        keel::Array<keel::f64> lin(a);
        lin.resize(count);
        for (keel::usize i = 0; i < count; ++i)
            lin[i] = (cIdx[start + i] - 1.0) * rowsD + rIdx[start + i];
        outI = makeFindOut(ValueType::DOUBLE, lin.data(), sizeof(keel::f64));
        return;
    }
    outI = makeFindOut(ValueType::DOUBLE, rIdx.data() + start, sizeof(keel::f64));
    outJ = makeFindOut(ValueType::DOUBLE, cIdx.data() + start, sizeof(keel::f64));
    if (nargout >= 3u) {
        if (sd->isLogical()) outV = makeFindOut(ValueType::LOGICAL, lVals.data() + start, sizeof(keel::u8));
        else if (sd->isComplex()) outV = coerce::narrowDoubleToSingleIf(makeFindOut(ValueType::COMPLEX, cVals.data() + start, sizeof(keel::c64)), sd->isSingle, a);
        else outV = coerce::narrowDoubleToSingleIf(makeFindOut(ValueType::DOUBLE, dVals.data() + start, sizeof(keel::f64)), sd->isSingle, a);
    }
}

bool sparseValuesEqual(const Value &a, const Value &b, bool nanEqual)
{
    if (a.dims() != b.dims()) return false;
    if ((!a.isNumeric() && !a.isLogical()) || (!b.isNumeric() && !b.isLogical())) return false;
    if (a.numel() == 0u) return true;
    const keel::usize m = a.dims().rows(), n = a.dims().cols();
    if (a.isSparse() && b.isSparse()) {
        if (a.isComplex() || b.isComplex()) {
            auto ma = SparseValueAccess::asComplex(a), mb = SparseValueAccess::asComplex(b);
            for (keel::usize j = 0; j < n; ++j) {
                keel::i64 pa = ma.col_ptr[j], ea = ma.col_ptr[j + 1u];
                keel::i64 pb = mb.col_ptr[j], eb = mb.col_ptr[j + 1u];
                while (pa < ea || pb < eb) {
                    keel::i64 ra = pa < ea ? ma.row_idx[keel::as<keel::usize>(pa)] : keel::as<keel::i64>(m);
                    keel::i64 rb = pb < eb ? mb.row_idx[keel::as<keel::usize>(pb)] : keel::as<keel::i64>(m);
                    keel::c64 va = (ra <= rb) ? ma.values[keel::as<keel::usize>(pa++)] : keel::c64(0.0, 0.0);
                    keel::c64 vb = (rb <= ra) ? mb.values[keel::as<keel::usize>(pb++)] : keel::c64(0.0, 0.0);
                    if (!c64Eq(va, vb, nanEqual)) return false;
                }
            }
            return true;
        }
        auto ma = SparseValueAccess::asDouble(a), mb = SparseValueAccess::asDouble(b);
        for (keel::usize j = 0; j < n; ++j) {
            keel::i64 pa = ma.col_ptr[j], ea = ma.col_ptr[j + 1u];
            keel::i64 pb = mb.col_ptr[j], eb = mb.col_ptr[j + 1u];
            while (pa < ea || pb < eb) {
                keel::i64 ra = pa < ea ? ma.row_idx[keel::as<keel::usize>(pa)] : keel::as<keel::i64>(m);
                keel::i64 rb = pb < eb ? mb.row_idx[keel::as<keel::usize>(pb)] : keel::as<keel::i64>(m);
                keel::f64 va = (ra <= rb) ? ma.values[keel::as<keel::usize>(pa++)] : 0.0;
                keel::f64 vb = (rb <= ra) ? mb.values[keel::as<keel::usize>(pb++)] : 0.0;
                if (!f64Eq(va, vb, nanEqual)) return false;
            }
        }
        return true;
    }

    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    if (a.isComplex() || b.isComplex()) {
        auto av = coerce::viewComplex(a, scratch), bv = coerce::viewComplex(b, scratch);
        for (keel::usize i = 0; i < av.size(); ++i)
            if (!c64Eq(av[i], bv[i], nanEqual)) return false;
        return true;
    }
    auto av = coerce::viewDouble(a, scratch), bv = coerce::viewDouble(b, scratch);
    for (keel::usize i = 0; i < av.size(); ++i)
        if (!f64Eq(av[i], bv[i], nanEqual)) return false;
    return true;
}

void sparseFormatDisplay(const Value &v, keel::String &os)
{
    const SparseData *sd = SparseValueAccess::constData(v);
    if (!sd) return;
    if (sparseCountNnz(v) == 0u) {
        keel::format_into(os, "   All zero sparse: {}-by-{}\n", v.dims().rows(), v.dims().cols());
        return;
    }
    const keel::usize cols = v.dims().cols();
    if (sd->isLogical()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->logicalMat().col_ptr[j]; p < sd->logicalMat().col_ptr[j + 1u]; ++p)
                if (sd->logicalMat().values[keel::as<keel::usize>(p)] != 0)
                    keel::format_into(os, "   ({},{})        1\n", sd->logicalMat().row_idx[keel::as<keel::usize>(p)] + 1, j + 1u);
    } else if (sd->isComplex()) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p) {
                keel::c64 z = sd->complexMat().values[keel::as<keel::usize>(p)];
                keel::format_into(os, "   ({},{})        {} {} {}i\n",
                                  sd->complexMat().row_idx[keel::as<keel::usize>(p)] + 1, j + 1u,
                                  z.real(), (z.imag() >= 0.0 ? '+' : '-'), keel::abs(z.imag()));
            }
    } else {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p)
                keel::format_into(os, "   ({},{})        {}\n",
                                  sd->doubleMat().row_idx[keel::as<keel::usize>(p)] + 1, j + 1u,
                                  sd->doubleMat().values[keel::as<keel::usize>(p)]);
    }
}

Value sparseFloatPredicate(const Value &v, SparseFloatPred kind, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    if (kind == SparseFloatPred::ISFINITE) {
        Value out = Value::forDimsUninit(v.dims(), ValueType::LOGICAL, a);
        keel::u8 *dst = out.logicalSpanMut().data();
        keel::fill_n(dst, v.numel(), keel::u8{1});
        const keel::usize m = v.dims().rows(), n = v.dims().cols();
        if (sd->isComplex()) {
            for (keel::usize j = 0; j < n; ++j)
                for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p) {
                    keel::c64 z = sd->complexMat().values[keel::as<keel::usize>(p)];
                    if (!keel::is_finite(z.real()) || !keel::is_finite(z.imag()))
                        dst[j * m + keel::as<keel::usize>(sd->complexMat().row_idx[keel::as<keel::usize>(p)])] = 0;
                }
        } else if (!sd->isLogical()) {
            for (keel::usize j = 0; j < n; ++j)
                for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p)
                    if (!keel::is_finite(sd->doubleMat().values[keel::as<keel::usize>(p)]))
                        dst[j * m + keel::as<keel::usize>(sd->doubleMat().row_idx[keel::as<keel::usize>(p)])] = 0;
        }
        return out;
    }

    keel::sparse::SparseMatrix<keel::u8> out(v.dims().rows(), v.dims().cols(), a);
    if (sd->isLogical()) return SparseValueAccess::makeLogical(keel::move(out), 0u, a);
    const bool wantNan = (kind == SparseFloatPred::ISNAN);
    if (sd->isComplex()) {
        for (keel::usize j = 0; j < out.cols; ++j) {
            for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p) {
                keel::c64 z = sd->complexMat().values[keel::as<keel::usize>(p)];
                if (wantNan ? (keel::is_nan(z.real()) || keel::is_nan(z.imag()))
                            : (keel::is_inf(z.real()) || keel::is_inf(z.imag()))) {
                    out.row_idx.push_back(sd->complexMat().row_idx[keel::as<keel::usize>(p)]);
                    out.values.push_back(1);
                }
            }
            out.col_ptr[j + 1u] = keel::as<keel::i64>(out.row_idx.size());
        }
    } else {
        for (keel::usize j = 0; j < out.cols; ++j) {
            for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p) {
                keel::f64 d = sd->doubleMat().values[keel::as<keel::usize>(p)];
                if (wantNan ? keel::is_nan(d) : keel::is_inf(d)) {
                    out.row_idx.push_back(sd->doubleMat().row_idx[keel::as<keel::usize>(p)]);
                    out.values.push_back(1);
                }
            }
            out.col_ptr[j + 1u] = keel::as<keel::i64>(out.row_idx.size());
        }
    }
    return SparseValueAccess::makeLogical(keel::move(out), out.nnz(), a);
}

Value sparseTranspose(const Value &v, bool conjugate, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    if (sd->isLogical())
        return SparseValueAccess::makeLogical(keel::sparse::transpose(sd->logicalMat(), false, a), 0u, a);
    if (sd->isComplex())
        return SparseValueAccess::makeComplex(keel::sparse::transpose(sd->complexMat(), conjugate, a), 0u, a);
    return SparseValueAccess::makeDouble(keel::sparse::transpose(sd->doubleMat(), false, a), 0u, a);
}

} // namespace numkit
