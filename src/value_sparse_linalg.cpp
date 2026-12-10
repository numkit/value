#include <numkit/value/sparse_ops.hpp>

#include <keel/math.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>

namespace numkit {
namespace {

keel::usize sparseDiagLen(keel::usize r, keel::usize c, keel::i64 k) noexcept
{
    if (k >= 0) {
        keel::usize uk = keel::as<keel::usize>(k);
        return uk < c ? keel::min(r, c - uk) : 0u;
    }
    keel::usize uk = keel::as<keel::usize>(-k);
    return uk < r ? keel::min(r - uk, c) : 0u;
}

keel::Allocator *pickAlloc(keel::Allocator *a) noexcept
{
    return a ? a : keel::default_allocator();
}

template <typename T>
keel::sparse::SparseMatrix<T> buildPermMatrix(keel::usize n, keel::ArrayRef<keel::i64> perm,
                                              bool rowsArePerm, keel::Allocator *a)
{
    keel::Array<keel::i64> r(a), c(a);
    keel::Array<T> v(a);
    r.resize(n);
    c.resize(n);
    v.resize(n, T(1));
    for (keel::usize k = 0; k < n; ++k) {
        if (rowsArePerm) {
            r[k] = keel::as<keel::i64>(k);
            c[k] = perm[k];
        } else {
            r[k] = perm[k];
            c[k] = keel::as<keel::i64>(k);
        }
    }
    return SparseValueAccess::triplets<T>(n, n, r.as_ref(), c.as_ref(), v.as_ref(), a, "lu");
}

Value buildPermVector1(keel::ArrayRef<keel::i64> perm, bool rowVec, keel::Allocator *a)
{
    const keel::usize n = perm.size();
    Value out = Value::matrix(rowVec ? 1u : n, rowVec ? n : 1u, ValueType::DOUBLE, a);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize k = 0; k < n; ++k)
        dst[k] = keel::as<keel::f64>(perm[k] + 1);
    return out;
}

template <typename T>
keel::sparse::SparseMatrix<T> sliceTopRows(const keel::sparse::SparseMatrix<T> &A,
                                           keel::usize maxRows, keel::usize maxCols,
                                           keel::Allocator *a)
{
    const keel::usize nc = keel::min(A.cols, maxCols);
    keel::sparse::SparseMatrix<T> out(maxRows, nc, a);
    out.col_ptr[0] = 0;
    for (keel::usize j = 0; j < nc; ++j) {
        for (keel::i64 p = A.col_ptr[j]; p < A.col_ptr[j + 1u]; ++p) {
            keel::usize pu = keel::as<keel::usize>(p);
            if (keel::as<keel::usize>(A.row_idx[pu]) < maxRows) {
                out.row_idx.push_back(A.row_idx[pu]);
                out.values.push_back(A.values[pu]);
            }
        }
        out.col_ptr[j + 1u] = keel::as<keel::i64>(out.values.size());
    }
    return out;
}

} // namespace

Value sparseMtimes(const Value &a, const Value &b, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (a.isEmpty() || b.isEmpty()) {
        if (a.isScalar() || b.isScalar())
            return a.isScalar() ? b : a;
        if (a.dims().cols() != b.dims().rows())
            throw Error("Incorrect dimensions for matrix multiplication.",
                        0, 0, "mtimes", "", "numkit:innerdim");
        Value empty = SparseValueAccess::makeDouble(
            keel::sparse::SparseMatrix<keel::f64>(a.dims().rows(), b.dims().cols(), mr), 0u, mr);
        return (a.isSparse() && b.isSparse()) ? empty : empty.toFull(mr);
    }
    if (a.isScalar())
        return sparseBinary(a, b, SparseBinaryOp::TIMES, mr);
    if (b.isScalar())
        return sparseBinary(a, b, SparseBinaryOp::TIMES, mr);

    if (a.dims().cols() != b.dims().rows())
        throw Error("Incorrect dimensions for matrix multiplication.",
                    0, 0, "mtimes", "", "numkit:innerdim");

    const bool anyComplex = a.isComplex() || b.isComplex();
    if (a.isSparse() && b.isSparse()) {
        if (anyComplex)
            return SparseValueAccess::makeComplex(
                SparseValueAccess::unwrap(
                    keel::sparse::spgemm(SparseValueAccess::asComplex(a, mr),
                                         SparseValueAccess::asComplex(b, mr), mr), "mtimes"), 0u, mr);
        return SparseValueAccess::makeDouble(
            SparseValueAccess::unwrap(
                keel::sparse::spgemm(SparseValueAccess::asDouble(a, mr),
                                     SparseValueAccess::asDouble(b, mr), mr), "mtimes"), 0u, mr);
    }

    const keel::usize m = a.dims().rows();
    const keel::usize n = b.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isSparse()) {
        if (anyComplex) {
            auto ma = SparseValueAccess::asComplex(a, mr);
            auto bv = b.viewComplex(scratch);
            Value out = Value::matrix(m, n, ValueType::COMPLEX, mr);
            keel::sparse::spmm_dense(ma, bv.data(), n, b.dims().rows(), out.complexDataMut(), m);
            return out;
        }
        auto ma = SparseValueAccess::asDouble(a, mr);
        auto bv = b.viewDouble(scratch);
        Value out = Value::matrix(m, n, ValueType::DOUBLE, mr);
        keel::sparse::spmm_dense(ma, bv.data(), n, b.dims().rows(), out.doubleDataMut(), m);
        return out;
    }

    // Full * Sparse = (Sparse^T * Full^T)^T using non-conjugate transpose.
    Value bt = sparseTranspose(b, false, mr);
    Value at = Value::matrix(a.dims().cols(), a.dims().rows(),
                             anyComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    if (anyComplex) {
        auto av = a.viewComplex(scratch);
        keel::c64 *atp = at.complexDataMut();
        for (keel::usize j = 0; j < a.dims().cols(); ++j)
            for (keel::usize i = 0; i < a.dims().rows(); ++i)
                atp[j + i * a.dims().cols()] = av[i + j * a.dims().rows()];
    } else {
        auto av = a.viewDouble(scratch);
        keel::f64 *atp = at.doubleDataMut();
        for (keel::usize j = 0; j < a.dims().cols(); ++j)
            for (keel::usize i = 0; i < a.dims().rows(); ++i)
                atp[j + i * a.dims().cols()] = av[i + j * a.dims().rows()];
    }
    Value prodT = sparseMtimes(bt, at, mr);
    Value out = Value::matrix(m, n, anyComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    if (anyComplex) {
        const keel::c64 *sp = prodT.complexData();
        keel::c64 *dp = out.complexDataMut();
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                dp[i + j * m] = sp[j + i * n];
    } else {
        const keel::f64 *sp = prodT.doubleData();
        keel::f64 *dp = out.doubleDataMut();
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                dp[i + j * m] = sp[j + i * n];
    }
    return out;
}

Value sparseMldivide(const Value &a, const Value &b, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (a.isScalar()) {
        if (b.isSparse())
            return sparseBinary(b, a, SparseBinaryOp::RDIVIDE, mr);
    }
    if (a.dims().rows() != b.dims().rows())
        throw Error("Matrix dimensions must agree for \\.", 0, 0, "mldivide", "", "numkit:dimagree");
    const keel::usize n = a.dims().cols();
    const keel::usize rhsCols = b.dims().cols();
    const bool anyComplex = a.isComplex() || b.isComplex();
    const bool keepSparseOut = b.isSparse();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyComplex) {
        auto ma = SparseValueAccess::asComplex(a, mr);
        Value bDense = b.isSparse() ? b.toFull(mr) : b;
        auto bv = bDense.viewComplex(scratch);
        Value out = Value::matrix(n, rhsCols, ValueType::COMPLEX, mr);
        if (n > 0u && rhsCols > 0u) {
            auto r = keel::sparse::solve(ma, bv.data(), rhsCols, a.dims().rows(), out.complexDataMut(), n, mr);
            if (!r.is_ok())
                throw Error("Matrix is singular to working precision.", 0, 0, "mldivide", "", "numkit:singularMatrix");
        }
        return keepSparseOut ? SparseValueAccess::makeComplex(SparseValueAccess::asComplex(out, mr), 0u, mr) : out;
    }

    auto ma = SparseValueAccess::asDouble(a, mr);
    Value bDense = b.isSparse() ? b.toFull(mr) : b;
    auto bv = bDense.viewDouble(scratch);
    Value out = Value::matrix(n, rhsCols, ValueType::DOUBLE, mr);
    if (n > 0u && rhsCols > 0u) {
        auto r = keel::sparse::solve(ma, bv.data(), rhsCols, a.dims().rows(), out.doubleDataMut(), n, mr);
        if (!r.is_ok())
            throw Error("Matrix is singular to working precision.", 0, 0, "mldivide", "", "numkit:singularMatrix");
    }
    return keepSparseOut ? SparseValueAccess::makeDouble(SparseValueAccess::asDouble(out, mr), 0u, mr) : out;
}

Value sparseMrdivide(const Value &a, const Value &b, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (b.isScalar()) {
        if (a.isSparse()) {
            Value r = sparseBinary(a, b, SparseBinaryOp::RDIVIDE, mr);
            if (!r.isUnset()) return r;
        }
    }
    Value bt = b.isSparse() ? sparseTranspose(b, true, mr) : Value();
    Value at = a.isSparse() ? sparseTranspose(a, true, mr) : Value();
    if (!bt.isSparse()) bt = sparseTranspose(SparseValueAccess::makeDouble(SparseValueAccess::asDouble(b, mr), 0u, mr), true, mr);
    if (!at.isSparse()) {
        // B' sparse, A dense -> solve and conjugate-transpose result
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        Value aDenseConj = Value::matrix(a.dims().cols(), a.dims().rows(),
                                         (a.isComplex() || b.isComplex()) ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
        if (aDenseConj.isComplex()) {
            auto av = a.viewComplex(scratch);
            keel::c64 *dst = aDenseConj.complexDataMut();
            for (keel::usize j = 0; j < a.dims().cols(); ++j)
                for (keel::usize i = 0; i < a.dims().rows(); ++i)
                    dst[j + i * a.dims().cols()] = keel::conj(av[i + j * a.dims().rows()]);
        } else {
            auto av = a.viewDouble(scratch);
            keel::f64 *dst = aDenseConj.doubleDataMut();
            for (keel::usize j = 0; j < a.dims().cols(); ++j)
                for (keel::usize i = 0; i < a.dims().rows(); ++i)
                    dst[j + i * a.dims().cols()] = av[i + j * a.dims().rows()];
        }
        Value y = sparseMldivide(bt, aDenseConj, mr);
        const keel::usize yr = y.dims().rows(), yc = y.dims().cols();
        Value out = Value::matrix(yc, yr, y.type(), mr);
        if (y.isComplex()) {
            const keel::c64 *sp = y.complexData();
            keel::c64 *dp = out.complexDataMut();
            for (keel::usize j = 0; j < yc; ++j)
                for (keel::usize i = 0; i < yr; ++i)
                    dp[j + i * yc] = keel::conj(sp[i + j * yr]);
        } else {
            const keel::f64 *sp = y.doubleData();
            keel::f64 *dp = out.doubleDataMut();
            for (keel::usize j = 0; j < yc; ++j)
                for (keel::usize i = 0; i < yr; ++i)
                    dp[j + i * yc] = sp[i + j * yr];
        }
        return out;
    }
    Value y = sparseMldivide(bt, at, mr);
    return sparseTranspose(y, true, mr);
}

Value sparseChol(const Value &a, bool lower, keel::usize &outFailPos, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    outFailPos = 0u;
    if (a.dims().rows() != a.dims().cols())
        throw Error("chol: matrix must be square.", 0, 0, "chol", "", "numkit:chol:notSquare");
    if (a.isComplex()) {
        auto res = keel::sparse::chol(SparseValueAccess::asComplex(a, mr), lower, mr);
        if (!res.is_ok())
            throw Error("chol: sparse Cholesky failed.", 0, 0, "chol", "", "numkit:chol:failed");
        outFailPos = res->fail_pos;
        return SparseValueAccess::makeComplex(keel::move(res->R), 0u, mr);
    }
    auto res = keel::sparse::chol(SparseValueAccess::asDouble(a, mr), lower, mr);
    if (!res.is_ok())
        throw Error("chol: sparse Cholesky failed.", 0, 0, "chol", "", "numkit:chol:failed");
    outFailPos = res->fail_pos;
    return SparseValueAccess::makeDouble(keel::move(res->R), 0u, mr);
}

void sparseCholOrd(const Value &a, bool lower, bool vectorPerm,
                   keel::usize &outFailPos, Value &outR, Value &outP,
                   keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    outFailPos = 0u;
    if (a.dims().rows() != a.dims().cols())
        throw Error("chol: matrix must be square.", 0, 0, "chol", "", "numkit:chol:notSquare");
    const keel::usize n = a.dims().rows();
    keel::Array<keel::i64> perm(mr);
    if (a.isComplex()) {
        auto mat = SparseValueAccess::asComplex(a, mr);
        keel::sparse::amd_order(mat, perm, mr);
        keel::Array<keel::i64> invPerm(n, keel::i64{0}, mr);
        for (keel::usize k = 0u; k < n; ++k) invPerm[keel::as<keel::usize>(perm[k])] = keel::as<keel::i64>(k);
        keel::Array<keel::i64> rr(mr), cc(mr);
        keel::Array<keel::c64> vv(mr);
        for (keel::usize j = 0u; j < n; ++j) {
            const keel::i64 pj = invPerm[j];
            for (keel::i64 p = mat.col_ptr[j]; p < mat.col_ptr[j + 1u]; ++p) {
                rr.push_back(invPerm[keel::as<keel::usize>(mat.row_idx[keel::as<keel::usize>(p)])]);
                cc.push_back(pj);
                vv.push_back(mat.values[keel::as<keel::usize>(p)]);
            }
        }
        auto ap = SparseValueAccess::triplets<keel::c64>(n, n, rr.as_ref(), cc.as_ref(), vv.as_ref(), mr, "chol");
        auto res = keel::sparse::chol(ap, lower, mr);
        if (!res.is_ok())
            throw Error("chol: sparse Cholesky failed.", 0, 0, "chol", "", "numkit:chol:failed");
        outFailPos = res->fail_pos;
        outR = SparseValueAccess::makeComplex(keel::move(res->R), 0u, mr);
    } else {
        auto mat = SparseValueAccess::asDouble(a, mr);
        keel::sparse::amd_order(mat, perm, mr);
        keel::Array<keel::i64> invPerm(n, keel::i64{0}, mr);
        for (keel::usize k = 0u; k < n; ++k) invPerm[keel::as<keel::usize>(perm[k])] = keel::i64(k);
        keel::Array<keel::i64> rr(mr), cc(mr);
        keel::Array<keel::f64> vv(mr);
        for (keel::usize j = 0u; j < n; ++j) {
            const keel::i64 pj = invPerm[j];
            for (keel::i64 p = mat.col_ptr[j]; p < mat.col_ptr[j + 1u]; ++p) {
                rr.push_back(invPerm[keel::as<keel::usize>(mat.row_idx[keel::as<keel::usize>(p)])]);
                cc.push_back(pj);
                vv.push_back(mat.values[keel::as<keel::usize>(p)]);
            }
        }
        auto ap = SparseValueAccess::triplets<keel::f64>(n, n, rr.as_ref(), cc.as_ref(), vv.as_ref(), mr, "chol");
        auto res = keel::sparse::chol(ap, lower, mr);
        if (!res.is_ok())
            throw Error("chol: sparse Cholesky failed.", 0, 0, "chol", "", "numkit:chol:failed");
        outFailPos = res->fail_pos;
        outR = SparseValueAccess::makeDouble(keel::move(res->R), 0u, mr);
    }
    outP = vectorPerm
        ? buildPermVector1(perm.as_ref(), true, mr)
        : SparseValueAccess::makeDouble(buildPermMatrix<keel::f64>(n, perm.as_ref(), false, mr), 0u, mr);
}

void sparseLu(const Value &a, keel::usize nargout,
              Value &outL, Value &outU, Value &outP, Value &outQ,
              bool vectorPerm, keel::Allocator *alloc, Value *outD)
{
    keel::Allocator *mr = pickAlloc(alloc);
    const keel::usize m = a.dims().rows(), n = a.dims().cols();
    const bool useColOrder = (nargout >= 4u);
    Value aScaled = a;
    if (nargout >= 5u && outD != nullptr) {
        keel::Array<keel::f64> rowScale(m, 0.0, mr);
        const SparseData *sd = SparseValueAccess::constData(a);
        if (sd->isComplex) {
            for (keel::usize j = 0u; j < n; ++j)
                for (keel::i64 p = sd->c.col_ptr[j]; p < sd->c.col_ptr[j + 1u]; ++p) {
                    const keel::usize r = keel::as<keel::usize>(sd->c.row_idx[keel::as<keel::usize>(p)]);
                    rowScale[r] = keel::max(rowScale[r], keel::abs(sd->c.values[keel::as<keel::usize>(p)]));
                }
        } else {
            for (keel::usize j = 0u; j < n; ++j)
                for (keel::i64 p = sd->d.col_ptr[j]; p < sd->d.col_ptr[j + 1u]; ++p) {
                    const keel::usize r = keel::as<keel::usize>(sd->d.row_idx[keel::as<keel::usize>(p)]);
                    rowScale[r] = keel::max(rowScale[r], keel::abs(sd->d.values[keel::as<keel::usize>(p)]));
                }
        }
        keel::Array<keel::i64> dr(mr), dc(mr);
        keel::Array<keel::f64> dv(mr);
        dr.reserve(m); dc.reserve(m); dv.reserve(m);
        for (keel::usize i = 0u; i < m; ++i) {
            if (rowScale[i] == 0.0) rowScale[i] = 1.0;
            dr.push_back(keel::as<keel::i64>(i));
            dc.push_back(keel::as<keel::i64>(i));
            dv.push_back(rowScale[i]);
        }
        *outD = SparseValueAccess::makeDouble(
            SparseValueAccess::triplets<keel::f64>(m, m, dr.as_ref(), dc.as_ref(), dv.as_ref(), mr, "lu"), 0u, mr);
        if (sd->isComplex) {
            auto cMat = SparseValueAccess::asComplex(a, mr);
            for (keel::usize j = 0u; j < n; ++j)
                for (keel::i64 p = cMat.col_ptr[j]; p < cMat.col_ptr[j + 1u]; ++p) {
                    const keel::usize pu = keel::as<keel::usize>(p);
                    cMat.values[pu] /= rowScale[keel::as<keel::usize>(cMat.row_idx[pu])];
                }
            aScaled = SparseValueAccess::makeComplex(keel::move(cMat), 0u, mr);
        } else {
            auto dMat = SparseValueAccess::asDouble(a, mr);
            for (keel::usize j = 0u; j < n; ++j)
                for (keel::i64 p = dMat.col_ptr[j]; p < dMat.col_ptr[j + 1u]; ++p) {
                    const keel::usize pu = keel::as<keel::usize>(p);
                    dMat.values[pu] /= rowScale[keel::as<keel::usize>(dMat.row_idx[pu])];
                }
            aScaled = SparseValueAccess::makeDouble(keel::move(dMat), 0u, mr);
        }
    }

    if (aScaled.isComplex()) {
        auto res = keel::sparse::lu(SparseValueAccess::asComplex(aScaled, mr), useColOrder, mr);
        if (!res.is_ok())
            throw Error("lu: sparse LU failed.", 0, 0, "lu", "", "numkit:lu:failed");
        auto P = buildPermMatrix<keel::f64>(m, res->p.as_ref(), true, mr);
        if (nargout <= 2u) {
            auto PtC = keel::sparse::cast<keel::c64>(keel::sparse::transpose(P, false, mr), mr);
            outL = SparseValueAccess::makeComplex(SparseValueAccess::unwrap(keel::sparse::spgemm(PtC, res->L, mr), "lu"), 0u, mr);
            outU = SparseValueAccess::makeComplex(keel::move(res->U), 0u, mr);
            return;
        }
        outL = SparseValueAccess::makeComplex(keel::move(res->L), 0u, mr);
        outU = SparseValueAccess::makeComplex(keel::move(res->U), 0u, mr);
        outP = vectorPerm ? buildPermVector1(res->p.as_ref(), true, mr)
                          : SparseValueAccess::makeDouble(keel::move(P), 0u, mr);
        if (nargout >= 4u)
            outQ = vectorPerm ? buildPermVector1(res->q.as_ref(), true, mr)
                              : SparseValueAccess::makeDouble(
                                    buildPermMatrix<keel::f64>(n, res->q.as_ref(), false, mr), 0u, mr);
        return;
    }

    auto res = keel::sparse::lu(SparseValueAccess::asDouble(aScaled, mr), useColOrder, mr);
    if (!res.is_ok())
        throw Error("lu: sparse LU failed.", 0, 0, "lu", "", "numkit:lu:failed");
    auto P = buildPermMatrix<keel::f64>(m, res->p.as_ref(), true, mr);
    if (nargout <= 2u) {
        auto Pt = keel::sparse::transpose(P, false, mr);
        outL = SparseValueAccess::makeDouble(SparseValueAccess::unwrap(keel::sparse::spgemm(Pt, res->L, mr), "lu"), 0u, mr);
        outU = SparseValueAccess::makeDouble(keel::move(res->U), 0u, mr);
        return;
    }
    outL = SparseValueAccess::makeDouble(keel::move(res->L), 0u, mr);
    outU = SparseValueAccess::makeDouble(keel::move(res->U), 0u, mr);
    outP = vectorPerm ? buildPermVector1(res->p.as_ref(), true, mr)
                      : SparseValueAccess::makeDouble(keel::move(P), 0u, mr);
    if (nargout >= 4u)
        outQ = vectorPerm ? buildPermVector1(res->q.as_ref(), true, mr)
                          : SparseValueAccess::makeDouble(
                                buildPermMatrix<keel::f64>(n, res->q.as_ref(), false, mr), 0u, mr);
}

void sparseQr(const Value &a, keel::usize nargout,
              Value &outQ, Value &outR, Value &outE,
              bool /*vectorPerm*/, bool econ, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    const bool needQ = (nargout >= 2u);
    const keel::usize m = a.dims().rows(), n = a.dims().cols();
    const keel::usize k = econ ? keel::min(m, n) : m;
    if (a.isComplex()) {
        auto res = keel::sparse::qr(SparseValueAccess::asComplex(a, mr), needQ, mr);
        if (!res.is_ok())
            throw Error("qr: sparse QR failed.", 0, 0, "qr", "", "numkit:qr:failed");
        if (nargout <= 1u) {
            outQ = SparseValueAccess::makeComplex(econ ? sliceTopRows(res->R, k, n, mr) : keel::move(res->R), 0u, mr);
            return;
        }
        outQ = SparseValueAccess::makeComplex(econ ? sliceTopRows(res->Q, m, k, mr) : keel::move(res->Q), 0u, mr);
        outR = SparseValueAccess::makeComplex(econ ? sliceTopRows(res->R, k, n, mr) : keel::move(res->R), 0u, mr);
        if (nargout >= 3u)
            outE = SparseValueAccess::makeDouble(keel::sparse::eye<keel::f64>(n, n, mr), 0u, mr);
        return;
    }

    auto res = keel::sparse::qr(SparseValueAccess::asDouble(a, mr), needQ, mr);
    if (!res.is_ok())
        throw Error("qr: sparse QR failed.", 0, 0, "qr", "", "numkit:qr:failed");
    if (nargout <= 1u) {
        outQ = SparseValueAccess::makeDouble(econ ? sliceTopRows(res->R, k, n, mr) : keel::move(res->R), 0u, mr);
        return;
    }
    outQ = SparseValueAccess::makeDouble(econ ? sliceTopRows(res->Q, m, k, mr) : keel::move(res->Q), 0u, mr);
    outR = SparseValueAccess::makeDouble(econ ? sliceTopRows(res->R, k, n, mr) : keel::move(res->R), 0u, mr);
    if (nargout >= 3u)
        outE = SparseValueAccess::makeDouble(keel::sparse::eye<keel::f64>(n, n, mr), 0u, mr);
}

Value sparseKron(const Value &a, const Value &b, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (a.isComplex() || b.isComplex())
        return SparseValueAccess::makeComplex(
            keel::sparse::kron(SparseValueAccess::asComplex(a, mr),
                               SparseValueAccess::asComplex(b, mr), mr), 0u, mr);
    return SparseValueAccess::makeDouble(
        keel::sparse::kron(SparseValueAccess::asDouble(a, mr),
                           SparseValueAccess::asDouble(b, mr), mr), 0u, mr);
}

Value sparseTril(const Value &a, keel::i64 k, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(a);
    if (sd && sd->isLogical)
        return SparseValueAccess::makeLogical(keel::sparse::tril(sd->l, k, mr), 0u, mr);
    if (a.isComplex())
        return SparseValueAccess::makeComplex(keel::sparse::tril(SparseValueAccess::asComplex(a, mr), k, mr), 0u, mr);
    return SparseValueAccess::makeDouble(keel::sparse::tril(SparseValueAccess::asDouble(a, mr), k, mr), 0u, mr);
}

Value sparseTriu(const Value &a, keel::i64 k, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(a);
    if (sd && sd->isLogical)
        return SparseValueAccess::makeLogical(keel::sparse::triu(sd->l, k, mr), 0u, mr);
    if (a.isComplex())
        return SparseValueAccess::makeComplex(keel::sparse::triu(SparseValueAccess::asComplex(a, mr), k, mr), 0u, mr);
    return SparseValueAccess::makeDouble(keel::sparse::triu(SparseValueAccess::asDouble(a, mr), k, mr), 0u, mr);
}

Value sparseDiag(const Value &a, keel::i64 k, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(a);
    const keel::usize r = a.dims().rows(), c = a.dims().cols();
    if (r == 0u && c == 0u) {
        if (sd && sd->isLogical)
            return SparseValueAccess::makeLogical(keel::sparse::SparseMatrix<keel::u8>(0u, 0u, mr), 0u, mr);
        if (a.isComplex()) {
            Value z = SparseValueAccess::makeComplex(keel::sparse::SparseMatrix<keel::c64>(0u, 0u, mr), 0u, mr);
            return (sd && sd->isSingle) ? SparseValueAccess::toSingle(z, mr) : z;
        }
        Value z = SparseValueAccess::makeDouble(keel::sparse::SparseMatrix<keel::f64>(0u, 0u, mr), 0u, mr);
        return (sd && sd->isSingle) ? SparseValueAccess::toSingle(z, mr) : z;
    }
    const keel::i64 ak = k < 0 ? -k : k;
    if (a.dims().isVector()) {
        const keel::usize n = a.numel();
        const keel::usize m = n + keel::as<keel::usize>(ak);
        keel::Array<keel::i64> ri(mr), ci(mr);
        keel::Array<keel::c64> cv(mr);
        for (keel::usize idx = 0; idx < n; ++idx) {
            keel::c64 z = SparseValueAccess::elemComplex(a, r == 1u ? 0u : idx, r == 1u ? idx : 0u);
            if (z.real() != 0.0 || z.imag() != 0.0) {
                keel::i64 row = keel::as<keel::i64>(idx) + (k < 0 ? ak : 0);
                keel::i64 col = keel::as<keel::i64>(idx) + (k > 0 ? k : 0);
                ri.push_back(row);
                ci.push_back(col);
                cv.push_back(z);
            }
        }
        if (sd && sd->isLogical) {
            keel::Array<keel::u8> lv(mr);
            lv.resize(cv.size(), 1);
            return SparseValueAccess::makeLogical(SparseValueAccess::triplets<keel::u8>(m, m, ri.as_ref(), ci.as_ref(), lv.as_ref(), mr, "diag"), 0u, mr);
        }
        if (a.isComplex())
            return SparseValueAccess::makeComplex(SparseValueAccess::triplets<keel::c64>(m, m, ri.as_ref(), ci.as_ref(), cv.as_ref(), mr, "diag"), 0u, mr);
        keel::Array<keel::f64> rv(mr);
        rv.resize(cv.size());
        for (keel::usize idx = 0; idx < cv.size(); ++idx) rv[idx] = cv[idx].real();
        return SparseValueAccess::makeDouble(SparseValueAccess::triplets<keel::f64>(m, m, ri.as_ref(), ci.as_ref(), rv.as_ref(), mr, "diag"), 0u, mr);
    }

    const keel::usize len = sparseDiagLen(r, c, k);
    keel::Array<keel::i64> ri(mr), ci(mr);
    keel::Array<keel::c64> cv(mr);
    for (keel::usize idx = 0; idx < len; ++idx) {
        keel::usize rr = keel::as<keel::usize>(keel::as<keel::i64>(idx) + (k < 0 ? ak : 0));
        keel::usize cc = keel::as<keel::usize>(keel::as<keel::i64>(idx) + (k > 0 ? k : 0));
        keel::c64 z = SparseValueAccess::elemComplex(a, rr, cc);
        if (z.real() != 0.0 || z.imag() != 0.0) {
            ri.push_back(keel::as<keel::i64>(idx));
            ci.push_back(0);
            cv.push_back(z);
        }
    }
    if (sd && sd->isLogical) {
        keel::Array<keel::u8> lv(mr);
        lv.resize(cv.size(), 1);
        return SparseValueAccess::makeLogical(SparseValueAccess::triplets<keel::u8>(len, 1u, ri.as_ref(), ci.as_ref(), lv.as_ref(), mr, "diag"), 0u, mr);
    }
    if (a.isComplex())
        return SparseValueAccess::makeComplex(SparseValueAccess::triplets<keel::c64>(len, 1u, ri.as_ref(), ci.as_ref(), cv.as_ref(), mr, "diag"), 0u, mr);
    keel::Array<keel::f64> rv(mr);
    rv.resize(cv.size());
    for (keel::usize idx = 0; idx < cv.size(); ++idx) rv[idx] = cv[idx].real();
    return SparseValueAccess::makeDouble(SparseValueAccess::triplets<keel::f64>(len, 1u, ri.as_ref(), ci.as_ref(), rv.as_ref(), mr, "diag"), 0u, mr);
}

keel::f64 sparseNorm(const Value &a, const Value &pArg)
{
    bool isFro = false;
    bool isInf = false;
    keel::f64 pVal = 2.0;
    if (!pArg.isUnset()) {
        if (pArg.isText()) {
            keel::String s = pArg.toString();
            s.to_ascii_lower_in_place();
            if (s == "fro") isFro = true;
            else if (s == "inf") isInf = true;
            else throw Error("norm: unknown sparse norm option.", 0, 0, "norm", "", "numkit:norm:badP");
        } else {
            pVal = pArg.toScalar();
            if (keel::is_inf(pVal) && pVal > 0.0)
                isInf = true;
        }
    }

    const SparseData *sd = SparseValueAccess::constData(a);
    const keel::usize m = a.dims().rows(), n = a.dims().cols();
    if (m == 0u || n == 0u)
        return 0.0;

    if (isFro) {
        keel::f64 ss = 0.0;
        if (sd->isComplex)
            for (keel::c64 z : sd->c.values) { keel::f64 v = keel::abs(z); ss += v * v; }
        else if (sd->isLogical)
            ss = keel::as<keel::f64>(sd->l.values.size());
        else
            for (keel::f64 d : sd->d.values) ss += d * d;
        return keel::sqrt(ss);
    }

    if (a.dims().isVector()) {
        keel::f64 acc = 0.0;
        if (isInf) {
            if (sd->isComplex)
                for (keel::c64 z : sd->c.values) acc = keel::max(acc, keel::abs(z));
            else if (sd->isLogical)
                acc = sd->l.nnz() > 0u ? 1.0 : 0.0;
            else
                for (keel::f64 d : sd->d.values) acc = keel::max(acc, keel::abs(d));
            return acc;
        }
        if (pVal == 1.0) {
            if (sd->isComplex)
                for (keel::c64 z : sd->c.values) acc += keel::abs(z);
            else if (sd->isLogical)
                acc = keel::as<keel::f64>(sd->l.nnz());
            else
                for (keel::f64 d : sd->d.values) acc += keel::abs(d);
            return acc;
        }
        if (pVal == 2.0)
            return sparseNorm(a, Value::fromString("fro"));
        if (sd->isComplex)
            for (keel::c64 z : sd->c.values) acc += keel::pow(keel::abs(z), pVal);
        else
            for (keel::f64 d : sd->d.values) acc += keel::pow(keel::abs(d), pVal);
        return keel::pow(acc, 1.0 / pVal);
    }

    if (pVal == 1.0 && !isInf) {
        keel::f64 mx = 0.0;
        for (keel::usize j = 0; j < n; ++j) {
            keel::f64 colSum = 0.0;
            if (sd->isComplex)
                for (keel::i64 p = sd->c.col_ptr[j]; p < sd->c.col_ptr[j + 1u]; ++p)
                    colSum += keel::abs(sd->c.values[keel::as<keel::usize>(p)]);
            else
                for (keel::i64 p = sd->d.col_ptr[j]; p < sd->d.col_ptr[j + 1u]; ++p)
                    colSum += keel::abs(sd->d.values[keel::as<keel::usize>(p)]);
            if (colSum > mx || keel::is_nan(colSum)) mx = colSum;
        }
        return mx;
    }

    if (isInf) {
        keel::ArenaTemp scratch = keel::get_scratch(nullptr);
        keel::Array<keel::f64> rowSum(m, 0.0, scratch.allocator());
        if (sd->isComplex)
            for (keel::usize j = 0; j < n; ++j)
                for (keel::i64 p = sd->c.col_ptr[j]; p < sd->c.col_ptr[j + 1u]; ++p)
                    rowSum[keel::as<keel::usize>(sd->c.row_idx[keel::as<keel::usize>(p)])] +=
                        keel::abs(sd->c.values[keel::as<keel::usize>(p)]);
        else
            for (keel::usize j = 0; j < n; ++j)
                for (keel::i64 p = sd->d.col_ptr[j]; p < sd->d.col_ptr[j + 1u]; ++p)
                    rowSum[keel::as<keel::usize>(sd->d.row_idx[keel::as<keel::usize>(p)])] +=
                        keel::abs(sd->d.values[keel::as<keel::usize>(p)]);
        keel::f64 mx = 0.0;
        for (keel::f64 rs : rowSum)
            if (rs > mx || keel::is_nan(rs)) mx = rs;
        return mx;
    }

    throw Error("norm: sparse 2-norm for 2D matrices is not implemented; use normest or norm(S,'fro').",
                0, 0, "norm", "", "numkit:norm:sparse2Norm");
}

bool sparseIsSymmetric(const Value &a, bool skew)
{
    if (a.dims().rows() != a.dims().cols())
        return false;
    if (!skew) {
        if (a.isComplex())
            return keel::sparse::is_hermitian_or_symmetric(SparseValueAccess::asComplex(a), false);
        return keel::sparse::is_hermitian_or_symmetric(SparseValueAccess::asDouble(a), false);
    }
    const keel::usize n = a.dims().rows();
    for (keel::usize j = 0; j < n; ++j)
        for (keel::usize i = j; i < n; ++i)
            if (SparseValueAccess::elemComplex(a, i, j) != -SparseValueAccess::elemComplex(a, j, i))
                return false;
    return true;
}

bool sparseIsHermitian(const Value &a, bool skew)
{
    if (a.dims().rows() != a.dims().cols())
        return false;
    if (!skew) {
        if (a.isComplex())
            return keel::sparse::is_hermitian_or_symmetric(SparseValueAccess::asComplex(a), true);
        return keel::sparse::is_hermitian_or_symmetric(SparseValueAccess::asDouble(a), false);
    }
    const keel::usize n = a.dims().rows();
    for (keel::usize j = 0; j < n; ++j)
        for (keel::usize i = j; i < n; ++i)
            if (SparseValueAccess::elemComplex(a, i, j) != -keel::conj(SparseValueAccess::elemComplex(a, j, i)))
                return false;
    return true;
}

bool sparseIsTril(const Value &a)
{
    const SparseData *sd = SparseValueAccess::constData(a);
    const keel::usize n = a.dims().cols();
    if (sd->isLogical) {
        for (keel::usize j = 0; j < n; ++j)
            for (keel::i64 p = sd->l.col_ptr[j]; p < sd->l.col_ptr[j + 1u]; ++p)
                if (sd->l.row_idx[keel::as<keel::usize>(p)] < keel::as<keel::i64>(j) &&
                    sd->l.values[keel::as<keel::usize>(p)] != 0)
                    return false;
    } else if (sd->isComplex) {
        for (keel::usize j = 0; j < n; ++j)
            for (keel::i64 p = sd->c.col_ptr[j]; p < sd->c.col_ptr[j + 1u]; ++p)
                if (sd->c.row_idx[keel::as<keel::usize>(p)] < keel::as<keel::i64>(j))
                    return false;
    } else {
        for (keel::usize j = 0; j < n; ++j)
            for (keel::i64 p = sd->d.col_ptr[j]; p < sd->d.col_ptr[j + 1u]; ++p)
                if (sd->d.row_idx[keel::as<keel::usize>(p)] < keel::as<keel::i64>(j))
                    return false;
    }
    return true;
}

bool sparseIsTriu(const Value &a)
{
    const SparseData *sd = SparseValueAccess::constData(a);
    const keel::usize n = a.dims().cols();
    if (sd->isLogical) {
        for (keel::usize j = 0; j < n; ++j)
            for (keel::i64 p = sd->l.col_ptr[j]; p < sd->l.col_ptr[j + 1u]; ++p)
                if (sd->l.row_idx[keel::as<keel::usize>(p)] > keel::as<keel::i64>(j) &&
                    sd->l.values[keel::as<keel::usize>(p)] != 0)
                    return false;
    } else if (sd->isComplex) {
        for (keel::usize j = 0; j < n; ++j)
            for (keel::i64 p = sd->c.col_ptr[j]; p < sd->c.col_ptr[j + 1u]; ++p)
                if (sd->c.row_idx[keel::as<keel::usize>(p)] > keel::as<keel::i64>(j))
                    return false;
    } else {
        for (keel::usize j = 0; j < n; ++j)
            for (keel::i64 p = sd->d.col_ptr[j]; p < sd->d.col_ptr[j + 1u]; ++p)
                if (sd->d.row_idx[keel::as<keel::usize>(p)] > keel::as<keel::i64>(j))
                    return false;
    }
    return true;
}

bool sparseIsDiag(const Value &a)
{
    return sparseIsTril(a) && sparseIsTriu(a);
}

} // namespace numkit
