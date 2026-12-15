#include <numkit/value/sparse_ops.hpp>

#include <keel/math.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {
namespace {

keel::Allocator *pickAlloc(keel::Allocator *a) noexcept
{
    return a ? a : keel::default_allocator();
}

template <typename Fn>
auto withSparseDouble(const Value &v, keel::Allocator *scratchAlloc, Fn &&fn)
{
    if (v.isSparse()) {
        const SparseData *sd = SparseValueAccess::constData(v);
        if (!sd->isLogical() && !sd->isComplex())
            return fn(sd->doubleMat());
    }
    return fn(SparseValueAccess::asDouble(v, scratchAlloc));
}

template <typename Fn>
auto withSparseComplex(const Value &v, keel::Allocator *scratchAlloc, Fn &&fn)
{
    if (v.isSparse()) {
        const SparseData *sd = SparseValueAccess::constData(v);
        if (sd->isComplex())
            return fn(sd->complexMat());
    }
    return fn(SparseValueAccess::asComplex(v, scratchAlloc));
}

Value wrapKeelSparse(keel::sparse::SparseMatrix<keel::u8> m, keel::Allocator *a)
{
    return SparseValueAccess::makeLogical(keel::move(m), 0u, a);
}

Value wrapKeelSparse(keel::sparse::SparseMatrix<keel::c64> m, keel::Allocator *a)
{
    return SparseValueAccess::makeComplex(keel::move(m), 0u, a);
}

Value wrapKeelSparse(keel::sparse::SparseMatrix<keel::f64> m, keel::Allocator *a)
{
    return SparseValueAccess::makeDouble(keel::move(m), 0u, a);
}

Value buildPermVector1(keel::ArrayRef<keel::i64> perm, bool rowVec, keel::Allocator *a)
{
    const keel::usize n = perm.size();
    Value out = Value::matrix(rowVec ? 1u : n, rowVec ? n : 1u, ValueType::DOUBLE, a);
    keel::f64 *dst = out.dataMut<keel::f64>();
    for (keel::usize k = 0; k < n; ++k)
        dst[k] = keel::as<keel::f64>(perm[k] + 1);
    return out;
}

template <typename T>
void runCholOrd(const keel::sparse::SparseMatrix<T> &mat, bool lower, bool vectorPerm,
                keel::usize &outFailPos, Value &outR, Value &outP, keel::Allocator *mr)
{
    const keel::usize n = mat.rows;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::i64> perm(sa);
    keel::sparse::amd_order(mat, perm, sa);
    auto ap = keel::sparse::permute_sym(mat, perm.as_ref(), sa);
    auto res = keel::sparse::chol(ap, lower, mr);
    if (!res.is_ok())
        throw Error("chol: sparse Cholesky failed.", 0, 0, "chol", "", "numkit:chol:failed");
    outFailPos = res->fail_pos;
    outR = wrapKeelSparse(keel::move(res->R), mr);
    outP = vectorPerm
        ? buildPermVector1(perm.as_ref(), true, mr)
        : SparseValueAccess::makeDouble(keel::sparse::perm_matrix<keel::f64>(n, perm.as_ref(), false, mr), 0u, mr);
}

template <typename T>
void runLu(const keel::sparse::SparseMatrix<T> &mat, keel::usize nargout,
           Value &outL, Value &outU, Value &outP, Value &outQ,
           bool vectorPerm, keel::Allocator *mr, Value *outD)
{
    const keel::usize m = mat.rows, n = mat.cols;
    const bool useColOrder = (nargout >= 4u);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();

    keel::sparse::SparseMatrix<T> scaledStorage(sa);
    const keel::sparse::SparseMatrix<T> *matPtr = &mat;
    if (nargout >= 5u && outD != nullptr) {
        keel::sparse::SparseMatrix<keel::f64> dMat;
        scaledStorage = keel::sparse::row_equilibrate(mat, dMat, mr);
        *outD = SparseValueAccess::makeDouble(keel::move(dMat), 0u, mr);
        matPtr = &scaledStorage;
    }

    auto res = keel::sparse::lu(*matPtr, useColOrder, mr);
    if (!res.is_ok())
        throw Error("lu: sparse LU failed.", 0, 0, "lu", "", "numkit:lu:failed");

    auto P = keel::sparse::perm_matrix<keel::f64>(m, res->p.as_ref(), true, (nargout <= 2u) ? sa : mr);
    if (nargout <= 2u) {
        auto Pt = keel::sparse::transpose(P, false, sa);
        if constexpr (keel::IsSame<T, keel::c64>) {
            auto PtC = keel::sparse::cast<keel::c64>(Pt, sa);
            outL = wrapKeelSparse(SparseValueAccess::unwrap(keel::sparse::spgemm(PtC, res->L, mr), "lu"), mr);
        } else {
            outL = wrapKeelSparse(SparseValueAccess::unwrap(keel::sparse::spgemm(Pt, res->L, mr), "lu"), mr);
        }
        outU = wrapKeelSparse(keel::move(res->U), mr);
        return;
    }
    outL = wrapKeelSparse(keel::move(res->L), mr);
    outU = wrapKeelSparse(keel::move(res->U), mr);
    outP = vectorPerm ? buildPermVector1(res->p.as_ref(), true, mr)
                      : SparseValueAccess::makeDouble(keel::move(P), 0u, mr);
    if (nargout >= 4u)
        outQ = vectorPerm ? buildPermVector1(res->q.as_ref(), true, mr)
                          : SparseValueAccess::makeDouble(
                                keel::sparse::perm_matrix<keel::f64>(n, res->q.as_ref(), false, mr), 0u, mr);
}

template <typename T>
void runQr(const keel::sparse::SparseMatrix<T> &mat, keel::usize nargout,
           Value &outQ, Value &outR, Value &outE, bool econ, keel::Allocator *mr)
{
    const bool needQ = (nargout >= 2u);
    const keel::usize m = mat.rows, n = mat.cols;
    const keel::usize k = econ ? keel::min(m, n) : m;
    auto res = keel::sparse::qr(mat, needQ, mr);
    if (!res.is_ok())
        throw Error("qr: sparse QR failed.", 0, 0, "qr", "", "numkit:qr:failed");
    if (nargout <= 1u) {
        outQ = wrapKeelSparse(econ ? keel::sparse::slice_leading(res->R, k, n, mr) : keel::move(res->R), mr);
        return;
    }
    outQ = wrapKeelSparse(econ ? keel::sparse::slice_leading(res->Q, m, k, mr) : keel::move(res->Q), mr);
    outR = wrapKeelSparse(econ ? keel::sparse::slice_leading(res->R, k, n, mr) : keel::move(res->R), mr);
    if (nargout >= 3u)
        outE = SparseValueAccess::makeDouble(keel::sparse::eye<keel::f64>(n, n, mr), 0u, mr);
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
        return (a.isSparse() && b.isSparse()) ? empty : toFull(empty, mr);
    }
    if (a.isScalar())
        return sparseBinary(a, b, SparseBinaryOp::TIMES, mr);
    if (b.isScalar())
        return sparseBinary(a, b, SparseBinaryOp::TIMES, mr);

    if (a.dims().cols() != b.dims().rows())
        throw Error("Incorrect dimensions for matrix multiplication.",
                    0, 0, "mtimes", "", "numkit:innerdim");

    const bool anyComplex = a.isComplex() || b.isComplex();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    if (a.isSparse() && b.isSparse()) {
        if (anyComplex)
            return withSparseComplex(a, sa, [&](const auto &ma) {
                return withSparseComplex(b, sa, [&](const auto &mb) {
                    return SparseValueAccess::makeComplex(
                        SparseValueAccess::unwrap(keel::sparse::spgemm(ma, mb, mr), "mtimes"), 0u, mr);
                });
            });
        return withSparseDouble(a, sa, [&](const auto &ma) {
            return withSparseDouble(b, sa, [&](const auto &mb) {
                return SparseValueAccess::makeDouble(
                    SparseValueAccess::unwrap(keel::sparse::spgemm(ma, mb, mr), "mtimes"), 0u, mr);
            });
        });
    }

    const keel::usize m = a.dims().rows();
    const keel::usize n = b.dims().cols();
    if (a.isSparse()) {
        if (anyComplex) {
            auto bv = coerce::viewComplex(b, scratch);
            Value out = Value::matrix(m, n, ValueType::COMPLEX, mr);
            withSparseComplex(a, sa, [&](const auto &ma) {
                keel::sparse::spmm_dense(ma, bv.data(), n, b.dims().rows(), out.dataMut<keel::c64>(), m);
            });
            return out;
        }
        auto bv = coerce::viewDouble(b, scratch);
        Value out = Value::matrix(m, n, ValueType::DOUBLE, mr);
        withSparseDouble(a, sa, [&](const auto &ma) {
            keel::sparse::spmm_dense(ma, bv.data(), n, b.dims().rows(), out.dataMut<keel::f64>(), m);
        });
        return out;
    }

    // Full * Sparse = (Sparse^T * Full^T)^T using non-conjugate transpose.
    Value bt = sparseTranspose(b, false, mr);
    Value at = Value::matrix(a.dims().cols(), a.dims().rows(),
                             anyComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    if (anyComplex) {
        auto av = coerce::viewComplex(a, scratch);
        keel::c64 *atp = at.dataMut<keel::c64>();
        for (keel::usize j = 0; j < a.dims().cols(); ++j)
            for (keel::usize i = 0; i < a.dims().rows(); ++i)
                atp[j + i * a.dims().cols()] = av[i + j * a.dims().rows()];
    } else {
        auto av = coerce::viewDouble(a, scratch);
        keel::f64 *atp = at.dataMut<keel::f64>();
        for (keel::usize j = 0; j < a.dims().cols(); ++j)
            for (keel::usize i = 0; i < a.dims().rows(); ++i)
                atp[j + i * a.dims().cols()] = av[i + j * a.dims().rows()];
    }
    Value prodT = sparseMtimes(bt, at, mr);
    Value out = Value::matrix(m, n, anyComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    if (anyComplex) {
        const keel::c64 *sp = prodT.data<keel::c64>();
        keel::c64 *dp = out.dataMut<keel::c64>();
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                dp[i + j * m] = sp[j + i * n];
    } else {
        const keel::f64 *sp = prodT.data<keel::f64>();
        keel::f64 *dp = out.dataMut<keel::f64>();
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
    keel::Allocator *sa = scratch.allocator();
    if (anyComplex) {
        Value bDense = b.isSparse() ? toFull(b, sa) : b;
        auto bv = coerce::viewComplex(bDense, scratch);
        Value out = Value::matrix(n, rhsCols, ValueType::COMPLEX, mr);
        if (n > 0u && rhsCols > 0u) {
            auto r = withSparseComplex(a, sa, [&](const auto &ma) {
                return keel::sparse::solve(ma, bv.data(), rhsCols, a.dims().rows(), out.dataMut<keel::c64>(), n, mr);
            });
            if (!r.is_ok())
                throw Error("Matrix is singular to working precision.", 0, 0, "mldivide", "", "numkit:singularMatrix");
        }
        return keepSparseOut ? SparseValueAccess::makeComplex(SparseValueAccess::asComplex(out, mr), 0u, mr) : out;
    }

    Value bDense = b.isSparse() ? toFull(b, sa) : b;
    auto bv = coerce::viewDouble(bDense, scratch);
    Value out = Value::matrix(n, rhsCols, ValueType::DOUBLE, mr);
    if (n > 0u && rhsCols > 0u) {
        auto r = withSparseDouble(a, sa, [&](const auto &ma) {
            return keel::sparse::solve(ma, bv.data(), rhsCols, a.dims().rows(), out.dataMut<keel::f64>(), n, mr);
        });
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
            auto av = coerce::viewComplex(a, scratch);
            keel::c64 *dst = aDenseConj.dataMut<keel::c64>();
            for (keel::usize j = 0; j < a.dims().cols(); ++j)
                for (keel::usize i = 0; i < a.dims().rows(); ++i)
                    dst[j + i * a.dims().cols()] = keel::conj(av[i + j * a.dims().rows()]);
        } else {
            auto av = coerce::viewDouble(a, scratch);
            keel::f64 *dst = aDenseConj.dataMut<keel::f64>();
            for (keel::usize j = 0; j < a.dims().cols(); ++j)
                for (keel::usize i = 0; i < a.dims().rows(); ++i)
                    dst[j + i * a.dims().cols()] = av[i + j * a.dims().rows()];
        }
        Value y = sparseMldivide(bt, aDenseConj, mr);
        const keel::usize yr = y.dims().rows(), yc = y.dims().cols();
        Value out = Value::matrix(yc, yr, y.type(), mr);
        if (y.isComplex()) {
            const keel::c64 *sp = y.data<keel::c64>();
            keel::c64 *dp = out.dataMut<keel::c64>();
            for (keel::usize j = 0; j < yc; ++j)
                for (keel::usize i = 0; i < yr; ++i)
                    dp[j + i * yc] = keel::conj(sp[i + j * yr]);
        } else {
            const keel::f64 *sp = y.data<keel::f64>();
            keel::f64 *dp = out.dataMut<keel::f64>();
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
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto run = [&](const auto &mat) {
        auto res = keel::sparse::chol(mat, lower, mr);
        if (!res.is_ok())
            throw Error("chol: sparse Cholesky failed.", 0, 0, "chol", "", "numkit:chol:failed");
        outFailPos = res->fail_pos;
        return wrapKeelSparse(keel::move(res->R), mr);
    };
    if (a.isComplex())
        return withSparseComplex(a, scratch.allocator(), run);
    return withSparseDouble(a, scratch.allocator(), run);
}

void sparseCholOrd(const Value &a, bool lower, bool vectorPerm,
                   keel::usize &outFailPos, Value &outR, Value &outP,
                   keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    outFailPos = 0u;
    if (a.dims().rows() != a.dims().cols())
        throw Error("chol: matrix must be square.", 0, 0, "chol", "", "numkit:chol:notSquare");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) {
        withSparseComplex(a, scratch.allocator(), [&](const auto &mat) {
            runCholOrd(mat, lower, vectorPerm, outFailPos, outR, outP, mr);
        });
        return;
    }
    withSparseDouble(a, scratch.allocator(), [&](const auto &mat) {
        runCholOrd(mat, lower, vectorPerm, outFailPos, outR, outP, mr);
    });
}

void sparseLu(const Value &a, keel::usize nargout,
              Value &outL, Value &outU, Value &outP, Value &outQ,
              bool vectorPerm, keel::Allocator *alloc, Value *outD)
{
    keel::Allocator *mr = pickAlloc(alloc);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) {
        withSparseComplex(a, scratch.allocator(), [&](const auto &mat) {
            runLu(mat, nargout, outL, outU, outP, outQ, vectorPerm, mr, outD);
        });
        return;
    }
    withSparseDouble(a, scratch.allocator(), [&](const auto &mat) {
        runLu(mat, nargout, outL, outU, outP, outQ, vectorPerm, mr, outD);
    });
}

void sparseQr(const Value &a, keel::usize nargout,
              Value &outQ, Value &outR, Value &outE,
              bool /*vectorPerm*/, bool econ, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) {
        withSparseComplex(a, scratch.allocator(), [&](const auto &mat) {
            runQr(mat, nargout, outQ, outR, outE, econ, mr);
        });
        return;
    }
    withSparseDouble(a, scratch.allocator(), [&](const auto &mat) {
        runQr(mat, nargout, outQ, outR, outE, econ, mr);
    });
}

Value sparseKron(const Value &a, const Value &b, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    if (a.isComplex() || b.isComplex())
        return withSparseComplex(a, sa, [&](const auto &ma) {
            return withSparseComplex(b, sa, [&](const auto &mb) {
                return SparseValueAccess::makeComplex(keel::sparse::kron(ma, mb, mr), 0u, mr);
            });
        });
    return withSparseDouble(a, sa, [&](const auto &ma) {
        return withSparseDouble(b, sa, [&](const auto &mb) {
            return SparseValueAccess::makeDouble(keel::sparse::kron(ma, mb, mr), 0u, mr);
        });
    });
}

Value sparseTril(const Value &a, keel::i64 k, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(a);
    if (sd && sd->isLogical())
        return SparseValueAccess::makeLogical(keel::sparse::tril(sd->logicalMat(), k, mr), 0u, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex())
        return withSparseComplex(a, scratch.allocator(), [&](const auto &ma) {
            return SparseValueAccess::makeComplex(keel::sparse::tril(ma, k, mr), 0u, mr);
        });
    return withSparseDouble(a, scratch.allocator(), [&](const auto &ma) {
        return SparseValueAccess::makeDouble(keel::sparse::tril(ma, k, mr), 0u, mr);
    });
}

Value sparseTriu(const Value &a, keel::i64 k, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(a);
    if (sd && sd->isLogical())
        return SparseValueAccess::makeLogical(keel::sparse::triu(sd->logicalMat(), k, mr), 0u, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex())
        return withSparseComplex(a, scratch.allocator(), [&](const auto &ma) {
            return SparseValueAccess::makeComplex(keel::sparse::triu(ma, k, mr), 0u, mr);
        });
    return withSparseDouble(a, scratch.allocator(), [&](const auto &ma) {
        return SparseValueAccess::makeDouble(keel::sparse::triu(ma, k, mr), 0u, mr);
    });
}

Value sparseDiag(const Value &a, keel::i64 k, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(a);
    const keel::usize r = a.dims().rows(), c = a.dims().cols();
    if (r == 0u && c == 0u) {
        if (sd && sd->isLogical())
            return SparseValueAccess::makeLogical(keel::sparse::SparseMatrix<keel::u8>(0u, 0u, mr), 0u, mr);
        if (a.isComplex()) {
            Value z = SparseValueAccess::makeComplex(keel::sparse::SparseMatrix<keel::c64>(0u, 0u, mr), 0u, mr);
            return (sd && sd->isSingle) ? SparseValueAccess::toSingle(z, mr) : z;
        }
        Value z = SparseValueAccess::makeDouble(keel::sparse::SparseMatrix<keel::f64>(0u, 0u, mr), 0u, mr);
        return (sd && sd->isSingle) ? SparseValueAccess::toSingle(z, mr) : z;
    }
    const bool isVec = a.dims().isVector();
    auto dispatchDiag = [&](const auto &mat) {
        return wrapKeelSparse(isVec ? keel::sparse::diag_from_sparse_vec(mat, k, mr)
                                    : keel::sparse::diag_extract(mat, k, mr), mr);
    };
    if (sd) {
        if (sd->isLogical()) return dispatchDiag(sd->logicalMat());
        if (sd->isComplex()) return dispatchDiag(sd->complexMat());
        return dispatchDiag(sd->doubleMat());
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isComplex()) return dispatchDiag(SparseValueAccess::asComplex(a, scratch.allocator()));
    return dispatchDiag(SparseValueAccess::asDouble(a, scratch.allocator()));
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

    const keel::usize m = a.dims().rows(), n = a.dims().cols();
    if (m == 0u || n == 0u)
        return 0.0;

    keel::sparse::NormKind kind = keel::sparse::NormKind::VectorP;
    if (isFro) kind = keel::sparse::NormKind::Frobenius;
    else if (isInf) kind = keel::sparse::NormKind::Inf;
    else if (pVal == 1.0) kind = keel::sparse::NormKind::One;
    else if (!a.dims().isVector())
        throw Error("norm: sparse 2-norm for 2D matrices is not implemented; use normest or norm(S,'fro').",
                    0, 0, "norm", "", "numkit:norm:sparse2Norm");

    if (const SparseData *sd = SparseValueAccess::constData(a)) {
        if (sd->isLogical()) return keel::sparse::norm(sd->logicalMat(), kind, pVal, nullptr);
        if (sd->isComplex()) return keel::sparse::norm(sd->complexMat(), kind, pVal, nullptr);
        return keel::sparse::norm(sd->doubleMat(), kind, pVal, nullptr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    if (a.isComplex())
        return keel::sparse::norm(SparseValueAccess::asComplex(a, scratch.allocator()), kind, pVal, nullptr);
    return keel::sparse::norm(SparseValueAccess::asDouble(a, scratch.allocator()), kind, pVal, nullptr);
}

bool sparseIsSymmetric(const Value &a, bool skew)
{
    if (a.dims().rows() != a.dims().cols())
        return false;
    const SparseData *sd = SparseValueAccess::constData(a);
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    if (!skew) {
        if (a.isComplex())
            return withSparseComplex(a, scratch.allocator(), [](const auto &m) {
                return keel::sparse::is_hermitian_or_symmetric(m, false);
            });
        return withSparseDouble(a, scratch.allocator(), [](const auto &m) {
            return keel::sparse::is_hermitian_or_symmetric(m, false);
        });
    }
    if (sd && sd->isLogical())
        return keel::sparse::is_skew_hermitian_or_symmetric(sd->logicalMat(), false);
    if (a.isComplex())
        return withSparseComplex(a, scratch.allocator(), [](const auto &m) {
            return keel::sparse::is_skew_hermitian_or_symmetric(m, false);
        });
    return withSparseDouble(a, scratch.allocator(), [](const auto &m) {
        return keel::sparse::is_skew_hermitian_or_symmetric(m, false);
    });
}

bool sparseIsHermitian(const Value &a, bool skew)
{
    if (a.dims().rows() != a.dims().cols())
        return false;
    const SparseData *sd = SparseValueAccess::constData(a);
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    if (!skew) {
        if (a.isComplex())
            return withSparseComplex(a, scratch.allocator(), [](const auto &m) {
                return keel::sparse::is_hermitian_or_symmetric(m, true);
            });
        return withSparseDouble(a, scratch.allocator(), [](const auto &m) {
            return keel::sparse::is_hermitian_or_symmetric(m, false);
        });
    }
    if (sd && sd->isLogical())
        return keel::sparse::is_skew_hermitian_or_symmetric(sd->logicalMat(), true);
    if (a.isComplex())
        return withSparseComplex(a, scratch.allocator(), [](const auto &m) {
            return keel::sparse::is_skew_hermitian_or_symmetric(m, true);
        });
    return withSparseDouble(a, scratch.allocator(), [](const auto &m) {
        return keel::sparse::is_skew_hermitian_or_symmetric(m, true);
    });
}

bool sparseIsTril(const Value &a)
{
    const SparseData *sd = SparseValueAccess::constData(a);
    if (sd->isLogical()) return keel::sparse::is_tril(sd->logicalMat());
    if (sd->isComplex()) return keel::sparse::is_tril(sd->complexMat());
    return keel::sparse::is_tril(sd->doubleMat());
}

bool sparseIsTriu(const Value &a)
{
    const SparseData *sd = SparseValueAccess::constData(a);
    if (sd->isLogical()) return keel::sparse::is_triu(sd->logicalMat());
    if (sd->isComplex()) return keel::sparse::is_triu(sd->complexMat());
    return keel::sparse::is_triu(sd->doubleMat());
}

bool sparseIsDiag(const Value &a)
{
    return sparseIsTril(a) && sparseIsTriu(a);
}

} // namespace numkit
