#include <numkit/value/sparse_ops.hpp>

#include <keel/math.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>

namespace numkit {
namespace {

keel::Allocator *pickAlloc(keel::Allocator *a) noexcept
{
    return a ? a : keel::default_allocator();
}

keel::usize checkNonnegSize(const Value &v, const char *fn, keel::usize pos, const char *arg)
{
    keel::f64 dv = argcheck::expectedReal(v, keel::as<keel::i32>(pos), arg, fn);
    if (!v.isScalar() || !keel::is_finite(dv) || dv < 0.0 || dv != keel::floor(dv))
        throw Error("Size must be a nonnegative integer scalar.", 0, 0, fn, "", "numkit:badSize");
    return keel::as<keel::usize>(dv);
}

keel::i64 checkPositiveSub(keel::f64 dv, const char *fn)
{
    if (!keel::is_finite(dv) || dv < 1.0 || dv != keel::floor(dv))
        throw Error("Sparse subscripts must be positive integers.", 0, 0, fn, "", "numkit:badsubscript");
    return keel::as<keel::i64>(dv);
}

} // namespace

Value sparseBuildFromArgs(const Value *args, keel::usize nArgs, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (nArgs == 0u)
        throw Error("sparse requires at least 1 input argument.", 0, 0, "sparse", "", "numkit:minrhs");
    if (nArgs == 1u) {
        const Value &x = args[0];
        if (x.isSparse()) return x;
        if (x.isLogical()) return SparseValueAccess::makeLogical(SparseValueAccess::asLogical(x, a), 0u, a);
        if (x.isComplex()) return SparseValueAccess::makeComplex(SparseValueAccess::asComplex(x, a), 0u, a);
        return SparseValueAccess::makeDouble(SparseValueAccess::asDouble(x, a), 0u, a);
    }
    if (nArgs == 2u) {
        keel::usize m = checkNonnegSize(args[0], "sparse", 1u, "m");
        keel::usize n = checkNonnegSize(args[1], "sparse", 2u, "n");
        return SparseValueAccess::makeDouble(keel::sparse::SparseMatrix<keel::f64>(m, n, a), 0u, a);
    }
    if (nArgs != 3u && nArgs != 5u && nArgs != 6u)
        throw Error("sparse expects 1, 2, 3, 5, or 6 arguments.", 0, 0, "sparse", "", "numkit:sparse:nargin");

    const Value &iv = args[0], &jv = args[1], &vv = args[2];
    const keel::usize ni = iv.numel(), nj = jv.numel(), nv = vv.numel();
    keel::usize len = 0u;
    if (ni == 0u || nj == 0u || nv == 0u) {
        if ((ni != 0u && !iv.isScalar()) || (nj != 0u && !jv.isScalar()) || (nv != 0u && !vv.isScalar()))
            throw Error("Index vectors must have matching lengths.", 0, 0, "sparse", "", "numkit:sparse:lengthMismatch");
        len = 0u;
    } else {
        len = keel::max(ni, keel::max(nj, nv));
        if ((ni != 1u && ni != len) || (nj != 1u && nj != len) || (nv != 1u && nv != len))
            throw Error("Vectors i, j, and s must be the same length.", 0, 0, "sparse", "", "numkit:sparse:lengthMismatch");
    }

    keel::ArenaTemp scratch = keel::get_scratch(a);
    auto iView = iv.viewDouble(scratch);
    auto jView = jv.viewDouble(scratch);

    keel::Array<keel::i64> rIdx(a), cIdx(a);
    rIdx.resize(len);
    cIdx.resize(len);
    keel::usize maxR = 0u, maxC = 0u;
    for (keel::usize k = 0; k < len; ++k) {
        keel::i64 r = checkPositiveSub(iView[ni == 1u ? 0u : k], "sparse") - 1;
        keel::i64 c = checkPositiveSub(jView[nj == 1u ? 0u : k], "sparse") - 1;
        rIdx[k] = r;
        cIdx[k] = c;
        if (keel::as<keel::usize>(r + 1) > maxR) maxR = keel::as<keel::usize>(r + 1);
        if (keel::as<keel::usize>(c + 1) > maxC) maxC = keel::as<keel::usize>(c + 1);
    }

    keel::usize m = maxR, n = maxC, nzmax = 0u;
    if (nArgs >= 5u) {
        m = checkNonnegSize(args[3], "sparse", 4u, "m");
        n = checkNonnegSize(args[4], "sparse", 5u, "n");
        if (maxR > m || maxC > n)
            throw Error("Index exceeds matrix dimensions.", 0, 0, "sparse", "", "numkit:sparse:indexOutOfRange");
    }
    if (nArgs == 6u)
        nzmax = checkNonnegSize(args[5], "sparse", 6u, "nzmax");

    if (vv.isLogical()) {
        auto vView = vv.viewLogicalBytes(scratch);
        keel::Array<keel::u8> vals(a);
        vals.resize(len);
        for (keel::usize k = 0; k < len; ++k)
            vals[k] = vView[nv == 1u ? 0u : k] != 0u ? 1 : 0;
        return SparseValueAccess::makeLogical(
            SparseValueAccess::triplets<keel::u8>(m, n, rIdx.as_ref(), cIdx.as_ref(), vals.as_ref(), a, "sparse"), nzmax, a);
    }
    if (vv.isComplex()) {
        auto vView = vv.viewComplex(scratch);
        keel::Array<keel::c64> vals(a);
        vals.resize(len);
        for (keel::usize k = 0; k < len; ++k)
            vals[k] = vView[nv == 1u ? 0u : k];
        return SparseValueAccess::makeComplex(
            SparseValueAccess::triplets<keel::c64>(m, n, rIdx.as_ref(), cIdx.as_ref(), vals.as_ref(), a, "sparse"), nzmax, a);
    }
    auto vView = vv.viewDouble(scratch);
    keel::Array<keel::f64> vals(a);
    vals.resize(len);
    for (keel::usize k = 0; k < len; ++k)
        vals[k] = vView[nv == 1u ? 0u : k];
    return SparseValueAccess::makeDouble(
        SparseValueAccess::triplets<keel::f64>(m, n, rIdx.as_ref(), cIdx.as_ref(), vals.as_ref(), a, "sparse"), nzmax, a);
}

void sparseSpdiags(const Value *args, keel::usize nArgs, Value *outs, keel::usize nOuts, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (nArgs == 0u || nArgs > 4u)
        throw Error("spdiags expects 1 to 4 input arguments.", 0, 0, "spdiags", "", "numkit:spdiags:nargin");

    keel::ArenaTemp scratch = keel::get_scratch(a);
    if (nArgs == 1u || nArgs == 2u) {
        const Value &A = args[0];
        const keel::usize m = A.dims().rows(), n = A.dims().cols();
        const keel::usize bRows = keel::min(m, n);
        keel::Array<keel::i64> diags(a);
        if (nArgs == 2u) {
            auto dv = args[1].viewDouble(scratch);
            for (keel::usize k = 0; k < dv.size(); ++k)
                diags.push_back(keel::as<keel::i64>(keel::round_i32(dv[k])));
        } else {
            const keel::i64 minD = -keel::as<keel::i64>(m) + 1;
            const keel::i64 maxD = keel::as<keel::i64>(n) - 1;
            keel::ArrayRef<keel::c64> ac = A.isSparse() ? keel::ArrayRef<keel::c64>{} : A.viewComplex(scratch);
            for (keel::i64 d = minD; d <= maxD; ++d) {
                keel::i64 i0 = d < 0 ? -d : 0;
                keel::i64 i1 = keel::min(keel::as<keel::i64>(m) - 1, keel::as<keel::i64>(n) - 1 - d);
                bool anyNz = false;
                for (keel::i64 i = i0; i <= i1 && !anyNz; ++i) {
                    keel::c64 z = A.isSparse()
                        ? SparseValueAccess::elemComplex(A, keel::as<keel::usize>(i), keel::as<keel::usize>(i + d))
                        : ac[keel::as<keel::usize>(i) + keel::as<keel::usize>(i + d) * m];
                    if (z.real() != 0.0 || z.imag() != 0.0) anyNz = true;
                }
                if (anyNz) diags.push_back(d);
            }
        }
        const keel::usize nd = diags.size();
        if (A.isComplex()) {
            keel::ArrayRef<keel::c64> ac = A.isSparse() ? keel::ArrayRef<keel::c64>{} : A.viewComplex(scratch);
            Value B = Value::matrix(bRows, nd, ValueType::COMPLEX, a);
            keel::c64 *bd = B.complexDataMut();
            for (keel::usize dc = 0; dc < nd; ++dc) {
                keel::i64 d = diags[dc];
                keel::i64 i0 = d < 0 ? -d : 0;
                keel::i64 i1 = keel::min(keel::as<keel::i64>(m) - 1, keel::as<keel::i64>(n) - 1 - d);
                for (keel::i64 i = i0; i <= i1; ++i) {
                    keel::i64 j = i + d;
                    keel::usize rb = keel::as<keel::usize>(m >= n ? j : i);
                    bd[rb + dc * bRows] = A.isSparse()
                        ? SparseValueAccess::elemComplex(A, keel::as<keel::usize>(i), keel::as<keel::usize>(j))
                        : ac[keel::as<keel::usize>(i) + keel::as<keel::usize>(j) * m];
                }
            }
            if (nOuts >= 1u) outs[0] = B;
        } else {
            keel::ArrayRef<keel::f64> ad = A.isSparse() ? keel::ArrayRef<keel::f64>{} : A.viewDouble(scratch);
            Value B = Value::matrix(bRows, nd, ValueType::DOUBLE, a);
            keel::f64 *bd = B.doubleDataMut();
            for (keel::usize dc = 0; dc < nd; ++dc) {
                keel::i64 d = diags[dc];
                keel::i64 i0 = d < 0 ? -d : 0;
                keel::i64 i1 = keel::min(keel::as<keel::i64>(m) - 1, keel::as<keel::i64>(n) - 1 - d);
                for (keel::i64 i = i0; i <= i1; ++i) {
                    keel::i64 j = i + d;
                    keel::usize rb = keel::as<keel::usize>(m >= n ? j : i);
                    bd[rb + dc * bRows] = A.isSparse()
                        ? SparseValueAccess::elemDouble(A, keel::as<keel::usize>(i), keel::as<keel::usize>(j))
                        : ad[keel::as<keel::usize>(i) + keel::as<keel::usize>(j) * m];
                }
            }
            if (nOuts >= 1u) outs[0] = B;
        }
        if (nOuts >= 2u) {
            Value dOut = Value::matrix(nd, 1u, ValueType::DOUBLE, a);
            keel::f64 *dd = dOut.doubleDataMut();
            for (keel::usize k = 0; k < nd; ++k) dd[k] = keel::as<keel::f64>(diags[k]);
            outs[1] = dOut;
        }
        return;
    }

    const Value &B = args[0];
    auto dv = args[1].viewDouble(scratch);
    keel::Array<keel::i64> diags(a);
    for (keel::usize k = 0; k < dv.size(); ++k)
        diags.push_back(keel::as<keel::i64>(keel::round_i32(dv[k])));

    if (nArgs == 4u) {
        keel::usize m = checkNonnegSize(args[2], "spdiags", 3u, "m");
        keel::usize n = checkNonnegSize(args[3], "spdiags", 4u, "n");
        const keel::usize bm = B.dims().rows(), bn = B.dims().cols();
        if (B.isComplex()) {
            auto bv = B.viewComplex(scratch);
            outs[0] = SparseValueAccess::makeComplex(
                SparseValueAccess::unwrap(
                    keel::sparse::from_diags(bv.data(), bm, bn, keel::ArrayRef<keel::i64>(diags.data(), diags.size()), m, n, a), "spdiags"), 0u, a);
        } else {
            auto bv = B.viewDouble(scratch);
            outs[0] = SparseValueAccess::makeDouble(
                SparseValueAccess::unwrap(
                    keel::sparse::from_diags(bv.data(), bm, bn, keel::ArrayRef<keel::i64>(diags.data(), diags.size()), m, n, a), "spdiags"), 0u, a);
        }
        return;
    }

    const Value &A = args[2];
    const keel::usize m = A.dims().rows(), n = A.dims().cols();
    const keel::usize bm = B.dims().rows(), bn = B.dims().cols();
    const bool anyComplex = A.isComplex() || B.isComplex();
    Value sparseNew = anyComplex
        ? SparseValueAccess::makeComplex(
              SparseValueAccess::unwrap(
                  keel::sparse::from_diags(B.viewComplex(scratch).data(), bm, bn,
                                           keel::ArrayRef<keel::i64>(diags.data(), diags.size()), m, n, a), "spdiags"), 0u, a)
        : SparseValueAccess::makeDouble(
              SparseValueAccess::unwrap(
                  keel::sparse::from_diags(B.viewDouble(scratch).data(), bm, bn,
                                           keel::ArrayRef<keel::i64>(diags.data(), diags.size()), m, n, a), "spdiags"), 0u, a);

    keel::Array<keel::i64> rTri(a), cTri(a);
    keel::Array<keel::c64> vTri(a);
    keel::ArrayRef<keel::c64> ac = A.isSparse() ? keel::ArrayRef<keel::c64>{} : A.viewComplex(scratch);
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = 0; i < m; ++i) {
            keel::i64 diff = keel::as<keel::i64>(j) - keel::as<keel::i64>(i);
            bool inD = false;
            for (keel::usize dk = 0; dk < diags.size(); ++dk)
                if (diags[dk] == diff) { inD = true; break; }
            keel::c64 val = inD ? SparseValueAccess::elemComplex(sparseNew, i, j)
                                : (A.isSparse() ? SparseValueAccess::elemComplex(A, i, j) : ac[i + j * m]);
            if (val.real() != 0.0 || val.imag() != 0.0) {
                rTri.push_back(keel::as<keel::i64>(i));
                cTri.push_back(keel::as<keel::i64>(j));
                vTri.push_back(val);
            }
        }
    }
    outs[0] = SparseValueAccess::buildFromTripletArrays(m, n, false, anyComplex, rTri, cTri, vTri, a);
}

Value sparseIchol(const Value &A, const Value & /*opts*/, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (A.dims().rows() != A.dims().cols())
        throw Error("ichol: input matrix must be square.", 0, 0, "ichol", "", "numkit:ichol:notSquare");
    const keel::usize n = A.dims().rows();
    if (A.isComplex()) {
        auto L = keel::sparse::tril(SparseValueAccess::asComplex(A, a), 0, a);
        for (keel::usize j = 0; j < n; ++j) {
            keel::c64 diag(0.0, 0.0);
            for (keel::i64 p = L.col_ptr[j]; p < L.col_ptr[j + 1u]; ++p)
                if (L.row_idx[keel::as<keel::usize>(p)] == keel::as<keel::i64>(j))
                    diag = L.values[keel::as<keel::usize>(p)];
            if (diag.real() <= 0.0)
                throw Error("ichol: nonpositive pivot encountered.", 0, 0, "ichol", "", "numkit:ichol:notPosDef");
            keel::f64 d = keel::sqrt(diag.real());
            for (keel::i64 p = L.col_ptr[j]; p < L.col_ptr[j + 1u]; ++p)
                L.values[keel::as<keel::usize>(p)] /= d;
        }
        return SparseValueAccess::makeComplex(keel::move(L), 0u, a);
    }
    auto L = keel::sparse::tril(SparseValueAccess::asDouble(A, a), 0, a);
    for (keel::usize j = 0; j < n; ++j) {
        keel::f64 diag = 0.0;
        for (keel::i64 p = L.col_ptr[j]; p < L.col_ptr[j + 1u]; ++p)
            if (L.row_idx[keel::as<keel::usize>(p)] == keel::as<keel::i64>(j))
                diag = L.values[keel::as<keel::usize>(p)];
        if (diag <= 0.0)
            throw Error("ichol: nonpositive pivot encountered.", 0, 0, "ichol", "", "numkit:ichol:notPosDef");
        keel::f64 invd = 1.0 / keel::sqrt(diag);
        for (keel::i64 p = L.col_ptr[j]; p < L.col_ptr[j + 1u]; ++p)
            L.values[keel::as<keel::usize>(p)] *= invd;
    }
    return SparseValueAccess::makeDouble(keel::move(L), 0u, a);
}

Value sparseEye(keel::usize m, keel::usize n, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    return SparseValueAccess::makeDouble(keel::sparse::eye<keel::f64>(m, n, a), 0u, a);
}

Value sparseOnesPattern(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (!v.isSparse())
        return SparseValueAccess::makeDouble(keel::sparse::ones_pattern(SparseValueAccess::asDouble(v, a), a), 0u, a);
    const SparseData *sd = SparseValueAccess::constData(v);
    if (sd->isLogical) return SparseValueAccess::makeDouble(keel::sparse::ones_pattern(sd->l, a), 0u, a);
    if (sd->isComplex) return SparseValueAccess::makeDouble(keel::sparse::ones_pattern(sd->c, a), 0u, a);
    return SparseValueAccess::makeDouble(keel::sparse::ones_pattern(sd->d, a), 0u, a);
}

Value sparseAlloc(keel::usize m, keel::usize n, keel::usize nzmax, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    return SparseValueAccess::makeDouble(keel::sparse::SparseMatrix<keel::f64>(m, n, a), nzmax, a);
}

Value sparseFromPatternAndValues(const Value &pattern, const Value &nzVals, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(pattern);
    const keel::usize nnzExpected = sparseCountNnz(pattern);
    if (nzVals.numel() != nnzExpected)
        throw Error("spfun: function must return a vector with the same number of elements as nonzeros.",
                    0, 0, "spfun", "", "numkit:spfun:outputLengthMismatch");
    keel::Array<keel::i64> ri(a), ci(a);
    ri.reserve(nnzExpected);
    ci.reserve(nnzExpected);
    const keel::usize cols = pattern.dims().cols();
    if (sd->isLogical) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->l.col_ptr[j]; p < sd->l.col_ptr[j + 1u]; ++p)
                if (sd->l.values[keel::as<keel::usize>(p)] != 0) {
                    ri.push_back(sd->l.row_idx[keel::as<keel::usize>(p)]);
                    ci.push_back(keel::as<keel::i64>(j));
                }
    } else if (sd->isComplex) {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->c.col_ptr[j]; p < sd->c.col_ptr[j + 1u]; ++p) {
                keel::c64 z = sd->c.values[keel::as<keel::usize>(p)];
                if (z.real() != 0.0 || z.imag() != 0.0) {
                    ri.push_back(sd->c.row_idx[keel::as<keel::usize>(p)]);
                    ci.push_back(keel::as<keel::i64>(j));
                }
            }
    } else {
        for (keel::usize j = 0; j < cols; ++j)
            for (keel::i64 p = sd->d.col_ptr[j]; p < sd->d.col_ptr[j + 1u]; ++p)
                if (sd->d.values[keel::as<keel::usize>(p)] != 0.0) {
                    ri.push_back(sd->d.row_idx[keel::as<keel::usize>(p)]);
                    ci.push_back(keel::as<keel::i64>(j));
                }
    }
    const keel::usize m = pattern.dims().rows(), n = pattern.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(a);
    if (nzVals.isComplex()) {
        auto cv = nzVals.viewComplex(scratch);
        return SparseValueAccess::makeComplex(
            SparseValueAccess::triplets<keel::c64>(m, n, ri.as_ref(), ci.as_ref(), cv, a, "spfun"), 0u, a);
    }
    auto dv = nzVals.viewDouble(scratch);
    return SparseValueAccess::makeDouble(
        SparseValueAccess::triplets<keel::f64>(m, n, ri.as_ref(), ci.as_ref(), dv, a, "spfun"), 0u, a);
}

Value sparseAccumarray(const Value &subs, const Value &val,
                       keel::usize outRows, keel::usize outCols,
                       keel::f64 fillVal, bool useMean, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (fillVal != 0.0) return Value();
    const keel::usize len = subs.dims().rows(), d = subs.dims().cols();
    if (d > 2u)
        throw Error("accumarray: sparse output must be 2-D", 0, 0, "accumarray", "", "numkit:accumarray:sparse");

    keel::ArenaTemp scratch = keel::get_scratch(a);
    auto sv = subs.viewDouble(scratch);
    keel::Array<keel::i64> ri(a), ci(a);
    ri.resize(len);
    ci.resize(len);
    for (keel::usize k = 0; k < len; ++k) {
        ri[k] = checkPositiveSub(sv[k], "accumarray") - 1;
        ci[k] = (d == 2u) ? (checkPositiveSub(sv[k + len], "accumarray") - 1) : 0;
    }

    const bool valScalar = val.isScalar();
    if (val.isComplex() && !useMean) {
        auto cv = val.viewComplex(scratch);
        keel::Array<keel::c64> vv(a);
        vv.resize(len);
        for (keel::usize k = 0; k < len; ++k) vv[k] = cv[valScalar ? 0u : k];
        return SparseValueAccess::makeComplex(
            SparseValueAccess::triplets<keel::c64>(outRows, outCols, ri.as_ref(), ci.as_ref(), vv.as_ref(), a, "accumarray"), 0u, a);
    }
    auto dv = val.viewDouble(scratch);
    keel::Array<keel::f64> vv(a);
    vv.resize(len);
    for (keel::usize k = 0; k < len; ++k) vv[k] = dv[valScalar ? 0u : k];
    auto sumMat = SparseValueAccess::triplets<keel::f64>(outRows, outCols, ri.as_ref(), ci.as_ref(), vv.as_ref(), a, "accumarray");
    if (useMean) {
        keel::Array<keel::f64> ones(a);
        ones.resize(len, 1.0);
        auto cntMat = SparseValueAccess::triplets<keel::f64>(outRows, outCols, ri.as_ref(), ci.as_ref(), ones.as_ref(), a, "accumarray");
        for (keel::usize j = 0; j < sumMat.cols; ++j) {
            keel::i64 ps = sumMat.col_ptr[j], es = sumMat.col_ptr[j + 1u];
            keel::i64 pc = cntMat.col_ptr[j], ec = cntMat.col_ptr[j + 1u];
            while (ps < es && pc < ec) {
                keel::i64 rs = sumMat.row_idx[keel::as<keel::usize>(ps)];
                keel::i64 rc = cntMat.row_idx[keel::as<keel::usize>(pc)];
                if (rs == rc) {
                    sumMat.values[keel::as<keel::usize>(ps)] /= cntMat.values[keel::as<keel::usize>(pc)];
                    ++ps; ++pc;
                } else if (rs < rc) ++ps;
                else ++pc;
            }
        }
    }
    return SparseValueAccess::makeDouble(keel::move(sumMat), 0u, a);
}

} // namespace numkit
