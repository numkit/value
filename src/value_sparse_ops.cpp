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
        if (bn != diags.size())
            throw Error("spdiags: number of columns of B must equal length of d.",
                        0, 0, "spdiags", "", "numkit:spdiags:colMismatch");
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
    if (bn != diags.size())
        throw Error("spdiags: number of columns of B must equal length of d.",
                    0, 0, "spdiags", "", "numkit:spdiags:colMismatch");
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

namespace {
template <typename T>
Value sparseIcholImpl(const keel::sparse::SparseMatrix<T> &A_full,
                      bool ict, keel::f64 droptol, bool michol,
                      bool upperShape, keel::f64 diagcomp, keel::Allocator *a)
{
    const keel::usize n = A_full.rows;
    auto trA = keel::sparse::tril(A_full, 0, a);
    keel::ArenaTemp scratch = keel::get_scratch(a);
    keel::Allocator *sa = scratch.allocator();

    keel::Array<T> w(n, T(0), sa);
    keel::Array<T> compDiag(n, T(0), sa);
    keel::Array<keel::u8> inW(n, keel::u8(0), sa);
    keel::Array<keel::u8> inOrig(n, keel::u8(0), sa);
    keel::Array<keel::usize> active(sa);
    active.reserve(n);

    keel::Array<keel::Array<keel::i64>> lRows(sa);
    keel::Array<keel::Array<T>> lVals(sa);
    lRows.reserve(n);
    lVals.reserve(n);

    keel::Array<keel::Array<keel::usize>> rowCols(sa);
    for (keel::usize i = 0u; i < n; ++i) rowCols.push_back(keel::Array<keel::usize>(sa));
    keel::Array<keel::usize> nextPos(n, keel::usize{0}, sa);

    keel::Array<keel::i64> rTri(sa), cTri(sa);
    keel::Array<T> vTri(sa);
    rTri.reserve(trA.nnz() * 2u + n);
    cTri.reserve(trA.nnz() * 2u + n);
    vTri.reserve(trA.nnz() * 2u + n);

    auto conjVal = [](const T &x) noexcept -> T {
        if constexpr (keel::IsSame<T, keel::c64>) return keel::conj(x);
        else return x;
    };
    auto realPart = [](const T &x) noexcept -> keel::f64 {
        if constexpr (keel::IsSame<T, keel::c64>) return x.real();
        else return x;
    };

    for (keel::usize j = 0u; j < n; ++j) {
        active.resize(0);
        keel::f64 colNorm = 0.0;
        for (keel::i64 p = trA.col_ptr[j]; p < trA.col_ptr[j + 1u]; ++p) {
            const keel::usize pu = keel::as<keel::usize>(p);
            const keel::usize r = keel::as<keel::usize>(trA.row_idx[pu]);
            w[r] = trA.values[pu];
            inW[r] = keel::u8(1);
            inOrig[r] = keel::u8(1);
            active.push_back(r);
            colNorm += keel::abs(trA.values[pu]);
        }
        if (inW[j] == keel::u8(0)) {
            w[j] = T(0);
            inW[j] = keel::u8(1);
            active.push_back(j);
        }
        w[j] += T(diagcomp);
        w[j] += compDiag[j];

        const auto &rlist = rowCols[j];
        for (keel::usize rk = 0u; rk < rlist.size(); ++rk) {
            const keel::usize k = rlist[rk];
            const keel::usize lkp = nextPos[k];
            const T ljkConj = conjVal(lVals[k][lkp]);
            const auto &ckRows = lRows[k];
            const auto &ckVals = lVals[k];
            for (keel::usize p = lkp; p < ckRows.size(); ++p) {
                const keel::usize i = keel::as<keel::usize>(ckRows[p]);
                if (inW[i] == keel::u8(0)) {
                    w[i] = T(0);
                    inW[i] = keel::u8(1);
                    active.push_back(i);
                }
                w[i] -= ckVals[p] * ljkConj;
            }
            nextPos[k] = lkp + 1u;
        }

        const keel::f64 dropBound = droptol * colNorm;
        for (keel::usize idx = 0u; idx < active.size(); ++idx) {
            const keel::usize i = active[idx];
            if (i <= j) continue;
            const bool keep = ict ? (keel::abs(w[i]) >= dropBound) : (inOrig[i] != keel::u8(0));
            if (!keep) {
                if (michol) {
                    w[j] += w[i];
                    compDiag[i] += conjVal(w[i]);
                }
                inW[i] = keel::u8(0);
            }
        }

        const keel::f64 diagRe = realPart(w[j]);
        if (diagRe <= 0.0)
            throw Error("ichol: nonpositive pivot encountered.", 0, 0, "ichol", "", "numkit:ichol:notPosDef");
        const keel::f64 diagSqrt = keel::sqrt(diagRe);

        // Collect kept indices in ascending order so nextPos advances linearly.
        keel::Array<keel::i64> colRows(sa);
        keel::Array<T> colVals(sa);
        for (keel::usize idx = 0u; idx < active.size(); ++idx) {
            const keel::usize i = active[idx];
            if (inW[i] == keel::u8(0)) continue;
            if (i == j) {
                colRows.push_back(keel::as<keel::i64>(j));
                colVals.push_back(T(diagSqrt));
            } else if (i > j) {
                colRows.push_back(keel::as<keel::i64>(i));
                colVals.push_back(w[i] / diagSqrt);
            }
        }
        // Sort colRows ascending by insertion sort.
        for (keel::usize p = 1u; p < colRows.size(); ++p) {
            const keel::i64 kr = colRows[p];
            const T kv = colVals[p];
            keel::usize q = p;
            while (q > 0u && colRows[q - 1u] > kr) {
                colRows[q] = colRows[q - 1u];
                colVals[q] = colVals[q - 1u];
                --q;
            }
            colRows[q] = kr;
            colVals[q] = kv;
        }

        for (keel::usize p = 0u; p < colRows.size(); ++p) {
            const keel::usize r = keel::as<keel::usize>(colRows[p]);
            rTri.push_back(colRows[p]);
            cTri.push_back(keel::as<keel::i64>(j));
            vTri.push_back(colVals[p]);
            if (r > j) rowCols[r].push_back(j);
        }
        nextPos[j] = (colRows.size() > 1u) ? keel::usize{1} : colRows.size();
        lRows.push_back(keel::move(colRows));
        lVals.push_back(keel::move(colVals));

        for (keel::usize idx = 0u; idx < active.size(); ++idx) {
            inW[active[idx]] = keel::u8(0);
            inOrig[active[idx]] = keel::u8(0);
        }
    }

    auto L = SparseValueAccess::triplets<T>(n, n, rTri.as_ref(), cTri.as_ref(), vTri.as_ref(), a, "ichol");
    if (upperShape) L = keel::sparse::transpose(L, true, a);
    if constexpr (keel::IsSame<T, keel::c64>) return SparseValueAccess::makeComplex(keel::move(L), 0u, a);
    else return SparseValueAccess::makeDouble(keel::move(L), 0u, a);
}

} // namespace

Value sparseIchol(const Value &A, const Value &opts, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (!A.isSparse())
        throw Error("ichol: input matrix must be sparse.", 0, 0, "ichol", "", "numkit:ichol:notSparse");
    if (A.dims().ndim() > 2 || A.dims().rows() != A.dims().cols())
        throw Error("ichol: input matrix must be square.", 0, 0, "ichol", "", "numkit:ichol:notSquare");

    bool ict = false;
    keel::f64 droptol = 0.0;
    bool michol = false;
    bool upperShape = false;
    keel::f64 diagcomp = 0.0;
    if (!opts.isUnset()) {
        if (!opts.isStruct())
            throw Error("ichol: second argument must be an options struct.", 0, 0, "ichol", "", "numkit:ichol:badOpts");
        const auto &f = opts.structFields();
        if (const Value *tv = f.get("type")) {
            keel::String s = tv->toString();
            s.to_ascii_lower_in_place();
            if (s == "ict") ict = true;
            else if (s == "nofill") ict = false;
            else throw Error("ichol: unknown type option.", 0, 0, "ichol", "", "numkit:ichol:badType");
        }
        if (const Value *dv = f.get("droptol")) droptol = dv->toScalar();
        if (const Value *mv = f.get("michol")) {
            keel::String s = mv->toString();
            s.to_ascii_lower_in_place();
            if (s == "on") michol = true;
            else if (s == "off") michol = false;
            else throw Error("ichol: michol must be 'on' or 'off'.", 0, 0, "ichol", "", "numkit:ichol:badMichol");
        }
        if (const Value *sv = f.get("shape")) {
            keel::String s = sv->toString();
            s.to_ascii_lower_in_place();
            if (s == "upper") upperShape = true;
            else if (s == "lower") upperShape = false;
            else throw Error("ichol: shape must be 'lower' or 'upper'.", 0, 0, "ichol", "", "numkit:ichol:badShape");
        }
        if (const Value *dc = f.get("diagcomp")) diagcomp = dc->toScalar();
    }

    if (A.isComplex())
        return sparseIcholImpl(SparseValueAccess::asComplex(A, a), ict, droptol, michol, upperShape, diagcomp, a);
    return sparseIcholImpl(SparseValueAccess::asDouble(A, a), ict, droptol, michol, upperShape, diagcomp, a);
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

Value sparseFlip(const Value &v, keel::i32 axis, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    if (axis > 1 || (axis == 0 && m <= 1u) || (axis == 1 && n <= 1u))
        return v;
    keel::Array<keel::i64> ri(a), ci(a);
    keel::Array<keel::c64> cv(a);
    bool hasCpx = sd->isComplex;
    SparseValueAccess::appendSparseTriplets(v, ri, ci, cv, 0u, 0u, hasCpx);
    if (axis == 0) {
        const keel::i64 mr1 = keel::as<keel::i64>(m - 1u);
        for (keel::usize k = 0u; k < ri.size(); ++k)
            ri[k] = mr1 - ri[k];
    } else {
        const keel::i64 nc1 = keel::as<keel::i64>(n - 1u);
        for (keel::usize k = 0u; k < ci.size(); ++k)
            ci[k] = nc1 - ci[k];
    }
    return SparseValueAccess::buildFromTripletArrays(m, n, sd->isLogical, hasCpx, ri, ci, cv, a);
}

Value sparseRot90(const Value &v, keel::i32 kMod, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    keel::i32 km = kMod % 4;
    if (km < 0) km += 4;
    if (km == 0) return v;

    keel::Array<keel::i64> ri(a), ci(a);
    keel::Array<keel::c64> cv(a);
    bool hasCpx = sd->isComplex;
    SparseValueAccess::appendSparseTriplets(v, ri, ci, cv, 0u, 0u, hasCpx);

    const keel::usize outM = (km == 1 || km == 3) ? n : m;
    const keel::usize outN = (km == 1 || km == 3) ? m : n;
    for (keel::usize k = 0u; k < ri.size(); ++k) {
        const keel::i64 r = ri[k], c = ci[k];
        if (km == 1) {
            ri[k] = keel::as<keel::i64>(n - 1u) - c;
            ci[k] = r;
        } else if (km == 2) {
            ri[k] = keel::as<keel::i64>(m - 1u) - r;
            ci[k] = keel::as<keel::i64>(n - 1u) - c;
        } else {
            ri[k] = c;
            ci[k] = keel::as<keel::i64>(m - 1u) - r;
        }
    }
    return SparseValueAccess::buildFromTripletArrays(outM, outN, sd->isLogical, hasCpx, ri, ci, cv, a);
}

Value sparseRepmat(const Value &v, keel::ArrayRef<keel::usize> tiles, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    for (keel::usize k = 2u; k < tiles.size(); ++k) {
        if (tiles[k] != 1u)
            throw Error("repmat: N-D sparse arrays are not supported",
                        0, 0, "repmat", "", "numkit:repmat:sparseND");
    }
    const keel::usize tm = tiles.empty() ? 1u : tiles[0];
    const keel::usize tn = tiles.size() >= 2u ? tiles[1] : 1u;
    const SparseData *sd = SparseValueAccess::constData(v);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    const keel::usize outM = m * tm, outN = n * tn;

    keel::Array<keel::i64> sr(a), sc(a), dr(a), dc(a);
    keel::Array<keel::c64> sv(a), dv(a);
    bool hasCpx = sd->isComplex;
    if (tm > 0u && tn > 0u) {
        SparseValueAccess::appendSparseTriplets(v, sr, sc, sv, 0u, 0u, hasCpx);
        const keel::usize nnz = sr.size();
        const keel::usize tot = nnz * tm * tn;
        dr.reserve(tot);
        dc.reserve(tot);
        dv.reserve(tot);
        for (keel::usize tj = 0u; tj < tn; ++tj) {
            for (keel::usize ti = 0u; ti < tm; ++ti) {
                const keel::i64 rOff = keel::as<keel::i64>(ti * m);
                const keel::i64 cOff = keel::as<keel::i64>(tj * n);
                for (keel::usize k = 0u; k < nnz; ++k) {
                    dr.push_back(sr[k] + rOff);
                    dc.push_back(sc[k] + cOff);
                    dv.push_back(sv[k]);
                }
            }
        }
    }
    return SparseValueAccess::buildFromTripletArrays(outM, outN, sd->isLogical, hasCpx, dr, dc, dv, a);
}

Value sparseCircshift(const Value &v, keel::i64 kRow, keel::i64 kCol, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    if (m == 0u || n == 0u) return v;
    auto wrap = [](keel::i64 k, keel::usize dim) noexcept -> keel::i64 {
        const keel::i64 sd64 = keel::as<keel::i64>(dim);
        return ((k % sd64) + sd64) % sd64;
    };
    const keel::i64 sr = wrap(kRow, m), sc = wrap(kCol, n);
    if (sr == 0 && sc == 0) return v;

    keel::Array<keel::i64> ri(a), ci(a);
    keel::Array<keel::c64> cv(a);
    bool hasCpx = sd->isComplex;
    SparseValueAccess::appendSparseTriplets(v, ri, ci, cv, 0u, 0u, hasCpx);
    const keel::i64 sm = keel::as<keel::i64>(m), sn = keel::as<keel::i64>(n);
    for (keel::usize k = 0u; k < ri.size(); ++k) {
        ri[k] = (ri[k] + sr) % sm;
        ci[k] = (ci[k] + sc) % sn;
    }
    return SparseValueAccess::buildFromTripletArrays(m, n, sd->isLogical, hasCpx, ri, ci, cv, a);
}

Value sparseRepelem(const Value &v,
                    keel::ArrayRef<keel::usize> rowMap,
                    keel::ArrayRef<keel::usize> colMap,
                    keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    const keel::usize outR = rowMap.size(), outC = colMap.size();
    keel::Array<keel::i64> sr(a), sc(a), dr(a), dc(a);
    keel::Array<keel::c64> sv(a), dv(a);
    bool hasCpx = sd->isComplex;
    if (outR > 0u && outC > 0u && m > 0u && n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(a);
        keel::Allocator *sa = scratch.allocator();
        keel::Array<keel::usize> rCount(m, keel::usize{0}, sa), rStart(m, keel::usize{0}, sa);
        keel::Array<keel::usize> cCount(n, keel::usize{0}, sa), cStart(n, keel::usize{0}, sa);
        for (keel::usize i = 0u; i < outR; ++i) ++rCount[rowMap[i]];
        for (keel::usize j = 0u; j < outC; ++j) ++cCount[colMap[j]];
        keel::usize rAcc = 0u, cAcc = 0u;
        for (keel::usize r = 0u; r < m; ++r) { rStart[r] = rAcc; rAcc += rCount[r]; }
        for (keel::usize c = 0u; c < n; ++c) { cStart[c] = cAcc; cAcc += cCount[c]; }

        SparseValueAccess::appendSparseTriplets(v, sr, sc, sv, 0u, 0u, hasCpx);
        for (keel::usize k = 0u; k < sr.size(); ++k) {
            const keel::usize r0 = rStart[keel::as<keel::usize>(sr[k])];
            const keel::usize rc = rCount[keel::as<keel::usize>(sr[k])];
            const keel::usize c0 = cStart[keel::as<keel::usize>(sc[k])];
            const keel::usize cc = cCount[keel::as<keel::usize>(sc[k])];
            for (keel::usize dcIdx = 0u; dcIdx < cc; ++dcIdx) {
                for (keel::usize drIdx = 0u; drIdx < rc; ++drIdx) {
                    dr.push_back(keel::as<keel::i64>(r0 + drIdx));
                    dc.push_back(keel::as<keel::i64>(c0 + dcIdx));
                    dv.push_back(sv[k]);
                }
            }
        }
    }
    return SparseValueAccess::buildFromTripletArrays(outR, outC, sd->isLogical, hasCpx, dr, dc, dv, a);
}

} // namespace numkit
