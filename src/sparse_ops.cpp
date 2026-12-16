#include <numkit/value/sparse_ops.hpp>

#include <keel/math.h>
#include <keel/ref.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {
namespace {

keel::Allocator *pickAlloc(keel::Allocator *a) noexcept
{
    return a ? a : keel::default_allocator();
}

keel::usize checkNonnegSize(const Value &v, keel::StringRef fn, keel::usize pos, keel::StringRef arg)
{
    keel::f64 dv = argcheck::expectedReal(v, keel::as<keel::i32>(pos), arg, fn);
    if (!v.isScalar() || !keel::is_finite(dv) || dv < 0.0 || dv != keel::floor(dv))
        throw Error("Size must be a nonnegative integer scalar.", 0, 0, fn, "", "numkit:badSize");
    return keel::as<keel::usize>(dv);
}

keel::i64 checkPositiveSub(keel::f64 dv, keel::StringRef fn)
{
    if (!keel::is_finite(dv) || dv < 1.0 || dv != keel::floor(dv))
        throw Error("Sparse subscripts must be positive integers.", 0, 0, fn, "", "numkit:badsubscript");
    return keel::as<keel::i64>(dv);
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

template <typename Fn>
auto withSparseAny(const Value &v, Fn &&fn)
{
    const SparseData *sd = SparseValueAccess::constData(v);
    if (sd->isLogical()) return fn(sd->logicalMat());
    if (sd->isComplex()) return fn(sd->complexMat());
    return fn(sd->doubleMat());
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
    auto iView = coerce::viewDouble(iv, scratch);
    auto jView = coerce::viewDouble(jv, scratch);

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
        auto vView = coerce::viewLogicalBytes(vv, scratch);
        keel::Array<keel::u8> vals(a);
        vals.resize(len);
        for (keel::usize k = 0; k < len; ++k)
            vals[k] = vView[nv == 1u ? 0u : k] != 0u ? 1 : 0;
        return SparseValueAccess::makeLogical(
            SparseValueAccess::triplets<keel::u8>(m, n, rIdx.as_ref(), cIdx.as_ref(), vals.as_ref(), a, "sparse"), nzmax, a);
    }
    if (vv.isComplex()) {
        auto vView = coerce::viewComplex(vv, scratch);
        keel::Array<keel::c64> vals(a);
        vals.resize(len);
        for (keel::usize k = 0; k < len; ++k)
            vals[k] = vView[nv == 1u ? 0u : k];
        return SparseValueAccess::makeComplex(
            SparseValueAccess::triplets<keel::c64>(m, n, rIdx.as_ref(), cIdx.as_ref(), vals.as_ref(), a, "sparse"), nzmax, a);
    }
    auto vView = coerce::viewDouble(vv, scratch);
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
    keel::Allocator *sa = scratch.allocator();
    if (nArgs == 1u || nArgs == 2u) {
        const Value &A = args[0];
        const keel::usize m = A.dims().rows(), n = A.dims().cols();
        const keel::usize bRows = keel::min(m, n);
        keel::Array<keel::i64> diags(a);
        if (nArgs == 2u) {
            auto dv = coerce::viewDouble(args[1], scratch);
            for (keel::usize k = 0; k < dv.size(); ++k)
                diags.push_back(keel::as<keel::i64>(keel::round_i32(dv[k])));
        }
        auto extractFor = [&](const auto &mat, ValueType vt) {
            if (nArgs == 1u)
                diags = keel::sparse::nonzero_diags(mat, a);
            Value B = Value::matrix(bRows, diags.size(), vt, a);
            if constexpr (keel::IsSame<decltype(mat), const keel::sparse::SparseMatrix<keel::c64> &>)
                keel::sparse::extract_diags(mat, diags.as_ref(), B.dataMut<keel::c64>(), bRows, sa);
            else
                keel::sparse::extract_diags(mat, diags.as_ref(), B.dataMut<keel::f64>(), bRows, sa);
            if (nOuts >= 1u) outs[0] = keel::move(B);
        };
        if (A.isComplex()) {
            withSparseComplex(A, sa, [&](const auto &mat) { extractFor(mat, ValueType::COMPLEX); });
        } else {
            withSparseDouble(A, sa, [&](const auto &mat) { extractFor(mat, ValueType::DOUBLE); });
        }
        if (nOuts >= 2u) {
            const keel::usize nd = diags.size();
            Value dOut = Value::matrix(nd, 1u, ValueType::DOUBLE, a);
            keel::f64 *dd = dOut.dataMut<keel::f64>();
            for (keel::usize k = 0; k < nd; ++k) dd[k] = keel::as<keel::f64>(diags[k]);
            outs[1] = dOut;
        }
        return;
    }

    const Value &B = args[0];
    auto dv = coerce::viewDouble(args[1], scratch);
    keel::Array<keel::i64> diags(sa);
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
            auto bv = coerce::viewComplex(B, scratch);
            outs[0] = SparseValueAccess::makeComplex(
                SparseValueAccess::unwrap(
                    keel::sparse::from_diags(bv.data(), bm, bn, diags.as_ref(), m, n, a), "spdiags"), 0u, a);
        } else {
            auto bv = coerce::viewDouble(B, scratch);
            outs[0] = SparseValueAccess::makeDouble(
                SparseValueAccess::unwrap(
                    keel::sparse::from_diags(bv.data(), bm, bn, diags.as_ref(), m, n, a), "spdiags"), 0u, a);
        }
        return;
    }

    const Value &A = args[2];
    const keel::usize bm = B.dims().rows(), bn = B.dims().cols();
    if (bn != diags.size())
        throw Error("spdiags: number of columns of B must equal length of d.",
                    0, 0, "spdiags", "", "numkit:spdiags:colMismatch");
    if (A.isComplex() || B.isComplex()) {
        auto bv = coerce::viewComplex(B, scratch);
        withSparseComplex(A, sa, [&](const auto &matA) {
            outs[0] = SparseValueAccess::makeComplex(
                SparseValueAccess::unwrap(
                    keel::sparse::replace_diags(matA, bv.data(), bm, bn, diags.as_ref(), a), "spdiags"), 0u, a);
        });
    } else {
        auto bv = coerce::viewDouble(B, scratch);
        withSparseDouble(A, sa, [&](const auto &matA) {
            outs[0] = SparseValueAccess::makeDouble(
                SparseValueAccess::unwrap(
                    keel::sparse::replace_diags(matA, bv.data(), bm, bn, diags.as_ref(), a), "spdiags"), 0u, a);
        });
    }
}

Value sparseIchol(const Value &A, const Value &opts, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (!A.isSparse())
        throw Error("ichol: input matrix must be sparse.", 0, 0, "ichol", "", "numkit:ichol:notSparse");
    if (A.dims().ndim() > 2 || A.dims().rows() != A.dims().cols())
        throw Error("ichol: input matrix must be square.", 0, 0, "ichol", "", "numkit:ichol:notSquare");

    keel::sparse::IcholOptions icholOpts;
    if (!opts.isUnset()) {
        if (!opts.isStruct())
            throw Error("ichol: second argument must be an options struct.", 0, 0, "ichol", "", "numkit:ichol:badOpts");
        const auto &f = structs::fields(opts);
        if (const Value *tv = f.get("type")) {
            keel::String s = tv->toString();
            s.to_ascii_lower_in_place();
            if (s == "ict") icholOpts.type = keel::sparse::IcholType::Ict;
            else if (s == "nofill") icholOpts.type = keel::sparse::IcholType::NoFill;
            else throw Error("ichol: unknown type option.", 0, 0, "ichol", "", "numkit:ichol:badType");
        }
        if (const Value *dv = f.get("droptol")) icholOpts.droptol = dv->toScalar();
        if (const Value *mv = f.get("michol")) {
            keel::String s = mv->toString();
            s.to_ascii_lower_in_place();
            if (s == "on") icholOpts.michol = true;
            else if (s == "off") icholOpts.michol = false;
            else throw Error("ichol: michol must be 'on' or 'off'.", 0, 0, "ichol", "", "numkit:ichol:badMichol");
        }
        if (const Value *sv = f.get("shape")) {
            keel::String s = sv->toString();
            s.to_ascii_lower_in_place();
            if (s == "upper") icholOpts.upper = true;
            else if (s == "lower") icholOpts.upper = false;
            else throw Error("ichol: shape must be 'lower' or 'upper'.", 0, 0, "ichol", "", "numkit:ichol:badShape");
        }
        if (const Value *dc = f.get("diagcomp")) icholOpts.diagcomp = dc->toScalar();
    }

    auto runIchol = [&](const auto &mat) {
        auto res = keel::sparse::ichol(mat, icholOpts, a);
        if (!res.is_ok()) {
            if (res.error() == keel::ErrorCode::InvalidArgument)
                throw Error("ichol: invalid options.", 0, 0, "ichol", "", "numkit:ichol:badOpts");
            throw Error("ichol: nonpositive pivot encountered.", 0, 0, "ichol", "", "numkit:ichol:notPosDef");
        }
        return wrapKeelSparse(keel::move(*res), a);
    };
    if (A.isComplex())
        return runIchol(SparseValueAccess::constData(A)->complexMat());
    keel::ArenaTemp scratch = keel::get_scratch(a);
    return withSparseDouble(A, scratch.allocator(), runIchol);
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
    return withSparseAny(v, [&](const auto &mat) {
        return SparseValueAccess::makeDouble(keel::sparse::ones_pattern(mat, a), 0u, a);
    });
}

Value sparseAlloc(keel::usize m, keel::usize n, keel::usize nzmax, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    return SparseValueAccess::makeDouble(keel::sparse::SparseMatrix<keel::f64>(m, n, a), nzmax, a);
}

Value sparseFromPatternAndValues(const Value &pattern, const Value &nzVals, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (nzVals.numel() != sparseCountNnz(pattern))
        throw Error("spfun: function must return a vector with the same number of elements as nonzeros.",
                    0, 0, "spfun", "", "numkit:spfun:outputLengthMismatch");
    keel::ArenaTemp scratch = keel::get_scratch(a);
    if (nzVals.isComplex()) {
        auto cv = coerce::viewComplex(nzVals, scratch);
        return withSparseAny(pattern, [&](const auto &mat) {
            return wrapKeelSparse(
                SparseValueAccess::unwrap(keel::sparse::replace_nz_values<keel::c64>(mat, cv, a), "spfun"), a);
        });
    }
    auto dv = coerce::viewDouble(nzVals, scratch);
    return withSparseAny(pattern, [&](const auto &mat) {
        return wrapKeelSparse(
            SparseValueAccess::unwrap(keel::sparse::replace_nz_values<keel::f64>(mat, dv, a), "spfun"), a);
    });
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
    keel::Allocator *sa = scratch.allocator();
    auto sv = coerce::viewDouble(subs, scratch);
    keel::Array<keel::i64> ri(sa), ci(sa);
    ri.resize(len);
    ci.resize(len);
    for (keel::usize k = 0; k < len; ++k) {
        ri[k] = checkPositiveSub(sv[k], "accumarray") - 1;
        ci[k] = (d == 2u) ? (checkPositiveSub(sv[k + len], "accumarray") - 1) : 0;
    }

    const bool valScalar = val.isScalar();
    if (val.isComplex() && !useMean) {
        auto cv = coerce::viewComplex(val, scratch);
        keel::Array<keel::c64> vv(sa);
        vv.resize(len);
        for (keel::usize k = 0; k < len; ++k) vv[k] = cv[valScalar ? 0u : k];
        return SparseValueAccess::makeComplex(
            SparseValueAccess::triplets<keel::c64>(outRows, outCols, ri.as_ref(), ci.as_ref(), vv.as_ref(), a, "accumarray"), 0u, a);
    }
    auto dv = coerce::viewDouble(val, scratch);
    keel::Array<keel::f64> vv(sa);
    vv.resize(len);
    for (keel::usize k = 0; k < len; ++k) vv[k] = dv[valScalar ? 0u : k];
    if (useMean) {
        auto sumMat = SparseValueAccess::triplets<keel::f64>(outRows, outCols, ri.as_ref(), ci.as_ref(), vv.as_ref(), sa, "accumarray");
        keel::Array<keel::f64> ones(sa);
        ones.resize(len, 1.0);
        auto cntMat = SparseValueAccess::triplets<keel::f64>(outRows, outCols, ri.as_ref(), ci.as_ref(), ones.as_ref(), sa, "accumarray");
        return SparseValueAccess::makeDouble(keel::sparse::accum_div_counts(sumMat, cntMat, a), 0u, a);
    }
    return SparseValueAccess::makeDouble(
        SparseValueAccess::triplets<keel::f64>(outRows, outCols, ri.as_ref(), ci.as_ref(), vv.as_ref(), a, "accumarray"), 0u, a);
}

Value sparseFlip(const Value &v, keel::i32 axis, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    if (axis > 1 || (axis == 0 && m <= 1u) || (axis == 1 && n <= 1u))
        return v;
    return withSparseAny(v, [&](const auto &mat) {
        return wrapKeelSparse(keel::sparse::flip(mat, axis, a), a);
    });
}

Value sparseRot90(const Value &v, keel::i32 kMod, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    keel::i32 km = kMod % 4;
    if (km < 0) km += 4;
    if (km == 0) return v;
    return withSparseAny(v, [&](const auto &mat) {
        return wrapKeelSparse(keel::sparse::rot90(mat, km, a), a);
    });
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
    return withSparseAny(v, [&](const auto &mat) {
        return wrapKeelSparse(keel::sparse::repmat(mat, tm, tn, a), a);
    });
}

Value sparseCircshift(const Value &v, keel::i64 kRow, keel::i64 kCol, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    if (m == 0u || n == 0u) return v;
    auto wrap = [](keel::i64 k, keel::usize dim) noexcept -> keel::i64 {
        const keel::i64 sd64 = keel::as<keel::i64>(dim);
        return ((k % sd64) + sd64) % sd64;
    };
    const keel::i64 sr = wrap(kRow, m), sc = wrap(kCol, n);
    if (sr == 0 && sc == 0) return v;
    return withSparseAny(v, [&](const auto &mat) {
        return wrapKeelSparse(keel::sparse::circshift(mat, kRow, kCol, a), a);
    });
}

Value sparseRepelem(const Value &v,
                    keel::ArrayRef<keel::usize> rowMap,
                    keel::ArrayRef<keel::usize> colMap,
                    keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    return withSparseAny(v, [&](const auto &mat) {
        return wrapKeelSparse(keel::sparse::repelem(mat, rowMap, colMap, a), a);
    });
}

} // namespace numkit
