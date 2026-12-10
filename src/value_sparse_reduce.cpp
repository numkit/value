#include <numkit/value/sparse_ops.hpp>

#include <keel/algo.h>
#include <keel/math.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>

namespace numkit {
namespace {

keel::Allocator *pickAlloc(keel::Allocator *a) noexcept
{
    return a ? a : keel::default_allocator();
}

template <typename Fn>
Value sparseUnaryMapReal(const Value &v, Fn fn, keel::Allocator *a)
{
    if (v.isComplex()) {
        auto m = SparseValueAccess::asComplex(v, a);
        keel::Array<keel::i64> ri(a), ci(a);
        keel::Array<keel::f64> rv(a);
        for (keel::usize j = 0; j < m.cols; ++j)
            for (keel::i64 p = m.col_ptr[j]; p < m.col_ptr[j + 1u]; ++p) {
                keel::usize pu = keel::as<keel::usize>(p);
                keel::f64 out = fn(m.values[pu]);
                if (out != 0.0) {
                    ri.push_back(m.row_idx[pu]);
                    ci.push_back(keel::as<keel::i64>(j));
                    rv.push_back(out);
                }
            }
        return SparseValueAccess::makeDouble(
            SparseValueAccess::triplets<keel::f64>(m.rows, m.cols, ri.as_ref(), ci.as_ref(), rv.as_ref(), a), 0u, a);
    }
    auto m = SparseValueAccess::asDouble(v, a);
    keel::Array<keel::i64> ri(a), ci(a);
    keel::Array<keel::f64> rv(a);
    for (keel::usize j = 0; j < m.cols; ++j)
        for (keel::i64 p = m.col_ptr[j]; p < m.col_ptr[j + 1u]; ++p) {
            keel::usize pu = keel::as<keel::usize>(p);
            keel::f64 out = fn(keel::c64(m.values[pu], 0.0));
            if (out != 0.0) {
                ri.push_back(m.row_idx[pu]);
                ci.push_back(keel::as<keel::i64>(j));
                rv.push_back(out);
            }
        }
    return SparseValueAccess::makeDouble(
        SparseValueAccess::triplets<keel::f64>(m.rows, m.cols, ri.as_ref(), ci.as_ref(), rv.as_ref(), a), 0u, a);
}

template <typename FnReal, typename FnComplex>
Value sparseUnaryMapPreserveType(const Value &v, FnReal fnR, FnComplex fnC, keel::Allocator *a)
{
    if (v.isComplex()) {
        auto m = SparseValueAccess::asComplex(v, a);
        keel::Array<keel::i64> ri(a), ci(a);
        keel::Array<keel::c64> cv(a);
        for (keel::usize j = 0; j < m.cols; ++j)
            for (keel::i64 p = m.col_ptr[j]; p < m.col_ptr[j + 1u]; ++p) {
                keel::usize pu = keel::as<keel::usize>(p);
                keel::c64 out = fnC(m.values[pu]);
                if (out.real() != 0.0 || out.imag() != 0.0) {
                    ri.push_back(m.row_idx[pu]);
                    ci.push_back(keel::as<keel::i64>(j));
                    cv.push_back(out);
                }
            }
        return SparseValueAccess::makeComplex(
            SparseValueAccess::triplets<keel::c64>(m.rows, m.cols, ri.as_ref(), ci.as_ref(), cv.as_ref(), a), 0u, a);
    }
    auto m = SparseValueAccess::asDouble(v, a);
    keel::Array<keel::i64> ri(a), ci(a);
    keel::Array<keel::f64> rv(a);
    for (keel::usize j = 0; j < m.cols; ++j)
        for (keel::i64 p = m.col_ptr[j]; p < m.col_ptr[j + 1u]; ++p) {
            keel::usize pu = keel::as<keel::usize>(p);
            keel::f64 out = fnR(m.values[pu]);
            if (out != 0.0) {
                ri.push_back(m.row_idx[pu]);
                ci.push_back(keel::as<keel::i64>(j));
                rv.push_back(out);
            }
        }
    return SparseValueAccess::makeDouble(
        SparseValueAccess::triplets<keel::f64>(m.rows, m.cols, ri.as_ref(), ci.as_ref(), rv.as_ref(), a), 0u, a);
}

Value sparseDenseAddSub(const Value &a, const Value &b, keel::f64 signB, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    const bool aScalar = a.isScalar(), bScalar = b.isScalar();
    const bool anyComplex = a.isComplex() || b.isComplex();
    const keel::usize am = a.dims().rows(), an = a.dims().cols();
    const keel::usize bm = b.dims().rows(), bn = b.dims().cols();
    const keel::usize m = (am == 1u && aScalar) ? bm : ((bm == 1u && bScalar) ? am : keel::max(am, bm));
    const keel::usize n = (an == 1u && aScalar) ? bn : ((bn == 1u && bScalar) ? an : keel::max(an, bn));
    if (!aScalar && !bScalar && ((am != bm && am != 1u && bm != 1u) || (an != bn && an != 1u && bn != 1u)))
        throw Error("Matrix dimensions must agree.", 0, 0, "plus", "", "numkit:dimagree");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (anyComplex) {
        auto avArr = a.viewComplex(scratch);
        auto bvArr = b.viewComplex(scratch);
        Value out = Value::matrix(m, n, ValueType::COMPLEX, mr);
        keel::c64 *dst = out.complexDataMut();
        for (keel::usize j = 0; j < n; ++j) {
            keel::usize aj = (an == 1u) ? 0u : j, bj = (bn == 1u) ? 0u : j;
            for (keel::usize i = 0; i < m; ++i) {
                keel::usize ai = (am == 1u) ? 0u : i, bi = (bm == 1u) ? 0u : i;
                dst[i + j * m] = avArr[ai + aj * am] + signB * bvArr[bi + bj * bm];
            }
        }
        return out;
    }
    auto avArr = a.viewDouble(scratch);
    auto bvArr = b.viewDouble(scratch);
    Value out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize j = 0; j < n; ++j) {
        keel::usize aj = (an == 1u) ? 0u : j, bj = (bn == 1u) ? 0u : j;
        for (keel::usize i = 0; i < m; ++i) {
            keel::usize ai = (am == 1u) ? 0u : i, bi = (bm == 1u) ? 0u : i;
            dst[i + j * m] = avArr[ai + aj * am] + signB * bvArr[bi + bj * bm];
        }
    }
    return out;
}

Value sparseTimesSparse(const Value &a, const Value &b, keel::Allocator *aPtr)
{
    const keel::usize am = a.dims().rows(), an = a.dims().cols();
    const keel::usize bm = b.dims().rows(), bn = b.dims().cols();
    const bool anyComplex = a.isComplex() || b.isComplex();
    if (a.isScalar()) {
        if (anyComplex)
            return SparseValueAccess::makeComplex(
                keel::sparse::scale(SparseValueAccess::asComplex(b, aPtr), SparseValueAccess::elemComplex(a, 0u, 0u), aPtr), 0u, aPtr);
        return SparseValueAccess::makeDouble(
            keel::sparse::scale(SparseValueAccess::asDouble(b, aPtr), SparseValueAccess::elemDouble(a, 0u, 0u), aPtr), 0u, aPtr);
    }
    if (b.isScalar()) {
        if (anyComplex)
            return SparseValueAccess::makeComplex(
                keel::sparse::scale(SparseValueAccess::asComplex(a, aPtr), SparseValueAccess::elemComplex(b, 0u, 0u), aPtr), 0u, aPtr);
        return SparseValueAccess::makeDouble(
            keel::sparse::scale(SparseValueAccess::asDouble(a, aPtr), SparseValueAccess::elemDouble(b, 0u, 0u), aPtr), 0u, aPtr);
    }
    if (am != bm || an != bn)
        throw Error("Matrix dimensions must agree for .*.", 0, 0, "times", "", "numkit:dimagree");
    if (a.isLogical() && b.isLogical())
        return SparseValueAccess::makeLogical(
            SparseValueAccess::unwrap(
                keel::sparse::ewise_mul(SparseValueAccess::asLogical(a, aPtr), SparseValueAccess::asLogical(b, aPtr), aPtr), "times"), 0u, aPtr);
    if (anyComplex)
        return SparseValueAccess::makeComplex(
            SparseValueAccess::unwrap(
                keel::sparse::ewise_mul(SparseValueAccess::asComplex(a, aPtr), SparseValueAccess::asComplex(b, aPtr), aPtr), "times"), 0u, aPtr);
    return SparseValueAccess::makeDouble(
        SparseValueAccess::unwrap(
            keel::sparse::ewise_mul(SparseValueAccess::asDouble(a, aPtr), SparseValueAccess::asDouble(b, aPtr), aPtr), "times"), 0u, aPtr);
}

Value sparseTimesFull(const Value &sp, const Value &fullVal, keel::Allocator *a)
{
    const keel::usize sm = sp.dims().rows(), sn = sp.dims().cols();
    const keel::usize fm = fullVal.dims().rows(), fn = fullVal.dims().cols();
    const bool anyComplex = sp.isComplex() || fullVal.isComplex();
    if (fullVal.isScalar()) {
        if (anyComplex)
            return SparseValueAccess::makeComplex(
                keel::sparse::scale(SparseValueAccess::asComplex(sp, a), fullVal.elemAsComplex(0u), a), 0u, a);
        return SparseValueAccess::makeDouble(
            keel::sparse::scale(SparseValueAccess::asDouble(sp, a), fullVal.toScalar(), a), 0u, a);
    }
    if (sm == 1u && sn == 1u) {
        if (anyComplex)
            return SparseValueAccess::makeComplex(
                keel::sparse::scale(SparseValueAccess::asComplex(fullVal, a), SparseValueAccess::elemComplex(sp, 0u, 0u), a), 0u, a);
        return SparseValueAccess::makeDouble(
            keel::sparse::scale(SparseValueAccess::asDouble(fullVal, a), SparseValueAccess::elemDouble(sp, 0u, 0u), a), 0u, a);
    }
    if ((sm != fm && sm != 1u && fm != 1u) || (sn != fn && sn != 1u && fn != 1u))
        throw Error("Matrix dimensions must agree for .*.", 0, 0, "times", "", "numkit:dimagree");

    keel::ArenaTemp scratch = keel::get_scratch(a);
    if (sm == fm && sn == fn && fullVal.dims().ndim() <= 2) {
        if (anyComplex) {
            auto fv = fullVal.viewComplex(scratch);
            return SparseValueAccess::makeComplex(
                SparseValueAccess::unwrap(
                    keel::sparse::ewise_mul_dense(SparseValueAccess::asComplex(sp, a), fv.data(), fm, fn, fm, a), "times"), 0u, a);
        }
        auto fv = fullVal.viewDouble(scratch);
        return SparseValueAccess::makeDouble(
            SparseValueAccess::unwrap(
                keel::sparse::ewise_mul_dense(SparseValueAccess::asDouble(sp, a), fv.data(), fm, fn, fm, a), "times"), 0u, a);
    }

    const keel::usize om = keel::max(sm, fm), on = keel::max(sn, fn);
    keel::Array<keel::i64> ri(a), ci(a);
    keel::Array<keel::c64> cv(a);
    auto fcv = fullVal.viewComplex(scratch);
    for (keel::usize j = 0; j < on; ++j) {
        keel::usize sj = (sn == 1u) ? 0u : j, fj = (fn == 1u) ? 0u : j;
        for (keel::usize i = 0; i < om; ++i) {
            keel::usize si = (sm == 1u) ? 0u : i, fi = (fm == 1u) ? 0u : i;
            keel::c64 sv = SparseValueAccess::elemComplex(sp, si, sj);
            if (sv.real() != 0.0 || sv.imag() != 0.0) {
                keel::c64 pv = sv * fcv[fi + fj * fm];
                if (pv.real() != 0.0 || pv.imag() != 0.0) {
                    ri.push_back(keel::as<keel::i64>(i));
                    ci.push_back(keel::as<keel::i64>(j));
                    cv.push_back(pv);
                }
            }
        }
    }
    return SparseValueAccess::buildFromTripletArrays(om, on, false, anyComplex, ri, ci, cv, a);
}

Value sparseCmpLogical(const Value &a, const Value &b, SparseBinaryOp op, keel::Allocator *aPtr)
{
    if ((op == SparseBinaryOp::AND || op == SparseBinaryOp::OR || op == SparseBinaryOp::XOR)
        && (a.isComplex() || b.isComplex()))
        throw Error("Complex values cannot be converted to logicals.");
    const keel::usize am = a.dims().rows(), an = a.dims().cols();
    const keel::usize bm = b.dims().rows(), bn = b.dims().cols();
    const bool aScalar = a.isScalar(), bScalar = b.isScalar();
    if (!aScalar && !bScalar && ((am != bm && am != 1u && bm != 1u) || (an != bn && an != 1u && bn != 1u)))
        throw Error("Matrix dimensions must agree.", 0, 0, "compare", "", "numkit:dimagree");
    const keel::usize m = aScalar ? bm : (bScalar ? am : keel::max(am, bm));
    const keel::usize n = aScalar ? bn : (bScalar ? an : keel::max(an, bn));

    auto evalPair = [op](keel::f64 x, keel::f64 y) -> bool {
        switch (op) {
        case SparseBinaryOp::EQ: return x == y;
        case SparseBinaryOp::NE: return x != y;
        case SparseBinaryOp::LT: return x < y;
        case SparseBinaryOp::LE: return x <= y;
        case SparseBinaryOp::GT: return x > y;
        case SparseBinaryOp::GE: return x >= y;
        case SparseBinaryOp::AND:
            if (keel::is_nan(x) || keel::is_nan(y)) throw Error("NaN values cannot be converted to logicals.");
            return (x != 0.0) && (y != 0.0);
        case SparseBinaryOp::OR:
            if (keel::is_nan(x) || keel::is_nan(y)) throw Error("NaN values cannot be converted to logicals.");
            return (x != 0.0) || (y != 0.0);
        case SparseBinaryOp::XOR:
            if (keel::is_nan(x) || keel::is_nan(y)) throw Error("NaN values cannot be converted to logicals.");
            return (x != 0.0) != (y != 0.0);
        default: return false;
        }
    };

    const bool bothSparse = a.isSparse() && b.isSparse();
    const bool denseWhenZeroMatches =
        (op == SparseBinaryOp::EQ || op == SparseBinaryOp::LE || op == SparseBinaryOp::GE);

    if (bothSparse && m > 0u && n > 0u && !denseWhenZeroMatches && am == bm && an == bn) {
        if (op == SparseBinaryOp::AND) {
            return SparseValueAccess::makeLogical(
                SparseValueAccess::unwrap(
                    keel::sparse::ewise_mul(SparseValueAccess::asLogical(a, aPtr),
                                            SparseValueAccess::asLogical(b, aPtr), aPtr), "and"), 0u, aPtr);
        }
        keel::Array<keel::i64> ri(aPtr), ci(aPtr);
        keel::Array<keel::u8> lv(aPtr);
        auto ma = SparseValueAccess::asDouble(a, aPtr), mb = SparseValueAccess::asDouble(b, aPtr);
        for (keel::usize j = 0; j < n; ++j) {
            keel::i64 pa = ma.col_ptr[j], ea = ma.col_ptr[j + 1u];
            keel::i64 pb = mb.col_ptr[j], eb = mb.col_ptr[j + 1u];
            while (pa < ea || pb < eb) {
                keel::i64 ra = pa < ea ? ma.row_idx[keel::as<keel::usize>(pa)] : keel::as<keel::i64>(m);
                keel::i64 rb = pb < eb ? mb.row_idx[keel::as<keel::usize>(pb)] : keel::as<keel::i64>(m);
                keel::i64 r = (ra <= rb) ? ra : rb;
                keel::f64 xv = (ra <= rb) ? ma.values[keel::as<keel::usize>(pa++)] : 0.0;
                keel::f64 yv = (rb <= ra) ? mb.values[keel::as<keel::usize>(pb++)] : 0.0;
                if (evalPair(xv, yv)) {
                    ri.push_back(r);
                    ci.push_back(keel::as<keel::i64>(j));
                    lv.push_back(1);
                }
            }
        }
        return SparseValueAccess::makeLogical(
            SparseValueAccess::triplets<keel::u8>(m, n, ri.as_ref(), ci.as_ref(), lv.as_ref(), aPtr), 0u, aPtr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(aPtr);
    auto av = a.viewDouble(scratch), bv = b.viewDouble(scratch);
    Value denseOut = Value::matrix(m, n, ValueType::LOGICAL, aPtr);
    keel::u8 *dst = denseOut.logicalDataMut();
    for (keel::usize j = 0; j < n; ++j) {
        keel::usize aj = (an == 1u) ? 0u : j, bj = (bn == 1u) ? 0u : j;
        for (keel::usize i = 0; i < m; ++i) {
            keel::usize ai = (am == 1u) ? 0u : i, bi = (bm == 1u) ? 0u : i;
            dst[i + j * m] = evalPair(av[ai + aj * am], bv[bi + bj * bm]) ? 1u : 0u;
        }
    }
    return SparseValueAccess::makeLogical(SparseValueAccess::asLogical(denseOut, aPtr), 0u, aPtr);
}

keel::i64 parseSparseReduceDimOpt(const Value &v, const Value *opts, keel::usize nOpts)
{
    keel::i64 dim = 0;
    for (keel::usize k = 0; k < nOpts; ++k) {
        const Value &o = opts[k];
        if (o.isText()) {
            keel::String s = o.toString();
            s.to_ascii_lower_in_place();
            if (s == "all") dim = -1;
            continue;
        }
        if (o.isScalar()) dim = keel::as<keel::i64>(argcheck::dimArg(o, "reduce"));
    }
    if (dim == 0) dim = (v.dims().rows() == 1u && v.dims().cols() > 1u) ? 2 : 1;
    return dim;
}

} // namespace

Value sparseUnary(const Value &v, SparseUnaryOp op, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    switch (op) {
    case SparseUnaryOp::UPLUS:
        return v.isLogical() ? SparseValueAccess::makeDouble(SparseValueAccess::asDouble(v, a), 0u, a) : v;
    case SparseUnaryOp::UMINUS:
        return v.isComplex()
            ? SparseValueAccess::makeComplex(keel::sparse::scale(SparseValueAccess::asComplex(v, a), keel::c64(-1.0, 0.0), a), 0u, a)
            : SparseValueAccess::makeDouble(keel::sparse::scale(SparseValueAccess::asDouble(v, a), -1.0, a), 0u, a);
    case SparseUnaryOp::NOT: {
        if (v.isComplex())
            throw Error("Complex values cannot be converted to logicals.");
        Value out = Value::forDimsUninit(v.dims(), ValueType::LOGICAL, a);
        keel::u8 *dst = out.logicalDataMut();
        keel::fill_n(dst, v.numel(), keel::u8{1});
        const keel::usize m = v.dims().rows(), cols = v.dims().cols();
        const SparseData *sd = SparseValueAccess::constData(v);
        if (sd->isLogical) {
            for (keel::usize j = 0; j < cols; ++j)
                for (keel::i64 p = sd->l.col_ptr[j]; p < sd->l.col_ptr[j + 1u]; ++p)
                    if (sd->l.values[keel::as<keel::usize>(p)] != 0)
                        dst[j * m + keel::as<keel::usize>(sd->l.row_idx[keel::as<keel::usize>(p)])] = 0;
        } else if (sd->isComplex) {
            for (keel::usize j = 0; j < cols; ++j)
                for (keel::i64 p = sd->c.col_ptr[j]; p < sd->c.col_ptr[j + 1u]; ++p) {
                    keel::c64 z = sd->c.values[keel::as<keel::usize>(p)];
                    if (keel::is_nan(z.real()) || keel::is_nan(z.imag()))
                        throw Error("NaN values cannot be converted to logicals.");
                    if (z.real() != 0.0 || z.imag() != 0.0)
                        dst[j * m + keel::as<keel::usize>(sd->c.row_idx[keel::as<keel::usize>(p)])] = 0;
                }
        } else {
            for (keel::usize j = 0; j < cols; ++j)
                for (keel::i64 p = sd->d.col_ptr[j]; p < sd->d.col_ptr[j + 1u]; ++p) {
                    keel::f64 d = sd->d.values[keel::as<keel::usize>(p)];
                    if (keel::is_nan(d)) throw Error("NaN values cannot be converted to logicals.");
                    if (d != 0.0) dst[j * m + keel::as<keel::usize>(sd->d.row_idx[keel::as<keel::usize>(p)])] = 0;
                }
        }
        return out;
    }
    case SparseUnaryOp::ABS:   return sparseUnaryMapReal(v, [](keel::c64 z) { return keel::abs(z); }, a);
    case SparseUnaryOp::REAL:  return sparseUnaryMapReal(v, [](keel::c64 z) { return z.real(); }, a);
    case SparseUnaryOp::IMAG:  return sparseUnaryMapReal(v, [](keel::c64 z) { return z.imag(); }, a);
    case SparseUnaryOp::CONJ:
        return v.isComplex()
            ? sparseUnaryMapPreserveType(v, [](keel::f64 d) { return d; }, [](keel::c64 z) { return keel::conj(z); }, a) : v;
    case SparseUnaryOp::SQRT: {
        if (!v.isComplex()) {
            const auto md = SparseValueAccess::asDouble(v, a);
            bool hasNeg = false;
            for (keel::f64 d : md.values) if (d < 0.0) { hasNeg = true; break; }
            if (hasNeg) {
                keel::Array<keel::i64> ri(a), ci(a);
                keel::Array<keel::c64> cv(a);
                for (keel::usize j = 0; j < md.cols; ++j)
                    for (keel::i64 p = md.col_ptr[j]; p < md.col_ptr[j + 1u]; ++p) {
                        keel::usize pu = keel::as<keel::usize>(p);
                        keel::c64 z = keel::sqrt(keel::c64(md.values[pu], 0.0));
                        if (z.real() != 0.0 || z.imag() != 0.0) {
                            ri.push_back(md.row_idx[pu]);
                            ci.push_back(keel::as<keel::i64>(j));
                            cv.push_back(z);
                        }
                    }
                return SparseValueAccess::makeComplex(
                    SparseValueAccess::triplets<keel::c64>(md.rows, md.cols, ri.as_ref(), ci.as_ref(), cv.as_ref(), a), 0u, a);
            }
        }
        return sparseUnaryMapPreserveType(v, [](keel::f64 d) { return keel::sqrt(d); }, [](keel::c64 z) { return keel::sqrt(z); }, a);
    }
    case SparseUnaryOp::SIN: return sparseUnaryMapPreserveType(v, [](keel::f64 d) { return keel::sin(d); }, [](keel::c64 z) { return keel::sin(z); }, a);
    case SparseUnaryOp::TAN: return sparseUnaryMapPreserveType(v, [](keel::f64 d) { return keel::tan(d); }, [](keel::c64 z) { return keel::tan(z); }, a);
    case SparseUnaryOp::SIGN:
        return sparseUnaryMapPreserveType(
            v,
            [](keel::f64 d) { return keel::is_nan(d) ? d : (d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0)); },
            [](keel::c64 z) { keel::f64 m = keel::abs(z); return m == 0.0 ? keel::c64(0.0, 0.0) : z / m; }, a);
    case SparseUnaryOp::FLOOR:
        return sparseUnaryMapPreserveType(v, [](keel::f64 d) { return keel::floor(d); },
                                          [](keel::c64 z) { return keel::c64(keel::floor(z.real()), keel::floor(z.imag())); }, a);
    case SparseUnaryOp::CEIL:
        return sparseUnaryMapPreserveType(v, [](keel::f64 d) { return keel::ceil(d); },
                                          [](keel::c64 z) { return keel::c64(keel::ceil(z.real()), keel::ceil(z.imag())); }, a);
    case SparseUnaryOp::ROUND:
        return sparseUnaryMapPreserveType(v, [](keel::f64 d) { return keel::round(d); },
                                          [](keel::c64 z) { return keel::c64(keel::round(z.real()), keel::round(z.imag())); }, a);
    case SparseUnaryOp::FIX:
        return sparseUnaryMapPreserveType(v, [](keel::f64 d) { return keel::trunc(d); },
                                          [](keel::c64 z) { return keel::c64(keel::trunc(z.real()), keel::trunc(z.imag())); }, a);
    default: return Value();
    }
}

Value sparseBinary(const Value &a, const Value &b, SparseBinaryOp op, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (op == SparseBinaryOp::PLUS || op == SparseBinaryOp::MINUS) {
        const keel::f64 sB = (op == SparseBinaryOp::PLUS) ? 1.0 : -1.0;
        if (a.isSparse() && b.isSparse() && !a.isScalar() && !b.isScalar()) {
            if (a.dims() != b.dims())
                throw Error("Matrix dimensions must agree.", 0, 0, "plus", "", "numkit:dimagree");
            if (a.isComplex() || b.isComplex())
                return SparseValueAccess::makeComplex(
                    SparseValueAccess::unwrap(
                        keel::sparse::add(SparseValueAccess::asComplex(a, mr), keel::c64(1.0, 0.0),
                                          SparseValueAccess::asComplex(b, mr), keel::c64(sB, 0.0), mr), "plus"), 0u, mr);
            return SparseValueAccess::makeDouble(
                SparseValueAccess::unwrap(
                    keel::sparse::add(SparseValueAccess::asDouble(a, mr), 1.0,
                                      SparseValueAccess::asDouble(b, mr), sB, mr), "plus"), 0u, mr);
        }
        return sparseDenseAddSub(a, b, sB, mr);
    }
    if (op == SparseBinaryOp::TIMES) {
        if (a.isSparse() && b.isSparse()) return sparseTimesSparse(a, b, mr);
        return a.isSparse() ? sparseTimesFull(a, b, mr) : sparseTimesFull(b, a, mr);
    }
    if (op == SparseBinaryOp::RDIVIDE) {
        if (a.isSparse() && b.isScalar()) {
            keel::c64 bz = b.elemAsComplex(0u);
            if (bz != keel::c64(0.0, 0.0) && keel::is_finite(bz.real()) && keel::is_finite(bz.imag())) {
                if (a.isComplex() || b.isComplex())
                    return SparseValueAccess::makeComplex(
                        keel::sparse::scale(SparseValueAccess::asComplex(a, mr), keel::c64(1.0, 0.0) / bz, mr), 0u, mr);
                return SparseValueAccess::makeDouble(
                    keel::sparse::scale(SparseValueAccess::asDouble(a, mr), 1.0 / bz.real(), mr), 0u, mr);
            }
        }
        return Value();
    }
    if (op == SparseBinaryOp::POWER) {
        if (a.isSparse() && b.isScalar() && !b.isComplex()) {
            keel::f64 p = b.toScalar();
            if (keel::is_finite(p) && p > 0.0)
                return sparseUnaryMapPreserveType(
                    a, [p](keel::f64 x) { return keel::pow(x, p); },
                    [p](keel::c64 z) { return keel::pow(z, keel::c64(p, 0.0)); }, mr);
        }
        return Value();
    }
    return sparseCmpLogical(a, b, op, mr);
}

Value sparseSum(const Value &v, keel::i64 dim, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    if (dim == 0) dim = (m == 1u && n > 1u) ? 2 : 1;
    if (dim == -1) {
        keel::i64 z0 = 0;
        if (v.isComplex()) {
            keel::c64 acc(0.0, 0.0);
            for (keel::c64 z : SparseValueAccess::asComplex(v, a).values) acc += z;
            return SparseValueAccess::makeComplex(
                SparseValueAccess::triplets<keel::c64>(1u, 1u, keel::ArrayRef<keel::i64>(&z0, 1u),
                                                       keel::ArrayRef<keel::i64>(&z0, 1u),
                                                       keel::ArrayRef<keel::c64>(&acc, 1u), a, "sum"), 0u, a);
        }
        keel::f64 acc = 0.0;
        for (keel::f64 d : SparseValueAccess::asDouble(v, a).values) acc += d;
        return SparseValueAccess::makeDouble(
            SparseValueAccess::triplets<keel::f64>(1u, 1u, keel::ArrayRef<keel::i64>(&z0, 1u),
                                                   keel::ArrayRef<keel::i64>(&z0, 1u),
                                                   keel::ArrayRef<keel::f64>(&acc, 1u), a, "sum"), 0u, a);
    }
    if (dim == 1) {
        keel::Array<keel::i64> ri(a), ci(a);
        if (v.isComplex()) {
            auto mc = SparseValueAccess::asComplex(v, a);
            keel::Array<keel::c64> vals(a);
            for (keel::usize j = 0; j < n; ++j) {
                keel::c64 acc(0.0, 0.0);
                for (keel::i64 p = mc.col_ptr[j]; p < mc.col_ptr[j + 1u]; ++p) acc += mc.values[keel::as<keel::usize>(p)];
                if (acc.real() != 0.0 || acc.imag() != 0.0) { ri.push_back(0); ci.push_back(keel::as<keel::i64>(j)); vals.push_back(acc); }
            }
            return SparseValueAccess::makeComplex(SparseValueAccess::triplets<keel::c64>(1u, n, ri.as_ref(), ci.as_ref(), vals.as_ref(), a, "sum"), 0u, a);
        }
        auto md = SparseValueAccess::asDouble(v, a);
        keel::Array<keel::f64> vals(a);
        for (keel::usize j = 0; j < n; ++j) {
            keel::f64 acc = 0.0;
            for (keel::i64 p = md.col_ptr[j]; p < md.col_ptr[j + 1u]; ++p) acc += md.values[keel::as<keel::usize>(p)];
            if (acc != 0.0) { ri.push_back(0); ci.push_back(keel::as<keel::i64>(j)); vals.push_back(acc); }
        }
        return SparseValueAccess::makeDouble(SparseValueAccess::triplets<keel::f64>(1u, n, ri.as_ref(), ci.as_ref(), vals.as_ref(), a, "sum"), 0u, a);
    }
    if (dim == 2) {
        keel::Array<keel::i64> ri(a), ci(a);
        if (v.isComplex()) {
            auto mc = SparseValueAccess::asComplex(v, a);
            keel::Array<keel::c64> rowAcc(m, keel::c64(0.0, 0.0), a);
            for (keel::usize j = 0; j < n; ++j)
                for (keel::i64 p = mc.col_ptr[j]; p < mc.col_ptr[j + 1u]; ++p)
                    rowAcc[keel::as<keel::usize>(mc.row_idx[keel::as<keel::usize>(p)])] += mc.values[keel::as<keel::usize>(p)];
            keel::Array<keel::c64> vals(a);
            for (keel::usize i = 0; i < m; ++i)
                if (rowAcc[i].real() != 0.0 || rowAcc[i].imag() != 0.0) { ri.push_back(keel::as<keel::i64>(i)); ci.push_back(0); vals.push_back(rowAcc[i]); }
            return SparseValueAccess::makeComplex(SparseValueAccess::triplets<keel::c64>(m, 1u, ri.as_ref(), ci.as_ref(), vals.as_ref(), a, "sum"), 0u, a);
        }
        auto md = SparseValueAccess::asDouble(v, a);
        keel::Array<keel::f64> rowAcc(m, 0.0, a);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::i64 p = md.col_ptr[j]; p < md.col_ptr[j + 1u]; ++p)
                rowAcc[keel::as<keel::usize>(md.row_idx[keel::as<keel::usize>(p)])] += md.values[keel::as<keel::usize>(p)];
        keel::Array<keel::f64> vals(a);
        for (keel::usize i = 0; i < m; ++i)
            if (rowAcc[i] != 0.0) { ri.push_back(keel::as<keel::i64>(i)); ci.push_back(0); vals.push_back(rowAcc[i]); }
        return SparseValueAccess::makeDouble(SparseValueAccess::triplets<keel::f64>(m, 1u, ri.as_ref(), ci.as_ref(), vals.as_ref(), a, "sum"), 0u, a);
    }
    return v.isLogical() ? SparseValueAccess::makeDouble(SparseValueAccess::asDouble(v, a), 0u, a) : v;
}

Value sparseProd(const Value &v, keel::i64 dim, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    if (dim == 0) dim = (m == 1u && n > 1u) ? 2 : 1;
    if (dim == -1) {
        if (sparseCountNnz(v) < m * n)
            return SparseValueAccess::makeDouble(keel::sparse::SparseMatrix<keel::f64>(1u, 1u, a), 0u, a);
        keel::c64 acc(1.0, 0.0);
        for (keel::usize j = 0; j < n; ++j)
            for (keel::usize i = 0; i < m; ++i)
                acc *= SparseValueAccess::elemComplex(v, i, j);
        keel::i64 z0 = 0;
        keel::f64 accRe = acc.real();
        return v.isComplex()
            ? SparseValueAccess::makeComplex(
                  SparseValueAccess::triplets<keel::c64>(1u, 1u, keel::ArrayRef<keel::i64>(&z0, 1u),
                                                         keel::ArrayRef<keel::i64>(&z0, 1u),
                                                         keel::ArrayRef<keel::c64>(&acc, 1u), a, "prod"), 0u, a)
            : SparseValueAccess::makeDouble(
                  SparseValueAccess::triplets<keel::f64>(1u, 1u, keel::ArrayRef<keel::i64>(&z0, 1u),
                                                         keel::ArrayRef<keel::i64>(&z0, 1u),
                                                         keel::ArrayRef<keel::f64>(&accRe, 1u), a, "prod"), 0u, a);
    }
    if (dim == 1 || dim == 2) {
        const keel::usize outLen = (dim == 1) ? n : m;
        const keel::usize innerLen = (dim == 1) ? m : n;
        keel::Array<keel::i64> ri(a), ci(a);
        keel::Array<keel::c64> vals(a);
        for (keel::usize outer = 0; outer < outLen; ++outer) {
            keel::c64 acc(1.0, 0.0);
            for (keel::usize inner = 0; inner < innerLen; ++inner) {
                keel::usize r = (dim == 1) ? inner : outer;
                keel::usize c = (dim == 1) ? outer : inner;
                acc *= SparseValueAccess::elemComplex(v, r, c);
            }
            if (acc.real() != 0.0 || acc.imag() != 0.0) {
                ri.push_back(dim == 1 ? 0 : keel::as<keel::i64>(outer));
                ci.push_back(dim == 1 ? keel::as<keel::i64>(outer) : 0);
                vals.push_back(acc);
            }
        }
        return SparseValueAccess::buildFromTripletArrays(
            dim == 1 ? 1u : m, dim == 1 ? n : 1u, false, v.isComplex(), ri, ci, vals, a);
    }
    return v;
}

Value sparseMean(const Value &v, keel::i64 dim, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const keel::usize m = v.dims().rows(), n = v.dims().cols();
    if (dim == 0) dim = (m == 1u && n > 1u) ? 2 : 1;
    Value s = sparseSum(v, dim, a);
    keel::f64 denom = (dim == -1) ? keel::as<keel::f64>(m * n)
                    : (dim == 1 ? keel::as<keel::f64>(m)
                                : (dim == 2 ? keel::as<keel::f64>(n) : 1.0));
    if (denom == 0.0) return s.toFull(a);
    return sparseBinary(s, Value::scalar(denom, a), SparseBinaryOp::RDIVIDE, a).toFull(a);
}

Value sparseSumOpts(const Value &v, const Value *opts, keel::usize nOpts, keel::Allocator *alloc)
{
    return sparseSum(v, parseSparseReduceDimOpt(v, opts, nOpts), alloc);
}

Value sparseProdOpts(const Value &v, const Value *opts, keel::usize nOpts, keel::Allocator *alloc)
{
    return sparseProd(v, parseSparseReduceDimOpt(v, opts, nOpts), alloc);
}

Value sparseMeanOpts(const Value &v, const Value *opts, keel::usize nOpts, keel::Allocator *alloc)
{
    return sparseMean(v, parseSparseReduceDimOpt(v, opts, nOpts), alloc);
}

} // namespace numkit
