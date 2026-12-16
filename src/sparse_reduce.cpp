#include <numkit/value/sparse_ops.hpp>

#include <keel/algo.h>
#include <keel/math.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/subscripts.hpp>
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

template <typename Fn>
auto withSparseLogical(const Value &v, keel::Allocator *scratchAlloc, Fn &&fn)
{
    if (v.isSparse()) {
        const SparseData *sd = SparseValueAccess::constData(v);
        if (sd->isLogical())
            return fn(sd->logicalMat());
    }
    return fn(SparseValueAccess::asLogical(v, scratchAlloc));
}

template <typename Fn>
auto withSparseAny(const Value &v, keel::Allocator *scratchAlloc, Fn &&fn)
{
    if (v.isSparse()) {
        const SparseData *sd = SparseValueAccess::constData(v);
        if (sd->isLogical()) return fn(sd->logicalMat());
        if (sd->isComplex()) return fn(sd->complexMat());
        return fn(sd->doubleMat());
    }
    if (v.isComplex()) return fn(SparseValueAccess::asComplex(v, scratchAlloc));
    return fn(SparseValueAccess::asDouble(v, scratchAlloc));
}

Value sparseUnaryMapRealKeel(const Value &v, keel::sparse::UnaryOp uop, keel::Allocator *a)
{
    keel::ArenaTemp scratch = keel::get_scratch(a);
    return withSparseAny(v, scratch.allocator(), [&](const auto &m) {
        return SparseValueAccess::makeDouble(keel::sparse::unary_map_real(m, uop, a), 0u, a);
    });
}

Value sparseUnaryMapKeel(const Value &v, keel::sparse::UnaryOp uop, keel::Allocator *a)
{
    if (v.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(a);
        return withSparseComplex(v, scratch.allocator(), [&](const auto &m) {
            return SparseValueAccess::makeComplex(keel::sparse::unary_map(m, uop, a), 0u, a);
        });
    }
    keel::ArenaTemp scratch = keel::get_scratch(a);
    return withSparseDouble(v, scratch.allocator(), [&](const auto &m) {
        return SparseValueAccess::makeDouble(keel::sparse::unary_map(m, uop, a), 0u, a);
    });
}

keel::sparse::CmpOp toKeelCmpOp(SparseBinaryOp op) noexcept
{
    switch (op) {
    case SparseBinaryOp::EQ:  return keel::sparse::CmpOp::Eq;
    case SparseBinaryOp::NE:  return keel::sparse::CmpOp::Ne;
    case SparseBinaryOp::LT:  return keel::sparse::CmpOp::Lt;
    case SparseBinaryOp::LE:  return keel::sparse::CmpOp::Le;
    case SparseBinaryOp::GT:  return keel::sparse::CmpOp::Gt;
    case SparseBinaryOp::GE:  return keel::sparse::CmpOp::Ge;
    case SparseBinaryOp::AND: return keel::sparse::CmpOp::And;
    case SparseBinaryOp::OR:  return keel::sparse::CmpOp::Or;
    case SparseBinaryOp::XOR: return keel::sparse::CmpOp::Xor;
    default:                  return keel::sparse::CmpOp::Eq;
    }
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
        auto avArr = coerce::viewComplex(a, scratch);
        auto bvArr = coerce::viewComplex(b, scratch);
        Value out = Value::matrix(m, n, ValueType::COMPLEX, mr);
        keel::c64 *dst = out.dataMut<keel::c64>();
        for (keel::usize j = 0; j < n; ++j) {
            keel::usize aj = (an == 1u) ? 0u : j, bj = (bn == 1u) ? 0u : j;
            for (keel::usize i = 0; i < m; ++i) {
                keel::usize ai = (am == 1u) ? 0u : i, bi = (bm == 1u) ? 0u : i;
                dst[i + j * m] = avArr[ai + aj * am] + signB * bvArr[bi + bj * bm];
            }
        }
        return out;
    }
    auto avArr = coerce::viewDouble(a, scratch);
    auto bvArr = coerce::viewDouble(b, scratch);
    Value out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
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
    keel::ArenaTemp scratch = keel::get_scratch(aPtr);
    keel::Allocator *sa = scratch.allocator();
    if (a.isScalar()) {
        if (anyComplex)
            return withSparseComplex(b, sa, [&](const auto &mb) {
                return SparseValueAccess::makeComplex(
                    keel::sparse::scale(mb, SparseValueAccess::elemComplex(a, 0u, 0u), aPtr), 0u, aPtr);
            });
        return withSparseDouble(b, sa, [&](const auto &mb) {
            return SparseValueAccess::makeDouble(
                keel::sparse::scale(mb, SparseValueAccess::elemDouble(a, 0u, 0u), aPtr), 0u, aPtr);
        });
    }
    if (b.isScalar()) {
        if (anyComplex)
            return withSparseComplex(a, sa, [&](const auto &ma) {
                return SparseValueAccess::makeComplex(
                    keel::sparse::scale(ma, SparseValueAccess::elemComplex(b, 0u, 0u), aPtr), 0u, aPtr);
            });
        return withSparseDouble(a, sa, [&](const auto &ma) {
            return SparseValueAccess::makeDouble(
                keel::sparse::scale(ma, SparseValueAccess::elemDouble(b, 0u, 0u), aPtr), 0u, aPtr);
        });
    }
    if (am != bm || an != bn)
        throw Error("Matrix dimensions must agree for .*.", 0, 0, "times", "", "numkit:dimagree");
    if (a.isLogical() && b.isLogical())
        return withSparseLogical(a, sa, [&](const auto &la) {
            return withSparseLogical(b, sa, [&](const auto &lb) {
                return SparseValueAccess::makeLogical(
                    SparseValueAccess::unwrap(keel::sparse::ewise_mul(la, lb, aPtr), "times"), 0u, aPtr);
            });
        });
    if (anyComplex)
        return withSparseComplex(a, sa, [&](const auto &ma) {
            return withSparseComplex(b, sa, [&](const auto &mb) {
                return SparseValueAccess::makeComplex(
                    SparseValueAccess::unwrap(keel::sparse::ewise_mul(ma, mb, aPtr), "times"), 0u, aPtr);
            });
        });
    return withSparseDouble(a, sa, [&](const auto &ma) {
        return withSparseDouble(b, sa, [&](const auto &mb) {
            return SparseValueAccess::makeDouble(
                SparseValueAccess::unwrap(keel::sparse::ewise_mul(ma, mb, aPtr), "times"), 0u, aPtr);
        });
    });
}

Value sparseTimesFull(const Value &sp, const Value &fullVal, keel::Allocator *a)
{
    const keel::usize sm = sp.dims().rows(), sn = sp.dims().cols();
    const keel::usize fm = fullVal.dims().rows(), fn = fullVal.dims().cols();
    const bool anyComplex = sp.isComplex() || fullVal.isComplex();
    keel::ArenaTemp scratch = keel::get_scratch(a);
    keel::Allocator *sa = scratch.allocator();
    if (fullVal.isScalar()) {
        if (anyComplex)
            return withSparseComplex(sp, sa, [&](const auto &ms) {
                return SparseValueAccess::makeComplex(
                    keel::sparse::scale(ms, elemAsComplex(fullVal, 0u), a), 0u, a);
            });
        return withSparseDouble(sp, sa, [&](const auto &ms) {
            return SparseValueAccess::makeDouble(
                keel::sparse::scale(ms, fullVal.toScalar(), a), 0u, a);
        });
    }
    if (sm == 1u && sn == 1u) {
        if (anyComplex)
            return withSparseComplex(fullVal, sa, [&](const auto &mf) {
                return SparseValueAccess::makeComplex(
                    keel::sparse::scale(mf, SparseValueAccess::elemComplex(sp, 0u, 0u), a), 0u, a);
            });
        return withSparseDouble(fullVal, sa, [&](const auto &mf) {
            return SparseValueAccess::makeDouble(
                keel::sparse::scale(mf, SparseValueAccess::elemDouble(sp, 0u, 0u), a), 0u, a);
        });
    }
    if ((sm != fm && sm != 1u && fm != 1u) || (sn != fn && sn != 1u && fn != 1u))
        throw Error("Matrix dimensions must agree for .*.", 0, 0, "times", "", "numkit:dimagree");

    if (anyComplex) {
        auto fv = coerce::viewComplex(fullVal, scratch);
        return withSparseComplex(sp, sa, [&](const auto &ms) {
            return SparseValueAccess::makeComplex(
                SparseValueAccess::unwrap(
                    keel::sparse::ewise_mul_dense_broadcast(ms, fv.data(), fm, fn, fm, a), "times"), 0u, a);
        });
    }
    auto fv = coerce::viewDouble(fullVal, scratch);
    return withSparseDouble(sp, sa, [&](const auto &ms) {
        return SparseValueAccess::makeDouble(
            SparseValueAccess::unwrap(
                keel::sparse::ewise_mul_dense_broadcast(ms, fv.data(), fm, fn, fm, a), "times"), 0u, a);
    });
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
    keel::ArenaTemp scratch = keel::get_scratch(aPtr);
    keel::Allocator *sa = scratch.allocator();

    if (bothSparse && m > 0u && n > 0u && am == bm && an == bn) {
        if (op == SparseBinaryOp::AND) {
            return withSparseLogical(a, sa, [&](const auto &la) {
                return withSparseLogical(b, sa, [&](const auto &lb) {
                    return SparseValueAccess::makeLogical(
                        SparseValueAccess::unwrap(keel::sparse::ewise_mul(la, lb, aPtr), "and"), 0u, aPtr);
                });
            });
        }
        const auto cmpOp = toKeelCmpOp(op);
        return withSparseDouble(a, sa, [&](const auto &ma) {
            return withSparseDouble(b, sa, [&](const auto &mb) {
                if (op == SparseBinaryOp::OR || op == SparseBinaryOp::XOR) {
                    for (keel::f64 x : ma.values)
                        if (keel::is_nan(x)) throw Error("NaN values cannot be converted to logicals.");
                    for (keel::f64 y : mb.values)
                        if (keel::is_nan(y)) throw Error("NaN values cannot be converted to logicals.");
                }
                return SparseValueAccess::makeLogical(
                    keel::sparse::ewise_cmp_sparse(ma, mb, cmpOp, aPtr), 0u, aPtr);
            });
        });
    }

    auto av = coerce::viewDouble(a, scratch), bv = coerce::viewDouble(b, scratch);
    Value denseOut = Value::matrix(m, n, ValueType::LOGICAL, aPtr);
    keel::u8 *dst = denseOut.logicalSpanMut().data();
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
    case SparseUnaryOp::UMINUS: {
        keel::ArenaTemp scratch = keel::get_scratch(a);
        if (v.isComplex())
            return withSparseComplex(v, scratch.allocator(), [&](const auto &mc) {
                return SparseValueAccess::makeComplex(keel::sparse::scale(mc, keel::c64(-1.0, 0.0), a), 0u, a);
            });
        return withSparseDouble(v, scratch.allocator(), [&](const auto &md) {
            return SparseValueAccess::makeDouble(keel::sparse::scale(md, -1.0, a), 0u, a);
        });
    }
    case SparseUnaryOp::NOT: {
        if (v.isComplex())
            throw Error("Complex values cannot be converted to logicals.");
        Value out = Value::forDimsUninit(v.dims(), ValueType::LOGICAL, a);
        keel::u8 *dst = out.logicalSpanMut().data();
        keel::fill_n(dst, v.numel(), keel::u8{1});
        const keel::usize m = v.dims().rows(), cols = v.dims().cols();
        const SparseData *sd = SparseValueAccess::constData(v);
        if (sd->isLogical()) {
            for (keel::usize j = 0; j < cols; ++j)
                for (keel::i64 p = sd->logicalMat().col_ptr[j]; p < sd->logicalMat().col_ptr[j + 1u]; ++p)
                    if (sd->logicalMat().values[keel::as<keel::usize>(p)] != 0)
                        dst[j * m + keel::as<keel::usize>(sd->logicalMat().row_idx[keel::as<keel::usize>(p)])] = 0;
        } else {
            for (keel::usize j = 0; j < cols; ++j)
                for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p) {
                    keel::f64 d = sd->doubleMat().values[keel::as<keel::usize>(p)];
                    if (keel::is_nan(d)) throw Error("NaN values cannot be converted to logicals.");
                    if (d != 0.0) dst[j * m + keel::as<keel::usize>(sd->doubleMat().row_idx[keel::as<keel::usize>(p)])] = 0;
                }
        }
        return out;
    }
    case SparseUnaryOp::ABS:   return sparseUnaryMapRealKeel(v, keel::sparse::UnaryOp::Abs, a);
    case SparseUnaryOp::REAL:  return sparseUnaryMapRealKeel(v, keel::sparse::UnaryOp::Real, a);
    case SparseUnaryOp::IMAG:  return sparseUnaryMapRealKeel(v, keel::sparse::UnaryOp::Imag, a);
    case SparseUnaryOp::CONJ:
        return v.isComplex() ? sparseUnaryMapKeel(v, keel::sparse::UnaryOp::Conj, a) : v;
    case SparseUnaryOp::SQRT: {
        if (v.isComplex())
            return sparseUnaryMapKeel(v, keel::sparse::UnaryOp::Sqrt, a);
        keel::ArenaTemp scratch = keel::get_scratch(a);
        return withSparseDouble(v, scratch.allocator(), [&](const auto &md) {
            for (keel::f64 d : md.values)
                if (d < 0.0)
                    return SparseValueAccess::makeComplex(keel::sparse::unary_sqrt_as_complex(md, a), 0u, a);
            return SparseValueAccess::makeDouble(
                keel::sparse::unary_map(md, keel::sparse::UnaryOp::Sqrt, a), 0u, a);
        });
    }
    case SparseUnaryOp::SIN:   return sparseUnaryMapKeel(v, keel::sparse::UnaryOp::Sin, a);
    case SparseUnaryOp::TAN:   return sparseUnaryMapKeel(v, keel::sparse::UnaryOp::Tan, a);
    case SparseUnaryOp::SIGN:  return sparseUnaryMapKeel(v, keel::sparse::UnaryOp::Sign, a);
    case SparseUnaryOp::FLOOR: return sparseUnaryMapKeel(v, keel::sparse::UnaryOp::Floor, a);
    case SparseUnaryOp::CEIL:  return sparseUnaryMapKeel(v, keel::sparse::UnaryOp::Ceil, a);
    case SparseUnaryOp::ROUND: return sparseUnaryMapKeel(v, keel::sparse::UnaryOp::Round, a);
    case SparseUnaryOp::FIX:   return sparseUnaryMapKeel(v, keel::sparse::UnaryOp::Fix, a);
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
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            keel::Allocator *sa = scratch.allocator();
            if (a.isComplex() || b.isComplex())
                return withSparseComplex(a, sa, [&](const auto &ma) {
                    return withSparseComplex(b, sa, [&](const auto &mb) {
                        return SparseValueAccess::makeComplex(
                            SparseValueAccess::unwrap(
                                keel::sparse::add(ma, keel::c64(1.0, 0.0), mb, keel::c64(sB, 0.0), mr), "plus"), 0u, mr);
                    });
                });
            return withSparseDouble(a, sa, [&](const auto &ma) {
                return withSparseDouble(b, sa, [&](const auto &mb) {
                    return SparseValueAccess::makeDouble(
                        SparseValueAccess::unwrap(
                            keel::sparse::add(ma, 1.0, mb, sB, mr), "plus"), 0u, mr);
                });
            });
        }
        return sparseDenseAddSub(a, b, sB, mr);
    }
    if (op == SparseBinaryOp::TIMES) {
        if (a.isSparse() && b.isSparse()) return sparseTimesSparse(a, b, mr);
        return a.isSparse() ? sparseTimesFull(a, b, mr) : sparseTimesFull(b, a, mr);
    }
    if (op == SparseBinaryOp::RDIVIDE) {
        if (a.isSparse() && b.isScalar()) {
            keel::c64 bz = elemAsComplex(b, 0u);
            if (bz != keel::c64(0.0, 0.0) && keel::is_finite(bz.real()) && keel::is_finite(bz.imag())) {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                if (a.isComplex() || b.isComplex())
                    return withSparseComplex(a, scratch.allocator(), [&](const auto &ma) {
                        return SparseValueAccess::makeComplex(
                            keel::sparse::scale(ma, keel::c64(1.0, 0.0) / bz, mr), 0u, mr);
                    });
                return withSparseDouble(a, scratch.allocator(), [&](const auto &ma) {
                    return SparseValueAccess::makeDouble(
                        keel::sparse::scale(ma, 1.0 / bz.real(), mr), 0u, mr);
                });
            }
        }
        return Value();
    }
    if (op == SparseBinaryOp::POWER) {
        if (a.isSparse() && b.isScalar() && !b.isComplex()) {
            keel::f64 p = b.toScalar();
            if (keel::is_finite(p) && p > 0.0) {
                keel::ArenaTemp scratch = keel::get_scratch(mr);
                if (a.isComplex())
                    return withSparseComplex(a, scratch.allocator(), [&](const auto &ma) {
                        return SparseValueAccess::makeComplex(keel::sparse::pow_scalar(ma, p, mr), 0u, mr);
                    });
                return withSparseDouble(a, scratch.allocator(), [&](const auto &ma) {
                    return SparseValueAccess::makeDouble(keel::sparse::pow_scalar(ma, p, mr), 0u, mr);
                });
            }
        }
        return Value();
    }
    return sparseCmpLogical(a, b, op, mr);
}

Value sparseSum(const Value &v, keel::i64 dim, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (dim > 2)
        return v.isLogical() ? SparseValueAccess::makeDouble(SparseValueAccess::asDouble(v, a), 0u, a) : v;
    const keel::i32 d32 = keel::as<keel::i32>(dim);
    keel::ArenaTemp scratch = keel::get_scratch(a);
    if (v.isComplex())
        return withSparseComplex(v, scratch.allocator(), [&](const auto &mc) {
            return SparseValueAccess::makeComplex(keel::sparse::reduce_sum(mc, d32, a), 0u, a);
        });
    return withSparseDouble(v, scratch.allocator(), [&](const auto &md) {
        return SparseValueAccess::makeDouble(keel::sparse::reduce_sum(md, d32, a), 0u, a);
    });
}

Value sparseProd(const Value &v, keel::i64 dim, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (dim > 2) return v;
    const keel::i32 d32 = keel::as<keel::i32>(dim);
    keel::ArenaTemp scratch = keel::get_scratch(a);
    if (v.isComplex())
        return withSparseComplex(v, scratch.allocator(), [&](const auto &mc) {
            return SparseValueAccess::makeComplex(keel::sparse::reduce_prod(mc, d32, a), 0u, a);
        });
    return withSparseDouble(v, scratch.allocator(), [&](const auto &md) {
        return SparseValueAccess::makeDouble(keel::sparse::reduce_prod(md, d32, a), 0u, a);
    });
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
    if (denom == 0.0) return toFull(s, a);
    return toFull(sparseBinary(s, Value::scalar(denom, a), SparseBinaryOp::RDIVIDE, a), a);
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

void sparseMinMax(const Value &v, keel::i64 dim, bool isMax, bool omitNan,
                  keel::u8 cmpMode, keel::MutArrayRef<Value> outs,
                  keel::Allocator *alloc)
{
    if (outs.empty()) return;
    keel::Allocator *a = pickAlloc(alloc);
    const bool wantIdx = outs.size() >= 2u;
    const keel::i32 d32 = (dim > 2) ? 3 : keel::as<keel::i32>(dim);
    keel::ArenaTemp scratch = keel::get_scratch(a);
    keel::Array<keel::f64> idxArr(scratch.allocator());
    keel::Array<keel::f64> *idxPtr = wantIdx ? &idxArr : nullptr;

    auto makeIdxVal = [&](keel::usize r, keel::usize c) -> Value {
        Value iv = Value::matrix(r, c, ValueType::DOUBLE, a);
        if (r * c > 0u && idxArr.size() == r * c) {
            keel::copy_n(idxArr.data(), r * c, iv.dataMut<keel::f64>());
        }
        return iv;
    };

    if (dim > 2) {
        outs[0] = v;
        if (wantIdx) {
            Value iv = Value::matrix(v.dims().rows(), v.dims().cols(), ValueType::DOUBLE, a);
            keel::fill_n(iv.dataMut<keel::f64>(), v.dims().rows() * v.dims().cols(), 1.0);
            outs[1] = keel::move(iv);
        }
        return;
    }

    if (v.isComplex()) {
        withSparseComplex(v, scratch.allocator(), [&](const auto &mc) {
            auto rm = keel::sparse::reduce_minmax(mc, d32, isMax, omitNan, cmpMode, idxPtr, a);
            const keel::usize orow = rm.rows, ocol = rm.cols;
            outs[0] = SparseValueAccess::makeComplex(keel::move(rm), 0u, a);
            if (wantIdx) outs[1] = makeIdxVal(orow, ocol);
        });
    } else if (v.isLogical()) {
        withSparseLogical(v, scratch.allocator(), [&](const auto &ml) {
            auto rm = keel::sparse::reduce_minmax(ml, d32, isMax, omitNan, cmpMode, idxPtr, a);
            const keel::usize orow = rm.rows, ocol = rm.cols;
            outs[0] = SparseValueAccess::makeLogical(keel::move(rm), 0u, a);
            if (wantIdx) outs[1] = makeIdxVal(orow, ocol);
        });
    } else {
        withSparseDouble(v, scratch.allocator(), [&](const auto &md) {
            auto rm = keel::sparse::reduce_minmax(md, d32, isMax, omitNan, cmpMode, idxPtr, a);
            const keel::usize orow = rm.rows, ocol = rm.cols;
            outs[0] = SparseValueAccess::makeDouble(keel::move(rm), 0u, a);
            if (wantIdx) outs[1] = makeIdxVal(orow, ocol);
        });
    }
}

Value sparseAnyAll(const Value &v, keel::i64 dim, bool isAny, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const keel::i32 d32 = (dim > 2) ? 3 : keel::as<keel::i32>(dim);
    keel::ArenaTemp scratch = keel::get_scratch(a);
    return withSparseAny(v, scratch.allocator(), [&](const auto &m) {
        return SparseValueAccess::makeLogical(keel::sparse::reduce_any_all(m, d32, isAny, a), 0u, a);
    });
}

} // namespace numkit
