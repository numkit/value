#include <numkit/value/sparse_ops.hpp>

#include <keel/arena.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/detail/heap_object.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {
namespace {

keel::Allocator *pickAlloc(keel::Allocator *a) noexcept
{
    return a ? a : keel::default_allocator();
}

Value toRowVec1(keel::ArrayRef<keel::i64> arr, bool oneBased, keel::Allocator *mr)
{
    const keel::usize n = arr.size();
    Value out = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    for (keel::usize k = 0u; k < n; ++k) {
        dst[k] = (arr[k] >= 0) ? keel::as<keel::f64>(arr[k] + (oneBased ? 1 : 0)) : 0.0;
    }
    return out;
}

template <typename Fn>
auto withSparsePattern(const Value &a, keel::StringRef fn, keel::Allocator *mr, Fn &&cb)
{
    if (a.dims().ndim() > 2)
        throw Error("Sparse operation supports only 2-D inputs.", 0, 0, fn, "", "numkit:not2D");
    if (a.isSparse()) {
        const SparseData *sd = SparseValueAccess::constData(a);
        if (sd->isLogical()) return cb(sd->logicalMat());
        if (sd->isComplex()) return cb(sd->complexMat());
        return cb(sd->doubleMat());
    }
    if (a.isComplex()) return cb(SparseValueAccess::asComplex(a, mr));
    return cb(SparseValueAccess::asDouble(a, mr));
}

Value buildRowPermSparse(keel::ArrayRef<keel::i64> perm, keel::Allocator *mr)
{
    const keel::usize n = perm.size();
    keel::Array<keel::i64> r(mr), c(mr);
    keel::Array<keel::f64> v(mr);
    r.resize(n);
    c.resize(n);
    v.resize(n, 1.0);
    for (keel::usize k = 0u; k < n; ++k) {
        r[k] = keel::as<keel::i64>(k);
        c[k] = perm[k];
    }
    return SparseValueAccess::makeDouble(
        SparseValueAccess::triplets<keel::f64>(n, n, r.as_ref(), c.as_ref(), v.as_ref(), mr, "ilu"), 0u, mr);
}

} // namespace

Value sparseConvertFromDense(const Value &d, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (d.isSparse()) return d;
    if (d.dims().ndim() > 2)
        throw Error("spconvert: input must be 2-D.", 0, 0, "spconvert", "", "numkit:spconvert:not2D");
    const keel::usize cols = d.dims().cols();
    const keel::usize rows = d.dims().rows();
    if (cols != 3u && cols != 4u)
        throw Error("spconvert: input must have 3 or 4 columns [i, j, v(, im)].",
                    0, 0, "spconvert", "", "numkit:spconvert:badCols");
    if (!d.isNumeric() || d.isComplex())
        throw Error("spconvert: dense input must be real numeric.",
                    0, 0, "spconvert", "", "numkit:spconvert:badType");
    if (rows == 0u)
        return SparseValueAccess::makeDouble(keel::sparse::SparseMatrix<keel::f64>(0u, 0u, mr), 0u, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dv = coerce::viewDouble(d, scratch);
    keel::Array<keel::i64> ri(mr), ci(mr);
    keel::Array<keel::c64> cv(mr);
    ri.reserve(rows);
    ci.reserve(rows);
    cv.reserve(rows);

    keel::usize maxR = 0u, maxC = 0u;
    for (keel::usize k = 0u; k < rows; ++k) {
        const keel::f64 rv = dv[k];
        const keel::f64 cval = dv[k + rows];
        if (!keel::is_finite(rv) || rv < 1.0 || keel::floor(rv) != rv ||
            !keel::is_finite(cval) || cval < 1.0 || keel::floor(cval) != cval) {
            throw Error("spconvert: subscripts must be positive integers.",
                        0, 0, "spconvert", "", "numkit:spconvert:badIndex");
        }
        const keel::usize ir = keel::as<keel::usize>(rv);
        const keel::usize ic = keel::as<keel::usize>(cval);
        if (ir > maxR) maxR = ir;
        if (ic > maxC) maxC = ic;
        const keel::f64 re = dv[k + 2u * rows];
        const keel::f64 im = (cols == 4u) ? dv[k + 3u * rows] : 0.0;
        if (re != 0.0 || im != 0.0) {
            ri.push_back(keel::as<keel::i64>(ir - 1u));
            ci.push_back(keel::as<keel::i64>(ic - 1u));
            cv.push_back(keel::c64(re, im));
        }
    }
    return SparseValueAccess::buildFromTripletArrays(maxR, maxC, false, cols == 4u, ri, ci, cv, mr);
}

Value sparseAmd(const Value &a, const Value &opts, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (a.dims().ndim() > 2 || a.dims().rows() != a.dims().cols())
        throw Error("amd: input matrix must be square.", 0, 0, "amd", "", "numkit:amd:notSquare");
    if (!opts.isUnset() && !opts.isStruct())
        throw Error("amd: second argument must be a struct.", 0, 0, "amd", "", "numkit:amd:badOpts");
    keel::Array<keel::i64> perm(mr);
    withSparsePattern(a, "amd", mr, [&](const auto &mat) {
        keel::sparse::amd_order(mat, perm, mr);
    });
    return toRowVec1(perm.as_ref(), true, mr);
}

void sparseSymamd(const Value &a, const Value & /*knobs*/, keel::MutArrayRef<Value> outs,
                  keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (a.dims().ndim() > 2 || a.dims().rows() != a.dims().cols())
        throw Error("symamd: input matrix must be square.", 0, 0, "symamd", "", "numkit:symamd:notSquare");
    keel::Array<keel::i64> perm(mr);
    withSparsePattern(a, "symamd", mr, [&](const auto &mat) {
        keel::sparse::symamd_order(mat, perm, mr);
    });
    if (!outs.empty()) outs[0] = toRowVec1(perm.as_ref(), true, mr);
    if (outs.size() >= 2u) {
        Value st = Value::matrix(1u, 7u, ValueType::DOUBLE, mr);
        outs[1] = keel::move(st);
    }
}

void sparseColamd(const Value &a, const Value & /*knobs*/, keel::MutArrayRef<Value> outs,
                  keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (a.dims().ndim() > 2)
        throw Error("colamd: input must be 2-D.", 0, 0, "colamd", "", "numkit:colamd:not2D");
    keel::Array<keel::i64> perm(mr);
    keel::i64 stats[20] = {};
    withSparsePattern(a, "colamd", mr, [&](const auto &mat) {
        keel::sparse::colamd_order(mat, perm, stats, mr);
    });
    if (!outs.empty()) outs[0] = toRowVec1(perm.as_ref(), true, mr);
    if (outs.size() >= 2u) {
        Value st = Value::matrix(1u, 20u, ValueType::DOUBLE, mr);
        keel::f64 *dst = st.dataMut<keel::f64>();
        for (keel::usize k = 0u; k < 20u; ++k) dst[k] = keel::as<keel::f64>(stats[k]);
        outs[1] = keel::move(st);
    }
}

Value sparseSprank(const Value &a, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    auto res = withSparsePattern(a, "sprank", mr, [&](const auto &mat) {
        return keel::sparse::dmperm(mat, mr);
    });
    return Value::scalar(keel::as<keel::f64>(res.sprank), mr);
}

void sparseDmperm(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    auto res = withSparsePattern(a, "dmperm", mr, [&](const auto &mat) {
        return keel::sparse::dmperm(mat, mr);
    });
    if (outs.size() <= 1u) {
        if (!outs.empty()) outs[0] = toRowVec1(res.row_match.as_ref(), true, mr);
        return;
    }
    outs[0] = toRowVec1(res.p.as_ref(), true, mr);
    outs[1] = toRowVec1(res.q.as_ref(), true, mr);
    if (outs.size() >= 3u) outs[2] = toRowVec1(res.r.as_ref(), true, mr);
    if (outs.size() >= 4u) outs[3] = toRowVec1(res.s.as_ref(), true, mr);
    for (keel::usize k = 4u; k < outs.size(); ++k)
        outs[k] = Value::matrix(1u, 5u, ValueType::DOUBLE, mr);
}

void sparseEtree(const Value &a, const Value &mode, keel::MutArrayRef<Value> outs,
                 keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    bool isCol = false;
    if (!mode.isUnset()) {
        if (!mode.isText())
            throw Error("etree: mode must be 'sym' or 'col'.", 0, 0, "etree", "", "numkit:etree:badMode");
        keel::String s = mode.toString();
        s.to_ascii_lower_in_place();
        if (s == "col") isCol = true;
        else if (s == "sym") isCol = false;
        else throw Error("etree: unknown mode (expected 'sym' or 'col').",
                         0, 0, "etree", "", "numkit:etree:badMode");
    }
    if (a.dims().ndim() > 2)
        throw Error("etree: input must be 2-D.", 0, 0, "etree", "", "numkit:etree:not2D");
    if (!isCol && a.dims().rows() != a.dims().cols())
        throw Error("etree: symmetric mode requires a square matrix.",
                    0, 0, "etree", "", "numkit:etree:notSquare");

    keel::Array<keel::i64> parent(mr);
    withSparsePattern(a, "etree", mr, [&](const auto &mat) {
        if (isCol) keel::sparse::etree_col(mat, parent, mr);
        else keel::sparse::etree_sym(mat, parent, mr);
    });
    if (!outs.empty()) outs[0] = toRowVec1(parent.as_ref(), true, mr);
    if (outs.size() >= 2u) {
        keel::Array<keel::i64> post(mr);
        keel::sparse::etree_postorder(parent.as_ref(), post, mr);
        outs[1] = toRowVec1(post.as_ref(), true, mr);
    }
}

void sparseSymbfact(const Value &a, const Value &kind, const Value &mode,
                    keel::MutArrayRef<Value> outs, keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    auto skind = keel::sparse::SymbfactKind::SymUpper;
    if (!kind.isUnset()) {
        if (!kind.isText())
            throw Error("symbfact: type flag must be a string.", 0, 0, "symbfact", "", "numkit:symbfact:badFlag");
        keel::String s = kind.toString();
        s.to_ascii_lower_in_place();
        if (s == "sym" || s == "upper") skind = keel::sparse::SymbfactKind::SymUpper;
        else if (s == "lo" || s == "lower") skind = keel::sparse::SymbfactKind::SymLower;
        else if (s == "col") skind = keel::sparse::SymbfactKind::Col;
        else if (s == "row") skind = keel::sparse::SymbfactKind::Row;
        else throw Error("symbfact: unknown type option.", 0, 0, "symbfact", "", "numkit:symbfact:badFlag");
    }
    bool lowerOut = false;
    if (!mode.isUnset()) {
        if (!mode.isText())
            throw Error("symbfact: mode flag must be 'lower' or 'upper'.",
                        0, 0, "symbfact", "", "numkit:symbfact:badMode");
        keel::String m = mode.toString();
        m.to_ascii_lower_in_place();
        if (m == "lower") lowerOut = true;
        else if (m == "upper") lowerOut = false;
        else throw Error("symbfact: unknown mode option.", 0, 0, "symbfact", "", "numkit:symbfact:badMode");
    }

    const bool needR = (outs.size() >= 5u);
    auto res = withSparsePattern(a, "symbfact", mr, [&](const auto &mat) {
        return keel::sparse::symbfact(mat, skind, needR, mr);
    });
    if (!res.is_ok())
        throw Error("symbfact: matrix must be square for symmetric/lower factor.",
                    0, 0, "symbfact", "", "numkit:symbfact:notSquare");
    if (!outs.empty()) outs[0] = toRowVec1(res->count.as_ref(), false, mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(res->height), mr);
    if (outs.size() >= 3u) outs[2] = toRowVec1(res->parent.as_ref(), true, mr);
    if (outs.size() >= 4u) outs[3] = toRowVec1(res->post.as_ref(), true, mr);
    if (outs.size() >= 5u) {
        auto R = lowerOut ? keel::sparse::transpose(res->R, false, mr) : keel::move(res->R);
        auto L = keel::sparse::cast<keel::u8>(R, mr);
        outs[4] = SparseValueAccess::makeLogical(keel::move(L), 0u, mr);
    }
}

void sparseIlu(const Value &a, const Value &optsVal, keel::MutArrayRef<Value> outs,
               keel::Allocator *alloc)
{
    keel::Allocator *mr = pickAlloc(alloc);
    if (!a.isSparse())
        throw Error("ilu: input matrix must be sparse.", 0, 0, "ilu", "", "numkit:ilu:notSparse");
    if (a.dims().ndim() > 2 || a.dims().rows() != a.dims().cols())
        throw Error("ilu: input matrix must be square.", 0, 0, "ilu", "", "numkit:ilu:notSquare");

    keel::sparse::IluOptions opts;
    if (!optsVal.isUnset()) {
        if (!optsVal.isStruct())
            throw Error("ilu: second argument must be an options struct.",
                        0, 0, "ilu", "", "numkit:ilu:badOpts");
        const auto &f = structs::fields(optsVal);
        if (const Value *tv = f.get("type")) {
            keel::String s = tv->toString();
            s.to_ascii_lower_in_place();
            if (s == "nofill") opts.type = keel::sparse::IluType::NoFill;
            else if (s == "crout") opts.type = keel::sparse::IluType::Crout;
            else if (s == "ilutp") opts.type = keel::sparse::IluType::Ilutp;
            else throw Error("ilu: unknown type option.", 0, 0, "ilu", "", "numkit:ilu:badType");
        }
        if (const Value *dv = f.get("droptol")) opts.droptol = dv->toScalar();
        if (const Value *mv = f.get("milu")) {
            keel::String s = mv->toString();
            s.to_ascii_lower_in_place();
            if (s == "off") opts.milu = keel::sparse::MiluMode::Off;
            else if (s == "row") opts.milu = keel::sparse::MiluMode::Row;
            else if (s == "col") opts.milu = keel::sparse::MiluMode::Col;
            else throw Error("ilu: milu must be 'off', 'row', or 'col'.",
                             0, 0, "ilu", "", "numkit:ilu:badMilu");
        }
        if (const Value *uv = f.get("udiag")) opts.udiag = (uv->toScalar() != 0.0);
        if (const Value *th = f.get("thresh")) opts.thresh = th->toScalar();
    }

    if (a.isComplex()) {
        auto res = keel::sparse::ilu(SparseValueAccess::asComplex(a, mr), opts, mr);
        if (!res.is_ok())
            throw Error("ilu: zero pivot encountered.", 0, 0, "ilu", "", "numkit:ilu:zeroPivot");
        if (!outs.empty()) outs[0] = SparseValueAccess::makeComplex(keel::move(res->L), 0u, mr);
        if (outs.size() >= 2u) outs[1] = SparseValueAccess::makeComplex(keel::move(res->U), 0u, mr);
        if (outs.size() >= 3u) outs[2] = buildRowPermSparse(res->p.as_ref(), mr);
        return;
    }

    auto res = keel::sparse::ilu(SparseValueAccess::asDouble(a, mr), opts, mr);
    if (!res.is_ok())
        throw Error("ilu: zero pivot encountered.", 0, 0, "ilu", "", "numkit:ilu:zeroPivot");
    if (!outs.empty()) outs[0] = SparseValueAccess::makeDouble(keel::move(res->L), 0u, mr);
    if (outs.size() >= 2u) outs[1] = SparseValueAccess::makeDouble(keel::move(res->U), 0u, mr);
    if (outs.size() >= 3u) outs[2] = buildRowPermSparse(res->p.as_ref(), mr);
}

Value SparseValueAccess::toSingle(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (!v.isSparse())
        return fromDense(v, a).isSparse() ? toSingle(fromDense(v, a), a) : Value();
    const SparseData *sd = constData(v);
    if (sd->isSingle)
        return v;
    const keel::usize m = v.dims().rows();
    const keel::usize n = v.dims().cols();
    if (sd->isComplex()) {
        keel::sparse::SparseMatrix<keel::c64> out(m, n, a);
        for (keel::usize j = 0u; j < n; ++j) {
            for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p) {
                const keel::usize pu = keel::as<keel::usize>(p);
                const keel::c64 z = sd->complexMat().values[pu];
                const keel::f64 zr = keel::as<keel::f64>(keel::as<keel::f32>(z.real()));
                const keel::f64 zi = keel::as<keel::f64>(keel::as<keel::f32>(z.imag()));
                if (zr != 0.0 || zi != 0.0) {
                    out.row_idx.push_back(sd->complexMat().row_idx[pu]);
                    out.values.push_back(keel::c64(zr, zi));
                }
            }
            out.col_ptr[j + 1u] = keel::as<keel::i64>(out.row_idx.size());
        }
        Value res = makeComplex(keel::move(out), sd->nzmax, a);
        res.mutableHeap()->type = ValueType::COMPLEX_SINGLE;
        mutableData(res)->isSingle = true;
        return res;
    }
    auto src = asDouble(v, a);
    keel::sparse::SparseMatrix<keel::f64> out(m, n, a);
    for (keel::usize j = 0u; j < n; ++j) {
        for (keel::i64 p = src.col_ptr[j]; p < src.col_ptr[j + 1u]; ++p) {
            const keel::usize pu = keel::as<keel::usize>(p);
            const keel::f64 sv = keel::as<keel::f64>(keel::as<keel::f32>(src.values[pu]));
            if (sv != 0.0) {
                out.row_idx.push_back(src.row_idx[pu]);
                out.values.push_back(sv);
            }
        }
        out.col_ptr[j + 1u] = keel::as<keel::i64>(out.row_idx.size());
    }
    Value res = makeDouble(keel::move(out), sd->nzmax, a);
    res.mutableHeap()->type = ValueType::SINGLE;
    mutableData(res)->isSingle = true;
    return res;
}

Value SparseValueAccess::toDouble(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (!v.isSparse())
        return fromDense(v, a);
    const SparseData *sd = constData(v);
    if (!sd->isLogical() && !sd->isSingle)
        return v;
    if (sd->isComplex())
        return makeComplex(asComplex(v, a), sd->nzmax, a);
    return makeDouble(asDouble(v, a), sd->nzmax, a);
}

Value SparseValueAccess::toLogical(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = constData(v);
    if (sd->isLogical())
        return v;
    if (sd->isComplex()) {
        for (keel::usize k = 0u; k < sd->complexMat().values.size(); ++k) {
            const keel::c64 z = sd->complexMat().values[k];
            if (z.imag() != 0.0)
                throw Error("Complex values cannot be converted to logicals",
                            0, 0, "logical", "", "numkit:logical:complex");
            if (keel::is_nan(z.real()))
                throw Error("NaN values cannot be converted to logical values",
                            0, 0, "logical", "", "numkit:logical:nan");
        }
        return makeLogical(asLogical(v, a), sd->nzmax, a);
    }
    for (keel::usize k = 0u; k < sd->doubleMat().values.size(); ++k) {
        if (keel::is_nan(sd->doubleMat().values[k]))
            throw Error("NaN values cannot be converted to logical values",
                        0, 0, "logical", "", "numkit:logical:nan");
    }
    return makeLogical(asLogical(v, a), sd->nzmax, a);
}

Value SparseValueAccess::fromDense(const Value &v, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (v.isSparse())
        return v;
    if (v.isLogical())
        return makeLogical(asLogical(v, a), 0u, a);
    if (v.isComplex())
        return makeComplex(asComplex(v, a), 0u, a);
    return makeDouble(asDouble(v, a), 0u, a);
}

} // namespace numkit
