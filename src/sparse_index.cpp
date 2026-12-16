#include <numkit/value/sparse_ops.hpp>

#include <keel/hash_map.h>
#include <keel/math.h>
#include <numkit/value/error.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {
namespace {

keel::Allocator *pickAlloc(keel::Allocator *a) noexcept
{
    return a ? a : keel::default_allocator();
}

void appendDenseTriplets(const Value &v, keel::Array<keel::i64> &rows,
                         keel::Array<keel::i64> &cols, keel::Array<keel::c64> &vals,
                         keel::usize colOffset, keel::usize rowOffset,
                         bool &outHasComplex)
{
    const keel::usize m = v.dims().rows();
    const keel::usize n = v.dims().cols();
    if (m == 0u || n == 0u)
        return;
    keel::ArenaTemp scratch = keel::get_scratch(nullptr);
    if (v.isComplex()) {
        outHasComplex = true;
        auto cv = coerce::viewComplex(v, scratch);
        for (keel::usize j = 0; j < n; ++j) {
            for (keel::usize i = 0; i < m; ++i) {
                keel::c64 z = cv[i + j * m];
                if (z.real() != 0.0 || z.imag() != 0.0) {
                    rows.push_back(keel::as<keel::i64>(rowOffset + i));
                    cols.push_back(keel::as<keel::i64>(colOffset + j));
                    vals.push_back(z);
                }
            }
        }
        return;
    }
    auto dv = coerce::viewDouble(v, scratch);
    for (keel::usize j = 0; j < n; ++j) {
        for (keel::usize i = 0; i < m; ++i) {
            keel::f64 d = dv[i + j * m];
            if (d != 0.0) {
                rows.push_back(keel::as<keel::i64>(rowOffset + i));
                cols.push_back(keel::as<keel::i64>(colOffset + j));
                vals.push_back(keel::c64(d, 0.0));
            }
        }
    }
}

} // namespace

Value sparseReshape(const Value &v, keel::usize rows, keel::usize cols, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const keel::usize oldM = v.dims().rows();
    const keel::usize oldN = v.dims().cols();
    if (rows * cols != oldM * oldN)
        throw Error("reshape: number of elements must not change.",
                    0, 0, "reshape", "", "numkit:reshape:numelMismatch");
    const SparseData *sd = SparseValueAccess::constData(v);
    keel::Array<keel::i64> rIdx(a), cIdx(a);
    if (sd->isLogical()) {
        keel::Array<keel::u8> vals(a);
        for (keel::usize j = 0; j < oldN; ++j) {
            for (keel::i64 p = sd->logicalMat().col_ptr[j]; p < sd->logicalMat().col_ptr[j + 1u]; ++p) {
                keel::usize pu = keel::as<keel::usize>(p);
                keel::usize lin = j * oldM + keel::as<keel::usize>(sd->logicalMat().row_idx[pu]);
                rIdx.push_back(keel::as<keel::i64>(lin % rows));
                cIdx.push_back(keel::as<keel::i64>(lin / rows));
                vals.push_back(sd->logicalMat().values[pu]);
            }
        }
        return SparseValueAccess::makeLogical(
            SparseValueAccess::triplets<keel::u8>(rows, cols, rIdx.as_ref(), cIdx.as_ref(), vals.as_ref(), a, "reshape"), 0u, a);
    }
    if (sd->isComplex()) {
        keel::Array<keel::c64> vals(a);
        for (keel::usize j = 0; j < oldN; ++j) {
            for (keel::i64 p = sd->complexMat().col_ptr[j]; p < sd->complexMat().col_ptr[j + 1u]; ++p) {
                keel::usize pu = keel::as<keel::usize>(p);
                keel::usize lin = j * oldM + keel::as<keel::usize>(sd->complexMat().row_idx[pu]);
                rIdx.push_back(keel::as<keel::i64>(lin % rows));
                cIdx.push_back(keel::as<keel::i64>(lin / rows));
                vals.push_back(sd->complexMat().values[pu]);
            }
        }
        return SparseValueAccess::makeComplex(
            SparseValueAccess::triplets<keel::c64>(rows, cols, rIdx.as_ref(), cIdx.as_ref(), vals.as_ref(), a, "reshape"), 0u, a);
    }
    keel::Array<keel::f64> vals(a);
    for (keel::usize j = 0; j < oldN; ++j) {
        for (keel::i64 p = sd->doubleMat().col_ptr[j]; p < sd->doubleMat().col_ptr[j + 1u]; ++p) {
            keel::usize pu = keel::as<keel::usize>(p);
            keel::usize lin = j * oldM + keel::as<keel::usize>(sd->doubleMat().row_idx[pu]);
            rIdx.push_back(keel::as<keel::i64>(lin % rows));
            cIdx.push_back(keel::as<keel::i64>(lin / rows));
            vals.push_back(sd->doubleMat().values[pu]);
        }
    }
    return SparseValueAccess::makeDouble(
        SparseValueAccess::triplets<keel::f64>(rows, cols, rIdx.as_ref(), cIdx.as_ref(), vals.as_ref(), a, "reshape"), 0u, a);
}

Value sparseConcat(const Value *elems, keel::usize count, keel::usize dim, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    if (dim > 1u)
        throw Error("Sparse arrays are strictly 2-D.", 0, 0, "cat", "", "numkit:sparse:ndNotSupported");
    bool allLogical = true, anyComplex = false, haveNonEmpty = false;
    keel::usize outRows = 0u, outCols = 0u;
    for (keel::usize i = 0; i < count; ++i) {
        const Value &el = elems[i];
        if (!el.isNumeric() && !el.isLogical())
            throw Error("Cannot concatenate sparse array with non-numeric value.",
                        0, 0, "cat", "", "numkit:cat:invalidType");
        if (el.dims().ndim() > 2)
            throw Error("Sparse arrays are strictly 2-D.", 0, 0, "cat", "", "numkit:sparse:ndNotSupported");
        if (!el.isLogical()) allLogical = false;
        if (el.isComplex()) anyComplex = true;
        const keel::usize er = el.dims().rows(), ec = el.dims().cols();
        if (el.isEmpty() && er == 0u && ec == 0u) continue;
        if (dim == 1u) {
            if (!haveNonEmpty) { outRows = er; haveNonEmpty = true; }
            else if (er != outRows)
                throw Error("Dimensions of arrays being concatenated are not consistent.",
                            0, 0, "horzcat", "", "numkit:horzcat:dimensionMismatch");
            outCols += ec;
        } else {
            if (!haveNonEmpty) { outCols = ec; haveNonEmpty = true; }
            else if (ec != outCols)
                throw Error("Dimensions of arrays being concatenated are not consistent.",
                            0, 0, "vertcat", "", "numkit:vertcat:dimensionMismatch");
            outRows += er;
        }
    }
    if (!haveNonEmpty) outRows = outCols = 0u;

    keel::Array<keel::i64> rIdx(a), cIdx(a);
    keel::Array<keel::c64> cVals(a);
    keel::usize rOff = 0u, cOff = 0u;
    for (keel::usize i = 0; i < count; ++i) {
        const Value &el = elems[i];
        if (el.isEmpty() && el.dims().rows() == 0u && el.dims().cols() == 0u) continue;
        if (el.isSparse()) SparseValueAccess::appendSparseTriplets(el, rIdx, cIdx, cVals, cOff, rOff, anyComplex);
        else appendDenseTriplets(el, rIdx, cIdx, cVals, cOff, rOff, anyComplex);
        if (dim == 1u) cOff += el.dims().cols();
        else rOff += el.dims().rows();
    }
    return SparseValueAccess::buildFromTripletArrays(outRows, outCols, allLogical, anyComplex, rIdx, cIdx, cVals, a);
}

Value sparseIndexGet1D(const Value &v, const keel::usize *indices, keel::usize count,
                       const Dims &shape, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    const keel::usize m = v.dims().rows(), total = v.numel();
    keel::usize outM = shape.rows(), outN = shape.cols();
    if (outM * outN != count || count == 0u) {
        bool colResult = (v.dims().cols() == 1u && v.dims().rows() > 1u);
        if (outM * outN != count) {
            outM = colResult ? count : 1u;
            outN = colResult ? 1u : count;
        }
    }
    keel::Array<keel::i64> ri(a), ci(a);
    keel::Array<keel::c64> cv(a);
    for (keel::usize k = 0; k < count; ++k) {
        keel::usize lin = indices ? indices[k] : k;
        if (lin >= total)
            throw Error("Index exceeds the number of array elements.", 0, 0, "subsref", "", "numkit:badsubscript");
        keel::c64 val = SparseValueAccess::elemComplex(v, lin % m, lin / m);
        if (val.real() != 0.0 || val.imag() != 0.0) {
            ri.push_back(keel::as<keel::i64>(k % outM));
            ci.push_back(keel::as<keel::i64>(k / outM));
            cv.push_back(val);
        }
    }
    return SparseValueAccess::buildFromTripletArrays(outM, outN, sd->isLogical(), sd->isComplex(), ri, ci, cv, a);
}

Value sparseIndexGet2D(const Value &v, const keel::usize *rowIdx, keel::usize nrows,
                       const keel::usize *colIdx, keel::usize ncols, keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    keel::Array<keel::i64> ri(a), ci(a);
    keel::Array<keel::c64> cv(a);
    for (keel::usize j = 0; j < ncols; ++j) {
        keel::usize col = colIdx ? colIdx[j] : j;
        for (keel::usize i = 0; i < nrows; ++i) {
            keel::usize row = rowIdx ? rowIdx[i] : i;
            keel::c64 val = SparseValueAccess::elemComplex(v, row, col);
            if (val.real() != 0.0 || val.imag() != 0.0) {
                ri.push_back(keel::as<keel::i64>(i));
                ci.push_back(keel::as<keel::i64>(j));
                cv.push_back(val);
            }
        }
    }
    return SparseValueAccess::buildFromTripletArrays(nrows, ncols, sd->isLogical(), sd->isComplex(), ri, ci, cv, a);
}

void sparseIndexSet2D(Value &v, const keel::usize *rowIdx, keel::usize nrows,
                      const keel::usize *colIdx, keel::usize ncols, const Value &rhs,
                      keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    keel::usize m = v.dims().rows(), n = v.dims().cols();
    bool hasComplex = sd->isComplex() || rhs.isComplex();
    bool allLogical = sd->isLogical() && rhs.isLogical();
    for (keel::usize i = 0; i < nrows; ++i) {
        keel::usize r = rowIdx ? rowIdx[i] : i;
        if (r >= m) m = r + 1u;
    }
    for (keel::usize j = 0; j < ncols; ++j) {
        keel::usize c = colIdx ? colIdx[j] : j;
        if (c >= n) n = c + 1u;
    }

    const bool rhsScalar = rhs.isScalar();
    if (!rhsScalar && rhs.numel() != nrows * ncols)
        throw Error("Unable to perform assignment because the left and right sides have a different number of elements.",
                    0, 0, "subsasgn", "", "numkit:subsasgn:dimensionMismatch");

    keel::Array<keel::i64> rTri(a), cTri(a);
    keel::Array<keel::c64> vTri(a);
    SparseValueAccess::appendSparseTriplets(v, rTri, cTri, vTri, 0u, 0u, hasComplex);

    keel::HashMap<keel::u64, keel::usize> slotOf(a);
    auto keyOf = [](keel::usize r, keel::usize c) noexcept -> keel::u64 {
        return (keel::as<keel::u64>(c) << 32u) | keel::as<keel::u64>(r);
    };
    for (keel::usize k = 0; k < rTri.size(); ++k)
        slotOf.put(keyOf(keel::as<keel::usize>(rTri[k]), keel::as<keel::usize>(cTri[k])), k);

    keel::ArenaTemp scratch = keel::get_scratch(a);
    auto rcv = coerce::viewComplex(rhs, scratch);
    for (keel::usize j = 0; j < ncols; ++j) {
        keel::usize c = colIdx ? colIdx[j] : j;
        for (keel::usize i = 0; i < nrows; ++i) {
            keel::usize r = rowIdx ? rowIdx[i] : i;
            keel::c64 nv = rcv[rhsScalar ? 0u : (i + j * nrows)];
            keel::u64 ky = keyOf(r, c);
            auto it = slotOf.find(ky);
            if (it != slotOf.end()) vTri[it->value] = nv;
            else if (nv.real() != 0.0 || nv.imag() != 0.0) {
                slotOf.put(ky, rTri.size());
                rTri.push_back(keel::as<keel::i64>(r));
                cTri.push_back(keel::as<keel::i64>(c));
                vTri.push_back(nv);
            }
        }
    }

    keel::Array<keel::i64> nr(a), nc(a);
    keel::Array<keel::c64> nvc(a);
    for (keel::usize k = 0; k < rTri.size(); ++k) {
        if (vTri[k].real() != 0.0 || vTri[k].imag() != 0.0) {
            nr.push_back(rTri[k]);
            nc.push_back(cTri[k]);
            nvc.push_back(vTri[k]);
        }
    }
    v = SparseValueAccess::buildFromTripletArrays(m, n, allLogical, hasComplex, nr, nc, nvc, a);
}

void sparseIndexSet1D(Value &v, const keel::usize *indices, keel::usize count, const Value &rhs,
                      keel::Allocator *alloc)
{
    keel::Allocator *a = pickAlloc(alloc);
    const SparseData *sd = SparseValueAccess::constData(v);
    keel::usize m = v.dims().rows(), n = v.dims().cols();
    bool hasComplex = sd->isComplex() || rhs.isComplex();
    bool allLogical = sd->isLogical() && rhs.isLogical();
    const bool rhsScalar = rhs.isScalar();
    if (!rhsScalar && count != rhs.numel())
        throw Error("Unable to perform assignment because the left and right sides have a different number of elements.",
                    0, 0, "subsasgn", "", "numkit:subsasgn:dimensionMismatch");
    if (count == 0u) return;

    keel::Array<keel::i64> rTri(a), cTri(a);
    keel::Array<keel::c64> vTri(a);
    SparseValueAccess::appendSparseTriplets(v, rTri, cTri, vTri, 0u, 0u, hasComplex);

    keel::HashMap<keel::u64, keel::usize> slotOf(a);
    auto keyOf = [](keel::usize r, keel::usize c) noexcept -> keel::u64 {
        return (keel::as<keel::u64>(c) << 32u) | keel::as<keel::u64>(r);
    };
    for (keel::usize k = 0; k < rTri.size(); ++k)
        slotOf.put(keyOf(keel::as<keel::usize>(rTri[k]), keel::as<keel::usize>(cTri[k])), k);

    keel::ArenaTemp scratch = keel::get_scratch(a);
    auto rcv = coerce::viewComplex(rhs, scratch);
    for (keel::usize k = 0; k < count; ++k) {
        keel::usize lin = indices ? indices[k] : k;
        if (lin >= m * n)
            throw Error("Sparse 1D assignment out of bounds.", 0, 0, "subsasgn", "", "numkit:badsubscript");
        keel::usize r = lin % m, c = lin / m;
        keel::c64 nv = rcv[rhsScalar ? 0u : k];
        keel::u64 ky = keyOf(r, c);
        auto it = slotOf.find(ky);
        if (it != slotOf.end()) vTri[it->value] = nv;
        else if (nv.real() != 0.0 || nv.imag() != 0.0) {
            slotOf.put(ky, rTri.size());
            rTri.push_back(keel::as<keel::i64>(r));
            cTri.push_back(keel::as<keel::i64>(c));
            vTri.push_back(nv);
        }
    }

    keel::Array<keel::i64> nr(a), nc(a);
    keel::Array<keel::c64> nvc(a);
    for (keel::usize k = 0; k < rTri.size(); ++k) {
        if (vTri[k].real() != 0.0 || vTri[k].imag() != 0.0) {
            nr.push_back(rTri[k]);
            nc.push_back(cTri[k]);
            nvc.push_back(vTri[k]);
        }
    }
    v = SparseValueAccess::buildFromTripletArrays(m, n, allLogical, hasComplex, nr, nc, nvc, a);
}

} // namespace numkit
