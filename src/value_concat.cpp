#include "value_internal.hpp"

namespace numkit {

namespace {

inline keel::u8 readElemAsLogical(const Value &v, keel::usize idx)
{
    switch (v.type()) {
    case ValueType::LOGICAL:
        return v.logicalData()[idx];
    case ValueType::DOUBLE:
    case ValueType::CHAR:
    case ValueType::SINGLE:
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
        return v.elemAsDouble(idx) != 0.0 ? 1 : 0;
    case ValueType::COMPLEX:
        return (v.complexData()[idx] != keel::c64(0.0, 0.0)) ? 1 : 0;
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as logical from type '{}'",
                                   mtypeName(v.type())).c_str());
    }
}

} // namespace

// ============================================================
// Colon range: start:step:stop → row vector
// ============================================================
keel::usize Value::colonCount(keel::f64 start, keel::f64 step, keel::f64 stop)
{
    if (keel::is_nan(start) || keel::is_nan(step) || keel::is_nan(stop))
        return 0; // MATLAB: NaN in colon produces empty
    if (keel::is_inf(start) || keel::is_inf(stop))
        throw numkit::Error("Maximum variable size allowed by the program is exceeded");
    if (step == 0.0)
        throw numkit::Error("Colon step cannot be zero");
    if (keel::is_inf(step))
        return (step > 0 && stop >= start) || (step < 0 && stop <= start) ? 1 : 0;
    if ((step > 0 && stop < start) || (step < 0 && stop > start))
        return 0;
    // FP-noise tolerance: scale-relative epsilon. Avoids dropping the
    // last element when (stop-start)/step lands a few ULP shy of an
    // integer (e.g. 0:0.1:1 gives 11, not 10), without overshooting on
    // clean integer steps (e.g. 1:2:10 gives 5, not 6 — see Value's
    // own gtest and MATLAB parity).
    const keel::f64 rng = (stop - start) / step;
    const keel::f64 tol = 3.0 * keel::Limits<keel::f64>::kEpsilon
                           * keel::max(keel::abs(start), keel::abs(stop))
                           / keel::abs(step);
    keel::f64 n = keel::floor(rng + tol) + 1;
    if (n < 0)
        n = 0;
    keel::f64 last = start + (n - 1) * step;
    // Trim only when truly past the stop (beyond tol).
    if (step > 0 && last > stop + tol * keel::abs(step))
        n--;
    if (step < 0 && last < stop - tol * keel::abs(step))
        n--;
    if (n < 0)
        n = 0;
    return keel::as<keel::usize>(n);
}

Value Value::colonRange(keel::f64 start, keel::f64 stop, keel::Allocator *mr)
{
    return colonRange(start, 1.0, stop, mr);
}

Value Value::colonRange(keel::f64 start, keel::f64 step, keel::f64 stop, keel::Allocator *mr)
{
    keel::usize count = Value::colonCount(start, step, stop);
    auto result = Value::matrix(1, count, ValueType::DOUBLE, mr);
    if (count > 0) {
        keel::f64 *d = result.doubleDataMut();
        for (keel::usize i = 0; i < count; ++i)
            d[i] = start + keel::as<keel::f64>(i) * step;
        if (count >= 2) {
            keel::f64 last = start + keel::as<keel::f64>(count - 1) * step;
            if ((step > 0 && last > stop) || (step < 0 && last < stop))
                d[count - 1] = stop;
        }
    }
    return result;
}

Value Value::colonRangeTyped(keel::f64 start, keel::f64 stop, ValueType t,
                              keel::Allocator *mr)
{
    return colonRangeTyped(start, 1.0, stop, t, mr);
}

Value Value::colonRangeTyped(keel::f64 start, keel::f64 step, keel::f64 stop,
                              ValueType t, keel::Allocator *mr)
{
    if (t == ValueType::DOUBLE)
        return colonRange(start, step, stop, mr);
    keel::usize count = Value::colonCount(start, step, stop);
    Value result = Value::matrix(1, count, t, mr);
    if (count == 0) return result;
    auto write_loop = [&](auto *dp, auto /*tag*/) {
        using T = keel::RemovePointer<decltype(dp)>;
        for (keel::usize i = 0; i < count; ++i)
            dp[i] = static_cast<T>(start + keel::as<keel::f64>(i) * step);
        if (count >= 2) {
            keel::f64 last = start + keel::as<keel::f64>(count - 1) * step;
            if ((step > 0 && last > stop) || (step < 0 && last < stop))
                dp[count - 1] = static_cast<T>(stop);
        }
    };
    switch (t) {
      case ValueType::CHAR: {
        char *cp = result.charDataMut();
        for (keel::usize i = 0; i < count; ++i) {
            keel::f64 v = keel::floor(start + keel::as<keel::f64>(i) * step);
            if (v < 0.0) v = 0.0;
            else if (v > 255.0) v = 255.0;
            cp[i] = keel::as<char>(keel::as<keel::u8>(v));
        }
        break;
      }
      case ValueType::SINGLE:  write_loop(result.singleDataMut(),  keel::f32{});    break;
      case ValueType::LOGICAL: write_loop(result.logicalDataMut(), keel::u8{});  break;
      case ValueType::INT8:    write_loop(result.int8DataMut(),    keel::i8{});   break;
      case ValueType::INT16:   write_loop(result.int16DataMut(),   keel::i16{});  break;
      case ValueType::INT32:   write_loop(result.int32DataMut(),   keel::i32{});  break;
      case ValueType::INT64:   write_loop(result.int64DataMut(),   keel::i64{});  break;
      case ValueType::UINT8:   write_loop(result.uint8DataMut(),   keel::u8{});  break;
      case ValueType::UINT16:  write_loop(result.uint16DataMut(),  keel::u16{}); break;
      case ValueType::UINT32:  write_loop(result.uint32DataMut(),  keel::u32{}); break;
      case ValueType::UINT64:  write_loop(result.uint64DataMut(),  keel::u64{}); break;
      default:
        throw numkit::Error("colonRangeTyped: unsupported output type");
    }
    return result;
}

// ============================================================
// Concat helpers: type promotion and element access
// ============================================================

// Type promotion order for concatenation. An INTEGER operand dominates: MATLAB
// R2025b returns the class of the FIRST integer operand, casting every other
// operand (double / logical / a different integer class / the real part of a
// complex) to it with round-half-away + saturate — it is NOT an error. With no
// integer present: COMPLEX > DOUBLE > LOGICAL. (char / cell / complex have their
// own dedicated concat paths before this is reached; single stays unsupported.)
static ValueType promoteNumericType(const Value *elems, keel::usize count)
{
    bool hasDouble = false;
    bool hasSingle = false;
    bool hasComplex = false;
    bool hasInt = false;
    ValueType firstInt = ValueType::DOUBLE;
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        const ValueType t = elems[i].type();
        if (isIntegerType(t)) {
            if (!hasInt) { hasInt = true; firstInt = t; }
            continue;
        }
        switch (t) {
        case ValueType::COMPLEX:
            hasComplex = true;
            break;
        case ValueType::SINGLE:
            hasSingle = true;
            break;
        case ValueType::DOUBLE:
            hasDouble = true;
            break;
        case ValueType::LOGICAL:
            break;
        default:
            throw numkit::Error(
                keel::format_small<96>("Concatenation not supported for type '{}'",
                                       mtypeName(elems[i].type())).c_str());
        }
    }
    if (hasInt)
        return firstInt;          // integer class dominates (cast the rest)
    if (hasComplex)
        return ValueType::COMPLEX;
    if (hasSingle)
        return ValueType::SINGLE;
    if (hasDouble)
        return ValueType::DOUBLE;
    return ValueType::LOGICAL; // all-logical stays logical
}

// Cast a DOUBLE working buffer to an integer class with MATLAB's conversion
// (round half away from zero, then saturate to the class range). Used to finish
// an integer concatenation that was computed in double precision.
static Value castConcatToInteger(const Value &d, ValueType vt,
                                 keel::Allocator *mr)
{
    const auto &dd = d.dims();
    keel::usize dBuf[Dims::kMaxRank];
    const keel::i32 nd = dd.ndim();
    for (keel::i32 i = 0; i < nd; ++i)
        dBuf[i] = dd.dim(i);
    Value r = Value::matrixND(dBuf, nd, vt, mr);
    const keel::usize n = d.numel();
    const keel::f64 *src = d.doubleData();
    auto fill = [&](auto *dst) {
        using T = keel::RemovePointer<keel::RemoveCvRef<decltype(dst)>>;
        for (keel::usize i = 0; i < n; ++i)
            dst[i] = keel::round_sat<T>(src[i]);
    };
    switch (vt) {
    case ValueType::INT8:   fill(r.int8DataMut());   break;
    case ValueType::INT16:  fill(r.int16DataMut());  break;
    case ValueType::INT32:  fill(r.int32DataMut());  break;
    case ValueType::INT64:  fill(r.int64DataMut());  break;
    case ValueType::UINT8:  fill(r.uint8DataMut());  break;
    case ValueType::UINT16: fill(r.uint16DataMut()); break;
    case ValueType::UINT32: fill(r.uint32DataMut()); break;
    case ValueType::UINT64: fill(r.uint64DataMut()); break;
    default: break;
    }
    return r;
}


// Get dimensions for a concat element: rows, cols, outer slice product (axes >= 2).
// Scalars are treated as 1×1×1.
static void getElemDims(const Value &v, keel::usize &r, keel::usize &c, keel::usize &p)
{
    if (v.isScalar()) {
        r = c = p = 1;
    } else {
        auto &d = v.dims();
        r = d.rows();
        c = d.cols();
        p = 1;
        for (keel::i32 k = 2; k < d.ndim(); ++k)
            p *= d.dim(k);
    }
}

// Validate and accumulate one dimension (rows or pages) that must match across elements.
// First non-empty element sets the value; subsequent must agree (broadcast 1 allowed).
static void matchDim(keel::usize &out, keel::usize elem, bool &set)
{
    if (!set) {
        out = elem;
        set = true;
    } else if (out != elem && elem != 1 && out != 1) {
        throw numkit::Error(
            "Dimensions of arrays being concatenated are not consistent");
    }
    if (elem > 1)
        out = elem;
}

// Validate and compute higher dimensions (axes >= 2) across non-empty concat operands.
// Returns maxNdim (>= 2) and populates higherDims[2..maxNdim-1].
static keel::i32 collectHigherDims(const Value *elems, keel::usize count, keel::usize (&higherDims)[Dims::kMaxRank])
{
    keel::i32 maxNd = 2;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty())
            maxNd = keel::max(maxNd, elems[i].dims().ndim());
    if (maxNd > Dims::kMaxRank)
        throw numkit::Error("Maximum array dimensionality exceeded");
    for (keel::i32 k = 2; k < maxNd; ++k) {
        keel::usize dk = 1;
        bool set = false;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            const keel::usize ed = elems[i].isScalar() ? 1 : elems[i].dims().dim(k);
            matchDim(dk, ed, set);
        }
        higherDims[k] = dk;
    }
    return maxNd;
}

// Copy elements from source into a column-major destination buffer.
// Template avoids duplicating the loop structure for double vs keel::c64.
template<typename T, typename ReadFunc>
static void copyBlock(T *dst, keel::usize dstRows, keel::usize dstCols,
                      const Value &src, keel::usize srcRows, keel::usize srcCols, keel::usize srcPages,
                      keel::usize rowOff, keel::usize colOff, keel::usize pages,
                      ReadFunc read)
{
    keel::usize dstSlice = dstRows * dstCols;
    keel::usize srcSlice = srcRows * srcCols;
    for (keel::usize p = 0; p < pages; ++p) {
        const keel::usize sp = (srcPages <= 1) ? 0 : p;
        for (keel::usize c = 0; c < srcCols; ++c)
            for (keel::usize r = 0; r < srcRows; ++r)
                dst[(rowOff + r) + (colOff + c) * dstRows + p * dstSlice] =
                    read(src, r + c * srcRows + sp * srcSlice);
    }
}

// ============================================================
// Horizontal concatenation: [a, b, c]
// Concatenates along dimension 2 (columns).
// Rows and pages must match across all elements.
// ============================================================
// Concatenate struct operands (probed R2025b): every non-empty operand
// must be a struct (anything else is a conversion error:
// "Conversion to struct from <class> is not possible"); the field SETS
// must match (order-insensitive — the result keeps the FIRST operand's
// field order; mismatch is the reference's structFieldBad diagnostic);
// empties are neutral. Struct arrays concatenate element-wise with the
// usual dimension rules.
Value Value::concatStructs(const Value *elems, keel::usize count, bool vertical,
                           keel::Allocator *mr)
{
    if (!mr)
        mr = keel::default_allocator();
    keel::SmallArray<const Value *, 8> ops(mr);
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        if (!elems[i].isStruct())
            throw numkit::Error(
                keel::format_small<128>("Conversion to struct from {} is not possible",
                                        mtypeName(elems[i].type())).c_str());
        ops.push_back(&elems[i]);
    }
    if (ops.empty())
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    const keel::Array<keel::String> fields0 = ops[0]->fieldNamesInOrder();
    {
        keel::Array<keel::String> sorted0 = fields0.clone(mr);
        keel::sort(sorted0);
        for (keel::usize k = 1; k < ops.size(); ++k) {
            keel::Array<keel::String> fk = ops[k]->fieldNamesInOrder();
            keel::sort(fk);
            bool same = (fk.size() == sorted0.size());
            if (same) {
                for (keel::usize j = 0; j < fk.size(); ++j) {
                    if (fk[j] != sorted0[j]) {
                        same = false;
                        break;
                    }
                }
            }
            if (!same)
                throw numkit::Error(
                    "Names of fields in structure arrays being concatenated "
                    "do not match. Concatenation of structure arrays "
                    "requires that these arrays have the same set of "
                    "fields.");
        }
    }

    auto srcElem = [](const Value &v, keel::usize flat) -> const keel::HashMap<keel::String, Value> & {
        return v.isStructArray() ? v.structArrayElem(flat) : v.structFields();
    };

    keel::usize totalA = 0, b = 0;
    bool bSet = false;
    for (const Value *op : ops) {
        const keel::usize r = op->dims().rows(), c = op->dims().cols();
        totalA += vertical ? r : c;
        if (op->numel() == 0) {
            b = keel::max(b, vertical ? c : r);
        } else {
            const keel::usize other = vertical ? c : r;
            if (bSet && b != other)
                throw numkit::Error(
                    "Dimensions of arrays being concatenated are not "
                    "consistent");
            b = other;
            bSet = true;
        }
    }
    // Shape: vertical → (totalA × b); horizontal → (b × totalA).
    const keel::usize rows = vertical ? totalA : b;
    const keel::usize cols = vertical ? b : totalA;
    Value out = Value::structArray(rows, cols, mr);
    keel::usize off = 0;
    for (const Value *op : ops) {
        const keel::usize r = op->dims().rows(), c = op->dims().cols();
        for (keel::usize cc = 0; cc < c; ++cc) {
            for (keel::usize rr = 0; rr < r; ++rr) {
                const keel::usize src = cc * r + rr;
                const keel::usize dst = vertical ? cc * rows + (off + rr)
                                            : (off + cc) * rows + rr;
                const auto &m = srcElem(*op, src);
                for (const keel::String &name : fields0) {
                    if (const Value *vp = m.get(name))
                        out.setField(dst, name, *vp);
                }
            }
        }
        off += vertical ? r : c;
    }
    return out;
}


Value Value::horzcat(const Value *elems, keel::usize count, keel::Allocator *mr)
{
    // OBJECT concatenation: [a b] of same-class objects → a 1×N row array.
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isObject())
            return concatObjects(elems, count, /*vertical=*/false, mr);

    // STRUCT concatenation: same field set → struct array (probed R2025b).
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isStruct())
            return concatStructs(elems, count, /*vertical=*/false, mr);

    // String array horzcat: ["a", "b", "c"] → 1×3 string
    bool hasString = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::STRING) {
            hasString = true;
            break;
        }
    if (hasString) {
        keel::usize totalCols = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            if (elems[i].isString())
                totalCols += elems[i].dims().cols();
            else
                totalCols += 1; // scalar char or other → one string element
        }
        auto result = Value::stringArray(1, totalCols);
        keel::usize pos = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            if (elems[i].isString()) {
                for (keel::usize j = 0; j < elems[i].numel(); ++j)
                    result.stringElemSet(pos++, elems[i].stringElem(j));
            } else {
                result.stringElemSet(pos++, elems[i].toString());
            }
        }
        return result;
    }

    // Char concatenation path
    bool hasChar = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::CHAR) {
            hasChar = true;
            break;
        }

    if (hasChar) {
        keel::usize rows = 0, totalCols = 0;
        bool rowsSet = false, multiRow = false, sameRows = true;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty()) continue;
            keel::usize eR = elems[i].dims().rows();
            keel::usize eC = elems[i].dims().cols();
            if (eR > 1) multiRow = true;
            if (!rowsSet) { rows = eR; rowsSet = true; }
            else if (rows != eR) sameRows = false;
            totalCols += eC;
        }
        keel::String result(mr);
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            if (elems[i].type() == ValueType::CHAR) {
                result.append(keel::StringRef(elems[i].charData(), elems[i].numel()));
            } else if (elems[i].isScalar()) {
                result.push_back(keel::as<char>(keel::round_i32(elems[i].toScalar())));
            } else {
                // Non-scalar double/logical: convert each element to char
                const keel::f64 *d = elems[i].doubleData();
                for (keel::usize k = 0; k < elems[i].numel(); ++k)
                    result.push_back(keel::as<char>(keel::round_i32(d[k])));
            }
        }
        if (multiRow && sameRows && rows > 1 && rows * totalCols == result.size()) {
            Value out = Value::matrix(rows, totalCols, ValueType::CHAR, mr);
            keel::mem_copy(out.charDataMut(), result.data(), result.size());
            return out;
        }
        return Value::fromString(result, mr);
    }

    // Cell horzcat: [c1, c2] concatenates cell contents side by side
    // (MATLAB semantics; was a "Concatenation not supported" error).
    bool hasCellH = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::CELL) {
            hasCellH = true;
            break;
        }
    if (hasCellH) {
        keel::usize totalCols = 0, rows = 0;
        bool rowsSet = false;
        for (keel::usize i = 0; i < count; ++i) {
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            totalCols += eC;
            if (elems[i].isEmpty()) {
                rows = keel::max(rows, eR);
            } else {
                matchDim(rows, eR, rowsSet);
            }
        }
        auto result = Value::cell(rows, totalCols, mr);
        keel::usize colOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty() || elems[i].type() != ValueType::CELL)
                continue;
            keel::usize eR = elems[i].dims().rows();
            keel::usize eC = elems[i].dims().cols();
            for (keel::usize c = 0; c < eC; ++c)
                for (keel::usize r = 0; r < eR; ++r)
                    result.cellAt((colOff + c) * rows + r) =
                        elems[i].cellAt(c * eR + r);
            colOff += eC;
        }
        return result;
    }

    // Collect dimensions
    keel::usize totalCols = 0, emptyCols = 0, rows = 0, pages = 1;
    bool rowsSet = false, pagesSet = false;

    for (keel::usize i = 0; i < count; ++i) {
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);
        if (elems[i].isEmpty()) {
            // Mirror of the vertcat empty rule (probed R2025b): empties
            // add 0 columns and participate with MAX height —
            // [zeros(0,2), zeros(0,2)] is 0x4, [zeros(3,0), 5] is 3x1.
            emptyCols += eC;
            if (!rowsSet)
                rows = keel::max(rows, eR);
            pages = keel::max(pages, eP);
        } else {
            totalCols += eC;
            matchDim(rows, eR, rowsSet);
            matchDim(pages, eP, pagesSet);
        }
    }
    if (!rowsSet)
        totalCols += emptyCols;
    if (totalCols == 0) {
        // All-empty concat returns a PROPER empty (never an unset Value —
        // the old fallthrough left the assignment target unbound).
        return Value::matrix(rows, 0, ValueType::DOUBLE, mr);
    }
    // rows can only still be 0 for an ALL-empty concat with columns
    // (e.g. [zeros(0,1), zeros(0,1)] -> 0x2): MATLAB keeps the 0 height.

    keel::usize outDimsBuf[Dims::kMaxRank] = {0};
    const keel::i32 outNd = collectHigherDims(elems, count, outDimsBuf);
    outDimsBuf[0] = rows;
    outDimsBuf[1] = totalCols;
    pages = 1;
    for (keel::i32 k = 2; k < outNd; ++k)
        pages = checkedMulSize(pages, outDimsBuf[k]);

    ValueType outType = promoteNumericType(elems, count);
    // Integer output is computed in DOUBLE then cast (round+saturate) at the
    // end — the elemAsDouble copy path already reads every operand class.
    const bool intOut = isIntegerType(outType);
    const ValueType workType = intOut ? ValueType::DOUBLE : outType;
    bool anySingle = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && (elems[i].type() == ValueType::SINGLE || elems[i].isSingleComplex()))
            anySingle = true;

    auto result = (outNd > 3)  ? Value::matrixND(outDimsBuf, outNd, workType, mr)
                : (pages > 1) ? Value::matrix3d(rows, totalCols, pages, workType, mr)
                              : Value::matrix(rows, totalCols, workType, mr);
    if (workType == ValueType::COMPLEX && anySingle)
        result.setSingleComplex(true);

    keel::usize colOff = 0;
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);

        if (workType == ValueType::COMPLEX)
            copyBlock(result.complexDataMut(), rows, totalCols,
                      elems[i], eR, eC, eP, 0, colOff, pages, readElemAsComplex);
        else if (workType == ValueType::SINGLE)
            copyBlock(result.singleDataMut(), rows, totalCols,
                      elems[i], eR, eC, eP, 0, colOff, pages, [](const Value &v, keel::usize i) { return keel::as<keel::f32>(v.elemAsDouble(i)); });
        else if (workType == ValueType::LOGICAL)
            copyBlock(result.logicalDataMut(), rows, totalCols,
                      elems[i], eR, eC, eP, 0, colOff, pages, readElemAsLogical);
        else
            copyBlock(result.doubleDataMut(), rows, totalCols,
                      elems[i], eR, eC, eP, 0, colOff, pages, [](const Value &v, keel::usize i) { return v.elemAsDouble(i); });
        colOff += eC;
    }
    return intOut ? castConcatToInteger(result, outType, mr) : result;
}

// ============================================================
// Vertical concatenation: [a; b; c]
// Concatenates along dimension 1 (rows).
// Columns and pages must match across all elements.
// ============================================================
Value Value::vertcat(const Value *elems, keel::usize count, keel::Allocator *mr)
{
    // OBJECT concatenation: [a; b] of same-class objects → an N×1 column.
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isObject())
            return concatObjects(elems, count, /*vertical=*/true, mr);

    // STRUCT concatenation: same field set → struct array (probed R2025b).
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isStruct())
            return concatStructs(elems, count, /*vertical=*/true, mr);

    keel::usize totalRows = 0, emptyRows = 0, cols = 0, pages = 1;
    bool colsSet = false, pagesSet = false;
    bool hasCell = false;

    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isCell())
            hasCell = true;
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);
        if (elems[i].isEmpty()) {
            // MATLAB (probed R2025b): empties contribute 0 rows and
            // participate with MAX width — [zeros(0,1); zeros(0,3)] is a
            // legal 0x3, [[ ]; [ ]] is 0x0. They used to be skipped
            // entirely, so an all-empty concat fell through to an UNSET
            // Value() that never bound its assignment target
            // (bugs/closed/lang/vertcat-all-empty).
            emptyRows += eR;
            if (!colsSet)
                cols = keel::max(cols, eC);
            pages = keel::max(pages, eP);
        } else {
            totalRows += eR;
            matchDim(cols, eC, colsSet);
            matchDim(pages, eP, pagesSet);
        }
    }
    if (!colsSet)
        totalRows += emptyRows;
    if (totalRows == 0) {
        // All-empty concat returns a PROPER empty, never an unset Value.
        if (hasCell)
            return Value::matrix(0, cols, ValueType::CELL, mr);
        return Value::matrix(0, cols, ValueType::DOUBLE, mr);
    }

    // Char vertcat
    bool hasChar = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::CHAR) {
            hasChar = true;
            break;
        }
    if (hasChar) {
        auto result = Value::matrix(totalRows, cols, ValueType::CHAR, mr);
        char *dst = result.charDataMut();
        keel::usize rowOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            if (elems[i].type() == ValueType::CHAR) {
                const char *src = elems[i].charData();
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        dst[c * totalRows + rowOff + r] = src[c * eR + r];
            } else {
                // Double/logical to char conversion
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        dst[c * totalRows + rowOff + r] =
                            keel::as<char>(keel::round_i32(
                                elems[i].elemAsDouble(c * eR + r)));
            }
            rowOff += eR;
        }
        return result;
    }

    // Cell vertcat: combine rows into a 2D cell (column-major)
    if (hasCell) {
        auto result = Value::cell(totalRows, cols, mr);
        keel::usize rowOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR = elems[i].dims().rows();
            keel::usize eC = elems[i].dims().cols();
            for (keel::usize c = 0; c < eC; ++c)
                for (keel::usize r = 0; r < eR; ++r)
                    result.cellAt((c) * totalRows + (rowOff + r)) =
                        elems[i].cellAt(c * eR + r);
            rowOff += eR;
        }
        return result;
    }

    // String-array vertcat: 2-D literal `["a","b"; "c","d"]` lands here.
    // Each row arg is a 1×N (or M×N) string; stack into a (sum-rows)×N
    // string array. Char operands auto-promote to single-element strings.
    // See BUGS.md #8.
    bool hasString = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::STRING) {
            hasString = true;
            break;
        }
    if (hasString) {
        auto result = Value::stringArray(totalRows, cols, mr);
        keel::usize rowOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            if (elems[i].type() == ValueType::STRING) {
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        result.stringElemSet((c) * totalRows + (rowOff + r),
                                              elems[i].stringElem(c * eR + r));
            } else if (elems[i].isChar() || elems[i].isScalar()) {
                // single char / numeric scalar → broadcast 1 string per cell.
                const keel::String s = elems[i].toString();
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        result.stringElemSet((c) * totalRows + (rowOff + r), s);
            } else {
                throw numkit::Error(
                    "String concatenation: row element must be string, char, or scalar");
            }
            rowOff += eR;
        }
        return result;
    }

    keel::usize outDimsBuf[Dims::kMaxRank] = {0};
    const keel::i32 outNd = collectHigherDims(elems, count, outDimsBuf);
    outDimsBuf[0] = totalRows;
    outDimsBuf[1] = cols;
    pages = 1;
    for (keel::i32 k = 2; k < outNd; ++k)
        pages = checkedMulSize(pages, outDimsBuf[k]);

    ValueType outType = promoteNumericType(elems, count);
    // Integer output computed in DOUBLE then cast (round+saturate) — see horzcat.
    const bool intOut = isIntegerType(outType);
    const ValueType workType = intOut ? ValueType::DOUBLE : outType;
    bool anySingle = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && (elems[i].type() == ValueType::SINGLE || elems[i].isSingleComplex()))
            anySingle = true;

    auto result = (outNd > 3)  ? Value::matrixND(outDimsBuf, outNd, workType, mr)
                : (pages > 1) ? Value::matrix3d(totalRows, cols, pages, workType, mr)
                              : Value::matrix(totalRows, cols, workType, mr);
    if (workType == ValueType::COMPLEX && anySingle)
        result.setSingleComplex(true);

    keel::usize rowOff = 0;
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);

        if (workType == ValueType::COMPLEX)
            copyBlock(result.complexDataMut(), totalRows, cols,
                      elems[i], eR, eC, eP, rowOff, 0, pages, readElemAsComplex);
        else if (workType == ValueType::SINGLE)
            copyBlock(result.singleDataMut(), totalRows, cols,
                      elems[i], eR, eC, eP, rowOff, 0, pages, [](const Value &v, keel::usize i) { return keel::as<keel::f32>(v.elemAsDouble(i)); });
        else if (workType == ValueType::LOGICAL)
            copyBlock(result.logicalDataMut(), totalRows, cols,
                      elems[i], eR, eC, eP, rowOff, 0, pages, readElemAsLogical);
        else
            copyBlock(result.doubleDataMut(), totalRows, cols,
                      elems[i], eR, eC, eP, rowOff, 0, pages, [](const Value &v, keel::usize i) { return v.elemAsDouble(i); });
        rowOff += eR;
    }
    return intOut ? castConcatToInteger(result, outType, mr) : result;
}


} // namespace numkit
