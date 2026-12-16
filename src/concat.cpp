#include "value_internal.hpp"
#include <numkit/value/datatypes.hpp>
#include <numkit/value/sparse_ops.hpp>

namespace numkit {

namespace {

inline keel::u8 readElemAsLogical(const Value &v, keel::usize idx)
{
    switch (v.type()) {
    case ValueType::LOGICAL:
        return v.logicalSpan().data()[idx];
    case ValueType::DOUBLE:
    case ValueType::CHAR:
    case ValueType::SINGLE:
    case ValueType::INT8: case ValueType::INT16: case ValueType::INT32: case ValueType::INT64:
    case ValueType::UINT8: case ValueType::UINT16: case ValueType::UINT32: case ValueType::UINT64:
        return elemAsDouble(v, idx) != 0.0 ? 1 : 0;
    case ValueType::COMPLEX:
        return (v.data<keel::c64>()[idx] != keel::c64(0.0, 0.0)) ? 1 : 0;
    case ValueType::COMPLEX_SINGLE:
        return (v.data<keel::c32>()[idx] != keel::c32(0.0f, 0.0f)) ? 1 : 0;
    default:
        throw numkit::Error(
            keel::format_small<96>("Cannot read element as logical from type '{}'",
                                   mtypeName(v.type())).c_str());
    }
}

} // namespace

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
        const ValueType t = elems[i].type();
        if (isIntegerType(t)) {
            if (!hasInt) {
                hasInt = true;
                firstInt = t;
            }
            continue;
        }
        switch (t) {
        case ValueType::COMPLEX:
            hasComplex = true;
            break;
        case ValueType::COMPLEX_SINGLE:
            hasComplex = true;
            hasSingle = true;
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
        return firstInt;
    if (hasComplex)
        return hasSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    if (hasSingle)
        return ValueType::SINGLE;
    if (hasDouble)
        return ValueType::DOUBLE;
    return ValueType::LOGICAL;
}

template <typename DstInt>
inline DstInt readElemAsInteger(const Value &v, keel::usize i) noexcept
{
    auto clampSigned = [](keel::i64 val) noexcept -> DstInt {
        if constexpr (keel::IsSigned<DstInt>) {
            constexpr keel::i64 lo = keel::Limits<DstInt>::kMin;
            constexpr keel::i64 hi = keel::Limits<DstInt>::kMax;
            if (val <= lo) return keel::as<DstInt>(lo);
            if (val >= hi) return keel::as<DstInt>(hi);
            return keel::as<DstInt>(val);
        } else {
            if (val <= 0) return DstInt{0};
            constexpr keel::u64 hi = keel::Limits<DstInt>::kMax;
            const keel::u64 uv = keel::as<keel::u64>(val);
            return (uv >= hi) ? keel::as<DstInt>(hi) : keel::as<DstInt>(uv);
        }
    };
    auto clampUnsigned = [](keel::u64 val) noexcept -> DstInt {
        constexpr keel::u64 hi = keel::as<keel::u64>(keel::Limits<DstInt>::kMax);
        return (val >= hi) ? keel::Limits<DstInt>::kMax : keel::as<DstInt>(val);
    };
    switch (v.type()) {
        case ValueType::INT8:   return clampSigned(keel::as<keel::i64>(v.data<keel::i8>()[i]));
        case ValueType::INT16:  return clampSigned(keel::as<keel::i64>(v.data<keel::i16>()[i]));
        case ValueType::INT32:  return clampSigned(keel::as<keel::i64>(v.data<keel::i32>()[i]));
        case ValueType::INT64:  return clampSigned(v.data<keel::i64>()[i]);
        case ValueType::UINT8:  return clampUnsigned(keel::as<keel::u64>(v.data<keel::u8>()[i]));
        case ValueType::UINT16: return clampUnsigned(keel::as<keel::u64>(v.data<keel::u16>()[i]));
        case ValueType::UINT32: return clampUnsigned(keel::as<keel::u64>(v.data<keel::u32>()[i]));
        case ValueType::UINT64: return clampUnsigned(v.data<keel::u64>()[i]);
        case ValueType::LOGICAL: return v.logicalSpan().data()[i] ? DstInt{1} : DstInt{0};
        default: return keel::round_sat<DstInt>(elemAsDouble(v, i));
    }
}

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

inline void copyConcatBlockTyped(Value &result, keel::usize rows, keel::usize cols,
                                 const Value &src, keel::usize eR, keel::usize eC, keel::usize eP,
                                 keel::usize rowOff, keel::usize colOff, keel::usize pages,
                                 keel::usize (&higherDims)[Dims::kMaxRank])
{
    keel::unused(higherDims);
    const ValueType wt = result.type();
    if (wt == ValueType::COMPLEX)
        copyBlock(result.dataMut<keel::c64>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsComplex);
    else if (wt == ValueType::COMPLEX_SINGLE)
        copyBlock(result.dataMut<keel::c32>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsComplexSingle);
    else if (wt == ValueType::SINGLE)
        copyBlock(result.dataMut<keel::f32>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, [](const Value &v, keel::usize i) { return keel::as<keel::f32>(elemAsDouble(v, i)); });
    else if (wt == ValueType::LOGICAL)
        copyBlock(result.logicalSpanMut().data(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsLogical);
    else if (wt == ValueType::INT8)
        copyBlock(result.dataMut<keel::i8>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsInteger<keel::i8>);
    else if (wt == ValueType::INT16)
        copyBlock(result.dataMut<keel::i16>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsInteger<keel::i16>);
    else if (wt == ValueType::INT32)
        copyBlock(result.dataMut<keel::i32>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsInteger<keel::i32>);
    else if (wt == ValueType::INT64)
        copyBlock(result.dataMut<keel::i64>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsInteger<keel::i64>);
    else if (wt == ValueType::UINT8)
        copyBlock(result.dataMut<keel::u8>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsInteger<keel::u8>);
    else if (wt == ValueType::UINT16)
        copyBlock(result.dataMut<keel::u16>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsInteger<keel::u16>);
    else if (wt == ValueType::UINT32)
        copyBlock(result.dataMut<keel::u32>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsInteger<keel::u32>);
    else if (wt == ValueType::UINT64)
        copyBlock(result.dataMut<keel::u64>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, readElemAsInteger<keel::u64>);
    else
        copyBlock(result.dataMut<keel::f64>(), rows, cols, src, eR, eC, eP, rowOff, colOff, pages, [](const Value &v, keel::usize i) { return elemAsDouble(v, i); });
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

Value horzcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    const Value *elems = values.data();
    const keel::usize count = values.size();
    if (count == 0u)
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);

    // OBJECT concatenation: [a b] of same-class objects → a 1×N row array.
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isObject())
            return ValueInternalAccess::concatObjects(elems, count, /*vertical=*/false, mr);

    // STRUCT concatenation: same field set → struct array.
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isStruct())
            return ValueInternalAccess::concatStructs(elems, count, /*vertical=*/false, mr);

    // Cell horzcat (precedes String and Char): wrap non-cell elements as 1x1 cells
    bool hasCellH = false;
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].type() == ValueType::CELL) {
            hasCellH = true;
            break;
        }
    if (hasCellH) {
        keel::usize totalCols = 0, rows = 0;
        bool rowsSet = false;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isCell()) {
                keel::usize eR, eC, eP;
                getElemDims(elems[i], eR, eC, eP);
                totalCols += eC;
                if (elems[i].isEmpty()) rows = keel::max(rows, eR);
                else matchDim(rows, eR, rowsSet);
            } else if (!elems[i].isEmpty()) {
                totalCols += 1;
                matchDim(rows, 1, rowsSet);
            }
        }
        auto result = cells::create(rows, totalCols, mr);
        keel::usize colOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isCell()) {
                if (elems[i].isEmpty()) continue;
                keel::usize eR = elems[i].dims().rows();
                keel::usize eC = elems[i].dims().cols();
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        cells::atMut(result, (colOff + c) * rows + r) = cells::at(elems[i], c * eR + r);
                colOff += eC;
            } else if (!elems[i].isEmpty()) {
                cells::atMut(result, colOff * rows) = elems[i];
                colOff += 1;
            }
        }
        return result;
    }

    // String array horzcat: ["a", "b", "c"] -> 1x3 string
    bool hasString = false;
    for (keel::usize i = 0; i < count; ++i)
        if (!elems[i].isEmpty() && elems[i].type() == ValueType::STRING) {
            hasString = true;
            break;
        }
    if (hasString) {
        keel::usize rows = 0, totalCols = 0;
        bool rowsSet = false;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            if (elems[i].isString() || (!elems[i].isChar() && !elems[i].isScalar())) {
                totalCols += eC;
                matchDim(rows, eR, rowsSet);
            } else {
                totalCols += 1;
                matchDim(rows, 1, rowsSet);
            }
        }
        auto result = strings::array(rows, totalCols, mr);
        keel::usize colOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            if (elems[i].isString()) {
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        strings::copySlot(result, (colOff + c) * rows + r, elems[i], c * eR + r);
                colOff += eC;
            } else if (elems[i].isChar() || elems[i].isScalar()) {
                Value sv = numkit::toString(elems[i], mr);
                strings::copySlot(result, colOff * rows, sv, 0);
                colOff += 1;
            } else {
                Value sv = numkit::toString(elems[i], mr);
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        strings::copySlot(result, (colOff + c) * rows + r, sv, c * eR + r);
                colOff += eC;
            }
        }
        return result;
    }

    // Char concatenation path
    bool hasChar = false;
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].type() == ValueType::CHAR) {
            hasChar = true;
            break;
        }

    if (hasChar) {
        for (keel::usize i = 0; i < count; ++i)
            if (elems[i].isLogical())
                throw numkit::Error("Conversion to char from logical is not possible");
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
                result.append(keel::StringRef(elems[i].data<char>(), elems[i].numel()));
            } else if (elems[i].isScalar()) {
                result.push_back(keel::as<char>(keel::round_i32(elems[i].toScalar())));
            } else {
                const keel::f64 *d = elems[i].data<keel::f64>();
                for (keel::usize k = 0; k < elems[i].numel(); ++k)
                    result.push_back(keel::as<char>(keel::round_i32(d[k])));
            }
        }
        if (multiRow && sameRows && rows > 1 && rows * totalCols == result.size()) {
            Value out = Value::matrix(rows, totalCols, ValueType::CHAR, mr);
            keel::mem_copy(out.dataMut<char>(), result.data(), result.size());
            return out;
        }
        return Value::fromString(result, mr);
    }

    // Collect dimensions
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isSparse())
            return sparseConcat(elems, count, 1u, mr);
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
        ValueType et = promoteNumericType(elems, count);
        return Value::matrix(rows, 0, et, mr);
    }
    // rows can only still be 0 for an ALL-empty concat with columns
    // (e.g. [zeros(0,1), zeros(0,1)] -> 0x2): MATLAB keeps the 0 height.

    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isSparse())
            return sparseConcat(elems, count, 0u, mr);

    keel::usize outDimsBuf[Dims::kMaxRank] = {0};
    const keel::i32 outNd = collectHigherDims(elems, count, outDimsBuf);
    outDimsBuf[0] = rows;
    outDimsBuf[1] = totalCols;
    pages = 1;
    for (keel::i32 k = 2; k < outNd; ++k)
        pages = checkedMulSize(pages, outDimsBuf[k]);

    ValueType outType = promoteNumericType(elems, count);
    auto result = (outNd > 3)  ? Value::matrixND(outDimsBuf, outNd, outType, mr)
                : (pages > 1) ? Value::matrix3d(rows, totalCols, pages, outType, mr)
                              : Value::matrix(rows, totalCols, outType, mr);

    keel::usize colOff = 0;
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);
        copyConcatBlockTyped(result, rows, totalCols, elems[i], eR, eC, eP, 0, colOff, pages, outDimsBuf);
        colOff += eC;
    }
    return result;
}

// ============================================================
// Vertical concatenation: [a; b; c]
// Concatenates along dimension 1 (rows).
// Columns and pages must match across all elements.
// ============================================================
Value vertcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    const Value *elems = values.data();
    const keel::usize count = values.size();
    if (count == 0u)
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);

    // OBJECT concatenation: [a; b] of same-class objects → an N×1 column.
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isObject())
            return ValueInternalAccess::concatObjects(elems, count, /*vertical=*/true, mr);

    // STRUCT concatenation: same field set → struct array.
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isStruct())
            return ValueInternalAccess::concatStructs(elems, count, /*vertical=*/true, mr);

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
        for (keel::usize i = 0; i < count; ++i)
            if (elems[i].isSparse())
                return sparseConcat(elems, count, 0u, mr);
        return Value::matrix(0, cols, ValueType::DOUBLE, mr);
    }

    // Cell vertcat (precedes String and Char): wrap non-cell elements as 1x1 cells
    if (hasCell) {
        keel::usize cellRows = 0, cellCols = 0;
        bool cSet = false;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isCell()) {
                keel::usize eR, eC, eP;
                getElemDims(elems[i], eR, eC, eP);
                cellRows += eR;
                if (!elems[i].isEmpty()) matchDim(cellCols, eC, cSet);
                else cellCols = keel::max(cellCols, eC);
            } else if (!elems[i].isEmpty()) {
                cellRows += 1;
                matchDim(cellCols, 1, cSet);
            }
        }
        auto result = cells::create(cellRows, cellCols, mr);
        keel::usize rowOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isCell()) {
                if (elems[i].isEmpty()) continue;
                keel::usize eR = elems[i].dims().rows();
                keel::usize eC = elems[i].dims().cols();
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        cells::atMut(result, c * cellRows + (rowOff + r)) = cells::at(elems[i], c * eR + r);
                rowOff += eR;
            } else if (!elems[i].isEmpty()) {
                cells::atMut(result, rowOff) = elems[i];
                rowOff += 1;
            }
        }
        return result;
    }

    // Char vertcat
    bool hasChar = false;
    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].type() == ValueType::CHAR) {
            hasChar = true;
            break;
        }
    if (hasChar) {
        for (keel::usize i = 0; i < count; ++i)
            if (elems[i].isLogical())
                throw numkit::Error("Conversion to char from logical is not possible");
        auto result = Value::matrix(totalRows, cols, ValueType::CHAR, mr);
        char *dst = result.dataMut<char>();
        keel::usize rowOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            if (elems[i].type() == ValueType::CHAR) {
                const keel::ArrayRef<char> src = elems[i].span<char>();
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        dst[c * totalRows + rowOff + r] = src[c * eR + r];
            } else {
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        dst[c * totalRows + rowOff + r] =
                            keel::as<char>(keel::round_i32(
                                elemAsDouble(elems[i], c * eR + r)));
            }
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
        auto result = strings::array(totalRows, cols, mr);
        keel::usize rowOff = 0;
        for (keel::usize i = 0; i < count; ++i) {
            if (elems[i].isEmpty())
                continue;
            keel::usize eR, eC, eP;
            getElemDims(elems[i], eR, eC, eP);
            if (elems[i].type() == ValueType::STRING) {
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        strings::copySlot(result, (c) * totalRows + (rowOff + r),
                                              elems[i], c * eR + r);
            } else if (elems[i].isChar() || elems[i].isScalar()) {
                Value sv = numkit::toString(elems[i], mr);
                for (keel::usize c = 0; c < eC; ++c)
                    for (keel::usize r = 0; r < eR; ++r)
                        strings::copySlot(result, (c) * totalRows + (rowOff + r), sv, 0);
            } else {
                throw numkit::Error(
                    "String concatenation: row element must be string, char, or scalar");
            }
            rowOff += eR;
        }
        return result;
    }

    for (keel::usize i = 0; i < count; ++i)
        if (elems[i].isSparse())
            return sparseConcat(elems, count, 0u, mr);

    keel::usize outDimsBuf[Dims::kMaxRank] = {0};
    const keel::i32 outNd = collectHigherDims(elems, count, outDimsBuf);
    outDimsBuf[0] = totalRows;
    outDimsBuf[1] = cols;
    pages = 1;
    for (keel::i32 k = 2; k < outNd; ++k)
        pages = checkedMulSize(pages, outDimsBuf[k]);

    ValueType outType = promoteNumericType(elems, count);
    auto result = (outNd > 3)  ? Value::matrixND(outDimsBuf, outNd, outType, mr)
                : (pages > 1) ? Value::matrix3d(totalRows, cols, pages, outType, mr)
                              : Value::matrix(totalRows, cols, outType, mr);

    keel::usize rowOff = 0;
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        keel::usize eR, eC, eP;
        getElemDims(elems[i], eR, eC, eP);
        copyConcatBlockTyped(result, totalRows, cols, elems[i], eR, eC, eP, rowOff, 0, pages, outDimsBuf);
        rowOff += eR;
    }
    return result;
}


} // namespace numkit
