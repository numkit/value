// src/cell_struct.cpp
//
// Pure L0 cell-array and structure constructors, conversions, and field helpers.

#include <numkit/value/datatypes.hpp>
#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {
namespace {

void fillDimsBuf(const Dims &d, keel::usize *buf) noexcept
{
    for (keel::i32 i = 0; i < d.ndim(); ++i) buf[i] = d.dim(i);
}

Value singleStructFromArrayElem(const Value &arr, keel::usize idx, keel::Allocator *mr)
{
    Value single = structs::create(mr);
    const auto &m = structs::arrayElem(arr, idx);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto names = structs::fieldNamesInOrder(arr, scratch.allocator());
    for (keel::usize i = 0u; i < names.size(); ++i) {
        const Value *val = m.get(names[i]);
        structs::fieldMut(single, names[i]) = val ? *val : Value();
    }
    return single;
}

keel::usize resolveCellSubscriptLinear(const Value &cur, const Value &cellSub, keel::StringRef fn)
{
    const keel::usize nSub = cellSub.numel();
    if (nSub == 0u) return 0u;
    if (nSub == 1u) return checkedScalarIndex(cells::at(cellSub, 0u).toScalar());
    const Dims &d = cur.dims();
    keel::usize lin = 0u, stride = 1u;
    for (keel::usize k = 0u; k < nSub; ++k) {
        const keel::usize coord = checkedScalarIndex(cells::at(cellSub, k).toScalar());
        const keel::usize dimLen = d.dim(keel::as<keel::i32>(k));
        if (coord >= dimLen)
            throw Error("Index exceeds array bounds.", 0, 0, fn, "", keel::format_small<96>("numkit:{}:indexOutOfBounds", fn).c_str());
        lin += coord * stride;
        stride *= dimLen;
    }
    return lin;
}

Value setfieldAt(const Value &cur, keel::ArrayRef<Value> path, const Value &val, keel::Allocator *mr)
{
    if (path.size() == 1u && !path[0].isCell()) return setfield(cur, path[0], val, mr);
    if (!path[0].isCell()) {
        const keel::StringRef fname = path[0].asStringRef();
        if (!isValidFieldName(fname))
            throw Error(keel::format("setfield: invalid field name '{}'", fname),
                        0, 0, "setfield", "", "numkit:setfield:invalidFieldName");
        const Value sub = (cur.isStruct() && cur.numel() == 1u && structs::hasField(cur, fname)) ? structs::field(cur, fname) : structs::create(mr);
        return setfield(cur, fname, setfieldAt(sub, path.slice(1u), val, mr), mr);
    }
    const keel::usize idx = resolveCellSubscriptLinear(cur, path[0], "setfield");
    if (cur.isCell()) {
        Value out = cur;
        if (idx >= out.numel()) cells::growTo(out, &idx, 1, mr);
        cells::atMut(out, idx) = (path.size() == 1u) ? val : setfieldAt(cells::at(out, idx), path.slice(1u), val, mr);
        return out;
    }
    if (!cur.isStruct() && (cur.isNumeric() || cur.isLogical() || cur.isChar() || cur.isString())) {
        if (path.size() != 1u)
            throw Error("setfield: cannot index further into scalar element",
                        0, 0, "setfield", "", "numkit:setfield:badSubscript");
        Value out = cur;
        indexSet(out, &idx, 1u, val);
        return out;
    }
    Value out = cur.isStruct() ? cur : structs::createArray(0u, 0u, mr);
    if (idx >= out.numel()) structs::growArrayTo(out, idx, mr);
    const Value elem = (path.size() == 1u) ? val : setfieldAt(singleStructFromArrayElem(out, idx, mr), path.slice(1u), val, mr);
    if (!elem.isStruct() || elem.numel() != 1u) throw Error("setfield: struct-array element assignment requires a scalar struct", 0, 0, "setfield", "", "numkit:setfield:badStructElem");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto names = structs::fieldNamesInOrder(elem, scratch.allocator());
    for (keel::usize i = 0u; i < names.size(); ++i) structs::setField(out, idx, names[i], structs::field(elem, names[i]));
    return out;
}

Value num2cellDim(const Value &x, keel::ArrayRef<keel::i32> dims, keel::Allocator *mr)
{
    const keel::i32 nd = x.dims().ndim();
    const keel::usize und = keel::as<keel::usize>(nd);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> collapse(und, keel::u8{0u}, scratch.allocator());
    bool anyCollapsed = false;
    for (keel::i32 d : dims) {
        if (d < 1) throw Error("num2cell: dimension argument must be a positive integer", 0, 0, "num2cell", "", "numkit:num2cell:badDim");
        if (d <= nd) { collapse[keel::as<keel::usize>(d - 1)] = keel::u8{1u}; anyCollapsed = true; }
    }
    if (!anyCollapsed) return num2cell(x, Value{}, mr);

    keel::usize inShape[Dims::kMaxRank], cellShape[Dims::kMaxRank], elemShape[Dims::kMaxRank];
    keel::usize cellStrides[Dims::kMaxRank], elemStrides[Dims::kMaxRank];
    keel::usize inTotal = 1u, cellTotal = 1u, elemTotal = 1u;
    for (keel::i32 k = 0; k < nd; ++k) {
        const keel::usize sk = x.dims().dim(k);
        inShape[k] = sk; inTotal *= sk;
        cellShape[k] = collapse[keel::as<keel::usize>(k)] ? 1u : sk;
        elemShape[k] = collapse[keel::as<keel::usize>(k)] ? sk : 1u;
        cellStrides[k] = cellTotal; cellTotal *= cellShape[k];
        elemStrides[k] = elemTotal; elemTotal *= elemShape[k];
    }
    keel::i32 cellNd = nd, elemNd = nd;
    while (cellNd > 2 && cellShape[cellNd - 1] == 1u) --cellNd;
    while (elemNd > 2 && elemShape[elemNd - 1] == 1u) --elemNd;

    Value out = cells::createND(cellShape, cellNd, mr);
    const bool cplxSingle = (x.type() == ValueType::COMPLEX_SINGLE), cplx = x.isComplex();
    const ValueType elemType = cplxSingle ? ValueType::COMPLEX_SINGLE : (cplx ? ValueType::COMPLEX : ValueType::DOUBLE);
    for (keel::usize ci = 0u; ci < cellTotal; ++ci) cells::atMut(out, ci) = Value::matrixND(elemShape, elemNd, elemType, mr);

    const auto xv = cplx ? keel::ArrayRef<keel::f64>{} : coerce::viewDouble(x, scratch);
    for (keel::usize lin = 0u; lin < inTotal; ++lin) {
        keel::usize rem = lin, ci = 0u, ei = 0u;
        for (keel::i32 k = 0; k < nd; ++k) {
            const keel::usize ik = rem % inShape[k]; rem /= inShape[k];
            if (collapse[keel::as<keel::usize>(k)]) ei += ik * elemStrides[k]; else ci += ik * cellStrides[k];
        }
        Value &cv = cells::atMut(out, ci);
        if (cplxSingle) cv.dataMut<keel::c32>()[ei] = x.data<keel::c32>()[lin];
        else if (cplx)  cv.dataMut<keel::c64>()[ei] = x.data<keel::c64>()[lin];
        else            cv.dataMut<keel::f64>()[ei] = xv[lin];
    }
    return out;
}

keel::Array<keel::String> extractFieldNames(const Value &fields, keel::StringRef fn, keel::Allocator *alloc)
{
    keel::Array<keel::String> out(alloc);
    if (fields.isCell()) {
        out.reserve(fields.numel());
        for (keel::usize i = 0u; i < fields.numel(); ++i) {
            if (!cells::at(fields, i).isText()) throw Error(keel::format("{}: field names must be text", fn), 0, 0, fn, "", keel::format_small<96>("numkit:{}:fieldsType", fn).c_str());
            out.push_back(keel::String(cells::at(fields, i).asStringRef(), alloc));
        }
        return out;
    }
    if (fields.isString()) {
        out.reserve(fields.numel());
        for (keel::usize i = 0u; i < fields.numel(); ++i) out.push_back(keel::String(strings::elemRef(fields, i), alloc));
        return out;
    }
    if (fields.isChar()) {
        const keel::usize nr = fields.dims().rows(), nc = fields.dims().cols();
        if (nr <= 1u) { out.push_back(keel::String(fields.asStringRef(), alloc)); return out; }
        const keel::ArrayRef<char> src = fields.span<char>();
        out.reserve(nr);
        for (keel::usize r = 0u; r < nr; ++r) {
            keel::String row(alloc); row.reserve(nc);
            for (keel::usize c = 0u; c < nc; ++c) row.push_back(src[r + c * nr]);
            while (!row.empty() && row.back() == ' ') row.pop_back();
            out.push_back(keel::move(row));
        }
        return out;
    }
    throw Error(keel::format("{}: fields must be text or cell array", fn), 0, 0, fn, "", keel::format_small<96>("numkit:{}:fieldsType", fn).c_str());
}

void parsePartitionSizes(const Value &v, keel::Array<keel::usize> &out, keel::StringRef fn, keel::ArenaTemp &scratch)
{
    const auto dv = coerce::viewDouble(v, scratch);
    out.reserve(dv.size());
    for (keel::usize i = 0u; i < dv.size(); ++i) out.push_back(argcheck::arrayDim(dv[i], fn));
}

Value mat2cellND(const Value &x, const keel::Array<keel::Array<keel::usize>> &parts, keel::i32 nd, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::Array<keel::usize>> offsets(keel::as<keel::usize>(nd), scratch.allocator());
    keel::Array<keel::Array<keel::usize>> iotaBuf(keel::as<keel::usize>(nd), scratch.allocator());
    keel::usize cellShape[Dims::kMaxRank], totalCells = 1u;
    for (keel::i32 d = 0; d < nd; ++d) {
        const keel::usize ud = keel::as<keel::usize>(d);
        keel::usize sum = 0u;
        offsets[ud] = keel::Array<keel::usize>(parts[ud].size(), scratch.allocator());
        for (keel::usize k = 0u; k < parts[ud].size(); ++k) { offsets[ud][k] = sum; sum += parts[ud][k]; }
        if (sum != x.dims().dim(d)) throw Error("mat2cell: partition sizes must sum to array dimension size", 0, 0, "mat2cell", "", "numkit:mat2cell:dimSum");
        cellShape[ud] = parts[ud].size();
        totalCells *= cellShape[ud];
        iotaBuf[ud] = keel::Array<keel::usize>(x.dims().dim(d), scratch.allocator());
        keel::iota(iotaBuf[ud].begin(), iotaBuf[ud].end(), keel::usize{0u});
    }
    Value out = cells::createND(cellShape, nd, mr);
    const keel::usize *idxPtrs[Dims::kMaxRank];
    keel::usize counts[Dims::kMaxRank];
    for (keel::usize lin = 0u; lin < totalCells; ++lin) {
        keel::usize rem = lin;
        for (keel::i32 d = 0; d < nd; ++d) {
            const keel::usize ud = keel::as<keel::usize>(d), coord = rem % cellShape[ud];
            rem /= cellShape[ud];
            idxPtrs[ud] = iotaBuf[ud].data() + offsets[ud][coord];
            counts[ud] = parts[ud][coord];
        }
        cells::atMut(out, lin) = (nd == 2) ? indexGet2D(x, idxPtrs[0], counts[0], idxPtrs[1], counts[1], mr) : indexGetND(x, idxPtrs, counts, nd, mr);
    }
    return out;
}

} // namespace

Value cell(keel::usize n, keel::Allocator *mr) { return cells::create(n, n, mr); }
Value cell(keel::usize rows, keel::usize cols, keel::Allocator *mr) { return cells::create(rows, cols, mr); }
Value cell(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr) { return (pages > 0u) ? cells::create3D(rows, cols, pages, mr) : cells::create(rows, cols, mr); }
Value cell(keel::ArrayRef<Value> dimsArgs, keel::Allocator *mr)
{
    if (dimsArgs.empty() || (dimsArgs.size() == 1u && dimsArgs[0].isEmpty())) return cells::create(0u, 0u, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> dims = parseDimsArgsND(dimsArgs, "cell", scratch.allocator());
    stripTrailingOnes(dims);
    return cells::createND(dims.data(), keel::as<keel::i32>(dims.size()), mr);
}

Value num2cell(const Value &x, const Value &dims, keel::Allocator *mr)
{
    if (!dims.isUnset() && !dims.isEmpty()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto dvals = coerce::viewDouble(dims, scratch);
        keel::Array<keel::i32> dimList(scratch.allocator()); dimList.reserve(dvals.size());
        for (keel::usize i = 0u; i < dvals.size(); ++i) {
            if (!keel::is_finite(dvals[i]) || dvals[i] < 1.0 || dvals[i] != keel::floor(dvals[i]))
                throw Error("num2cell: dimension argument must be a positive integer", 0, 0, "num2cell", "", "numkit:num2cell:badDim");
            dimList.push_back(keel::as<keel::i32>(dvals[i]));
        }
        return num2cellDim(x, dimList.as_ref(), mr);
    }
    keel::usize shape[Dims::kMaxRank];
    fillDimsBuf(x.dims(), shape);
    Value c = cells::createND(shape, x.dims().ndim(), mr);
    const keel::usize n = x.numel();
    if (x.type() == ValueType::COMPLEX_SINGLE) for (keel::usize i = 0u; i < n; ++i) cells::atMut(c, i) = Value::complexSingleScalar(x.data<keel::c32>()[i], mr);
    else if (x.isComplex())                   for (keel::usize i = 0u; i < n; ++i) cells::atMut(c, i) = Value::complexScalar(x.data<keel::c64>()[i], mr);
    else if (x.type() == ValueType::DOUBLE)   for (keel::usize i = 0u; i < n; ++i) cells::atMut(c, i) = Value::scalar(x.data<keel::f64>()[i], mr);
    else                                      for (keel::usize i = 0u; i < n; ++i) cells::atMut(c, i) = elemAt(x, i, mr);
    return c;
}

Value cell2mat(const Value &c, keel::Allocator *mr)
{
    if (!c.isCell()) throw Error("cell2mat: input must be a cell array", 0, 0, "cell2mat", "", "numkit:cell2mat:notCell");
    if (c.numel() == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    for (keel::usize i = 0u; i < c.numel(); ++i) {
        if (cells::at(c, i).isCell())
            throw Error("cell2mat: nested cell arrays are not supported", 0, 0, "cell2mat", "", "numkit:cell2mat:UnsupportedCellContent");
    }
    bool allDoubleScalar = true;
    for (keel::usize i = 0u; i < c.numel(); ++i)
        if (!cells::at(c, i).isScalar() || cells::at(c, i).type() != ValueType::DOUBLE) { allDoubleScalar = false; break; }
    const Dims &cd = c.dims();
    if (allDoubleScalar) {
        keel::usize shape[Dims::kMaxRank];
        fillDimsBuf(cd, shape);
        Value m = Value::matrixND(shape, cd.ndim(), ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < c.numel(); ++i) m.dataMut<keel::f64>()[i] = cells::at(c, i).toScalar();
        return m;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (cd.ndim() > 2) {
        const keel::i32 nd = cd.ndim();
        keel::usize curShape[Dims::kMaxRank];
        fillDimsBuf(cd, curShape);
        keel::Array<Value> cur(c.numel(), scratch.allocator());
        for (keel::usize i = 0u; i < c.numel(); ++i) cur[i] = cells::at(c, i);
        for (keel::i32 d = nd; d >= 1; --d) {
            const keel::usize dimLen = curShape[d - 1], nextTotal = cur.size() / dimLen;
            keel::Array<Value> next(nextTotal, scratch.allocator()), slice(dimLen, scratch.allocator());
            for (keel::usize base = 0u; base < nextTotal; ++base) {
                for (keel::usize k = 0u; k < dimLen; ++k) slice[k] = cur[base + k * nextTotal];
                next[base] = cat(d, slice.as_ref(), mr);
            }
            cur = keel::move(next);
        }
        return cur.empty() ? Value::matrix(0u, 0u, ValueType::DOUBLE, mr) : cur[0];
    }
    const keel::usize R = cd.rows(), C = cd.cols();
    auto isZeroEmpty = [](const Value &e) noexcept -> bool {
        return e.isEmpty() && e.dims().ndim() == 2 && e.dims().rows() == 0u && e.dims().cols() == 0u;
    };
    keel::Array<keel::usize> colWidth(C, keel::kInvalidIndex, scratch.allocator());
    for (keel::usize i = 0u; i < R; ++i) {
        keel::usize rowHeight = keel::kInvalidIndex;
        for (keel::usize j = 0u; j < C; ++j) {
            const Value &tile = cells::at(c, j * R + i);
            if (isZeroEmpty(tile)) continue;
            const keel::usize tr = tile.dims().rows(), tc = tile.dims().cols();
            if (rowHeight == keel::kInvalidIndex) rowHeight = tr;
            else if (rowHeight != tr)
                throw Error("cell2mat: dimensions of arrays being concatenated are not consistent", 0, 0, "cell2mat", "", "numkit:cell2mat:dimMismatch");
            if (colWidth[j] == keel::kInvalidIndex) colWidth[j] = tc;
            else if (colWidth[j] != tc)
                throw Error("cell2mat: dimensions of arrays being concatenated are not consistent", 0, 0, "cell2mat", "", "numkit:cell2mat:dimMismatch");
        }
    }
    if (R == 1u || C == 1u) {
        keel::Array<Value> flat(c.numel(), scratch.allocator());
        for (keel::usize i = 0u; i < c.numel(); ++i) flat[i] = cells::at(c, i);
        return (R == 1u) ? horzcat(flat.as_ref(), mr) : vertcat(flat.as_ref(), mr);
    }
    keel::Array<Value> rowBlocks(R, scratch.allocator()), rowCells(C, scratch.allocator());
    for (keel::usize i = 0u; i < R; ++i) {
        for (keel::usize j = 0u; j < C; ++j) rowCells[j] = cells::at(c, j * R + i);
        rowBlocks[i] = horzcat(rowCells.as_ref(), mr);
    }
    return vertcat(rowBlocks.as_ref(), mr);
}

Value iscellstr(const Value &c, keel::Allocator *mr)
{
    if (!c.isCell()) return Value::logicalScalar(false, mr);
    for (keel::usize i = 0u; i < c.numel(); ++i) if (!cells::at(c, i).isChar()) return Value::logicalScalar(false, mr);
    return Value::logicalScalar(true, mr);
}

Value cellstr(const Value &x, keel::Allocator *mr)
{
    auto charOrEmpty0 = [mr](keel::StringRef s) {
        return s.empty() ? Value::matrix(0u, 0u, ValueType::CHAR, mr) : Value::fromString(s, mr);
    };
    if (x.isCell()) {
        keel::usize shape[Dims::kMaxRank];
        fillDimsBuf(x.dims(), shape);
        Value out = cells::createND(shape, x.dims().ndim(), mr);
        for (keel::usize i = 0u; i < x.numel(); ++i) {
            const Value &el = cells::at(x, i);
            if (!el.isText()) throw Error("cellstr: cell elements must be text", 0, 0, "cellstr", "", "numkit:cellstr:type");
            if (el.isString() && el.numel() == 1u && strings::isMissing(el, 0u)) {
                cells::atMut(out, i) = Value::matrix(0u, 0u, ValueType::CHAR, mr);
            } else if (el.isChar()) {
                cells::atMut(out, i) = el.isEmpty() ? Value::matrix(0u, 0u, ValueType::CHAR, mr) : el;
            } else {
                cells::atMut(out, i) = charOrEmpty0(el.asStringRef());
            }
        }
        return out;
    }
    if (x.isChar()) {
        const keel::usize nr = x.dims().rows(), nc = x.dims().cols();
        if (nr <= 1u) {
            Value c = cells::create(1u, 1u, mr);
            cells::atMut(c, 0u) = x.isEmpty() ? Value::matrix(0u, 0u, ValueType::CHAR, mr) : x;
            return c;
        }
        const keel::ArrayRef<char> src = x.span<char>();
        Value out = cells::create(nr, 1u, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::String row(scratch.allocator()); row.reserve(nc);
        for (keel::usize r = 0u; r < nr; ++r) {
            row.clear();
            for (keel::usize c = 0u; c < nc; ++c) row.push_back(src[r + c * nr]);
            while (!row.empty() && row.back() == ' ') row.pop_back();
            cells::atMut(out, r) = charOrEmpty0(row.as_ref());
        }
        return out;
    }
    if (x.isString()) {
        keel::usize shape[Dims::kMaxRank];
        fillDimsBuf(x.dims(), shape);
        Value c = cells::createND(shape, x.dims().ndim(), mr);
        for (keel::usize i = 0u; i < x.numel(); ++i) {
            cells::atMut(c, i) = strings::isMissing(x, i)
                ? Value::matrix(0u, 0u, ValueType::CHAR, mr)
                : charOrEmpty0(strings::elemRef(x, i));
        }
        return c;
    }
    throw Error("cellstr: input must be a string array or char array", 0, 0, "cellstr", "", "numkit:cellstr:type");
}

Value mat2cell(const Value &x, const Value &rowSizesV, const Value &colSizesV, keel::Allocator *mr)
{
    if (x.dims().ndim() > 2) throw Error("mat2cell: only 2-D inputs supported in two-size form", 0, 0, "mat2cell", "", "numkit:mat2cell:rank");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::Array<keel::usize>> parts(2u, scratch.allocator());
    parts[0] = keel::Array<keel::usize>(scratch.allocator());
    parts[1] = keel::Array<keel::usize>(scratch.allocator());
    const bool vectorForm = colSizesV.isUnset() || colSizesV.isEmpty();
    if (vectorForm && x.dims().rows() == 1u) { parts[0].push_back(1u); parsePartitionSizes(rowSizesV, parts[1], "mat2cell", scratch); }
    else if (vectorForm)                     { parsePartitionSizes(rowSizesV, parts[0], "mat2cell", scratch); parts[1].push_back(x.dims().cols()); }
    else                                     { parsePartitionSizes(rowSizesV, parts[0], "mat2cell", scratch); parsePartitionSizes(colSizesV, parts[1], "mat2cell", scratch); }
    return mat2cellND(x, parts, 2, mr);
}

Value mat2cell(const Value &x, keel::ArrayRef<Value> dimSizes, keel::Allocator *mr)
{
    if (dimSizes.empty()) throw Error("mat2cell: requires at least one partition vector", 0, 0, "mat2cell", "", "numkit:mat2cell:nargin");
    if (dimSizes.size() == 1u) return mat2cell(x, dimSizes[0], Value::Empty, mr);
    if (dimSizes.size() == 2u && x.dims().ndim() <= 2) return mat2cell(x, dimSizes[0], dimSizes[1], mr);
    const keel::i32 nd = keel::as<keel::i32>(dimSizes.size());
    if (nd < x.dims().ndim() || nd > Dims::kMaxRank) throw Error("mat2cell: number of dimension vectors must match ndims(A)", 0, 0, "mat2cell", "", "numkit:mat2cell:rank");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::Array<keel::usize>> parts(keel::as<keel::usize>(nd), scratch.allocator());
    for (keel::i32 d = 0; d < nd; ++d) {
        parts[keel::as<keel::usize>(d)] = keel::Array<keel::usize>(scratch.allocator());
        parsePartitionSizes(dimSizes[keel::as<keel::usize>(d)], parts[keel::as<keel::usize>(d)], "mat2cell", scratch);
    }
    return mat2cellND(x, parts, nd, mr);
}

Value structure(keel::Allocator *mr) { return structs::create(mr); }

Value structure(keel::ArrayRef<Value> nameValuePairs, keel::Allocator *mr)
{
    if (nameValuePairs.size() == 1u) {
        if (nameValuePairs[0].isStruct()) return nameValuePairs[0];
        if (nameValuePairs[0].isNumeric() && nameValuePairs[0].isEmpty())
            return structs::createArray(0u, 0u, mr);
    }
    if (nameValuePairs.size() % 2u != 0u) throw Error("struct: field name/value arguments must come in pairs", 0, 0, "struct", "", "numkit:struct:oddArgs");
    keel::usize arrRows = 1u, arrCols = 1u;
    bool hasCell = false, hasNonScalarCell = false;
    for (keel::usize i = 0u; i + 1u < nameValuePairs.size(); i += 2u) {
        if (!nameValuePairs[i].isText()) throw Error("struct: field names must be char arrays or strings", 0, 0, "struct", "", "numkit:struct:invalidFieldName");
        if (!isValidFieldName(nameValuePairs[i].asStringRef())) throw Error("struct: invalid field name", 0, 0, "struct", "", "numkit:struct:invalidFieldName");
        const Value &v = nameValuePairs[i + 1u];
        if (v.isCell()) {
            hasCell = true;
            const keel::usize r = v.dims().rows(), c = v.dims().cols();
            if (r != 1u || c != 1u) {
                if (!hasNonScalarCell) { arrRows = r; arrCols = c; hasNonScalarCell = true; }
                else if (arrRows != r || arrCols != c) throw Error("struct: cell-array values must all have the same shape", 0, 0, "struct", "", "numkit:struct:cellShape");
            }
        }
    }
    if (!hasNonScalarCell) {
        Value s = structs::create(mr);
        for (keel::usize i = 0u; i + 1u < nameValuePairs.size(); i += 2u) {
            const Value &v = nameValuePairs[i + 1u];
            structs::fieldMut(s, nameValuePairs[i].asStringRef()) = (hasCell && v.isCell()) ? cells::at(v, 0u) : v;
        }
        return s;
    }
    Value s = structs::createArray(arrRows, arrCols, mr);
    for (keel::usize i = 0u; i + 1u < nameValuePairs.size(); i += 2u) {
        const keel::StringRef fname = nameValuePairs[i].asStringRef();
        const Value &v = nameValuePairs[i + 1u];
        if (v.isCell() && v.numel() != 1u) {
            if (arrRows == 0u || arrCols == 0u)
                structs::setFieldAll(s, fname, Value::Empty);
            else
                for (keel::usize k = 0u; k < arrRows * arrCols; ++k) structs::setField(s, k, fname, cells::at(v, k));
        } else {
            structs::setFieldAll(s, fname, v.isCell() ? cells::at(v, 0u) : v);
        }
    }
    return s;
}

Value fieldnames(const Value &s, keel::Allocator *mr)
{
    if (!s.isStruct()) throw Error("fieldnames requires a struct", 0, 0, "fieldnames", "", "numkit:fieldnames:notStruct");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto names = structs::fieldNamesInOrder(s, scratch.allocator());
    Value c = cells::create(names.size(), 1u, mr);
    for (keel::usize i = 0u; i < names.size(); ++i) cells::atMut(c, i) = Value::fromString(names[i].as_ref(), mr);
    return c;
}

void orderfields(const Value &s, const Value &orderArg, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!s.isStruct()) throw Error("orderfields requires a struct", 0, 0, "orderfields", "", "numkit:orderfields:notStruct");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto orig = structs::fieldNamesInOrder(s, scratch.allocator());
    const keel::usize nFields = orig.size();
    keel::Array<keel::usize> permIdx(scratch.allocator());

    if (orderArg.isUnset()) {
        permIdx.resize(nFields);
        keel::iota(permIdx.begin(), permIdx.end(), keel::usize{0u});
        keel::sort(permIdx.begin(), permIdx.end(), [&](keel::usize a, keel::usize b) { return orig[a] < orig[b]; });
    } else if (orderArg.isStruct()) {
        const auto target = structs::fieldNamesInOrder(orderArg, scratch.allocator());
        if (target.size() != nFields) throw Error("orderfields: field mismatch", 0, 0, "orderfields", "", "numkit:orderfields:fieldMismatch");
        for (keel::usize i = 0u; i < target.size(); ++i) {
            keel::usize found = nFields;
            for (keel::usize j = 0u; j < nFields; ++j) if (orig[j] == target[i]) { found = j; break; }
            if (found == nFields) throw Error("orderfields: field mismatch", 0, 0, "orderfields", "", "numkit:orderfields:fieldMismatch");
            permIdx.push_back(found);
        }
    } else if (orderArg.isCell() || orderArg.isText()) {
        const auto req = extractFieldNames(orderArg, "orderfields", scratch.allocator());
        keel::Array<keel::u8> used(nFields, keel::u8{0u}, scratch.allocator());
        for (keel::usize i = 0u; i < req.size(); ++i)
            for (keel::usize j = 0u; j < nFields; ++j)
                if (!used[j] && orig[j] == req[i]) { used[j] = keel::u8{1u}; permIdx.push_back(j); break; }
        for (keel::usize j = 0u; j < nFields; ++j) if (!used[j]) permIdx.push_back(j);
    } else if (orderArg.isNumeric()) {
        if (orderArg.numel() != nFields) throw Error("orderfields: permutation length mismatch", 0, 0, "orderfields", "", "numkit:orderfields:badPerm");
        const auto pv = coerce::viewDouble(orderArg, scratch);
        keel::Array<keel::u8> seen(nFields, keel::u8{0u}, scratch.allocator());
        for (keel::usize i = 0u; i < nFields; ++i) {
            const keel::usize idx0 = checkedScalarIndex(pv[i]);
            if (idx0 >= nFields || seen[idx0]) throw Error("orderfields: invalid permutation", 0, 0, "orderfields", "", "numkit:orderfields:badPerm");
            seen[idx0] = keel::u8{1u}; permIdx.push_back(idx0);
        }
    } else {
        throw Error("orderfields: invalid order argument", 0, 0, "orderfields", "", "numkit:orderfields:badPerm");
    }

    if (!outs.empty()) {
        Value re = structs::createArray(s.dims().rows(), s.dims().cols(), mr);
        for (keel::usize p = 0u; p < permIdx.size(); ++p) {
            const keel::StringRef name = orig[permIdx[p]].as_ref();
            for (keel::usize k = 0u; k < re.numel(); ++k) if (const Value *v = structs::arrayElem(s, k).get(name)) structs::setField(re, k, name, *v);
        }
        outs[0] = keel::move(re);
    }
    if (outs.size() >= 2u) {
        Value perm = Value::matrix(nFields, 1u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0u; i < permIdx.size(); ++i) perm.dataMut<keel::f64>()[i] = keel::as<keel::f64>(permIdx[i] + 1u);
        outs[1] = keel::move(perm);
    }
}

Value orderfields(const Value &s, keel::Allocator *mr) { Value o; orderfields(s, Value{}, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

Value orderfieldsByNames(const Value &s, const Value &names, keel::Allocator *mr)
{
    if (!names.isCell() && !names.isText()) throw Error("orderfields: second argument must be text or cell of names", 0, 0, "orderfields", "", "numkit:orderfields:badPerm");
    Value out; orderfields(s, names, keel::MutArrayRef<Value>(&out, 1u), mr); return out;
}

Value struct2cell(const Value &s, keel::Allocator *mr)
{
    if (!s.isStruct()) throw Error("struct2cell requires a struct", 0, 0, "struct2cell", "", "numkit:struct2cell:notStruct");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto names = structs::fieldNamesInOrder(s, scratch.allocator());
    const keel::usize F = names.size();
    const Dims &sd = s.dims();
    Value c;
    if (sd.ndim() == 2 && sd.rows() == 1u && sd.cols() == 1u) {
        c = cells::create(F, 1u, mr);
        if (F > 0u) {
            const auto &fields = structs::isArray(s) ? structs::arrayElem(s, 0u) : structs::fields(s);
            for (keel::usize f = 0u; f < F; ++f) {
                const Value *val = fields.get(names[f]);
                cells::atMut(c, f) = val ? *val : Value::Empty;
            }
        }
        return c;
    }
    if (sd.ndim() == 2 && sd.cols() == 1u) {
        c = cells::create(F, sd.rows(), mr);
    } else {
        keel::usize shape[Dims::kMaxRank];
        shape[0] = F;
        const keel::i32 nd = keel::min(sd.ndim(), Dims::kMaxRank - 1);
        for (keel::i32 d = 0; d < nd; ++d) shape[1 + d] = sd.dim(d);
        c = cells::createND(shape, 1 + nd, mr);
    }
    for (keel::usize k = 0u; k < s.numel(); ++k) {
        const auto &elemMap = structs::arrayElem(s, k);
        for (keel::usize f = 0u; f < F; ++f) {
            const Value *val = elemMap.get(names[f]);
            cells::atMut(c, f + k * F) = val ? *val : Value::Empty;
        }
    }
    return c;
}

Value cell2struct(const Value &c, const Value &fields, const Value &dim, keel::Allocator *mr)
{
    if (!c.isCell()) throw Error("cell2struct: first argument must be a cell array", 0, 0, "cell2struct", "", "numkit:cell2struct:notCell");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto names = extractFieldNames(fields, "cell2struct", scratch.allocator());
    const keel::usize nFields = names.size();
    for (keel::usize i = 0u; i < nFields; ++i) {
        if (!isValidFieldName(names[i].as_ref()))
            throw Error("cell2struct: invalid field name", 0, 0, "cell2struct", "", "numkit:cell2struct:invalidFieldName");
    }
    if (dim.isUnset() || dim.isEmpty()) {
        if (c.numel() != nFields) throw Error("cell2struct: cell size must equal number of fields", 0, 0, "cell2struct", "", "numkit:cell2struct:shape");
        Value out = structs::create(mr);
        for (keel::usize i = 0u; i < nFields; ++i) structs::fieldMut(out, names[i].as_ref()) = cells::at(c, i);
        return out;
    }
    const keel::f64 df = dim.toScalar();
    if (!keel::is_finite(df) || df < 1.0 || df != keel::floor(df)) throw Error("cell2struct: dimension must be a positive integer", 0, 0, "cell2struct", "", "numkit:cell2struct:badDim");
    const keel::i32 d = keel::as<keel::i32>(df);
    if (c.dims().dim(d - 1) != nFields) throw Error("cell2struct: size(C, dim) must equal number of fields", 0, 0, "cell2struct", "", "numkit:cell2struct:shape");

    const keel::i32 nd = keel::max(c.dims().ndim(), d);
    keel::usize strideBefore = 1u, remDims[Dims::kMaxRank];
    keel::i32 remNd = 0;
    for (keel::i32 k = 0; k < d - 1; ++k) strideBefore *= c.dims().dim(k);
    for (keel::i32 k = 0; k < nd; ++k) if (k != d - 1) remDims[remNd++] = c.dims().dim(k);
    Value out = structs::createArray((remNd >= 1) ? remDims[0] : 1u, (remNd >= 2) ? remDims[1] : 1u, mr);
    if (out.numel() == 0u) {
        for (keel::usize f = 0u; f < nFields; ++f)
            structs::setFieldAll(out, names[f].as_ref(), Value::Empty);
        return out;
    }
    for (keel::usize lin = 0u; lin < out.numel(); ++lin) {
        const keel::usize low = lin % strideBefore, high = lin / strideBefore;
        for (keel::usize f = 0u; f < nFields; ++f)
            structs::setField(out, lin, names[f].as_ref(), cells::at(c, low + f * strideBefore + high * (nFields * strideBefore)));
    }
    return out;
}

Value getfieldChain(const Value &s, keel::ArrayRef<Value> subsAndFields, keel::Allocator *mr)
{
    if (subsAndFields.empty()) throw Error("getfield requires (S, name)", 0, 0, "getfield", "", "numkit:getfield:nargin");
    Value cur = s;
    for (keel::usize i = 0u; i < subsAndFields.size(); ++i) {
        if (!subsAndFields[i].isCell()) { cur = getfield(cur, subsAndFields[i], mr); continue; }
        const keel::usize idx = resolveCellSubscriptLinear(cur, subsAndFields[i], "getfield");
        if (idx >= cur.numel()) throw Error("Index exceeds array bounds.", 0, 0, "getfield", "", "numkit:getfield:indexOutOfBounds");
        if (cur.isCell()) cur = cells::at(cur, idx);
        else if (structs::isArray(cur)) cur = singleStructFromArrayElem(cur, idx, mr);
        else if (cur.isStruct()) { /* scalar struct at idx == 0 stays cur */ }
        else if (cur.isNumeric() || cur.isLogical() || cur.isChar() || cur.isString()) cur = elemAt(cur, idx, mr);
        else throw Error("getfield: unsupported array type for subscript", 0, 0, "getfield", "", "numkit:getfield:notStruct");
    }
    return cur;
}

Value setfieldChain(const Value &s, keel::ArrayRef<Value> subsFieldsAndVal, keel::Allocator *mr)
{
    if (subsFieldsAndVal.size() < 2u) throw Error("setfield requires (S, name, value)", 0, 0, "setfield", "", "numkit:setfield:nargin");
    const keel::usize pathLen = subsFieldsAndVal.size() - 1u;
    return setfieldAt(s, subsFieldsAndVal.slice(0u, pathLen), subsFieldsAndVal[pathLen], mr);
}

} // namespace numkit
