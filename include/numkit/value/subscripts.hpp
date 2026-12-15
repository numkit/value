// include/numkit/value/subscripts.hpp
//
// Element indexing, subscript resolution, slicing, indexed assignment,
// indexed deletion, and in-place resizing algorithms over `numkit::Value`.
#pragma once

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/string.h>

#include <numkit/value/dims.hpp>
#include <numkit/value/value.hpp>

namespace numkit {

// ── Element access ──────────────────────────────────────────────────────────

[[nodiscard]] Value elemAt(const Value &v, keel::usize linearIdx, keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::f64 elemAsDouble(const Value &v, keel::usize idx);
[[nodiscard]] keel::c64 elemAsComplex(const Value &v, keel::usize idx);

[[nodiscard]] keel::f64 doubleElem(const Value &v, keel::usize i);
[[nodiscard]] keel::f64 doubleElem(const Value &v, keel::usize r, keel::usize c);
[[nodiscard]] keel::f64 doubleElem(const Value &v, keel::usize r, keel::usize c, keel::usize p);

[[nodiscard]] keel::f64 &doubleElemMut(Value &v, keel::usize i);
[[nodiscard]] keel::f64 &doubleElemMut(Value &v, keel::usize r, keel::usize c);
[[nodiscard]] keel::f64 &doubleElemMut(Value &v, keel::usize r, keel::usize c, keel::usize p);

[[nodiscard]] keel::c64 complexElem(const Value &v, keel::usize i);
[[nodiscard]] keel::c64 complexElem(const Value &v, keel::usize r, keel::usize c);
[[nodiscard]] keel::c32 complexSingleElem(const Value &v, keel::usize i);
[[nodiscard]] keel::c32 complexSingleElem(const Value &v, keel::usize r, keel::usize c);

[[nodiscard]] char charElem(const Value &v, keel::usize i);
[[nodiscard]] char &charElemMut(Value &v, keel::usize i);
[[nodiscard]] keel::String charRow(const Value &v, keel::usize r, keel::Allocator *alloc = nullptr);

// ── Subscript resolution & slice / gather ───────────────────────────────────

[[nodiscard]] Value makeSliceView(const Value &v, const Dims &sliceDims, keel::usize elemOffset,
                                  keel::Allocator *alloc = nullptr);

[[nodiscard]] Value indexGet(const Value &v, const keel::usize *indices, keel::usize count,
                             keel::Allocator *alloc = nullptr);
[[nodiscard]] Value indexGetByDouble(const Value &v, const Value &idx, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value indexGet2D(const Value &v, const keel::usize *rowIdx, keel::usize nrows,
                               const keel::usize *colIdx, keel::usize ncols, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value indexGet3D(const Value &v, const keel::usize *rowIdx, keel::usize nrows,
                               const keel::usize *colIdx, keel::usize ncols,
                               const keel::usize *pageIdx, keel::usize npages, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value indexGetND(const Value &v, const keel::usize *const *perDimIdx,
                               const keel::usize *perDimCount, keel::i32 nd,
                               keel::Allocator *alloc = nullptr);
[[nodiscard]] Value indexRows(const Value &v, const keel::usize *rowIds, keel::usize rowCount,
                              keel::Allocator *alloc = nullptr);
[[nodiscard]] Value indexCols(const Value &v, const keel::usize *colIds, keel::usize colCount,
                              keel::Allocator *alloc = nullptr);
[[nodiscard]] Value logicalIndex(const Value &v, const keel::u8 *mask, keel::usize maskLen,
                                 keel::Allocator *alloc = nullptr);

[[nodiscard]] keel::Array<keel::usize> resolveIndices(const Value &idx, keel::usize dimSize,
                                                      keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::Array<keel::usize> resolveIndicesUnchecked(const Value &idx,
                                                               keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::usize checkedScalarIndex(keel::f64 oneBased);

// ── Indexed assignment ──────────────────────────────────────────────────────

void elemSet(Value &v, keel::usize linearIdx, const Value &val);
void indexSet(Value &v, const keel::usize *indices, keel::usize count, const Value &val);
void indexSet1D(Value &v, const Value &idx, const Value &val, keel::Allocator *alloc = nullptr);
void indexSetByDouble(Value &v, const Value &idx, const Value &val, keel::Allocator *alloc = nullptr);
void indexSet2D(Value &v, const keel::usize *rowIdx, keel::usize nrows,
                const keel::usize *colIdx, keel::usize ncols, const Value &val);
void indexSet3D(Value &v, const keel::usize *rowIdx, keel::usize nrows,
                const keel::usize *colIdx, keel::usize ncols,
                const keel::usize *pageIdx, keel::usize npages, const Value &val);
void indexSetND(Value &v, const keel::usize *const *perDimIdx,
                const keel::usize *perDimCount, keel::i32 nd,
                const Value &val, keel::Allocator *alloc = nullptr);
void logicalIndexSet(Value &v, const keel::u8 *mask, keel::usize maskLen,
                     const Value &val, keel::Allocator *alloc = nullptr);

// ── Indexed deletion ────────────────────────────────────────────────────────

void indexDelete(Value &v, const keel::usize *indices, keel::usize count, keel::Allocator *alloc = nullptr);
void indexDelete2D(Value &v, const keel::usize *rowIdx, keel::usize nrows,
                   const keel::usize *colIdx, keel::usize ncols, keel::Allocator *alloc = nullptr);
void indexDelete3D(Value &v, const keel::usize *rowIdx, keel::usize nrows,
                   const keel::usize *colIdx, keel::usize ncols,
                   const keel::usize *pageIdx, keel::usize npages, keel::Allocator *alloc = nullptr);
void indexDeleteND(Value &v, const keel::usize *const *perDimIdx,
                   const keel::usize *perDimCount, keel::i32 nd, keel::Allocator *alloc = nullptr);

// ── In-place array resizing ─────────────────────────────────────────────────

void resize2D(Value &v, keel::usize newRows, keel::usize newCols, keel::Allocator *alloc = nullptr);
void resize3D(Value &v, keel::usize newRows, keel::usize newCols, keel::usize newPages,
              keel::Allocator *alloc = nullptr);
void resizeND(Value &v, const keel::usize *newDims, keel::i32 nd, keel::Allocator *alloc = nullptr);
void ensureSize(Value &v, keel::usize linearIdx, keel::Allocator *alloc = nullptr);
void appendScalar(Value &v, keel::f64 val, keel::Allocator *alloc = nullptr);
void appendScalarCol(Value &v, keel::f64 val, keel::Allocator *alloc = nullptr);

} // namespace numkit
