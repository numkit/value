// include/numkit/value/tensor_ops.hpp
//
// Pure L0 tensor construction, shape manipulation, sorting, find, and sparse ops
// over numkit::Value (links only keel::keel; zero vmath/linalg/random/STL).
#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

namespace numkit {

// ── Array Construction & Shape Queries ──────────────────────────────────────

[[nodiscard]] Value zeros(keel::usize rows,
                          keel::usize cols,
                          keel::usize pages = 0u,
                          keel::Allocator *mr = nullptr);
[[nodiscard]] Value zerosND(const keel::usize *dims,
                            keel::usize nDims,
                            keel::Allocator *mr = nullptr);
[[nodiscard]] Value zeros(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

[[nodiscard]] Value ones(keel::usize rows,
                         keel::usize cols,
                         keel::usize pages = 0u,
                         keel::Allocator *mr = nullptr);
[[nodiscard]] Value onesND(const keel::usize *dims,
                           keel::usize nDims,
                           keel::Allocator *mr = nullptr);
[[nodiscard]] Value ones(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

[[nodiscard]] Value eye(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr);
[[nodiscard]] Value eye(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

[[nodiscard]] Value trueArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value falseArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value nanArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value infArray(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

[[nodiscard]] Value colon(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value colonRange(keel::f64 start, keel::f64 stop, keel::Allocator *mr = nullptr);
[[nodiscard]] Value colonRange(keel::f64 start, keel::f64 step, keel::f64 stop, keel::Allocator *mr = nullptr);
[[nodiscard]] Value colonRangeTyped(keel::f64 start, keel::f64 stop, ValueType t, keel::Allocator *mr = nullptr);
[[nodiscard]] Value colonRangeTyped(keel::f64 start, keel::f64 step, keel::f64 stop,
                                    ValueType t, keel::Allocator *mr = nullptr);
[[nodiscard]] keel::usize colonCount(keel::f64 start, keel::f64 step, keel::f64 stop);

[[nodiscard]] Value size(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value size(const Value &x, keel::i32 dim, keel::Allocator *mr = nullptr);
void size(const Value &x,
          const Value &dim,
          keel::MutArrayRef<Value> outs,
          keel::Allocator *mr = nullptr);
void size(const Value &x,
          keel::ArrayRef<Value> dims,
          keel::MutArrayRef<Value> outs,
          keel::Allocator *mr = nullptr);
[[nodiscard]] keel::Tuple<Value, Value> sizePair(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value length(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value numel(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value ndims(const Value &x, keel::Allocator *mr = nullptr);

// ── Reshaping, Concatenation, Permutation, and Subscript Indexing ───────────

[[nodiscard]] Value reshape2D(const Value &x, keel::usize rows, keel::usize cols,
                              keel::Allocator *mr = nullptr);
[[nodiscard]] Value reshapeDims(const Value &x, const Dims &newDims, keel::Allocator *mr = nullptr);
[[nodiscard]] Value orientVector(const Value &x, bool asColumn, keel::Allocator *mr = nullptr);
[[nodiscard]] Value permMatrixToRowVec1(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value diagCol(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value sliceCols(const Value &x, keel::usize firstCol, keel::usize numCols,
                              keel::Allocator *mr = nullptr);
[[nodiscard]] Value sliceBlock(const Value &x, keel::usize rows, keel::usize cols,
                               keel::Allocator *mr = nullptr);

[[nodiscard]] Value reshape(const Value &x,
                            keel::usize rows,
                            keel::usize cols,
                            keel::usize pages = 0u,
                            keel::Allocator *mr = nullptr);
[[nodiscard]] Value reshapeND(const Value &x,
                              keel::ArrayRef<keel::usize> dims,
                              keel::Allocator *mr = nullptr);

[[nodiscard]] Value reshape(const Value &x,
                            keel::ArrayRef<keel::usize> dims,
                            keel::Allocator *mr = nullptr);

[[nodiscard]] Value reshape(const Value &x,
                            const Value &dim1,
                            keel::ArrayRef<Value> moreDims,
                            keel::Allocator *mr = nullptr);

[[nodiscard]] Value squeeze(const Value &x, keel::Allocator *mr = nullptr);

struct ShiftDimAuto {
    Value v;
    keel::i32 dropped = 0;
};

[[nodiscard]] Value shiftdim(const Value &x, keel::i32 n = 0, keel::Allocator *mr = nullptr);
[[nodiscard]] ShiftDimAuto shiftdimAuto(const Value &x, keel::Allocator *mr = nullptr);
void shiftdim(const Value &x,
              const Value &n,
              keel::MutArrayRef<Value> outs,
              keel::Allocator *mr = nullptr);

[[nodiscard]] Value permute(const Value &x,
                            keel::ArrayRef<keel::i32> order,
                            keel::Allocator *mr = nullptr);
[[nodiscard]] Value permute(const Value &x,
                            const Value &order,
                            keel::Allocator *mr = nullptr);
[[nodiscard]] Value ipermute(const Value &x,
                             keel::ArrayRef<keel::i32> order,
                             keel::Allocator *mr = nullptr);
[[nodiscard]] Value ipermute(const Value &x,
                             const Value &order,
                             keel::Allocator *mr = nullptr);

[[nodiscard]] Value horzcat(keel::ArrayRef<Value> values, keel::Allocator *mr = nullptr);
[[nodiscard]] Value vertcat(keel::ArrayRef<Value> values, keel::Allocator *mr = nullptr);
[[nodiscard]] Value cat(keel::i32 dim,
                        keel::ArrayRef<Value> values,
                        keel::Allocator *mr = nullptr);
[[nodiscard]] Value cat(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

[[nodiscard]] Value sub2ind(const Value &siz,
                            keel::ArrayRef<Value> subs,
                            keel::Allocator *mr = nullptr);
[[nodiscard]] keel::Array<Value> ind2sub(const Value &siz,
                                         const Value &ind,
                                         keel::usize nout = 0u,
                                         keel::Allocator *mr = nullptr);
void ind2sub(const Value &siz,
             const Value &ind,
             keel::MutArrayRef<Value> outs,
             keel::Allocator *mr = nullptr);

// ── Flip, Rotate, and Tiling ────────────────────────────────────────────────

[[nodiscard]] Value flipCellStr(const Value &x,
                                keel::i32 axis,
                                keel::StringRef fn,
                                keel::Allocator *mr = nullptr);
[[nodiscard]] Value flipNDAlongAxis(const Value &x,
                                    keel::i32 axis,
                                    keel::StringRef fn,
                                    keel::Allocator *mr = nullptr);
[[nodiscard]] Value transpose2D(const Value &x,
                                keel::StringRef fnName = "transpose",
                                keel::Allocator *mr = nullptr);
[[nodiscard]] Value flip(const Value &x, keel::i32 dim1Based = 0, keel::Allocator *mr = nullptr);
[[nodiscard]] Value flip(const Value &x, const Value &dim, keel::Allocator *mr = nullptr);
[[nodiscard]] Value fliplr(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value flipud(const Value &x, keel::Allocator *mr = nullptr);

[[nodiscard]] Value rot90CellStr(const Value &x, keel::i32 kMod, keel::Allocator *mr = nullptr);
[[nodiscard]] Value rot90(const Value &x, keel::i32 k = 1, keel::Allocator *mr = nullptr);
[[nodiscard]] Value rot90(const Value &x, const Value &k, keel::Allocator *mr = nullptr);

[[nodiscard]] Value repmat(const Value &x,
                           keel::usize m,
                           keel::usize n,
                           keel::usize p,
                           keel::Allocator *mr = nullptr);
[[nodiscard]] inline Value repmat(const Value &x,
                                  keel::usize m,
                                  keel::usize n,
                                  keel::Allocator *mr = nullptr)
{
    return repmat(x, m, n, 1u, mr);
}
[[nodiscard]] Value repmatND(const Value &x,
                             keel::ArrayRef<keel::usize> tiles,
                             keel::Allocator *mr = nullptr);
[[nodiscard]] Value repmat(const Value &x,
                           const Value &reps,
                           keel::ArrayRef<Value> extraReps,
                           keel::Allocator *mr = nullptr);

[[nodiscard]] Value repelem(const Value &x, keel::usize n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value repelem(const Value &x,
                            keel::usize m,
                            keel::usize n,
                            keel::Allocator *mr = nullptr);
[[nodiscard]] Value repelem(const Value &x, const Value &counts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value repelem(const Value &x,
                            const Value &rCounts,
                            const Value &cCounts,
                            keel::Allocator *mr = nullptr);

// ── Padding, Trimming, Resizing, Head, and Tail ─────────────────────────────

[[nodiscard]] Value head(const Value &x, keel::usize k = 8u, keel::Allocator *mr = nullptr);
[[nodiscard]] Value head(const Value &x, const Value &k, keel::Allocator *mr = nullptr);
[[nodiscard]] Value tail(const Value &x, keel::usize k = 8u, keel::Allocator *mr = nullptr);
[[nodiscard]] Value tail(const Value &x, const Value &k, keel::Allocator *mr = nullptr);

[[nodiscard]] Value paddata(const Value &v, keel::usize n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value paddata(const Value &x,
                            keel::usize len,
                            keel::i32 dim,
                            keel::StringRef side = "right",
                            keel::Allocator *mr = nullptr);
[[nodiscard]] Value paddata(const Value &v,
                            keel::usize n,
                            keel::i32 dim,
                            keel::StringRef side,
                            keel::f64 fillValue,
                            keel::Allocator *mr = nullptr);
[[nodiscard]] Value paddata(const Value &x,
                            const Value &len,
                            keel::ArrayRef<Value> opts,
                            keel::Allocator *mr = nullptr);

[[nodiscard]] Value trimdata(const Value &v, keel::usize n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value trimdata(const Value &v,
                             keel::usize n,
                             keel::i32 dim,
                             keel::StringRef side = "right",
                             keel::Allocator *mr = nullptr);
[[nodiscard]] Value trimdata(const Value &x,
                             const Value &len,
                             keel::ArrayRef<Value> opts,
                             keel::Allocator *mr = nullptr);

[[nodiscard]] Value resize(const Value &v, keel::usize n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value resize(const Value &v,
                           keel::usize n,
                           keel::i32 dim,
                           keel::StringRef side,
                           keel::f64 fillValue = 0.0,
                           keel::Allocator *mr = nullptr);
[[nodiscard]] Value resize(const Value &x,
                           const Value &len,
                           keel::ArrayRef<Value> opts,
                           keel::Allocator *mr = nullptr);

// ── Sorting & Order Predicates ──────────────────────────────────────────────

enum class NanPlace : keel::u8 {
    Auto = 0,
    First = 1,
    Last = 2,
};

[[nodiscard]] Value sortValues(const Value &x,
                               keel::i32 dim = 0,
                               bool descend = false,
                               NanPlace nanPlace = NanPlace::Auto,
                               keel::Allocator *mr = nullptr);
[[nodiscard]] keel::Tuple<Value, Value> sort(const Value &x,
                                             keel::i32 dim = 0,
                                             bool descend = false,
                                             NanPlace nanPlace = NanPlace::Auto,
                                             keel::Allocator *mr = nullptr);
void sort(const Value &x,
          keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs,
          keel::Allocator *mr = nullptr);

[[nodiscard]] keel::Tuple<Value, Value> sortrows(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] keel::Tuple<Value, Value> sortrows(const Value &x,
                                                 keel::ArrayRef<keel::i32> cols,
                                                 keel::Allocator *mr = nullptr);
void sortrows(const Value &x,
              keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs,
              keel::Allocator *mr = nullptr);

[[nodiscard]] Value issorted(const Value &x,
                             const Value &mode = Value::Empty,
                             keel::Allocator *mr = nullptr);
[[nodiscard]] Value issorted(const Value &x,
                             keel::ArrayRef<Value> opts,
                             keel::Allocator *mr = nullptr);
[[nodiscard]] Value issortedrows(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value issortedrows(const Value &x,
                                 keel::ArrayRef<Value> opts,
                                 keel::Allocator *mr = nullptr);

[[nodiscard]] keel::Tuple<Value, Value> topkrows(const Value &x,
                                                 keel::usize k,
                                                 keel::ArrayRef<keel::i32> cols = {},
                                                 keel::ArrayRef<bool> desc = {},
                                                 keel::Allocator *mr = nullptr);
[[nodiscard]] keel::Tuple<Value, Value> topkrows(const Value &x,
                                                 keel::usize k,
                                                 keel::ArrayRef<keel::i32> cols,
                                                 keel::ArrayRef<bool> desc,
                                                 keel::StringRef comparisonMethod,
                                                 keel::Allocator *mr = nullptr);
[[nodiscard]] Value topkrowsValues(const Value &x,
                                   keel::usize k,
                                   keel::ArrayRef<keel::i32> cols = {},
                                   keel::ArrayRef<bool> desc = {},
                                   keel::StringRef comparisonMethod = "auto",
                                   keel::Allocator *mr = nullptr);
void topkrows(const Value &x,
              const Value &k,
              keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs,
              keel::Allocator *mr = nullptr);

// ── Find & Nonzeros ─────────────────────────────────────────────────────────

[[nodiscard]] Value find(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value find(const Value &x,
                         keel::usize k,
                         bool fromLast = false,
                         keel::Allocator *mr = nullptr);
void find(const Value &x,
          keel::usize k,
          bool fromLast,
          keel::MutArrayRef<Value> outs,
          keel::Allocator *mr = nullptr);
void find(const Value &x,
          const Value &k,
          const Value &dir,
          keel::MutArrayRef<Value> outs,
          keel::Allocator *mr = nullptr);

template <keel::usize N>
    requires(N >= 1u && N <= 3u)
[[nodiscard]] inline ValueOut<N> find(const Value &x,
                                      keel::usize k = 0u,
                                      bool fromLast = false,
                                      keel::Allocator *mr = nullptr)
{
    Value outBuf_[N];
    find(x, k, fromLast, keel::MutArrayRef<Value>(outBuf_, N), mr);
    return moveValueOut<N>(outBuf_);
}

[[nodiscard]] Value nnz(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value nonzeros(const Value &x, keel::Allocator *mr = nullptr);

// ── Sparse Matrix Builders & Factorisation ──────────────────────────────────

[[nodiscard]] Value sparse(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value full(const Value &x, keel::Allocator *mr = nullptr);
void spdiags(keel::ArrayRef<Value> args,
             keel::MutArrayRef<Value> outs,
             keel::Allocator *mr = nullptr);
[[nodiscard]] Value ichol(const Value &A,
                          const Value &opts = Value(),
                          keel::Allocator *mr = nullptr);

} // namespace numkit
