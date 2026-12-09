// include/numkit/value/datatypes.hpp
//
// Pure L0 text-cast, struct-field, and attribute-validation helpers over numkit::Value.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/value.hpp>

namespace numkit {

// ── Text Conversions ────────────────────────────────────────────────────────

/// Convert `x` to a character array (`char(x)`).
[[nodiscard]] Value toChar(const Value &x, keel::Allocator *mr = nullptr);

/// Convert `x` to a string scalar or string array (`string(x)`).
[[nodiscard]] Value toString(const Value &x, keel::Allocator *mr = nullptr);

/// Alias for `toString(x, mr)` avoiding collision with `Value::toString()` when needed.
[[nodiscard]] inline Value toStringValue(const Value &x, keel::Allocator *mr = nullptr)
{
    return toString(x, mr);
}

/// Convert an argument list to a string scalar/array (`string(...)`, `string()` -> `""`).
[[nodiscard]] Value string(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// Convert `x` to a character array (`char(x, ...)` / `setstr(x, ...)`).
[[nodiscard]] Value charArray(const Value &x,
                              keel::ArrayRef<Value> opts = {},
                              keel::Allocator *mr = nullptr);

/// Vertically concatenate non-empty text arguments into a character array (`strvcat(...)`).
[[nodiscard]] Value strvcat(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// Sanitize a single text string into a valid identifier (`makeValidIdentifier`).
[[nodiscard]] keel::String makeValidIdentifier(keel::StringRef raw,
                                               keel::Allocator *mr = nullptr);

/// Convert one or more strings into valid identifiers (`[N, modified] = makeValidName(S, ...)`).
void makeValidName(const Value &in,
                   keel::ArrayRef<Value> opts,
                   keel::MutArrayRef<Value> outs,
                   keel::Allocator *mr = nullptr);

/// Single-output overload returning sanitized identifier(s) for `makeValidName`.
[[nodiscard]] inline Value makeValidName(const Value &in,
                                         keel::ArrayRef<Value> opts = {},
                                         keel::Allocator *mr = nullptr)
{
    Value out;
    makeValidName(in, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// Structured multi-output `makeValidName` returning `[N]` or `[N, modified]`.
template <keel::usize N> requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> makeValidName(const Value &in,
                                               keel::ArrayRef<Value> opts = {},
                                               keel::Allocator *mr = nullptr)
{
    Value buf[N];
    makeValidName(in, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

// ── Structure Field Manipulation ────────────────────────────────────────────

/// Test whether structure `s` contains `field` (`isfield(s, field)`).
[[nodiscard]] Value isfield(const Value &s, keel::StringRef field, keel::Allocator *mr = nullptr);
[[nodiscard]] Value isfield(const Value &s, const Value &field, keel::Allocator *mr = nullptr);

/// Return the value of `field` in structure `s` (`getfield(s, field)`).
[[nodiscard]] Value getfield(const Value &s, keel::StringRef field, keel::Allocator *mr = nullptr);
[[nodiscard]] Value getfield(const Value &s, const Value &field, keel::Allocator *mr = nullptr);

/// Return a copy of `s` (or a new struct if `s` is empty) with `field` set to `val`.
[[nodiscard]] Value setfield(const Value &s,
                             keel::StringRef field,
                             const Value &val,
                             keel::Allocator *mr = nullptr);
[[nodiscard]] Value setfield(const Value &s,
                             const Value &field,
                             const Value &val,
                             keel::Allocator *mr = nullptr);

/// Return a copy of `s` with `field` removed (`rmfield(s, field)`).
[[nodiscard]] Value rmfield(const Value &s, keel::StringRef field, keel::Allocator *mr = nullptr);
[[nodiscard]] Value rmfield(const Value &s, const Value &field, keel::Allocator *mr = nullptr);

/// Construct an empty `0x0` scalar structure (`struct()`).
[[nodiscard]] Value structure(keel::Allocator *mr = nullptr);

/// Construct a scalar structure or struct array from field name/value pairs (`struct(f1, v1, ...)`).
[[nodiscard]] Value structure(keel::ArrayRef<Value> nameValuePairs, keel::Allocator *mr = nullptr);

/// Return a column cell array of field names in insertion order (`fieldnames(s)`).
[[nodiscard]] Value fieldnames(const Value &s, keel::Allocator *mr = nullptr);

/// Return a copy of `s` with fields sorted alphabetically (`orderfields(s)`).
[[nodiscard]] Value orderfields(const Value &s, keel::Allocator *mr = nullptr);

/// Reorder fields of `s` according to `orderArg` (name list, struct, or 1-based permutation) and optionally emit permutation indices.
void orderfields(const Value &s,
                 const Value &orderArg,
                 keel::MutArrayRef<Value> outs,
                 keel::Allocator *mr = nullptr);

/// Reorder fields of `s` according to `names` (`orderfields(s, names)`).
[[nodiscard]] Value orderfieldsByNames(const Value &s, const Value &names, keel::Allocator *mr = nullptr);

/// Convert a scalar structure or struct array to a cell array (`struct2cell(s)`).
[[nodiscard]] Value struct2cell(const Value &s, keel::Allocator *mr = nullptr);

/// Convert a cell array `c` and field list `fields` (optionally along `dim`) into a structure (`cell2struct`).
[[nodiscard]] Value cell2struct(const Value &c,
                                const Value &fields,
                                const Value &dim = Value{},
                                keel::Allocator *mr = nullptr);

/// Traverse chained `{idx}` struct-array subscripts and `.field` accesses (`getfield(s, ...)`).
[[nodiscard]] Value getfieldChain(const Value &s,
                                  keel::ArrayRef<Value> subsAndFields,
                                  keel::Allocator *mr = nullptr);

/// Return a copy of `s` updated through chained `{idx}` subscripts and `.field` names (`setfield(s, ..., val)`).
[[nodiscard]] Value setfieldChain(const Value &s,
                                  keel::ArrayRef<Value> subsFieldsAndVal,
                                  keel::Allocator *mr = nullptr);

// ── Cell Array Construction & Conversions ───────────────────────────────────

/// Construct an `n`-by-`n` cell array (`cell(n)`).
[[nodiscard]] Value cell(keel::usize n, keel::Allocator *mr = nullptr);

/// Construct a `rows`-by-`cols` cell array (`cell(rows, cols)`).
[[nodiscard]] Value cell(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr);

/// Construct a `rows`-by-`cols`-by-`pages` cell array (`cell(rows, cols, pages)`).
[[nodiscard]] Value cell(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr = nullptr);

/// Construct an N-D cell array from dimension arguments (`cell(sz1, sz2, ...)` or `cell(szVec)`).
[[nodiscard]] Value cell(keel::ArrayRef<Value> dimsArgs, keel::Allocator *mr = nullptr);

/// Convert array `x` into a cell array, optionally collapsing `dims` into each cell (`num2cell(x[, dims])`).
[[nodiscard]] Value num2cell(const Value &x, const Value &dims = Value{}, keel::Allocator *mr = nullptr);

/// Concatenate the contents of cell array `c` into a single array (`cell2mat(c)`).
[[nodiscard]] Value cell2mat(const Value &c, keel::Allocator *mr = nullptr);

/// Partition array `x` into a cell array of subarrays sized by `dimSizes` (`mat2cell(x, d1, d2, ...)`).
[[nodiscard]] Value mat2cell(const Value &x, keel::ArrayRef<Value> dimSizes, keel::Allocator *mr = nullptr);

/// Partition 2-D array `x` into blocks sized by `rowSizes` and optional `colSizes` (`mat2cell(x, r[, c])`).
[[nodiscard]] Value mat2cell(const Value &x,
                             const Value &rowSizes,
                             const Value &colSizes = Value::Empty,
                             keel::Allocator *mr = nullptr);

/// Test whether `c` is a cell array of character vectors (`iscellstr(c)`).
[[nodiscard]] Value iscellstr(const Value &c, keel::Allocator *mr = nullptr);

/// Convert a char array, string array, or cell array into a cell array of character vectors (`cellstr(x)`).
[[nodiscard]] Value cellstr(const Value &x, keel::Allocator *mr = nullptr);

// ── Attribute Validation ────────────────────────────────────────────────────

/// Validate class, shape, size, and element attributes of `val`.
void validateattributes(const Value &val,
                        const Value &classes,
                        const Value &attrs,
                        const Value &arg4 = Value{},
                        const Value &arg5 = Value{},
                        const Value &arg6 = Value{},
                        keel::Allocator *mr = nullptr);

} // namespace numkit
