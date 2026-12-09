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
