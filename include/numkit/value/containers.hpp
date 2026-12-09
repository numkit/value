// include/numkit/value/containers.hpp
//
// Engine-free key-value container API (`dictionary` value semantics, `containers.Map`
// handle semantics).
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>

namespace numkit::containers {

/// Construct an unconfigured `dictionary` value (`dictionary()`).
[[nodiscard]] Value makeDictionary(keel::Allocator *mr = nullptr);

/// Construct a `dictionary` populated with `keys` and `vals` (`dictionary(keys, vals)`).
[[nodiscard]] Value makeDictionary(const Value &keys, const Value &vals, keel::Allocator *mr = nullptr);

/// Construct an empty `containers.Map` handle object (`containers.Map()`).
[[nodiscard]] Value makeContainersMap(keel::Allocator *mr = nullptr);

/// Construct a `containers.Map` handle object from `(keys, vals)` or name-value options.
[[nodiscard]] Value makeContainersMap(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// Insert or overwrite `key` -> `val` in-place (COW detaches value containers; aliases handle containers).
void set(Value &m, const Value &key, const Value &val);

/// Retrieve the value associated with `key`, throwing if absent.
[[nodiscard]] Value get(const Value &m, const Value &key);

/// Return a container with `keys` mapped to `vals` (`insert(d, keys, vals)`).
[[nodiscard]] Value insert(const Value &m,
                           const Value &keys,
                           const Value &vals,
                           keel::Allocator *mr = nullptr);

/// Return a container with `keys` removed (`remove(d, keys)`).
[[nodiscard]] Value remove(const Value &m, const Value &keys, keel::Allocator *mr = nullptr);

/// Remove a single `key` in-place from `m` if present.
void removeInPlace(Value &m, const Value &key);

/// Look up `keys` in `m`, using `fallback` when provided for missing keys (`lookup(d, keys, ...)`).
[[nodiscard]] Value lookup(const Value &m,
                           const Value &keys,
                           const Value &fallback = Value{},
                           keel::Allocator *mr = nullptr);

/// Return all key-value entries in `m` as a table (default), `"struct"` array, or `"cell"` matrix.
[[nodiscard]] Value entries(const Value &m,
                            const Value &format = Value{},
                            keel::Allocator *mr = nullptr);

/// Return keys stored in `m` (`keys(m)`).
[[nodiscard]] Value keys(const Value &m, keel::Allocator *mr = nullptr);

/// Return values stored in `m` (`values(m)`).
[[nodiscard]] Value values(const Value &m, keel::Allocator *mr = nullptr);

/// Test whether a single `key` exists in `m`.
[[nodiscard]] bool hasKey(const Value &m, const Value &key);

/// Test membership of `keys` in `m`, returning a logical scalar or logical array (`isKey(m, keys)`).
[[nodiscard]] Value isKey(const Value &m, const Value &keys, keel::Allocator *mr = nullptr);

/// Return the number of entries in `m`.
[[nodiscard]] keel::usize count(const Value &m);

/// Return the number of entries in `m` as a scalar double `Value` (`numEntries(m)`).
[[nodiscard]] Value numEntries(const Value &m, keel::Allocator *mr = nullptr);

/// Test whether `m` is configured with key/value types (`isconfigured(m)`).
[[nodiscard]] Value isconfigured(const Value &m, keel::Allocator *mr = nullptr);

} // namespace numkit::containers
