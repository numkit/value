#pragma once
// include/numkit/value/cell_ops.hpp
//
// Zero-cost typed views (`ConstCellView` / `MutCellView`) and `numkit::cells`
// free-function API over ValueType::CELL and ValueType::CSL arrays.

#include <keel/array.h>
#include <keel/function_ref.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>

namespace numkit {

// ============================================================
// ConstCellView / MutCellView — zero-cost typed views
// ============================================================

class ConstCellView
{
public:
    explicit ConstCellView(const Value &v) noexcept;

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid_; }
    [[nodiscard]] keel::usize size() const noexcept { return items_.size(); }
    [[nodiscard]] keel::ArrayRef<Value> items() const noexcept { return items_; }

    [[nodiscard]] const Value &at(keel::usize i) const;
    [[nodiscard]] const Value &operator[](keel::usize i) const noexcept { return items_[i]; }

private:
    keel::ArrayRef<Value> items_;
    bool                  valid_ = false;
};

class MutCellView
{
public:
    explicit MutCellView(Value &v);

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid_; }
    [[nodiscard]] keel::usize size() const noexcept { return items_.size(); }
    [[nodiscard]] keel::MutArrayRef<Value> items() noexcept { return items_; }

    [[nodiscard]] Value &at(keel::usize i);
    [[nodiscard]] Value &operator[](keel::usize i) noexcept { return items_[i]; }

private:
    keel::MutArrayRef<Value> items_;
    bool                     valid_ = false;
};

// ============================================================
// numkit::cells — factories, indexing & CSL operations
// ============================================================
namespace cells {

[[nodiscard]] Value create(keel::usize rows, keel::usize cols, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value create3D(keel::usize rows, keel::usize cols, keel::usize pages,
                           keel::Allocator *alloc = nullptr);
[[nodiscard]] Value createND(const keel::usize *dims, keel::i32 nd,
                           keel::Allocator *alloc = nullptr);

[[nodiscard]] const Value &at(const Value &v, keel::usize i);
[[nodiscard]] Value &atMut(Value &v, keel::usize i);
[[nodiscard]] const keel::Array<Value> &items(const Value &v);
[[nodiscard]] keel::Array<Value> &itemsMut(Value &v);
keel::usize growTo(Value &v, const keel::usize *coords, keel::i32 nd,
                   keel::Allocator *alloc = nullptr);

/// Unwrap nested 1-element cell wrappers (`{{x}} -> x`).
[[nodiscard]] Value unwrapSingletons(const Value &v);

/// Construct a `rows x cols` cell array by invoking `fn(r, c)` in column-major order.
[[nodiscard]] Value fromGrid(keel::usize rows, keel::usize cols, keel::Allocator *mr,
                             keel::FunctionRef<Value(keel::usize r, keel::usize c)> fn);

/// Visit each element `0 .. numel() - 1` of a cell array in flat column-major order.
void forEach(const Value &v, keel::FunctionRef<void(keel::usize idx, const Value &elem)> fn);

// ── CSL (comma-separated list) ───────────────────────────────
[[nodiscard]] Value createCsl(keel::usize n, keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::usize cslCount(const Value &v);
[[nodiscard]] const Value &cslAt(const Value &v, keel::usize i);
[[nodiscard]] Value &cslAtMut(Value &v, keel::usize i);
[[nodiscard]] Value collapseCsl(Value v);

} // namespace cells

} // namespace numkit
