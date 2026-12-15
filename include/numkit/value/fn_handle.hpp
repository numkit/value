// include/numkit/value/fn_handle.hpp
//
// numkit::FnHandle — canonical callback type used by the numerical-library API
// for any function that takes a user-supplied function handle (fzero, integral,
// fminsearch, cellfun, structfun, …).

#pragma once

#include <keel/function_ref.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/value.hpp>

namespace numkit {

struct HeapObject;

/// @brief Function-handle callback.
///
/// `args` carries the per-call inputs; `outs` is the caller-allocated
/// output slice (its `.size()` is the requested `nargout`). `alloc` is
/// the caller's allocator — callbacks should pass it when constructing
/// output Values.
using FnHandle = keel::FunctionRef<void(keel::ArrayRef<Value>    args,
                                        keel::MutArrayRef<Value> outs,
                                        keel::Allocator *        alloc)>;

// ============================================================
// ConstFuncHandleView / MutFuncHandleView — typed views
// ============================================================

class ConstFuncHandleView
{
public:
    explicit ConstFuncHandleView(const Value &v) noexcept;

    [[nodiscard]] bool valid() const noexcept { return heap_ != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] keel::StringRef nameRef() const;
    [[nodiscard]] keel::String name(keel::Allocator *alloc = nullptr) const;
    [[nodiscard]] keel::StringRef sourceRef() const;
    [[nodiscard]] keel::String source(keel::Allocator *alloc = nullptr) const;
    [[nodiscard]] keel::usize captureCount() const noexcept;
    [[nodiscard]] const Value &capture(keel::usize i) const;

private:
    const HeapObject *heap_ = nullptr;
};

class MutFuncHandleView
{
public:
    explicit MutFuncHandleView(Value &v);

    [[nodiscard]] bool valid() const noexcept { return heap_ != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] keel::StringRef nameRef() const;
    [[nodiscard]] keel::StringRef sourceRef() const;
    [[nodiscard]] keel::usize captureCount() const noexcept;
    [[nodiscard]] const Value &capture(keel::usize i) const;

    void setSource(keel::StringRef source);
    void setCaptures(const Value *captures, keel::usize count);

private:
    HeapObject *heap_ = nullptr;
};

// ============================================================
// numkit::fn_handle — free-function operations over FUNC_HANDLE
// ============================================================
namespace fn_handle {

[[nodiscard]] Value create(keel::StringRef name, keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::StringRef nameRef(const Value &v);
[[nodiscard]] keel::String name(const Value &v, keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::StringRef sourceRef(const Value &v);
[[nodiscard]] keel::String source(const Value &v, keel::Allocator *alloc = nullptr);
void setSource(Value &v, keel::StringRef source);
[[nodiscard]] keel::usize captureCount(const Value &v);
[[nodiscard]] const Value &capture(const Value &v, keel::usize i);
void setCaptures(Value &v, const Value *captures, keel::usize count);

} // namespace fn_handle

} // namespace numkit
