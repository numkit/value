#pragma once
// include/numkit/value/string_ops.hpp
//
// Zero-cost typed views (`ConstStringView` / `MutStringView`) and `numkit::strings`
// free-function API over ValueType::STRING arrays.

#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/value.hpp>

namespace numkit {

struct HeapObject;

// ============================================================
// ConstStringView / MutStringView — zero-cost typed views
// ============================================================

class ConstStringView
{
public:
    explicit ConstStringView(const Value &v) noexcept;

    [[nodiscard]] bool valid() const noexcept { return isString_; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] keel::usize size() const noexcept { return items_.size(); }

    [[nodiscard]] keel::StringRef elemRef(keel::usize i) const noexcept
    {
        if (!isString_ || i >= items_.size() || !items_[i].isChar())
            return {};
        return items_[i].asStringRef();
    }

    [[nodiscard]] keel::String elem(keel::usize i, keel::Allocator *alloc = nullptr) const
    {
        return keel::String(elemRef(i), alloc);
    }

    [[nodiscard]] bool isMissing(keel::usize i) const noexcept
    {
        return isString_ && i < items_.size() && !items_[i].isChar();
    }

private:
    keel::ArrayRef<Value> items_;
    bool                  isString_ = false;
};

class MutStringView
{
public:
    explicit MutStringView(Value &v);

    [[nodiscard]] bool valid() const noexcept { return heap_ != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] keel::usize size() const noexcept;

    [[nodiscard]] keel::StringRef elemRef(keel::usize i) const noexcept;
    [[nodiscard]] bool isMissing(keel::usize i) const noexcept;

    void elemSet(keel::usize i, keel::StringRef s);
    void setMissing(keel::usize i);
    void copySlot(keel::usize dstIdx, const Value &src, keel::usize srcIdx);

private:
    HeapObject *heap_ = nullptr;
};

// ============================================================
// numkit::strings — factories & slot operations over STRING
// ============================================================
namespace strings {

[[nodiscard]] Value scalar(keel::StringRef s, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value missing(keel::Allocator *alloc = nullptr);
[[nodiscard]] Value array(keel::usize rows, keel::usize cols, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value array3D(keel::usize rows, keel::usize cols, keel::usize pages,
                            keel::Allocator *alloc = nullptr);
[[nodiscard]] Value arrayND(const keel::usize *dims, keel::i32 nd,
                            keel::Allocator *alloc = nullptr);

[[nodiscard]] keel::StringRef elemRef(const Value &v, keel::usize i);
[[nodiscard]] keel::String elem(const Value &v, keel::usize i, keel::Allocator *alloc = nullptr);
void elemSet(Value &v, keel::usize i, keel::StringRef s);
[[nodiscard]] bool isMissing(const Value &v, keel::usize i) noexcept;
void setMissing(Value &v, keel::usize i);
void copySlot(Value &dst, keel::usize dstIdx, const Value &src, keel::usize srcIdx);

} // namespace strings

} // namespace numkit
