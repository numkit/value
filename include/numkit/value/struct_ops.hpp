#pragma once
// include/numkit/value/struct_ops.hpp
//
// Zero-cost typed views (`ConstStructView` / `MutStructView`) and `numkit::structs`
// free-function API over ValueType::STRUCT arrays.

#include <keel/array.h>
#include <keel/hash_map.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/value.hpp>

namespace numkit {

struct HeapObject;

// ============================================================
// ConstStructView / MutStructView — zero-cost typed views
// ============================================================

class ConstStructView
{
public:
    explicit ConstStructView(const Value &v) noexcept;

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid_; }
    [[nodiscard]] keel::usize count() const noexcept { return elems_.size(); }
    [[nodiscard]] bool isArray() const noexcept { return elems_.size() > 1u; }
    [[nodiscard]] keel::ArrayRef<keel::HashMap<keel::String, Value>> elems() const noexcept { return elems_; }

    [[nodiscard]] const keel::HashMap<keel::String, Value> &elem(keel::usize i) const;
    [[nodiscard]] const keel::HashMap<keel::String, Value> &scalarFields() const;
    [[nodiscard]] bool hasField(keel::StringRef name) const noexcept;
    [[nodiscard]] const Value &field(keel::StringRef name) const;
    [[nodiscard]] const Value *tryField(keel::StringRef name) const noexcept
    {
        return (valid_ && elems_.size() == 1u) ? elems_[0u].get(name) : nullptr;
    }
    [[nodiscard]] const Value *tryFieldIgnoreCase(keel::StringRef name) const noexcept;

private:
    const HeapObject *                                 heap_ = nullptr;
    keel::ArrayRef<keel::HashMap<keel::String, Value>> elems_;
    bool                                               valid_ = false;
};

class MutStructView
{
public:
    explicit MutStructView(Value &v);

    [[nodiscard]] bool valid() const noexcept { return heap_ != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] keel::usize count() const noexcept { return elems_.size(); }
    [[nodiscard]] keel::MutArrayRef<keel::HashMap<keel::String, Value>> elems() noexcept { return elems_; }

    [[nodiscard]] keel::HashMap<keel::String, Value> &elem(keel::usize i);
    [[nodiscard]] keel::HashMap<keel::String, Value> &scalarFields();
    [[nodiscard]] Value &field(keel::StringRef name);
    void setField(keel::usize linearIdx, keel::StringRef name, const Value &v);
    void setFieldAll(keel::StringRef name, const Value &v);
    void removeField(keel::StringRef name);
    void mergeFields(const Value &src, bool skipEmpty = false);
    void mergeFields(const Value &src, keel::ArrayRef<const char *const> allowedNames,
                     bool skipEmpty = false);

private:
    HeapObject *                                          heap_ = nullptr;
    keel::MutArrayRef<keel::HashMap<keel::String, Value>> elems_;
};

// ============================================================
// numkit::structs — free-function operations over STRUCT
// ============================================================
namespace structs {

[[nodiscard]] Value create(keel::Allocator *alloc = nullptr);
[[nodiscard]] Value createArray(keel::usize rows, keel::usize cols,
                                keel::Allocator *alloc = nullptr);
[[nodiscard]] Value createWithFields(keel::ArrayRef<const char *const> names, const Value &fill,
                                     keel::Allocator *alloc = nullptr);

[[nodiscard]] const Value &field(const Value &v, keel::StringRef name);
[[nodiscard]] Value &fieldMut(Value &v, keel::StringRef name);
[[nodiscard]] bool hasField(const Value &v, keel::StringRef name);
[[nodiscard]] const Value *tryField(const Value &v, keel::StringRef name) noexcept;
[[nodiscard]] const Value *tryFieldIgnoreCase(const Value &v, keel::StringRef name) noexcept;
[[nodiscard]] const keel::HashMap<keel::String, Value> &fields(const Value &v);
[[nodiscard]] keel::HashMap<keel::String, Value> &fieldsMut(Value &v);

void setField(Value &v, keel::usize linearIdx, keel::StringRef name, const Value &val);
void setFieldAll(Value &v, keel::StringRef name, const Value &val);
void removeField(Value &v, keel::StringRef name);
[[nodiscard]] keel::Array<keel::String> fieldNamesInOrder(const Value &v,
                                                          keel::Allocator *alloc = nullptr);
void mergeFields(Value &dst, const Value &src, bool skipEmpty = false);
void mergeFields(Value &dst, const Value &src, keel::ArrayRef<const char *const> allowedNames,
                 bool skipEmpty = false);

[[nodiscard]] bool isArray(const Value &v);
[[nodiscard]] const keel::HashMap<keel::String, Value> &arrayElem(const Value &v, keel::usize i);
[[nodiscard]] keel::HashMap<keel::String, Value> &arrayElemMut(Value &v, keel::usize i);
void growArrayTo(Value &v, keel::usize idx, keel::Allocator *alloc = nullptr);
keel::usize growArrayND(Value &v, const keel::usize *coords, keel::i32 nd,
                        keel::Allocator *alloc = nullptr);

} // namespace structs

} // namespace numkit
