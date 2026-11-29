// include/numkit/value/error.hpp
//
// numkit::Error — the runtime error type carrying an optional source
// location (line/col/function/context) and a diagnostic identifier.
#pragma once

#include <keel/atomic.h>
#include <keel/exception.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/string.h>

namespace numkit {

class Error : public keel::Exception
{
public:
    explicit Error(keel::StringRef msg,
                   keel::i32 line = 0,
                   keel::i32 col = 0,
                   keel::StringRef funcName = "",
                   keel::StringRef context = "",
                   keel::StringRef identifier = "",
                   keel::ErrorCode code = keel::ErrorCode::Unknown)
        : keel::Exception(keel::Error{code, 0})
        , msg_(msg)
        , line_(line)
        , col_(col)
        , funcName_(funcName)
        , context_(context)
        , identifier_(identifier)
    {}

    Error(const Error &other)
        : keel::Exception(other)
        , msg_(other.msg_.clone())
        , line_(other.line_)
        , col_(other.col_)
        , funcName_(other.funcName_.clone())
        , context_(other.context_.clone())
        , identifier_(other.identifier_.clone())
    {}

    Error &operator=(const Error &other)
    {
        if (this != &other) {
            keel::Exception::operator=(other);
            msg_ = other.msg_.clone();
            line_ = other.line_;
            col_ = other.col_;
            funcName_ = other.funcName_.clone();
            context_ = other.context_.clone();
            identifier_ = other.identifier_.clone();
        }
        return *this;
    }

    Error(Error &&other) noexcept = default;
    Error &operator=(Error &&other) noexcept = default;
    ~Error() noexcept override = default;

    template <typename... Args>
    [[nodiscard]] static Error format(keel::StringRef fmt, const Args &...args)
    {
        return Error(keel::format(fmt, args...));
    }

    [[nodiscard]] const char *what() const noexcept override { return msg_.c_str(); }
    [[nodiscard]] keel::StringRef message() const noexcept { return msg_.as_ref(); }

    keel::i32 line() const noexcept { return line_; }
    keel::i32 col() const noexcept { return col_; }
    const keel::SmallString<64> &funcName() const noexcept { return funcName_; }
    const keel::SmallString<64> &context() const noexcept { return context_; }
    const keel::SmallString<64> &identifier() const noexcept { return identifier_; }

    void attachIfMissing(keel::i32 line,
                         keel::i32 col,
                         keel::StringRef funcName = "",
                         keel::StringRef context = "")
    {
        if (line_ == 0)
            line_ = line;
        if (col_ == 0)
            col_ = col;
        if (funcName_.empty() && !funcName.empty())
            funcName_.assign(funcName);
        if (context_.empty() && !context.empty())
            context_.assign(context);
    }

    keel::String formattedWhat(keel::Allocator *alloc = nullptr) const
    {
        if (line_ <= 0)
            return keel::String(what(), alloc);
        keel::String result = keel::format_alloc(alloc, "Error at line {}", line_);
        if (col_ > 0)
            keel::format_into(result, ", column {}", col_);
        if (!funcName_.empty())
            keel::format_into(result, " in '{}'", funcName_);
        result.append(":\n  ");
        result.append(what());
        if (!context_.empty())
            keel::format_into(result, " ({})", context_);
        return result;
    }

private:
    keel::SmallString<256> msg_;
    keel::i32 line_;
    keel::i32 col_;
    keel::SmallString<64> funcName_;
    keel::SmallString<64> context_;
    keel::SmallString<64> identifier_;
};

// Zero-heap-allocation out-of-memory error helper (all SmallString fields stay inline).
[[noreturn]] inline void throwOutOfMemory(keel::usize requestedBytes = 0)
{
    if (requestedBytes > 0) {
        auto msg = keel::format_fixed<128>(
            "Out of memory (requested {} bytes).", requestedBytes);
        throw Error(msg.as_ref(), 0, 0, "", "", "numkit:OutOfMemory",
                    keel::ErrorCode::Overflow);
    }
    throw Error("Out of memory.", 0, 0, "", "", "numkit:OutOfMemory",
                keel::ErrorCode::Overflow);
}

// Install process-wide keel OOM handler once so container growth failures throw
// allocation-free numkit::Error("numkit:OutOfMemory") instead of aborting.
inline void installOomHandler() noexcept
{
    static keel::Atomic<bool> sInstalled{false};
    if (!sInstalled.exchange(true, keel::MemoryOrder::AcqRel)) {
        keel::set_oom_handler(
            +[](keel::usize size, keel::usize, void *) { throwOutOfMemory(size); },
            nullptr);
    }
}

} // namespace numkit
