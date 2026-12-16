// include/numkit/value/text_format.hpp
//
// Pure L0 text formatting and scanning over numkit::Value (zero STL / vmath).
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/value.hpp>

namespace numkit {

/// MATLAB numeric display format style (`format short`, `format long`, ...).
enum class NumericDisplayStyle : keel::u8 {
    Short = 0,
    Long,
    ShortE,
    LongE,
    ShortG,
    LongG,
    Hex,
    Bank,
    Plus,
    Rat
};

/// MATLAB display line spacing (`format loose` / `format compact`).
enum class DisplayLineSpacing : keel::u8 {
    Loose = 0,
    Compact
};

/// Display formatting options passed to `formatDisplay`.
struct DisplayFormat {
    NumericDisplayStyle style = NumericDisplayStyle::Short;
    DisplayLineSpacing spacing = DisplayLineSpacing::Loose;
};

/// Compact diagnostic description of `v` (`<type> [shape] = ...`).
[[nodiscard]] keel::String debugString(const Value &v, keel::Allocator *mr = nullptr);

/// Render `v` in MATLAB `disp` / assignment format with the given `DisplayFormat`.
[[nodiscard]] keel::String formatDisplay(const Value &v,
                                         keel::StringRef name,
                                         DisplayFormat fmt,
                                         keel::Allocator *mr = nullptr);

/// Render `v` using default display formatting (`NumericDisplayStyle::Short`, `Loose`).
[[nodiscard]] keel::String formatDisplay(const Value &v,
                                         keel::StringRef name,
                                         keel::Allocator *mr = nullptr);

// ── Formatted output (sprintf / disp) ───────────────────────────────────────

/// Format a single pass of a C-style format specification over `args` starting at `argStart`.
[[nodiscard]] keel::String formatOnce(keel::StringRef fmt,
                                      keel::ArrayRef<Value> args,
                                      keel::usize argStart = 0u,
                                      bool literalWhenShort = false);

/// Count conversion specifiers (including dynamic '*' width/precision slots) in `fmt`.
[[nodiscard]] keel::usize countFormatSpecs(keel::StringRef fmt);

/// Format cyclic repetition of `fmt` across `args` starting at `argStart`.
[[nodiscard]] keel::String formatCyclic(keel::StringRef fmt,
                                        keel::ArrayRef<Value> args,
                                        keel::usize argStart = 0u,
                                        keel::Allocator *mr = nullptr);

/// Format `args` with `fmt` into a character vector (`sprintf(fmt, ...)`).
[[nodiscard]] Value sprintfValue(const Value &fmt,
                                 keel::ArrayRef<Value> args,
                                 keel::Allocator *mr = nullptr);

/// Variable-arity entry point for `sprintf(...)`.
[[nodiscard]] Value sprintfCall(keel::ArrayRef<Value> opts,
                                keel::Allocator *mr = nullptr);

/// Multi-output entry point `[str, errmsg] = sprintf(fmt, ...)`.
void sprintfCallMulti(keel::ArrayRef<Value> opts,
                      keel::MutArrayRef<Value> outs,
                      keel::Allocator *mr = nullptr);

/// Render a Value for terminal display (`disp`).
[[nodiscard]] keel::String dispFormat(const Value &a);

// ── Formatted input (sscanf / fscanf / fread size spec) ─────────────────────

/// Target size specification parsed from scalar, Inf, or `[m n]` read-size arguments.
struct SizeSpec {
    enum class Kind : keel::u8 { Flat, Matrix };
    Kind kind = Kind::Flat;
    keel::usize limit = 0u;
    keel::usize rows = 0u;
    keel::usize cols = 0u;

    [[nodiscard]] bool matrix() const noexcept { return kind == Kind::Matrix; }
};

/// Parse a read-size specification (`n`, `Inf`, `[m n]`, or `[m Inf]`).
[[nodiscard]] SizeSpec parseReadSize(const Value &sz, keel::StringRef fn);

/// Summary of a cyclic scanf parse pass.
struct ScanfOut {
    keel::usize count = 0u;
    keel::usize bytesConsumed = 0u;
    bool mismatch = false;
};

/// Parse `input` per `fmt` cyclically up to `sz`, writing shaped output(s) into `outs`.
void scanfEmit(keel::StringRef input,
               keel::StringRef fmt,
               const SizeSpec &sz,
               keel::MutArrayRef<Value> outs,
               ScanfOut &r,
               keel::Allocator *mr = nullptr);

/// Parse formatted text from a string Value (`sscanf(str, format [, size])`).
void sscanf(keel::ArrayRef<Value> args,
            keel::MutArrayRef<Value> outs,
            keel::Allocator *mr = nullptr);

} // namespace numkit
