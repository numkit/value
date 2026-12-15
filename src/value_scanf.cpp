// src/value_scanf.cpp
//
// Pure L0 scanf-cycle formatting parser and read-size parser (zero <cstdlib>).

#include <numkit/value/text_format.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/static_array.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {

SizeSpec parseReadSize(const Value &sz, const char *fn)
{
    if (sz.isScalar()) {
        const keel::f64 s = sz.toScalar();
        if (keel::is_inf(s))
            return SizeSpec{SizeSpec::Kind::Flat, keel::Limits<keel::usize>::kMax, 0u, 0u};
        if (s < 0.0 || !keel::is_finite(s))
            throw Error(keel::format("{}: size must be Inf or a non-negative integer", fn));
        return SizeSpec{SizeSpec::Kind::Flat, keel::as<keel::usize>(s), 0u, 0u};
    }
    if (sz.numel() == 2u) {
        keel::ArenaTemp scratch = keel::get_scratch();
        const keel::ArrayRef<keel::f64> sv = coerce::viewDouble(sz, scratch);
        const keel::f64 r = sv[0];
        const keel::f64 c = sv[1];
        if (r < 0.0 || !keel::is_finite(r) || keel::is_inf(r))
            throw Error(keel::format("{}: rows in [m n] must be finite non-negative", fn));
        const keel::usize rows = keel::as<keel::usize>(r);
        keel::usize cols = 0u;
        keel::usize limit = 0u;
        if (keel::is_inf(c)) {
            cols = keel::Limits<keel::usize>::kMax;
            limit = keel::Limits<keel::usize>::kMax;
        } else {
            if (c < 0.0 || !keel::is_finite(c))
                throw Error(keel::format("{}: cols in [m n] must be finite non-negative or Inf", fn));
            cols = keel::as<keel::usize>(c);
            limit = rows * cols;
        }
        return SizeSpec{SizeSpec::Kind::Matrix, limit, rows, cols};
    }
    throw Error(keel::format("{}: size must be scalar, Inf, or a 2-element vector", fn));
}

namespace {

constexpr bool isAsciiDigit(char c) noexcept { return c >= '0' && c <= '9'; }

constexpr bool isAsciiSpace(char c) noexcept
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool isDigitInBase(char c, keel::i32 base) noexcept
{
    keel::i32 d = -1;
    if (c >= '0' && c <= '9') d = c - '0';
    else if (c >= 'a' && c <= 'z') d = 10 + (c - 'a');
    else if (c >= 'A' && c <= 'Z') d = 10 + (c - 'A');
    return d >= 0 && d < base;
}

bool parseIntPrefix(keel::StringRef input, keel::usize pos, keel::i32 base,
                    bool isSigned, keel::f64 &outVal, keel::usize &outEnd) noexcept
{
    const keel::usize n = input.size();
    keel::usize p = pos;
    bool neg = false;
    if (p < n && (input[p] == '+' || input[p] == '-')) {
        neg = (input[p] == '-');
        ++p;
    }

    if (base == 16 && p + 2u <= n && input[p] == '0' && (input[p + 1u] == 'x' || input[p + 1u] == 'X')
        && (p + 2u < n && isDigitInBase(input[p + 2u], 16))) {
        p += 2u;
    }

    const keel::usize digStart = p;
    while (p < n && isDigitInBase(input[p], base))
        ++p;
    if (p == digStart)
        return false;

    const keel::StringRef digits = input.substr(digStart, p - digStart);
    if (isSigned) {
        // Reconstruct signed slice or parse unsigned magnitude and apply sign.
        keel::SmallString<128> tok;
        if (neg) tok.push_back('-');
        tok.append(digits);
        auto res = keel::parse_i64(tok.as_ref(), base);
        if (res.is_ok()) {
            outVal = keel::as<keel::f64>(res.value());
        } else if (res.error().code == keel::ErrorCode::Overflow) {
            outVal = keel::as<keel::f64>(neg ? keel::Limits<keel::i64>::kMin : keel::Limits<keel::i64>::kMax);
        } else {
            return false;
        }
    } else {
        auto res = keel::parse_u64(digits, base);
        keel::u64 uv = 0ULL;
        if (res.is_ok()) {
            uv = res.value();
        } else if (res.error().code == keel::ErrorCode::Overflow) {
            uv = keel::Limits<keel::u64>::kMax;
        } else {
            return false;
        }
        if (neg) uv = 0ULL - uv;
        outVal = keel::as<keel::f64>(uv);
    }
    outEnd = p;
    return true;
}

bool parseFloatPrefix(keel::StringRef input, keel::usize pos,
                      keel::f64 &outVal, keel::usize &outEnd) noexcept
{
    const keel::usize n = input.size();
    keel::usize p = pos;
    bool neg = false;
    if (p < n && (input[p] == '+' || input[p] == '-')) {
        neg = (input[p] == '-');
        ++p;
    }
    if (p >= n) return false;

    const keel::StringRef rem = input.substr(p);
    if (rem.size() >= 8u && rem.substr(0u, 8u).equals_ignore_ascii_case("infinity")) {
        outVal = neg ? -keel::kInf : keel::kInf;
        outEnd = p + 8u;
        return true;
    }
    if (rem.size() >= 3u && rem.substr(0u, 3u).equals_ignore_ascii_case("inf")) {
        outVal = neg ? -keel::kInf : keel::kInf;
        outEnd = p + 3u;
        return true;
    }
    if (rem.size() >= 3u && rem.substr(0u, 3u).equals_ignore_ascii_case("nan")) {
        outVal = keel::kNaN;
        outEnd = p + 3u;
        return true;
    }

    bool anyDigits = false;
    while (p < n && isAsciiDigit(input[p])) {
        anyDigits = true;
        ++p;
    }
    if (p < n && input[p] == '.') {
        ++p;
        while (p < n && isAsciiDigit(input[p])) {
            anyDigits = true;
            ++p;
        }
    }
    if (!anyDigits) return false;

    if (p < n && (input[p] == 'e' || input[p] == 'E')) {
        keel::usize ep = p + 1u;
        if (ep < n && (input[ep] == '+' || input[ep] == '-')) ++ep;
        if (ep < n && isAsciiDigit(input[ep])) {
            while (ep < n && isAsciiDigit(input[ep])) ++ep;
            p = ep;
        }
    }

    auto res = keel::parse_f64(input.substr(pos, p - pos));
    if (res.is_ok()) {
        outVal = res.value();
    } else if (res.error().code == keel::ErrorCode::Overflow) {
        outVal = neg ? -keel::kInf : keel::kInf;
    } else {
        return false;
    }
    outEnd = p;
    return true;
}

bool formatHasNumeric(keel::StringRef fmt)
{
    for (keel::usize i = 0u; i < fmt.size(); ++i) {
        if (fmt[i] != '%') continue;
        ++i;
        if (i < fmt.size() && fmt[i] == '*') ++i;
        while (i < fmt.size() && isAsciiDigit(fmt[i])) ++i;
        if (i >= fmt.size()) break;
        const char spec = fmt[i];
        if (spec == 'd' || spec == 'i' || spec == 'u'
            || spec == 'f' || spec == 'e' || spec == 'g'
            || spec == 'E' || spec == 'G'
            || spec == 'x' || spec == 'X' || spec == 'o')
            return true;
    }
    return false;
}

ScanfOut scanfCycle(keel::StringRef input, keel::StringRef fmt, keel::usize limit,
                    keel::Array<keel::f64> &out)
{
    keel::usize inPos = 0u;
    keel::usize count = 0u;
    bool mismatch = false;

    while (count < limit && inPos < input.size()) {
        const keel::usize beforeIn = inPos;
        const keel::usize beforeCount = count;
        keel::usize fmtPos = 0u;
        bool ok = true;

        while (fmtPos < fmt.size() && ok) {
            const char fc = fmt[fmtPos];
            if (isAsciiSpace(fc)) {
                while (inPos < input.size() && isAsciiSpace(input[inPos]))
                    ++inPos;
                ++fmtPos;
                continue;
            }
            if (fc != '%') {
                if (inPos >= input.size() || input[inPos] != fc) { ok = false; break; }
                ++inPos;
                ++fmtPos;
                continue;
            }
            ++fmtPos;
            if (fmtPos >= fmt.size()) { ok = false; break; }

            bool suppress = false;
            if (fmt[fmtPos] == '*') { suppress = true; ++fmtPos; }
            keel::i32 width = -1;
            while (fmtPos < fmt.size() && isAsciiDigit(fmt[fmtPos])) {
                if (width < 0) width = 0;
                width = width * 10 + (fmt[fmtPos] - '0');
                ++fmtPos;
            }
            if (fmtPos >= fmt.size()) { ok = false; break; }

            if (fmt[fmtPos] == '[') {
                ++fmtPos;
                bool negate = false;
                if (fmtPos < fmt.size() && fmt[fmtPos] == '^') {
                    negate = true;
                    ++fmtPos;
                }
                keel::StaticArray<bool, 256> member{};
                bool first = true;
                while (fmtPos < fmt.size() && (first || fmt[fmtPos] != ']')) {
                    first = false;
                    const char c = fmt[fmtPos];
                    if (fmtPos + 2u < fmt.size() && fmt[fmtPos + 1u] == '-'
                        && fmt[fmtPos + 2u] != ']') {
                        keel::u32 lo = keel::as<keel::u8>(c);
                        keel::u32 hi = keel::as<keel::u8>(fmt[fmtPos + 2u]);
                        if (lo > hi) keel::swap(lo, hi);
                        for (keel::u32 ch = lo; ch <= hi; ++ch)
                            member[ch] = true;
                        fmtPos += 3u;
                    } else {
                        member[keel::as<keel::u8>(c)] = true;
                        ++fmtPos;
                    }
                }
                if (fmtPos >= fmt.size()) { ok = false; break; }
                ++fmtPos;

                if (inPos >= input.size()) { ok = false; break; }
                const keel::usize tokenStart = inPos;
                const keel::usize maxEnd = (width < 0)
                                           ? input.size()
                                           : keel::min(inPos + keel::as<keel::usize>(width), input.size());
                while (inPos < maxEnd) {
                    const bool m = member[keel::as<keel::u8>(input[inPos])];
                    if (negate ? m : !m) break;
                    ++inPos;
                }
                if (inPos == tokenStart) { ok = false; break; }
                if (!suppress) {
                    for (keel::usize p = tokenStart; p < inPos && count < limit; ++p) {
                        out.push_back(keel::as<keel::f64>(keel::as<keel::u8>(input[p])));
                        ++count;
                    }
                }
                continue;
            }

            const char spec = fmt[fmtPos++];
            if (spec != 'c') {
                while (inPos < input.size() && isAsciiSpace(input[inPos]))
                    ++inPos;
            }
            if (inPos >= input.size()) { ok = false; break; }

            if (spec == 's') {
                const keel::usize tokenStart = inPos;
                const keel::usize maxEnd = (width < 0)
                                           ? input.size()
                                           : keel::min(inPos + keel::as<keel::usize>(width), input.size());
                while (inPos < maxEnd && !isAsciiSpace(input[inPos]))
                    ++inPos;
                if (inPos == tokenStart) { ok = false; break; }
                if (!suppress) {
                    for (keel::usize p = tokenStart; p < inPos && count < limit; ++p) {
                        out.push_back(keel::as<keel::f64>(keel::as<keel::u8>(input[p])));
                        ++count;
                    }
                }
                continue;
            }

            if (spec == 'c') {
                const keel::usize n = (width < 0) ? 1u : keel::as<keel::usize>(width);
                if (inPos + n > input.size()) { ok = false; break; }
                if (!suppress) {
                    for (keel::usize p = 0u; p < n && count < limit; ++p) {
                        out.push_back(keel::as<keel::f64>(keel::as<keel::u8>(input[inPos + p])));
                        ++count;
                    }
                }
                inPos += n;
                continue;
            }

            keel::f64 v = 0.0;
            keel::usize endPos = inPos;
            switch (spec) {
            case 'd': case 'i':
                ok = parseIntPrefix(input, inPos, 10, true, v, endPos);
                break;
            case 'u':
                ok = parseIntPrefix(input, inPos, 10, false, v, endPos);
                break;
            case 'f': case 'e': case 'g': case 'E': case 'G':
                ok = parseFloatPrefix(input, inPos, v, endPos);
                break;
            case 'x': case 'X':
                ok = parseIntPrefix(input, inPos, 16, false, v, endPos);
                break;
            case 'o':
                ok = parseIntPrefix(input, inPos, 8, false, v, endPos);
                break;
            default:
                throw Error(keel::format("scanf: unsupported conversion '%{}'", spec));
            }
            if (!ok) break;

            inPos = endPos;
            if (!suppress) {
                out.push_back(v);
                if (++count >= limit) break;
            }
        }

        if (!ok) {
            if (inPos < input.size())
                mismatch = true;
            else if (count == beforeCount)
                inPos = beforeIn;
            break;
        }
        if (count == beforeCount) {
            inPos = beforeIn;
            break;
        }
    }
    return ScanfOut{count, inPos, mismatch};
}

Value makeColumn(const keel::f64 *vals, keel::usize n, keel::Allocator *mr)
{
    if (n == 0u)
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    auto M = Value::matrix(n, 1u, ValueType::DOUBLE, mr);
    keel::copy_n(vals, n, M.dataMut<keel::f64>());
    return M;
}

Value makeCharRow(const keel::f64 *vals, keel::usize n, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String s(scratch.allocator());
    s.reserve(n);
    for (keel::usize i = 0u; i < n; ++i)
        s.push_back(keel::as<char>(keel::as<keel::i32>(vals[i])));
    return Value::fromString(s, mr);
}

Value makeCharMatrix(const keel::f64 *vals, keel::usize n, SizeSpec sz, keel::Allocator *mr)
{
    const keel::usize colsOut = (sz.cols == keel::Limits<keel::usize>::kMax)
                                ? (sz.rows == 0u ? 0u : (n + sz.rows - 1u) / sz.rows)
                                : sz.cols;
    if (sz.rows == 0u || colsOut == 0u)
        return Value::matrix(sz.rows, colsOut, ValueType::CHAR, mr);
    Value M = Value::matrix(sz.rows, colsOut, ValueType::CHAR, mr);
    char *data = M.dataMut<char>();
    for (keel::usize i = 0u; i < n; ++i)
        data[i] = keel::as<char>(keel::as<keel::i32>(vals[i]));
    return M;
}

Value shapeScanfOutput(const keel::f64 *vals, keel::usize n, bool hasNumericConv, keel::Allocator *mr)
{
    if (hasNumericConv)
        return makeColumn(vals, n, mr);
    return makeCharRow(vals, n, mr);
}

Value shapeFreadOutput(const keel::f64 *values, keel::usize n, SizeSpec sz, keel::Allocator *mr)
{
    if (!sz.matrix()) {
        if (n == 0u)
            return Value::Empty;
        return fromCol(keel::ArrayRef<keel::f64>(values, n), mr);
    }
    const keel::usize colsOut = (sz.cols == keel::Limits<keel::usize>::kMax)
                                ? (sz.rows == 0u ? 0u : (n + sz.rows - 1u) / sz.rows)
                                : sz.cols;
    if (sz.rows == 0u || colsOut == 0u)
        return Value::matrixUninit(sz.rows, colsOut, ValueType::DOUBLE, mr);
    Value M = (n == sz.rows * colsOut)
              ? Value::matrixUninit(sz.rows, colsOut, ValueType::DOUBLE, mr)
              : Value::matrix(sz.rows, colsOut, ValueType::DOUBLE, mr);
    keel::copy_n(values, n, M.dataMut<keel::f64>());
    return M;
}

} // namespace

void scanfEmit(keel::StringRef input, keel::StringRef fmt,
               const SizeSpec &sz,
               keel::MutArrayRef<Value> outs, ScanfOut &r,
               keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> values(scratch.allocator());
    r = scanfCycle(input, fmt, sz.limit, values);
    const bool hasNum = formatHasNumeric(fmt);
    if (sz.matrix() && hasNum)
        outs[0] = shapeFreadOutput(values.data(), values.size(), sz, mr);
    else if (sz.matrix())
        outs[0] = makeCharMatrix(values.data(), values.size(), sz, mr);
    else
        outs[0] = shapeScanfOutput(values.data(), values.size(), hasNum, mr);
    if (outs.size() > 1u)
        outs[1] = Value::scalar(keel::as<keel::f64>(r.count), mr);
}

void sscanf(keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 1u, 3u, "sscanf");
    if (args.size() < 2u || !args[0].isText() || !args[1].isText())
        throw Error("sscanf: requires (str, format [, size])");

    SizeSpec sz{SizeSpec::Kind::Flat, keel::Limits<keel::usize>::kMax, 0u, 0u};
    if (args.size() >= 3u)
        sz = parseReadSize(args[2], "sscanf");

    const keel::String fmt = args[1].toString();
    ScanfOut r{0u, 0u, false};
    scanfEmit(args[0].toString(), fmt, sz, outs, r, mr);

    if (outs.size() > 2u) {
        outs[2] = r.mismatch
            ? Value::fromString("Matching failure in format.", mr)
            : Value::matrix(0u, 0u, ValueType::CHAR, mr);
    }
    if (outs.size() > 3u)
        outs[3] = Value::scalar(keel::as<keel::f64>(r.bytesConsumed + 1u), mr);
}

} // namespace numkit
