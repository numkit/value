// src/value_printf.cpp
//
// Pure L0 C-style cyclic printf formatting and terminal dispFormat over numkit::Value.

#include <numkit/value/text_format.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>

namespace numkit {

namespace {

constexpr bool isAsciiDigit(char c) noexcept { return c >= '0' && c <= '9'; }

inline void appendRepeat(keel::String &out, keel::usize count, char ch)
{
    for (keel::usize i = 0u; i < count; ++i)
        out.push_back(ch);
}

struct ParsedSpec {
    bool leftAlign = false;
    bool plus = false;
    bool space = false;
    bool zeroPad = false;
    bool alt = false;
    keel::usize width = 0u;
    keel::i32 precision = -1;
    char conv = '\0';
};

ParsedSpec parsePrintfSpec(keel::StringRef spec) noexcept
{
    ParsedSpec ps{};
    if (spec.empty()) return ps;
    ps.conv = spec[spec.size() - 1u];

    keel::usize k = 1u; // skip '%'
    const keel::usize limit = spec.size() - 1u;
    for (; k < limit; ++k) {
        const char c = spec[k];
        if (c == '-') ps.leftAlign = true;
        else if (c == '+') ps.plus = true;
        else if (c == ' ') ps.space = true;
        else if (c == '0') ps.zeroPad = true;
        else if (c == '#') ps.alt = true;
        else break;
    }
    for (; k < limit && isAsciiDigit(spec[k]); ++k)
        ps.width = ps.width * 10u + keel::as<keel::usize>(spec[k] - '0');
    if (k < limit && spec[k] == '.') {
        ++k;
        ps.precision = 0;
        if (k < limit && spec[k] == '-') {
            // Negative dynamic precision from '*' is treated as omitted.
            ++k;
            while (k < limit && isAsciiDigit(spec[k])) ++k;
            ps.precision = -1;
        } else {
            for (; k < limit && isAsciiDigit(spec[k]); ++k)
                ps.precision = ps.precision * 10 + keel::as<keel::i32>(spec[k] - '0');
        }
    }
    return ps;
}

void emitPaddedValue(keel::String &out,
                     keel::StringRef prefix,
                     keel::StringRef body,
                     keel::usize extraPrecZeros,
                     const ParsedSpec &ps,
                     bool allowZeroPad)
{
    const keel::usize totalLen = prefix.size() + extraPrecZeros + body.size();
    const keel::usize pad = (ps.width > totalLen) ? (ps.width - totalLen) : 0u;

    if (ps.leftAlign) {
        out.append(prefix);
        appendRepeat(out, extraPrecZeros, '0');
        out.append(body);
        appendRepeat(out, pad, ' ');
    } else if (allowZeroPad && ps.zeroPad) {
        out.append(prefix);
        appendRepeat(out, pad + extraPrecZeros, '0');
        out.append(body);
    } else {
        appendRepeat(out, pad, ' ');
        out.append(prefix);
        appendRepeat(out, extraPrecZeros, '0');
        out.append(body);
    }
}

void applyStringSpec(keel::StringRef spec, keel::StringRef sv, keel::String &out)
{
    const ParsedSpec ps = parsePrintfSpec(spec);
    if (ps.precision >= 0 && keel::as<keel::usize>(ps.precision) < sv.size())
        sv = sv.substr(0u, keel::as<keel::usize>(ps.precision));
    if (ps.width > sv.size()) {
        const keel::usize pad = ps.width - sv.size();
        if (!ps.leftAlign) appendRepeat(out, pad, ' ');
        out.append(sv);
        if (ps.leftAlign) appendRepeat(out, pad, ' ');
    } else {
        out.append(sv);
    }
}

void formatNonFinite(keel::StringRef spec, keel::f64 v, keel::String &out)
{
    keel::StringRef word = keel::is_nan(v) ? "NaN" : (v < 0.0 ? "-Inf" : "Inf");
    const ParsedSpec ps = parsePrintfSpec(spec);
    if (word == "Inf") {
        if (ps.plus) word = "+Inf";
        else if (ps.space) word = " Inf";
    }
    if (ps.width > word.size()) {
        const keel::usize pad = ps.width - word.size();
        if (!ps.leftAlign) appendRepeat(out, pad, ' ');
        out.append(word);
        if (ps.leftAlign) appendRepeat(out, pad, ' ');
    } else {
        out.append(word);
    }
}

void formatFiniteFloat(const ParsedSpec &ps, char conv, keel::f64 v, keel::String &out)
{
    const bool neg = keel::signbit(v);
    const keel::f64 absV = neg ? -v : v;

    char rawBuf[128];
    keel::usize rawLen = 0u;
    const keel::i32 prec = ps.precision;
    if (conv == 'f' || conv == 'F') {
        rawLen = keel::format_f64_fixed(absV, prec >= 0 ? prec : 6, rawBuf, sizeof(rawBuf));
    } else if (conv == 'e' || conv == 'E') {
        rawLen = keel::format_f64_scientific(absV, prec >= 0 ? prec : 6, conv == 'E', rawBuf, sizeof(rawBuf));
    } else {
        rawLen = keel::format_f64_general(absV, prec >= 0 ? prec : 6, conv == 'G', rawBuf, sizeof(rawBuf));
    }

    keel::String body(keel::StringRef(rawBuf, rawLen));
    if (ps.alt) {
        bool hasDot = false;
        keel::usize expPos = body.size();
        for (keel::usize i = 0u; i < body.size(); ++i) {
            if (body[i] == '.') hasDot = true;
            if (body[i] == 'e' || body[i] == 'E') {
                expPos = i;
                break;
            }
        }
        if (!hasDot) {
            keel::String patched;
            patched.append(body.as_ref().substr(0u, expPos));
            patched.push_back('.');
            patched.append(body.as_ref().substr(expPos));
            body = keel::move(patched);
        }
    }

    keel::StringRef signPrefix = "";
    if (neg) signPrefix = "-";
    else if (ps.plus) signPrefix = "+";
    else if (ps.space) signPrefix = " ";

    emitPaddedValue(out, signPrefix, body.as_ref(), 0u, ps, true);
}

void formatIntegerConv(keel::StringRef spec, char type, keel::f64 v, keel::String &out)
{
    if (!keel::is_finite(v)) {
        formatNonFinite(spec, v, out);
        return;
    }

    const ParsedSpec ps = parsePrintfSpec(spec);
    const bool whole = (v == keel::trunc(v)) && keel::abs(v) < 9.2e18;
    if (!whole) {
        formatFiniteFloat(ps, 'e', v, out);
        return;
    }

    char digBuf[96];
    keel::usize digLen = 0u;
    keel::StringRef prefix = "";
    bool zeroVal = false;

    if (type == 'd' || type == 'i') {
        const keel::i64 iv = keel::as<keel::i64>(v);
        zeroVal = (iv == 0);
        const bool neg = (iv < 0);
        const keel::u64 absU = neg
            ? ((iv == keel::Limits<keel::i64>::kMin)
                   ? (keel::as<keel::u64>(keel::Limits<keel::i64>::kMax) + 1ULL)
                   : keel::as<keel::u64>(-iv))
            : keel::as<keel::u64>(iv);
        if (neg) prefix = "-";
        else if (ps.plus) prefix = "+";
        else if (ps.space) prefix = " ";
        if (!(ps.precision == 0 && zeroVal))
            digLen = keel::format_u64(absU, 10, false, digBuf, sizeof(digBuf));
    } else {
        const keel::u64 uv = keel::as<keel::u64>(keel::as<keel::i64>(v));
        zeroVal = (uv == 0ULL);
        const keel::i32 base = (type == 'o') ? 8 : ((type == 'x' || type == 'X') ? 16 : 10);
        if (!(ps.precision == 0 && zeroVal))
            digLen = keel::format_u64(uv, base, type == 'X', digBuf, sizeof(digBuf));
        if (ps.alt) {
            if (type == 'x' && !zeroVal) prefix = "0x";
            else if (type == 'X' && !zeroVal) prefix = "0X";
            else if (type == 'o' && (digLen == 0u || digBuf[0] != '0')) prefix = "0";
        }
    }

    const keel::usize precZeros =
        (ps.precision > 0 && keel::as<keel::usize>(ps.precision) > digLen)
            ? (keel::as<keel::usize>(ps.precision) - digLen)
            : 0u;
    emitPaddedValue(out, prefix, keel::StringRef(digBuf, digLen), precZeros, ps, ps.precision < 0);
}

} // namespace

keel::String formatOnce(keel::StringRef fmt, keel::ArrayRef<Value> args, keel::usize argStart,
                        bool literalWhenShort)
{
    keel::String out;
    out.reserve(fmt.size());
    keel::usize ai = argStart;

    for (keel::usize i = 0u; i < fmt.size(); ++i) {
        if (fmt[i] == '\\' && i + 1u < fmt.size()) {
            const char next = fmt[i + 1u];
            if (next == 'n')  { out.push_back('\n'); ++i; continue; }
            if (next == 't')  { out.push_back('\t'); ++i; continue; }
            if (next == '\\') { out.push_back('\\'); ++i; continue; }
            if (next == '\'') { out.push_back('\''); ++i; continue; }
            out.push_back(fmt[i]);
            continue;
        }

        if (fmt[i] == '%') {
            if (i + 1u < fmt.size() && fmt[i + 1u] == '%') {
                out.push_back('%');
                ++i;
                continue;
            }

            const keel::usize start = i;
            ++i;

            while (i < fmt.size()
                   && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == '0' || fmt[i] == ' '
                       || fmt[i] == '#'))
                ++i;
            if (i < fmt.size() && fmt[i] == '*') {
                ++i;
            } else {
                while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9')
                    ++i;
            }
            if (i < fmt.size() && fmt[i] == '.') {
                ++i;
                if (i < fmt.size() && fmt[i] == '*') {
                    ++i;
                } else {
                    while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9')
                        ++i;
                }
            }
            while (i < fmt.size() && (fmt[i] == 'l' || fmt[i] == 'h'))
                ++i;

            if (i >= fmt.size())
                break;

            const char type = fmt[i];
            const keel::StringRef literalSpec = fmt.substr(start, i - start + 1u);

            keel::SmallString<64> spec;
            bool inWidth = true;
            for (keel::usize k = 0u; k < literalSpec.size(); ++k) {
                if (literalSpec[k] == '.') inWidth = false;
                if (literalSpec[k] == '*') {
                    const keel::i64 w = (ai < args.size())
                                        ? keel::as<keel::i64>(args[ai].toScalar())
                                        : 0;
                    if (ai < args.size()) ++ai;
                    if (inWidth && w < 0) {
                        spec.push_back('-');
                        spec.append(keel::format("{}", -w));
                    } else {
                        spec.append(keel::format("{}", w));
                    }
                } else {
                    spec.push_back(literalSpec[k]);
                }
            }

            if (type == 's') {
                if (ai < args.size() && args[ai].isText())
                    applyStringSpec(spec.as_ref(), args[ai].toString(), out);
                else if (literalWhenShort && ai >= args.size())
                    out.append(literalSpec);
                ++ai;
            } else if (type == 'c') {
                if (ai < args.size()) {
                    if (args[ai].isChar()) {
                        const auto s = args[ai].toString();
                        out.push_back(s.empty() ? ' ' : s[0]);
                    } else {
                        out.push_back(keel::as<char>(keel::as<keel::i32>(args[ai].toScalar())));
                    }
                } else if (literalWhenShort) {
                    out.append(literalSpec);
                }
                ++ai;
            } else if (type == 'd' || type == 'i' || type == 'u'
                       || type == 'x' || type == 'X' || type == 'o') {
                if (ai < args.size())
                    formatIntegerConv(spec.as_ref(), type, args[ai].toScalar(), out);
                else if (literalWhenShort)
                    out.append(literalSpec);
                ++ai;
            } else if (type == 'f' || type == 'F' || type == 'e' || type == 'E'
                       || type == 'g' || type == 'G') {
                if (ai < args.size()) {
                    const keel::f64 v = args[ai].toScalar();
                    if (!keel::is_finite(v)) {
                        formatNonFinite(spec.as_ref(), v, out);
                    } else {
                        const ParsedSpec ps = parsePrintfSpec(spec.as_ref());
                        formatFiniteFloat(ps, type, v, out);
                    }
                } else if (literalWhenShort) {
                    out.append(literalSpec);
                }
                ++ai;
            } else {
                out.append(spec.as_ref());
            }
            continue;
        }

        out.push_back(fmt[i]);
    }
    return out;
}

keel::usize countFormatSpecs(keel::StringRef fmt)
{
    keel::usize n = 0u;
    for (keel::usize i = 0u; i < fmt.size(); ++i) {
        if (fmt[i] != '%') continue;
        if (i + 1u < fmt.size() && fmt[i + 1u] == '%') { ++i; continue; }
        ++i;
        while (i < fmt.size()
               && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == '0' || fmt[i] == ' '
                   || fmt[i] == '#'))
            ++i;
        if (i < fmt.size() && fmt[i] == '*') { ++n; ++i; }
        else while (i < fmt.size() && isAsciiDigit(fmt[i])) ++i;
        if (i < fmt.size() && fmt[i] == '.') {
            ++i;
            if (i < fmt.size() && fmt[i] == '*') { ++n; ++i; }
            else while (i < fmt.size() && isAsciiDigit(fmt[i])) ++i;
        }
        while (i < fmt.size() && (fmt[i] == 'l' || fmt[i] == 'h'))
            ++i;
        if (i < fmt.size()) ++n;
    }
    return n;
}

keel::String formatCyclic(keel::StringRef fmt, keel::ArrayRef<Value> args,
                          keel::usize argStart, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> stream(scratch.allocator());
    stream.reserve(args.size() > argStart ? args.size() - argStart : 0u);
    for (keel::usize i = argStart; i < args.size(); ++i) {
        const Value &a = args[i];
        if (a.isString()) {
            const keel::usize n = a.numel();
            for (keel::usize j = 0u; j < n; ++j)
                stream.push_back(Value::stringScalar(a.stringElem(j), p));
            continue;
        }
        if (a.isChar() || a.isScalar()) {
            if (a.isComplex())
                stream.push_back(Value::scalar(a.toComplex().real(), p));
            else
                stream.push_back(a);
            continue;
        }
        const keel::usize n = a.numel();
        for (keel::usize j = 0u; j < n; ++j) {
            keel::f64 v = 0.0;
            if (a.type() == ValueType::DOUBLE) v = a.doubleData()[j];
            else if (a.isLogical()) v = a.logicalData()[j] ? 1.0 : 0.0;
            else if (a.type() == ValueType::COMPLEX) v = a.complexData()[j].real();
            else if (a.type() == ValueType::COMPLEX_SINGLE)
                v = keel::as<keel::f64>(a.complexSingleData()[j].real());
            else v = a.elemAsDouble(j);
            stream.push_back(Value::scalar(v, p));
        }
    }

    const keel::usize nSpecs = countFormatSpecs(fmt);
    if (nSpecs == 0u || stream.size() <= nSpecs)
        return formatOnce(fmt, keel::ArrayRef<Value>{stream.data(), stream.size()}, 0u);

    keel::String out;
    keel::usize pos = 0u;
    while (pos < stream.size()) {
        const keel::usize end = keel::min(pos + nSpecs, stream.size());
        out.append(formatOnce(fmt, keel::ArrayRef<Value>{stream.data() + pos, end - pos}, 0u));
        pos = end;
    }
    return out;
}

Value sprintfValue(const Value &fmt, keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (!fmt.isChar())
        return Value::fromString("", mr);
    const keel::String result = formatCyclic(fmt.toString(), args, 0u, mr);
    return Value::fromString(result, mr);
}

Value sprintfCall(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(opts.size(), 0u, 256u, "sprintf");
    if (opts.empty())
        return Value::fromString("", mr);
    return sprintfValue(opts[0], opts.slice(1u), mr);
}

keel::String dispFormat(const Value &a)
{
    keel::String out;
    auto appendDouble = [&](keel::f64 v) {
        char buf[64];
        out.append(keel::format_f64_general_to(v, 6, buf));
    };
    auto appendLL = [&](keel::i64 v) {
        char buf[32];
        out.append(keel::format_i64_to(v, buf));
    };
    auto appendUSize = [&](keel::usize v) {
        char buf[32];
        out.append(keel::format_u64_to(keel::as<keel::u64>(v), buf));
    };

    if (a.isChar()) {
        const auto &d = a.dims();
        if (d.rows() <= 1u) {
            out.append(a.toString());
        } else {
            for (keel::usize r = 0u; r < d.rows(); ++r) {
                if (r > 0u) out.push_back('\n');
                out.append(a.charRow(r));
            }
        }
    } else if (a.isEmpty()) {
        out.append("[]");
    } else if (a.type() == ValueType::DOUBLE) {
        if (a.isScalar()) {
            appendDouble(a.toScalar());
        } else {
            const auto &d = a.dims();
            if (d.rows() == 1u) {
                out.push_back('[');
                for (keel::usize c = 0u; c < d.cols(); ++c) {
                    if (c > 0u) out.push_back(' ');
                    const keel::f64 v = a(0u, c);
                    if (v == keel::floor(v) && keel::is_finite(v))
                        appendLL(keel::as<keel::i64>(v));
                    else
                        appendDouble(v);
                }
                out.push_back(']');
            } else if (d.cols() == 1u) {
                for (keel::usize r = 0u; r < d.rows(); ++r) {
                    if (r > 0u) out.push_back('\n');
                    const keel::f64 v = a(r, 0u);
                    out.append("   ");
                    if (v == keel::floor(v) && keel::is_finite(v))
                        appendLL(keel::as<keel::i64>(v));
                    else
                        appendDouble(v);
                }
            } else {
                const keel::usize R = d.rows(), C = d.cols();
                const keel::i32 nd = d.ndim();
                const keel::f64 *base0 = a.doubleData();
                forEachOuterPage(d, [&](keel::usize plin, const keel::usize *outerCoords) {
                    if (nd >= 3) {
                        out.append("(:,:");
                        for (keel::i32 i = 2; i < nd; ++i) {
                            out.push_back(',');
                            appendUSize(outerCoords[i - 2] + 1u);
                        }
                        out.append(") =\n");
                    }
                    const keel::f64 *page = base0 + plin * R * C;
                    for (keel::usize r = 0u; r < R; ++r) {
                        if (r > 0u) out.push_back('\n');
                        out.append("   ");
                        for (keel::usize c = 0u; c < C; ++c) {
                            const keel::f64 v = page[c * R + r];
                            out.push_back(' ');
                            if (v == keel::floor(v) && keel::is_finite(v))
                                appendLL(keel::as<keel::i64>(v));
                            else
                                appendDouble(v);
                        }
                    }
                });
            }
        }
    } else if (a.isLogical()) {
        if (a.isScalar()) {
            out.push_back(a.toBool() ? '1' : '0');
        } else {
            const auto &d = a.dims();
            const keel::u8 *ld = a.logicalData();
            for (keel::usize r = 0u; r < d.rows(); ++r) {
                if (r > 0u) out.push_back('\n');
                out.append("   ");
                for (keel::usize c = 0u; c < d.cols(); ++c) {
                    out.push_back(' ');
                    out.push_back(ld[d.sub2ind(r, c)] ? '1' : '0');
                }
            }
        }
    } else if (a.isStruct()) {
        for (auto entry : a.structFields()) {
            out.append("    ");
            out.append(entry.key);
            out.append(": ");
            out.append(entry.value.debugString());
            out.push_back('\n');
        }
    } else if (a.isCell()) {
        const auto &d = a.dims();
        out.push_back('{');
        appendUSize(d.rows());
        out.push_back('x');
        appendUSize(d.cols());
        out.append(" cell}");
    } else if (a.isComplex()) {
        if (a.isScalar()) {
            const auto c = a.toComplex();
            if (c.real() != 0.0 || c.imag() == 0.0)
                appendDouble(c.real());
            if (c.imag() != 0.0) {
                if (c.real() != 0.0 && c.imag() > 0.0)
                    out.push_back('+');
                appendDouble(c.imag());
                out.push_back('i');
            }
        } else {
            out.append(a.debugString());
        }
    } else {
        out.append(a.debugString());
    }
    out.push_back('\n');
    return out;
}

} // namespace numkit
