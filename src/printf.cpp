// src/printf.cpp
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
#include <keel/utf8.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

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

void emitRadixInt(const ParsedSpec &ps, char type, keel::StringRef prefix,
                  keel::u64 uv, keel::String &out)
{
    char digBuf[96];
    keel::usize digLen = 0u;
    const bool zeroVal = (uv == 0ULL);
    const keel::i32 base = (type == 'o') ? 8 : ((type == 'x' || type == 'X') ? 16 : 10);
    if (!(ps.precision == 0 && zeroVal))
        digLen = keel::format_u64(uv, base, type == 'X', digBuf, sizeof(digBuf));

    keel::StringRef effectivePrefix = prefix;
    if (ps.alt && effectivePrefix.empty() && !zeroVal) {
        if (type == 'x') effectivePrefix = "0x";
        else if (type == 'X') effectivePrefix = "0X";
        else if (type == 'o' && (digLen == 0u || digBuf[0] != '0')) effectivePrefix = "0";
    }

    const keel::usize precZeros =
        (ps.precision > 0 && keel::as<keel::usize>(ps.precision) > digLen)
            ? (keel::as<keel::usize>(ps.precision) - digLen)
            : 0u;
    emitPaddedValue(out, effectivePrefix, keel::StringRef(digBuf, digLen),
                    precZeros, ps, ps.precision < 0);
}

void formatSignedInt(const ParsedSpec &ps, char type, keel::i64 iv, keel::String &out)
{
    if (type != 'd' && type != 'i') {
        emitRadixInt(ps, type, "", keel::as<keel::u64>(iv), out);
        return;
    }
    const bool neg = (iv < 0);
    const keel::u64 absU = neg
        ? ((iv == keel::Limits<keel::i64>::kMin)
               ? (keel::as<keel::u64>(keel::Limits<keel::i64>::kMax) + 1ULL)
               : keel::as<keel::u64>(-iv))
        : keel::as<keel::u64>(iv);
    keel::StringRef prefix = "";
    if (neg) prefix = "-";
    else if (ps.plus) prefix = "+";
    else if (ps.space) prefix = " ";
    emitRadixInt(ps, 'u', prefix, absU, out);
}

void formatUnsignedInt(const ParsedSpec &ps, char type, keel::u64 uv, keel::String &out)
{
    keel::StringRef prefix = "";
    if (type == 'd' || type == 'i') {
        if (ps.plus) prefix = "+";
        else if (ps.space) prefix = " ";
    }
    emitRadixInt(ps, (type == 'd' || type == 'i') ? 'u' : type, prefix, uv, out);
}

void formatIntegerConv(keel::StringRef spec, char type, const Value &arg, keel::String &out)
{
    const ParsedSpec ps = parsePrintfSpec(spec);
    switch (arg.type()) {
        case ValueType::INT8:   formatSignedInt(ps, type, keel::as<keel::i64>(arg.data<keel::i8>()[0]), out); return;
        case ValueType::INT16:  formatSignedInt(ps, type, keel::as<keel::i64>(arg.data<keel::i16>()[0]), out); return;
        case ValueType::INT32:  formatSignedInt(ps, type, keel::as<keel::i64>(arg.data<keel::i32>()[0]), out); return;
        case ValueType::INT64:  formatSignedInt(ps, type, arg.data<keel::i64>()[0], out); return;
        case ValueType::UINT8:  formatUnsignedInt(ps, type, keel::as<keel::u64>(arg.data<keel::u8>()[0]), out); return;
        case ValueType::UINT16: formatUnsignedInt(ps, type, keel::as<keel::u64>(arg.data<keel::u16>()[0]), out); return;
        case ValueType::UINT32: formatUnsignedInt(ps, type, keel::as<keel::u64>(arg.data<keel::u32>()[0]), out); return;
        case ValueType::UINT64: formatUnsignedInt(ps, type, arg.data<keel::u64>()[0], out); return;
        default: break;
    }

    const keel::f64 v = arg.toScalar();
    if (!keel::is_finite(v)) {
        formatNonFinite(spec, v, out);
        return;
    }

    const bool isSignedConv = (type == 'd' || type == 'i');
    const bool inRange = isSignedConv
        ? (v >= -9223372036854775808.0 && v < 9223372036854775808.0)
        : (v >= -9223372036854775808.0 && v < 18446744073709551616.0);
    if (v != keel::trunc(v) || !inRange) {
        formatFiniteFloat(ps, 'e', v, out);
        return;
    }

    if (!isSignedConv && v >= 9223372036854775808.0)
        formatUnsignedInt(ps, type, keel::as<keel::u64>(v), out);
    else
        formatSignedInt(ps, type, keel::as<keel::i64>(v), out);
}

Value extractScalarElem(const Value &a, keel::usize j, keel::Allocator *p)
{
    const ValueType t = a.type();
    Value v = Value::matrixUninit(1u, 1u, (t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE) ? ValueType::DOUBLE : t, p);
    switch (t) {
        case ValueType::INT8:           v.dataMut<keel::i8>()[0] = a.data<keel::i8>()[j]; break;
        case ValueType::INT16:          v.dataMut<keel::i16>()[0] = a.data<keel::i16>()[j]; break;
        case ValueType::INT32:          v.dataMut<keel::i32>()[0] = a.data<keel::i32>()[j]; break;
        case ValueType::INT64:          v.dataMut<keel::i64>()[0] = a.data<keel::i64>()[j]; break;
        case ValueType::UINT8:          v.dataMut<keel::u8>()[0] = a.data<keel::u8>()[j]; break;
        case ValueType::UINT16:         v.dataMut<keel::u16>()[0] = a.data<keel::u16>()[j]; break;
        case ValueType::UINT32:         v.dataMut<keel::u32>()[0] = a.data<keel::u32>()[j]; break;
        case ValueType::UINT64:         v.dataMut<keel::u64>()[0] = a.data<keel::u64>()[j]; break;
        case ValueType::SINGLE:         v.dataMut<keel::f32>()[0] = a.data<keel::f32>()[j]; break;
        case ValueType::LOGICAL:        v.dataMut<keel::u8>()[0] = a.logicalSpan().data()[j]; break;
        case ValueType::DOUBLE:         v.dataMut<keel::f64>()[0] = a.data<keel::f64>()[j]; break;
        case ValueType::COMPLEX:        v.dataMut<keel::f64>()[0] = a.data<keel::c64>()[j].real(); break;
        case ValueType::COMPLEX_SINGLE: v.dataMut<keel::f64>()[0] = keel::as<keel::f64>(a.data<keel::c32>()[j].real()); break;
        default:                        return Value::scalar(elemAsDouble(a, j), p);
    }
    return v;
}

keel::String formatPass(keel::StringRef fmt, keel::ArrayRef<Value> args,
                        keel::usize &ai, keel::usize &ci,
                        bool literalWhenShort, bool &exhausted, bool &usedPositional)
{
    keel::String out;
    out.reserve(fmt.size());

    for (keel::usize i = 0u; i < fmt.size(); ++i) {
        if (fmt[i] == '\\' && i + 1u < fmt.size()) {
            const char next = fmt[i + 1u];
            if (next == 'n')  { out.push_back('\n'); ++i; continue; }
            if (next == 'r')  { out.push_back('\r'); ++i; continue; }
            if (next == 't')  { out.push_back('\t'); ++i; continue; }
            if (next == 'b')  { out.push_back('\b'); ++i; continue; }
            if (next == 'f')  { out.push_back('\f'); ++i; continue; }
            if (next == 'a')  { out.push_back('\a'); ++i; continue; }
            if (next == 'v')  { out.push_back('\v'); ++i; continue; }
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

            ++i;
            keel::usize argPos1 = 0u;
            keel::usize dEnd = i;
            while (dEnd < fmt.size() && isAsciiDigit(fmt[dEnd])) ++dEnd;
            if (dEnd > i && dEnd < fmt.size() && fmt[dEnd] == '$') {
                for (keel::usize d = i; d < dEnd; ++d)
                    argPos1 = argPos1 * 10u + keel::as<keel::usize>(fmt[d] - '0');
                i = dEnd + 1u;
                usedPositional = true;
            }

            const keel::usize bodyStart = i;
            while (i < fmt.size()
                   && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == '0' || fmt[i] == ' '
                       || fmt[i] == '#'))
                ++i;
            if (i < fmt.size() && fmt[i] == '*') {
                ++i;
            } else {
                while (i < fmt.size() && isAsciiDigit(fmt[i])) ++i;
            }
            if (i < fmt.size() && fmt[i] == '.') {
                ++i;
                if (i < fmt.size() && fmt[i] == '*') ++i;
                else while (i < fmt.size() && isAsciiDigit(fmt[i])) ++i;
            }
            while (i < fmt.size() && (fmt[i] == 'l' || fmt[i] == 'h')) ++i;
            if (i >= fmt.size()) break;

            const char type = fmt[i];
            const keel::StringRef literalBody = fmt.substr(bodyStart, i - bodyStart + 1u);

            keel::SmallString<64> spec;
            spec.push_back('%');
            bool inWidth = true;
            for (keel::usize k = 0u; k < literalBody.size(); ++k) {
                if (literalBody[k] == '.') inWidth = false;
                if (literalBody[k] == '*') {
                    keel::i64 w = 0;
                    if (ai < args.size()) {
                        w = keel::as<keel::i64>(args[ai].toScalar());
                        ++ai;
                        ci = 0u;
                    }
                    if (inWidth && w < 0)
                        spec.append(keel::format("{}", -w));
                    else
                        spec.append(keel::format("{}", w));
                } else {
                    spec.push_back(literalBody[k]);
                }
            }

            Value val;
            keel::u32 cpVal = 0u;
            bool hasCh = false;
            auto appendCpUtf8 = [&](keel::u32 cp) {
                if (cp == 0u) { out.push_back('\0'); return; }
                char u8[4];
                out.append(keel::StringRef(u8, keel::utf8_encode(cp, keel::MutStringRef(u8, 4u))));
            };
            auto consumeArg = [&](bool wholeStr) -> bool {
                if (argPos1 > 0u) {
                    const keel::usize pi = argPos1 - 1u;
                    if (pi >= args.size()) return false;
                    val = args[pi];
                    return true;
                }
                if (ai >= args.size()) return false;
                const Value &cur = args[ai];
                if (!wholeStr && cur.isChar()) {
                    const keel::ArrayRef<char> cd = cur.span<char>();
                    if (cd.empty()) { cpVal = keel::as<keel::u32>(' '); }
                    else if (cur.dims().rows() <= 1u && keel::utf8_validate(keel::StringRef(cd.data(), cd.size()))) {
                        cpVal = keel::utf8_decode_next(keel::StringRef(cd.data(), cd.size()), ci);
                    } else { cpVal = keel::as<keel::u8>(cd[ci++]); }
                    if (ci >= cur.numel()) { ++ai; ci = 0u; }
                    hasCh = true;
                    return true;
                }
                val = cur;
                ++ai;
                ci = 0u;
                return true;
            };

            if (!consumeArg(type == 's')) {
                if (!literalWhenShort) {
                    exhausted = true;
                    return out;
                }
                out.append(spec.as_ref());
                continue;
            }

            if (type == 's') {
                if (val.isText())
                    applyStringSpec(spec.as_ref(), val.toString(), out);
            } else if (type == 'c') {
                if (hasCh) {
                    appendCpUtf8(cpVal);
                } else if (val.isChar()) {
                    const auto s = val.toString();
                    keel::usize off = 0u;
                    appendCpUtf8(s.empty() ? keel::as<keel::u32>(' ') : keel::utf8_decode_next(s.as_ref(), off));
                } else {
                    const keel::f64 sv = val.toScalar();
                    const keel::u32 cp = (!keel::is_finite(sv) || sv <= 0.0) ? 0u
                        : ((sv > 1114111.0) ? keel::kReplacementChar : keel::as<keel::u32>(keel::trunc(sv)));
                    appendCpUtf8(cp);
                }
            } else if (type == 'd' || type == 'i' || type == 'u'
                       || type == 'x' || type == 'X' || type == 'o') {
                const Value vUse = hasCh ? Value::scalar(keel::as<keel::f64>(cpVal)) : val;
                formatIntegerConv(spec.as_ref(), type, vUse, out);
            } else if (type == 'f' || type == 'F' || type == 'e' || type == 'E'
                       || type == 'g' || type == 'G') {
                const keel::f64 v = hasCh ? keel::as<keel::f64>(cpVal) : val.toScalar();
                if (!keel::is_finite(v)) {
                    formatNonFinite(spec.as_ref(), v, out);
                } else {
                    const ParsedSpec ps = parsePrintfSpec(spec.as_ref());
                    formatFiniteFloat(ps, type, v, out);
                }
            } else {
                out.append(spec.as_ref());
            }
            continue;
        }

        out.push_back(fmt[i]);
    }
    return out;
}

} // namespace

keel::String formatOnce(keel::StringRef fmt, keel::ArrayRef<Value> args, keel::usize argStart,
                        bool literalWhenShort)
{
    keel::usize ai = argStart, ci = 0u;
    bool exhausted = false, usedPos = false;
    return formatPass(fmt, args, ai, ci, literalWhenShort, exhausted, usedPos);
}

keel::usize countFormatSpecs(keel::StringRef fmt)
{
    keel::usize n = 0u;
    for (keel::usize i = 0u; i < fmt.size(); ++i) {
        if (fmt[i] != '%') continue;
        if (i + 1u < fmt.size() && fmt[i + 1u] == '%') { ++i; continue; }
        ++i;
        keel::usize dEnd = i;
        while (dEnd < fmt.size() && isAsciiDigit(fmt[dEnd])) ++dEnd;
        if (dEnd > i && dEnd < fmt.size() && fmt[dEnd] == '$') i = dEnd + 1u;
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
                stream.push_back(strings::scalar(strings::elem(a, j), p));
            continue;
        }
        if (a.isChar() || a.isScalar()) {
            if (a.isComplex())
                stream.push_back(Value::scalar(coerce::toComplex(a).real(), p));
            else
                stream.push_back(a);
            continue;
        }
        const keel::usize n = a.numel();
        for (keel::usize j = 0u; j < n; ++j)
            stream.push_back(extractScalarElem(a, j, p));
    }

    const keel::usize nSpecs = countFormatSpecs(fmt);
    if (nSpecs == 0u)
        return formatOnce(fmt, keel::ArrayRef<Value>{stream.data(), stream.size()}, 0u);

    keel::String out;
    keel::usize ai = 0u, ci = 0u;
    bool exhausted = false, usedPos = false;
    do {
        out.append(formatPass(fmt, keel::ArrayRef<Value>{stream.data(), stream.size()},
                              ai, ci, stream.empty(), exhausted, usedPos));
    } while (!exhausted && !usedPos && ai < stream.size());
    return out;
}

Value sprintfValue(const Value &fmt, keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (!fmt.isText())
        throw Error("sprintf: format specification must be a character vector or string scalar",
                    0, 0, "sprintf", "", "MATLAB:printf:invalidFormat");
    const keel::String result = formatCyclic(fmt.toString(), args, 0u, mr);
    if (fmt.isString())
        return strings::scalar(result, mr);
    return result.empty() ? Value::matrix(0u, 0u, ValueType::CHAR, mr)
                          : Value::fromString(result, mr);
}

Value sprintfCall(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::checkNargin(opts.size(), 1u, 256u, "sprintf");
    return sprintfValue(opts[0], opts.slice(1u), mr);
}

void sprintfCallMulti(keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(opts.size(), 1u, 256u, "sprintf");
    Value out = sprintfValue(opts[0], opts.slice(1u), mr);
    if (!outs.empty())
        outs[0] = keel::move(out);
    if (outs.size() > 1u)
        outs[1] = Value::matrix(0u, 0u, ValueType::CHAR, mr);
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
                out.append(charRow(a, r));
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
                    const keel::f64 v = doubleElem(a, 0u, c);
                    if (v == keel::floor(v) && keel::is_finite(v))
                        appendLL(keel::as<keel::i64>(v));
                    else
                        appendDouble(v);
                }
                out.push_back(']');
            } else if (d.cols() == 1u) {
                for (keel::usize r = 0u; r < d.rows(); ++r) {
                    if (r > 0u) out.push_back('\n');
                    const keel::f64 v = doubleElem(a, r, 0u);
                    out.append("   ");
                    if (v == keel::floor(v) && keel::is_finite(v))
                        appendLL(keel::as<keel::i64>(v));
                    else
                        appendDouble(v);
                }
            } else {
                const keel::usize R = d.rows(), C = d.cols();
                const keel::i32 nd = d.ndim();
                const keel::f64 *base0 = a.data<keel::f64>();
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
            const keel::u8 *ld = a.logicalSpan().data();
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
        for (auto entry : structs::fields(a)) {
            out.append("    ");
            out.append(entry.key);
            out.append(": ");
            out.append(debugString(entry.value));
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
            const auto c = coerce::toComplex(a);
            if (c.real() != 0.0 || c.imag() == 0.0)
                appendDouble(c.real());
            if (c.imag() != 0.0) {
                if (c.real() != 0.0 && c.imag() > 0.0)
                    out.push_back('+');
                appendDouble(c.imag());
                out.push_back('i');
            }
        } else out.append(debugString(a));
    } else out.append(debugString(a));
    out.push_back('\n');
    return out;
}

} // namespace numkit
