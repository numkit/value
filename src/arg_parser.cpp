// src/arg_parser.cpp
//
// Out-of-line validation and formatting helpers for <numkit/value/arg_parser.hpp>.

#include <numkit/value/arg_parser.hpp>

#include <keel/format.h>
#include <keel/math.h>

#include <numkit/value/struct_ops.hpp>
#include <numkit/value/subscripts.hpp>

namespace numkit::argcheck {

bool isTextScalar(const Value &v) noexcept
{
    if (v.isChar())
        return v.dims().ndim() <= 2 && (v.dims().rows() <= 1 || v.isEmpty());
    if (v.isString())
        return v.numel() == 1u;
    return false;
}

namespace detail {

keel::SmallString<96> makeTag(keel::StringRef fn, keel::StringRef defaultSuffix, keel::StringRef overrideTag)
{
    if (overrideTag.empty())
        return keel::format_small<96>("numkit:{}:{}", fn, defaultSuffix);
    if (overrideTag.contains(':'))
        return keel::SmallString<96>(overrideTag);
    return keel::format_small<96>("numkit:{}:{}", fn, overrideTag);
}

bool extractBoolScalar(const Value &val, keel::i32 argNum, keel::StringRef argName,
                       keel::StringRef fn, keel::StringRef overrideTag)
{
    if (val.isLogical()) {
        if (!val.isScalar()) {
            fail(keel::format_small<192>(
                     "{}: input {} ({}) must be a logical scalar (argument is {}).",
                     fn, argNum, argName, dimsStr(val)),
                 fn, makeTag(fn, keel::format_small<64>("{}NotScalar", argName), overrideTag));
        }
        return val.toBool();
    }
    if (val.isNumeric() && !val.isComplex() && val.isScalar()) {
        const keel::f64 d = val.toScalar();
        if (keel::is_nan(d) || (d != 0.0 && d != 1.0)) {
            fail(keel::format_small<192>(
                     "{}: input {} ({}) must be logical or 0/1 (got {}).",
                     fn, argNum, argName, num(d)),
                 fn, makeTag(fn, keel::format_small<64>("{}NotLogical", argName), overrideTag));
        }
        return d != 0.0;
    }
    fail(keel::format_small<192>(
             "{}: input {} ({}) must be a logical scalar (argument is {}).",
             fn, argNum, argName, dimsStr(val)),
         fn, makeTag(fn, keel::format_small<64>("{}NotLogical", argName), overrideTag));
}

static void checkInclusiveMinMax(keel::f64 d, keel::i32 argPos, keel::StringRef name,
                                 keel::StringRef fn, keel::StringRef tag,
                                 bool hasMin, bool hasMax, keel::f64 minVal, keel::f64 maxVal)
{
    if (hasMin && hasMax && (d < minVal || d > maxVal)) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be between {} and {} inclusive (got {}).",
                 fn, argPos, name, num(minVal), num(maxVal), num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", name), tag));
    }
    if (hasMin && d < minVal) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be at least {} (got {}).",
                 fn, argPos, name, num(minVal), num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", name), tag));
    }
    if (hasMax && d > maxVal) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be at most {} (got {}).",
                 fn, argPos, name, num(maxVal), num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", name), tag));
    }
}

keel::f64 validateOptInt(const Value &val, keel::i32 argPos, keel::StringRef name,
                         keel::StringRef fn, keel::StringRef tag,
                         bool hasMin, bool hasMax, keel::f64 minVal, keel::f64 maxVal,
                         keel::f64 typeMin, keel::f64 typeMax)
{
    const keel::f64 d = expectedReal(val, argPos, name, fn);
    if (!keel::is_integer(d)) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be an integer (got {}).",
                 fn, argPos, name, num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}NotInteger", name), tag));
    }
    if (d < typeMin || d > typeMax) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) exceeds integer range (got {}).",
                 fn, argPos, name, num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", name), tag));
    }
    checkInclusiveMinMax(d, argPos, name, fn, tag, hasMin, hasMax, minVal, maxVal);
    return d;
}

keel::usize validateOptSize(const Value &val, keel::i32 argPos, keel::StringRef name,
                            keel::StringRef fn, keel::StringRef tag,
                            bool hasMin, bool hasMax, keel::f64 minVal, keel::f64 maxVal,
                            keel::usize typeMax)
{
    const keel::f64 d = expectedReal(val, argPos, name, fn);
    if (!keel::is_integer(d)) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be an integer (got {}).",
                 fn, argPos, name, num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}NotInteger", name), tag));
    }
    if (d < 0.0) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be non-negative (got {}).",
                 fn, argPos, name, num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}NotNegative", name), tag));
    }
    checkInclusiveMinMax(d, argPos, name, fn, tag, hasMin, hasMax, minVal, maxVal);
    keel::usize sz = 0u;
    if (!tryNonNegSize(d, sz) || sz > typeMax) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) exceeds integer range (got {}).",
                 fn, argPos, name, num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", name), tag));
    }
    return sz;
}

keel::f64 validateOptReal(const Value &val, keel::i32 argPos, keel::StringRef name,
                          keel::StringRef fn, keel::StringRef tag,
                          bool hasMin, bool hasMax, bool minInc, bool maxInc,
                          bool requireFinite, keel::f64 minVal, keel::f64 maxVal)
{
    const keel::f64 d = expectedReal(val, argPos, name, fn);
    if (requireFinite && !keel::is_finite(d)) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be finite (got {}).",
                 fn, argPos, name, num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}NotFinite", name), tag));
    }
    const bool loOk = !hasMin || (minInc ? (d >= minVal) : (d > minVal));
    const bool hiOk = !hasMax || (maxInc ? (d <= maxVal) : (d < maxVal));
    if (!loOk || !hiOk) {
        if (hasMin && hasMax && minInc && maxInc) {
            fail(keel::format_small<192>(
                     "{}: input {} ({}) must be between {} and {} inclusive (got {}).",
                     fn, argPos, name, num(minVal), num(maxVal), num(d)),
                 fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", name), tag));
        }
        if (hasMin && !loOk) {
            fail(keel::format_small<192>(
                     "{}: input {} ({}) must be {} {} (got {}).",
                     fn, argPos, name, minInc ? ">=" : ">", num(minVal), num(d)),
                 fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", name), tag));
        }
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be {} {} (got {}).",
                 fn, argPos, name, maxInc ? "<=" : "<", num(maxVal), num(d)),
             fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", name), tag));
    }
    return d;
}

keel::StringRef validateOptString(const Value &val, keel::i32 argPos, keel::StringRef name,
                                  keel::StringRef fn, keel::StringRef tag)
{
    if (!isTextScalar(val)) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be a character vector or scalar string (argument is {}).",
                 fn, argPos, name, dimsStr(val)),
             fn, makeTag(fn, keel::format_small<64>("{}NotText", name), tag));
    }
    return val.asStringRef();
}

keel::usize matchEnumChoiceIndex(keel::ArrayRef<keel::StringRef> names,
                                 const Value &val, keel::i32 argPos,
                                 keel::StringRef argName, keel::StringRef fn,
                                 keel::StringRef overrideTag, bool prefixValues)
{
    auto describe = [&]() -> keel::SmallString<96> {
        if (isTextScalar(val))
            return keel::format_small<96>("got '{}'", val.asStringRef());
        if (val.isScalar() && !val.isComplex())
            return keel::format_small<96>("got {}", num(val.toScalar()));
        return keel::format_small<96>("argument is {}", dimsStr(val));
    };

    if (isTextScalar(val)) {
        keel::usize hit = 0u;
        const PrefixMatchStatus st = prefixValues
            ? resolvePrefixChoice(val.asStringRef(), names, hit)
            : (resolveExactChoice(val.asStringRef(), names).has_value()
                   ? (hit = *resolveExactChoice(val.asStringRef(), names), PrefixMatchStatus::ExactOrUnique)
                   : PrefixMatchStatus::NoMatch);
        if (st == PrefixMatchStatus::ExactOrUnique)
            return hit;
        if (st == PrefixMatchStatus::Ambiguous) {
            fail(keel::format_small<192>(
                     "{}: input {} ({}) value '{}' is ambiguous.",
                     fn, argPos, argName, val.asStringRef()),
                 fn, makeTag(fn, keel::format_small<64>("{}Ambiguous", argName), overrideTag));
        }
    }

    keel::SmallString<128> list;
    for (keel::usize i = 0u; i < names.size(); ++i) {
        if (!list.empty())
            list.append(", ");
        list.push_back('\'');
        list.append(names[i]);
        list.push_back('\'');
    }
    fail(keel::format_small<256>(
             "{}: input {} ({}) must be one of: {} ({}).",
             fn, argPos, argName, list, describe()),
         fn, makeTag(fn, keel::format_small<64>("{}NotChoice", argName), overrideTag));
}

bool tryMatchPositionalEnumIndex(keel::ArrayRef<keel::StringRef> names,
                                 const Value &val, keel::i32 argPos,
                                 keel::StringRef fn, keel::StringRef argName,
                                 bool allowPrefixMatch, keel::usize &outIdx)
{
    if (!isTextScalar(val))
        return false;
    const keel::StringRef sr = val.asStringRef();
    if (!allowPrefixMatch) {
        const auto hit = resolveExactChoice(sr, names);
        if (!hit) return false;
        outIdx = *hit;
        return true;
    }
    const PrefixMatchStatus st = resolvePrefixChoice(sr, names, outIdx);
    if (st == PrefixMatchStatus::ExactOrUnique)
        return true;
    if (st == PrefixMatchStatus::Ambiguous) {
        const keel::StringRef label = argName.empty() ? keel::StringRef("option") : argName;
        fail(keel::format_small<192>(
                 "{}: input {} ({}) value '{}' is ambiguous.",
                 fn, argPos, label, sr),
             fn, keel::format_small<96>("numkit:{}:AmbiguousOption", fn));
    }
    return false;
}

void OptPair::apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
{
    if (!val.isNumeric() || val.isComplex() || val.numel() != 2u) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must be a 2-element real numeric vector (argument is {}).",
                 fn, argPos, this->name_, dimsStr(val)),
             fn, makeTag(fn, keel::format_small<64>("{}InvalidShape", this->name_), this->tag_));
    }
    const keel::f64 a = elemAsDouble(val, 0u);
    const keel::f64 b = elemAsDouble(val, 1u);
    if (requireFinite && (!keel::is_finite(a) || !keel::is_finite(b))) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) elements must be finite (got [{}, {}]).",
                 fn, argPos, this->name_, num(a), num(b)),
             fn, makeTag(fn, keel::format_small<64>("{}NotFinite", this->name_), this->tag_));
    }
    if (requirePositive && (!(a > 0.0) || !(b > 0.0))) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) elements must be positive (got [{}, {}]).",
                 fn, argPos, this->name_, num(a), num(b)),
             fn, makeTag(fn, keel::format_small<64>("{}NotPositive", this->name_), this->tag_));
    }
    if (requireNonNegative && (a < 0.0 || b < 0.0)) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) elements must be non-negative (got [{}, {}]).",
                 fn, argPos, this->name_, num(a), num(b)),
             fn, makeTag(fn, keel::format_small<64>("{}NotNegative", this->name_), this->tag_));
    }
    if (requireOrdered && !(a < b)) {
        fail(keel::format_small<192>(
                 "{}: input {} ({}) must satisfy {}(1) < {}(2) (got [{}, {}]).",
                 fn, argPos, this->name_, this->name_, this->name_, num(a), num(b)),
             fn, makeTag(fn, keel::format_small<64>("{}NotOrdered", this->name_), this->tag_));
    }
    *first = a;
    *second = b;
    this->markSeen();
}

void OptFlag::apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
{
    *target = extractBoolScalar(val, argPos, this->name_, fn, this->tag_);
    this->markSeen();
}

keel::i32 matchOptKey(keel::StringRef optName, keel::StringRef optAlias,
                      bool optPrefix, keel::StringRef key) noexcept
{
    if (optName.equals_ignore_ascii_case(key))
        return 2;
    if (!optAlias.empty() && optAlias.equals_ignore_ascii_case(key))
        return 2;
    if (!optPrefix || key.empty())
        return 0;
    if (optName.size() >= key.size()
        && optName.substr(0u, key.size()).equals_ignore_ascii_case(key))
        return 1;
    if (!optAlias.empty() && optAlias.size() >= key.size()
        && optAlias.substr(0u, key.size()).equals_ignore_ascii_case(key))
        return 1;
    return 0;
}

void checkScalarStruct(const Value &st, keel::i32 stPos, keel::StringRef fn, bool nvContext)
{
    if (st.numel() != 1u) {
        const keel::StringRef fmt = nvContext
            ? keel::StringRef("{}: options structure at argument {} must be a 1x1 struct (argument is {}).")
            : keel::StringRef("{}: options structure at argument {} must be a scalar 1x1 struct (argument is {}).");
        fail(keel::format_small<192>(fmt, fn, stPos, dimsStr(st)),
             fn, keel::format_small<96>("numkit:{}:badStruct", fn));
    }
}

void forEachScalarStructField(const Value &st, keel::i32 stPos, keel::StringRef fn,
                              keel::FunctionRef<void(keel::StringRef, const Value &)> visit)
{
    checkScalarStruct(st, stPos, fn, /*nvContext=*/true);
    for (const auto &fname : structs::fieldNamesInOrder(st))
        visit(fname.as_ref(), structs::field(st, fname));
}

[[noreturn]] void failTooManyInputs(keel::StringRef fn, keel::i32 argPos, keel::StringRef overrideTag)
{
    fail(keel::format_small<192>("{}: unexpected argument at position {}.", fn, argPos),
         fn, makeTag(fn, "TooManyInputs", overrideTag));
}

[[noreturn]] void failRawNvExpectedKey(keel::StringRef fn, keel::i32 argPos, keel::StringRef tag)
{
    fail(keel::format_small<192>("{}: expected a string parameter name at argument {}.", fn, argPos),
         fn, makeTag(fn, "nvMismatch", tag));
}

[[noreturn]] void failRawNvMissingVal(keel::StringRef fn, keel::StringRef key,
                                      keel::i32 argPos, keel::StringRef tag)
{
    fail(keel::format_small<192>("{}: parameter name '{}' at argument {} is missing a value.", fn, key, argPos),
         fn, makeTag(fn, "nvMismatch", tag));
}

[[noreturn]] void failNvExpectedKey(keel::StringRef fn, keel::i32 argPos)
{
    fail(keel::format_small<192>(
             "{}: expected a parameter name at argument {} (unmatched value in the name-value list).",
             fn, argPos),
         fn, keel::format_small<96>("numkit:{}:nvMismatch", fn));
}

[[noreturn]] void failNvUnpairedKey(keel::StringRef fn, keel::StringRef key, keel::i32 argPos)
{
    fail(keel::format_small<192>(
             "{}: each parameter name needs a value (unmatched '{}' at argument {}).",
             fn, key, argPos),
         fn, keel::format_small<96>("numkit:{}:nvMismatch", fn));
}

[[noreturn]] void failAmbiguousParam(keel::StringRef fn, keel::StringRef key, keel::usize hits)
{
    fail(keel::format_small<192>("{}: ambiguous parameter name '{}' (matches {} options).", fn, key, hits),
         fn, keel::format_small<96>("numkit:{}:AmbiguousParameter", fn));
}

[[noreturn]] void failUnknownParam(keel::StringRef fn, keel::StringRef key, keel::StringRef tag)
{
    fail(keel::format_small<192>("{}: unrecognized parameter name '{}'.", fn, key),
         fn, makeTag(fn, "UnknownParameter", tag));
}

} // namespace detail

void ArgParser::expectEnd(keel::StringRef overrideTag) const
{
    if (hasMore())
        detail::failTooManyInputs(m_fn, currentArgPos(), overrideTag);
}

bool ArgParser::optionalPositionalReal(keel::f64 &target, keel::StringRef argName)
{
    if (atEnd() || isTextScalar(peek()) || peek().isStruct())
        return false;
    target = expectedReal(peek(), currentArgPos(), argName, m_fn);
    ++m_pos;
    return true;
}

bool ArgParser::optionalPositionalReal(keel::Optional<keel::f64> &target, keel::StringRef argName)
{
    keel::f64 tmp = 0.0;
    if (!optionalPositionalReal(tmp, argName))
        return false;
    target = tmp;
    return true;
}

} // namespace numkit::argcheck
