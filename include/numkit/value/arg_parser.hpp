// include/numkit/value/arg_parser.hpp
//
// numkit::argcheck::ArgParser — declarative, allocation-free Name-Value and
// optional-argument parser with unified numkit-voiced diagnostics.

#pragma once

#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/struct_ops.hpp>

namespace numkit::argcheck {

// ============================================================
// Text-scalar predicate & typed enum descriptor mapping.
// ============================================================

inline bool isTextScalar(const Value &v) noexcept
{
    if (v.isChar())
        return v.dims().ndim() <= 2 && (v.dims().rows() <= 1 || v.isEmpty());
    if (v.isString())
        return v.numel() == 1u;
    return false;
}

template <typename E>
struct EnumChoice {
    keel::StringRef name;
    E value;
};

namespace detail {

template <typename Dst>
struct TargetValueType {
    using Type = Dst;
};

template <typename T>
struct TargetValueType<keel::Optional<T>> {
    using Type = T;
};

template <typename T, typename U>
inline void writeTarget(T &dst, const U &val)
{
    dst = val;
}

template <typename T, typename U>
inline void writeTarget(keel::Optional<T> &dst, const U &val)
{
    dst = val;
}

inline keel::SmallString<96> makeTag(keel::StringRef fn,
                                     keel::StringRef defaultSuffix,
                                     keel::StringRef overrideTag)
{
    if (overrideTag.empty())
        return keel::format_small<96>("numkit:{}:{}", fn, defaultSuffix);
    for (keel::usize i = 0u; i < overrideTag.size(); ++i) {
        if (overrideTag[i] == ':')
            return keel::SmallString<96>(overrideTag);
    }
    return keel::format_small<96>("numkit:{}:{}", fn, overrideTag);
}

inline bool extractBoolScalar(const Value &val, keel::i32 argNum,
                              keel::StringRef argName, keel::StringRef fn,
                              keel::StringRef overrideTag)
{
    if (val.isLogical()) {
        if (!val.isScalar()) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be a logical or 0/1 scalar (argument is {}).",
                             fn, argNum, argName, detail::dimsStr(val)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotScalar", argName), overrideTag));
        }
        return val.toBool();
    }
    const keel::f64 d = expectedReal(val, argNum, argName, fn);
    if (!keel::is_integer(d) || (d != 0.0 && d != 1.0)) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be a logical scalar or 0/1 (got {}).",
                         fn, argNum, argName, detail::num(d)),
                     fn, makeTag(fn, keel::format_small<64>("{}NotBool", argName), overrideTag));
    }
    return d != 0.0;
}

template <typename Derived>
struct OptCommon {
    keel::StringRef name_;
    keel::StringRef alias_;
    keel::StringRef tag_;
    bool *seen_ = nullptr;
    bool prefix_ = true;

    constexpr Derived &alias(keel::StringRef a) noexcept
    {
        alias_ = a;
        return static_cast<Derived &>(*this);
    }

    constexpr Derived &track(bool &flag) noexcept
    {
        seen_ = &flag;
        return static_cast<Derived &>(*this);
    }

    constexpr Derived &tag(keel::StringRef t) noexcept
    {
        tag_ = t;
        return static_cast<Derived &>(*this);
    }

    constexpr Derived &allowPrefix(bool b) noexcept
    {
        prefix_ = b;
        return static_cast<Derived &>(*this);
    }

    void markSeen() const noexcept
    {
        if (seen_)
            *seen_ = true;
    }
};

// ============================================================
// Descriptor types.
// ============================================================

template <typename Target>
struct OptInt : OptCommon<OptInt<Target>> {
    using IntType = typename TargetValueType<Target>::Type;
    static constexpr bool kTakesValue = true;

    Target *target = nullptr;
    bool hasMin = false;
    bool hasMax = false;
    keel::f64 minVal = 0.0;
    keel::f64 maxVal = 0.0;

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        const keel::f64 d = expectedReal(val, argPos, this->name_, fn);
        if (!keel::is_integer(d)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be an integer (got {}).",
                             fn, argPos, this->name_, detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotInteger", this->name_), this->tag_));
        }
        const keel::f64 typeMin = keel::as<keel::f64>(keel::Limits<IntType>::kMin);
        const keel::f64 typeMax = (sizeof(IntType) <= 4u)
            ? keel::as<keel::f64>(keel::Limits<IntType>::kMax)
            : 9007199254740991.0;
        if (d < typeMin || d > typeMax) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) exceeds integer range (got {}).",
                             fn, argPos, this->name_, detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
        }
        if (hasMin && hasMax && (d < minVal || d > maxVal)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be between {} and {} inclusive (got {}).",
                             fn, argPos, this->name_, detail::num(minVal), detail::num(maxVal),
                             detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
        }
        if (hasMin && d < minVal) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be at least {} (got {}).",
                             fn, argPos, this->name_, detail::num(minVal), detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
        }
        if (hasMax && d > maxVal) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be at most {} (got {}).",
                             fn, argPos, this->name_, detail::num(maxVal), detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
        }
        writeTarget(*target, keel::as<IntType>(d));
        this->markSeen();
    }
};

template <typename Target>
struct OptSize : OptCommon<OptSize<Target>> {
    using SizeType = typename TargetValueType<Target>::Type;
    static constexpr bool kTakesValue = true;

    Target *target = nullptr;
    bool hasMin = false;
    bool hasMax = false;
    keel::f64 minVal = 0.0;
    keel::f64 maxVal = 0.0;

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        const keel::f64 d = expectedReal(val, argPos, this->name_, fn);
        if (!keel::is_integer(d)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be an integer (got {}).",
                             fn, argPos, this->name_, detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotInteger", this->name_), this->tag_));
        }
        if (d < 0.0) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be non-negative (got {}).",
                             fn, argPos, this->name_, detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotNegative", this->name_), this->tag_));
        }
        if (hasMin && hasMax && (d < minVal || d > maxVal)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be between {} and {} inclusive (got {}).",
                             fn, argPos, this->name_, detail::num(minVal), detail::num(maxVal),
                             detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
        }
        if (hasMin && d < minVal) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be at least {} (got {}).",
                             fn, argPos, this->name_, detail::num(minVal), detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
        }
        if (hasMax && d > maxVal) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be at most {} (got {}).",
                             fn, argPos, this->name_, detail::num(maxVal), detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
        }
        keel::usize sz = 0u;
        if (!tryNonNegSize(d, sz)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) exceeds integer range (got {}).",
                             fn, argPos, this->name_, detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
        }
        if constexpr (sizeof(SizeType) < sizeof(keel::usize)) {
            if (sz > keel::as<keel::usize>(keel::Limits<SizeType>::kMax)) {
                detail::fail(keel::format_small<192>(
                                 "{}: input {} ({}) exceeds integer range (got {}).",
                                 fn, argPos, this->name_, detail::num(d)),
                             fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
            }
        }
        writeTarget(*target, keel::as<SizeType>(sz));
        this->markSeen();
    }
};

template <typename Target>
struct OptReal : OptCommon<OptReal<Target>> {
    static constexpr bool kTakesValue = true;

    Target *target = nullptr;
    bool hasMin = false;
    bool hasMax = false;
    bool minInc = true;
    bool maxInc = true;
    bool requireFinite = true;
    keel::f64 minVal = 0.0;
    keel::f64 maxVal = 0.0;

    constexpr OptReal &minBound(keel::f64 v, bool inclusive = true) noexcept
    {
        hasMin = true;
        minVal = v;
        minInc = inclusive;
        return *this;
    }

    constexpr OptReal &maxBound(keel::f64 v, bool inclusive = true) noexcept
    {
        hasMax = true;
        maxVal = v;
        maxInc = inclusive;
        return *this;
    }

    constexpr OptReal &allowNonFinite(bool b = true) noexcept
    {
        requireFinite = !b;
        return *this;
    }

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        const keel::f64 d = expectedReal(val, argPos, this->name_, fn);
        if (requireFinite && !keel::is_finite(d)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be finite (got {}).",
                             fn, argPos, this->name_, detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotFinite", this->name_), this->tag_));
        }
        const bool loOk = !hasMin || (minInc ? (d >= minVal) : (d > minVal));
        const bool hiOk = !hasMax || (maxInc ? (d <= maxVal) : (d < maxVal));
        if (!loOk || !hiOk) {
            if (hasMin && hasMax && minInc && maxInc) {
                detail::fail(keel::format_small<192>(
                                 "{}: input {} ({}) must be between {} and {} inclusive (got {}).",
                                 fn, argPos, this->name_, detail::num(minVal), detail::num(maxVal),
                                 detail::num(d)),
                             fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
            }
            if (hasMin && !loOk) {
                detail::fail(keel::format_small<192>(
                                 "{}: input {} ({}) must be {} {} (got {}).",
                                 fn, argPos, this->name_, minInc ? ">=" : ">",
                                 detail::num(minVal), detail::num(d)),
                             fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
            }
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be {} {} (got {}).",
                             fn, argPos, this->name_, maxInc ? "<=" : "<",
                             detail::num(maxVal), detail::num(d)),
                         fn, makeTag(fn, keel::format_small<64>("{}OutOfRange", this->name_), this->tag_));
        }
        writeTarget(*target, d);
        this->markSeen();
    }
};

template <typename Target>
struct OptBool : OptCommon<OptBool<Target>> {
    static constexpr bool kTakesValue = true;

    Target *target = nullptr;

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        writeTarget(*target, extractBoolScalar(val, argPos, this->name_, fn, this->tag_));
        this->markSeen();
    }
};

template <typename Target>
struct OptString : OptCommon<OptString<Target>> {
    static constexpr bool kTakesValue = true;

    Target *target = nullptr;

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        if (!isTextScalar(val)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be a character vector or scalar string (argument is {}).",
                             fn, argPos, this->name_, detail::dimsStr(val)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotText", this->name_), this->tag_));
        }
        if constexpr (keel::IsSame<Target, keel::String>) {
            target->assign(val.asStringRef());
        } else if constexpr (keel::IsSame<Target, keel::Optional<keel::String>>) {
            *target = val.toString();
        } else {
            writeTarget(*target, val.asStringRef());
        }
        this->markSeen();
    }
};

template <typename E, typename Target, keel::usize N>
inline void applyEnumChoice(Target &target, const EnumChoice<E> (&choices)[N],
                            const Value &val, keel::i32 argPos,
                            keel::StringRef argName, keel::StringRef fn,
                            keel::StringRef overrideTag, bool prefixValues)
{
    auto describe = [&]() -> keel::SmallString<96> {
        if (isTextScalar(val))
            return keel::format_small<96>("got '{}'", val.asStringRef());
        if (val.isScalar() && !val.isComplex())
            return keel::format_small<96>("got {}", detail::num(val.toScalar()));
        return keel::format_small<96>("argument is {}", detail::dimsStr(val));
    };

    keel::i32 hit = -1;
    if (isTextScalar(val)) {
        const keel::StringRef sr = val.asStringRef();
        for (keel::usize i = 0u; i < N; ++i) {
            if (choices[i].name.equals_ignore_ascii_case(sr)) {
                hit = keel::as<keel::i32>(i);
                break;
            }
        }
        if (hit < 0 && prefixValues && !sr.empty()) {
            for (keel::usize i = 0u; i < N; ++i) {
                const keel::StringRef cand = choices[i].name;
                if (cand.size() >= sr.size()
                    && cand.substr(0u, sr.size()).equals_ignore_ascii_case(sr)) {
                    if (hit >= 0) {
                        hit = -2;
                        break;
                    }
                    hit = keel::as<keel::i32>(i);
                }
            }
        }
    }

    if (hit >= 0) {
        writeTarget(target, choices[keel::as<keel::usize>(hit)].value);
        return;
    }

    if (hit == -2) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) value '{}' is ambiguous.",
                         fn, argPos, argName, val.asStringRef()),
                     fn, makeTag(fn, keel::format_small<64>("{}Ambiguous", argName), overrideTag));
    }

    keel::SmallString<128> list;
    for (keel::usize i = 0u; i < N; ++i) {
        if (!list.empty())
            list.append(", ");
        list.push_back('\'');
        list.append(choices[i].name);
        list.push_back('\'');
    }
    detail::fail(keel::format_small<256>(
                     "{}: input {} ({}) must be one of: {} ({}).",
                     fn, argPos, argName, list, describe()),
                 fn, makeTag(fn, keel::format_small<64>("{}NotChoice", argName), overrideTag));
}

template <typename E, typename Target, keel::usize N>
struct OptEnum : OptCommon<OptEnum<E, Target, N>> {
    static constexpr bool kTakesValue = true;

    Target *target = nullptr;
    const EnumChoice<E> (*choices)[N] = nullptr;
    bool prefixValues = true;

    constexpr OptEnum &allowValuePrefix(bool b) noexcept
    {
        prefixValues = b;
        return *this;
    }

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        applyEnumChoice(*target, *choices, val, argPos, this->name_, fn, this->tag_, prefixValues);
        this->markSeen();
    }
};

struct OptPair : OptCommon<OptPair> {
    static constexpr bool kTakesValue = true;

    keel::f64 *first = nullptr;
    keel::f64 *second = nullptr;
    bool requireFinite = true;
    bool requirePositive = false;
    bool requireNonNegative = false;
    bool requireOrdered = false;

    constexpr OptPair &allowNonFinite(bool b = true) noexcept
    {
        requireFinite = !b;
        return *this;
    }

    constexpr OptPair &positive() noexcept
    {
        requirePositive = true;
        return *this;
    }

    constexpr OptPair &nonNegative() noexcept
    {
        requireNonNegative = true;
        return *this;
    }

    constexpr OptPair &ordered() noexcept
    {
        requireOrdered = true;
        return *this;
    }

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        if (!val.isNumeric() || val.isComplex() || val.numel() != 2u) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be a 2-element real numeric vector (argument is {}).",
                             fn, argPos, this->name_, detail::dimsStr(val)),
                         fn, makeTag(fn, keel::format_small<64>("{}InvalidShape", this->name_), this->tag_));
        }
        const keel::f64 a = elemAsDouble(val, 0u);
        const keel::f64 b = elemAsDouble(val, 1u);
        if (requireFinite && (!keel::is_finite(a) || !keel::is_finite(b))) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) elements must be finite (got [{}, {}]).",
                             fn, argPos, this->name_, detail::num(a), detail::num(b)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotFinite", this->name_), this->tag_));
        }
        if (requirePositive && (!(a > 0.0) || !(b > 0.0))) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) elements must be positive (got [{}, {}]).",
                             fn, argPos, this->name_, detail::num(a), detail::num(b)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotPositive", this->name_), this->tag_));
        }
        if (requireNonNegative && (a < 0.0 || b < 0.0)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) elements must be non-negative (got [{}, {}]).",
                             fn, argPos, this->name_, detail::num(a), detail::num(b)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotNegative", this->name_), this->tag_));
        }
        if (requireOrdered && !(a < b)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must satisfy {}(1) < {}(2) (got [{}, {}]).",
                             fn, argPos, this->name_, this->name_, this->name_,
                             detail::num(a), detail::num(b)),
                         fn, makeTag(fn, keel::format_small<64>("{}NotOrdered", this->name_), this->tag_));
        }
        *first = a;
        *second = b;
        this->markSeen();
    }
};

template <typename Target>
struct OptValue : OptCommon<OptValue<Target>> {
    static constexpr bool kTakesValue = true;

    Target *target = nullptr;

    void apply(const Value &val, keel::i32 /*argPos*/, keel::StringRef /*fn*/) const
    {
        writeTarget(*target, val);
        this->markSeen();
    }
};

struct OptFlag : OptCommon<OptFlag> {
    static constexpr bool kTakesValue = false;

    bool *target = nullptr;

    void applyFlag() const noexcept
    {
        *target = true;
        this->markSeen();
    }

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        *target = extractBoolScalar(val, argPos, this->name_, fn, this->tag_);
        this->markSeen();
    }
};

template <typename Fn>
struct OptCustom : OptCommon<OptCustom<Fn>> {
    static constexpr bool kTakesValue = true;

    Fn callback;

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        if constexpr (requires { callback(val, argPos, fn); }) {
            callback(val, argPos, fn);
        } else if constexpr (requires { callback(val, argPos); }) {
            callback(val, argPos);
        } else {
            callback(val);
        }
        this->markSeen();
    }
};

} // namespace detail

// ============================================================
// Descriptor factory functions.
// ============================================================

template <typename Target>
inline detail::OptInt<Target> optInt(Target &target, keel::StringRef name) noexcept
{
    detail::OptInt<Target> d;
    d.name_ = name;
    d.target = &target;
    return d;
}

template <typename Target>
inline detail::OptInt<Target> optInt(Target &target, keel::StringRef name,
                                     keel::f64 minVal) noexcept
{
    detail::OptInt<Target> d;
    d.name_ = name;
    d.target = &target;
    d.hasMin = true;
    d.minVal = minVal;
    return d;
}

template <typename Target>
inline detail::OptInt<Target> optInt(Target &target, keel::StringRef name,
                                     keel::f64 minVal, keel::f64 maxVal) noexcept
{
    detail::OptInt<Target> d;
    d.name_ = name;
    d.target = &target;
    d.hasMin = true;
    d.hasMax = true;
    d.minVal = minVal;
    d.maxVal = maxVal;
    return d;
}

template <typename Target>
inline detail::OptSize<Target> optSize(Target &target, keel::StringRef name) noexcept
{
    detail::OptSize<Target> d;
    d.name_ = name;
    d.target = &target;
    return d;
}

template <typename Target>
inline detail::OptSize<Target> optSize(Target &target, keel::StringRef name,
                                       keel::f64 minVal) noexcept
{
    detail::OptSize<Target> d;
    d.name_ = name;
    d.target = &target;
    d.hasMin = true;
    d.minVal = minVal;
    return d;
}

template <typename Target>
inline detail::OptSize<Target> optSize(Target &target, keel::StringRef name,
                                       keel::f64 minVal, keel::f64 maxVal) noexcept
{
    detail::OptSize<Target> d;
    d.name_ = name;
    d.target = &target;
    d.hasMin = true;
    d.hasMax = true;
    d.minVal = minVal;
    d.maxVal = maxVal;
    return d;
}

template <typename Target>
inline detail::OptReal<Target> optReal(Target &target, keel::StringRef name) noexcept
{
    detail::OptReal<Target> d;
    d.name_ = name;
    d.target = &target;
    return d;
}

template <typename Target>
inline detail::OptReal<Target> optReal(Target &target, keel::StringRef name,
                                       keel::f64 minVal, keel::f64 maxVal,
                                       bool minInclusive = true,
                                       bool maxInclusive = true) noexcept
{
    detail::OptReal<Target> d;
    d.name_ = name;
    d.target = &target;
    d.hasMin = true;
    d.hasMax = true;
    d.minVal = minVal;
    d.maxVal = maxVal;
    d.minInc = minInclusive;
    d.maxInc = maxInclusive;
    return d;
}

template <typename Target>
inline detail::OptBool<Target> optBool(Target &target, keel::StringRef name) noexcept
{
    detail::OptBool<Target> d;
    d.name_ = name;
    d.target = &target;
    return d;
}

template <typename Target>
inline detail::OptString<Target> optString(Target &target, keel::StringRef name) noexcept
{
    detail::OptString<Target> d;
    d.name_ = name;
    d.target = &target;
    return d;
}

template <typename E, keel::usize N>
inline detail::OptEnum<E, E, N> optEnum(E &target, keel::StringRef name,
                                        const EnumChoice<E> (&choices)[N]) noexcept
{
    detail::OptEnum<E, E, N> d;
    d.name_ = name;
    d.target = &target;
    d.choices = &choices;
    return d;
}

template <typename E, keel::usize N>
inline detail::OptEnum<E, keel::Optional<E>, N> optEnum(keel::Optional<E> &target,
                                                        keel::StringRef name,
                                                        const EnumChoice<E> (&choices)[N]) noexcept
{
    detail::OptEnum<E, keel::Optional<E>, N> d;
    d.name_ = name;
    d.target = &target;
    d.choices = &choices;
    return d;
}

inline detail::OptPair optPair(keel::f64 &first, keel::f64 &second,
                               keel::StringRef name) noexcept
{
    detail::OptPair d;
    d.name_ = name;
    d.first = &first;
    d.second = &second;
    return d;
}

template <typename Target>
inline detail::OptValue<Target> optValue(Target &target, keel::StringRef name) noexcept
{
    detail::OptValue<Target> d;
    d.name_ = name;
    d.target = &target;
    return d;
}

inline detail::OptFlag optFlag(bool &target, keel::StringRef name) noexcept
{
    detail::OptFlag d;
    d.name_ = name;
    d.target = &target;
    return d;
}

template <typename Fn>
inline detail::OptCustom<Fn> optCustom(keel::StringRef name, Fn &&callback)
{
    detail::OptCustom<Fn> d{{name, {}, {}, nullptr, true}, keel::forward<Fn>(callback)};
    return d;
}

// ============================================================
// ArgParser
// ============================================================

class ArgParser {
public:
    ArgParser(keel::ArrayRef<Value> args, keel::StringRef fn,
              keel::usize firstArgPos = 1u) noexcept
        : m_args(args), m_fn(fn), m_firstArgPos(firstArgPos), m_end(args.size())
    {
    }

    [[nodiscard]] bool atEnd() const noexcept { return m_pos >= m_end; }
    [[nodiscard]] bool hasMore() const noexcept { return m_pos < m_end; }
    [[nodiscard]] keel::usize pos() const noexcept { return m_pos; }
    [[nodiscard]] keel::usize remaining() const noexcept
    {
        return atEnd() ? 0u : (m_end - m_pos);
    }

    [[nodiscard]] keel::i32 argPos(keel::usize idx) const noexcept
    {
        return keel::as<keel::i32>(m_firstArgPos + idx);
    }

    [[nodiscard]] keel::i32 currentArgPos() const noexcept
    {
        return argPos(m_pos);
    }

    [[nodiscard]] keel::i32 backArgPos() const noexcept
    {
        return argPos(m_end - 1u);
    }

    [[nodiscard]] const Value &peek() const noexcept { return m_args[m_pos]; }
    [[nodiscard]] const Value &peekBack() const noexcept { return m_args[m_end - 1u]; }

    ArgParser &allowPrefix(bool enable = true) noexcept
    {
        m_allowPrefix = enable;
        return *this;
    }

    ArgParser &allowStruct(bool enable = true) noexcept
    {
        m_allowStruct = enable;
        return *this;
    }

    ArgParser &unknownTag(keel::StringRef tag) noexcept
    {
        m_unknownTag = tag;
        return *this;
    }

    // Consume an optional trailing text choice from the right end of [m_pos, m_end).
    // If the trailing argument is text, validates it strictly and shrinks m_end; if non-text, no-op.
    template <typename E, typename Target, keel::usize M>
    bool consumeTrailingEnum(Target &target, const EnumChoice<E> (&choices)[M],
                             keel::StringRef argName, keel::StringRef overrideTag = {},
                             bool allowValuePrefix = true)
    {
        if (atEnd())
            return false;
        const Value &last = peekBack();
        if (!last.isChar() && !last.isString())
            return false;
        detail::applyEnumChoice(target, choices, last, backArgPos(), argName, m_fn,
                                overrideTag, allowValuePrefix);
        --m_end;
        return true;
    }

    void expectEnd(keel::StringRef overrideTag = {}) const
    {
        if (hasMore()) {
            detail::fail(keel::format_small<192>(
                             "{}: unexpected argument at position {}.",
                             m_fn, currentArgPos()),
                         m_fn, detail::makeTag(m_fn, "TooManyInputs", overrideTag));
        }
    }

    // Consume an optional leading non-text, non-struct value as a real scalar.
    bool optionalPositionalReal(keel::f64 &target, keel::StringRef argName)
    {
        if (atEnd() || isTextScalar(peek()) || peek().isStruct())
            return false;
        target = expectedReal(peek(), currentArgPos(), argName, m_fn);
        ++m_pos;
        return true;
    }

    bool optionalPositionalReal(keel::Optional<keel::f64> &target, keel::StringRef argName)
    {
        keel::f64 tmp = 0.0;
        if (!optionalPositionalReal(tmp, argName))
            return false;
        target = tmp;
        return true;
    }

    // Consume an optional leading non-text, non-struct positional argument as-is.
    const Value *consumePositionalNonText() noexcept
    {
        if (atEnd() || isTextScalar(peek()) || peek().isStruct())
            return nullptr;
        return &m_args[m_pos++];
    }

    // Match an optional leading positional text choice; returns false without advancing if unmatched.
    template <typename E, keel::usize N>
    bool tryPositionalEnum(E &target, const EnumChoice<E> (&choices)[N],
                           keel::StringRef argName = {}, bool allowPrefixMatch = true)
    {
        if (atEnd() || !isTextScalar(peek()))
            return false;
        const keel::StringRef sr = peek().asStringRef();
        for (keel::usize i = 0u; i < N; ++i) {
            if (choices[i].name.equals_ignore_ascii_case(sr)) {
                target = choices[i].value;
                ++m_pos;
                return true;
            }
        }
        if (allowPrefixMatch && !sr.empty()) {
            keel::i32 hit = -1;
            for (keel::usize i = 0u; i < N; ++i) {
                const keel::StringRef cand = choices[i].name;
                if (cand.size() >= sr.size()
                    && cand.substr(0u, sr.size()).equals_ignore_ascii_case(sr)) {
                    if (hit >= 0) {
                        const keel::StringRef label = argName.empty() ? keel::StringRef("option") : argName;
                        detail::fail(keel::format_small<192>(
                                         "{}: input {} ({}) value '{}' is ambiguous.",
                                         m_fn, currentArgPos(), label, sr),
                                     m_fn, keel::format_small<96>("numkit:{}:AmbiguousOption", m_fn));
                    }
                    hit = keel::as<keel::i32>(i);
                }
            }
            if (hit >= 0) {
                target = choices[keel::as<keel::usize>(hit)].value;
                ++m_pos;
                return true;
            }
        }
        return false;
    }

    // Consume zero or more leading scalar struct arguments (for options builders like odeset/optimset).
    template <typename Fn>
    void consumeLeadingStructs(Fn &&onStruct)
    {
        while (hasMore() && peek().isStruct()) {
            if (peek().numel() != 1u) {
                detail::fail(keel::format_small<192>(
                                 "{}: options structure at argument {} must be a scalar 1x1 struct (argument is {}).",
                                 m_fn, currentArgPos(), detail::dimsStr(peek())),
                             m_fn, keel::format_small<96>("numkit:{}:badStruct", m_fn));
            }
            if constexpr (requires { onStruct(peek(), currentArgPos()); }) {
                onStruct(peek(), currentArgPos());
            } else {
                onStruct(peek());
            }
            ++m_pos;
        }
    }

    // Walk remaining Name-Value pairs dynamically (for dynamic structs like odeset/optimset).
    template <typename Fn>
    void forEachRawNvPair(Fn &&onPair, keel::StringRef badKeyTag = {},
                          keel::StringRef unpairedTag = {})
    {
        while (hasMore()) {
            if (!isTextScalar(peek())) {
                detail::fail(keel::format_small<192>(
                                 "{}: expected a string parameter name at argument {}.",
                                 m_fn, currentArgPos()),
                             m_fn, detail::makeTag(m_fn, "nvMismatch", badKeyTag));
            }
            if (m_pos + 1u >= m_end) {
                detail::fail(keel::format_small<192>(
                                 "{}: parameter name '{}' at argument {} is missing a value.",
                                 m_fn, peek().asStringRef(), currentArgPos()),
                             m_fn, detail::makeTag(m_fn, "nvMismatch", unpairedTag));
            }
            const keel::StringRef key = m_args[m_pos].asStringRef();
            const Value &val = m_args[m_pos + 1u];
            const keel::i32 keyPos = argPos(m_pos);
            const keel::i32 valPos = argPos(m_pos + 1u);
            if constexpr (requires { onPair(key, val, keyPos, valPos); }) {
                onPair(key, val, keyPos, valPos);
            } else {
                onPair(key, val);
            }
            m_pos += 2u;
        }
    }

    // Parse remaining arguments against declarative option descriptors.
    template <typename... Opts>
    void parse(Opts &&... opts)
    {
        while (hasMore()) {
            if (m_allowStruct && peek().isStruct()) {
                if (peek().numel() != 1u) {
                    detail::fail(keel::format_small<192>(
                                     "{}: options structure at argument {} must be a 1x1 struct (argument is {}).",
                                     m_fn, currentArgPos(), detail::dimsStr(peek())),
                                 m_fn, keel::format_small<96>("numkit:{}:badStruct", m_fn));
                }
                const Value &st = peek();
                const keel::i32 stPos = currentArgPos();
                for (const auto &fname : structs::fieldNamesInOrder(st)) {
                    dispatchKey(fname.as_ref(), stPos,
                                [&](const auto &opt) {
                                    opt.apply(structs::field(st, fname), stPos, m_fn);
                                },
                                opts...);
                }
                ++m_pos;
                continue;
            }

            if (!isTextScalar(peek())) {
                detail::fail(keel::format_small<192>(
                                 "{}: expected a parameter name at argument {} (unmatched value in the name-value list).",
                                 m_fn, currentArgPos()),
                             m_fn, keel::format_small<96>("numkit:{}:nvMismatch", m_fn));
            }

            const keel::StringRef key = peek().asStringRef();
            dispatchKey(key, currentArgPos(),
                        [&](const auto &opt) {
                            using OptT = keel::RemoveCvRef<decltype(opt)>;
                            if constexpr (!OptT::kTakesValue) {
                                opt.applyFlag();
                                ++m_pos;
                            } else {
                                if (m_pos + 1u >= m_end) {
                                    detail::fail(keel::format_small<192>(
                                                     "{}: each parameter name needs a value (unmatched '{}' at argument {}).",
                                                     m_fn, key, currentArgPos()),
                                                 m_fn, keel::format_small<96>("numkit:{}:nvMismatch", m_fn));
                                }
                                opt.apply(m_args[m_pos + 1u], argPos(m_pos + 1u), m_fn);
                                m_pos += 2u;
                            }
                        },
                        opts...);
        }
    }

private:
    template <typename Opt>
    static keel::i32 matchKey(const Opt &opt, keel::StringRef key) noexcept
    {
        if (opt.name_.equals_ignore_ascii_case(key))
            return 2;
        if (!opt.alias_.empty() && opt.alias_.equals_ignore_ascii_case(key))
            return 2;
        if (!opt.prefix_ || key.empty())
            return 0;
        if (opt.name_.size() >= key.size()
            && opt.name_.substr(0u, key.size()).equals_ignore_ascii_case(key))
            return 1;
        if (!opt.alias_.empty() && opt.alias_.size() >= key.size()
            && opt.alias_.substr(0u, key.size()).equals_ignore_ascii_case(key))
            return 1;
        return 0;
    }

    template <typename HitFn, typename... Opts>
    void dispatchKey(keel::StringRef key, keel::i32 /*keyPos*/, HitFn &&onHit, Opts &... opts) const
    {
        bool matched = false;
        auto tryExact = [&](auto &opt) {
            if (!matched && matchKey(opt, key) == 2) {
                matched = true;
                onHit(opt);
            }
        };
        (tryExact(opts), ...);
        if (matched)
            return;

        if (m_allowPrefix) {
            keel::usize hits = 0u;
            auto countPrefix = [&](const auto &opt) {
                if (matchKey(opt, key) == 1)
                    ++hits;
            };
            (countPrefix(opts), ...);
            if (hits == 1u) {
                bool applied = false;
                auto applyPrefix = [&](auto &opt) {
                    if (!applied && matchKey(opt, key) == 1) {
                        applied = true;
                        onHit(opt);
                    }
                };
                (applyPrefix(opts), ...);
                return;
            }
            if (hits > 1u) {
                detail::fail(keel::format_small<192>(
                                 "{}: ambiguous parameter name '{}' (matches {} options).",
                                 m_fn, key, hits),
                             m_fn, keel::format_small<96>("numkit:{}:AmbiguousParameter", m_fn));
            }
        }

        detail::fail(keel::format_small<192>(
                         "{}: unrecognized parameter name '{}'.", m_fn, key),
                     m_fn, detail::makeTag(m_fn, "UnknownParameter", m_unknownTag));
    }

    keel::ArrayRef<Value> m_args;
    keel::StringRef m_fn;
    keel::usize m_firstArgPos = 1u;
    keel::usize m_pos = 0u;
    keel::usize m_end = 0u;
    bool m_allowPrefix = true;
    bool m_allowStruct = false;
    keel::StringRef m_unknownTag;
};

// ============================================================
// SlotParser — zero-copy fixed-slot positional parser.
// ============================================================

template <keel::usize N>
class SlotParser {
public:
    static_assert(N > 0u, "SlotParser requires at least one slot");

    template <typename... Values>
        requires (sizeof...(Values) == N) && (keel::IsSame<Values, Value> && ...)
    SlotParser(keel::StringRef fn, keel::usize firstArgPos, const Values &... vals) noexcept
        : m_slots{&vals...}, m_fn(fn), m_firstArgPos(firstArgPos)
    {
        while (m_end > 0u && m_slots[m_end - 1u]->isUnset())
            --m_end;
    }

    SlotParser(const SlotParser &) = delete;
    SlotParser &operator=(const SlotParser &) = delete;
    SlotParser(SlotParser &&) = delete;
    SlotParser &operator=(SlotParser &&) = delete;

    [[nodiscard]] bool atEnd() const noexcept { return m_pos >= m_end; }
    [[nodiscard]] bool hasMore() const noexcept { return m_pos < m_end; }
    [[nodiscard]] keel::usize pos() const noexcept { return m_pos; }
    [[nodiscard]] keel::usize remaining() const noexcept
    {
        return atEnd() ? 0u : (m_end - m_pos);
    }

    [[nodiscard]] keel::i32 argPos(keel::usize idx) const noexcept
    {
        return keel::as<keel::i32>(m_firstArgPos + idx);
    }

    [[nodiscard]] keel::i32 currentArgPos() const noexcept
    {
        return argPos(m_pos);
    }

    [[nodiscard]] keel::i32 backArgPos() const noexcept
    {
        return argPos(m_end - 1u);
    }

    [[nodiscard]] const Value &peek() const noexcept { return *m_slots[m_pos]; }
    [[nodiscard]] const Value *peekPtr() const noexcept { return m_slots[m_pos]; }
    [[nodiscard]] const Value &peekBack() const noexcept { return *m_slots[m_end - 1u]; }

    // If the trailing active slot is text, validate it as an enum choice and consume from the right.
    template <typename E, typename Target, keel::usize M>
    bool consumeTrailingEnum(Target &target, const EnumChoice<E> (&choices)[M],
                             keel::StringRef argName, keel::StringRef overrideTag = {},
                             bool allowValuePrefix = true)
    {
        if (atEnd())
            return false;
        const Value &last = peekBack();
        if (!last.isChar() && !last.isString())
            return false;
        detail::applyEnumChoice(target, choices, last, backArgPos(), argName, m_fn,
                                overrideTag, allowValuePrefix);
        --m_end;
        return true;
    }

    // Consume the next slot; returns nullptr when at end, unset, or (optionally) empty [].
    const Value *consumeIfPresent(bool treatEmptyAsOmitted = true) noexcept
    {
        if (atEnd())
            return nullptr;
        const Value *v = m_slots[m_pos++];
        if (v->isUnset() || (treatEmptyAsOmitted && v->isEmpty()))
            return nullptr;
        return v;
    }

    template <typename Target>
    bool optionalInt(Target &target, keel::StringRef argName,
                     keel::StringRef overrideTag = {}, bool allowEmpty = true)
    {
        const Value *v = consumeIfPresent(allowEmpty);
        if (!v)
            return false;
        optInt(target, argName).tag(overrideTag).apply(*v, argPos(m_pos - 1u), m_fn);
        return true;
    }

    template <typename Target>
    bool optionalInt(Target &target, keel::StringRef argName, keel::f64 minVal,
                     keel::StringRef overrideTag = {}, bool allowEmpty = true)
    {
        const Value *v = consumeIfPresent(allowEmpty);
        if (!v)
            return false;
        optInt(target, argName, minVal).tag(overrideTag).apply(*v, argPos(m_pos - 1u), m_fn);
        return true;
    }

    template <typename Target>
    bool optionalInt(Target &target, keel::StringRef argName, keel::f64 minVal, keel::f64 maxVal,
                     keel::StringRef overrideTag = {}, bool allowEmpty = true)
    {
        const Value *v = consumeIfPresent(allowEmpty);
        if (!v)
            return false;
        optInt(target, argName, minVal, maxVal).tag(overrideTag).apply(*v, argPos(m_pos - 1u), m_fn);
        return true;
    }

    template <typename Target>
    bool optionalSize(Target &target, keel::StringRef argName,
                      keel::StringRef overrideTag = {}, bool allowEmpty = true)
    {
        const Value *v = consumeIfPresent(allowEmpty);
        if (!v)
            return false;
        optSize(target, argName).tag(overrideTag).apply(*v, argPos(m_pos - 1u), m_fn);
        return true;
    }

    template <typename Target>
    bool optionalSize(Target &target, keel::StringRef argName, keel::f64 minVal,
                      keel::StringRef overrideTag = {}, bool allowEmpty = true)
    {
        const Value *v = consumeIfPresent(allowEmpty);
        if (!v)
            return false;
        optSize(target, argName, minVal).tag(overrideTag).apply(*v, argPos(m_pos - 1u), m_fn);
        return true;
    }

    template <typename Target>
    bool optionalSize(Target &target, keel::StringRef argName, keel::f64 minVal, keel::f64 maxVal,
                      keel::StringRef overrideTag = {}, bool allowEmpty = true)
    {
        const Value *v = consumeIfPresent(allowEmpty);
        if (!v)
            return false;
        optSize(target, argName, minVal, maxVal).tag(overrideTag).apply(*v, argPos(m_pos - 1u), m_fn);
        return true;
    }

    template <typename Target>
    bool optionalReal(Target &target, keel::StringRef argName,
                      keel::StringRef overrideTag = {}, bool allowEmpty = true)
    {
        const Value *v = consumeIfPresent(allowEmpty);
        if (!v)
            return false;
        optReal(target, argName).tag(overrideTag).apply(*v, argPos(m_pos - 1u), m_fn);
        return true;
    }

    template <typename Target>
    bool optionalReal(Target &target, keel::StringRef argName, keel::f64 minVal, keel::f64 maxVal,
                      bool minInclusive = true, bool maxInclusive = true,
                      keel::StringRef overrideTag = {}, bool allowEmpty = true)
    {
        const Value *v = consumeIfPresent(allowEmpty);
        if (!v)
            return false;
        optReal(target, argName, minVal, maxVal, minInclusive, maxInclusive)
            .tag(overrideTag).apply(*v, argPos(m_pos - 1u), m_fn);
        return true;
    }

    void expectEnd(keel::StringRef overrideTag = {}) const
    {
        if (hasMore()) {
            detail::fail(keel::format_small<192>(
                             "{}: unexpected argument at position {}.",
                             m_fn, currentArgPos()),
                         m_fn, detail::makeTag(m_fn, "TooManyInputs", overrideTag));
        }
    }

private:
    const Value *m_slots[N];
    keel::StringRef m_fn;
    keel::usize m_firstArgPos = 1u;
    keel::usize m_pos = 0u;
    keel::usize m_end = N;
};

template <typename... Values>
SlotParser(keel::StringRef, keel::usize, const Values &...) -> SlotParser<sizeof...(Values)>;

} // namespace numkit::argcheck
