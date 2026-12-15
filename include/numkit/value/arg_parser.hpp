// include/numkit/value/arg_parser.hpp
//
// numkit::argcheck::ArgParser — declarative, allocation-free Name-Value and
// optional-argument parser with unified numkit-voiced diagnostics.

#pragma once

#include <keel/core.h>
#include <keel/function_ref.h>
#include <keel/number.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::argcheck {

[[nodiscard]] bool isTextScalar(const Value &v) noexcept;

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
inline void writeTarget(T &dst, const U &val) { dst = val; }
template <typename T, typename U>
inline void writeTarget(keel::Optional<T> &dst, const U &val) { dst = val; }

[[nodiscard]] keel::SmallString<96> makeTag(keel::StringRef fn,
                                            keel::StringRef defaultSuffix,
                                            keel::StringRef overrideTag);

[[nodiscard]] bool extractBoolScalar(const Value &val, keel::i32 argNum,
                                     keel::StringRef argName, keel::StringRef fn,
                                     keel::StringRef overrideTag);

[[nodiscard]] keel::f64 validateOptInt(const Value &val, keel::i32 argPos, keel::StringRef name,
                                       keel::StringRef fn, keel::StringRef tag,
                                       bool hasMin, bool hasMax, keel::f64 minVal, keel::f64 maxVal,
                                       keel::f64 typeMin, keel::f64 typeMax);

[[nodiscard]] keel::usize validateOptSize(const Value &val, keel::i32 argPos, keel::StringRef name,
                                          keel::StringRef fn, keel::StringRef tag,
                                          bool hasMin, bool hasMax, keel::f64 minVal, keel::f64 maxVal,
                                          keel::usize typeMax);

[[nodiscard]] keel::f64 validateOptReal(const Value &val, keel::i32 argPos, keel::StringRef name,
                                        keel::StringRef fn, keel::StringRef tag,
                                        bool hasMin, bool hasMax, bool minInc, bool maxInc,
                                        bool requireFinite, keel::f64 minVal, keel::f64 maxVal);

[[nodiscard]] keel::StringRef validateOptString(const Value &val, keel::i32 argPos, keel::StringRef name,
                                                keel::StringRef fn, keel::StringRef tag);

[[nodiscard]] keel::usize matchEnumChoiceIndex(keel::ArrayRef<keel::StringRef> names,
                                               const Value &val, keel::i32 argPos,
                                               keel::StringRef argName, keel::StringRef fn,
                                               keel::StringRef overrideTag, bool prefixValues);

[[nodiscard]] bool tryMatchPositionalEnumIndex(keel::ArrayRef<keel::StringRef> names,
                                               const Value &val, keel::i32 argPos,
                                               keel::StringRef fn, keel::StringRef argName,
                                               bool allowPrefixMatch, keel::usize &outIdx);

[[nodiscard]] keel::i32 matchOptKey(keel::StringRef optName, keel::StringRef optAlias,
                                    bool optPrefix, keel::StringRef key) noexcept;

void checkScalarStruct(const Value &st, keel::i32 stPos, keel::StringRef fn, bool nvContext);
void forEachScalarStructField(const Value &st, keel::i32 stPos, keel::StringRef fn,
                              keel::FunctionRef<void(keel::StringRef, const Value &)> visit);

[[noreturn]] void failTooManyInputs(keel::StringRef fn, keel::i32 argPos, keel::StringRef overrideTag);
[[noreturn]] void failRawNvExpectedKey(keel::StringRef fn, keel::i32 argPos, keel::StringRef tag);
[[noreturn]] void failRawNvMissingVal(keel::StringRef fn, keel::StringRef key,
                                      keel::i32 argPos, keel::StringRef tag);
[[noreturn]] void failNvExpectedKey(keel::StringRef fn, keel::i32 argPos);
[[noreturn]] void failNvUnpairedKey(keel::StringRef fn, keel::StringRef key, keel::i32 argPos);
[[noreturn]] void failAmbiguousParam(keel::StringRef fn, keel::StringRef key, keel::usize hits);
[[noreturn]] void failUnknownParam(keel::StringRef fn, keel::StringRef key, keel::StringRef tag);

template <typename Derived>
struct OptCommon {
    keel::StringRef name_;
    keel::StringRef alias_;
    keel::StringRef tag_;
    bool *seen_ = nullptr;
    bool prefix_ = true;

    constexpr Derived &alias(keel::StringRef a) noexcept { alias_ = a; return static_cast<Derived &>(*this); }
    constexpr Derived &track(bool &flag) noexcept { seen_ = &flag; return static_cast<Derived &>(*this); }
    constexpr Derived &tag(keel::StringRef t) noexcept { tag_ = t; return static_cast<Derived &>(*this); }
    constexpr Derived &allowPrefix(bool b) noexcept { prefix_ = b; return static_cast<Derived &>(*this); }
    void markSeen() const noexcept { if (seen_) *seen_ = true; }
};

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
        const keel::f64 typeMin = keel::as<keel::f64>(keel::Limits<IntType>::kMin);
        const keel::f64 typeMax = (sizeof(IntType) <= 4u)
            ? keel::as<keel::f64>(keel::Limits<IntType>::kMax)
            : 9007199254740991.0;
        const keel::f64 d = validateOptInt(val, argPos, this->name_, fn, this->tag_,
                                           hasMin, hasMax, minVal, maxVal, typeMin, typeMax);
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
        const keel::usize maxAllowed = (sizeof(SizeType) < sizeof(keel::usize))
            ? keel::as<keel::usize>(keel::Limits<SizeType>::kMax)
            : keel::Limits<keel::usize>::kMax;
        const keel::usize sz = validateOptSize(val, argPos, this->name_, fn, this->tag_,
                                               hasMin, hasMax, minVal, maxVal, maxAllowed);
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

    constexpr OptReal &minBound(keel::f64 v, bool inclusive = true) noexcept { hasMin = true; minVal = v; minInc = inclusive; return *this; }
    constexpr OptReal &maxBound(keel::f64 v, bool inclusive = true) noexcept { hasMax = true; maxVal = v; maxInc = inclusive; return *this; }
    constexpr OptReal &allowNonFinite(bool b = true) noexcept { requireFinite = !b; return *this; }

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        const keel::f64 d = validateOptReal(val, argPos, this->name_, fn, this->tag_,
                                            hasMin, hasMax, minInc, maxInc, requireFinite,
                                            minVal, maxVal);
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
        const keel::StringRef sr = validateOptString(val, argPos, this->name_, fn, this->tag_);
        if constexpr (keel::IsSame<Target, keel::String>) target->assign(sr);
        else if constexpr (keel::IsSame<Target, keel::Optional<keel::String>>) *target = keel::String::from(sr);
        else writeTarget(*target, sr);
        this->markSeen();
    }
};

template <typename E, typename Target, keel::usize N>
inline void applyEnumChoice(Target &target, const EnumChoice<E> (&choices)[N],
                            const Value &val, keel::i32 argPos,
                            keel::StringRef argName, keel::StringRef fn,
                            keel::StringRef overrideTag, bool prefixValues)
{
    keel::StringRef names[N];
    for (keel::usize i = 0u; i < N; ++i) names[i] = choices[i].name;
    const keel::usize idx = matchEnumChoiceIndex(
        keel::ArrayRef<keel::StringRef>(names, N), val, argPos, argName, fn, overrideTag, prefixValues);
    writeTarget(target, choices[idx].value);
}

template <typename E, typename Target, keel::usize N>
struct OptEnum : OptCommon<OptEnum<E, Target, N>> {
    static constexpr bool kTakesValue = true;
    Target *target = nullptr;
    const EnumChoice<E> (*choices)[N] = nullptr;
    bool prefixValues = true;

    constexpr OptEnum &allowValuePrefix(bool b) noexcept { prefixValues = b; return *this; }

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

    constexpr OptPair &allowNonFinite(bool b = true) noexcept { requireFinite = !b; return *this; }
    constexpr OptPair &positive() noexcept { requirePositive = true; return *this; }
    constexpr OptPair &nonNegative() noexcept { requireNonNegative = true; return *this; }
    constexpr OptPair &ordered() noexcept { requireOrdered = true; return *this; }

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const;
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

    void applyFlag() const noexcept { *target = true; this->markSeen(); }
    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const;
};

template <typename Fn>
struct OptCustom : OptCommon<OptCustom<Fn>> {
    static constexpr bool kTakesValue = true;
    Fn callback;

    void apply(const Value &val, keel::i32 argPos, keel::StringRef fn) const
    {
        this->markSeen();
        if constexpr (requires { callback(val, argPos, fn); }) callback(val, argPos, fn);
        else if constexpr (requires { callback(val, argPos); }) callback(val, argPos);
        else callback(val);
    }
};

} // namespace detail

// ============================================================
// Descriptor factory functions.
// ============================================================

template <typename Target> inline detail::OptInt<Target> optInt(Target &t, keel::StringRef n) noexcept { detail::OptInt<Target> o; o.name_ = n; o.target = &t; return o; }
template <typename Target> inline detail::OptInt<Target> optInt(Target &t, keel::StringRef n, keel::f64 minV) noexcept { detail::OptInt<Target> o; o.name_ = n; o.target = &t; o.hasMin = true; o.minVal = minV; return o; }
template <typename Target> inline detail::OptInt<Target> optInt(Target &t, keel::StringRef n, keel::f64 minV, keel::f64 maxV) noexcept { detail::OptInt<Target> o; o.name_ = n; o.target = &t; o.hasMin = true; o.hasMax = true; o.minVal = minV; o.maxVal = maxV; return o; }
template <typename Target> inline detail::OptSize<Target> optSize(Target &t, keel::StringRef n) noexcept { detail::OptSize<Target> o; o.name_ = n; o.target = &t; return o; }
template <typename Target> inline detail::OptSize<Target> optSize(Target &t, keel::StringRef n, keel::f64 minV) noexcept { detail::OptSize<Target> o; o.name_ = n; o.target = &t; o.hasMin = true; o.minVal = minV; return o; }
template <typename Target> inline detail::OptSize<Target> optSize(Target &t, keel::StringRef n, keel::f64 minV, keel::f64 maxV) noexcept { detail::OptSize<Target> o; o.name_ = n; o.target = &t; o.hasMin = true; o.hasMax = true; o.minVal = minV; o.maxVal = maxV; return o; }
template <typename Target> inline detail::OptReal<Target> optReal(Target &t, keel::StringRef n) noexcept { detail::OptReal<Target> o; o.name_ = n; o.target = &t; return o; }
template <typename Target> inline detail::OptReal<Target> optReal(Target &t, keel::StringRef n, keel::f64 minV, keel::f64 maxV, bool minInc = true, bool maxInc = true) noexcept {
    detail::OptReal<Target> o; o.name_ = n; o.target = &t; o.hasMin = true; o.hasMax = true; o.minVal = minV; o.maxVal = maxV; o.minInc = minInc; o.maxInc = maxInc; return o;
}
template <typename Target> inline detail::OptBool<Target> optBool(Target &t, keel::StringRef n) noexcept { detail::OptBool<Target> o; o.name_ = n; o.target = &t; return o; }
template <typename Target> inline detail::OptString<Target> optString(Target &t, keel::StringRef n) noexcept { detail::OptString<Target> o; o.name_ = n; o.target = &t; return o; }
template <typename E, keel::usize N> inline detail::OptEnum<E, E, N> optEnum(E &t, keel::StringRef n, const EnumChoice<E> (&c)[N]) noexcept { detail::OptEnum<E, E, N> o; o.name_ = n; o.target = &t; o.choices = &c; return o; }
template <typename E, keel::usize N> inline detail::OptEnum<E, keel::Optional<E>, N> optEnum(keel::Optional<E> &t, keel::StringRef n, const EnumChoice<E> (&c)[N]) noexcept {
    detail::OptEnum<E, keel::Optional<E>, N> o; o.name_ = n; o.target = &t; o.choices = &c; return o;
}
inline detail::OptPair optPair(keel::f64 &a, keel::f64 &b, keel::StringRef n) noexcept { detail::OptPair o; o.name_ = n; o.first = &a; o.second = &b; return o; }
template <typename Target> inline detail::OptValue<Target> optValue(Target &t, keel::StringRef n) noexcept { detail::OptValue<Target> o; o.name_ = n; o.target = &t; return o; }
inline detail::OptFlag optFlag(bool &t, keel::StringRef n) noexcept { detail::OptFlag o; o.name_ = n; o.target = &t; return o; }
template <typename Fn> inline detail::OptCustom<Fn> optCustom(keel::StringRef n, Fn &&cb) { return detail::OptCustom<Fn>{{n, {}, {}, nullptr, true}, keel::forward<Fn>(cb)}; }

// ============================================================
// ArgParser — zero-allocation cursor parser for Name-Value / flags.
// ============================================================

class ArgParser {
public:
    ArgParser(keel::ArrayRef<Value> args, keel::StringRef fn, keel::usize firstArgPos = 1u) noexcept
        : m_args(args), m_fn(fn), m_firstArgPos(firstArgPos), m_end(args.size())
    {}

    [[nodiscard]] bool atEnd() const noexcept { return m_pos >= m_end; }
    [[nodiscard]] bool hasMore() const noexcept { return m_pos < m_end; }
    [[nodiscard]] keel::usize pos() const noexcept { return m_pos; }
    [[nodiscard]] keel::usize remaining() const noexcept { return atEnd() ? 0u : (m_end - m_pos); }
    [[nodiscard]] keel::i32 argPos(keel::usize idx) const noexcept { return keel::as<keel::i32>(m_firstArgPos + idx); }
    [[nodiscard]] keel::i32 currentArgPos() const noexcept { return argPos(m_pos); }
    [[nodiscard]] keel::i32 backArgPos() const noexcept { return argPos(m_end - 1u); }
    [[nodiscard]] const Value &peek() const noexcept { return m_args[m_pos]; }
    [[nodiscard]] const Value &peekBack() const noexcept { return m_args[m_end - 1u]; }

    ArgParser &allowPrefix(bool enable = true) noexcept { m_allowPrefix = enable; return *this; }
    ArgParser &allowStruct(bool enable = true) noexcept { m_allowStruct = enable; return *this; }
    ArgParser &unknownTag(keel::StringRef tag) noexcept { m_unknownTag = tag; return *this; }

    template <typename E, typename Target, keel::usize M>
    bool consumeTrailingEnum(Target &target, const EnumChoice<E> (&choices)[M],
                             keel::StringRef argName, keel::StringRef overrideTag = {},
                             bool allowValuePrefix = true)
    {
        if (atEnd()) return false;
        const Value &last = peekBack();
        if (!last.isChar() && !last.isString()) return false;
        detail::applyEnumChoice(target, choices, last, backArgPos(), argName, m_fn,
                                overrideTag, allowValuePrefix);
        --m_end;
        return true;
    }

    void expectEnd(keel::StringRef overrideTag = {}) const;
    bool optionalPositionalReal(keel::f64 &target, keel::StringRef argName);
    bool optionalPositionalReal(keel::Optional<keel::f64> &target, keel::StringRef argName);

    const Value *consumePositionalNonText() noexcept
    {
        if (atEnd() || isTextScalar(peek()) || peek().isStruct()) return nullptr;
        return &m_args[m_pos++];
    }

    template <typename E, keel::usize N>
    bool tryPositionalEnum(E &target, const EnumChoice<E> (&choices)[N],
                           keel::StringRef argName = {}, bool allowPrefixMatch = true)
    {
        if (atEnd()) return false;
        keel::StringRef names[N];
        for (keel::usize i = 0u; i < N; ++i) names[i] = choices[i].name;
        keel::usize hit = 0u;
        if (!detail::tryMatchPositionalEnumIndex(keel::ArrayRef<keel::StringRef>(names, N),
                                                 peek(), currentArgPos(), m_fn, argName,
                                                 allowPrefixMatch, hit))
            return false;
        target = choices[hit].value;
        ++m_pos;
        return true;
    }

    template <typename Fn>
    void consumeLeadingStructs(Fn &&onStruct)
    {
        while (hasMore() && peek().isStruct()) {
            const Value &st = peek();
            const keel::i32 pos = currentArgPos();
            detail::checkScalarStruct(st, pos, m_fn, /*nvContext=*/false);
            ++m_pos;
            if constexpr (requires { onStruct(st, pos); }) onStruct(st, pos);
            else onStruct(st);
        }
    }

    template <typename Fn>
    void forEachRawNvPair(Fn &&onPair, keel::StringRef badKeyTag = {}, keel::StringRef unpairedTag = {})
    {
        while (hasMore()) {
            if (!isTextScalar(peek()))
                detail::failRawNvExpectedKey(m_fn, currentArgPos(), badKeyTag);
            if (m_pos + 1u >= m_end)
                detail::failRawNvMissingVal(m_fn, peek().asStringRef(), currentArgPos(), unpairedTag);
            const keel::StringRef key = m_args[m_pos].asStringRef();
            const Value &val = m_args[m_pos + 1u];
            const keel::i32 keyPos = argPos(m_pos);
            const keel::i32 valPos = argPos(m_pos + 1u);
            m_pos += 2u;
            if constexpr (requires { onPair(key, val, keyPos, valPos); }) onPair(key, val, keyPos, valPos);
            else onPair(key, val);
        }
    }

    template <typename... Opts>
    void parse(Opts &&... opts)
    {
        while (hasMore()) {
            if (m_allowStruct && peek().isStruct()) {
                const Value &st = peek();
                const keel::i32 stPos = currentArgPos();
                ++m_pos;
                detail::forEachScalarStructField(st, stPos, m_fn,
                    [&](keel::StringRef fname, const Value &fval) {
                        dispatchKey(fname, stPos,
                                    [&](const auto &opt) { opt.apply(fval, stPos, m_fn); },
                                    opts...);
                    });
                continue;
            }
            if (!isTextScalar(peek()))
                detail::failNvExpectedKey(m_fn, currentArgPos());
            const keel::StringRef key = peek().asStringRef();
            dispatchKey(key, currentArgPos(),
                        [&](const auto &opt) {
                            using OptT = keel::RemoveCvRef<decltype(opt)>;
                            if constexpr (!OptT::kTakesValue) {
                                ++m_pos;
                                opt.applyFlag();
                            } else {
                                if (m_pos + 1u >= m_end)
                                    detail::failNvUnpairedKey(m_fn, key, currentArgPos());
                                const keel::usize valIdx = m_pos + 1u;
                                m_pos += 2u;
                                opt.apply(m_args[valIdx], argPos(valIdx), m_fn);
                            }
                        },
                        opts...);
        }
    }

private:
    template <typename Opt>
    static keel::i32 matchKey(const Opt &opt, keel::StringRef key) noexcept
    {
        return detail::matchOptKey(opt.name_, opt.alias_, opt.prefix_, key);
    }

    template <typename HitFn, typename... Opts>
    void dispatchKey(keel::StringRef key, keel::i32 /*keyPos*/, HitFn &&onHit, Opts &... opts) const
    {
        bool matched = false;
        auto tryExact = [&](auto &opt) {
            if (!matched && matchKey(opt, key) == 2) { matched = true; onHit(opt); }
        };
        (tryExact(opts), ...);
        if (matched) return;

        if (m_allowPrefix) {
            keel::usize hits = 0u;
            auto countPrefix = [&](const auto &opt) { if (matchKey(opt, key) == 1) ++hits; };
            (countPrefix(opts), ...);
            if (hits == 1u) {
                bool applied = false;
                auto applyPrefix = [&](auto &opt) {
                    if (!applied && matchKey(opt, key) == 1) { applied = true; onHit(opt); }
                };
                (applyPrefix(opts), ...);
                return;
            }
            if (hits > 1u) detail::failAmbiguousParam(m_fn, key, hits);
        }
        detail::failUnknownParam(m_fn, key, m_unknownTag);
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
        while (m_end > 0u && m_slots[m_end - 1u]->isUnset()) --m_end;
    }

    SlotParser(const SlotParser &) = delete;
    SlotParser &operator=(const SlotParser &) = delete;

    [[nodiscard]] bool atEnd() const noexcept { return m_pos >= m_end; }
    [[nodiscard]] bool hasMore() const noexcept { return m_pos < m_end; }
    [[nodiscard]] keel::usize pos() const noexcept { return m_pos; }
    [[nodiscard]] keel::usize remaining() const noexcept { return atEnd() ? 0u : (m_end - m_pos); }
    [[nodiscard]] keel::i32 argPos(keel::usize idx) const noexcept { return keel::as<keel::i32>(m_firstArgPos + idx); }
    [[nodiscard]] keel::i32 currentArgPos() const noexcept { return argPos(m_pos); }
    [[nodiscard]] keel::i32 backArgPos() const noexcept { return argPos(m_end - 1u); }
    [[nodiscard]] const Value &peek() const noexcept { return *m_slots[m_pos]; }
    [[nodiscard]] const Value *peekPtr() const noexcept { return m_slots[m_pos]; }
    [[nodiscard]] const Value &peekBack() const noexcept { return *m_slots[m_end - 1u]; }

    template <typename E, typename Target, keel::usize M>
    bool consumeTrailingEnum(Target &target, const EnumChoice<E> (&choices)[M],
                             keel::StringRef argName, keel::StringRef overrideTag = {},
                             bool allowValuePrefix = true)
    {
        if (atEnd()) return false;
        const Value &last = peekBack();
        if (!last.isChar() && !last.isString()) return false;
        detail::applyEnumChoice(target, choices, last, backArgPos(), argName, m_fn,
                                overrideTag, allowValuePrefix);
        --m_end;
        return true;
    }

    const Value *consumeIfPresent(bool treatEmptyAsOmitted = true) noexcept
    {
        if (atEnd()) return nullptr;
        const Value *v = m_slots[m_pos++];
        if (v->isUnset() || (treatEmptyAsOmitted && v->isEmpty())) return nullptr;
        return v;
    }

    template <typename Target> bool optionalInt(Target &t, keel::StringRef a, keel::StringRef tag = {}, bool allowEmpty = true) { return applySlotOpt(allowEmpty, optInt(t, a).tag(tag)); }
    template <typename Target> bool optionalInt(Target &t, keel::StringRef a, keel::f64 minV, keel::StringRef tag = {}, bool allowEmpty = true) { return applySlotOpt(allowEmpty, optInt(t, a, minV).tag(tag)); }
    template <typename Target> bool optionalInt(Target &t, keel::StringRef a, keel::f64 minV, keel::f64 maxV, keel::StringRef tag = {}, bool allowEmpty = true) { return applySlotOpt(allowEmpty, optInt(t, a, minV, maxV).tag(tag)); }
    template <typename Target> bool optionalSize(Target &t, keel::StringRef a, keel::StringRef tag = {}, bool allowEmpty = true) { return applySlotOpt(allowEmpty, optSize(t, a).tag(tag)); }
    template <typename Target> bool optionalSize(Target &t, keel::StringRef a, keel::f64 minV, keel::StringRef tag = {}, bool allowEmpty = true) { return applySlotOpt(allowEmpty, optSize(t, a, minV).tag(tag)); }
    template <typename Target> bool optionalSize(Target &t, keel::StringRef a, keel::f64 minV, keel::f64 maxV, keel::StringRef tag = {}, bool allowEmpty = true) { return applySlotOpt(allowEmpty, optSize(t, a, minV, maxV).tag(tag)); }
    template <typename Target> bool optionalReal(Target &t, keel::StringRef a, keel::StringRef tag = {}, bool allowEmpty = true) { return applySlotOpt(allowEmpty, optReal(t, a).tag(tag)); }
    template <typename Target> bool optionalReal(Target &t, keel::StringRef a, keel::f64 minV, keel::f64 maxV, bool minInc = true, bool maxInc = true, keel::StringRef tag = {}, bool allowEmpty = true) {
        return applySlotOpt(allowEmpty, optReal(t, a, minV, maxV, minInc, maxInc).tag(tag));
    }

    void expectEnd(keel::StringRef overrideTag = {}) const
    {
        if (hasMore()) detail::failTooManyInputs(m_fn, currentArgPos(), overrideTag);
    }

private:
    template <typename Opt>
    bool applySlotOpt(bool allowEmpty, Opt &&opt)
    {
        const Value *v = consumeIfPresent(allowEmpty);
        if (!v) return false;
        opt.apply(*v, argPos(m_pos - 1u), m_fn);
        return true;
    }
    const Value *m_slots[N];
    keel::StringRef m_fn;
    keel::usize m_firstArgPos = 1u;
    keel::usize m_pos = 0u;
    keel::usize m_end = N;
};

template <typename... Values>
SlotParser(keel::StringRef, keel::usize, const Values &...) -> SlotParser<sizeof...(Values)>;

} // namespace numkit::argcheck
