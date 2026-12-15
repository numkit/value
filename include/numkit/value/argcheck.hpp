// include/numkit/value/argcheck.hpp
//
// numkit::argcheck — engine-free argument-validation primitives with
// numkit-voiced diagnostics.

#pragma once

#include <initializer_list>

#include <keel/array.h>
#include <keel/core.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/error.hpp>
#include <numkit/value/index.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::argcheck {

namespace detail {

[[noreturn]] void fail(keel::StringRef msg, keel::StringRef fn, keel::StringRef id);
[[nodiscard]] keel::FixedString<64> num(keel::f64 v) noexcept;
[[nodiscard]] keel::SmallString<64> dimsStr(const Value &v);
[[noreturn]] void failNvOddTail(keel::StringRef fn);
[[noreturn]] void failNvExpectedName(keel::StringRef fn);
[[noreturn]] void failNvUnknown(keel::StringRef fn, keel::StringRef name, keel::StringRef tag);

} // namespace detail

// ============================================================
// Arity, size, real-scalar, dimension, and length checks.
// ============================================================
void checkNargin(keel::usize actual, keel::usize minArgs, keel::StringRef fn);
void checkNargin(keel::usize actual, keel::usize minArgs, keel::usize maxArgs, keel::StringRef fn);
void checkNargout(keel::usize actual, keel::usize maxOuts, keel::StringRef fn);

[[nodiscard]] keel::usize arrayDim(keel::f64 d, keel::StringRef fn);
void arrayDimReal(const Value &v, keel::StringRef fn);
[[nodiscard]] keel::usize arrayDim(const Value &v, keel::StringRef fn);

void reshapeSizeReal(const Value &v, keel::StringRef fn);
[[nodiscard]] keel::f64 reshapeSizeArg(const Value &v, keel::StringRef fn);
[[nodiscard]] keel::usize reshapeSize(keel::f64 d, keel::StringRef fn);

[[nodiscard]] keel::f64 expectedReal(const Value &v, keel::i32 argNum,
                                     keel::StringRef argName, keel::StringRef fn);
void expectedPositive(keel::f64 v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn);

[[nodiscard]] keel::i32 dimArg(keel::f64 d, keel::StringRef fn);
[[nodiscard]] keel::i32 dimArg(const Value &v, keel::StringRef fn);

[[nodiscard]] keel::i32 expectedInteger(keel::f64 v, keel::i32 argNum,
                                        keel::StringRef argName, keel::StringRef fn);
void expectedNonNegative(keel::f64 v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn);
void expectedFlag01(keel::f64 v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn);
[[nodiscard]] keel::i32 expectedPositiveInteger(keel::f64 v, keel::i32 argNum,
                                                keel::StringRef argName, keel::StringRef fn);
void expectedBetween(keel::f64 v, keel::f64 lo, keel::f64 hi, keel::i32 argNum,
                     keel::StringRef argName, keel::StringRef fn);
[[nodiscard]] keel::i32 expectedOneOf(keel::f64 v, std::initializer_list<keel::f64> choices,
                                      keel::i32 argNum, keel::StringRef argName, keel::StringRef fn);

[[nodiscard]] keel::usize roundLength(const Value &v, keel::i32 argNum,
                                      keel::StringRef argName, keel::StringRef fn);
[[nodiscard]] keel::usize floorLength(const Value &v, keel::i32 argNum,
                                      keel::StringRef argName, keel::StringRef fn);
[[nodiscard]] keel::usize expectedChoice(const Value &v, std::initializer_list<keel::StringRef> choices,
                                         keel::i32 argNum, keel::StringRef argName, keel::StringRef fn);

// ============================================================
// String choice — prefix-matching semantics.
// Return codes: >=0 matched index; -1 no match; -2 ambiguous prefix.
// ============================================================
enum class PrefixMatchStatus : keel::u8 { ExactOrUnique = 0, NoMatch, Ambiguous };

template <typename Str = keel::StringRef>
    requires keel::IsConvertible<const Str &, keel::StringRef>
inline PrefixMatchStatus resolvePrefixChoice(keel::StringRef query,
                                             keel::ArrayRef<Str> choices,
                                             keel::usize &outIdx,
                                             keel::usize *secondIdx = nullptr) noexcept
{
    for (keel::usize i = 0u; i < choices.size(); ++i) {
        if (keel::StringRef(choices[i]).equals_ignore_ascii_case(query)) {
            outIdx = i;
            return PrefixMatchStatus::ExactOrUnique;
        }
    }
    bool found = false;
    keel::usize hit = 0u;
    for (keel::usize i = 0u; i < choices.size(); ++i) {
        const keel::StringRef cand(choices[i]);
        if (cand.size() >= query.size()
            && cand.substr(0u, query.size()).equals_ignore_ascii_case(query)) {
            if (found) {
                outIdx = hit;
                if (secondIdx) *secondIdx = i;
                return PrefixMatchStatus::Ambiguous;
            }
            hit = i;
            found = true;
        }
    }
    if (!found) return PrefixMatchStatus::NoMatch;
    outIdx = hit;
    return PrefixMatchStatus::ExactOrUnique;
}

template <typename Str = keel::StringRef>
    requires keel::IsConvertible<const Str &, keel::StringRef>
inline keel::i32 matchStringChoice(const Value &name, keel::ArrayRef<Str> choices)
{
    keel::usize idx = 0u;
    const PrefixMatchStatus st = resolvePrefixChoice(name.asStringRef(), choices, idx);
    if (st == PrefixMatchStatus::ExactOrUnique) return keel::as<keel::i32>(idx);
    if (st == PrefixMatchStatus::Ambiguous) return -2;
    return -1;
}

template <typename Str = keel::StringRef>
    requires keel::IsConvertible<const Str &, keel::StringRef>
inline keel::Optional<keel::usize> resolveExactChoice(keel::StringRef query,
                                                      keel::ArrayRef<Str> choices) noexcept
{
    for (keel::usize i = 0u; i < choices.size(); ++i) {
        if (keel::StringRef(choices[i]).equals_ignore_ascii_case(query))
            return i;
    }
    return keel::kNullOpt;
}

void extractPositiveSizeVector(const Value &v, keel::StringRef fn, keel::StringRef errId,
                               keel::Array<keel::usize> &dst, keel::Allocator *mr = nullptr);

// ============================================================
// Class-set gates — the accepted-array-class contract.
// ============================================================

enum Class : keel::u32 {
    ClsDbl    = keel::u32{1} << 0,
    ClsSgl    = keel::u32{1} << 1,
    ClsCpx    = keel::u32{1} << 2,
    ClsI8     = keel::u32{1} << 3,
    ClsI16    = keel::u32{1} << 4,
    ClsI32    = keel::u32{1} << 5,
    ClsI64    = keel::u32{1} << 6,
    ClsU8     = keel::u32{1} << 7,
    ClsU16    = keel::u32{1} << 8,
    ClsU32    = keel::u32{1} << 9,
    ClsU64    = keel::u32{1} << 10,
    ClsLog    = keel::u32{1} << 11,
    ClsChr    = keel::u32{1} << 12,
    ClsEmp    = keel::u32{1} << 13,
    ClsStr    = keel::u32{1} << 14,
    ClsStruct = keel::u32{1} << 15,
    ClsCell   = keel::u32{1} << 16,
    ClsHandle = keel::u32{1} << 17,
};

enum class ClassMask : keel::u32 {};
constexpr ClassMask operator|(ClassMask a, ClassMask b) noexcept { return keel::from_underlying<ClassMask>(keel::to_underlying(a) | keel::to_underlying(b)); }
constexpr ClassMask operator|(Class a, Class b) noexcept { return keel::from_underlying<ClassMask>(keel::as<keel::u32>(a) | keel::as<keel::u32>(b)); }
constexpr ClassMask operator|(ClassMask a, Class b) noexcept { return keel::from_underlying<ClassMask>(keel::to_underlying(a) | keel::as<keel::u32>(b)); }
constexpr ClassMask operator|(Class a, ClassMask b) noexcept { return b | a; }
constexpr ClassMask withoutClass(ClassMask m, ClassMask drop) noexcept { return keel::from_underlying<ClassMask>(keel::to_underlying(m) & ~keel::to_underlying(drop)); }
constexpr bool maskAccepts(ClassMask m, Class c) noexcept { return (keel::to_underlying(m) & keel::to_underlying(c)) != 0u; }
constexpr ClassMask classMaskOf(Class c) noexcept { return keel::from_underlying<ClassMask>(keel::to_underlying(c)); }

inline constexpr ClassMask kRealFloat = ClsDbl | ClsSgl | ClsEmp;
inline constexpr ClassMask kFloat = kRealFloat | ClsCpx;
inline constexpr ClassMask kSignedInt = ClsI8 | ClsI16 | ClsI32 | ClsI64;
inline constexpr ClassMask kUnsignedInt = ClsU8 | ClsU16 | ClsU32 | ClsU64;
inline constexpr ClassMask kInt = kSignedInt | kUnsignedInt;
inline constexpr ClassMask kRealNumeric = kRealFloat | kInt;
inline constexpr ClassMask kNumeric = kFloat | kInt;
inline constexpr ClassMask kNumericLogical = kNumeric | ClsLog;
inline constexpr ClassMask kNumericLogicalChar = kNumericLogical | ClsChr;
inline constexpr ClassMask kText = ClsChr | ClsStr;
inline constexpr ClassMask kAnyClass = keel::from_underlying<ClassMask>(0xFFFFFFFFu);

[[nodiscard]] Class classBitOf(ValueType t) noexcept;

enum class Attr : keel::u32 {
    None               = 0u,
    Real               = keel::u32{1} << 0,
    ComplexUnsupported = keel::u32{1} << 1,
    Nonempty           = keel::u32{1} << 2,
    Scalar             = keel::u32{1} << 3,
    Vector             = keel::u32{1} << 4,
    NonemptyVector     = keel::u32{1} << 5,
    Row                = keel::u32{1} << 6,
    Column             = keel::u32{1} << 7,
    Matrix2D           = keel::u32{1} << 8,
    Square             = keel::u32{1} << 9,
    Finite             = keel::u32{1} << 10,
    NonNan             = keel::u32{1} << 11,
    Nonnegative        = keel::u32{1} << 12,
    Positive           = keel::u32{1} << 13,
    Integer            = keel::u32{1} << 14,
};

constexpr Attr operator|(Attr a, Attr b) noexcept { return keel::from_underlying<Attr>(keel::to_underlying(a) | keel::to_underlying(b)); }
constexpr Attr operator&(Attr a, Attr b) noexcept { return keel::from_underlying<Attr>(keel::to_underlying(a) & keel::to_underlying(b)); }
constexpr bool hasAttr(Attr m, Attr flag) noexcept { return (keel::to_underlying(m) & keel::to_underlying(flag)) != 0u; }

struct ArgVoice {
    keel::StringRef badClass    = "inputType";
    keel::StringRef notReal     = "expectedReal";
    keel::StringRef complexStub = "complexUnsupported";
    keel::StringRef empty       = "expectedNonempty";
    keel::StringRef notScalar   = "expectedScalar";
    keel::StringRef notVector   = "notVector";
    keel::StringRef notRow      = "expectedRow";
    keel::StringRef notColumn   = "expectedColumn";
    keel::StringRef not2D       = "expected2D";
    keel::StringRef notSquare   = "notSquare";
    keel::StringRef notFinite   = "expectedFinite";
    keel::StringRef hasNan      = "expectedNonNan";
    keel::StringRef negative    = "expectedNonnegative";
    keel::StringRef notPositive = "expectedPositive";
    keel::StringRef notInteger  = "expectedInteger";
};

void require(const Value &v,
             keel::StringRef fn,
             keel::StringRef argName,
             keel::i32 argNum,
             ClassMask classes,
             Attr attrs = Attr::None,
             const ArgVoice &voice = {});

keel::c64 expectedComplex(const Value &v,
                          keel::i32 argNum,
                          keel::StringRef argName,
                          keel::StringRef fn,
                          keel::StringRef notScalarTag = {});

keel::StringRef expectedTextScalar(const Value &v,
                                   keel::i32 argNum,
                                   keel::StringRef argName,
                                   keel::StringRef fn,
                                   keel::StringRef tag = "mustBeTextScalar");

inline void requireFloat(const Value &v, keel::StringRef fn,
                         keel::StringRef argName = "x", keel::i32 argNum = 1,
                         Attr attrs = Attr::None, const ArgVoice &voice = {})
{
    require(v, fn, argName, argNum, kFloat, attrs, voice);
}

inline void requireRealFloat(const Value &v, keel::StringRef fn,
                             keel::StringRef argName = "x", keel::i32 argNum = 1,
                             Attr attrs = Attr::None, const ArgVoice &voice = {})
{
    require(v, fn, argName, argNum, kRealFloat, attrs | Attr::Real, voice);
}

inline void requireNumeric(const Value &v, keel::StringRef fn,
                           keel::StringRef argName = "x", keel::i32 argNum = 1,
                           Attr attrs = Attr::None, const ArgVoice &voice = {})
{
    require(v, fn, argName, argNum, kNumeric, attrs, voice);
}

inline void requireNumericOrLogical(const Value &v, keel::StringRef fn,
                                    keel::StringRef argName = "x", keel::i32 argNum = 1,
                                    Attr attrs = Attr::None, const ArgVoice &voice = {})
{
    require(v, fn, argName, argNum, kNumericLogical, attrs, voice);
}

inline void requireVector(const Value &v, keel::StringRef fn,
                          keel::StringRef argName = "x", keel::i32 argNum = 1,
                          keel::StringRef tag = "notVector")
{
    ArgVoice voice;
    voice.notVector = tag;
    require(v, fn, argName, argNum, kAnyClass, Attr::NonemptyVector, voice);
}

inline void requireNonempty(const Value &v, keel::StringRef fn,
                            keel::StringRef argName = "x", keel::i32 argNum = 1,
                            keel::StringRef tag = "expectedNonempty")
{
    ArgVoice voice;
    voice.empty = tag;
    require(v, fn, argName, argNum, kAnyClass, Attr::Nonempty, voice);
}

void require2DMatrix(const Value &v, keel::StringRef fn, keel::StringRef argName = "A",
                     keel::i32 argNum = 1, keel::StringRef tag = "expected2D",
                     keel::StringRef pageHint = {});

void requireStruct(const Value &v, keel::StringRef fn, keel::StringRef argName = "s",
                   keel::i32 argNum = 1, keel::StringRef tag = "notStruct");

struct RejectionVoice {
    keel::StringRef notAccepted = "invalidType";
    keel::StringRef complexRejected = "expectedReal";
    keel::StringRef singleRejected = "";
};

void requireClassSet(const Value &x, ClassMask accept, keel::StringRef fn,
                     keel::StringRef argName = "A", const RejectionVoice &voice = {});

// ============================================================
// Name-value tail walker.
// ============================================================
template <typename Str = keel::StringRef, typename F>
    requires keel::IsConvertible<const Str &, keel::StringRef>
void forEachNvPair(keel::ArrayRef<Value> in, keel::usize start,
                   keel::ArrayRef<Str> names,
                   keel::StringRef fn, keel::StringRef tag, F &&dispatch)
{
    if ((in.size() - start) % 2 != 0)
        detail::failNvOddTail(fn);
    for (keel::usize i = start; i + 1 < in.size(); i += 2) {
        const Value &name = in[i];
        if (!(name.isChar() || name.isString()))
            detail::failNvExpectedName(fn);
        const keel::i32 hit = matchStringChoice(name, names);
        if (hit < 0)
            detail::failNvUnknown(fn, name.asStringRef(), tag);
        dispatch(keel::as<keel::usize>(hit), in[i + 1]);
    }
}

} // namespace numkit::argcheck

#include <numkit/value/arg_parser.hpp>
