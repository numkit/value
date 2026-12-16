// src/argcheck_scalars.cpp
//
// Out-of-line implementations for non-template helpers in <numkit/value/argcheck.hpp>.

#include <numkit/value/argcheck.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/number.h>

#include <numkit/value/coercions.hpp>

namespace numkit::argcheck {

namespace detail {

[[noreturn]] void fail(keel::StringRef msg, keel::StringRef fn, keel::StringRef id)
{
    throw Error(msg, 0, 0, fn, "", id);
}

keel::FixedString<64> num(keel::f64 v) noexcept
{
    if (keel::is_nan(v))
        return keel::FixedString<64>("NaN");
    if (keel::is_inf(v))
        return keel::FixedString<64>(v > 0 ? "Inf" : "-Inf");
    keel::FixedString<64> out;
    const keel::usize len = keel::format_f64_general(v, 6, false, out.inline_buffer(), 63);
    out.set_inline_size(len);
    return out;
}

keel::SmallString<64> dimsStr(const Value &v)
{
    return keel::SmallString<64>(v.dims().toString().as_ref());
}

[[noreturn]] void failNvOddTail(keel::StringRef fn)
{
    fail(keel::format_small<192>(
             "{}: each parameter name needs a value (unmatched value in the name-value list).",
             fn),
         fn, keel::format_small<96>("numkit:{}:nvMismatch", fn));
}

[[noreturn]] void failNvExpectedName(keel::StringRef fn)
{
    fail(keel::format_small<192>(
             "{}: expected a parameter name (unmatched value in the name-value list).",
             fn),
         fn, keel::format_small<96>("numkit:{}:nvMismatch", fn));
}

[[noreturn]] void failNvUnknown(keel::StringRef fn, keel::StringRef name, keel::StringRef tag)
{
    fail(keel::format_small<192>("{}: unrecognized parameter name '{}'.", fn, name), fn, tag);
}

} // namespace detail

void checkNargin(keel::usize actual, keel::usize minArgs, keel::StringRef fn)
{
    if (actual < minArgs)
        detail::fail(keel::format_small<192>(
                         "{}: not enough input arguments — at least {} required (got {}).",
                         fn, minArgs, actual),
                     fn, keel::format_small<96>("numkit:{}:nargin", fn));
}

void checkNargin(keel::usize actual, keel::usize minArgs, keel::usize maxArgs, keel::StringRef fn)
{
    checkNargin(actual, minArgs, fn);
    if (actual > maxArgs)
        detail::fail(keel::format_small<192>(
                         "{}: too many input arguments — at most {} accepted (got {}).",
                         fn, maxArgs, actual),
                     fn, keel::format_small<96>("numkit:{}:maxnargin", fn));
}

void checkNargout(keel::usize actual, keel::usize maxOuts, keel::StringRef fn)
{
    if (actual > maxOuts)
        detail::fail(keel::format_small<192>(
                         "{}: too many output arguments — at most {} supported (got {}).",
                         fn, maxOuts, actual),
                     fn, keel::format_small<96>("numkit:{}:tooManyOutputs", fn));
}

keel::usize arrayDim(keel::f64 d, keel::StringRef fn)
{
    if (keel::is_nan(d) || keel::is_inf(d))
        detail::fail(keel::format_small<192>(
                         "{}: size inputs must be finite (got {}).", fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:sizeNotFinite", fn));
    if (d != keel::floor(d))
        detail::fail(keel::format_small<192>(
                         "{}: size inputs must be integers (got {}).", fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:sizeNotInteger", fn));
    if (d < 0.0)
        return 0;
    keel::usize out = 0;
    if (!tryNonNegSize(d, out))
        detail::fail(keel::format_small<192>(
                         "{}: requested array size exceeds the supported maximum (got {}).",
                         fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:sizeTooLarge", fn));
    return out;
}

void arrayDimReal(const Value &v, keel::StringRef fn)
{
    if (v.isComplex())
        detail::fail(keel::format_small<192>(
                         "{}: size inputs must be real (argument is complex).", fn),
                     fn, keel::format_small<96>("numkit:{}:sizeNotReal", fn));
}

keel::usize arrayDim(const Value &v, keel::StringRef fn)
{
    if (!v.isScalar())
        detail::fail(keel::format_small<192>(
                         "{}: size inputs must be scalars (argument is {}).",
                         fn, detail::dimsStr(v)),
                     fn, keel::format_small<96>("numkit:{}:sizeNotScalar", fn));
    arrayDimReal(v, fn);
    return arrayDim(v.toScalar(), fn);
}

void reshapeSizeReal(const Value &v, keel::StringRef fn)
{
    if (v.isComplex())
        detail::fail(keel::format_small<192>(
                         "{}: size inputs must be real (argument is complex).", fn),
                     fn, keel::format_small<96>("numkit:{}:sizeNotReal", fn));
}

keel::f64 reshapeSizeArg(const Value &v, keel::StringRef fn)
{
    if (!v.isScalar())
        detail::fail(keel::format_small<192>(
                         "{}: size inputs must be scalars (argument is {}).",
                         fn, detail::dimsStr(v)),
                     fn, keel::format_small<96>("numkit:{}:sizeNotScalar", fn));
    reshapeSizeReal(v, fn);
    return v.toScalar();
}

keel::usize reshapeSize(keel::f64 d, keel::StringRef fn)
{
    if (d < 0.0)
        detail::fail(keel::format_small<192>(
                         "{}: size inputs must be non-negative (got {}).", fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:sizeNegative", fn));
    if (!keel::is_integer(d))
        detail::fail(keel::format_small<192>(
                         "{}: size inputs must be real integers (got {}).", fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:sizeNotInteger", fn));
    keel::usize out = 0;
    if (!tryNonNegSize(d, out))
        detail::fail(keel::format_small<192>(
                         "{}: requested array size exceeds the supported maximum (got {}).",
                         fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:sizeTooLarge", fn));
    return out;
}

keel::f64 expectedReal(const Value &v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    if (!v.isScalar())
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be a scalar (argument is {}).",
                         fn, argNum, argName, detail::dimsStr(v)),
                     fn, keel::format_small<96>("numkit:{}:{}NotScalar", fn, argName));
    if (v.isComplex())
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be real (argument is complex).",
                         fn, argNum, argName),
                     fn, keel::format_small<96>("numkit:{}:{}NotReal", fn, argName));
    return v.toScalar();
}

void expectedPositive(keel::f64 v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    if (!(v > 0.0))
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be positive (got {}).",
                         fn, argNum, argName, detail::num(v)),
                     fn, keel::format_small<96>("numkit:{}:{}NotPositive", fn, argName));
}

keel::i32 dimArg(keel::f64 d, keel::StringRef fn)
{
    if (keel::is_nan(d) || keel::is_inf(d))
        detail::fail(keel::format_small<192>(
                         "{}: dimension argument must be finite (got {}).", fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:dimNotFinite", fn));
    if (d != keel::floor(d))
        detail::fail(keel::format_small<192>(
                         "{}: dimension argument must be an integer (got {}).", fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:dimNotInteger", fn));
    if (d < 1.0)
        detail::fail(keel::format_small<192>(
                         "{}: dimension argument must be a positive integer (got {}).",
                         fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:dimNotPositive", fn));
    if (d > keel::as<keel::f64>(keel::Limits<keel::i32>::kMax))
        detail::fail(keel::format_small<192>(
                         "{}: dimension argument exceeds maximum supported rank (got {}).",
                         fn, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:dimTooLarge", fn));
    return keel::as<keel::i32>(d);
}

keel::i32 dimArg(const Value &v, keel::StringRef fn)
{
    if (!v.isScalar())
        detail::fail(keel::format_small<192>(
                         "{}: dimension argument must be a scalar (argument is {}).",
                         fn, detail::dimsStr(v)),
                     fn, keel::format_small<96>("numkit:{}:dimNotScalar", fn));
    if (v.isComplex())
        detail::fail(keel::format_small<192>(
                         "{}: dimension argument must be real (argument is complex).", fn),
                     fn, keel::format_small<96>("numkit:{}:dimNotReal", fn));
    return dimArg(v.toScalar(), fn);
}

keel::i32 expectedInteger(keel::f64 v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    if (!keel::is_integer(v))
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be an integer (got {}).",
                         fn, argNum, argName, detail::num(v)),
                     fn, keel::format_small<96>("numkit:{}:{}NotInteger", fn, argName));
    if (v < keel::as<keel::f64>(keel::Limits<keel::i32>::kMin)
        || v > keel::as<keel::f64>(keel::Limits<keel::i32>::kMax))
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) exceeds integer range (got {}).",
                         fn, argNum, argName, detail::num(v)),
                     fn, keel::format_small<96>("numkit:{}:{}OutOfRange", fn, argName));
    return keel::as<keel::i32>(v);
}

void expectedNonNegative(keel::f64 v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    if (v < 0.0)
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be non-negative (got {}).",
                         fn, argNum, argName, detail::num(v)),
                     fn, keel::format_small<96>("numkit:{}:{}NotNegative", fn, argName));
}

void expectedFlag01(keel::f64 v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    keel::discard(expectedInteger(v, argNum, argName, fn));
    if (v != 0.0 && v != 1.0)
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be 0 or 1 (got {}).",
                         fn, argNum, argName, detail::num(v)),
                     fn, keel::format_small<96>("numkit:{}:{}Not01", fn, argName));
}

keel::i32 expectedPositiveInteger(keel::f64 v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    const keel::i32 i = expectedInteger(v, argNum, argName, fn);
    expectedPositive(v, argNum, argName, fn);
    return i;
}

void expectedBetween(keel::f64 v, keel::f64 lo, keel::f64 hi, keel::i32 argNum,
                     keel::StringRef argName, keel::StringRef fn)
{
    if (!(v >= lo && v <= hi))
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be between {} and {} inclusive (got {}).",
                         fn, argNum, argName, detail::num(lo), detail::num(hi), detail::num(v)),
                     fn, keel::format_small<96>("numkit:{}:{}OutOfRange", fn, argName));
}

keel::i32 expectedOneOf(keel::f64 v, std::initializer_list<keel::f64> choices,
                        keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    keel::discard(expectedInteger(v, argNum, argName, fn));
    for (keel::f64 c : choices)
        if (v == c)
            return keel::as<keel::i32>(v);
    keel::SmallString<128> list;
    for (keel::f64 c : choices) {
        if (!list.empty())
            list.append(", ");
        list.append(detail::num(c));
    }
    detail::fail(keel::format_small<192>(
                     "{}: input {} ({}) must be one of: {} (got {}).",
                     fn, argNum, argName, list, detail::num(v)),
                 fn, keel::format_small<96>("numkit:{}:{}NotChoice", fn, argName));
}

keel::usize roundLength(const Value &v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    const keel::f64 d = expectedReal(v, argNum, argName, fn);
    const keel::f64 r = keel::floor(d + 0.5);
    if (!(r >= 0.0))
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be non-negative (got {}).",
                         fn, argNum, argName, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:{}NotNegative", fn, argName));
    return keel::as<keel::usize>(r);
}

keel::usize floorLength(const Value &v, keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    const keel::f64 d = expectedReal(v, argNum, argName, fn);
    if (!keel::is_finite(d))
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be finite (got {}).",
                         fn, argNum, argName, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:{}NotFinite", fn, argName));
    const keel::f64 r = keel::floor(d);
    if (r <= 0.0) return 0u;
    keel::usize out = 0;
    if (!tryNonNegSize(r, out))
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) exceeds the supported maximum (got {}).",
                         fn, argNum, argName, detail::num(d)),
                     fn, keel::format_small<96>("numkit:{}:{}TooLarge", fn, argName));
    return out;
}

keel::usize expectedChoice(const Value &v, std::initializer_list<keel::StringRef> choices,
                           keel::i32 argNum, keel::StringRef argName, keel::StringRef fn)
{
    auto describe = [&]() -> keel::SmallString<96> {
        if (v.isChar() || v.isString())
            return keel::format_small<96>("got '{}'", v.asStringRef());
        if (v.isScalar() && !v.isComplex())
            return keel::format_small<96>("got {}", detail::num(v.toScalar()));
        return keel::format_small<96>("argument is {}", detail::dimsStr(v));
    };
    if (v.isChar() || v.isString()) {
        const keel::StringRef sr = v.asStringRef();
        keel::usize idx = 0;
        for (keel::StringRef c : choices) {
            if (sr.equals_ignore_ascii_case(c))
                return idx;
            ++idx;
        }
    }
    keel::SmallString<128> list;
    for (keel::StringRef c : choices) {
        if (!list.empty())
            list.append(", ");
        list.push_back('\'');
        list.append(c);
        list.push_back('\'');
    }
    detail::fail(keel::format_small<256>(
                     "{}: input {} ({}) must be one of: {} ({}).",
                     fn, argNum, argName, list, describe()),
                 fn, keel::format_small<96>("numkit:{}:{}NotChoice", fn, argName));
}

void extractPositiveSizeVector(const Value &v, keel::StringRef fn, keel::StringRef errId,
                               keel::Array<keel::usize> &dst, keel::Allocator *mr)
{
    if (!v.isNumeric() && !v.isLogical()) {
        detail::fail(keel::format_small<192>(
                         "{}: size vector entries must be numeric or logical (got {}).",
                         fn, mtypeName(v.type())),
                     fn, errId);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> sv = coerce::viewDouble(v, scratch);
    dst.resize_uninit(sv.size());
    for (keel::usize i = 0u; i < sv.size(); ++i) {
        const keel::f64 d = sv[i];
        if (!keel::is_finite(d) || d <= 0.0 || d != keel::floor(d)) {
            detail::fail(keel::format_small<192>(
                             "{}: size entries must be positive integers", fn),
                         fn, errId);
        }
        dst[i] = keel::as<keel::usize>(d);
    }
}

Class classBitOf(ValueType t) noexcept
{
    switch (t) {
    case ValueType::DOUBLE:         return ClsDbl;
    case ValueType::SINGLE:         return ClsSgl;
    case ValueType::COMPLEX:
    case ValueType::COMPLEX_SINGLE: return ClsCpx;
    case ValueType::INT8:           return ClsI8;
    case ValueType::INT16:          return ClsI16;
    case ValueType::INT32:          return ClsI32;
    case ValueType::INT64:          return ClsI64;
    case ValueType::UINT8:          return ClsU8;
    case ValueType::UINT16:         return ClsU16;
    case ValueType::UINT32:         return ClsU32;
    case ValueType::UINT64:         return ClsU64;
    case ValueType::LOGICAL:        return ClsLog;
    case ValueType::CHAR:           return ClsChr;
    case ValueType::EMPTY:          return ClsEmp;
    case ValueType::STRING:         return ClsStr;
    case ValueType::STRUCT:         return ClsStruct;
    case ValueType::CELL:           return ClsCell;
    case ValueType::FUNC_HANDLE:    return ClsHandle;
    default: break;
    }
    return keel::from_underlying<Class>(keel::u32{0});
}

void require2DMatrix(const Value &v, keel::StringRef fn, keel::StringRef argName,
                     keel::i32 argNum, keel::StringRef tag, keel::StringRef pageHint)
{
    if (v.dims().ndim() == 2)
        return;
    if (!pageHint.empty()) {
        detail::fail(keel::format_small<256>(
                         "{}: input {} ({}) must be a 2-D matrix (got a {} {} array); "
                         "use {} to compute each N-D page separately.",
                         fn, argNum, argName, detail::dimsStr(v), mtypeName(v.type()), pageHint),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, tag));
    }
    ArgVoice voice;
    voice.not2D = tag;
    require(v, fn, argName, argNum, kAnyClass, Attr::Matrix2D, voice);
}

void requireStruct(const Value &v, keel::StringRef fn, keel::StringRef argName,
                   keel::i32 argNum, keel::StringRef tag)
{
    ArgVoice voice;
    voice.badClass = tag;
    require(v, fn, argName, argNum, classMaskOf(ClsStruct), Attr::None, voice);
}

void requireClassSet(const Value &x, ClassMask accept, keel::StringRef fn,
                     keel::StringRef argName, const RejectionVoice &voice)
{
    KEEL_ASSERT(keel::to_underlying(accept) != 0 && "empty class mask");
    const Class c = classBitOf(x.type());
    if (maskAccepts(accept, c))
        return;
    const keel::StringRef got = mtypeName(x.type());
    if (c == ClsCpx && !voice.complexRejected.empty())
        detail::fail(keel::format_small<192>(
                         "{}: {} must be real (got a complex array).", fn, argName),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.complexRejected));
    if (c == ClsSgl && maskAccepts(accept, ClsDbl)
        && !voice.singleRejected.empty())
        detail::fail(keel::format_small<256>(
                         "{}: {} is not supported in single precision in this revision "
                         "(pass a double array; got {}).",
                         fn, argName, got),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.singleRejected));
    detail::fail(keel::format_small<192>(
                     "{}: {} has an unsupported class for this function (got {}).",
                     fn, argName, got),
                 fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notAccepted));
}

} // namespace numkit::argcheck
