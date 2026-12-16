// src/argcheck.cpp
//
// Compiled engine-free argument validation & scalar extractors with
// zero-allocation O(1) type fast-paths and raw-buffer element scans.

#include <numkit/value/argcheck.hpp>

#include <keel/math.h>

namespace numkit::argcheck {

namespace {

keel::SmallString<128> describeClassMask(ClassMask m)
{
    const keel::u32 bits = keel::to_underlying(m);
    const keel::u32 realF = keel::to_underlying(kRealFloat);
    const keel::u32 flt = keel::to_underlying(kFloat);
    const keel::u32 num = keel::to_underlying(kNumeric);
    const keel::u32 rnum = keel::to_underlying(kRealNumeric);
    const keel::u32 numLog = keel::to_underlying(kNumericLogical);
    const keel::u32 numLogChr = keel::to_underlying(kNumericLogicalChar);

    if ((bits & ~ClsEmp) == (realF & ~ClsEmp) || (bits & ~ClsEmp) == (flt & ~ClsEmp))
        return keel::SmallString<128>("double or single");
    if ((bits & ~ClsEmp) == (numLogChr & ~ClsEmp))
        return keel::SmallString<128>("numeric, logical, or char");
    if ((bits & ~ClsEmp) == (numLog & ~ClsEmp))
        return keel::SmallString<128>("numeric or logical");
    if ((bits & ~ClsEmp) == (num & ~ClsEmp) || (bits & ~ClsEmp) == (rnum & ~ClsEmp))
        return keel::SmallString<128>("numeric");
    if (bits == keel::to_underlying(ClsStruct))
        return keel::SmallString<128>("a struct");
    if (bits == keel::to_underlying(kText))
        return keel::SmallString<128>("char or string");

    struct Entry {
        Class bit;
        keel::StringRef label;
    };
    static constexpr Entry kNames[] = {
        {ClsDbl, "double"}, {ClsSgl, "single"}, {ClsCpx, "complex"},
        {ClsI8, "int8"}, {ClsI16, "int16"}, {ClsI32, "int32"}, {ClsI64, "int64"},
        {ClsU8, "uint8"}, {ClsU16, "uint16"}, {ClsU32, "uint32"}, {ClsU64, "uint64"},
        {ClsLog, "logical"}, {ClsChr, "char"}, {ClsStr, "string"},
        {ClsStruct, "struct"}, {ClsCell, "cell"}, {ClsHandle, "function_handle"},
    };
    keel::SmallString<128> out;
    for (const auto &e : kNames) {
        if ((bits & keel::to_underlying(e.bit)) != 0u) {
            if (!out.empty()) out.append(", ");
            out.append(e.label);
        }
    }
    if (out.empty()) out.assign("valid input");
    return out;
}

template <typename T>
bool scanNonNegativeSigned(const T *p, keel::usize n) noexcept
{
    for (keel::usize i = 0u; i < n; ++i) {
        if (!(p[i] >= T{0})) return false;
    }
    return true;
}

template <typename T>
bool scanPositive(const T *p, keel::usize n) noexcept
{
    for (keel::usize i = 0u; i < n; ++i) {
        if (!(p[i] > T{0})) return false;
    }
    return true;
}

bool checkAllNonNegative(const Value &v) noexcept
{
    const keel::usize n = v.numel();
    if (n == 0u) return true;
    switch (v.type()) {
    case ValueType::EMPTY:
    case ValueType::LOGICAL:
    case ValueType::CHAR:
    case ValueType::UINT8:
    case ValueType::UINT16:
    case ValueType::UINT32:
    case ValueType::UINT64:
        return true;
    case ValueType::DOUBLE:  return scanNonNegativeSigned(v.data<keel::f64>(), n);
    case ValueType::SINGLE:  return scanNonNegativeSigned(v.data<keel::f32>(), n);
    case ValueType::INT8:    return scanNonNegativeSigned(v.data<keel::i8>(), n);
    case ValueType::INT16:   return scanNonNegativeSigned(v.data<keel::i16>(), n);
    case ValueType::INT32:   return scanNonNegativeSigned(v.data<keel::i32>(), n);
    case ValueType::INT64:   return scanNonNegativeSigned(v.data<keel::i64>(), n);
    default:
        return false;
    }
}

bool checkAllPositive(const Value &v) noexcept
{
    const keel::usize n = v.numel();
    if (n == 0u) return true;
    switch (v.type()) {
    case ValueType::EMPTY:   return true;
    case ValueType::DOUBLE:  return scanPositive(v.data<keel::f64>(), n);
    case ValueType::SINGLE:  return scanPositive(v.data<keel::f32>(), n);
    case ValueType::LOGICAL: return scanPositive(v.logicalSpan().data(), n);
    case ValueType::CHAR:    return scanPositive(reinterpret_cast<const keel::u8 *>(v.data<char>()), n);
    case ValueType::INT8:    return scanPositive(v.data<keel::i8>(), n);
    case ValueType::INT16:   return scanPositive(v.data<keel::i16>(), n);
    case ValueType::INT32:   return scanPositive(v.data<keel::i32>(), n);
    case ValueType::INT64:   return scanPositive(v.data<keel::i64>(), n);
    case ValueType::UINT8:   return scanPositive(v.data<keel::u8>(), n);
    case ValueType::UINT16:  return scanPositive(v.data<keel::u16>(), n);
    case ValueType::UINT32:  return scanPositive(v.data<keel::u32>(), n);
    case ValueType::UINT64:  return scanPositive(v.data<keel::u64>(), n);
    default:
        return false;
    }
}

bool checkAllFinite(const Value &v) noexcept
{
    const keel::usize n = v.numel();
    if (n == 0u) return true;
    switch (v.type()) {
    case ValueType::EMPTY:
    case ValueType::LOGICAL:
    case ValueType::CHAR:
    case ValueType::INT8:
    case ValueType::INT16:
    case ValueType::INT32:
    case ValueType::INT64:
    case ValueType::UINT8:
    case ValueType::UINT16:
    case ValueType::UINT32:
    case ValueType::UINT64:
        return true;
    case ValueType::DOUBLE: {
        const keel::f64 *p = v.data<keel::f64>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(p[i])) return false;
        }
        return true;
    }
    case ValueType::SINGLE: {
        const keel::f32 *p = v.data<keel::f32>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(p[i])) return false;
        }
        return true;
    }
    case ValueType::COMPLEX: {
        const keel::c64 *p = v.data<keel::c64>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(p[i].real()) || !keel::is_finite(p[i].imag())) return false;
        }
        return true;
    }
    case ValueType::COMPLEX_SINGLE: {
        const keel::c32 *p = v.data<keel::c32>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(p[i].real()) || !keel::is_finite(p[i].imag())) return false;
        }
        return true;
    }
    default:
        return false;
    }
}

bool checkAllNonNan(const Value &v) noexcept
{
    const keel::usize n = v.numel();
    if (n == 0u) return true;
    switch (v.type()) {
    case ValueType::EMPTY:
    case ValueType::LOGICAL:
    case ValueType::CHAR:
    case ValueType::INT8:
    case ValueType::INT16:
    case ValueType::INT32:
    case ValueType::INT64:
    case ValueType::UINT8:
    case ValueType::UINT16:
    case ValueType::UINT32:
    case ValueType::UINT64:
        return true;
    case ValueType::DOUBLE: {
        const keel::f64 *p = v.data<keel::f64>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (keel::is_nan(p[i])) return false;
        }
        return true;
    }
    case ValueType::SINGLE: {
        const keel::f32 *p = v.data<keel::f32>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (keel::is_nan(p[i])) return false;
        }
        return true;
    }
    case ValueType::COMPLEX: {
        const keel::c64 *p = v.data<keel::c64>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (keel::is_nan(p[i].real()) || keel::is_nan(p[i].imag())) return false;
        }
        return true;
    }
    case ValueType::COMPLEX_SINGLE: {
        const keel::c32 *p = v.data<keel::c32>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (keel::is_nan(p[i].real()) || keel::is_nan(p[i].imag())) return false;
        }
        return true;
    }
    default:
        return false;
    }
}

bool checkAllInteger(const Value &v) noexcept
{
    const keel::usize n = v.numel();
    if (n == 0u) return true;
    switch (v.type()) {
    case ValueType::EMPTY:
    case ValueType::LOGICAL:
    case ValueType::CHAR:
    case ValueType::INT8:
    case ValueType::INT16:
    case ValueType::INT32:
    case ValueType::INT64:
    case ValueType::UINT8:
    case ValueType::UINT16:
    case ValueType::UINT32:
    case ValueType::UINT64:
        return true;
    case ValueType::DOUBLE: {
        const keel::f64 *p = v.data<keel::f64>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(p[i]) || p[i] != keel::floor(p[i])) return false;
        }
        return true;
    }
    case ValueType::SINGLE: {
        const keel::f32 *p = v.data<keel::f32>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(p[i]) || p[i] != keel::floor(p[i])) return false;
        }
        return true;
    }
    case ValueType::COMPLEX: {
        const keel::c64 *p = v.data<keel::c64>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(p[i].real()) || p[i].imag() != 0.0 ||
                p[i].real() != keel::floor(p[i].real())) {
                return false;
            }
        }
        return true;
    }
    case ValueType::COMPLEX_SINGLE: {
        const keel::c32 *p = v.data<keel::c32>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(p[i].real()) || p[i].imag() != 0.0f ||
                p[i].real() != keel::floor(p[i].real())) {
                return false;
            }
        }
        return true;
    }
    default:
        return false;
    }
}

} // namespace

void require(const Value &v,
             keel::StringRef fn,
             keel::StringRef argName,
             keel::i32 argNum,
             ClassMask classes,
             Attr attrs,
             const ArgVoice &voice)
{
    const ValueType vt = v.type();
    if (vt == ValueType::COMPLEX || vt == ValueType::COMPLEX_SINGLE) {
        if (hasAttr(attrs, Attr::ComplexUnsupported)) {
            detail::fail(keel::format_small<256>(
                             "{}: input {} ({}) is complex — complex kernels are not supported yet "
                             "(got a {} complex array).",
                             fn, argNum, argName, detail::dimsStr(v)),
                         fn, keel::format_small<96>("numkit:{}:{}", fn, voice.complexStub));
        }
        if (hasAttr(attrs, Attr::Real) || !maskAccepts(classes, ClsCpx)) {
            detail::fail(keel::format_small<192>(
                             "{}: input {} ({}) must be real (got a {} complex array).",
                             fn, argNum, argName, detail::dimsStr(v)),
                         fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notReal));
        }
    }

    if (!maskAccepts(classes, classBitOf(vt))) {
        detail::fail(keel::format_small<256>(
                         "{}: input {} ({}) must be {} (got a {} {} array).",
                         fn, argNum, argName, describeClassMask(classes),
                         detail::dimsStr(v), mtypeName(vt)),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.badClass));
    }

    const Dims &d = v.dims();
    const bool is2D = (d.ndim() <= 2 || d.trailingProduct(2) == 1u);

    if (hasAttr(attrs, Attr::NonemptyVector) && !v.isNonEmptyVector()) {
        detail::fail(keel::format_small<256>(
                         "{}: input {} ({}) must be a non-empty row or column vector "
                         "(got a {} {} array).",
                         fn, argNum, argName, detail::dimsStr(v), mtypeName(vt)),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notVector));
    }
    if (hasAttr(attrs, Attr::Nonempty) && v.numel() == 0u) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be nonempty.", fn, argNum, argName),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.empty));
    }
    if (hasAttr(attrs, Attr::Scalar) && v.numel() != 1u) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be a scalar (got a {} {} array).",
                         fn, argNum, argName, detail::dimsStr(v), mtypeName(vt)),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notScalar));
    }
    if (hasAttr(attrs, Attr::Vector) && !d.isVector()) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be a vector (got a {} {} array).",
                         fn, argNum, argName, detail::dimsStr(v), mtypeName(vt)),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notVector));
    }
    if (hasAttr(attrs, Attr::Row) && (!is2D || d.rows() != 1u)) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be a row vector (got a {} {} array).",
                         fn, argNum, argName, detail::dimsStr(v), mtypeName(vt)),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notRow));
    }
    if (hasAttr(attrs, Attr::Column) && (!is2D || d.cols() != 1u)) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be a column vector (got a {} {} array).",
                         fn, argNum, argName, detail::dimsStr(v), mtypeName(vt)),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notColumn));
    }
    if (hasAttr(attrs, Attr::Matrix2D) && !is2D) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be two-dimensional (got a {} {} array).",
                         fn, argNum, argName, detail::dimsStr(v), mtypeName(vt)),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.not2D));
    }
    if (hasAttr(attrs, Attr::Square) && (!is2D || d.rows() != d.cols())) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be a square matrix (got a {} {} array).",
                         fn, argNum, argName, detail::dimsStr(v), mtypeName(vt)),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notSquare));
    }

    if (hasAttr(attrs, Attr::Integer) && !checkAllInteger(v)) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must contain integer values.", fn, argNum, argName),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notInteger));
    }
    if (hasAttr(attrs, Attr::Nonnegative) && !checkAllNonNegative(v)) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be nonnegative.", fn, argNum, argName),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.negative));
    }
    if (hasAttr(attrs, Attr::Positive) && !checkAllPositive(v)) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be positive.", fn, argNum, argName),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notPositive));
    }
    if (hasAttr(attrs, Attr::Finite) && !checkAllFinite(v)) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be finite.", fn, argNum, argName),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.notFinite));
    }
    if (hasAttr(attrs, Attr::NonNan) && !checkAllNonNan(v)) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must not contain NaN.", fn, argNum, argName),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, voice.hasNan));
    }
}

keel::c64 expectedComplex(const Value &v,
                          keel::i32 argNum,
                          keel::StringRef argName,
                          keel::StringRef fn,
                          keel::StringRef notScalarTag)
{
    const keel::SmallString<64> defaultTag = keel::format_small<64>("{}NotScalar", argName);
    ArgVoice voice;
    voice.notScalar = notScalarTag.empty() ? defaultTag.as_ref() : notScalarTag;
    require(v, fn, argName, argNum, kNumericLogicalChar, Attr::Scalar, voice);
    return v.toComplexScalar();
}

keel::StringRef expectedTextScalar(const Value &v,
                                   keel::i32 argNum,
                                   keel::StringRef argName,
                                   keel::StringRef fn,
                                   keel::StringRef tag)
{
    if (!(v.isChar() || (v.isString() && v.numel() == 1u))) {
        detail::fail(keel::format_small<192>(
                         "{}: input {} ({}) must be a character vector or string scalar.",
                         fn, argNum, argName),
                     fn, keel::format_small<96>("numkit:{}:{}", fn, tag));
    }
    return v.asStringRef();
}

} // namespace numkit::argcheck
