#include <numkit/value/value.hpp>

#include <keel/math.h>

namespace numkit {

namespace {

template <typename Fn>
bool scanRealRaw(const Value &src, Fn &&fn)
{
    const keel::usize n = src.numel();
    switch (src.type()) {
    case ValueType::DOUBLE:  return fn(src.doubleData(), n);
    case ValueType::SINGLE:  return fn(src.singleData(), n);
    case ValueType::LOGICAL: return fn(src.logicalData(), n);
    case ValueType::CHAR:    return fn(reinterpret_cast<const keel::u8 *>(src.charData()), n);
    case ValueType::INT8:    return fn(src.int8Data(), n);
    case ValueType::INT16:   return fn(src.int16Data(), n);
    case ValueType::INT32:   return fn(src.int32Data(), n);
    case ValueType::INT64:   return fn(src.int64Data(), n);
    case ValueType::UINT8:   return fn(src.uint8Data(), n);
    case ValueType::UINT16:  return fn(src.uint16Data(), n);
    case ValueType::UINT32:  return fn(src.uint32Data(), n);
    case ValueType::UINT64:  return fn(src.uint64Data(), n);
    default:                 return false;
    }
}

template <typename T>
inline bool exactNonnegU64(T v, keel::u64 &out) noexcept
{
    if constexpr (keel::IsFloatingPoint<T>) {
        if (!keel::is_finite(v) || !(v >= T{0}) || keel::floor(v) != v) return false;
        const keel::f64 d = keel::as<keel::f64>(v);
        if (d >= 18446744073709551616.0) return false;
        out = keel::as<keel::u64>(d);
        return true;
    } else if constexpr (keel::IsUnsigned<T>) {
        out = keel::as<keel::u64>(v);
        return true;
    } else {
        if (v < T{0}) return false;
        out = keel::as<keel::u64>(v);
        return true;
    }
}

} // namespace

bool Value::tryCopyIndices1BasedTo0Based(keel::MutArrayRef<keel::usize> dst,
                                        keel::usize max1Based) const
{
    const keel::usize n = numel();
    if (dst.size() < n) return false;
    const keel::u64 lim = keel::as<keel::u64>(max1Based);
    return scanRealRaw(*this, [&](const auto *s, keel::usize len) -> bool {
        for (keel::usize i = 0u; i < len; ++i) {
            keel::u64 uv = 0ULL;
            if (!exactNonnegU64(s[i], uv) || uv < 1ULL || uv > lim) return false;
            dst[i] = keel::as<keel::usize>(uv - 1ULL);
        }
        return true;
    });
}

bool Value::tryCopyIndices0Based(keel::MutArrayRef<keel::usize> dst,
                                 keel::usize maxExclusive) const
{
    const keel::usize n = numel();
    if (dst.size() < n) return false;
    const keel::u64 lim = keel::as<keel::u64>(maxExclusive);
    return scanRealRaw(*this, [&](const auto *s, keel::usize len) -> bool {
        for (keel::usize i = 0u; i < len; ++i) {
            keel::u64 uv = 0ULL;
            if (!exactNonnegU64(s[i], uv) || uv >= lim) return false;
            dst[i] = keel::as<keel::usize>(uv);
        }
        return true;
    });
}

bool Value::tryCopyBits01(keel::MutArrayRef<keel::u8> dst) const
{
    const keel::usize n = numel();
    if (dst.size() < n) return false;
    return scanRealRaw(*this, [&](const auto *s, keel::usize len) -> bool {
        using ElemT = keel::RemoveCvRef<decltype(s[0])>;
        for (keel::usize i = 0u; i < len; ++i) {
            const ElemT v = s[i];
            if (v != ElemT{0} && v != ElemT{1}) return false;
            dst[i] = (v != ElemT{0}) ? keel::u8{1} : keel::u8{0};
        }
        return true;
    });
}

bool Value::tryCopyPositiveU64(keel::MutArrayRef<keel::u64> dst) const
{
    const keel::usize n = numel();
    if (dst.size() < n) return false;
    return scanRealRaw(*this, [&](const auto *s, keel::usize len) -> bool {
        for (keel::usize i = 0u; i < len; ++i) {
            keel::u64 uv = 0ULL;
            if (!exactNonnegU64(s[i], uv) || uv == 0ULL) return false;
            dst[i] = uv;
        }
        return true;
    });
}

} // namespace numkit
