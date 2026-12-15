#pragma once
// include/numkit/value/transform.hpp
//
// Universal N-D (1D..32D) unary and same-numel elementwise combinators over `numkit::Value`.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>

#if defined(NUMKIT_WITH_THREADS)
#include <keel/thread_pool.h>
#endif

#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit {

inline constexpr keel::usize kTransformParallelThreshold = 8192u;

/// Apply scalar `f64 -> f64` function `fn` elementwise across any numeric/logical/char N-D Value `x`.
template <typename Fn>
[[nodiscard]] inline Value mapUnaryDouble(const Value &x, Fn fn,
                                          keel::Allocator *mr = nullptr,
                                          bool preserveSingle = false)
{
    const bool wantSingle = preserveSingle && (x.type() == ValueType::SINGLE);
    if (x.isScalar() && !wantSingle)
        return Value::scalar(fn(x.toScalar()), mr);

    const keel::usize n = x.numel();
    if (n == 0u)
        return Value::forDims(x.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    const keel::f64 *xp = xv.data();

    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.dataMut<keel::f64>();
#if defined(NUMKIT_WITH_THREADS)
    keel::parallel_for(n, kTransformParallelThreshold, [=](keel::usize s, keel::usize e) {
        for (keel::usize i = s; i < e; ++i)
            od[i] = fn(xp[i]);
    });
#else
    for (keel::usize i = 0u; i < n; ++i)
        od[i] = fn(xp[i]);
#endif
    return wantSingle ? coerce::narrowDoubleToSingle(out, mr) : out;
}

namespace detail_transform {

template <keel::usize... Is> struct IdxSeq {};
template <keel::usize N, keel::usize... Is> struct MakeIdxSeqImpl : MakeIdxSeqImpl<N - 1u, N - 1u, Is...> {};
template <keel::usize... Is> struct MakeIdxSeqImpl<0u, Is...> { using Type = IdxSeq<Is...>; };
template <keel::usize N> using MakeIdxSeq = typename MakeIdxSeqImpl<N>::Type;

template <keel::usize K, typename Fn, keel::usize... Is>
[[nodiscard]] inline Value evalSameNumelTuple(const keel::f64 *const (&ptrs)[K],
                                              const keel::usize (&numels)[K],
                                              keel::usize nMax,
                                              const Dims &refDims,
                                              Fn fn,
                                              keel::Allocator *mr,
                                              IdxSeq<Is...>)
{
    Value out = Value::forDimsUninit(refDims, ValueType::DOUBLE, mr);
    keel::f64 *od = out.dataMut<keel::f64>();
#if defined(NUMKIT_WITH_THREADS)
    keel::parallel_for(nMax, kTransformParallelThreshold, [&](keel::usize s, keel::usize e) {
        for (keel::usize i = s; i < e; ++i)
            od[i] = fn(ptrs[Is][numels[Is] == 1u ? 0u : i]...);
    });
#else
    for (keel::usize i = 0u; i < nMax; ++i)
        od[i] = fn(ptrs[Is][numels[Is] == 1u ? 0u : i]...);
#endif
    return out;
}

} // namespace detail_transform

/// Apply `fn(f64...) -> f64` across any mix of scalars and equal-numel arrays (scalar-or-exact-numel broadcast).
template <typename Fn, typename... Args>
    requires (sizeof...(Args) >= 1u)
[[nodiscard]] inline Value mapSameNumelDouble(Fn fn, keel::Allocator *mr,
                                              keel::StringRef fnName, const Args &... args)
{
    const Value *inputs[sizeof...(Args)] = {&args...};
    const keel::usize numels[sizeof...(Args)] = {args.numel()...};
    bool anySingle = false;
    keel::usize nMax = 0u;
    const Value *ref = inputs[0];
    for (keel::usize k = 0u; k < sizeof...(Args); ++k) {
        if (inputs[k]->type() == ValueType::SINGLE) anySingle = true;
        if (numels[k] == 0u)
            return Value::forDims(inputs[k]->dims(), anySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (numels[k] > nMax) {
            nMax = numels[k];
            ref = inputs[k];
        }
    }
    if (nMax == 1u)
        return coerce::narrowDoubleToSingleIf(Value::scalar(fn(args.toScalar()...), mr), anySingle, mr);
    for (keel::usize k = 0u; k < sizeof...(Args); ++k) {
        if (numels[k] != 1u && numels[k] != nMax) {
            throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                        0, 0, fnName, "", keel::format_small<96>("numkit:{}:size", fnName));
        }
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *ptrs[sizeof...(Args)] = {coerce::viewDouble(args, scratch).data()...};
    Value out = detail_transform::evalSameNumelTuple<sizeof...(Args)>(
        ptrs, numels, nMax, ref->dims(), fn, mr, detail_transform::MakeIdxSeq<sizeof...(Args)>{});
    return coerce::narrowDoubleToSingleIf(out, anySingle, mr);
}

/// Allocate `Dst` output matching `src.dims()`, zeroing empties without invoking `fn(dst, n)`.
template <class Dst, class Fn>
    requires detail::is_native_value_elem_v<Dst>
[[nodiscard]] inline Value transformTo(const Value &src, keel::Allocator *alloc, Fn &&fn)
{
    constexpr ValueType vt = detail::value_type_for<Dst>::type;
    const keel::usize n = src.numel();
    if (n == 0u) return Value::like(src, vt, alloc);
    Value out = Value::likeUninit(src, vt, alloc);
    fn(out.dataMut<Dst>(), n);
    return out;
}

/// Transform `src` into an output of the same element type `T` via `fn(srcPtr, dstPtr, n)`.
template <class T, class Fn>
    requires detail::is_native_value_elem_v<T>
[[nodiscard]] inline Value transformSameType(const Value &src, keel::Allocator *alloc, Fn &&fn)
{
    constexpr ValueType vt = detail::value_type_for<T>::type;
    const keel::usize n = src.numel();
    if (n == 0u) return Value::like(src, vt, alloc);
    Value out = Value::likeUninit(src, vt, alloc);
    fn(src.data<T>(), out.dataMut<T>(), n);
    return out;
}

/// Dispatch any real numeric `src` (DOUBLE, SINGLE, INT8..UINT64) to `fn(srcPtr, dstPtr, n)`.
template <class Fn>
inline bool tryTransformSameRealNumeric(const Value &src, Value &out,
                                        keel::Allocator *alloc, Fn &&fn)
{
    switch (src.type()) {
    case ValueType::DOUBLE: out = transformSameType<keel::f64>(src, alloc, fn); return true;
    case ValueType::SINGLE: out = transformSameType<keel::f32>(src, alloc, fn); return true;
    case ValueType::INT8:   out = transformSameType<keel::i8>(src, alloc, fn);  return true;
    case ValueType::INT16:  out = transformSameType<keel::i16>(src, alloc, fn); return true;
    case ValueType::INT32:  out = transformSameType<keel::i32>(src, alloc, fn); return true;
    case ValueType::INT64:  out = transformSameType<keel::i64>(src, alloc, fn); return true;
    case ValueType::UINT8:  out = transformSameType<keel::u8>(src, alloc, fn);  return true;
    case ValueType::UINT16: out = transformSameType<keel::u16>(src, alloc, fn); return true;
    case ValueType::UINT32: out = transformSameType<keel::u32>(src, alloc, fn); return true;
    case ValueType::UINT64: out = transformSameType<keel::u64>(src, alloc, fn); return true;
    default:                return false;
    }
}

/// Width-dispatched POD layout transform (`u8`/`u16`/`u32`/`u64`/`c64`), preserving type and single-complex flag.
template <class Fn>
[[nodiscard]] inline Value transformByElemWidth(const Value &src, keel::Allocator *alloc, Fn &&fn)
{
    const keel::usize es = elementSize(src.type());
    if (es == 0u) return src;
    const keel::usize n = src.numel();
    if (n == 0u) return Value::like(src, alloc);
    Value out = Value::likeUninit(src, alloc);
    auto run = [&]<class Elem>(Elem) {
        fn(keel::ArrayRef<Elem>(static_cast<const Elem *>(src.rawData()), n),
           keel::MutArrayRef<Elem>(static_cast<Elem *>(out.rawDataMut()), n));
    };
    switch (es) {
    case 1u:  run(keel::u8{});  break;
    case 2u:  run(keel::u16{}); break;
    case 4u:  run(keel::u32{}); break;
    case 8u:  run(keel::u64{}); break;
    case 16u: run(keel::c64{}); break;
    default:  return src;
    }
    return out;
}

/// Width-dispatched POD layout transform into zero-initialized `outDims` (`u8`/`u16`/`u32`/`u64`/`c64`).
template <class Fn>
[[nodiscard]] inline Value transformByElemWidthToDims(const Value &src, const Dims &outDims,
                                                      keel::Allocator *alloc, Fn &&fn)
{
    const keel::usize es = elementSize(src.type());
    if (es == 0u) return Value::forDims(outDims, src.type(), alloc);
    Value out = Value::forDims(outDims, src.type(), alloc);
    const keel::usize nIn = src.numel();
    const keel::usize nOut = out.numel();
    if (nIn == 0u || nOut == 0u) return out;
    auto run = [&]<class Elem>(Elem) {
        fn(keel::ArrayRef<Elem>(static_cast<const Elem *>(src.rawData()), nIn),
           keel::MutArrayRef<Elem>(static_cast<Elem *>(out.rawDataMut()), nOut));
    };
    switch (es) {
    case 1u:  run(keel::u8{});  break;
    case 2u:  run(keel::u16{}); break;
    case 4u:  run(keel::u32{}); break;
    case 8u:  run(keel::u64{}); break;
    case 16u: run(keel::c64{}); break;
    default:  break;
    }
    return out;
}

/// Visit mutable contiguous elements for any real numeric class (`DOUBLE`, `SINGLE`, `INT8..UINT64`).
template <class Fn>
inline bool visitRealNumericMut(Value &v, Fn &&fn)
{
    const keel::usize n = v.numel();
    switch (v.type()) {
    case ValueType::DOUBLE: fn(keel::MutArrayRef<keel::f64>(v.dataMut<keel::f64>(), n)); return true;
    case ValueType::SINGLE: fn(keel::MutArrayRef<keel::f32>(v.dataMut<keel::f32>(), n)); return true;
    case ValueType::INT8:   fn(keel::MutArrayRef<keel::i8>(v.dataMut<keel::i8>(), n));   return true;
    case ValueType::INT16:  fn(keel::MutArrayRef<keel::i16>(v.dataMut<keel::i16>(), n)); return true;
    case ValueType::INT32:  fn(keel::MutArrayRef<keel::i32>(v.dataMut<keel::i32>(), n)); return true;
    case ValueType::INT64:  fn(keel::MutArrayRef<keel::i64>(v.dataMut<keel::i64>(), n)); return true;
    case ValueType::UINT8:  fn(keel::MutArrayRef<keel::u8>(v.dataMut<keel::u8>(), n));   return true;
    case ValueType::UINT16: fn(keel::MutArrayRef<keel::u16>(v.dataMut<keel::u16>(), n)); return true;
    case ValueType::UINT32: fn(keel::MutArrayRef<keel::u32>(v.dataMut<keel::u32>(), n)); return true;
    case ValueType::UINT64: fn(keel::MutArrayRef<keel::u64>(v.dataMut<keel::u64>(), n)); return true;
    default:                return false;
    }
}

} // namespace numkit
