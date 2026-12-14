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
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    const keel::f64 *xp = xv.data();

    Value out = Value::forDimsUninit(x.dims(), ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
#if defined(NUMKIT_WITH_THREADS)
    keel::parallel_for(n, kTransformParallelThreshold, [=](keel::usize s, keel::usize e) {
        for (keel::usize i = s; i < e; ++i)
            od[i] = fn(xp[i]);
    });
#else
    for (keel::usize i = 0u; i < n; ++i)
        od[i] = fn(xp[i]);
#endif
    return wantSingle ? narrowDoubleToSingle(out, mr) : out;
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
    keel::f64 *od = out.doubleDataMut();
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
        return narrowDoubleToSingleIf(Value::scalar(fn(args.toScalar()...), mr), anySingle, mr);
    for (keel::usize k = 0u; k < sizeof...(Args); ++k) {
        if (numels[k] != 1u && numels[k] != nMax) {
            throw Error(keel::format("{}: Non-scalar arguments must match in size.", fnName),
                        0, 0, fnName, "", keel::format_small<96>("numkit:{}:size", fnName));
        }
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::f64 *ptrs[sizeof...(Args)] = {args.viewDouble(scratch).data()...};
    Value out = detail_transform::evalSameNumelTuple<sizeof...(Args)>(
        ptrs, numels, nMax, ref->dims(), fn, mr, detail_transform::MakeIdxSeq<sizeof...(Args)>{});
    return narrowDoubleToSingleIf(out, anySingle, mr);
}

} // namespace numkit
