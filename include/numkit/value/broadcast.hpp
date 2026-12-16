#pragma once
// include/numkit/value/broadcast.hpp
//
// Shape-preserving N-D broadcast execution and empty/promotion helpers over `numkit::Value`.

#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <keel/vmath.h>

#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit {

inline constexpr keel::usize kElementwiseThreshold      =  16u * 1024u;
#if defined(__EMSCRIPTEN__)
inline constexpr keel::usize kCheapElementwiseThreshold = 4u * 1024u * 1024u;
#else
inline constexpr keel::usize kCheapElementwiseThreshold =     256u * 1024u;
#endif
inline constexpr keel::usize kTranscendentalThreshold   =   4u * 1024u;

#if defined(__EMSCRIPTEN__)
inline constexpr keel::usize kSimdInlineThreshold = 0u;
#else
inline constexpr keel::usize kSimdInlineThreshold = 256u * 1024u;
#endif

inline constexpr keel::u32 kElementwiseMaxWorkers = 6u;

/// Promote pair to complex if either operand is complex.
[[nodiscard]] inline keel::Pair<Value, Value> promoteToComplex(const Value &a, const Value &b,
                                                               keel::Allocator *mr = nullptr)
{
    Value ca = a, cb = b;
    if (a.isComplex() && !b.isComplex())
        numkit::coerce::promoteToComplex(cb, mr);
    else if (!a.isComplex() && b.isComplex())
        numkit::coerce::promoteToComplex(ca, mr);
    return {ca, cb};
}

/// 2D implicit expansion check: returns true if dims match or one is 1.
[[nodiscard]] inline bool broadcastDims(keel::usize ar, keel::usize ac, keel::usize br, keel::usize bc,
                                        keel::usize &outR, keel::usize &outC) noexcept
{
    if (ar != br && ar != 1u && br != 1u) return false;
    if (ac != bc && ac != 1u && bc != 1u) return false;
    outR = (ar == 1u) ? br : ar;
    outC = (ac == 1u) ? bc : ac;
    return true;
}

/// Shape-preserving empty result for a binary op where at least one operand is empty.
[[nodiscard]] inline Value emptyResultForBinary(const Value &a, const Value &b,
                                                ValueType outType, keel::Allocator *mr = nullptr);

/// Arithmetic output type promotion: complex > single > integer > double.
[[nodiscard]] inline ValueType arithOutType(const Value &a, const Value &b) noexcept
{
    if (a.isComplex() || b.isComplex()) {
        const bool isS = (a.type() == ValueType::SINGLE || a.type() == ValueType::COMPLEX_SINGLE ||
                          b.type() == ValueType::SINGLE || b.type() == ValueType::COMPLEX_SINGLE);
        return isS ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    }
    if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE) return ValueType::SINGLE;
    if (isIntegerType(a.type())) return a.type();
    if (isIntegerType(b.type())) return b.type();
    return ValueType::DOUBLE;
}

[[nodiscard]] inline Value emptyArithResult(const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    return emptyResultForBinary(a, b, arithOutType(a, b), mr);
}

inline void validateBroadcastDimsOrThrow(const Value &a, const Value &b, Dims &outD,
                                         keel::StringRef lineTag = "broadcast")
{
    if (broadcastDimsND(a.dims(), b.dims(), outD))
        return;
    if (a.dims().ndim() >= 4 || b.dims().ndim() >= 4) {
        throw numkit::Error("ND dimensions must broadcast: each axis must match or be 1");
    }
    if (a.dims().is3D() || b.dims().is3D()) {
        throw numkit::Error("3D dimensions must broadcast: each axis must match or be 1");
    }
    auto msg = keel::format("Matrix dimensions must agree. a=[{}x{}], b=[{}x{}] ({})",
                            a.dims().rows(), a.dims().cols(),
                            b.dims().rows(), b.dims().cols(), lineTag);
    throw numkit::Error(msg.c_str());
}

[[nodiscard]] inline Value emptyResultForBinary(const Value &a, const Value &b,
                                                ValueType outType, keel::Allocator *mr)
{
    Dims outD;
    validateBroadcastDimsOrThrow(a, b, outD, "emptyResultForBinary");
    return createForDims(outD, outType, mr);
}

[[nodiscard]] inline keel::vmath::CoalescedBroadcast coalesceValueBroadcast(const Dims &da,
                                                                            const Dims &db,
                                                                            const Dims &outD)
{
    keel::usize bufA[Dims::kMaxRank];
    keel::usize bufB[Dims::kMaxRank];
    keel::usize bufOut[Dims::kMaxRank];
    const keel::usize nA = keel::as<keel::usize>(da.ndim());
    const keel::usize nB = keel::as<keel::usize>(db.ndim());
    const keel::usize nO = keel::as<keel::usize>(outD.ndim());
    da.toPaddedArray(keel::MutArrayRef<keel::usize>(bufA, nA), 1u);
    db.toPaddedArray(keel::MutArrayRef<keel::usize>(bufB, nB), 1u);
    outD.toPaddedArray(keel::MutArrayRef<keel::usize>(bufOut, nO), 1u);
    return keel::vmath::coalesce_broadcast_nd(
        keel::ArrayRef<keel::usize>(bufA, nA),
        keel::ArrayRef<keel::usize>(bufB, nB),
        keel::ArrayRef<keel::usize>(bufOut, nO));
}

template <typename Ta, typename Tb, typename Tout, typename Op>
inline void runValueBroadcast(const Ta *pa, const Dims &da,
                              const Tb *pb, const Dims &db,
                              Tout *dst, const Dims &outD, Op op,
                              keel::usize parThresh = kCheapElementwiseThreshold)
{
    keel::usize bufA[Dims::kMaxRank];
    keel::usize bufB[Dims::kMaxRank];
    keel::usize bufOut[Dims::kMaxRank];
    const keel::usize nA = keel::as<keel::usize>(da.ndim());
    const keel::usize nB = keel::as<keel::usize>(db.ndim());
    const keel::usize nO = keel::as<keel::usize>(outD.ndim());
    da.toPaddedArray(keel::MutArrayRef<keel::usize>(bufA, nA), 1u);
    db.toPaddedArray(keel::MutArrayRef<keel::usize>(bufB, nB), 1u);
    outD.toPaddedArray(keel::MutArrayRef<keel::usize>(bufOut, nO), 1u);
#if !defined(NUMKIT_WITH_THREADS)
    parThresh = keel::Limits<keel::usize>::kMax;
#endif
    keel::vmath::broadcast_nd(
        pa, keel::ArrayRef<keel::usize>(bufA, nA),
        pb, keel::ArrayRef<keel::usize>(bufB, nB),
        dst, keel::ArrayRef<keel::usize>(bufOut, nO),
        keel::move(op), parThresh, kElementwiseMaxWorkers);
}

template <typename Tin, typename Tout, typename Op>
inline void runValueUnaryMap(const Tin *src, Tout *dst, keel::usize n, Op op,
                             keel::usize parThresh = kCheapElementwiseThreshold)
{
#if !defined(NUMKIT_WITH_THREADS)
    parThresh = keel::Limits<keel::usize>::kMax;
#endif
    keel::vmath::unary_map(src, dst, n, keel::move(op), parThresh, kElementwiseMaxWorkers);
}

[[nodiscard]] inline Value allocStringForDims(const Dims &d, keel::Allocator *mr)
{
    const keel::i32 nd = d.ndim();
    if (nd >= 4) {
        keel::usize buf[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i) buf[i] = d.dim(i);
        return strings::arrayND(buf, nd, mr);
    }
    if (nd == 3) return strings::array3D(d.rows(), d.cols(), d.pages(), mr);
    return strings::array(d.rows(), d.cols(), mr);
}

template <typename Fn>
inline void forEachBroadcastND(const Dims &da, const Dims &db, const Dims &outD, Fn &&fn)
{
    const keel::usize total = outD.numel();
    const keel::i32 nd = outD.ndim();
    keel::usize coords[Dims::kMaxRank] = {}, stA[Dims::kMaxRank] = {}, stB[Dims::kMaxRank] = {};
    keel::usize sA = 1u, sB = 1u;
    for (keel::i32 k = 0; k < nd; ++k) {
        const keel::usize dimA = (k < da.ndim()) ? da.dim(k) : 1u;
        const keel::usize dimB = (k < db.ndim()) ? db.dim(k) : 1u;
        stA[k] = (dimA == 1u) ? 0u : sA; sA *= dimA;
        stB[k] = (dimB == 1u) ? 0u : sB; sB *= dimB;
    }
    keel::usize ia = 0u, ib = 0u;
    for (keel::usize outIdx = 0u; outIdx < total; ++outIdx) {
        fn(outIdx, ia, ib);
        for (keel::i32 d = 0; d < nd; ++d) {
            if (++coords[d] < outD.dim(d)) { ia += stA[d]; ib += stB[d]; break; }
            ia -= (outD.dim(d) - 1u) * stA[d];
            ib -= (outD.dim(d) - 1u) * stB[d];
            coords[d] = 0u;
        }
    }
}

} // namespace numkit
