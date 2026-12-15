#pragma once
// include/numkit/value/value_out.hpp
//
// Multi-output tuple return helpers (`ValueOut<N>`, `moveValueOut`) for C++ toolbox APIs.

#include <keel/tuple.h>

#include <numkit/value/value.hpp>

namespace numkit {

template <keel::usize N> struct ValueTuple;
template <> struct ValueTuple<1u> { using Type = Value; };
template <> struct ValueTuple<2u> { using Type = keel::Tuple<Value, Value>; };
template <> struct ValueTuple<3u> { using Type = keel::Tuple<Value, Value, Value>; };
template <> struct ValueTuple<4u> { using Type = keel::Tuple<Value, Value, Value, Value>; };
template <> struct ValueTuple<5u> { using Type = keel::Tuple<Value, Value, Value, Value, Value>; };
template <> struct ValueTuple<6u> { using Type = keel::Tuple<Value, Value, Value, Value, Value, Value>; };
template <> struct ValueTuple<7u> { using Type = keel::Tuple<Value, Value, Value, Value, Value, Value, Value>; };
template <> struct ValueTuple<8u> { using Type = keel::Tuple<Value, Value, Value, Value, Value, Value, Value, Value>; };

template <keel::usize N>
using ValueOut = typename ValueTuple<N>::Type;

template <keel::usize N>
inline ValueOut<N> moveValueOut(Value (&buf)[N]) noexcept
{
    if constexpr (N == 1u) return keel::move(buf[0]);
    else if constexpr (N == 2u) return {keel::move(buf[0]), keel::move(buf[1])};
    else if constexpr (N == 3u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2])};
    else if constexpr (N == 4u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3])};
    else if constexpr (N == 5u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3]), keel::move(buf[4])};
    else if constexpr (N == 6u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3]), keel::move(buf[4]), keel::move(buf[5])};
    else if constexpr (N == 7u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3]), keel::move(buf[4]), keel::move(buf[5]), keel::move(buf[6])};
    else if constexpr (N == 8u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3]), keel::move(buf[4]), keel::move(buf[5]), keel::move(buf[6]), keel::move(buf[7])};
}

} // namespace numkit
