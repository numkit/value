// src/tensor_find.cpp
//
// Pure L0 find, nnz, and nonzeros operations over numkit::Value.

#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/sparse_ops.hpp>
#include "tensor_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {

namespace {

template <typename T, typename Reader>
Value collectTypedNonzeros(const Value &x, ValueType outType, Reader read, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<T> vals(scratch.allocator());
    tensor_detail::forEachNonzero(x, [&](keel::usize i) { vals.push_back(read(i)); });
    auto r = Value::matrix(vals.size(), 1u, outType, mr);
    if (!vals.empty()) {
        T *dst = nullptr;
        if constexpr (keel::IsSame<T, keel::u8>) {
            dst = (outType == ValueType::LOGICAL) ? r.logicalSpanMut().data() : r.template dataMut<keel::u8>();
        } else {
            dst = r.template dataMut<T>();
        }
        keel::mem_copy(dst, vals.data(), vals.size() * sizeof(T));
    }
    return r;
}

template <typename T>
keel::usize countNonzeroTyped(const T *p, keel::usize n) noexcept
{
    keel::usize cnt = 0u;
    for (keel::usize i = 0u; i < n; ++i)
        if (p[i] != T{0}) ++cnt;
    return cnt;
}

template <typename C>
keel::usize countNonzeroComplex(const C *p, keel::usize n) noexcept
{
    using R = typename C::ValueType;
    keel::usize cnt = 0u;
    for (keel::usize i = 0u; i < n; ++i)
        if (p[i].real() != R(0) || p[i].imag() != R(0)) ++cnt;
    return cnt;
}

} // namespace

Value find(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse()) {
        Value oi, oj, ov;
        sparseFind(x, 0u, false, oi, oj, ov, 1u, mr);
        return oi;
    }
    if (!x.isLogical() && x.type() != ValueType::DOUBLE)
        return find(x, 0u, false, mr);

    const keel::usize n = x.numel();
    const keel::usize cnt = x.isLogical()
        ? countNonzeroTyped(x.logicalSpan().data(), n)
        : countNonzeroTyped(x.data<keel::f64>(), n);
    const bool isEmpty00 = x.isEmpty() && !x.dims().is3D() && x.dims().ndim() <= 2
                           && x.dims().rows() == 0u && x.dims().cols() == 0u;
    const bool rowResult = !x.dims().is3D() && x.dims().rows() == 1u;
    auto r = (cnt == 0u && isEmpty00)
                 ? Value::matrix(0u, 0u, ValueType::DOUBLE, mr)
                 : (rowResult ? Value::matrixUninit(1u, cnt, ValueType::DOUBLE, mr)
                              : Value::matrixUninit(cnt, 1u, ValueType::DOUBLE, mr));
    if (cnt > 0u) {
        keel::f64 *dst = r.dataMut<keel::f64>();
        keel::usize pos = 0u;
        if (x.isLogical()) {
            const keel::u8 *p = x.logicalSpan().data();
            for (keel::usize i = 0u; i < n; ++i)
                if (p[i] != 0u) dst[pos++] = keel::index_0_to_1_f64(i);
        } else {
            const keel::f64 *p = x.data<keel::f64>();
            for (keel::usize i = 0u; i < n; ++i)
                if (p[i] != 0.0) dst[pos++] = keel::index_0_to_1_f64(i);
        }
    }
    return r;
}

Value find(const Value &x, keel::usize k, bool fromLast, keel::Allocator *mr)
{
    if (k == 0u && (x.isLogical() || x.type() == ValueType::DOUBLE))
        return find(x, mr);
    Value out;
    find(x, k, fromLast, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void find(const Value &x, keel::usize k, bool fromLast, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    if (x.isSparse()) {
        Value oi, oj, ov;
        sparseFind(x, k, fromLast, oi, oj, ov, outs.size(), mr);
        if (outs.size() >= 1u) outs[0] = oi;
        if (outs.size() >= 2u) outs[1] = oj;
        if (outs.size() >= 3u) outs[2] = ov;
        return;
    }

    if (outs.size() == 1u && k == 0u && (x.isLogical() || x.type() == ValueType::DOUBLE)) {
        outs[0] = find(x, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> lin(scratch.allocator());
    tensor_detail::forEachNonzero(x, [&](keel::usize i) { lin.push_back(i); });

    keel::usize start = 0u;
    keel::usize count = lin.size();
    if (k > 0u && k < lin.size()) {
        count = k;
        start = fromLast ? (lin.size() - k) : 0u;
    }

    const bool isEmpty00 = x.isEmpty() && !x.dims().is3D() && x.dims().ndim() <= 2
                           && x.dims().rows() == 0u && x.dims().cols() == 0u;
    const keel::usize R = x.dims().rows() == 0u ? 1u : x.dims().rows();
    const bool rowResult = !x.dims().is3D() && x.dims().rows() == 1u;
    auto mk = [&](ValueType t) {
        if (count == 0u && isEmpty00)
            return Value::matrix(0u, 0u, t, mr);
        return rowResult ? Value::matrix(1u, count, t, mr)
                         : Value::matrix(count, 1u, t, mr);
    };

    if (outs.size() == 1u) {
        Value r = mk(ValueType::DOUBLE);
        keel::f64 *rd = r.dataMut<keel::f64>();
        for (keel::usize t = 0u; t < count; ++t)
            rd[t] = keel::as<keel::f64>(lin[start + t] + 1u);
        outs[0] = keel::move(r);
        return;
    }

    Value rowV = mk(ValueType::DOUBLE);
    Value colV = mk(ValueType::DOUBLE);
    keel::f64 *rd = rowV.dataMut<keel::f64>();
    keel::f64 *cd = colV.dataMut<keel::f64>();
    for (keel::usize t = 0u; t < count; ++t) {
        const keel::usize i = lin[start + t];
        rd[t] = keel::as<keel::f64>(i % R + 1u);
        cd[t] = keel::as<keel::f64>(i / R + 1u);
    }
    outs[0] = keel::move(rowV);
    outs[1] = keel::move(colV);

    if (outs.size() >= 3u) {
        auto copyTypedOut = [&](auto tag) {
            using T = decltype(tag);
            Value valV = mk(x.type());
            const T *src = x.data<T>();
            T *vd = valV.dataMut<T>();
            for (keel::usize t = 0u; t < count; ++t) vd[t] = src[lin[start + t]];
            outs[2] = keel::move(valV);
        };
        switch (x.type()) {
        case ValueType::COMPLEX:        copyTypedOut(keel::c64{}); break;
        case ValueType::COMPLEX_SINGLE: copyTypedOut(keel::c32{}); break;
        case ValueType::SINGLE:         copyTypedOut(keel::f32{}); break;
        case ValueType::INT8:           copyTypedOut(keel::i8{});  break;
        case ValueType::INT16:          copyTypedOut(keel::i16{}); break;
        case ValueType::INT32:          copyTypedOut(keel::i32{}); break;
        case ValueType::INT64:          copyTypedOut(keel::i64{}); break;
        case ValueType::UINT8:          copyTypedOut(keel::u8{});  break;
        case ValueType::UINT16:         copyTypedOut(keel::u16{}); break;
        case ValueType::UINT32:         copyTypedOut(keel::u32{}); break;
        case ValueType::UINT64:         copyTypedOut(keel::u64{}); break;
        case ValueType::LOGICAL: {
            Value valV = mk(ValueType::LOGICAL);
            const keel::u8 *src = x.logicalSpan().data();
            keel::u8 *vd = valV.logicalSpanMut().data();
            for (keel::usize t = 0u; t < count; ++t) vd[t] = src[lin[start + t]];
            outs[2] = keel::move(valV);
            break;
        }
        case ValueType::CHAR: {
            Value valV = mk(ValueType::CHAR);
            const keel::ArrayRef<char> src = x.span<char>();
            char *vd = valV.dataMut<char>();
            for (keel::usize t = 0u; t < count; ++t) vd[t] = src[lin[start + t]];
            outs[2] = keel::move(valV);
            break;
        }
        default: {
            Value valV = mk(ValueType::DOUBLE);
            keel::f64 *vd = valV.dataMut<keel::f64>();
            const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
            for (keel::usize t = 0u; t < count; ++t) vd[t] = xv[lin[start + t]];
            outs[2] = keel::move(valV);
            break;
        }
        }
    }
}

void find(const Value &x, const Value &k, const Value &dir, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const bool haveK = !k.isUnset() && !k.isEmpty();
    keel::usize kReq = 0u;
    if (haveK) {
        if (k.numel() != 1u)
            throw Error("find: Second argument must be a positive scalar integer.",
                        0, 0, "find", "", "numkit:find:badK");
        const keel::f64 kd = k.toScalar();
        if (!keel::is_finite(kd) || kd < 1.0 || kd != keel::floor(kd))
            throw Error("find: Second argument must be a positive scalar integer.",
                        0, 0, "find", "", "numkit:find:badK");
        kReq = keel::as<keel::usize>(kd);
    }
    bool fromLast = false;
    if (!dir.isUnset() && !dir.isEmpty()) {
        if (!dir.isText())
            throw Error("find: third argument must be 'first' or 'last'",
                        0, 0, "find", "", "numkit:find:badDir");
        keel::String d = dir.toString();
        d.to_ascii_lower_in_place();
        if (d == "last") fromLast = true;
        else if (d == "first") fromLast = false;
        else
            throw Error("find: third argument must be 'first' or 'last'",
                        0, 0, "find", "", "numkit:find:badDir");
    }
    const keel::usize kArg = haveK ? kReq : 0u;
    if (outs.size() <= 1u) {
        outs[0] = find(x, kArg, fromLast, mr);
        return;
    }
    const keel::usize nOut = keel::min<keel::usize>(outs.size(), 3u);
    find(x, kArg, fromLast, keel::MutArrayRef<Value>(outs.data(), nOut), mr);
}

Value nnz(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse())
        return Value::scalar(keel::as<keel::f64>(sparseCountNnz(x)), mr);
    const keel::usize n = x.numel();
    if (n == 0u)
        return Value::scalar(0.0, mr);
    keel::usize count = 0u;
    switch (x.type()) {
    case ValueType::LOGICAL:        count = countNonzeroTyped(x.logicalSpan().data(), n); break;
    case ValueType::DOUBLE:         count = countNonzeroTyped(x.data<keel::f64>(), n); break;
    case ValueType::SINGLE:         count = countNonzeroTyped(x.data<keel::f32>(), n); break;
    case ValueType::COMPLEX:        count = countNonzeroComplex(x.data<keel::c64>(), n); break;
    case ValueType::COMPLEX_SINGLE: count = countNonzeroComplex(x.data<keel::c32>(), n); break;
    case ValueType::INT8:           count = countNonzeroTyped(x.data<keel::i8>(), n); break;
    case ValueType::INT16:          count = countNonzeroTyped(x.data<keel::i16>(), n); break;
    case ValueType::INT32:          count = countNonzeroTyped(x.data<keel::i32>(), n); break;
    case ValueType::INT64:          count = countNonzeroTyped(x.data<keel::i64>(), n); break;
    case ValueType::UINT8:          count = countNonzeroTyped(x.data<keel::u8>(), n); break;
    case ValueType::UINT16:         count = countNonzeroTyped(x.data<keel::u16>(), n); break;
    case ValueType::UINT32:         count = countNonzeroTyped(x.data<keel::u32>(), n); break;
    case ValueType::UINT64:         count = countNonzeroTyped(x.data<keel::u64>(), n); break;
    default:
        throw Error("nnz/nonzeros: unsupported element type",
                    0, 0, "nnz", "", "numkit:nnz:badType");
    }
    return Value::scalar(keel::as<keel::f64>(count), mr);
}

Value nonzeros(const Value &x, keel::Allocator *mr)
{
    if (x.isSparse())
        return sparseNonzeros(x, mr);
    if (x.numel() == 0u) {
        const ValueType outT = (x.type() == ValueType::EMPTY) ? ValueType::DOUBLE : x.type();
        return Value::matrix(0u, 1u, outT, mr);
    }
    switch (x.type()) {
    case ValueType::LOGICAL:        { const auto *p = x.logicalSpan().data();        return collectTypedNonzeros<keel::u8> (x, ValueType::LOGICAL,        [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::DOUBLE:         { const auto *p = x.data<keel::f64>();         return collectTypedNonzeros<keel::f64>(x, ValueType::DOUBLE,         [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::SINGLE:         { const auto *p = x.data<keel::f32>();         return collectTypedNonzeros<keel::f32>(x, ValueType::SINGLE,         [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::COMPLEX:        { const auto *p = x.data<keel::c64>();        return collectTypedNonzeros<keel::c64>(x, ValueType::COMPLEX,        [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::COMPLEX_SINGLE: { const auto *p = x.data<keel::c32>();  return collectTypedNonzeros<keel::c32>(x, ValueType::COMPLEX_SINGLE, [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::INT8:           { const auto *p = x.data<keel::i8>();           return collectTypedNonzeros<keel::i8> (x, ValueType::INT8,           [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::INT16:          { const auto *p = x.data<keel::i16>();          return collectTypedNonzeros<keel::i16>(x, ValueType::INT16,          [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::INT32:          { const auto *p = x.data<keel::i32>();          return collectTypedNonzeros<keel::i32>(x, ValueType::INT32,          [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::INT64:          { const auto *p = x.data<keel::i64>();          return collectTypedNonzeros<keel::i64>(x, ValueType::INT64,          [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::UINT8:          { const auto *p = x.data<keel::u8>();          return collectTypedNonzeros<keel::u8> (x, ValueType::UINT8,          [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::UINT16:         { const auto *p = x.data<keel::u16>();         return collectTypedNonzeros<keel::u16>(x, ValueType::UINT16,         [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::UINT32:         { const auto *p = x.data<keel::u32>();         return collectTypedNonzeros<keel::u32>(x, ValueType::UINT32,         [&](keel::usize i) { return p[i]; }, mr); }
    case ValueType::UINT64:         { const auto *p = x.data<keel::u64>();         return collectTypedNonzeros<keel::u64>(x, ValueType::UINT64,         [&](keel::usize i) { return p[i]; }, mr); }
    default:
        throw Error("nonzeros: unsupported element type",
                    0, 0, "nonzeros", "", "numkit:nonzeros:badType");
    }
}

} // namespace numkit
