// src/value_tensor_construct.cpp
//
// Pure L0 array construction and shape-query operations over numkit::Value.

#include <numkit/value/tensor_ops.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit {

namespace {

inline void fillOnes(Value &v, ValueType t)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    switch (t) {
    case ValueType::DOUBLE:  { auto *p = v.doubleDataMut();  keel::fill(p, p + n, 1.0); break; }
    case ValueType::SINGLE:  { auto *p = v.singleDataMut();  keel::fill(p, p + n, 1.0f); break; }
    case ValueType::LOGICAL: { auto *p = v.logicalDataMut(); keel::fill(p, p + n, keel::u8{1}); break; }
    case ValueType::INT8:    { auto *p = v.int8DataMut();    keel::fill(p, p + n, keel::i8{1}); break; }
    case ValueType::INT16:   { auto *p = v.int16DataMut();   keel::fill(p, p + n, keel::i16{1}); break; }
    case ValueType::INT32:   { auto *p = v.int32DataMut();   keel::fill(p, p + n, keel::i32{1}); break; }
    case ValueType::INT64:   { auto *p = v.int64DataMut();   keel::fill(p, p + n, keel::i64{1}); break; }
    case ValueType::UINT8:   { auto *p = v.uint8DataMut();   keel::fill(p, p + n, keel::u8{1}); break; }
    case ValueType::UINT16:  { auto *p = v.uint16DataMut();  keel::fill(p, p + n, keel::u16{1}); break; }
    case ValueType::UINT32:  { auto *p = v.uint32DataMut();  keel::fill(p, p + n, keel::u32{1}); break; }
    case ValueType::UINT64:  { auto *p = v.uint64DataMut();  keel::fill(p, p + n, keel::u64{1}); break; }
    default:
        throw Error("ones: unsupported type for fill",
                    0, 0, "ones", "", "numkit:ones:badType");
    }
}

inline void nanInfFill(Value &v, keel::f64 fillD, keel::f32 fillS, ValueType t)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    if (t == ValueType::DOUBLE) {
        auto *p = v.doubleDataMut();
        keel::fill(p, p + n, fillD);
    } else if (t == ValueType::SINGLE) {
        auto *p = v.singleDataMut();
        keel::fill(p, p + n, fillS);
    }
}

ValueType colonOutType(const Value *ops, keel::usize n)
{
    ValueType nonDouble = ValueType::DOUBLE;
    bool found = false;
    for (keel::usize i = 0u; i < n; ++i) {
        const ValueType t = ops[i].type();
        if (t == ValueType::DOUBLE) continue;
        if (!found) {
            nonDouble = t;
            found = true;
        } else if (t != nonDouble) {
            throw Error("colon: operands must be all the same type, "
                        "or mixed with real scalar doubles",
                        0, 0, "colon", "", "numkit:colon:typeMix");
        }
    }
    return nonDouble;
}

} // namespace

Value zeros(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    return createMatrix({rows, cols, pages}, ValueType::DOUBLE, mr);
}

Value zerosND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr)
{
    return createMatrixND(dims, nDims, ValueType::DOUBLE, mr);
}

Value zeros(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    ValueType t = ValueType::DOUBLE;
    auto dimArgs = extractTypeArg(args, t);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "zeros", scratch.allocator());
    stripTrailingOnes(d);
    return createMatrixND(d.data(), d.size(), t, mr);
}

Value ones(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    auto m = createMatrix({rows, cols, pages}, ValueType::DOUBLE, mr);
    keel::f64 *p = m.doubleDataMut();
    keel::fill(p, p + m.numel(), 1.0);
    return m;
}

Value onesND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr)
{
    auto m = createMatrixND(dims, nDims, ValueType::DOUBLE, mr);
    keel::f64 *p = m.doubleDataMut();
    keel::fill(p, p + m.numel(), 1.0);
    return m;
}

Value ones(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    ValueType t = ValueType::DOUBLE;
    auto dimArgs = extractTypeArg(args, t);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "ones", scratch.allocator());
    stripTrailingOnes(d);
    auto m = createMatrixND(d.data(), d.size(), t, mr);
    fillOnes(m, t);
    return m;
}

Value eye(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    auto m = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    for (keel::usize i = 0u; i < keel::min(rows, cols); ++i)
        m.elem(i, i) = 1.0;
    return m;
}

Value eye(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 1u, 4u, "eye");
    ValueType t = ValueType::DOUBLE;
    auto dimArgs = extractTypeArg(args, t);
    auto d = parseDimsArgs(dimArgs, "eye");
    if (t == ValueType::DOUBLE)
        return eye(d.rows, d.cols, mr);
    auto m = Value::matrix(d.rows, d.cols, t, mr);
    const keel::usize k = keel::min(d.rows, d.cols);
    switch (t) {
    case ValueType::SINGLE: { auto *p = m.singleDataMut();  for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1.0f; break; }
    case ValueType::LOGICAL:{ auto *p = m.logicalDataMut(); for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::INT8:   { auto *p = m.int8DataMut();    for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::INT16:  { auto *p = m.int16DataMut();   for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::INT32:  { auto *p = m.int32DataMut();   for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::INT64:  { auto *p = m.int64DataMut();   for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::UINT8:  { auto *p = m.uint8DataMut();   for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::UINT16: { auto *p = m.uint16DataMut();  for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::UINT32: { auto *p = m.uint32DataMut();  for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::UINT64: { auto *p = m.uint64DataMut();  for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    default:
        throw Error("eye: unsupported type", 0, 0, "eye", "", "numkit:eye:badType");
    }
    return m;
}

Value trueArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::logicalScalar(true, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(args, "true", scratch.allocator());
    stripTrailingOnes(d);
    auto v = createMatrixND(d.data(), d.size(), ValueType::LOGICAL, mr);
    keel::u8 *p = v.logicalDataMut();
    keel::fill(p, p + v.numel(), keel::u8{1});
    return v;
}

Value falseArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::logicalScalar(false, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(args, "false", scratch.allocator());
    stripTrailingOnes(d);
    return createMatrixND(d.data(), d.size(), ValueType::LOGICAL, mr);
}

Value nanArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::scalar(keel::Limits<keel::f64>::quiet_nan(), mr);
    ValueType t = ValueType::DOUBLE;
    auto dimArgs = extractTypeArg(args, t);
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE)
        throw Error("nan: type must be 'double' or 'single' (NaN is float-only)",
                    0, 0, "nan", "", "numkit:nan:badType");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "nan", scratch.allocator());
    stripTrailingOnes(d);
    auto m = createMatrixND(d.data(), d.size(), t, mr);
    nanInfFill(m, keel::Limits<keel::f64>::quiet_nan(),
               keel::Limits<keel::f32>::quiet_nan(), t);
    return m;
}

Value infArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::scalar(keel::Limits<keel::f64>::infinity(), mr);
    ValueType t = ValueType::DOUBLE;
    auto dimArgs = extractTypeArg(args, t);
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE)
        throw Error("inf: type must be 'double' or 'single' (Inf is float-only)",
                    0, 0, "inf", "", "numkit:inf:badType");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "inf", scratch.allocator());
    stripTrailingOnes(d);
    auto m = createMatrixND(d.data(), d.size(), t, mr);
    nanInfFill(m, keel::Limits<keel::f64>::infinity(),
               keel::Limits<keel::f32>::infinity(), t);
    return m;
}

Value colon(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 2u, 3u, "colon");
    if (args.size() == 2u) {
        const ValueType t = colonOutType(args.data(), 2u);
        return Value::colonRangeTyped(args[0].toScalar(), args[1].toScalar(), t, mr);
    }
    const ValueType t = colonOutType(args.data(), 3u);
    return Value::colonRangeTyped(args[0].toScalar(), args[1].toScalar(), args[2].toScalar(), t, mr);
}

Value size(const Value &x, keel::Allocator *mr)
{
    const auto &dims = x.dims();
    const keel::i32 n = keel::max(2, dims.ndim());
    auto sv = Value::matrix(1u, keel::as<keel::usize>(n), ValueType::DOUBLE, mr);
    keel::f64 *out = sv.doubleDataMut();
    for (keel::i32 i = 0; i < n; ++i)
        out[i] = keel::as<keel::f64>(dims.dim(i));
    return sv;
}

Value size(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return Value::scalar(keel::as<keel::f64>(x.dims().dimSize(dim - 1)), mr);
}

void size(const Value &x, const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!dim.isUnset()) {
        argcheck::checkNargout(outs.size(), 1u, "size");
        if (!outs.empty())
            outs[0] = size(x, argcheck::dimArg(dim, "size"), mr);
        return;
    }
    if (outs.size() > 1u) {
        const auto &dims = x.dims();
        for (keel::usize i = 0u; i < outs.size(); ++i) {
            keel::f64 v = 0.0;
            if (i + 1u < outs.size()) {
                v = keel::as<keel::f64>(dims.dim(keel::as<keel::i32>(i)));
            } else {
                keel::usize prod = 1u;
                for (keel::i32 j = keel::as<keel::i32>(i); j < dims.ndim(); ++j)
                    prod *= dims.dim(j);
                if (dims.ndim() <= keel::as<keel::i32>(i)) prod = 1u;
                v = keel::as<keel::f64>(prod);
            }
            outs[i] = Value::scalar(v, mr);
        }
        return;
    }
    if (!outs.empty())
        outs[0] = size(x, mr);
}

void size(const Value &x, keel::ArrayRef<Value> dims, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (dims.empty()) {
        size(x, Value{}, outs, mr);
        return;
    }
    if (dims.size() == 1u) {
        const Value &d0 = dims[0];
        if (d0.numel() <= 1u) {
            size(x, d0, outs, mr);
            return;
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> dv = d0.viewDouble(scratch);
        const keel::usize m = dv.size();
        if (outs.size() > 1u) {
            argcheck::checkNargout(outs.size(), m, "size");
            for (keel::usize i = 0u; i < outs.size(); ++i) {
                const keel::i32 d = argcheck::dimArg(Value::scalar(dv[i], scratch.allocator()), "size");
                outs[i] = size(x, d, mr);
            }
            return;
        }
        Value out = Value::matrix(1u, m, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0u; i < m; ++i) {
            const keel::i32 d = argcheck::dimArg(Value::scalar(dv[i], scratch.allocator()), "size");
            dst[i] = keel::as<keel::f64>(x.dims().dimSize(d - 1));
        }
        if (!outs.empty()) outs[0] = keel::move(out);
        return;
    }
    const keel::usize m = dims.size();
    if (outs.size() > 1u) {
        if (outs.size() > m)
            argcheck::checkNargout(outs.size(), m, "size");
        for (keel::usize i = 0u; i < outs.size(); ++i)
            outs[i] = size(x, argcheck::dimArg(dims[i], "size"), mr);
        return;
    }
    Value out = Value::matrix(1u, m, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0u; i < m; ++i)
        dst[i] = keel::as<keel::f64>(x.dims().dimSize(argcheck::dimArg(dims[i], "size") - 1));
    if (!outs.empty()) outs[0] = keel::move(out);
}

keel::Tuple<Value, Value> sizePair(const Value &x, keel::Allocator *mr)
{
    const auto &dims = x.dims();
    return keel::make_tuple(
        Value::scalar(keel::as<keel::f64>(dims.rows()), mr),
        Value::scalar(keel::as<keel::f64>(dims.cols()), mr));
}

Value length(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty() || x.numel() == 0u)
        return Value::scalar(0.0, mr);
    const auto &dims = x.dims();
    const keel::f64 len = keel::as<keel::f64>(keel::max({dims.rows(), dims.cols(), dims.pages()}));
    return Value::scalar(len, mr);
}

Value numel(const Value &x, keel::Allocator *mr)
{
    return Value::scalar(keel::as<keel::f64>(x.numel()), mr);
}

Value ndims(const Value &x, keel::Allocator *mr)
{
    return Value::scalar(keel::as<keel::f64>(x.dims().ndims()), mr);
}

} // namespace numkit
