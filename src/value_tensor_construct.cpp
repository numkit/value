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
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {

namespace {

inline ValueType denseProtoType(const ProtoSpec &spec) noexcept
{
    if (spec.isComplex)
        return (spec.type == ValueType::SINGLE) ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    return spec.type;
}

inline Value buildSparseProto(keel::usize rows, keel::usize cols, const ProtoSpec &spec,
                              keel::f64 fillVal, bool diagOnly,
                              const char *fn, keel::Allocator *mr)
{
    const bool isLogical = (spec.type == ValueType::LOGICAL);
    if (!isLogical && spec.type != ValueType::DOUBLE) {
        throw Error("Sparse matrices must be double or logical",
                    0, 0, fn, "", "numkit:badPrototype");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::i64> ri(sa), ci(sa);
    keel::Array<keel::c64> cv(sa);
    if (diagOnly) {
        const keel::usize k = keel::min(rows, cols);
        ri.reserve(k);
        ci.reserve(k);
        cv.reserve(k);
        const keel::c64 z(fillVal, 0.0);
        for (keel::usize i = 0u; i < k; ++i) {
            ri.push_back(keel::as<keel::i64>(i));
            ci.push_back(keel::as<keel::i64>(i));
            cv.push_back(z);
        }
    } else if (fillVal != 0.0) {
        const keel::usize total = rows * cols;
        ri.reserve(total);
        ci.reserve(total);
        cv.reserve(total);
        const keel::c64 z(fillVal, 0.0);
        for (keel::usize c = 0u; c < cols; ++c) {
            for (keel::usize r = 0u; r < rows; ++r) {
                ri.push_back(keel::as<keel::i64>(r));
                ci.push_back(keel::as<keel::i64>(c));
                cv.push_back(z);
            }
        }
    }
    return SparseValueAccess::buildFromTripletArrays(rows, cols, isLogical, spec.isComplex, ri, ci, cv, mr);
}

inline void fillOnes(Value &v, ValueType t)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    switch (t) {
    case ValueType::DOUBLE:         { auto *p = v.dataMut<keel::f64>();        keel::fill(p, p + n, 1.0); break; }
    case ValueType::SINGLE:         { auto *p = v.dataMut<keel::f32>();        keel::fill(p, p + n, 1.0f); break; }
    case ValueType::COMPLEX:        { auto *p = v.dataMut<keel::c64>();       keel::fill(p, p + n, keel::c64{1.0, 0.0}); break; }
    case ValueType::COMPLEX_SINGLE: { auto *p = v.dataMut<keel::c32>(); keel::fill(p, p + n, keel::c32{1.0f, 0.0f}); break; }
    case ValueType::LOGICAL:        { auto *p = v.logicalSpanMut().data();       keel::fill(p, p + n, keel::u8{1}); break; }
    case ValueType::INT8:           { auto *p = v.dataMut<keel::i8>();          keel::fill(p, p + n, keel::i8{1}); break; }
    case ValueType::INT16:          { auto *p = v.dataMut<keel::i16>();         keel::fill(p, p + n, keel::i16{1}); break; }
    case ValueType::INT32:          { auto *p = v.dataMut<keel::i32>();         keel::fill(p, p + n, keel::i32{1}); break; }
    case ValueType::INT64:          { auto *p = v.dataMut<keel::i64>();         keel::fill(p, p + n, keel::i64{1}); break; }
    case ValueType::UINT8:          { auto *p = v.dataMut<keel::u8>();         keel::fill(p, p + n, keel::u8{1}); break; }
    case ValueType::UINT16:         { auto *p = v.dataMut<keel::u16>();        keel::fill(p, p + n, keel::u16{1}); break; }
    case ValueType::UINT32:         { auto *p = v.dataMut<keel::u32>();        keel::fill(p, p + n, keel::u32{1}); break; }
    case ValueType::UINT64:         { auto *p = v.dataMut<keel::u64>();        keel::fill(p, p + n, keel::u64{1}); break; }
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
        auto *p = v.dataMut<keel::f64>();
        keel::fill(p, p + n, fillD);
    } else if (t == ValueType::SINGLE) {
        auto *p = v.dataMut<keel::f32>();
        keel::fill(p, p + n, fillS);
    } else if (t == ValueType::COMPLEX) {
        auto *p = v.dataMut<keel::c64>();
        keel::fill(p, p + n, keel::c64{fillD, 0.0});
    } else if (t == ValueType::COMPLEX_SINGLE) {
        auto *p = v.dataMut<keel::c32>();
        keel::fill(p, p + n, keel::c32{fillS, 0.0f});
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
    ProtoSpec spec;
    auto dimArgs = extractProtoArg(args, spec, "zeros");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "zeros", scratch.allocator());
    stripTrailingOnes(d);
    if (spec.isSparse) {
        if (d.size() > 2u)
            throw Error("zeros: N-D sparse arrays are not supported", 0, 0, "zeros", "", "numkit:zeros:sparseND");
        return buildSparseProto(d[0], d[1], spec, 0.0, false, "zeros", mr);
    }
    return createMatrixND(d.data(), d.size(), denseProtoType(spec), mr);
}

Value ones(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr)
{
    auto m = createMatrix({rows, cols, pages}, ValueType::DOUBLE, mr);
    keel::f64 *p = m.dataMut<keel::f64>();
    keel::fill(p, p + m.numel(), 1.0);
    return m;
}

Value onesND(const keel::usize *dims, keel::usize nDims, keel::Allocator *mr)
{
    auto m = createMatrixND(dims, nDims, ValueType::DOUBLE, mr);
    keel::f64 *p = m.dataMut<keel::f64>();
    keel::fill(p, p + m.numel(), 1.0);
    return m;
}

Value ones(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    ProtoSpec spec;
    auto dimArgs = extractProtoArg(args, spec, "ones");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "ones", scratch.allocator());
    stripTrailingOnes(d);
    if (spec.isSparse) {
        if (d.size() > 2u)
            throw Error("ones: N-D sparse arrays are not supported", 0, 0, "ones", "", "numkit:ones:sparseND");
        return buildSparseProto(d[0], d[1], spec, 1.0, false, "ones", mr);
    }
    const ValueType vt = denseProtoType(spec);
    auto m = createMatrixND(d.data(), d.size(), vt, mr);
    fillOnes(m, vt);
    return m;
}

Value eye(keel::usize rows, keel::usize cols, keel::Allocator *mr)
{
    auto m = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    for (keel::usize i = 0u; i < keel::min(rows, cols); ++i)
        doubleElemMut(m, i, i) = 1.0;
    return m;
}

Value eye(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::scalar(1.0, mr);
    ProtoSpec spec;
    auto dimArgs = extractProtoArg(args, spec, "eye");
    if (dimArgs.size() > 2u || (dimArgs.size() == 1u && !dimArgs[0].isScalar() && dimArgs[0].numel() > 2u))
        throw Error("eye: N-D inputs are not supported", 0, 0, "eye", "", "numkit:eye:nd");
    auto d = parseDimsArgs(dimArgs, "eye");
    if (spec.isSparse)
        return buildSparseProto(d.rows, d.cols, spec, 1.0, true, "eye", mr);
    const ValueType t = denseProtoType(spec);
    if (t == ValueType::DOUBLE)
        return eye(d.rows, d.cols, mr);
    auto m = Value::matrix(d.rows, d.cols, t, mr);
    const keel::usize k = keel::min(d.rows, d.cols);
    switch (t) {
    case ValueType::SINGLE:         { auto *p = m.dataMut<keel::f32>();        for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1.0f; break; }
    case ValueType::COMPLEX:        { auto *p = m.dataMut<keel::c64>();       for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = keel::c64{1.0, 0.0}; break; }
    case ValueType::COMPLEX_SINGLE: { auto *p = m.dataMut<keel::c32>(); for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = keel::c32{1.0f, 0.0f}; break; }
    case ValueType::LOGICAL:        { auto *p = m.logicalSpanMut().data();       for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::INT8:           { auto *p = m.dataMut<keel::i8>();          for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::INT16:          { auto *p = m.dataMut<keel::i16>();         for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::INT32:          { auto *p = m.dataMut<keel::i32>();         for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::INT64:          { auto *p = m.dataMut<keel::i64>();         for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::UINT8:          { auto *p = m.dataMut<keel::u8>();         for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::UINT16:         { auto *p = m.dataMut<keel::u16>();        for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::UINT32:         { auto *p = m.dataMut<keel::u32>();        for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::UINT64:         { auto *p = m.dataMut<keel::u64>();        for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    default:
        throw Error("eye: unsupported type", 0, 0, "eye", "", "numkit:eye:badType");
    }
    return m;
}

Value trueArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::logicalScalar(true, mr);
    ProtoSpec spec;
    spec.type = ValueType::LOGICAL;
    auto dimArgs = extractProtoArg(args, spec, "true", false);
    if (spec.hasLike && spec.type != ValueType::LOGICAL)
        throw Error("true: 'like' prototype must be logical", 0, 0, "true", "", "numkit:true:badProto");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "true", scratch.allocator());
    stripTrailingOnes(d);
    if (spec.isSparse) {
        if (d.size() > 2u)
            throw Error("true: N-D sparse arrays are not supported", 0, 0, "true", "", "numkit:true:sparseND");
        return buildSparseProto(d[0], d[1], spec, 1.0, false, "true", mr);
    }
    auto v = createMatrixND(d.data(), d.size(), ValueType::LOGICAL, mr);
    keel::u8 *p = v.logicalSpanMut().data();
    keel::fill(p, p + v.numel(), keel::u8{1});
    return v;
}

Value falseArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::logicalScalar(false, mr);
    ProtoSpec spec;
    spec.type = ValueType::LOGICAL;
    auto dimArgs = extractProtoArg(args, spec, "false", false);
    if (spec.hasLike && spec.type != ValueType::LOGICAL)
        throw Error("false: 'like' prototype must be logical", 0, 0, "false", "", "numkit:false:badProto");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "false", scratch.allocator());
    stripTrailingOnes(d);
    if (spec.isSparse) {
        if (d.size() > 2u)
            throw Error("false: N-D sparse arrays are not supported", 0, 0, "false", "", "numkit:false:sparseND");
        return buildSparseProto(d[0], d[1], spec, 0.0, false, "false", mr);
    }
    return createMatrixND(d.data(), d.size(), ValueType::LOGICAL, mr);
}

Value nanArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::scalar(keel::Limits<keel::f64>::quiet_nan(), mr);
    ProtoSpec spec;
    auto dimArgs = extractProtoArg(args, spec, "nan");
    if (spec.type != ValueType::DOUBLE && spec.type != ValueType::SINGLE)
        throw Error("nan: type must be 'double' or 'single' (NaN is float-only)",
                    0, 0, "nan", "", "numkit:nan:badType");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "nan", scratch.allocator());
    stripTrailingOnes(d);
    const keel::f64 nanD = keel::Limits<keel::f64>::quiet_nan();
    if (spec.isSparse) {
        if (d.size() > 2u)
            throw Error("nan: N-D sparse arrays are not supported", 0, 0, "nan", "", "numkit:nan:sparseND");
        return buildSparseProto(d[0], d[1], spec, nanD, false, "nan", mr);
    }
    const ValueType vt = denseProtoType(spec);
    auto m = createMatrixND(d.data(), d.size(), vt, mr);
    nanInfFill(m, nanD, keel::Limits<keel::f32>::quiet_nan(), vt);
    return m;
}

Value infArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::scalar(keel::Limits<keel::f64>::infinity(), mr);
    ProtoSpec spec;
    auto dimArgs = extractProtoArg(args, spec, "inf");
    if (spec.type != ValueType::DOUBLE && spec.type != ValueType::SINGLE)
        throw Error("inf: type must be 'double' or 'single' (Inf is float-only)",
                    0, 0, "inf", "", "numkit:inf:badType");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "inf", scratch.allocator());
    stripTrailingOnes(d);
    const keel::f64 infD = keel::Limits<keel::f64>::infinity();
    if (spec.isSparse) {
        if (d.size() > 2u)
            throw Error("inf: N-D sparse arrays are not supported", 0, 0, "inf", "", "numkit:inf:sparseND");
        return buildSparseProto(d[0], d[1], spec, infD, false, "inf", mr);
    }
    const ValueType vt = denseProtoType(spec);
    auto m = createMatrixND(d.data(), d.size(), vt, mr);
    nanInfFill(m, infD, keel::Limits<keel::f32>::infinity(), vt);
    return m;
}

Value colon(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 2u, 3u, "colon");
    if (args.size() == 2u) {
        const ValueType t = colonOutType(args.data(), 2u);
        return colonRangeTyped(args[0].toScalar(), args[1].toScalar(), t, mr);
    }
    const ValueType t = colonOutType(args.data(), 3u);
    return colonRangeTyped(args[0].toScalar(), args[1].toScalar(), args[2].toScalar(), t, mr);
}

Value size(const Value &x, keel::Allocator *mr)
{
    const auto &dims = x.dims();
    const keel::i32 n = keel::max(2, dims.ndim());
    auto sv = Value::matrix(1u, keel::as<keel::usize>(n), ValueType::DOUBLE, mr);
    keel::f64 *out = sv.dataMut<keel::f64>();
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
        const keel::ArrayRef<keel::f64> dv = coerce::viewDouble(d0, scratch);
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
        keel::f64 *dst = out.dataMut<keel::f64>();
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
    keel::f64 *dst = out.dataMut<keel::f64>();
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
