#pragma once
// include/numkit/value/dims_args.hpp
//
// Dimension-argument and trailing class-name / `'like'` parsers for array-creation builtins.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit {

inline DimsArg parseDimsArgs(keel::ArrayRef<Value> args, keel::StringRef fn)
{
    if (args.empty())
        return {1u, 1u, 0u};

    if (args.size() == 1u && !args[0].isScalar() && args[0].numel() >= 2u) {
        argcheck::arrayDimReal(args[0], fn);
        keel::ArenaTemp scratch = keel::get_scratch();
        const keel::ArrayRef<keel::f64> dv = coerce::viewDouble(args[0], scratch);
        const keel::usize r = argcheck::arrayDim(dv[0], fn);
        const keel::usize c = argcheck::arrayDim(dv[1], fn);
        const keel::usize p = (dv.size() >= 3u) ? argcheck::arrayDim(dv[2], fn) : 0u;
        return {r, c, p};
    }

    if (args.size() == 1u) {
        const keel::usize n = argcheck::arrayDim(args[0], fn);
        return {n, n, 0u};
    }

    const keel::usize r = argcheck::arrayDim(args[0], fn);
    const keel::usize c = argcheck::arrayDim(args[1], fn);
    if (args.size() >= 3u) {
        const keel::usize p = argcheck::arrayDim(args[2], fn);
        return {r, c, p};
    }
    return {r, c, 0u};
}

inline keel::Array<keel::usize> parseDimsArgsND(keel::ArrayRef<Value> args,
                                                keel::StringRef fn,
                                                keel::Allocator *mr = nullptr)
{
    keel::Array<keel::usize> out(mr);
    if (args.empty()) {
        out.push_back(1u);
        out.push_back(1u);
        return out;
    }
    if (args.size() == 1u && !args[0].isScalar() && args[0].numel() >= 2u) {
        argcheck::arrayDimReal(args[0], fn);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> dv = coerce::viewDouble(args[0], scratch);
        const keel::usize n = dv.size();
        out.reserve(n);
        for (keel::usize i = 0u; i < n; ++i)
            out.push_back(argcheck::arrayDim(dv[i], fn));
        return out;
    }
    if (args.size() == 1u) {
        const keel::usize n = argcheck::arrayDim(args[0], fn);
        out.push_back(n);
        out.push_back(n);
        return out;
    }
    out.reserve(args.size());
    for (const auto &a : args)
        out.push_back(argcheck::arrayDim(a, fn));
    return out;
}

inline void stripTrailingOnes(keel::Array<keel::usize> &dims)
{
    while (dims.size() > 2u && dims.back() == 1u)
        dims.pop_back();
}

inline Dims parseEmptyDims(keel::ArrayRef<Value> args, keel::StringRef fnName, keel::Allocator *mr)
{
    Dims d(keel::usize{0u}, keel::usize{0u});
    if (!args.empty()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> dims = parseDimsArgsND(args, fnName, scratch.allocator());
        stripTrailingOnes(dims);
        d = Dims(dims.data(), keel::as<keel::i32>(dims.size()));
    }
    if (d.numel() != 0u) {
        throw Error(keel::format("{}: at least one dimension must be 0", fnName).c_str(),
                    0, 0, fnName, "", "numkit:empty:emptyNonZero");
    }
    return d;
}

inline Value makeEmptyOfType(ValueType t, keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    const keel::StringRef tn = mtypeName(t);
    keel::SmallString<64> fnName;
    keel::format_into(fnName, "{}.empty", tn);
    const Dims d = parseEmptyDims(args, fnName.as_ref(), mr);
    const keel::i32 nd = d.ndim();
    auto copyDims = [&](keel::usize *buf) {
        for (keel::i32 i = 0; i < nd; ++i) buf[i] = d.dim(i);
    };
    if (t == ValueType::STRING) {
        if (nd >= 4) { keel::usize b[Dims::kMaxRank]; copyDims(b); return strings::arrayND(b, nd, mr); }
        if (nd == 3) return strings::array3D(d.rows(), d.cols(), d.pages(), mr);
        return strings::array(d.rows(), d.cols(), mr);
    }
    if (t == ValueType::CELL) {
        if (nd >= 4) { keel::usize b[Dims::kMaxRank]; copyDims(b); return cells::createND(b, nd, mr); }
        if (nd == 3) return cells::create3D(d.rows(), d.cols(), d.pages(), mr);
        return cells::create(d.rows(), d.cols(), mr);
    }
    return Value::forDims(d, t, mr);
}

inline bool valueTypeFromName(keel::StringRef name, ValueType &out)
{
    if      (name == "double")  { out = ValueType::DOUBLE;  return true; }
    else if (name == "single")  { out = ValueType::SINGLE;  return true; }
    else if (name == "int8")    { out = ValueType::INT8;    return true; }
    else if (name == "int16")   { out = ValueType::INT16;   return true; }
    else if (name == "int32")   { out = ValueType::INT32;   return true; }
    else if (name == "int64")   { out = ValueType::INT64;   return true; }
    else if (name == "uint8")   { out = ValueType::UINT8;   return true; }
    else if (name == "uint16")  { out = ValueType::UINT16;  return true; }
    else if (name == "uint32")  { out = ValueType::UINT32;  return true; }
    else if (name == "uint64")  { out = ValueType::UINT64;  return true; }
    else if (name == "logical") { out = ValueType::LOGICAL; return true; }
    return false;
}

inline keel::ArrayRef<Value> extractTypeArg(keel::ArrayRef<Value> args, ValueType &outType)
{
    outType = ValueType::DOUBLE;
    if (args.empty()) return args;

    if (args.size() >= 2u) {
        const Value &maybeLike = args[args.size() - 2u];
        if (maybeLike.isText() && maybeLike.toString() == "like") {
            outType = args[args.size() - 1u].type();
            return keel::ArrayRef<Value>(args.data(), args.size() - 2u);
        }
    }

    const Value &last = args[args.size() - 1u];
    if (last.isText()) {
        ValueType t;
        if (valueTypeFromName(last.toString(), t)) {
            outType = t;
            return keel::ArrayRef<Value>(args.data(), args.size() - 1u);
        }
    }
    return args;
}

struct ProtoSpec {
    ValueType type = ValueType::DOUBLE;
    bool isSparse = false;
    bool isComplex = false;
    bool hasLike = false;
};

inline keel::ArrayRef<Value> extractProtoArg(keel::ArrayRef<Value> args,
                                             ProtoSpec &spec,
                                             keel::StringRef fn,
                                             bool allowClassName = true)
{
    if (args.empty()) return args;

    const Value &last = args[args.size() - 1u];
    if (args.size() >= 2u) {
        const Value &maybeLike = args[args.size() - 2u];
        if (maybeLike.isText() && maybeLike.toString() == "like") {
            const ValueType pt = last.type();
            if (pt == ValueType::CELL || pt == ValueType::STRUCT || pt == ValueType::STRING ||
                pt == ValueType::CHAR || pt == ValueType::FUNC_HANDLE || pt == ValueType::OBJECT) {
                throw Error("Invalid prototype for 'like'", 0, 0, fn.data(), "", "numkit:badPrototype");
            }
            spec.hasLike = true;
            spec.isSparse = last.isSparse();
            spec.isComplex = last.isComplex();
            if (pt == ValueType::COMPLEX) spec.type = ValueType::DOUBLE;
            else if (pt == ValueType::COMPLEX_SINGLE) spec.type = ValueType::SINGLE;
            else spec.type = pt;

            keel::ArrayRef<Value> rem(args.data(), args.size() - 2u);
            if (!rem.empty() && rem[rem.size() - 1u].isText()) {
                throw Error("Cannot specify both a class name and 'like'",
                            0, 0, fn.data(), "", "numkit:badClass");
            }
            return rem;
        }
    }

    if (last.isText()) {
        const keel::String cls = last.toString();
        if (cls == "like")
            throw Error("Missing prototype after 'like'", 0, 0, fn.data(), "", "numkit:badPrototype");
        if (!allowClassName)
            throw Error("Class name option is not supported for this function",
                        0, 0, fn.data(), "", "numkit:badClass");
        ValueType t;
        if (!valueTypeFromName(cls, t))
            throw Error("Unsupported data type class name", 0, 0, fn.data(), "", "numkit:badClass");
        spec.type = t;
        return keel::ArrayRef<Value>(args.data(), args.size() - 1u);
    }
    return args;
}

inline Value createMatrixND(const keel::usize *dims, keel::usize nDims,
                            ValueType type, keel::Allocator *mr = nullptr)
{
    const keel::i32 nd = keel::as<keel::i32>(nDims);
    if (nd <= 1) return Value::matrix(nd == 1 ? dims[0] : 0u, 1u, type, mr);
    if (nd == 2) return Value::matrix(dims[0], dims[1], type, mr);
    if (nd == 3) return Value::matrix3d(dims[0], dims[1], dims[2], type, mr);
    return Value::matrixND(dims, nd, type, mr);
}

} // namespace numkit
