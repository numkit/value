// src/value_casts_text.cpp
//
// Pure L0 text conversions (toChar, toString, string, charArray, strvcat)
// and struct field helpers (isfield, getfield, setfield, rmfield).

#include <numkit/value/datatypes.hpp>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit {

Value toString(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    auto fmtNum = [](keel::f64 d) -> keel::String {
        if (keel::is_nan(d)) return keel::String::from("NaN");
        if (keel::is_inf(d)) return keel::String::from(d < 0.0 ? "-Inf" : "Inf");
        char buf[64];
        return keel::String::from(keel::format_f64_general_to(d, 6, buf));
    };
    auto fmtIntElem = [](const Value &v, keel::usize idx) -> keel::String {
        switch (v.type()) {
            case ValueType::INT8:   return keel::format("{}", keel::as<keel::i64>(v.int8Data()[idx]));
            case ValueType::INT16:  return keel::format("{}", keel::as<keel::i64>(v.int16Data()[idx]));
            case ValueType::INT32:  return keel::format("{}", keel::as<keel::i64>(v.int32Data()[idx]));
            case ValueType::INT64:  return keel::format("{}", v.int64Data()[idx]);
            case ValueType::UINT8:  return keel::format("{}", keel::as<keel::u64>(v.uint8Data()[idx]));
            case ValueType::UINT16: return keel::format("{}", keel::as<keel::u64>(v.uint16Data()[idx]));
            case ValueType::UINT32: return keel::format("{}", keel::as<keel::u64>(v.uint32Data()[idx]));
            case ValueType::UINT64: return keel::format("{}", v.uint64Data()[idx]);
            default:                return {};
        }
    };
    if (x.isString())
        return x;
    if (x.isChar())
        return Value::stringScalar(x.asStringRef(), p);
    if (isIntegerType(x.type())) {
        if (x.isScalar())
            return Value::stringScalar(fmtIntElem(x, 0u).as_ref(), p);
        auto result = Value::stringArray(x.dims().rows(), x.dims().cols(), p);
        for (keel::usize i = 0u; i < x.numel(); ++i)
            result.stringElemSet(i, fmtIntElem(x, i).as_ref());
        return result;
    }
    if (x.isNumeric()) {
        if (x.isScalar()) {
            if (x.isComplex()) {
                const keel::c64 c = x.toComplex();
                if (keel::is_nan(c.real()) || keel::is_nan(c.imag()))
                    return Value::stringMissing(p);
                if (c.imag() != 0.0)
                    throw Error("Cannot convert complex with nonzero imaginary part to string",
                                0, 0, "string", "", "numkit:string:complexImag");
                return Value::stringScalar(fmtNum(c.real()), p);
            }
            const keel::f64 d = x.toScalar();
            return keel::is_nan(d) ? Value::stringMissing(p) : Value::stringScalar(fmtNum(d), p);
        }
        auto result = Value::stringArray(x.dims().rows(), x.dims().cols(), p);
        if (x.isComplex()) {
            keel::ArenaTemp scratch = keel::get_scratch(p);
            const keel::ArrayRef<keel::c64> cd = x.viewComplex(scratch);
            for (keel::usize i = 0u; i < cd.size(); ++i) {
                if (keel::is_nan(cd[i].real()) || keel::is_nan(cd[i].imag())) {
                    result.stringSetMissing(i);
                    continue;
                }
                if (cd[i].imag() != 0.0) {
                    throw Error("Cannot convert complex with nonzero imaginary part to string",
                                0, 0, "string", "", "numkit:string:complexImag");
                }
                result.stringElemSet(i, fmtNum(cd[i].real()));
            }
            return result;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
        for (keel::usize i = 0u; i < x.numel(); ++i) {
            if (keel::is_nan(xv[i]))
                result.stringSetMissing(i);
            else
                result.stringElemSet(i, fmtNum(xv[i]));
        }
        return result;
    }
    if (x.isLogical())
        return Value::stringScalar(x.toBool() ? "true" : "false", p);
    if (x.isCell()) {
        const keel::usize n = x.numel();
        auto result = Value::stringArray(x.dims().rows(), x.dims().cols(), p);
        for (keel::usize i = 0u; i < n; ++i) {
            const Value &el = x.cellAt(i);
            if (el.isText()) {
                result.stringElemSet(i, el.asStringRef());
            } else if (el.isNumeric() && el.isScalar()) {
                char buf[64];
                result.stringElemSet(i, keel::format_f64_general_to(el.toScalar(), 6, buf));
            } else {
                throw Error("string: cell elements must be char, string, or numeric scalar",
                            0, 0, "string", "", "numkit:string:cellElementType");
            }
        }
        return result;
    }
    throw Error("Cannot convert input to string", 0, 0, "string", "",
                "numkit:string:unsupportedType");
}

Value toChar(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isChar())
        return x;
    if (x.isCell()) {
        const keel::usize n = x.numel();
        if (n == 0u)
            return Value::matrix(0u, 0u, ValueType::CHAR, p);
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::StringRef> rows(n, scratch.allocator());
        keel::usize maxCols = 0u;
        for (keel::usize i = 0u; i < n; ++i) {
            const Value &el = x.cellAt(i);
            if (!el.isText() && !el.isEmpty())
                throw Error("Cannot convert to char", 0, 0, "char", "", "numkit:char:unsupportedType");
            rows[i] = el.isEmpty() ? keel::StringRef{} : el.asStringRef();
            maxCols = keel::max(maxCols, rows[i].size());
        }
        if (n == 1u)
            return Value::fromString(rows[0], p);
        Value out = Value::matrix(n, maxCols, ValueType::CHAR, p);
        char *dst = out.charDataMut();
        keel::mem_set(dst, ' ', n * maxCols);
        for (keel::usize r = 0u; r < n; ++r) {
            for (keel::usize c = 0u; c < rows[r].size(); ++c)
                dst[c * n + r] = rows[r][c];
        }
        return out;
    }
    if (x.isString()) {
        const keel::usize n = x.numel();
        if (n <= 1u)
            return Value::fromString(x.asStringRef(), p);
        keel::usize maxCols = 0u;
        for (keel::usize i = 0u; i < n; ++i)
            maxCols = keel::max(maxCols, x.stringElemRef(i).size());
        Value out = Value::matrix(n, maxCols, ValueType::CHAR, p);
        char *dst = out.charDataMut();
        keel::mem_set(dst, ' ', n * maxCols);
        for (keel::usize r = 0u; r < n; ++r) {
            const keel::StringRef s = x.stringElemRef(r);
            for (keel::usize c = 0u; c < s.size(); ++c)
                dst[c * n + r] = s[c];
        }
        return out;
    }
    if (x.isComplex()) {
        throw Error("char: complex values cannot be converted to char",
                    0, 0, "char", "", "numkit:char:complexInput");
    }
    if (x.isNumeric()) {
        const Dims &d = x.dims();
        const keel::i32 nd = d.ndim();
        keel::usize dimBuf[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i)
            dimBuf[i] = d.dim(i);
        Value out = (nd <= 2)
                        ? Value::matrixUninit(d.rows(), d.cols(), ValueType::CHAR, p)
                        : Value::matrixNDUninit(dimBuf, nd, ValueType::CHAR, p);
        const keel::usize n = x.numel();
        if (n == 0u)
            return out;
        char *dst = out.charDataMut();
        auto clampCodeUnit = [](keel::f64 v) noexcept -> char {
            if (!keel::is_finite(v) || v <= 0.0) return '\0';
            const keel::f64 t = keel::trunc(v);
            return keel::as<char>(t > 255.0 ? keel::u8{255} : keel::as<keel::u8>(t));
        };
        switch (x.type()) {
        case ValueType::UINT8:
            keel::mem_copy(dst, x.uint8Data(), n);
            break;
        case ValueType::DOUBLE: {
            const keel::f64 *src = x.doubleData();
            for (keel::usize i = 0u; i < n; ++i) dst[i] = clampCodeUnit(src[i]);
            break;
        }
        case ValueType::SINGLE: {
            const keel::f32 *src = x.singleData();
            for (keel::usize i = 0u; i < n; ++i) dst[i] = clampCodeUnit(keel::as<keel::f64>(src[i]));
            break;
        }
        case ValueType::INT8: {
            const keel::i8 *src = x.int8Data();
            for (keel::usize i = 0u; i < n; ++i) dst[i] = (src[i] <= 0) ? '\0' : keel::as<char>(src[i]);
            break;
        }
        case ValueType::UINT16: {
            const keel::u16 *src = x.uint16Data();
            for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<char>(src[i] > 255u ? 255u : src[i]);
            break;
        }
        case ValueType::INT16: {
            const keel::i16 *src = x.int16Data();
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = (src[i] <= 0) ? '\0' : keel::as<char>(src[i] > 255 ? 255 : src[i]);
            break;
        }
        case ValueType::UINT32: {
            const keel::u32 *src = x.uint32Data();
            for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<char>(src[i] > 255u ? 255u : src[i]);
            break;
        }
        case ValueType::INT32: {
            const keel::i32 *src = x.int32Data();
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = (src[i] <= 0) ? '\0' : keel::as<char>(src[i] > 255 ? 255 : src[i]);
            break;
        }
        case ValueType::UINT64: {
            const keel::u64 *src = x.uint64Data();
            for (keel::usize i = 0u; i < n; ++i) dst[i] = keel::as<char>(src[i] > 255u ? 255u : src[i]);
            break;
        }
        case ValueType::INT64: {
            const keel::i64 *src = x.int64Data();
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = (src[i] <= 0) ? '\0' : keel::as<char>(src[i] > 255 ? 255 : src[i]);
            break;
        }
        default: {
            keel::ArenaTemp scratch = keel::get_scratch(p);
            const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
            for (keel::usize i = 0u; i < n; ++i) dst[i] = clampCodeUnit(xv[i]);
            break;
        }
        }
        return out;
    }
    throw Error("Cannot convert to char", 0, 0, "char", "", "numkit:char:unsupportedType");
}

Value string(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::stringScalar("", mr);
    return toString(args[0], mr);
}

Value charArray(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::unused(opts);
    return toChar(x, mr);
}

Value strvcat(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    for (const auto &a : args) {
        if (!a.isEmpty())
            return toChar(a, mr);
    }
    return Value::matrix(0u, 0u, ValueType::CHAR, mr);
}

// ── Struct field helpers ────────────────────────────────────────────────────

static bool structHasField(const Value &s, keel::StringRef field)
{
    if (!s.isStruct()) return false;
    if (s.isStructArray()) {
        if (s.numel() == 0u) return false;
        return s.structArrayElem(0u).contains(field);
    }
    return s.hasField(field);
}

Value isfield(const Value &s, keel::StringRef field, keel::Allocator *mr)
{
    return Value::logicalScalar(structHasField(s, field), mr);
}

Value isfield(const Value &s, const Value &field, keel::Allocator *mr)
{
    if (!s.isStruct()) return Value::logicalScalar(false, mr);
    if (field.isCell() || (field.isString() && field.numel() != 1u)) {
        const Dims &fd = field.dims();
        const keel::i32 nd = fd.ndim();
        keel::usize buf[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i) buf[i] = fd.dim(i);
        Value out = (nd <= 2)
                        ? Value::matrix(fd.rows(), fd.cols(), ValueType::LOGICAL, mr)
                        : Value::matrixND(buf, nd, ValueType::LOGICAL, mr);
        keel::u8 *dst = out.logicalDataMut();
        for (keel::usize i = 0u; i < field.numel(); ++i) {
            if (field.isCell()) {
                const Value &el = field.cellAt(i);
                dst[i] = (el.isText() && structHasField(s, el.asStringRef())) ? keel::u8{1u} : keel::u8{0u};
            } else {
                dst[i] = structHasField(s, field.stringElemRef(i)) ? keel::u8{1u} : keel::u8{0u};
            }
        }
        return out;
    }
    if (field.isText())
        return isfield(s, field.asStringRef(), mr);
    return Value::logicalScalar(false, mr);
}

Value getfield(const Value &s, keel::StringRef field, keel::Allocator *)
{
    if (!s.isStruct())
        throw Error("getfield requires a struct", 0, 0, "getfield", "", "numkit:getfield:notStruct");
    if (s.numel() == 0u)
        throw Error("getfield: struct array is empty", 0, 0, "getfield", "", "numkit:getfield:emptyArray");
    if (s.isStructArray()) {
        const auto &elem0 = s.structArrayElem(0u);
        const Value *val = elem0.get(field);
        if (!val)
            throw Error(keel::format("getfield: no such field '{}'", field), 0, 0, "getfield", "", "numkit:getfield:noField");
        return *val;
    }
    if (!s.hasField(field))
        throw Error(keel::format("getfield: no such field '{}'", field), 0, 0, "getfield", "", "numkit:getfield:noField");
    return s.field(field);
}

Value getfield(const Value &s, const Value &field, keel::Allocator *mr)
{
    return getfield(s, field.toString(), mr);
}

Value setfield(const Value &s, keel::StringRef field, const Value &val, keel::Allocator *mr)
{
    Value out;
    if (s.isStruct()) {
        out = s;
    } else if (s.isEmpty()) {
        out = Value::structure(mr);
    } else {
        throw Error("setfield: first argument must be a struct or []", 0, 0, "setfield", "", "numkit:setfield:notStruct");
    }
    if (out.isStructArray()) {
        out.setFieldAll(field, val);
    } else if (out.numel() == 0u) {
        out.growStructArrayTo(0u, mr);
        out.field(field) = val;
    } else {
        out.field(field) = val;
    }
    return out;
}

Value setfield(const Value &s, const Value &field, const Value &val, keel::Allocator *mr)
{
    return setfield(s, field.toString(), val, mr);
}

Value rmfield(const Value &s, keel::StringRef field, keel::Allocator *)
{
    if (!s.isStruct())
        throw Error("rmfield requires a struct", 0, 0, "rmfield", "", "numkit:rmfield:notStruct");
    Value out = s;
    out.removeField(field);
    return out;
}

Value rmfield(const Value &s, const Value &field, keel::Allocator *mr)
{
    if (!s.isStruct())
        throw Error("rmfield requires a struct", 0, 0, "rmfield", "", "numkit:rmfield:notStruct");
    if (field.isCell() || (field.isString() && field.numel() > 1u)) {
        Value out = s;
        for (keel::usize i = 0u; i < field.numel(); ++i) {
            if (field.isCell()) {
                const Value &el = field.cellAt(i);
                if (!el.isText())
                    throw Error("rmfield: field names must be text", 0, 0, "rmfield", "", "numkit:rmfield:badFieldName");
                out.removeField(el.asStringRef());
            } else {
                out.removeField(field.stringElemRef(i));
            }
        }
        return out;
    }
    return rmfield(s, field.toString(), mr);
}

keel::String makeValidIdentifier(keel::StringRef raw, keel::Allocator *mr)
{
    keel::usize a = 0u;
    keel::usize b = raw.size();
    while (a < b && keel::is_ascii_space(raw[a])) ++a;
    while (b > a && keel::is_ascii_space(raw[b - 1u])) --b;

    keel::String s(mr);
    s.reserve(b - a + 1u);
    for (keel::usize i = a; i < b; ++i) {
        const keel::u8 ch = keel::as<keel::u8>(raw[i]);
        if (keel::is_ascii_alnum(ch) || ch == '_') {
            s.push_back(keel::as<char>(ch));
        } else {
            s.push_back('_');
        }
    }
    if (s.empty() || !keel::is_ascii_alpha(s[0])) {
        keel::String prefixed(mr);
        prefixed.reserve(s.size() + 1u);
        prefixed.push_back('x');
        prefixed.append(s.as_ref());
        return prefixed;
    }
    return s;
}

void makeValidName(const Value &in,
                   keel::ArrayRef<Value> opts,
                   keel::MutArrayRef<Value> outs,
                   keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 5u, "makeValidName");
    bool modified = false;
    auto convOne = [&](keel::StringRef sr) -> keel::String {
        keel::String v = makeValidIdentifier(sr, mr);
        if (v != sr) modified = true;
        return v;
    };

    if (in.isChar()) {
        if (!outs.empty()) {
            outs[0] = Value::fromString(convOne(in.toString()), mr);
        }
    } else if (in.isString()) {
        Value out = Value::stringArray(in.dims().rows(), in.dims().cols(), mr);
        for (keel::usize i = 0u; i < in.numel(); ++i) {
            out.stringElemSet(i, convOne(in.stringElemRef(i)));
        }
        if (!outs.empty()) {
            outs[0] = keel::move(out);
        }
    } else if (in.isCell()) {
        Value out = Value::cell(in.dims().rows(), in.dims().cols(), mr);
        for (keel::usize i = 0u; i < in.numel(); ++i) {
            const Value &el = in.cellAt(i);
            if (!el.isText()) {
                throw Error("makeValidName: cell array elements must be character vectors or strings",
                            0, 0, "makeValidName", "", "nk:makeValidName:invalidInput");
            }
            out.cellAt(i) = Value::fromString(convOne(el.toString()), mr);
        }
        if (!outs.empty()) {
            outs[0] = keel::move(out);
        }
    } else {
        throw Error("makeValidName: input must be a char vector, string array, or cell array of char vectors",
                    0, 0, "makeValidName", "", "nk:makeValidName:invalidInput");
    }

    if (outs.size() >= 2u) {
        outs[1] = Value::logicalScalar(modified, mr);
    }
}

} // namespace numkit
