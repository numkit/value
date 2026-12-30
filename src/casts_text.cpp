// src/casts_text.cpp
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
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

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
            case ValueType::INT8:   return keel::format("{}", keel::as<keel::i64>(v.data<keel::i8>()[idx]));
            case ValueType::INT16:  return keel::format("{}", keel::as<keel::i64>(v.data<keel::i16>()[idx]));
            case ValueType::INT32:  return keel::format("{}", keel::as<keel::i64>(v.data<keel::i32>()[idx]));
            case ValueType::INT64:  return keel::format("{}", v.data<keel::i64>()[idx]);
            case ValueType::UINT8:  return keel::format("{}", keel::as<keel::u64>(v.data<keel::u8>()[idx]));
            case ValueType::UINT16: return keel::format("{}", keel::as<keel::u64>(v.data<keel::u16>()[idx]));
            case ValueType::UINT32: return keel::format("{}", keel::as<keel::u64>(v.data<keel::u32>()[idx]));
            case ValueType::UINT64: return keel::format("{}", v.data<keel::u64>()[idx]);
            default:                return {};
        }
    };
    if (x.isString())
        return x;
    if (x.isChar()) {
        const keel::usize nr = x.dims().rows();
        const keel::usize nc = x.dims().cols();
        if (nr <= 1u)
            return strings::scalar(x.asStringRef(), p);
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::String row(scratch.allocator());
        row.reserve(nc);
        const keel::ArrayRef<char> cd = x.span<char>();
        auto result = strings::array(nr, 1u, p);
        for (keel::usize r = 0u; r < nr; ++r) {
            row.clear();
            for (keel::usize c = 0u; c < nc; ++c)
                row.push_back(cd[c * nr + r]);
            strings::elemSet(result, r, row.as_ref());
        }
        return result;
    }
    if (isIntegerType(x.type())) {
        if (x.isScalar())
            return strings::scalar(fmtIntElem(x, 0u).as_ref(), p);
        auto result = strings::array(x.dims().rows(), x.dims().cols(), p);
        for (keel::usize i = 0u; i < x.numel(); ++i)
            strings::elemSet(result, i, fmtIntElem(x, i).as_ref());
        return result;
    }
    if (x.isNumeric()) {
        if (x.isScalar()) {
            if (x.isComplex()) {
                const keel::c64 c = coerce::toComplex(x);
                if (keel::is_nan(c.real()) || keel::is_nan(c.imag()))
                    return strings::missing(p);
                if (c.imag() != 0.0)
                    throw Error("Cannot convert complex with nonzero imaginary part to string",
                                0, 0, "string", "", "numkit:string:complexImag");
                return strings::scalar(fmtNum(c.real()), p);
            }
            const keel::f64 d = x.toScalar();
            return keel::is_nan(d) ? strings::missing(p) : strings::scalar(fmtNum(d), p);
        }
        auto result = strings::array(x.dims().rows(), x.dims().cols(), p);
        if (x.isComplex()) {
            keel::ArenaTemp scratch = keel::get_scratch(p);
            const keel::ArrayRef<keel::c64> cd = coerce::viewComplex(x, scratch);
            for (keel::usize i = 0u; i < cd.size(); ++i) {
                if (keel::is_nan(cd[i].real()) || keel::is_nan(cd[i].imag())) {
                    strings::setMissing(result, i);
                    continue;
                }
                if (cd[i].imag() != 0.0) {
                    throw Error("Cannot convert complex with nonzero imaginary part to string",
                                0, 0, "string", "", "numkit:string:complexImag");
                }
                strings::elemSet(result, i, fmtNum(cd[i].real()));
            }
            return result;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
        for (keel::usize i = 0u; i < x.numel(); ++i) {
            if (keel::is_nan(xv[i]))
                strings::setMissing(result, i);
            else
                strings::elemSet(result, i, fmtNum(xv[i]));
        }
        return result;
    }
    if (x.isLogical()) {
        if (x.isScalar())
            return strings::scalar(x.toBool() ? "true" : "false", p);
        auto result = strings::array(x.dims().rows(), x.dims().cols(), p);
        const keel::u8 *ld = x.logicalSpan().data();
        for (keel::usize i = 0u; i < x.numel(); ++i)
            strings::elemSet(result, i, ld[i] != 0u ? "true" : "false");
        return result;
    }
    if (x.isCell()) {
        const keel::usize n = x.numel();
        auto result = strings::array(x.dims().rows(), x.dims().cols(), p);
        for (keel::usize i = 0u; i < n; ++i) {
            const Value &el = cells::at(x, i);
            if (el.isString() && el.numel() == 1u && strings::isMissing(el, 0u)) {
                strings::setMissing(result, i);
            } else if (el.isText()) {
                strings::elemSet(result, i, el.asStringRef());
            } else if (el.isNumeric() && el.isScalar()) {
                char buf[64];
                strings::elemSet(result, i, keel::format_f64_general_to(el.toScalar(), 6, buf));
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
            const Value &el = cells::at(x, i);
            if (!el.isText() && !el.isEmpty())
                throw Error("Cannot convert to char", 0, 0, "char", "", "numkit:char:unsupportedType");
            rows[i] = el.isEmpty() ? keel::StringRef{} : el.asStringRef();
            maxCols = keel::max(maxCols, rows[i].size());
        }
        if (n == 1u)
            return Value::fromString(rows[0], p);
        Value out = Value::matrix(n, maxCols, ValueType::CHAR, p);
        char *dst = out.dataMut<char>();
        keel::mem_set(dst, ' ', n * maxCols);
        for (keel::usize r = 0u; r < n; ++r) {
            for (keel::usize c = 0u; c < rows[r].size(); ++c)
                dst[c * n + r] = rows[r][c];
        }
        return out;
    }
    if (x.isString()) {
        const keel::usize n = x.numel();
        if (n == 0u)
            return Value::matrix(0u, 0u, ValueType::CHAR, p);
        if (n == 1u) {
            if (strings::isMissing(x, 0u) || strings::elemRef(x, 0u).empty())
                return Value::matrix(0u, 0u, ValueType::CHAR, p);
            return Value::fromString(strings::elemRef(x, 0u), p);
        }
        keel::usize maxCols = 0u;
        for (keel::usize i = 0u; i < n; ++i) {
            if (!strings::isMissing(x, i))
                maxCols = keel::max(maxCols, strings::elemRef(x, i).size());
        }
        const keel::usize M = x.dims().rows();
        const keel::usize N = x.dims().cols();
        if (N <= 1u) {
            Value out = Value::matrix(M, maxCols, ValueType::CHAR, p);
            char *dst = out.dataMut<char>();
            keel::mem_set(dst, ' ', M * maxCols);
            for (keel::usize r = 0u; r < M; ++r) {
                if (strings::isMissing(x, r)) continue;
                const keel::StringRef s = strings::elemRef(x, r);
                for (keel::usize c = 0u; c < s.size(); ++c)
                    dst[c * M + r] = s[c];
            }
            return out;
        }
        const keel::usize dims3[3] = {M, maxCols, N};
        Value out = Value::matrixNDUninit(dims3, 3, ValueType::CHAR, p);
        char *dst = out.dataMut<char>();
        keel::mem_set(dst, ' ', M * maxCols * N);
        for (keel::usize page = 0u; page < N; ++page) {
            for (keel::usize r = 0u; r < M; ++r) {
                const keel::usize idx = page * M + r;
                if (idx >= n || strings::isMissing(x, idx)) continue;
                const keel::StringRef s = strings::elemRef(x, idx);
                for (keel::usize c = 0u; c < s.size(); ++c)
                    dst[r + c * M + page * (M * maxCols)] = s[c];
            }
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
        const keel::usize n = x.numel();
        keel::usize dimBuf[Dims::kMaxRank];
        for (keel::i32 i = 0; i < nd; ++i)
            dimBuf[i] = d.dim(i);
        if (n == 0u || x.type() == ValueType::UINT8) {
            Value out = (nd <= 2)
                            ? Value::matrixUninit(d.rows(), d.cols(), ValueType::CHAR, p)
                            : Value::matrixNDUninit(dimBuf, nd, ValueType::CHAR, p);
            if (n > 0u)
                keel::mem_copy(out.dataMut<char>(), x.data<keel::u8>(), n);
            return out;
        }

        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Allocator *sa = scratch.allocator();
        const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
        keel::Array<keel::u32> cps(n, sa);
        bool allAscii = true;
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::f64 v = xv[i];
            keel::u32 cp = 0u;
            if (keel::is_finite(v) && v > 0.0) {
                const keel::f64 t = keel::trunc(v);
                cp = (t > 1114111.0) ? keel::kReplacementChar : keel::as<keel::u32>(t);
            }
            cps[i] = cp;
            if (cp > 0x7Fu)
                allAscii = false;
        }
        if (allAscii) {
            Value out = (nd <= 2)
                            ? Value::matrixUninit(d.rows(), d.cols(), ValueType::CHAR, p)
                            : Value::matrixNDUninit(dimBuf, nd, ValueType::CHAR, p);
            char *dst = out.dataMut<char>();
            for (keel::usize i = 0u; i < n; ++i)
                dst[i] = keel::as<char>(cps[i]);
            return out;
        }

        auto appendCodepointsUtf8 = [](keel::ArrayRef<keel::u32> seq, keel::String &outStr) {
            char u8[4];
            for (keel::usize k = 0u; k < seq.size(); ++k) {
                keel::u32 cp = seq[k];
                if (cp == 0u) {
                    outStr.push_back('\0');
                    continue;
                }
                if (cp >= 0xD800u && cp <= 0xDBFFu && k + 1u < seq.size() &&
                    seq[k + 1u] >= 0xDC00u && seq[k + 1u] <= 0xDFFFu) {
                    cp = 0x10000u + ((cp - 0xD800u) << 10u) + (seq[k + 1u] - 0xDC00u);
                    ++k;
                }
                const keel::usize nb = keel::utf8_encode(cp, keel::MutStringRef(u8, 4u));
                outStr.append(keel::StringRef(u8, nb));
            }
        };

        if (nd <= 2 && d.rows() == 1u) {
            keel::String utf8Row(sa);
            utf8Row.reserve(n * 3u);
            appendCodepointsUtf8(cps.as_ref(), utf8Row);
            return Value::fromString(utf8Row.as_ref(), p);
        }

        const keel::usize M = d.rows();
        const keel::usize N = d.cols();
        const keel::usize pages = (M * N > 0u) ? (n / (M * N)) : 0u;
        keel::Array<keel::String> utf8Rows(sa);
        utf8Rows.reserve(M * pages);
        keel::Array<keel::u32> rowCps(N, sa);
        keel::usize maxCols = 0u;
        for (keel::usize pg = 0u; pg < pages; ++pg) {
            const keel::usize pgBase = pg * M * N;
            for (keel::usize r = 0u; r < M; ++r) {
                for (keel::usize c = 0u; c < N; ++c)
                    rowCps[c] = cps[pgBase + c * M + r];
                keel::String rs(sa);
                rs.reserve(N * 3u);
                appendCodepointsUtf8(rowCps.as_ref(), rs);
                maxCols = keel::max(maxCols, rs.size());
                utf8Rows.push_back(keel::move(rs));
            }
        }
        dimBuf[1] = maxCols;
        Value out = (nd <= 2)
                        ? Value::matrixUninit(M, maxCols, ValueType::CHAR, p)
                        : Value::matrixNDUninit(dimBuf, nd, ValueType::CHAR, p);
        char *dst = out.dataMut<char>();
        keel::mem_set(dst, ' ', M * maxCols * pages);
        for (keel::usize pg = 0u; pg < pages; ++pg) {
            const keel::usize dstPgBase = pg * M * maxCols;
            for (keel::usize r = 0u; r < M; ++r) {
                const keel::String &rs = utf8Rows[pg * M + r];
                for (keel::usize c = 0u; c < rs.size(); ++c)
                    dst[dstPgBase + c * M + r] = rs[c];
            }
        }
        return out;
    }
    throw Error("Cannot convert to char", 0, 0, "char", "", "numkit:char:unsupportedType");
}

Value string(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return strings::scalar("", mr);
    return toString(args[0], mr);
}

Value charArray(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (x.isUnset() && opts.empty())
        return Value::matrix(0u, 0u, ValueType::CHAR, mr);
    if (opts.empty())
        return toChar(x, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> parts(scratch.allocator());
    parts.reserve(1u + opts.size());
    parts.push_back(toChar(x, mr));
    for (const Value &a : opts)
        parts.push_back(toChar(a, mr));

    keel::usize totalRows = 0u;
    keel::usize maxCols = 0u;
    for (const Value &cv : parts) {
        const keel::usize r = cv.dims().rows();
        const keel::usize c = cv.dims().cols();
        totalRows += (r == 0u) ? 1u : r;
        maxCols = keel::max(maxCols, c);
    }
    Value out = Value::matrix(totalRows, maxCols, ValueType::CHAR, mr);
    char *dst = out.dataMut<char>();
    if (totalRows * maxCols > 0u)
        keel::mem_set(dst, ' ', totalRows * maxCols);

    keel::usize rowOff = 0u;
    for (const Value &cv : parts) {
        const keel::usize r = cv.dims().rows();
        const keel::usize c = cv.dims().cols();
        if (r == 0u) {
            ++rowOff;
            continue;
        }
        if (c > 0u) {
            const keel::ArrayRef<char> src = cv.span<char>();
            for (keel::usize cc = 0u; cc < c; ++cc) {
                for (keel::usize rr = 0u; rr < r; ++rr)
                    dst[cc * totalRows + (rowOff + rr)] = src[cc * r + rr];
            }
        }
        rowOff += r;
    }
    return out;
}

Value strvcat(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    bool sawCell = false;
    bool sawNonCell = false;
    for (const auto &a : args) {
        if (a.isCell()) sawCell = true;
        else if (a.isChar()) sawNonCell = true;
        else {
            throw Error("strvcat: inputs must be character arrays or a cell array of character vectors",
                        0, 0, "strvcat", "", "numkit:strvcat:badInput");
        }
        if (sawCell && sawNonCell) {
            throw Error("strvcat: cannot mix cell arrays and character arrays",
                        0, 0, "strvcat", "", "numkit:strvcat:badInput");
        }
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::String> rows(sa);
    keel::usize maxCols = 0u;

    auto pushCharArrayRows = [&](const Value &c) {
        const keel::usize r = c.dims().rows();
        const keel::usize col = c.dims().cols();
        if (r == 0u || col == 0u) return;
        const keel::ArrayRef<char> cd = c.span<char>();
        maxCols = keel::max(maxCols, col);
        for (keel::usize ri = 0u; ri < r; ++ri) {
            keel::String s(sa);
            s.reserve(col);
            for (keel::usize ci = 0u; ci < col; ++ci) s.push_back(cd[ci * r + ri]);
            rows.push_back(keel::move(s));
        }
    };

    for (const auto &a : args) {
        if (a.isChar()) {
            pushCharArrayRows(a);
        } else {
            for (keel::usize i = 0u; i < a.numel(); ++i) {
                const Value &el = cells::at(a, i);
                if (!el.isChar()) {
                    throw Error("strvcat: cell elements must be character arrays",
                                0, 0, "strvcat", "", "numkit:strvcat:badInput");
                }
                pushCharArrayRows(el);
            }
        }
    }

    if (rows.empty()) {
        return Value::matrix(0u, 0u, ValueType::CHAR, mr);
    }
    const keel::usize totalRows = rows.size();
    Value out = Value::matrix(totalRows, maxCols, ValueType::CHAR, mr);
    char *dst = out.dataMut<char>();
    keel::mem_set(dst, ' ', totalRows * maxCols);
    for (keel::usize ri = 0u; ri < totalRows; ++ri) {
        const keel::String &s = rows[ri];
        for (keel::usize ci = 0u; ci < s.size(); ++ci) {
            dst[ci * totalRows + ri] = s[ci];
        }
    }
    return out;
}

// ── Struct field helpers ────────────────────────────────────────────────────

static bool structHasField(const Value &s, keel::StringRef field)
{
    if (!s.isStruct()) return false;
    if (structs::isArray(s)) {
        if (s.numel() == 0u) return false;
        return structs::arrayElem(s, 0u).contains(field);
    }
    return structs::hasField(s, field);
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
        keel::u8 *dst = out.logicalSpanMut().data();
        for (keel::usize i = 0u; i < field.numel(); ++i) {
            if (field.isCell()) {
                const Value &el = cells::at(field, i);
                dst[i] = (el.isText() && structHasField(s, el.asStringRef())) ? keel::u8{1u} : keel::u8{0u};
            } else {
                dst[i] = structHasField(s, strings::elemRef(field, i)) ? keel::u8{1u} : keel::u8{0u};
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
    if (structs::isArray(s)) {
        const auto &elem0 = structs::arrayElem(s, 0u);
        const Value *val = elem0.get(field);
        if (!val)
            throw Error(keel::format("getfield: no such field '{}'", field), 0, 0, "getfield", "", "numkit:getfield:noField");
        return *val;
    }
    if (!structs::hasField(s, field))
        throw Error(keel::format("getfield: no such field '{}'", field), 0, 0, "getfield", "", "numkit:getfield:noField");
    return structs::field(s, field);
}

Value getfield(const Value &s, const Value &field, keel::Allocator *mr)
{
    return getfield(s, field.toString(), mr);
}

bool isValidFieldName(keel::StringRef name) noexcept
{
    if (name.empty() || name.size() > 63u || !keel::is_ascii_alpha(name[0]))
        return false;
    for (keel::usize i = 1u; i < name.size(); ++i) {
        if (!keel::is_ascii_alnum(name[i]) && name[i] != '_')
            return false;
    }
    return true;
}

Value setfield(const Value &s, keel::StringRef field, const Value &val, keel::Allocator *mr)
{
    if (!isValidFieldName(field))
        throw Error(keel::format("setfield: invalid field name '{}'", field),
                    0, 0, "setfield", "", "numkit:setfield:invalidFieldName");
    Value out;
    if (s.isStruct()) {
        out = s;
    } else if (s.isEmpty()) {
        out = structs::create(mr);
    } else {
        throw Error("setfield: first argument must be a struct or []", 0, 0, "setfield", "", "numkit:setfield:notStruct");
    }
    if (structs::isArray(out)) {
        structs::setFieldAll(out, field, val);
    } else if (out.numel() == 0u) {
        structs::growArrayTo(out, 0u, mr);
        structs::fieldMut(out, field) = val;
    } else {
        structs::fieldMut(out, field) = val;
    }
    return out;
}

Value setfield(const Value &s, const Value &field, const Value &val, keel::Allocator *mr)
{
    return setfield(s, field.toString(), val, mr);
}

namespace {

bool structHasFieldName(const Value &st, keel::StringRef name, keel::Allocator *mr)
{
    if (!structs::isArray(st) && st.numel() == 1u)
        return structs::hasField(st, name);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto names = structs::fieldNamesInOrder(st, scratch.allocator());
    for (keel::usize i = 0u; i < names.size(); ++i) {
        if (names[i].as_ref() == name)
            return true;
    }
    return false;
}

} // namespace

Value rmfield(const Value &s, keel::StringRef field, keel::Allocator *mr)
{
    if (!s.isStruct())
        throw Error("rmfield requires a struct", 0, 0, "rmfield", "", "numkit:rmfield:notStruct");
    if (!structHasFieldName(s, field, mr))
        throw Error(keel::format("rmfield: A field named '{}' doesn't exist.", field),
                    0, 0, "rmfield", "", "numkit:rmfield:InvalidFieldname");
    Value out = s;
    structs::removeField(out, field);
    return out;
}

Value rmfield(const Value &s, const Value &field, keel::Allocator *mr)
{
    if (!s.isStruct())
        throw Error("rmfield requires a struct", 0, 0, "rmfield", "", "numkit:rmfield:notStruct");
    if (field.isCell() || (field.isString() && field.numel() > 1u)) {
        Value out = s;
        for (keel::usize i = 0u; i < field.numel(); ++i) {
            keel::StringRef fname;
            if (field.isCell()) {
                const Value &el = cells::at(field, i);
                if (!el.isText())
                    throw Error("rmfield: field names must be text", 0, 0, "rmfield", "", "numkit:rmfield:badFieldName");
                fname = el.asStringRef();
            } else {
                fname = strings::elemRef(field, i);
            }
            if (!structHasFieldName(out, fname, mr))
                throw Error(keel::format("rmfield: A field named '{}' doesn't exist.", fname),
                            0, 0, "rmfield", "", "numkit:rmfield:InvalidFieldname");
            structs::removeField(out, fname);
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
        Value out = strings::array(in.dims().rows(), in.dims().cols(), mr);
        for (keel::usize i = 0u; i < in.numel(); ++i) {
            strings::elemSet(out, i, convOne(strings::elemRef(in, i)));
        }
        if (!outs.empty()) {
            outs[0] = keel::move(out);
        }
    } else if (in.isCell()) {
        Value out = cells::create(in.dims().rows(), in.dims().cols(), mr);
        for (keel::usize i = 0u; i < in.numel(); ++i) {
            const Value &el = cells::at(in, i);
            if (!el.isText()) {
                throw Error("makeValidName: cell array elements must be character vectors or strings",
                            0, 0, "makeValidName", "", "nk:makeValidName:invalidInput");
            }
            cells::atMut(out, i) = Value::fromString(convOne(el.toString()), mr);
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
