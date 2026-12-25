// src/datatypes_equal.cpp
//
// Deep structural & numerical equality (valuesEqual, isequal, isequaln).

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {
namespace {

inline bool isNumericComparable(ValueType t) noexcept
{
    return t == ValueType::DOUBLE || t == ValueType::SINGLE
        || t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE
        || t == ValueType::LOGICAL || t == ValueType::CHAR || isIntegerType(t);
}

inline bool int64EqualElem(const Value &a, keel::ArrayRef<keel::f64> av, keel::usize ia,
                           const Value &b, keel::ArrayRef<keel::f64> bv, keel::usize ib)
{
    auto cmpU64WithF64 = [](keel::u64 u, keel::f64 d) -> bool {
        if (!keel::is_finite(d) || d < 0.0 || d >= 18446744073709551616.0) return false;
        if (keel::floor(d) != d) return false;
        return keel::as<keel::u64>(d) == u;
    };
    auto cmpI64WithF64 = [](keel::i64 s, keel::f64 d) -> bool {
        if (!keel::is_finite(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) return false;
        if (keel::floor(d) != d) return false;
        return keel::as<keel::i64>(d) == s;
    };
    auto readRealIfZeroImag = [](const Value &v, keel::ArrayRef<keel::f64> vv, keel::usize idx, keel::f64 &outReal) -> bool {
        if (v.type() == ValueType::COMPLEX) {
            const keel::c64 c = v.data<keel::c64>()[idx];
            if (c.imag() != 0.0) return false;
            outReal = c.real();
            return true;
        }
        if (v.type() == ValueType::COMPLEX_SINGLE) {
            const keel::c32 c = v.data<keel::c32>()[idx];
            if (c.imag() != 0.0f) return false;
            outReal = keel::as<keel::f64>(c.real());
            return true;
        }
        outReal = vv[idx];
        return true;
    };
    const ValueType ta = a.type(), tb = b.type();
    if (ta == ValueType::INT64 && tb == ValueType::UINT64) {
        const keel::i64 sa = a.data<keel::i64>()[ia];
        const keel::u64 ub = b.data<keel::u64>()[ib];
        return sa >= 0 && keel::as<keel::u64>(sa) == ub;
    }
    if (ta == ValueType::UINT64 && tb == ValueType::INT64) {
        const keel::u64 ua = a.data<keel::u64>()[ia];
        const keel::i64 sb = b.data<keel::i64>()[ib];
        return sb >= 0 && ua == keel::as<keel::u64>(sb);
    }
    if (ta == ValueType::INT64) {
        keel::f64 rb = 0.0;
        return readRealIfZeroImag(b, bv, ib, rb) && cmpI64WithF64(a.data<keel::i64>()[ia], rb);
    }
    if (ta == ValueType::UINT64) {
        keel::f64 rb = 0.0;
        return readRealIfZeroImag(b, bv, ib, rb) && cmpU64WithF64(a.data<keel::u64>()[ia], rb);
    }
    if (tb == ValueType::INT64) {
        keel::f64 ra = 0.0;
        return readRealIfZeroImag(a, av, ia, ra) && cmpI64WithF64(b.data<keel::i64>()[ib], ra);
    }
    if (tb == ValueType::UINT64) {
        keel::f64 ra = 0.0;
        return readRealIfZeroImag(a, av, ia, ra) && cmpU64WithF64(b.data<keel::u64>()[ib], ra);
    }
    return false;
}

} // namespace

bool valuesEqual(const Value &a, const Value &b, bool nanEqual, keel::Allocator *mr)
{
    if (a.isSparse() || b.isSparse())
        return sparseValuesEqual(a, b, nanEqual);
    const ValueType ta = a.type(), tb = b.type();
    if (ta == ValueType::NONE || tb == ValueType::NONE)
        return ta == tb;
    if ((ta == ValueType::STRING && tb == ValueType::CHAR)
        || (ta == ValueType::CHAR && tb == ValueType::STRING)) {
        const Value &sVal = (ta == ValueType::STRING) ? a : b;
        const Value &cVal = (ta == ValueType::CHAR) ? a : b;
        if (sVal.isScalar() && !strings::isMissing(sVal, 0u)
            && cVal.dims().ndims() == 2 && (cVal.dims().rows() == 1u || cVal.isEmpty()))
            return strings::elemRef(sVal, 0u) == cVal.toString();
        return false;
    }

    const keel::i32 ndA = a.dims().ndims();
    const keel::i32 ndB = b.dims().ndims();
    const keel::i32 ndMax = (ndA > ndB) ? ndA : ndB;
    for (keel::i32 d = 0; d < ndMax; ++d) {
        const keel::usize da = (d < ndA) ? a.dims().dim(d) : 1u;
        const keel::usize db = (d < ndB) ? b.dims().dim(d) : 1u;
        if (da != db) return false;
    }

    const keel::usize n = a.numel();

    if (ta != tb) {
        if (!isNumericComparable(ta) || !isNumericComparable(tb))
            return false;
        if (n == 0u) return true;
        const bool has64 = (ta == ValueType::INT64 || ta == ValueType::UINT64
                         || tb == ValueType::INT64 || tb == ValueType::UINT64);
        if (has64) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> av =
                (ta != ValueType::INT64 && ta != ValueType::UINT64 && !a.isComplex())
                    ? coerce::viewDouble(a, scratch) : keel::ArrayRef<keel::f64>{};
            const keel::ArrayRef<keel::f64> bv =
                (tb != ValueType::INT64 && tb != ValueType::UINT64 && !b.isComplex())
                    ? coerce::viewDouble(b, scratch) : keel::ArrayRef<keel::f64>{};
            for (keel::usize i = 0u; i < n; ++i)
                if (!int64EqualElem(a, av, i, b, bv, i)) return false;
            return true;
        }
        if (a.isComplex() || b.isComplex()) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> av = !a.isComplex() ? coerce::viewDouble(a, scratch) : keel::ArrayRef<keel::f64>{};
            const keel::ArrayRef<keel::f64> bv = !b.isComplex() ? coerce::viewDouble(b, scratch) : keel::ArrayRef<keel::f64>{};
            const keel::ArrayRef<keel::c64> ca = a.isComplex() ? coerce::viewComplex(a, scratch) : keel::ArrayRef<keel::c64>{};
            const keel::ArrayRef<keel::c64> cb = b.isComplex() ? coerce::viewComplex(b, scratch) : keel::ArrayRef<keel::c64>{};
            for (keel::usize i = 0u; i < n; ++i) {
                const keel::f64 ra = !ca.empty() ? ca[i].real() : av[i];
                const keel::f64 ia = !ca.empty() ? ca[i].imag() : 0.0;
                const keel::f64 rb = !cb.empty() ? cb[i].real() : bv[i];
                const keel::f64 ib = !cb.empty() ? cb[i].imag() : 0.0;
                const bool rEq = (ra == rb) || (nanEqual && keel::is_nan(ra) && keel::is_nan(rb));
                const bool iEq = (ia == ib) || (nanEqual && keel::is_nan(ia) && keel::is_nan(ib));
                if (!rEq || !iEq) return false;
            }
            return true;
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> av = coerce::viewDouble(a, scratch);
        const keel::ArrayRef<keel::f64> bv = coerce::viewDouble(b, scratch);
        for (keel::usize i = 0u; i < n; ++i) {
            if (av[i] == bv[i]) continue;
            if (nanEqual && keel::is_nan(av[i]) && keel::is_nan(bv[i])) continue;
            return false;
        }
        return true;
    }

    const ValueType t = ta;
    if (t == ValueType::DOUBLE) {
        const keel::f64 *da = a.data<keel::f64>(), *db = b.data<keel::f64>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (da[i] == db[i]) continue;
            if (nanEqual && keel::is_nan(da[i]) && keel::is_nan(db[i])) continue;
            return false;
        }
        return true;
    }
    if (t == ValueType::SINGLE) {
        const keel::f32 *fa = a.data<keel::f32>(), *fb = b.data<keel::f32>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (fa[i] == fb[i]) continue;
            if (nanEqual && keel::is_nan(fa[i]) && keel::is_nan(fb[i])) continue;
            return false;
        }
        return true;
    }
    if (t == ValueType::COMPLEX) {
        const keel::c64 *ca = a.data<keel::c64>(), *cb = b.data<keel::c64>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (ca[i] == cb[i]) continue;
            if (nanEqual) {
                const bool rEq = (ca[i].real() == cb[i].real()) || (keel::is_nan(ca[i].real()) && keel::is_nan(cb[i].real()));
                const bool iEq = (ca[i].imag() == cb[i].imag()) || (keel::is_nan(ca[i].imag()) && keel::is_nan(cb[i].imag()));
                if (rEq && iEq) continue;
            }
            return false;
        }
        return true;
    }
    if (t == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *ca = a.data<keel::c32>(), *cb = b.data<keel::c32>();
        for (keel::usize i = 0u; i < n; ++i) {
            if (ca[i] == cb[i]) continue;
            if (nanEqual) {
                const bool rEq = (ca[i].real() == cb[i].real()) || (keel::is_nan(ca[i].real()) && keel::is_nan(cb[i].real()));
                const bool iEq = (ca[i].imag() == cb[i].imag()) || (keel::is_nan(ca[i].imag()) && keel::is_nan(cb[i].imag()));
                if (rEq && iEq) continue;
            }
            return false;
        }
        return true;
    }
    if (t == ValueType::INT64) {
        const keel::i64 *ia = a.data<keel::i64>(), *ib = b.data<keel::i64>();
        for (keel::usize i = 0u; i < n; ++i) if (ia[i] != ib[i]) return false;
        return true;
    }
    if (t == ValueType::UINT64) {
        const keel::u64 *ua = a.data<keel::u64>(), *ub = b.data<keel::u64>();
        for (keel::usize i = 0u; i < n; ++i) if (ua[i] != ub[i]) return false;
        return true;
    }
    if (t == ValueType::CHAR)
        return n == 0u || keel::mem_cmp(a.data<char>(), b.data<char>(), n) == 0;
    if (t == ValueType::LOGICAL)
        return n == 0u || keel::mem_cmp(a.logicalSpan().data(), b.logicalSpan().data(), n) == 0;
    if (isIntegerType(t))
        return n == 0u || keel::mem_cmp(a.rawData(), b.rawData(), n * elementSize(t)) == 0;
    if (t == ValueType::CELL) {
        for (keel::usize i = 0u; i < n; ++i)
            if (!valuesEqual(cells::at(a, i), cells::at(b, i), nanEqual, mr)) return false;
        return true;
    }
    if (t == ValueType::STRUCT) {
        if (n == 0u) {
            const auto fa = structs::fieldNamesInOrder(a, mr);
            const auto fb = structs::fieldNamesInOrder(b, mr);
            if (fa.size() != fb.size()) return false;
            for (const auto &name : fa)
                if (!structs::hasField(b, name.as_ref())) return false;
            return true;
        }
        const bool aArr = structs::isArray(a);
        const bool bArr = structs::isArray(b);
        for (keel::usize i = 0u; i < n; ++i) {
            const auto &ma = aArr ? structs::arrayElem(a, i) : structs::fields(a);
            const auto &mb = bArr ? structs::arrayElem(b, i) : structs::fields(b);
            if (ma.size() != mb.size()) return false;
            for (auto entry : ma) {
                const Value *bv = mb.get(entry.key);
                if (!bv) return false;
                if (!valuesEqual(entry.value, *bv, nanEqual, mr)) return false;
            }
        }
        return true;
    }
    if (t == ValueType::STRING) {
        for (keel::usize i = 0u; i < n; ++i) {
            const bool ma = strings::isMissing(a, i);
            const bool mb = strings::isMissing(b, i);
            if (ma || mb) {
                if (nanEqual && ma && mb) continue;
                return false;
            }
            if (strings::elemRef(a, i) != strings::elemRef(b, i))
                return false;
        }
        return true;
    }
    if (t == ValueType::OBJECT) {
        if (objects::classNameRef(a) != objects::classNameRef(b)
            || objects::isHandle(a) != objects::isHandle(b))
            return false;
        const bool isHandle = objects::isHandle(a);
        for (keel::usize i = 0u; i < n; ++i) {
            const ObjectState *sa = objects::stateAt(a, i);
            const ObjectState *sb = objects::stateAt(b, i);
            if (isHandle) {
                if (sa != sb)
                    return false;
                continue;
            }
            if (sa == sb)
                continue;
            if (!sa || !sb || sa->enumName != sb->enumName)
                return false;
            if (sa->props.size() != sb->props.size())
                return false;
            for (auto entry : sa->props) {
                const Value *bv = sb->props.get(entry.key);
                if (!bv || !valuesEqual(entry.value, *bv, nanEqual, mr))
                    return false;
            }
        }
        return true;
    }
    return false;
}

Value isequal(const Value &a, const Value &b, keel::Allocator *mr)
{
    return Value::logicalScalar(valuesEqual(a, b, false, mr), mr);
}

Value isequal(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 2u, "isequal");
    bool eq = true;
    for (keel::usize i = 1u; i < args.size() && eq; ++i)
        eq = valuesEqual(args[0], args[i], false, mr);
    return Value::logicalScalar(eq, mr);
}

Value isequaln(const Value &a, const Value &b, keel::Allocator *mr)
{
    return Value::logicalScalar(valuesEqual(a, b, true, mr), mr);
}

Value isequaln(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 2u, "isequaln");
    bool eq = true;
    for (keel::usize i = 1u; i < args.size() && eq; ++i)
        eq = valuesEqual(args[0], args[i], true, mr);
    return Value::logicalScalar(eq, mr);
}

} // namespace numkit
