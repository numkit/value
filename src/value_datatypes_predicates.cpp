// src/value_datatypes_predicates.cpp
//
// Type, shape, NaN/Inf/finite, missing, order, and class predicates.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {
namespace {

bool typeHasMissing(ValueType t) noexcept
{
    return t == ValueType::DOUBLE || t == ValueType::SINGLE
        || t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE;
}

void collectTextIndicators(const Value &ind, keel::Allocator *alloc,
                           keel::Array<keel::String> &outStrs, bool &outHasMissing)
{
    outHasMissing = false;
    if (ind.isString()) {
        for (keel::usize k = 0u; k < ind.numel(); ++k) {
            if (strings::isMissing(ind, k))
                outHasMissing = true;
            else
                outStrs.push_back(keel::String::from(strings::elemRef(ind, k), alloc));
        }
        return;
    }
    if (ind.isChar()) {
        if (ind.dims().ndim() > 2 || (!ind.isEmpty() && ind.dims().rows() != 1u))
            throw Error("ismissing: char indicator must be a row vector",
                        0, 0, "ismissing", "", "numkit:ismissing:badIndicator");
        outStrs.push_back(ind.toString(alloc));
        return;
    }
    if (ind.isCell()) {
        for (keel::usize k = 0u; k < ind.numel(); ++k) {
            const Value &c = cells::at(ind, k);
            if (c.isChar()) {
                outStrs.push_back(c.toString(alloc));
            } else if (c.isString() && c.isScalar()) {
                if (strings::isMissing(c, 0u)) outHasMissing = true;
                else outStrs.push_back(keel::String::from(strings::elemRef(c, 0u), alloc));
            } else {
                throw Error("ismissing: invalid indicator element in cell",
                            0, 0, "ismissing", "", "numkit:ismissing:badIndicator");
            }
        }
        return;
    }
    throw Error("ismissing: text array requires text missing-value indicators",
                0, 0, "ismissing", "", "numkit:ismissing:badIndicator");
}

} // namespace

Value isnumeric(const Value &x, keel::Allocator *mr) { return Value::logicalScalar(x.isNumeric(), mr); }
Value islogical(const Value &x, keel::Allocator *mr) { return Value::logicalScalar(x.isLogical(), mr); }
Value ischar(const Value &x, keel::Allocator *mr)    { return Value::logicalScalar(x.isChar(), mr); }
Value isstring(const Value &x, keel::Allocator *mr)  { return Value::logicalScalar(x.isString(), mr); }
Value iscell(const Value &x, keel::Allocator *mr)    { return Value::logicalScalar(x.isCell(), mr); }
Value isstruct(const Value &x, keel::Allocator *mr)  { return Value::logicalScalar(x.isStruct(), mr); }
Value isempty(const Value &x, keel::Allocator *mr)   { return Value::logicalScalar(x.isEmpty(), mr); }
Value isscalar(const Value &x, keel::Allocator *mr)  { return Value::logicalScalar(x.isScalar(), mr); }
Value isinteger(const Value &x, keel::Allocator *mr) { return Value::logicalScalar(isIntegerType(x.type()), mr); }
Value isfloat(const Value &x, keel::Allocator *mr)   { return Value::logicalScalar(isFloatType(x.type()), mr); }
Value issingle(const Value &x, keel::Allocator *mr)  { return Value::logicalScalar(x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE, mr); }
Value issparse(const Value &x, keel::Allocator *mr)   { return Value::logicalScalar(x.isSparse(), mr); }

Value isnan(const Value &x, keel::Allocator *mr)
{
    argcheck::require(x, "isnan", "x", 1u, argcheck::kNumericLogicalChar);
    keel::Allocator *p = mr;
    if (x.isSparse())
        return sparseFloatPredicate(x, SparseFloatPred::ISNAN, p);
    if (x.isScalar() && x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::is_nan(x.toScalar()), p);
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0u) return r;
    if (x.type() == ValueType::COMPLEX)             keel::vmath::is_nan_mask<keel::c64>(x.data<keel::c64>(), r.logicalSpanMut().data(), n);
    else if (x.type() == ValueType::COMPLEX_SINGLE) keel::vmath::is_nan_mask<keel::c32>(x.data<keel::c32>(), r.logicalSpanMut().data(), n);
    else if (x.type() == ValueType::DOUBLE)         keel::vmath::is_nan_mask<keel::f64>(x.data<keel::f64>(), r.logicalSpanMut().data(), n);
    else if (x.type() == ValueType::SINGLE)         keel::vmath::is_nan_mask<keel::f32>(x.data<keel::f32>(), r.logicalSpanMut().data(), n);
    else keel::mem_zero(r.logicalSpanMut().data(), n);
    return r;
}

Value isinf(const Value &x, keel::Allocator *mr)
{
    argcheck::require(x, "isinf", "x", 1u, argcheck::kNumericLogicalChar);
    keel::Allocator *p = mr;
    if (x.isSparse())
        return sparseFloatPredicate(x, SparseFloatPred::ISINF, p);
    if (x.isScalar() && x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::is_inf(x.toScalar()), p);
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0u) return r;
    if (x.type() == ValueType::COMPLEX)             keel::vmath::is_inf_mask<keel::c64>(x.data<keel::c64>(), r.logicalSpanMut().data(), n);
    else if (x.type() == ValueType::COMPLEX_SINGLE) keel::vmath::is_inf_mask<keel::c32>(x.data<keel::c32>(), r.logicalSpanMut().data(), n);
    else if (x.type() == ValueType::DOUBLE)         keel::vmath::is_inf_mask<keel::f64>(x.data<keel::f64>(), r.logicalSpanMut().data(), n);
    else if (x.type() == ValueType::SINGLE)         keel::vmath::is_inf_mask<keel::f32>(x.data<keel::f32>(), r.logicalSpanMut().data(), n);
    else keel::mem_zero(r.logicalSpanMut().data(), n);
    return r;
}

Value isfinite(const Value &x, keel::Allocator *mr)
{
    argcheck::require(x, "isfinite", "x", 1u, argcheck::kNumericLogicalChar);
    keel::Allocator *p = mr;
    if (x.isSparse())
        return sparseFloatPredicate(x, SparseFloatPred::ISFINITE, p);
    if (x.isScalar() && x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::is_finite(x.toScalar()), p);
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0u) return r;
    if (x.type() == ValueType::COMPLEX)             keel::vmath::is_finite_mask<keel::c64>(x.data<keel::c64>(), r.logicalSpanMut().data(), n);
    else if (x.type() == ValueType::COMPLEX_SINGLE) keel::vmath::is_finite_mask<keel::c32>(x.data<keel::c32>(), r.logicalSpanMut().data(), n);
    else if (x.type() == ValueType::DOUBLE)         keel::vmath::is_finite_mask<keel::f64>(x.data<keel::f64>(), r.logicalSpanMut().data(), n);
    else if (x.type() == ValueType::SINGLE)         keel::vmath::is_finite_mask<keel::f32>(x.data<keel::f32>(), r.logicalSpanMut().data(), n);
    else keel::mem_set(r.logicalSpanMut().data(), 1, n);
    return r;
}

Value ismissing(const Value &x, keel::Allocator *mr)
{
    return ismissing(x, Value(), mr);
}

Value ismissing(const Value &x, const Value &indicator, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    const bool have_ind = !indicator.isUnset();
    const keel::usize n = x.numel();

    if (x.isString()) {
        auto r = createLike(x, ValueType::LOGICAL, p);
        if (n == 0u) return r;
        keel::u8 *out = r.logicalSpanMut().data();
        if (!have_ind) {
            for (keel::usize i = 0u; i < n; ++i)
                out[i] = strings::isMissing(x, i) ? 1u : 0u;
            return r;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::String> indStrs(scratch.allocator());
        bool indHasMissing = false;
        collectTextIndicators(indicator, scratch.allocator(), indStrs, indHasMissing);
        for (keel::usize i = 0u; i < n; ++i) {
            if (strings::isMissing(x, i)) {
                out[i] = indHasMissing ? 1u : 0u;
            } else {
                const keel::StringRef s = strings::elemRef(x, i);
                bool tf = false;
                for (keel::usize k = 0u; k < indStrs.size(); ++k) {
                    if (s == indStrs[k].as_ref()) { tf = true; break; }
                }
                out[i] = tf ? 1u : 0u;
            }
        }
        return r;
    }

    if (x.isCell()) {
        auto r = createLike(x, ValueType::LOGICAL, p);
        if (n == 0u) return r;
        keel::u8 *out = r.logicalSpanMut().data();
        for (keel::usize i = 0u; i < n; ++i) {
            if (!cells::at(x, i).isChar())
                throw Error("ismissing: cell array input must be a cell array of character vectors",
                            0, 0, "ismissing", "", "numkit:ismissing:badCell");
        }
        if (!have_ind) {
            for (keel::usize i = 0u; i < n; ++i)
                out[i] = (cells::at(x, i).numel() == 0u) ? 1u : 0u;
            return r;
        }
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::String> indStrs(scratch.allocator());
        bool indHasMissing = false;
        collectTextIndicators(indicator, scratch.allocator(), indStrs, indHasMissing);
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::String cs = cells::at(x, i).toString(scratch.allocator());
            bool tf = false;
            for (keel::usize k = 0u; k < indStrs.size(); ++k) {
                if (cs.as_ref() == indStrs[k].as_ref()) { tf = true; break; }
            }
            out[i] = tf ? 1u : 0u;
        }
        return r;
    }

    auto r = createLike(x, ValueType::LOGICAL, p);
    if (n == 0u) return r;

    keel::u8 *out = r.logicalSpanMut().data();
    keel::ArenaTemp scratch = keel::get_scratch(p);
    keel::Array<keel::f64> ind_vals(scratch.allocator());
    if (have_ind) {
        ind_vals.reserve(indicator.numel());
        const keel::ArrayRef<keel::f64> iv = coerce::viewDouble(indicator, scratch);
        for (keel::f64 v : iv) ind_vals.push_back(v);
    }
    const bool float_class = typeHasMissing(x.type());
    if (!have_ind) {
        if (float_class) {
            if (x.type() == ValueType::DOUBLE)              keel::vmath::is_nan_mask<keel::f64>(x.data<keel::f64>(), out, n);
            else if (x.type() == ValueType::SINGLE)         keel::vmath::is_nan_mask<keel::f32>(x.data<keel::f32>(), out, n);
            else if (x.type() == ValueType::COMPLEX)        keel::vmath::is_nan_mask<keel::c64>(x.data<keel::c64>(), out, n);
            else                                            keel::vmath::is_nan_mask<keel::c32>(x.data<keel::c32>(), out, n);
        } else {
            keel::fill(out, out + n, keel::u8{0u});
        }
        return r;
    }
    const keel::ArrayRef<keel::f64> xv = coerce::viewDouble(x, scratch);
    for (keel::usize i = 0u; i < n; ++i) {
        const keel::f64 xi = xv[i];
        const bool xi_nan = keel::is_nan(xi);
        bool tf = false;
        for (keel::f64 v : ind_vals) {
            if (keel::is_nan(v)) { if (xi_nan) { tf = true; break; } }
            else if (xi == v) { tf = true; break; }
        }
        out[i] = tf ? 1u : 0u;
    }
    return r;
}

Value anymissing(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    const keel::usize n = x.numel();
    if (n == 0u) return Value::logicalScalar(false, p);
    if (x.isString()) {
        for (keel::usize i = 0u; i < n; ++i)
            if (strings::isMissing(x, i)) return Value::logicalScalar(true, p);
        return Value::logicalScalar(false, p);
    }
    if (x.isCell()) {
        for (keel::usize i = 0u; i < n; ++i) {
            if (!cells::at(x, i).isChar())
                throw Error("anymissing: cell array input must be a cell array of character vectors",
                            0, 0, "anymissing", "", "numkit:anymissing:badCell");
        }
        for (keel::usize i = 0u; i < n; ++i)
            if (cells::at(x, i).numel() == 0u) return Value::logicalScalar(true, p);
        return Value::logicalScalar(false, p);
    }
    if (x.isSparse()) {
        const SparseData *sd = SparseValueAccess::constData(x);
        if (!sd || sd->isLogical()) return Value::logicalScalar(false, p);
        if (sd->isComplex()) {
            for (keel::usize k = 0u; k < sd->complexMat().values.size(); ++k)
                if (keel::is_nan(sd->complexMat().values[k].real()) || keel::is_nan(sd->complexMat().values[k].imag()))
                    return Value::logicalScalar(true, p);
        } else {
            for (keel::usize k = 0u; k < sd->doubleMat().values.size(); ++k)
                if (keel::is_nan(sd->doubleMat().values[k]))
                    return Value::logicalScalar(true, p);
        }
        return Value::logicalScalar(false, p);
    }
    if (!typeHasMissing(x.type()))
        return Value::logicalScalar(false, p);
    if (x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::vmath::any_nan<keel::f64>(x.data<keel::f64>(), n), p);
    if (x.type() == ValueType::SINGLE)
        return Value::logicalScalar(keel::vmath::any_nan<keel::f32>(x.data<keel::f32>(), n), p);
    if (x.type() == ValueType::COMPLEX)
        return Value::logicalScalar(keel::vmath::any_nan<keel::c64>(x.data<keel::c64>(), n), p);
    return Value::logicalScalar(keel::vmath::any_nan<keel::c32>(x.data<keel::c32>(), n), p);
}

Value isvector(const Value &x, keel::Allocator *mr)
{
    const auto &d = x.dims();
    return Value::logicalScalar(d.ndim() <= 2 && (d.rows() == 1u || d.cols() == 1u), mr);
}

Value isrow(const Value &x, keel::Allocator *mr)
{
    const auto &d = x.dims();
    return Value::logicalScalar(d.ndim() <= 2 && d.rows() == 1u, mr);
}

Value iscolumn(const Value &x, keel::Allocator *mr)
{
    const auto &d = x.dims();
    return Value::logicalScalar(d.ndim() <= 2 && d.cols() == 1u, mr);
}

Value ismatrix(const Value &x, keel::Allocator *mr)
{
    return Value::logicalScalar(x.dims().ndim() <= 2, mr);
}

void isuniform(const Value &x, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (outs.empty()) return;
    const auto &d = x.dims();
    if (!x.isEmpty() && (d.ndim() > 2 || (d.rows() != 1u && d.cols() != 1u)))
        throw Error("isuniform: input must be a vector");
    const bool isSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE);
    auto makeStep = [&](bool ok, keel::f64 stepVal) -> Value {
        if (isSingle) {
            Value v = Value::matrix(1u, 1u, ValueType::SINGLE, mr);
            v.dataMut<keel::f32>()[0] = ok ? keel::as<keel::f32>(stepVal) : keel::kNaNF;
            return v;
        }
        return Value::scalar(ok ? stepVal : keel::kNaN, mr);
    };
    const keel::usize n = x.numel();
    if (n < 2u) {
        outs[0] = Value::logicalScalar(false, mr);
        if (outs.size() >= 2u) outs[1] = makeStep(false, keel::kNaN);
        return;
    }

    auto checkUniform = [&](const auto *p, auto epsVal) {
        using T = decltype(epsVal);
        for (keel::usize i = 0u; i < n; ++i) {
            if (!keel::is_finite(p[i])) {
                outs[0] = Value::logicalScalar(false, mr);
                if (outs.size() >= 2u) outs[1] = makeStep(false, keel::kNaN);
                return;
            }
        }
        const T step = p[1] - p[0];
        T scale = keel::abs(step);
        for (keel::usize i = 0u; i < n; ++i)
            scale = keel::max(scale, keel::abs(p[i]));
        const T tol = keel::as<T>(4) * epsVal * scale;
        bool ok = true;
        for (keel::usize i = 1u; i < n - 1u; ++i) {
            const T s = p[i + 1u] - p[i];
            if (keel::abs(s - step) > tol) { ok = false; break; }
        }
        outs[0] = Value::logicalScalar(ok, mr);
        if (outs.size() >= 2u) outs[1] = makeStep(ok, keel::as<keel::f64>(step));
    };

    if (isSingle) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto pv = coerce::viewSingle(x, scratch);
        checkUniform(pv.data(), keel::Limits<keel::f32>::kEpsilon);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto pv = coerce::viewDouble(x, scratch);
        checkUniform(pv.data(), keel::Limits<keel::f64>::kEpsilon);
    }
}

Value allfinite(const Value &x, keel::Allocator *mr)
{
    argcheck::require(x, "allfinite", "x", 1u, argcheck::kNumericLogicalChar);
    if (x.isEmpty()) return Value::logicalScalar(true, mr);
    if (x.isScalar()) {
        if (x.isComplex()) {
            const auto c = coerce::toComplex(x);
            return Value::logicalScalar(keel::is_finite(c.real()) && keel::is_finite(c.imag()), mr);
        }
        if (x.type() == ValueType::DOUBLE) return Value::logicalScalar(keel::is_finite(x.toScalar()), mr);
        if (x.type() == ValueType::SINGLE) return Value::logicalScalar(keel::is_finite(x.data<keel::f32>()[0]), mr);
        return Value::logicalScalar(true, mr);
    }
    if (x.type() == ValueType::COMPLEX)        return Value::logicalScalar(keel::vmath::all_finite<keel::c64>(x.data<keel::c64>(), x.numel()), mr);
    if (x.type() == ValueType::COMPLEX_SINGLE) return Value::logicalScalar(keel::vmath::all_finite<keel::c32>(x.data<keel::c32>(), x.numel()), mr);
    if (x.type() == ValueType::DOUBLE)         return Value::logicalScalar(keel::vmath::all_finite<keel::f64>(x.data<keel::f64>(), x.numel()), mr);
    if (x.type() == ValueType::SINGLE)         return Value::logicalScalar(keel::vmath::all_finite<keel::f32>(x.data<keel::f32>(), x.numel()), mr);
    return Value::logicalScalar(true, mr);
}

Value anynan(const Value &x, keel::Allocator *mr)
{
    argcheck::require(x, "anynan", "x", 1u, argcheck::kNumericLogicalChar);
    if (x.isEmpty()) return Value::logicalScalar(false, mr);
    if (x.isScalar()) {
        if (x.isComplex()) {
            const auto c = coerce::toComplex(x);
            return Value::logicalScalar(keel::is_nan(c.real()) || keel::is_nan(c.imag()), mr);
        }
        if (x.type() == ValueType::DOUBLE) return Value::logicalScalar(keel::is_nan(x.toScalar()), mr);
        if (x.type() == ValueType::SINGLE) return Value::logicalScalar(keel::is_nan(x.data<keel::f32>()[0]), mr);
        return Value::logicalScalar(false, mr);
    }
    if (x.type() == ValueType::COMPLEX)        return Value::logicalScalar(keel::vmath::any_nan<keel::c64>(x.data<keel::c64>(), x.numel()), mr);
    if (x.type() == ValueType::COMPLEX_SINGLE) return Value::logicalScalar(keel::vmath::any_nan<keel::c32>(x.data<keel::c32>(), x.numel()), mr);
    if (x.type() == ValueType::DOUBLE)         return Value::logicalScalar(keel::vmath::any_nan<keel::f64>(x.data<keel::f64>(), x.numel()), mr);
    if (x.type() == ValueType::SINGLE)         return Value::logicalScalar(keel::vmath::any_nan<keel::f32>(x.data<keel::f32>(), x.numel()), mr);
    return Value::logicalScalar(false, mr);
}

Value classOf(const Value &x, keel::Allocator *mr)
{
    if (x.isObject())
        return Value::fromString(objects::classNameRef(x), mr);
    return Value::fromString(mtypeName(x.type()), mr);
}

} // namespace numkit
