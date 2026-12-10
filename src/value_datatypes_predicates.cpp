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

#include <numkit/value/datatypes.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit {
namespace {

inline bool typeHasMissing(ValueType t) noexcept
{
    return t == ValueType::DOUBLE || t == ValueType::SINGLE;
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
    keel::Allocator *p = mr;
    if (x.isSparse())
        return sparseFloatPredicate(x, SparseFloatPred::ISNAN, p);
    if (x.isScalar() && x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::is_nan(x.toScalar()), p);
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0u) return r;
    if (x.type() == ValueType::COMPLEX)             keel::vmath::is_nan_mask<keel::c64>(x.complexData(), r.logicalDataMut(), n);
    else if (x.type() == ValueType::COMPLEX_SINGLE) keel::vmath::is_nan_mask<keel::c32>(x.complexSingleData(), r.logicalDataMut(), n);
    else if (x.type() == ValueType::DOUBLE)         keel::vmath::is_nan_mask<keel::f64>(x.doubleData(), r.logicalDataMut(), n);
    else if (x.type() == ValueType::SINGLE)         keel::vmath::is_nan_mask<keel::f32>(x.singleData(), r.logicalDataMut(), n);
    else keel::mem_zero(r.logicalDataMut(), n);
    return r;
}

Value isinf(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isSparse())
        return sparseFloatPredicate(x, SparseFloatPred::ISINF, p);
    if (x.isScalar() && x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::is_inf(x.toScalar()), p);
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0u) return r;
    if (x.type() == ValueType::COMPLEX)             keel::vmath::is_inf_mask<keel::c64>(x.complexData(), r.logicalDataMut(), n);
    else if (x.type() == ValueType::COMPLEX_SINGLE) keel::vmath::is_inf_mask<keel::c32>(x.complexSingleData(), r.logicalDataMut(), n);
    else if (x.type() == ValueType::DOUBLE)         keel::vmath::is_inf_mask<keel::f64>(x.doubleData(), r.logicalDataMut(), n);
    else if (x.type() == ValueType::SINGLE)         keel::vmath::is_inf_mask<keel::f32>(x.singleData(), r.logicalDataMut(), n);
    else keel::mem_zero(r.logicalDataMut(), n);
    return r;
}

Value isfinite(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isSparse())
        return sparseFloatPredicate(x, SparseFloatPred::ISFINITE, p);
    if (x.isScalar() && x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::is_finite(x.toScalar()), p);
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0u) return r;
    if (x.type() == ValueType::COMPLEX)             keel::vmath::is_finite_mask<keel::c64>(x.complexData(), r.logicalDataMut(), n);
    else if (x.type() == ValueType::COMPLEX_SINGLE) keel::vmath::is_finite_mask<keel::c32>(x.complexSingleData(), r.logicalDataMut(), n);
    else if (x.type() == ValueType::DOUBLE)         keel::vmath::is_finite_mask<keel::f64>(x.doubleData(), r.logicalDataMut(), n);
    else if (x.type() == ValueType::SINGLE)         keel::vmath::is_finite_mask<keel::f32>(x.singleData(), r.logicalDataMut(), n);
    else keel::mem_set(r.logicalDataMut(), 1, n);
    return r;
}

Value ismissing(const Value &x, keel::Allocator *mr)
{
    return ismissing(x, Value(), mr);
}

Value ismissing(const Value &x, const Value &indicator, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isString() && indicator.isEmpty()) {
        if (x.isScalar())
            return Value::logicalScalar(x.stringIsMissing(0u), p);
        auto r = createLike(x, ValueType::LOGICAL, p);
        keel::u8 *out = r.logicalDataMut();
        for (keel::usize i = 0u; i < x.numel(); ++i)
            out[i] = x.stringIsMissing(i) ? 1u : 0u;
        return r;
    }
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0u) return r;

    keel::u8 *out = r.logicalDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(p);
    const bool have_ind = (!indicator.isEmpty());
    keel::Array<keel::f64> ind_vals(scratch.allocator());
    if (have_ind) {
        ind_vals.reserve(indicator.numel());
        const keel::ArrayRef<keel::f64> iv = indicator.viewDouble(scratch);
        for (keel::f64 v : iv) ind_vals.push_back(v);
    }
    const bool float_class = typeHasMissing(x.type());
    if (!have_ind) {
        if (float_class) {
            if (x.type() == ValueType::DOUBLE) keel::vmath::is_nan_mask<keel::f64>(x.doubleData(), out, n);
            else keel::vmath::is_nan_mask<keel::f32>(x.singleData(), out, n);
        } else {
            keel::fill(out, out + n, keel::u8{0u});
        }
        return r;
    }
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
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

Value standardizeMissing(const Value &x, const Value &indicator, keel::Allocator *mr)
{
    return x.standardizeMissing(indicator, mr);
}

Value anymissing(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    const keel::usize n = x.numel();
    if (n == 0u || !typeHasMissing(x.type()))
        return Value::logicalScalar(false, p);
    if (x.type() == ValueType::DOUBLE) {
        const keel::f64 *src = x.doubleData();
        for (keel::usize i = 0u; i < n; ++i)
            if (keel::is_nan(src[i])) return Value::logicalScalar(true, p);
    } else {
        const keel::f32 *src = x.singleData();
        for (keel::usize i = 0u; i < n; ++i)
            if (keel::is_nan(src[i])) return Value::logicalScalar(true, p);
    }
    return Value::logicalScalar(false, p);
}

Value isvector(const Value &x, keel::Allocator *mr)
{
    const auto &d = x.dims();
    return Value::logicalScalar(d.ndim() <= 2 && (d.rows() == 1u || d.cols() == 1u) && x.numel() > 0u, mr);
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

Value isuniform(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty() || x.isScalar()) return Value::logicalScalar(true, mr);
    const keel::usize n = x.numel();
    const auto &d = x.dims();
    if (d.ndim() > 2 || (d.rows() != 1u && d.cols() != 1u))
        throw Error("isuniform: input must be a vector");
    if (n < 2u) return Value::logicalScalar(true, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> pv = x.viewDouble(scratch);
    const keel::f64 *p = pv.data();
    for (keel::usize i = 0u; i < n; ++i)
        if (!keel::is_finite(p[i])) return Value::logicalScalar(false, mr);
    const keel::f64 step = p[1] - p[0];
    keel::f64 scale = keel::abs(step);
    for (keel::usize i = 0u; i < n; ++i) scale = keel::max(scale, keel::abs(p[i]));
    const keel::f64 tol = 4.0 * keel::Limits<keel::f64>::kEpsilon * scale;
    for (keel::usize i = 1u; i < n - 1u; ++i) {
        const keel::f64 s = p[i + 1u] - p[i];
        if (keel::abs(s - step) > tol) return Value::logicalScalar(false, mr);
    }
    return Value::logicalScalar(true, mr);
}

Value allfinite(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::logicalScalar(true, mr);
    if (!x.isNumeric()) return Value::logicalScalar(false, mr);
    if (x.isScalar()) {
        if (x.isComplex()) {
            const auto c = x.toComplex();
            return Value::logicalScalar(keel::is_finite(c.real()) && keel::is_finite(c.imag()), mr);
        }
        if (x.type() == ValueType::DOUBLE) return Value::logicalScalar(keel::is_finite(x.toScalar()), mr);
        if (x.type() == ValueType::SINGLE) return Value::logicalScalar(keel::is_finite(x.singleData()[0]), mr);
        return Value::logicalScalar(true, mr);
    }
    if (x.type() == ValueType::COMPLEX)        return Value::logicalScalar(keel::vmath::all_finite<keel::c64>(x.complexData(), x.numel()), mr);
    if (x.type() == ValueType::COMPLEX_SINGLE) return Value::logicalScalar(keel::vmath::all_finite<keel::c32>(x.complexSingleData(), x.numel()), mr);
    if (x.type() == ValueType::DOUBLE)         return Value::logicalScalar(keel::vmath::all_finite<keel::f64>(x.doubleData(), x.numel()), mr);
    if (x.type() == ValueType::SINGLE)         return Value::logicalScalar(keel::vmath::all_finite<keel::f32>(x.singleData(), x.numel()), mr);
    return Value::logicalScalar(true, mr);
}

Value anynan(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty() || !x.isNumeric()) return Value::logicalScalar(false, mr);
    if (x.isScalar()) {
        if (x.isComplex()) {
            const auto c = x.toComplex();
            return Value::logicalScalar(keel::is_nan(c.real()) || keel::is_nan(c.imag()), mr);
        }
        if (x.type() == ValueType::DOUBLE) return Value::logicalScalar(keel::is_nan(x.toScalar()), mr);
        if (x.type() == ValueType::SINGLE) return Value::logicalScalar(keel::is_nan(x.singleData()[0]), mr);
        return Value::logicalScalar(false, mr);
    }
    if (x.type() == ValueType::COMPLEX)        return Value::logicalScalar(keel::vmath::any_nan<keel::c64>(x.complexData(), x.numel()), mr);
    if (x.type() == ValueType::COMPLEX_SINGLE) return Value::logicalScalar(keel::vmath::any_nan<keel::c32>(x.complexSingleData(), x.numel()), mr);
    if (x.type() == ValueType::DOUBLE)         return Value::logicalScalar(keel::vmath::any_nan<keel::f64>(x.doubleData(), x.numel()), mr);
    if (x.type() == ValueType::SINGLE)         return Value::logicalScalar(keel::vmath::any_nan<keel::f32>(x.singleData(), x.numel()), mr);
    return Value::logicalScalar(false, mr);
}

Value classOf(const Value &x, keel::Allocator *mr)
{
    if (x.isObject())
        return Value::fromString(x.objectClassNameRef(), mr);
    return Value::fromString(mtypeName(x.type()), mr);
}

} // namespace numkit
