// src/value_colon.cpp
// Colon sequence builders and struct concatenation over numkit::Value.

#include "value_internal.hpp"

namespace numkit {

keel::usize colonCount(keel::f64 start, keel::f64 step, keel::f64 stop)
{
    if (keel::is_nan(start) || keel::is_nan(step) || keel::is_nan(stop))
        return 0;
    if (step == 0.0 || (step > 0 && stop < start) || (step < 0 && stop > start))
        return 0;
    if (keel::is_inf(start) || keel::is_inf(stop))
        throw numkit::Error("Maximum variable size allowed by the program is exceeded");
    if (keel::is_inf(step))
        return (step > 0 && stop >= start) || (step < 0 && stop <= start) ? 1 : 0;

    const keel::f64 rng = (stop - start) / step;
    const keel::f64 tol = 3.0 * keel::Limits<keel::f64>::kEpsilon
                           * keel::max(keel::abs(start), keel::abs(stop))
                           / keel::abs(step);
    keel::f64 n = keel::floor(rng + tol) + 1;
    if (n < 0)
        n = 0;
    keel::f64 last = start + (n - 1) * step;
    if (step > 0 && last > stop + tol * keel::abs(step))
        n--;
    if (step < 0 && last < stop - tol * keel::abs(step))
        n--;
    if (n < 0)
        n = 0;
    return keel::as<keel::usize>(n);
}

Value colonRange(keel::f64 start, keel::f64 stop, keel::Allocator *mr)
{
    return colonRange(start, 1.0, stop, mr);
}

Value colonRange(keel::f64 start, keel::f64 step, keel::f64 stop, keel::Allocator *mr)
{
    if (keel::is_nan(start) || keel::is_nan(step) || keel::is_nan(stop))
        return Value::scalar(keel::kNaN, mr);
    keel::usize count = colonCount(start, step, stop);
    auto result = Value::matrix(1, count, ValueType::DOUBLE, mr);
    if (count > 0) {
        keel::f64 *d = result.dataMut<keel::f64>();
        for (keel::usize i = 0; i < count; ++i)
            d[i] = start + keel::as<keel::f64>(i) * step;
        if (count >= 2) {
            keel::f64 last = start + keel::as<keel::f64>(count - 1) * step;
            if ((step > 0 && last > stop) || (step < 0 && last < stop))
                d[count - 1] = stop;
        }
    }
    return result;
}

Value colonRangeTyped(keel::f64 start, keel::f64 stop, ValueType t,
                      keel::Allocator *mr)
{
    return colonRangeTyped(start, 1.0, stop, t, mr);
}

Value colonRangeTyped(keel::f64 start, keel::f64 step, keel::f64 stop,
                      ValueType t, keel::Allocator *mr)
{
    if (t == ValueType::DOUBLE)
        return colonRange(start, step, stop, mr);
    if (keel::is_nan(start) || keel::is_nan(step) || keel::is_nan(stop)) {
        if (t == ValueType::SINGLE) {
            Value s = Value::matrixUninit(1, 1, ValueType::SINGLE, mr);
            s.dataMut<keel::f32>()[0] = keel::kNaNF;
            return s;
        }
        return Value::matrix(1, 0, t, mr);
    }
    keel::usize count = colonCount(start, step, stop);
    Value result = Value::matrix(1, count, t, mr);
    if (count == 0) return result;
    auto write_loop = [&](auto *dp, auto /*tag*/) {
        using T = keel::RemovePointer<decltype(dp)>;
        for (keel::usize i = 0; i < count; ++i)
            dp[i] = keel::as<T>(start + keel::as<keel::f64>(i) * step);
        if (count >= 2) {
            keel::f64 last = start + keel::as<keel::f64>(count - 1) * step;
            if ((step > 0 && last > stop) || (step < 0 && last < stop))
                dp[count - 1] = keel::as<T>(stop);
        }
    };
    switch (t) {
      case ValueType::CHAR: {
        char *cp = result.dataMut<char>();
        for (keel::usize i = 0; i < count; ++i) {
            keel::f64 v = keel::floor(start + keel::as<keel::f64>(i) * step);
            if (v < 0.0) v = 0.0;
            else if (v > 255.0) v = 255.0;
            cp[i] = keel::as<char>(keel::as<keel::u8>(v));
        }
        break;
      }
      case ValueType::SINGLE:  write_loop(result.dataMut<keel::f32>(),  keel::f32{}); break;
      case ValueType::LOGICAL: write_loop(result.logicalSpanMut().data(), keel::u8{});  break;
      case ValueType::INT8:    write_loop(result.dataMut<keel::i8>(),    keel::i8{});  break;
      case ValueType::INT16:   write_loop(result.dataMut<keel::i16>(),   keel::i16{}); break;
      case ValueType::INT32:   write_loop(result.dataMut<keel::i32>(),   keel::i32{}); break;
      case ValueType::INT64:   write_loop(result.dataMut<keel::i64>(),   keel::i64{}); break;
      case ValueType::UINT8:   write_loop(result.dataMut<keel::u8>(),   keel::u8{});  break;
      case ValueType::UINT16:  write_loop(result.dataMut<keel::u16>(),  keel::u16{}); break;
      case ValueType::UINT32:  write_loop(result.dataMut<keel::u32>(),  keel::u32{}); break;
      case ValueType::UINT64:  write_loop(result.dataMut<keel::u64>(),  keel::u64{}); break;
      default:
        throw numkit::Error("colonRangeTyped: unsupported output type");
    }
    return result;
}

Value ValueInternalAccess::concatStructs(const Value *elems, keel::usize count, bool vertical,
                                         keel::Allocator *mr)
{
    if (!mr)
        mr = keel::default_allocator();
    keel::SmallArray<const Value *, 8> ops(mr);
    for (keel::usize i = 0; i < count; ++i) {
        if (elems[i].isEmpty())
            continue;
        if (!elems[i].isStruct())
            throw numkit::Error(
                keel::format_small<128>("Conversion to struct from {} is not possible",
                                        mtypeName(elems[i].type())).c_str());
        ops.push_back(&elems[i]);
    }
    if (ops.empty())
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    const keel::Array<keel::String> fields0 = structs::fieldNamesInOrder(*ops[0]);
    {
        keel::Array<keel::String> sorted0 = fields0.clone(mr);
        keel::sort(sorted0);
        for (keel::usize k = 1; k < ops.size(); ++k) {
            keel::Array<keel::String> fk = structs::fieldNamesInOrder(*ops[k]);
            keel::sort(fk);
            bool same = (fk.size() == sorted0.size());
            if (same) {
                for (keel::usize j = 0; j < fk.size(); ++j) {
                    if (fk[j] != sorted0[j]) {
                        same = false;
                        break;
                    }
                }
            }
            if (!same)
                throw numkit::Error(
                    "Names of fields in structure arrays being concatenated "
                    "do not match. Concatenation of structure arrays "
                    "requires that these arrays have the same set of "
                    "fields.");
        }
    }

    auto srcElem = [](const Value &v, keel::usize flat) -> const keel::HashMap<keel::String, Value> & {
        return structs::isArray(v) ? structs::arrayElem(v, flat) : structs::fields(v);
    };

    keel::usize totalA = 0, b = 0;
    bool bSet = false;
    for (const Value *op : ops) {
        const keel::usize r = op->dims().rows(), c = op->dims().cols();
        totalA += vertical ? r : c;
        if (op->numel() == 0) {
            b = keel::max(b, vertical ? c : r);
        } else {
            const keel::usize other = vertical ? c : r;
            if (bSet && b != other)
                throw numkit::Error(
                    "Dimensions of arrays being concatenated are not "
                    "consistent");
            b = other;
            bSet = true;
        }
    }
    const keel::usize rows = vertical ? totalA : b;
    const keel::usize cols = vertical ? b : totalA;
    Value out = structs::createArray(rows, cols, mr);
    keel::usize off = 0;
    for (const Value *op : ops) {
        const keel::usize r = op->dims().rows(), c = op->dims().cols();
        for (keel::usize cc = 0; cc < c; ++cc) {
            for (keel::usize rr = 0; rr < r; ++rr) {
                const keel::usize src = cc * r + rr;
                const keel::usize dst = vertical ? cc * rows + (off + rr)
                                            : (off + cc) * rows + rr;
                const auto &m = srcElem(*op, src);
                for (const keel::String &name : fields0) {
                    if (const Value *vp = m.get(name))
                        structs::setField(out, dst, name, *vp);
                }
            }
        }
        off += vertical ? r : c;
    }
    return out;
}

} // namespace numkit
