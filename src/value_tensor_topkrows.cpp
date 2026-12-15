// src/value_tensor_topkrows.cpp
//
// Pure L0 topkrows over numkit::Value.

#include <numkit/value/tensor_ops.hpp>
#include "value_tensor_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>

#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit {

namespace {

keel::String toLowerAsciiAlloc(keel::StringRef sv, keel::Allocator *alloc)
{
    keel::String s = keel::String::from(sv, alloc);
    s.to_ascii_lower_in_place();
    return s;
}

template <typename C>
void topkrowsPermComplex(const C *data, keel::usize rows, keel::usize cols, keel::usize kk,
                         keel::ArrayRef<keel::usize> keyCols, keel::ArrayRef<keel::u8> descFlags,
                         bool compareRealFirst, keel::usize *permOut, keel::Allocator *scratchAlloc)
{
    using R = typename C::ValueType;
    keel::ArenaTemp scratch = keel::get_scratch(scratchAlloc);
    auto idx = scratch.alloc_slice<keel::usize>(rows);
    for (keel::usize i = 0u; i < rows; ++i) idx[i] = i;

    keel::stable_sort(idx.data(), rows,
        [data, rows, cols, keyCols, descFlags, compareRealFirst](keel::usize a, keel::usize b) noexcept {
            for (keel::usize j = 0u; j < keyCols.size(); ++j) {
                const keel::usize c = keyCols[j];
                if (c >= cols) continue;
                const C za = data[c * rows + a];
                const C zb = data[c * rows + b];
                const bool aNan = tensor_detail::isNanComplex(za);
                const bool bNan = tensor_detail::isNanComplex(zb);
                if (aNan && bNan) continue;
                if (aNan) return false;
                if (bNan) return true;
                R ka1 = R(0), ka2 = R(0), kb1 = R(0), kb2 = R(0);
                if (compareRealFirst) {
                    ka1 = za.real(); ka2 = za.imag();
                    kb1 = zb.real(); kb2 = zb.imag();
                } else {
                    ka1 = keel::abs(za); ka2 = keel::atan2(za.imag(), za.real());
                    kb1 = keel::abs(zb); kb2 = keel::atan2(zb.imag(), zb.real());
                }
                const bool desc = (descFlags[j] != 0u);
                if (ka1 != kb1) return desc ? (ka1 > kb1) : (ka1 < kb1);
                if (ka2 != kb2) return desc ? (ka2 > kb2) : (ka2 < kb2);
            }
            return false;
        },
        scratch.allocator());

    keel::copy_n(idx.data(), kk, permOut);
}

void topkrowsPermF64(const keel::f64 *data, keel::usize rows, keel::usize cols, keel::usize kk,
                     keel::ArrayRef<keel::usize> keyCols, keel::ArrayRef<keel::u8> descFlags,
                     keel::usize *permOut, keel::Allocator *scratchAlloc)
{
    keel::ArenaTemp scratch = keel::get_scratch(scratchAlloc);
    auto idx = scratch.alloc_slice<keel::usize>(rows);
    for (keel::usize i = 0u; i < rows; ++i) idx[i] = i;

    keel::stable_sort(idx.data(), rows,
        [data, rows, cols, keyCols, descFlags](keel::usize a, keel::usize b) noexcept {
            for (keel::usize j = 0u; j < keyCols.size(); ++j) {
                const keel::usize c = keyCols[j];
                if (c >= cols) continue;
                const keel::f64 va = data[c * rows + a];
                const keel::f64 vb = data[c * rows + b];
                const bool aNan = keel::is_nan(va);
                const bool bNan = keel::is_nan(vb);
                if (aNan && bNan) continue;
                if (aNan) return false;
                if (bNan) return true;
                if (va == vb) continue;
                return (descFlags[j] != 0u) ? (va > vb) : (va < vb);
            }
            return false;
        },
        scratch.allocator());

    keel::copy_n(idx.data(), kk, permOut);
}

keel::Tuple<Value, Value> topkrowsImpl(
    const Value &x, keel::usize k, keel::ArrayRef<keel::i32> colsIn,
    keel::ArrayRef<bool> descIn, keel::StringRef comparisonMethod,
    bool wantIndices, keel::Allocator *mr)
{
    if (x.dims().ndim() != 2)
        throw Error("topkrows: input must be a 2D matrix",
                    0, 0, "topkrows", "", "numkit:topkrows:notMatrix");

    const keel::usize m = keel::as<keel::usize>(x.dims().dim(0));
    const keel::usize n = keel::as<keel::usize>(x.dims().dim(1));
    const keel::usize kk = keel::min(k, m);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool isAuto = comparisonMethod.empty() || comparisonMethod.equals_ignore_ascii_case("auto");
    const bool isReal = comparisonMethod.equals_ignore_ascii_case("real");
    const bool isAbs  = comparisonMethod.equals_ignore_ascii_case("abs");
    if (!isAuto && !isReal && !isAbs)
        throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                    0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");

    keel::Array<keel::usize> cols(scratch.allocator());
    keel::Array<keel::u8> desc(scratch.allocator());
    bool anyNegCol = false;
    if (colsIn.empty()) {
        cols.reserve(n);
        for (keel::usize j = 0u; j < n; ++j) cols.push_back(j);
    } else {
        cols.reserve(colsIn.size());
        for (keel::i32 rawCol : colsIn) {
            if (rawCol == 0)
                throw Error("topkrows: column index out of range",
                            0, 0, "topkrows", "", "numkit:topkrows:badCol");
            const keel::i32 absCol = (rawCol < 0) ? -rawCol : rawCol;
            if (rawCol < 0) anyNegCol = true;
            const keel::usize col0 = keel::as<keel::usize>(absCol) - 1u;
            if (col0 >= n)
                throw Error("topkrows: column index out of range",
                            0, 0, "topkrows", "", "numkit:topkrows:badCol");
            cols.push_back(col0);
        }
    }

    if (descIn.size() == 1u) {
        desc.assign(cols.size(), descIn[0] ? keel::u8{1} : keel::u8{0});
    } else if (descIn.empty()) {
        if (anyNegCol && !colsIn.empty()) {
            desc.reserve(cols.size());
            for (keel::i32 rawCol : colsIn)
                desc.push_back(rawCol < 0 ? keel::u8{0} : keel::u8{1});
        } else {
            desc.assign(cols.size(), keel::u8{1});
        }
    } else if (descIn.size() == cols.size()) {
        desc.reserve(cols.size());
        for (bool d : descIn) desc.push_back(d ? keel::u8{1} : keel::u8{0});
    } else {
        throw Error("topkrows: direction must be a scalar or match the length of col",
                    0, 0, "topkrows", "", "numkit:topkrows:dirSize");
    }

    auto out = (n == 0u) ? Value::matrix(kk, 0u, x.type(), mr)
                         : Value::matrixUninit(kk, n, x.type(), mr);

    if (kk == 0u) {
        Value emptyIdx = wantIndices ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr) : Value();
        return keel::make_tuple(keel::move(out), keel::move(emptyIdx));
    }

    auto perm = scratch.alloc_slice<keel::usize>(kk);
    if (n == 0u) {
        for (keel::usize i = 0u; i < kk; ++i) perm[i] = i;
    } else if (x.type() == ValueType::COMPLEX_SINGLE) {
        topkrowsPermComplex(
            x.data<keel::c32>(), m, n, kk,
            keel::ArrayRef<keel::usize>(cols.data(), cols.size()),
            keel::ArrayRef<keel::u8>(desc.data(), desc.size()),
            isReal, perm.data(), scratch.allocator());
    } else if (x.isComplex() || isAbs) {
        const bool compareRealFirst = isReal || (isAuto && !x.isComplex());
        const keel::ArrayRef<keel::c64> acv = coerce::viewComplex(x, scratch);
        topkrowsPermComplex(
            acv.data(), m, n, kk,
            keel::ArrayRef<keel::usize>(cols.data(), cols.size()),
            keel::ArrayRef<keel::u8>(desc.data(), desc.size()),
            compareRealFirst, perm.data(), scratch.allocator());
    } else {
        const keel::ArrayRef<keel::f64> av = coerce::viewDouble(x, scratch);
        topkrowsPermF64(
            av.data(), m, n, kk,
            keel::ArrayRef<keel::usize>(cols.data(), cols.size()),
            keel::ArrayRef<keel::u8>(desc.data(), desc.size()),
            perm.data(), scratch.allocator());
    }

    if (n > 0u) {
        const keel::usize *idxPtr = perm.data();
        switch (x.type()) {
        case ValueType::DOUBLE:         tensor_detail::gatherRowsColMajor(x.data<keel::f64>(),  m, n, idxPtr, kk, out.dataMut<keel::f64>());  break;
        case ValueType::SINGLE:         tensor_detail::gatherRowsColMajor(x.data<keel::f32>(),  m, n, idxPtr, kk, out.dataMut<keel::f32>());  break;
        case ValueType::UINT8:          tensor_detail::gatherRowsColMajor(x.data<keel::u8>(),   m, n, idxPtr, kk, out.dataMut<keel::u8>());   break;
        case ValueType::UINT16:         tensor_detail::gatherRowsColMajor(x.data<keel::u16>(),  m, n, idxPtr, kk, out.dataMut<keel::u16>());  break;
        case ValueType::UINT32:         tensor_detail::gatherRowsColMajor(x.data<keel::u32>(),  m, n, idxPtr, kk, out.dataMut<keel::u32>());  break;
        case ValueType::UINT64:         tensor_detail::gatherRowsColMajor(x.data<keel::u64>(),  m, n, idxPtr, kk, out.dataMut<keel::u64>());  break;
        case ValueType::INT8:           tensor_detail::gatherRowsColMajor(x.data<keel::i8>(),   m, n, idxPtr, kk, out.dataMut<keel::i8>());   break;
        case ValueType::INT16:          tensor_detail::gatherRowsColMajor(x.data<keel::i16>(),  m, n, idxPtr, kk, out.dataMut<keel::i16>());  break;
        case ValueType::INT32:          tensor_detail::gatherRowsColMajor(x.data<keel::i32>(),  m, n, idxPtr, kk, out.dataMut<keel::i32>());  break;
        case ValueType::INT64:          tensor_detail::gatherRowsColMajor(x.data<keel::i64>(),  m, n, idxPtr, kk, out.dataMut<keel::i64>());  break;
        case ValueType::LOGICAL:        tensor_detail::gatherRowsColMajor(x.logicalSpan().data(), m, n, idxPtr, kk, out.logicalSpanMut().data()); break;
        case ValueType::COMPLEX:        tensor_detail::gatherRowsColMajor(x.data<keel::c64>(),  m, n, idxPtr, kk, out.dataMut<keel::c64>());  break;
        case ValueType::COMPLEX_SINGLE: tensor_detail::gatherRowsColMajor(x.data<keel::c32>(),  m, n, idxPtr, kk, out.dataMut<keel::c32>());  break;
        case ValueType::CHAR:           tensor_detail::gatherRowsColMajor(x.data<char>(),       m, n, idxPtr, kk, out.dataMut<char>());       break;
        default: {
            const keel::ArrayRef<keel::f64> av = coerce::viewDouble(x, scratch);
            tensor_detail::gatherRowsColMajor(av.data(), m, n, idxPtr, kk, out.dataMut<keel::f64>());
            break;
        }
        }
    }

    Value idxVal;
    if (wantIndices) {
        idxVal = Value::matrixUninit(kk, 1u, ValueType::DOUBLE, mr);
        keel::f64 *id = idxVal.dataMut<keel::f64>();
        for (keel::usize i = 0u; i < kk; ++i)
            id[i] = keel::as<keel::f64>(perm[i] + 1u);
    }
    return keel::make_tuple(keel::move(out), keel::move(idxVal));
}

} // namespace

keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols,
                                   keel::ArrayRef<bool> desc, keel::Allocator *mr)
{
    return topkrowsImpl(x, k, cols, desc, "auto", true, mr);
}

keel::Tuple<Value, Value> topkrows(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols,
                                   keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod,
                                   keel::Allocator *mr)
{
    return topkrowsImpl(x, k, cols, desc, comparisonMethod, true, mr);
}

Value topkrowsValues(const Value &x, keel::usize k, keel::ArrayRef<keel::i32> cols,
                     keel::ArrayRef<bool> desc, keel::StringRef comparisonMethod,
                     keel::Allocator *mr)
{
    auto [vals, unusedIdx] = topkrowsImpl(x, k, cols, desc, comparisonMethod, false, mr);
    keel::unused(unusedIdx);
    return keel::move(vals);
}

void topkrows(const Value &x, const Value &k, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 kd = k.toScalar();
    if (!keel::is_finite(kd) || kd < 0.0 || kd != keel::floor(kd))
        throw Error("topkrows: k must be a non-negative integer",
                    0, 0, "topkrows", "", "numkit:topkrows:badK");

    auto parseDirStr = [&](keel::StringRef raw) -> keel::u8 {
        const keel::String s = toLowerAsciiAlloc(raw, mr);
        if (s == "descend") return 1u;
        if (s == "ascend")  return 0u;
        throw Error("topkrows: direction must be 'ascend' or 'descend'",
                    0, 0, "topkrows", "", "numkit:topkrows:badDir");
    };

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> cols(scratch.allocator());
    keel::Array<bool> desc(scratch.allocator());
    keel::String compMethod = keel::String::from("auto", scratch.allocator());
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isText() && !opts[i].isCell()) {
        const keel::ArrayRef<keel::f64> cv = coerce::viewDouble(opts[i], scratch);
        cols.reserve(cv.size());
        for (keel::usize kk = 0u; kk < cv.size(); ++kk) {
            const keel::f64 v = cv[kk];
            if (v < 1.0 || v != keel::floor(v) || v > keel::as<keel::f64>(keel::Limits<keel::i32>::kMax))
                throw Error("topkrows: col must be a positive integer or vector of positive integers",
                            0, 0, "topkrows", "", "numkit:topkrows:badCol");
            cols.push_back(keel::as<keel::i32>(v));
        }
        ++i;
    }
    if (i < opts.size()) {
        if (opts[i].isCell()) {
            const auto &vec = cells::items(opts[i]);
            desc.reserve(vec.size());
            for (const auto &el : vec)
                desc.push_back(parseDirStr(el.toString()) != 0u);
            ++i;
        } else if (opts[i].isString() && opts[i].numel() > 1u) {
            const keel::usize nStr = opts[i].numel();
            desc.reserve(nStr);
            for (keel::usize idx = 0u; idx < nStr; ++idx)
                desc.push_back(parseDirStr(strings::elemRef(opts[i], idx)) != 0u);
            ++i;
        } else if (opts[i].isText()) {
            const keel::String s = toLowerAsciiAlloc(opts[i].toString(), mr);
            if (s == "comparisonmethod") {
                if (i + 1u >= opts.size() || !opts[i + 1u].isText())
                    throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                                0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
                compMethod = toLowerAsciiAlloc(opts[i + 1u].toString(), mr);
                if (compMethod != "auto" && compMethod != "real" && compMethod != "abs")
                    throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                                0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
                i += 2u;
            } else {
                desc.push_back(parseDirStr(s) != 0u);
                ++i;
            }
        }
    }
    while (i + 1u < opts.size() && opts[i].isText()) {
        const keel::String nm = toLowerAsciiAlloc(opts[i].toString(), mr);
        if (nm == "comparisonmethod") {
            if (!opts[i + 1u].isText())
                throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                            0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
            compMethod = toLowerAsciiAlloc(opts[i + 1u].toString(), mr);
            if (compMethod != "auto" && compMethod != "real" && compMethod != "abs")
                throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                            0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
            i += 2u;
            continue;
        }
        throw Error(keel::format("topkrows: unexpected argument '{}'", opts[i].toString()),
                    0, 0, "topkrows", "", "numkit:topkrows:badArg");
    }

    const keel::usize kReq = keel::as<keel::usize>(kd);
    if (outs.size() >= 2u) {
        auto [B, I] = topkrows(x, kReq, cols.as_ref(), desc.as_ref(), compMethod.as_ref(), mr);
        outs[0] = keel::move(B);
        outs[1] = keel::move(I);
    } else if (!outs.empty()) {
        outs[0] = topkrowsValues(x, kReq, cols.as_ref(), desc.as_ref(), compMethod.as_ref(), mr);
    }
}

} // namespace numkit
