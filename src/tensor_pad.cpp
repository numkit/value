// src/tensor_pad.cpp
//
// Pure L0 paddata, trimdata, resize, head, and tail operations over numkit::Value.

#include <numkit/value/tensor_ops.hpp>

#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {

namespace {

inline bool isVectorLike(const Value &v) noexcept
{
    const auto &d = v.dims();
    return d.ndim() <= 2 && (d.rows() <= 1u || d.cols() <= 1u || v.isScalar());
}

struct ResizeOpts {
    keel::i32 dim = 0;
    keel::String side{"trailing"};
    keel::String pattern{"constant"};
    Value fillValue;
};

ResizeOpts parseResizeOpts(keel::ArrayRef<Value> opts, bool allowFill, keel::StringRef fn)
{
    ResizeOpts out;
    if (opts.empty()) return out;
    if (!opts[0].isText()) {
        if (opts.size() > 2u)
            argcheck::checkNargin(2u + opts.size(), 3u, 4u, fn);
        out.dim = argcheck::dimArg(opts[0], fn);
        if (opts.size() >= 2u) {
            static constexpr keel::StringRef kSides[] = {"trailing", "leading", "both", "right", "left"};
            const keel::usize sideIdx = argcheck::expectedChoice(
                opts[1], {"trailing", "leading", "both", "right", "left"}, 4, "Side", fn);
            out.side.assign(kSides[sideIdx]);
        }
        return out;
    }
    if ((opts.size() % 2u) != 0u) {
        throw Error(keel::format("{}: Name-Value arguments must occur in pairs", fn),
                    0, 0, fn, "", keel::format("numkit:{}:unpairedNameValue", fn));
    }
    for (keel::usize i = 0u; i < opts.size(); i += 2u) {
        const keel::i32 namePos = keel::as<keel::i32>(i + 3u);
        const keel::i32 valPos = keel::as<keel::i32>(i + 4u);
        const keel::usize keyIdx = allowFill
            ? argcheck::expectedChoice(opts[i], {"dimension", "side", "fillvalue", "pattern"}, namePos, "Name", fn)
            : argcheck::expectedChoice(opts[i], {"dimension", "side"}, namePos, "Name", fn);
        const Value &val = opts[i + 1u];
        if (keyIdx == 0u) {
            if (val.isText()) {
                keel::discard(argcheck::expectedChoice(val, {"auto"}, valPos, "Dimension", fn));
                out.dim = 0;
            } else {
                const keel::f64 dv = argcheck::expectedReal(val, valPos, "Dimension", fn);
                out.dim = argcheck::expectedInteger(dv, valPos, "Dimension", fn);
                argcheck::expectedPositive(dv, valPos, "Dimension", fn);
            }
        } else if (keyIdx == 1u) {
            static constexpr keel::StringRef kSides[] = {"trailing", "leading", "both", "right", "left"};
            const keel::usize sideIdx = argcheck::expectedChoice(
                val, {"trailing", "leading", "both", "right", "left"}, valPos, "Side", fn);
            out.side.assign(kSides[sideIdx]);
        } else if (keyIdx == 2u) {
            out.fillValue = val;
        } else if (keyIdx == 3u) {
            static constexpr keel::StringRef kPats[] = {"constant", "edge", "circular", "flip", "reflect"};
            const keel::usize patIdx = argcheck::expectedChoice(
                val, {"constant", "edge", "circular", "flip", "reflect"}, valPos, "Pattern", fn);
            out.pattern.assign(kPats[patIdx]);
        }
    }
    return out;
}

keel::Array<keel::usize> parseTargetLengths(const Value &len, keel::StringRef fn, keel::Allocator *alloc)
{
    if (!(len.isNumeric() || len.isLogical()) || len.isComplex() || len.isEmpty()
        || !isVectorLike(len)) {
        throw Error(keel::format("{}: target size M must be a non-negative integer scalar or vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidLength", fn));
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const keel::ArrayRef<keel::f64> dv = coerce::viewDouble(len, scratch);
    keel::Array<keel::usize> lens(alloc);
    lens.reserve(dv.size());
    for (keel::f64 d : dv)
        lens.push_back(argcheck::reshapeSize(d, fn));
    return lens;
}

keel::usize samplePatternIdx(keel::i64 rel, keel::usize curLen, keel::StringRef pat) noexcept
{
    const keel::i64 len = keel::as<keel::i64>(curLen);
    if (pat == "edge")
        return keel::as<keel::usize>(keel::clamp<keel::i64>(rel, 0, len - 1));
    if (pat == "circular") {
        const keel::i64 m = rel % len;
        return keel::as<keel::usize>(m < 0 ? (m + len) : m);
    }
    if (curLen == 1u)
        return 0u;
    if (pat == "flip") {
        const keel::i64 period = 2 * len;
        keel::i64 m = rel % period;
        if (m < 0) m += period;
        return keel::as<keel::usize>(m < len ? m : (period - 1 - m));
    }
    // reflect
    const keel::i64 period = 2 * (len - 1);
    keel::i64 m = rel % period;
    if (m < 0) m += period;
    return keel::as<keel::usize>(m < len ? m : (period - m));
}

Value padTrimSingleAxis(const Value &v, keel::usize n, keel::i32 opDim,
                        keel::StringRef side, keel::StringRef pattern,
                        const Value &fillValue, bool allowPad, bool allowTrim,
                        keel::StringRef fn, keel::Allocator *mr)
{
    const ValueType vt = v.type();
    if (!v.isEmpty() && vt != ValueType::DOUBLE && vt != ValueType::SINGLE && vt != ValueType::STRING)
        throw Error(keel::format("{}: unsupported input type '{}'", fn, mtypeName(vt)),
                    0, 0, fn, "", keel::format("numkit:{}:type", fn));
    const auto &d = v.dims();
    if (d.ndim() > 2 && opDim > d.ndim())
        throw Error(keel::format("{}: only 1-D or 2-D inputs supported", fn),
                    0, 0, fn, "", keel::format("numkit:{}:rank", fn));

    const bool isRight = side.equals_ignore_ascii_case("right") || side.equals_ignore_ascii_case("trailing");
    const bool isLeft = side.equals_ignore_ascii_case("left") || side.equals_ignore_ascii_case("leading");
    const bool isBoth = side.equals_ignore_ascii_case("both");
    if (!isRight && !isLeft && !isBoth)
        throw Error(keel::format("{}: side must be 'trailing', 'leading', or 'both'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badSide", fn));

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize cur = (opDim == 1) ? R : C;
    if ((cur == n) || (cur > n && !allowTrim) || (cur < n && !allowPad))
        return v;

    const keel::usize outR = (opDim == 1) ? n : ((R == 0u && C == 0u && allowPad) ? 1u : R);
    const keel::usize outC = (opDim == 2) ? n : ((R == 0u && C == 0u && allowPad) ? 1u : C);
    const bool isPad = (cur < n);
    const keel::usize padBefore = isPad ? (isLeft ? (n - cur) : (isBoth ? (n - cur) / 2u : 0u)) : 0u;
    const keel::usize keepStart = (!isPad && cur > n) ? (isLeft ? (cur - n) : (isBoth ? (cur - n) / 2u : 0u)) : 0u;
    const keel::usize inner = (opDim == 1) ? 1u : outR;
    const keel::usize outer = (opDim == 1) ? outC : 1u;

    auto mapAxisIdx = [&](keel::usize i) -> keel::i64 {
        if (!isPad)
            return keel::as<keel::i64>(keepStart + i);
        const keel::i64 rel = keel::as<keel::i64>(i) - keel::as<keel::i64>(padBefore);
        if (rel >= 0 && keel::as<keel::usize>(rel) < cur)
            return rel;
        if (pattern == "constant" || cur == 0u)
            return -1;
        return keel::as<keel::i64>(samplePatternIdx(rel, cur, pattern));
    };

    if (vt == ValueType::STRING) {
        Value out = strings::array(outR, outC, mr);
        const bool customFill = !fillValue.isUnset();
        const keel::String customFillStr = customFill ? fillValue.toString() : keel::String();
        for (keel::usize o = 0u; o < outer; ++o) {
            for (keel::usize ax = 0u; ax < n; ++ax) {
                const keel::i64 srcAx = mapAxisIdx(ax);
                for (keel::usize in = 0u; in < inner; ++in) {
                    const keel::usize dstIdx = (o * n + ax) * inner + in;
                    if (srcAx < 0 || R == 0u || C == 0u) {
                        if (customFill) strings::elemSet(out, dstIdx, customFillStr);
                        else            strings::setMissing(out, dstIdx);
                    } else {
                        const keel::usize srcIdx = (o * cur + keel::as<keel::usize>(srcAx)) * inner + in;
                        if (strings::isMissing(v, srcIdx)) strings::setMissing(out, dstIdx);
                        else                           strings::elemSet(out, dstIdx, strings::elemRef(v, srcIdx));
                    }
                }
            }
        }
        return out;
    }

    const keel::f64 fillNum = fillValue.isUnset() ? 0.0 : argcheck::expectedReal(fillValue, 3, "FillValue", fn);
    if (vt == ValueType::SINGLE) {
        Value out = Value::matrix(outR, outC, ValueType::SINGLE, mr);
        const keel::f32 *src = (R > 0u && C > 0u) ? v.data<keel::f32>() : nullptr;
        keel::f32 *dst = out.dataMut<keel::f32>();
        for (keel::usize o = 0u; o < outer; ++o) {
            for (keel::usize ax = 0u; ax < n; ++ax) {
                const keel::i64 srcAx = mapAxisIdx(ax);
                for (keel::usize in = 0u; in < inner; ++in) {
                    const keel::usize dstIdx = (o * n + ax) * inner + in;
                    dst[dstIdx] = (srcAx < 0 || !src)
                                      ? keel::as<keel::f32>(fillNum)
                                      : src[(o * cur + keel::as<keel::usize>(srcAx)) * inner + in];
                }
            }
        }
        return out;
    }

    Value out = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
    const keel::f64 *src = (R > 0u && C > 0u) ? v.data<keel::f64>() : nullptr;
    keel::f64 *dst = out.dataMut<keel::f64>();
    for (keel::usize o = 0u; o < outer; ++o) {
        for (keel::usize ax = 0u; ax < n; ++ax) {
            const keel::i64 srcAx = mapAxisIdx(ax);
            for (keel::usize in = 0u; in < inner; ++in) {
                const keel::usize dstIdx = (o * n + ax) * inner + in;
                dst[dstIdx] = (srcAx < 0 || !src)
                                  ? fillNum
                                  : src[(o * cur + keel::as<keel::usize>(srcAx)) * inner + in];
            }
        }
    }
    return out;
}

Value padTrimValue(const Value &x, const Value &len, keel::ArrayRef<Value> opts,
                   bool allowPad, bool allowTrim, bool allowFill, keel::StringRef fn, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::Array<keel::usize> lens = parseTargetLengths(len, fn, scratch.allocator());
    const ResizeOpts r = parseResizeOpts(opts, allowFill, fn);
    if (lens.size() == 1u) {
        keel::i32 opDim = r.dim;
        if (opDim <= 0) {
            if (!isVectorLike(x)) {
                throw Error(keel::format("{}: vector input required when M is scalar and Dimension is omitted", fn),
                            0, 0, fn, "", keel::format("numkit:{}:notVector", fn));
            }
            const auto &d = x.dims();
            opDim = ((d.rows() == 1u && d.cols() >= 1u) || (d.rows() == 0u && d.cols() == 0u)) ? 2 : 1;
        }
        return coerce::narrowComplex(
            padTrimSingleAxis(x, lens[0], opDim, r.side.as_ref(), r.pattern.as_ref(),
                              r.fillValue, allowPad, allowTrim, fn, mr),
            mr);
    }
    if (r.dim > 0)
        throw Error(keel::format("{}: 'Dimension' cannot be combined with vector length M", fn),
                    0, 0, fn, "", keel::format("numkit:{}:dimWithVec", fn));
    if (lens.size() > 2u)
        throw Error(keel::format("{}: only 1-D or 2-D target sizes supported", fn),
                    0, 0, fn, "", keel::format("numkit:{}:rank", fn));
    Value cur = x;
    for (keel::usize k = 0u; k < lens.size(); ++k) {
        cur = padTrimSingleAxis(cur, lens[k], keel::as<keel::i32>(k + 1u), r.side.as_ref(),
                                r.pattern.as_ref(), r.fillValue, allowPad, allowTrim, fn, mr);
    }
    return coerce::narrowComplex(cur, mr);
}

} // namespace

Value paddata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side,
              keel::f64 fillValue, keel::Allocator *mr)
{
    const auto &d = v.dims();
    const keel::i32 opDim = (dim <= 0)
        ? (((d.rows() == 1u && d.cols() >= 1u) || (d.rows() == 0u && d.cols() == 0u)) ? 2 : 1)
        : dim;
    return padTrimSingleAxis(v, n, opDim, side, "constant", Value::scalar(fillValue, mr),
                             true, false, "paddata", mr);
}

Value paddata(const Value &v, keel::usize n, keel::Allocator *mr)
{
    if (!isVectorLike(v))
        throw Error("paddata: vector input required", 0, 0, "paddata", "", "numkit:paddata:notVector");
    return paddata(v, n, 0, "trailing", 0.0, mr);
}

Value paddata(const Value &x, keel::usize len, keel::i32 dim, keel::StringRef side, keel::Allocator *mr)
{
    return paddata(x, len, dim, side, 0.0, mr);
}

Value trimdata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::Allocator *mr)
{
    const auto &d = v.dims();
    const keel::i32 opDim = (dim <= 0) ? ((d.rows() == 1u && d.cols() >= 1u) ? 2 : 1) : dim;
    return padTrimSingleAxis(v, n, opDim, side, "constant", Value(), false, true, "trimdata", mr);
}

Value trimdata(const Value &v, keel::usize n, keel::Allocator *mr)
{
    if (!isVectorLike(v))
        throw Error("trimdata: vector input required", 0, 0, "trimdata", "", "numkit:trimdata:notVector");
    return trimdata(v, n, 0, "trailing", mr);
}

Value resize(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side,
             keel::f64 fillValue, keel::Allocator *mr)
{
    const auto &d = v.dims();
    const keel::i32 opDim = (dim <= 0)
        ? (((d.rows() == 1u && d.cols() >= 1u) || (d.rows() == 0u && d.cols() == 0u)) ? 2 : 1)
        : dim;
    return padTrimSingleAxis(v, n, opDim, side, "constant", Value::scalar(fillValue, mr),
                             true, true, "resize", mr);
}

Value resize(const Value &v, keel::usize n, keel::Allocator *mr)
{
    if (!isVectorLike(v))
        throw Error("resize: vector input required", 0, 0, "resize", "", "numkit:resize:notVector");
    return resize(v, n, 0, "trailing", 0.0, mr);
}

Value paddata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return padTrimValue(x, len, opts, true, false, true, "paddata", mr);
}

Value trimdata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return padTrimValue(x, len, opts, false, true, false, "trimdata", mr);
}

Value resize(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return padTrimValue(x, len, opts, true, true, true, "resize", mr);
}

Value head(const Value &x, keel::usize k, keel::Allocator *mr)
{
    if (x.isEmpty()) return x;
    const auto &d = x.dims();
    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize r = keel::min(k, R);
    if (r == R) return x;
    const keel::usize totalElems = x.numel();
    const keel::usize elemSize = totalElems > 0u ? (x.rawBytes() / totalElems) : sizeof(keel::f64);
    auto out = Value::matrix(r, C, x.type(), mr);
    if (elemSize > 0u && x.rawData() != nullptr) {
        for (keel::usize c = 0u; c < C; ++c) {
            const keel::u8 *srcCol = static_cast<const keel::u8 *>(x.rawData()) + c * R * elemSize;
            keel::u8 *dstCol = static_cast<keel::u8 *>(out.rawDataMut()) + c * r * elemSize;
            keel::mem_copy(dstCol, srcCol, r * elemSize);
        }
    }
    return out;
}

Value head(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::usize kVal = k.isUnset() ? 8u : argcheck::reshapeSize(argcheck::reshapeSizeArg(k, "head"), "head");
    return head(x, kVal, mr);
}

Value tail(const Value &x, keel::usize k, keel::Allocator *mr)
{
    if (x.isEmpty()) return x;
    const auto &d = x.dims();
    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize r = keel::min(k, R);
    if (r == R) return x;
    const keel::usize startRow = R - r;
    const keel::usize totalElems = x.numel();
    const keel::usize elemSize = totalElems > 0u ? (x.rawBytes() / totalElems) : sizeof(keel::f64);
    auto out = Value::matrix(r, C, x.type(), mr);
    if (elemSize > 0u && x.rawData() != nullptr) {
        for (keel::usize c = 0u; c < C; ++c) {
            const keel::u8 *srcCol = static_cast<const keel::u8 *>(x.rawData()) + (c * R + startRow) * elemSize;
            keel::u8 *dstCol = static_cast<keel::u8 *>(out.rawDataMut()) + c * r * elemSize;
            keel::mem_copy(dstCol, srcCol, r * elemSize);
        }
    }
    return out;
}

Value tail(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::usize kVal = k.isUnset() ? 8u : argcheck::reshapeSize(argcheck::reshapeSizeArg(k, "tail"), "tail");
    return tail(x, kVal, mr);
}

} // namespace numkit
