// src/value_tensor_pad.cpp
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
    keel::f64 fillValue = 0.0;
};

ResizeOpts parseResizeOpts(keel::ArrayRef<Value> opts, bool allowFill, const char *fn)
{
    ResizeOpts out;
    if (opts.empty()) return out;
    if (!opts[0].isText()) {
        if (opts.size() > 2u)
            argcheck::checkNargin(2u + opts.size(), 3u, 4u, fn);
        out.dim = argcheck::dimArg(opts[0], fn);
        if (opts.size() >= 2u) {
            static const char *const kSides[] = {"trailing", "leading", "both", "right", "left"};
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
            ? argcheck::expectedChoice(opts[i], {"dimension", "side", "fillvalue"}, namePos, "Name", fn)
            : argcheck::expectedChoice(opts[i], {"dimension", "side"}, namePos, "Name", fn);
        const Value &val = opts[i + 1u];
        if (keyIdx == 0u) {
            if (val.isText()) {
                argcheck::expectedChoice(val, {"auto"}, valPos, "Dimension", fn);
                out.dim = 0;
            } else {
                const keel::f64 dv = argcheck::expectedReal(val, valPos, "Dimension", fn);
                out.dim = argcheck::expectedInteger(dv, valPos, "Dimension", fn);
                argcheck::expectedPositive(dv, valPos, "Dimension", fn);
            }
        } else if (keyIdx == 1u) {
            static const char *const kSides[] = {"trailing", "leading", "both", "right", "left"};
            const keel::usize sideIdx = argcheck::expectedChoice(
                val, {"trailing", "leading", "both", "right", "left"}, valPos, "Side", fn);
            out.side.assign(kSides[sideIdx]);
        } else if (keyIdx == 2u) {
            out.fillValue = argcheck::expectedReal(val, valPos, "FillValue", fn);
        }
    }
    return out;
}

} // namespace

Value paddata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side,
              keel::f64 fillValue, keel::Allocator *mr)
{
    if (!v.isEmpty() && v.type() != ValueType::DOUBLE)
        throw Error("paddata: only DOUBLE inputs supported",
                    0, 0, "paddata", "", "numkit:paddata:type");
    const auto &d = v.dims();
    if (d.ndim() > 2)
        throw Error("paddata: only 1-D or 2-D inputs supported",
                    0, 0, "paddata", "", "numkit:paddata:rank");

    const bool isRight = side.equals_ignore_ascii_case("right") || side.equals_ignore_ascii_case("trailing");
    const bool isLeft = side.equals_ignore_ascii_case("left") || side.equals_ignore_ascii_case("leading");
    const bool isBoth = side.equals_ignore_ascii_case("both");
    if (!isRight && !isLeft && !isBoth)
        throw Error("paddata: side must be 'trailing', 'leading', or 'both'",
                    0, 0, "paddata", "", "numkit:paddata:badSide");

    keel::i32 opDim = dim;
    if (opDim <= 0) {
        if (d.rows() == 1u && d.cols() >= 1u) opDim = 2;
        else if (d.rows() == 0u && d.cols() == 0u) opDim = 2;
        else opDim = 1;
    }

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize cur = (opDim == 1) ? R : C;
    if (cur >= n) return v;

    const keel::usize padTotal = n - cur;
    keel::usize padBefore = 0u;
    if (isLeft) padBefore = padTotal;
    else if (isBoth) padBefore = padTotal / 2u;

    if (opDim == 1) {
        const keel::usize outC = (R == 0u && C == 0u) ? 1u : C;
        auto out = Value::matrix(n, outC, ValueType::DOUBLE, mr);
        keel::f64 *dst = out.doubleDataMut();
        for (keel::usize i = 0u; i < n * outC; ++i) dst[i] = fillValue;
        if (R > 0u && C > 0u) {
            const keel::f64 *src = v.doubleData();
            for (keel::usize c = 0u; c < C; ++c)
                keel::copy_n(src + c * R, R, dst + c * n + padBefore);
        }
        return out;
    }
    const keel::usize outR = (R == 0u && C == 0u) ? 1u : R;
    auto out = Value::matrix(outR, n, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0u; i < outR * n; ++i) dst[i] = fillValue;
    if (R > 0u && C > 0u) {
        const keel::f64 *src = v.doubleData();
        keel::copy_n(src, R * C, dst + padBefore * outR);
    }
    return out;
}

Value paddata(const Value &v, keel::usize n, keel::Allocator *mr)
{
    if (!isVectorLike(v))
        throw Error("paddata: vector input required",
                    0, 0, "paddata", "", "numkit:paddata:notVector");
    return paddata(v, n, 0, "trailing", 0.0, mr);
}

Value paddata(const Value &x, keel::usize len, keel::i32 dim, keel::StringRef side, keel::Allocator *mr)
{
    return paddata(x, len, dim, side, 0.0, mr);
}

Value trimdata(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side, keel::Allocator *mr)
{
    if (!v.isEmpty() && v.type() != ValueType::DOUBLE)
        throw Error("trimdata: only DOUBLE inputs supported",
                    0, 0, "trimdata", "", "numkit:trimdata:type");
    const auto &d = v.dims();
    if (d.ndim() > 2)
        throw Error("trimdata: only 1-D or 2-D inputs supported",
                    0, 0, "trimdata", "", "numkit:trimdata:rank");

    const bool isRight = side.equals_ignore_ascii_case("right") || side.equals_ignore_ascii_case("trailing");
    const bool isLeft = side.equals_ignore_ascii_case("left") || side.equals_ignore_ascii_case("leading");
    const bool isBoth = side.equals_ignore_ascii_case("both");
    if (!isRight && !isLeft && !isBoth)
        throw Error("trimdata: side must be 'trailing', 'leading', or 'both'",
                    0, 0, "trimdata", "", "numkit:trimdata:badSide");

    keel::i32 opDim = dim;
    if (opDim <= 0) {
        if (d.rows() == 1u && d.cols() >= 1u) opDim = 2;
        else opDim = 1;
    }

    const keel::usize R = d.rows(), C = d.cols();
    const keel::usize cur = (opDim == 1) ? R : C;
    if (cur <= n) return v;

    const keel::usize trimTotal = cur - n;
    keel::usize keepStart = 0u;
    if (isLeft) keepStart = trimTotal;
    else if (isBoth) keepStart = trimTotal / 2u;

    if (opDim == 1) {
        auto out = Value::matrix(n, C, ValueType::DOUBLE, mr);
        if (n > 0u && C > 0u) {
            const keel::f64 *src = v.doubleData();
            keel::f64 *dst = out.doubleDataMut();
            for (keel::usize c = 0u; c < C; ++c)
                keel::copy_n(src + c * R + keepStart, n, dst + c * n);
        }
        return out;
    }
    auto out = Value::matrix(R, n, ValueType::DOUBLE, mr);
    if (R > 0u && n > 0u) {
        const keel::f64 *src = v.doubleData();
        keel::f64 *dst = out.doubleDataMut();
        keel::copy_n(src + keepStart * R, R * n, dst);
    }
    return out;
}

Value trimdata(const Value &v, keel::usize n, keel::Allocator *mr)
{
    if (!isVectorLike(v))
        throw Error("trimdata: vector input required",
                    0, 0, "trimdata", "", "numkit:trimdata:notVector");
    return trimdata(v, n, 0, "trailing", mr);
}

Value resize(const Value &v, keel::usize n, keel::i32 dim, keel::StringRef side,
             keel::f64 fillValue, keel::Allocator *mr)
{
    const auto &d = v.dims();
    keel::i32 opDim = dim;
    if (opDim <= 0) {
        if (d.rows() == 1u && d.cols() >= 1u) opDim = 2;
        else if (d.rows() == 0u && d.cols() == 0u) opDim = 2;
        else opDim = 1;
    }
    const keel::usize cur = (opDim == 1) ? d.rows() : d.cols();
    return (cur < n) ? paddata(v, n, dim, side, fillValue, mr)
                     : trimdata(v, n, dim, side, mr);
}

Value resize(const Value &v, keel::usize n, keel::Allocator *mr)
{
    return (v.numel() < n) ? paddata(v, n, mr) : trimdata(v, n, mr);
}

Value paddata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::usize n = argcheck::arrayDim(len, "paddata");
    if (opts.empty())
        return narrowComplex(paddata(x, n, mr), mr);
    const auto r = parseResizeOpts(opts, true, "paddata");
    return narrowComplex(paddata(x, n, r.dim, r.side, r.fillValue, mr), mr);
}

Value trimdata(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::usize n = argcheck::arrayDim(len, "trimdata");
    if (opts.empty())
        return narrowComplex(trimdata(x, n, mr), mr);
    const auto r = parseResizeOpts(opts, false, "trimdata");
    return narrowComplex(trimdata(x, n, r.dim, r.side, mr), mr);
}

Value resize(const Value &x, const Value &len, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::usize n = argcheck::arrayDim(len, "resize");
    if (opts.empty())
        return narrowComplex(resize(x, n, mr), mr);
    const auto r = parseResizeOpts(opts, true, "resize");
    return narrowComplex(resize(x, n, r.dim, r.side, r.fillValue, mr), mr);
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
            const char *srcCol = static_cast<const char *>(x.rawData()) + c * R * elemSize;
            char *dstCol = static_cast<char *>(out.rawDataMut()) + c * r * elemSize;
            keel::mem_copy(dstCol, srcCol, r * elemSize);
        }
    }
    return out;
}

Value head(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::usize kVal = k.isUnset() ? 8u : argcheck::arrayDim(k, "head");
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
            const char *srcCol = static_cast<const char *>(x.rawData()) + (c * R + startRow) * elemSize;
            char *dstCol = static_cast<char *>(out.rawDataMut()) + c * r * elemSize;
            keel::mem_copy(dstCol, srcCol, r * elemSize);
        }
    }
    return out;
}

Value tail(const Value &x, const Value &k, keel::Allocator *mr)
{
    const keel::usize kVal = k.isUnset() ? 8u : argcheck::arrayDim(k, "tail");
    return tail(x, kVal, mr);
}

} // namespace numkit
