// src/value_tensor_issorted.cpp
//
// Pure L0 issorted and issortedrows over numkit::Value.

#include <numkit/value/tensor_ops.hpp>
#include "value_tensor_internal.hpp"

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit {
namespace {

using SortCmp = tensor_detail::SortCmp;

enum class SortMode : keel::u8 {
    Ascend, Descend, Monotonic, StrictAscend, StrictDescend, StrictMonotonic
};

bool readSortMode(const Value &m, SortMode &out)
{
    out = SortMode::Ascend;
    if (m.isEmpty()) return true;
    if (!m.isText() || (m.isString() && !m.isScalar())) return false;
    const keel::String s = tensor_detail::toAsciiLowerStr(m.toString());
    if (s == "ascend")          { out = SortMode::Ascend;          return true; }
    if (s == "descend")         { out = SortMode::Descend;         return true; }
    if (s == "monotonic")       { out = SortMode::Monotonic;       return true; }
    if (s == "strictascend")    { out = SortMode::StrictAscend;    return true; }
    if (s == "strictdescend")   { out = SortMode::StrictDescend;   return true; }
    if (s == "strictmonotonic") { out = SortMode::StrictMonotonic; return true; }
    return false;
}

bool runSortedRealStrided(const keel::f64 *p, keel::usize base, keel::usize stride, keel::usize n,
                          SortMode mode, NanPlace nanPlace, SortCmp cmpMethod) noexcept
{
    if (n < 2u) return true;
    auto elemAt = [p, base, stride](keel::usize k) noexcept { return p[base + k * stride]; };
    auto cmpPair = [cmpMethod](keel::f64 a, keel::f64 b, bool desc) noexcept -> keel::i32 {
        if (cmpMethod == SortCmp::Abs) {
            if (tensor_detail::realAbsLess(a, b)) return desc ? 1 : -1;
            if (tensor_detail::realAbsLess(b, a)) return desc ? -1 : 1;
            return 0;
        }
        if (a < b) return desc ? 1 : -1;
        if (a > b) return desc ? -1 : 1;
        return 0;
    };
    auto checkDir = [&](bool desc, bool strict) noexcept -> bool {
        const bool nanFirst = (nanPlace == NanPlace::Auto) ? desc : (nanPlace == NanPlace::First);
        keel::usize lo = 0u, hi = n;
        if (nanFirst) {
            while (lo < n && keel::is_nan(elemAt(lo))) ++lo;
            for (keel::usize i = lo; i < n; ++i)
                if (keel::is_nan(elemAt(i))) return false;
            if (strict && lo > 1u) return false;
        } else {
            while (hi > 0u && keel::is_nan(elemAt(hi - 1u))) --hi;
            for (keel::usize i = 0u; i < hi; ++i)
                if (keel::is_nan(elemAt(i))) return false;
            if (strict && (n - hi) > 1u) return false;
        }
        for (keel::usize i = lo + 1u; i < hi; ++i) {
            const keel::i32 c = cmpPair(elemAt(i - 1u), elemAt(i), desc);
            if (strict ? (c >= 0) : (c > 0)) return false;
        }
        return true;
    };
    switch (mode) {
    case SortMode::Ascend:          return checkDir(false, false);
    case SortMode::StrictAscend:    return checkDir(false, true);
    case SortMode::Descend:         return checkDir(true, false);
    case SortMode::StrictDescend:   return checkDir(true, true);
    case SortMode::Monotonic:       return checkDir(false, false) || checkDir(true, false);
    case SortMode::StrictMonotonic: return checkDir(false, true) || checkDir(true, true);
    }
    return true;
}

template <typename C>
bool runSortedComplexStrided(const C *p, keel::usize base, keel::usize stride, keel::usize n,
                             SortMode mode, NanPlace nanPlace, SortCmp cmpMethod) noexcept
{
    if (n < 2u) return true;
    auto elemAt = [p, base, stride](keel::usize k) noexcept { return p[base + k * stride]; };
    const bool useReal = (cmpMethod == SortCmp::Real);
    auto cmpPair = [useReal](const C &a, const C &b, bool desc) noexcept -> keel::i32 {
        const bool ab = useReal ? tensor_detail::complexRealLess(a, b)
                                : tensor_detail::complexMagAngleLess(a, b);
        const bool ba = useReal ? tensor_detail::complexRealLess(b, a)
                                : tensor_detail::complexMagAngleLess(b, a);
        if (ab) return desc ? 1 : -1;
        if (ba) return desc ? -1 : 1;
        return 0;
    };
    auto checkDir = [&](bool desc, bool strict) noexcept -> bool {
        const bool nanFirst = (nanPlace == NanPlace::Auto) ? desc : (nanPlace == NanPlace::First);
        keel::usize lo = 0u, hi = n;
        if (nanFirst) {
            while (lo < n && tensor_detail::isNanComplex(elemAt(lo))) ++lo;
            for (keel::usize i = lo; i < n; ++i)
                if (tensor_detail::isNanComplex(elemAt(i))) return false;
            if (strict && lo > 1u) return false;
        } else {
            while (hi > 0u && tensor_detail::isNanComplex(elemAt(hi - 1u))) --hi;
            for (keel::usize i = 0u; i < hi; ++i)
                if (tensor_detail::isNanComplex(elemAt(i))) return false;
            if (strict && (n - hi) > 1u) return false;
        }
        for (keel::usize i = lo + 1u; i < hi; ++i) {
            const keel::i32 c = cmpPair(elemAt(i - 1u), elemAt(i), desc);
            if (strict ? (c >= 0) : (c > 0)) return false;
        }
        return true;
    };
    switch (mode) {
    case SortMode::Ascend:          return checkDir(false, false);
    case SortMode::StrictAscend:    return checkDir(false, true);
    case SortMode::Descend:         return checkDir(true, false);
    case SortMode::StrictDescend:   return checkDir(true, true);
    case SortMode::Monotonic:       return checkDir(false, false) || checkDir(true, false);
    case SortMode::StrictMonotonic: return checkDir(false, true) || checkDir(true, true);
    }
    return true;
}

} // namespace

Value issorted(const Value &x, const Value &mode, keel::Allocator *mr)
{
    if (mode.isUnset())
        return issorted(x, keel::ArrayRef<Value>{}, mr);
    const Value arr[1] = {mode};
    return issorted(x, keel::ArrayRef<Value>(arr, 1u), mr);
}

Value issorted(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::i32 dim = -1;
    bool hasDim = false;
    SortMode m = SortMode::Ascend;
    NanPlace nanPlace = NanPlace::Auto;
    SortCmp cmpMethod = SortCmp::Auto;

    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isText()) {
        if (!opts[i].isEmpty()) {
            dim = argcheck::dimArg(opts[i], "issorted");
            hasDim = true;
        }
        ++i;
    }
    if (i < opts.size() && opts[i].isText()) {
        if (opts[i].isString() && !opts[i].isScalar())
            throw Error("issorted: unrecognized sort mode", 0, 0, "issorted", "", "numkit:issorted:badMode");
        const keel::String s = tensor_detail::toAsciiLowerStr(opts[i].toString());
        if (s == "rows") {
            if (hasDim)
                throw Error("issorted: 'rows' option cannot be combined with dim argument",
                            0, 0, "issorted", "", "numkit:issorted:rowsWithDim");
            return issortedrows(x, keel::ArrayRef<Value>(opts.data() + i + 1u, opts.size() - (i + 1u)), mr);
        }
        if (s != "missingplacement" && s != "comparisonmethod") {
            if (!readSortMode(opts[i], m))
                throw Error("issorted: unrecognized sort mode", 0, 0, "issorted", "", "numkit:issorted:badMode");
            ++i;
        }
    }
    while (i < opts.size()) {
        if (!opts[i].isText() || (opts[i].isString() && !opts[i].isScalar()))
            throw Error("issorted: invalid argument", 0, 0, "issorted", "", "numkit:issorted:badArg");
        const keel::String k = tensor_detail::toAsciiLowerStr(opts[i].toString());
        if (i + 1u >= opts.size())
            throw Error(keel::format("issorted: missing value for parameter '{}'", opts[i].toString()),
                        0, 0, "issorted", "", "numkit:issorted:unmatchedPVPair");
        if (k == "missingplacement") {
            nanPlace = tensor_detail::parseNanPlacementVal(opts[i + 1u], "issorted");
        } else if (k == "comparisonmethod") {
            cmpMethod = tensor_detail::parseCmpMethodVal(opts[i + 1u], "issorted");
        } else {
            throw Error("issorted: unrecognized sort mode", 0, 0, "issorted", "", "numkit:issorted:badMode");
        }
        i = i + 2u;
    }

    if (x.isEmpty() || x.isScalar())
        return Value::logicalScalar(true, mr);

    const auto &d = x.dims();
    const keel::i32 sortDim = hasDim ? dim : ((d.rows() > 1u) ? 1 : (d.cols() > 1u) ? 2 : 3);
    const auto ext = (sortDim <= d.ndim())
        ? tensor_detail::bnoExtentForDim(d, sortDim)
        : tensor_detail::BnoExtent{x.numel(), 1u, 1u};
    if (ext.N < 2u) return Value::logicalScalar(true, mr);

    if (x.isComplex()) {
        if (x.type() == ValueType::COMPLEX_SINGLE) {
            const keel::c32 *cp = x.data<keel::c32>();
            for (keel::usize o = 0u; o < ext.O; ++o) {
                for (keel::usize b = 0u; b < ext.B; ++b) {
                    if (!runSortedComplexStrided(cp, o * ext.N * ext.B + b, ext.B, ext.N,
                                                 m, nanPlace, cmpMethod))
                        return Value::logicalScalar(false, mr);
                }
            }
        } else {
            const keel::c64 *cp = x.data<keel::c64>();
            for (keel::usize o = 0u; o < ext.O; ++o) {
                for (keel::usize b = 0u; b < ext.B; ++b) {
                    if (!runSortedComplexStrided(cp, o * ext.N * ext.B + b, ext.B, ext.N,
                                                 m, nanPlace, cmpMethod))
                        return Value::logicalScalar(false, mr);
                }
            }
        }
        return Value::logicalScalar(true, mr);
    }

    if (x.isString() || x.isCell()) {
        const bool isStr = x.isString();
        auto checkTextDir = [&](bool desc, bool strict) -> bool {
            const bool nanFirst = (nanPlace == NanPlace::Auto) ? desc : (nanPlace == NanPlace::First);
            for (keel::usize o = 0u; o < ext.O; ++o) {
                for (keel::usize b = 0u; b < ext.B; ++b) {
                    const keel::usize base = o * ext.N * ext.B + b;
                    keel::usize lo = 0u, hi = ext.N;
                    if (isStr) {
                        if (nanFirst) {
                            while (lo < ext.N && strings::isMissing(x, base + lo * ext.B)) ++lo;
                            for (keel::usize k = lo; k < ext.N; ++k)
                                if (strings::isMissing(x, base + k * ext.B)) return false;
                            if (strict && lo > 1u) return false;
                        } else {
                            while (hi > 0u && strings::isMissing(x, base + (hi - 1u) * ext.B)) --hi;
                            for (keel::usize k = 0u; k < hi; ++k)
                                if (strings::isMissing(x, base + k * ext.B)) return false;
                            if (strict && (ext.N - hi) > 1u) return false;
                        }
                    }
                    for (keel::usize k = lo + 1u; k < hi; ++k) {
                        const keel::StringRef aRef = isStr
                            ? strings::elemRef(x, base + (k - 1u) * ext.B)
                            : cells::at(x, base + (k - 1u) * ext.B).asStringRef();
                        const keel::StringRef bRef = isStr
                            ? strings::elemRef(x, base + k * ext.B)
                            : cells::at(x, base + k * ext.B).asStringRef();
                        const keel::i32 c = tensor_detail::compareLexText(aRef, bRef);
                        const bool bad = desc ? (strict ? (c <= 0) : (c < 0))
                                              : (strict ? (c >= 0) : (c > 0));
                        if (bad) return false;
                    }
                }
            }
            return true;
        };
        bool ok = true;
        switch (m) {
        case SortMode::Ascend:          ok = checkTextDir(false, false); break;
        case SortMode::StrictAscend:    ok = checkTextDir(false, true);  break;
        case SortMode::Descend:         ok = checkTextDir(true, false);  break;
        case SortMode::StrictDescend:   ok = checkTextDir(true, true);   break;
        case SortMode::Monotonic:       ok = checkTextDir(false, false) || checkTextDir(true, false); break;
        case SortMode::StrictMonotonic: ok = checkTextDir(false, true)  || checkTextDir(true, true);  break;
        }
        return Value::logicalScalar(ok, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> dv = coerce::viewDouble(x, scratch);
    const keel::f64 *p = dv.data();
    for (keel::usize o = 0u; o < ext.O; ++o) {
        for (keel::usize b = 0u; b < ext.B; ++b) {
            if (!runSortedRealStrided(p, o * ext.N * ext.B + b, ext.B, ext.N, m, nanPlace, cmpMethod))
                return Value::logicalScalar(false, mr);
        }
    }
    return Value::logicalScalar(true, mr);
}

Value issortedrows(const Value &x, keel::Allocator *mr)
{
    return issortedrows(x, keel::ArrayRef<Value>{}, mr);
}

Value issortedrows(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw Error("issortedrows: input must be 2-D", 0, 0, "issortedrows", "", "numkit:issortedrows:bad2D");
    const keel::usize R = d.rows(), C = d.cols();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> keys(scratch.allocator());
    keel::Array<SortMode> colModes(scratch.allocator());
    NanPlace nanPlace = NanPlace::Auto;
    SortCmp cmpMethod = SortCmp::Auto;

    auto parseCheckMode = [](keel::StringRef sv) -> SortMode {
        const keel::String s = tensor_detail::toAsciiLowerStr(sv);
        if (s == "ascend")          return SortMode::Ascend;
        if (s == "descend")         return SortMode::Descend;
        if (s == "strictascend")    return SortMode::StrictAscend;
        if (s == "strictdescend")   return SortMode::StrictDescend;
        if (s == "monotonic")       return SortMode::Monotonic;
        if (s == "strictmonotonic") return SortMode::StrictMonotonic;
        throw Error("issortedrows: unrecognized sort direction",
                    0, 0, "issortedrows", "", "numkit:issortedrows:badDirection");
    };

    keel::usize i = 0u;
    bool explicitCols = false;
    if (i < opts.size() && !opts[i].isText() && !opts[i].isCell()) {
        if (!opts[i].isEmpty()) {
            const auto cv = coerce::viewDouble(opts[i], scratch);
            keys.reserve(cv.size());
            for (keel::f64 v : cv) {
                if (v == 0.0 || v != keel::floor(v))
                    throw Error("issortedrows: column index out of range",
                                0, 0, "issortedrows", "", "numkit:issortedrows:badCol");
                keys.push_back(keel::as<keel::i32>(v));
            }
            explicitCols = true;
        }
        ++i;
    }
    if (!explicitCols) {
        keys.reserve(C);
        for (keel::usize c = 0u; c < C; ++c)
            keys.push_back(keel::as<keel::i32>(c + 1u));
    }

    if (i < opts.size() && ((opts[i].isText() && !tensor_detail::isSortNvKey(opts[i])) || opts[i].isCell())) {
        if (opts[i].type() == ValueType::CELL) {
            for (const auto &el : cells::items(opts[i]))
                colModes.push_back(parseCheckMode(el.toString()));
        } else if (opts[i].type() == ValueType::STRING && opts[i].numel() > 1u) {
            for (keel::usize k = 0u; k < opts[i].numel(); ++k)
                colModes.push_back(parseCheckMode(strings::elemRef(opts[i], k)));
        } else {
            colModes.push_back(parseCheckMode(opts[i].toString()));
        }
        ++i;
    }

    while (i < opts.size()) {
        if (!opts[i].isText() || (opts[i].isString() && !opts[i].isScalar()))
            throw Error("issortedrows: invalid argument", 0, 0, "issortedrows", "", "numkit:issortedrows:badArg");
        const keel::String nm = tensor_detail::toAsciiLowerStr(opts[i].toString());
        if (i + 1u >= opts.size())
            throw Error(keel::format("issortedrows: missing value for parameter '{}'", opts[i].toString()),
                        0, 0, "issortedrows", "", "numkit:issortedrows:unmatchedPVPair");
        if (nm == "missingplacement") {
            nanPlace = tensor_detail::parseNanPlacementVal(opts[i + 1u], "issortedrows");
        } else if (nm == "comparisonmethod") {
            cmpMethod = tensor_detail::parseCmpMethodVal(opts[i + 1u], "issortedrows");
        } else {
            throw Error("issortedrows: unknown option", 0, 0, "issortedrows", "", "numkit:issortedrows:badOption");
        }
        i = i + 2u;
    }

    for (keel::usize ki = 0u; ki < keys.size(); ++ki) {
        const keel::i32 rawCol = keys[ki];
        const keel::usize c = keel::as<keel::usize>(rawCol < 0 ? -rawCol : rawCol) - 1u;
        if (rawCol == 0 || c >= C)
            throw Error("issortedrows: column index out of range",
                        0, 0, "issortedrows", "", "numkit:issortedrows:badCol");
    }
    if (colModes.size() > 1u && colModes.size() != keys.size())
        throw Error("issortedrows: number of directions must match columns",
                    0, 0, "issortedrows", "", "numkit:issortedrows:dirCount");

    if (R < 2u || x.isEmpty() || x.isScalar())
        return Value::logicalScalar(true, mr);

    const bool isMonotonicAll = (colModes.size() == 1u &&
        (colModes[0] == SortMode::Monotonic || colModes[0] == SortMode::StrictMonotonic));
    const bool monotonicStrict = (colModes.size() == 1u && colModes[0] == SortMode::StrictMonotonic);

    auto checkWithColDirs = [&](auto getDirForKey) -> bool {
        const keel::f64 *dp = x.isComplex() || x.isString() || x.isCell()
            ? nullptr
            : coerce::viewDouble(x, scratch).data();
        const bool isStr = (x.type() == ValueType::STRING);
        const bool isCell = (x.type() == ValueType::CELL);
        const bool isCplx = x.isComplex();
        const bool isCplx32 = (x.type() == ValueType::COMPLEX_SINGLE);
        const keel::c64 *cp64 = (isCplx && !isCplx32) ? x.data<keel::c64>() : nullptr;
        const keel::c32 *cp32 = isCplx32 ? x.data<keel::c32>() : nullptr;

        for (keel::usize row = 1u; row < R; ++row) {
            bool decided = false;
            bool lastStrict = false;
            for (keel::usize ki = 0u; ki < keys.size(); ++ki) {
                const keel::i32 rawCol = keys[ki];
                const keel::usize c = keel::as<keel::usize>(rawCol < 0 ? -rawCol : rawCol) - 1u;
                bool desc = (rawCol < 0);
                bool strict = false;
                getDirForKey(ki, rawCol, desc, strict);
                lastStrict = strict;
                const bool nanFirst = (nanPlace == NanPlace::Auto) ? desc : (nanPlace == NanPlace::First);

                keel::i32 cmp = 0;
                if (isStr || isCell) {
                    if (isStr) {
                        const bool an = strings::isMissing(x, c * R + row - 1u);
                        const bool bn = strings::isMissing(x, c * R + row);
                        if (an || bn) {
                            if (an && bn) { cmp = 0; }
                            else { cmp = (nanFirst ? an : bn) ? -1 : 1; }
                        } else {
                            const keel::i32 lc = tensor_detail::compareLexText(
                                strings::elemRef(x, c * R + row - 1u), strings::elemRef(x, c * R + row));
                            cmp = desc ? -lc : lc;
                        }
                    } else {
                        const keel::i32 lc = tensor_detail::compareLexText(
                            cells::at(x, c * R + row - 1u).asStringRef(), cells::at(x, c * R + row).asStringRef());
                        cmp = desc ? -lc : lc;
                    }
                } else if (isCplx) {
                    const keel::c64 va = isCplx32
                        ? keel::c64(cp32[c * R + row - 1u].real(), cp32[c * R + row - 1u].imag())
                        : cp64[c * R + row - 1u];
                    const keel::c64 vb = isCplx32
                        ? keel::c64(cp32[c * R + row].real(), cp32[c * R + row].imag())
                        : cp64[c * R + row];
                    const bool an = tensor_detail::isNanComplex(va);
                    const bool bn = tensor_detail::isNanComplex(vb);
                    if (an || bn) {
                        if (an && bn) cmp = 0;
                        else cmp = (nanFirst ? an : bn) ? -1 : 1;
                    } else {
                        const bool useReal = (cmpMethod == SortCmp::Real);
                        const bool lt = useReal ? tensor_detail::complexRealLess(va, vb)
                                                : tensor_detail::complexMagAngleLess(va, vb);
                        const bool gt = useReal ? tensor_detail::complexRealLess(vb, va)
                                                : tensor_detail::complexMagAngleLess(vb, va);
                        if (lt) cmp = desc ? 1 : -1;
                        else if (gt) cmp = desc ? -1 : 1;
                    }
                } else {
                    const keel::f64 a = dp[c * R + row - 1u];
                    const keel::f64 b = dp[c * R + row];
                    const bool an = keel::is_nan(a), bn = keel::is_nan(b);
                    if (an || bn) {
                        if (an && bn) {
                            if (nanPlace == NanPlace::Auto) return false;
                            cmp = 0;
                        } else {
                            cmp = (nanFirst ? an : bn) ? -1 : 1;
                        }
                    } else if (cmpMethod == SortCmp::Abs) {
                        if (tensor_detail::realAbsLess(a, b)) cmp = desc ? 1 : -1;
                        else if (tensor_detail::realAbsLess(b, a)) cmp = desc ? -1 : 1;
                    } else {
                        if (a < b) cmp = desc ? 1 : -1;
                        else if (a > b) cmp = desc ? -1 : 1;
                    }
                }

                if (cmp > 0) return false;
                if (cmp < 0) { decided = true; break; }
            }
            if (!decided && lastStrict) return false;
        }
        return true;
    };

    if (isMonotonicAll) {
        const bool okAsc = checkWithColDirs([&](keel::usize, keel::i32, bool &desc, bool &strict) {
            desc = false;
            strict = monotonicStrict;
        });
        if (okAsc) return Value::logicalScalar(true, mr);
        const bool okDesc = checkWithColDirs([&](keel::usize, keel::i32, bool &desc, bool &strict) {
            desc = true;
            strict = monotonicStrict;
        });
        return Value::logicalScalar(okDesc, mr);
    }

    const bool ok = checkWithColDirs([&](keel::usize ki, keel::i32 rawCol, bool &desc, bool &strict) {
        if (colModes.empty()) {
            desc = (rawCol < 0);
            strict = false;
        } else {
            const SortMode md = (colModes.size() == 1u) ? colModes[0] : colModes[ki];
            desc = (md == SortMode::Descend || md == SortMode::StrictDescend);
            strict = (md == SortMode::StrictAscend || md == SortMode::StrictDescend ||
                      md == SortMode::StrictMonotonic);
        }
    });
    return Value::logicalScalar(ok, mr);
}

} // namespace numkit
