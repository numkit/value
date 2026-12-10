#include "value_internal.hpp"
#include <numkit/value/sparse_ops.hpp>

namespace numkit {

namespace {
inline keel::FixedString<64> fmtGeneral(keel::f64 v) noexcept
{
    keel::FixedString<64> out;
    const keel::usize len = keel::format_f64_general(v, 6, false, out.inline_buffer(), 63);
    out.set_inline_size(len);
    return out;
}
} // namespace

keel::String Value::debugString(keel::Allocator *alloc) const
{
    keel::String os(alloc);
    ValueType t = type();
    if (isSparse()) {
        keel::format_into(os, "sparse {} [{}x{}] (nnz={})", mtypeName(t), dims().rows(), dims().cols(), sparseNnz());
        return os;
    }
    keel::format_into(os, "{} [{}x{}", mtypeName(t), dims().rows(), dims().cols());
    if (dims().is3D())
        keel::format_into(os, "x{}", dims().pages());
    os.push_back(']');
    if (t == ValueType::DOUBLE && numel() <= 20 && numel() > 0) {
        os.append(" = ");
        const keel::f64 *dd = doubleData();
        if (isScalar()) {
            os.append(fmtGeneral(dd[0]));
        } else {
            os.push_back('[');
            for (keel::usize i = 0; i < numel(); ++i) {
                if (i)
                    os.append(", ");
                os.append(fmtGeneral(dd[i]));
            }
            os.push_back(']');
        }
    }
    if ((t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE)
        && numel() <= 20 && numel() > 0 && isHeap() && heap_->buffer) {
        os.append(" = ");
        if (isScalar()) {
            const keel::c64 z = toComplex();
            os.append(fmtGeneral(z.real()));
            if (z.imag() >= 0)
                os.push_back('+');
            os.append(fmtGeneral(z.imag()));
            os.push_back('i');
        } else {
            os.push_back('[');
            for (keel::usize i = 0; i < numel(); ++i) {
                if (i)
                    os.append(", ");
                const keel::c64 z = elemAsComplex(i);
                os.append(fmtGeneral(z.real()));
                if (z.imag() >= 0)
                    os.push_back('+');
                os.append(fmtGeneral(z.imag()));
                os.push_back('i');
            }
            os.push_back(']');
        }
    }
    if (t == ValueType::LOGICAL && numel() > 0) {
        os.append(" = ");
        if (isScalar())
            os.append(toBool() ? "true" : "false");
        else if (isHeap() && heap_->buffer) {
            const keel::u8 *ld = logicalData();
            os.push_back('[');
            for (keel::usize i = 0; i < numel(); ++i) {
                if (i)
                    os.append(", ");
                os.push_back(ld[i] ? '1' : '0');
            }
            os.push_back(']');
        }
    }
    if (t == ValueType::CHAR && isHeap() && heap_->buffer)
        keel::format_into(os, " = '{}'", asStringRef());
    if (t == ValueType::STRING) {
        if (isScalar())
            keel::format_into(os, " = \"{}\"", asStringRef());
        else if (isHeap() && heap_->cellData) {
            os.append(" [");
            for (keel::usize i = 0; i < heap_->cellData->size() && i < 10; ++i) {
                if (i)
                    os.append(", ");
                keel::format_into(os, "\"{}\"", (*heap_->cellData)[i].asStringRef());
            }
            os.push_back(']');
        }
    }
    if (t == ValueType::FUNC_HANDLE)
        keel::format_into(os, " = @{}", funcHandleNameRef());
    if (t == ValueType::CELL && isHeap() && heap_->cellData) {
        os.append(" {");
        for (keel::usize i = 0; i < heap_->cellData->size() && i < 10; ++i) {
            if (i)
                os.append(", ");
            os.append((*heap_->cellData)[i].debugString());
        }
        if (heap_->cellData->size() > 10)
            os.append(", ...");
        os.push_back('}');
    }
    return os;
}

// ============================================================
// Display formatting
// ============================================================

static keel::String fmtDoubleDefault(keel::f64 v)
{
    if (keel::is_nan(v)) return keel::String::from("NaN");
    if (keel::is_inf(v)) return keel::String::from(v > 0.0 ? "Inf" : "-Inf");
    if (v == 0.0) return keel::String::from("0");
    if (keel::abs(v) < 1e15 && v == keel::as<keel::f64>(keel::floor_i64(v)))
        return keel::format("{}", keel::as<keel::i64>(v));
    return keel::String::from(fmtGeneral(v));
}

static keel::String fmtHexU64(keel::u64 bits)
{
    static constexpr char kHex[] = "0123456789abcdef";
    keel::String out;
    out.resize(16u);
    for (keel::usize i = 0u; i < 16u; ++i) {
        const keel::usize shift = (15u - i) * 4u;
        out[i] = kHex[(bits >> shift) & 0xFULL];
    }
    return out;
}

static keel::String fmtHexU32(keel::u32 bits)
{
    static constexpr char kHex[] = "0123456789abcdef";
    keel::String out;
    out.resize(8u);
    for (keel::usize i = 0u; i < 8u; ++i) {
        const keel::usize shift = (7u - i) * 4u;
        out[i] = kHex[(bits >> shift) & 0xFU];
    }
    return out;
}

static keel::String fmtRatScalar(keel::f64 v)
{
    if (keel::is_nan(v)) return keel::String::from("NaN");
    if (keel::is_inf(v)) return keel::String::from(v > 0.0 ? "1/0" : "-1/0");
    if (v == 0.0) return keel::String::from("0");
    const bool neg = v < 0.0;
    keel::f64 x = keel::abs(v);
    keel::i64 h1 = 1, h0 = 0;
    keel::i64 k1 = 0, k0 = 1;
    keel::f64 b = x;
    for (keel::i32 iter = 0; iter < 32; ++iter) {
        const keel::f64 a = keel::floor(b);
        if (keel::abs(a) > 1e9) break;
        const keel::i64 ai = keel::as<keel::i64>(a);
        const keel::i64 h2 = ai * h1 + h0;
        const keel::i64 k2 = ai * k1 + k0;
        if (k2 <= 0 || k2 > 1000000) break;
        h0 = h1; h1 = h2;
        k0 = k1; k1 = k2;
        const keel::f64 approx = keel::as<keel::f64>(h1) / keel::as<keel::f64>(k1);
        if (keel::abs(x - approx) <= 1e-12 * keel::max(1.0, x)) break;
        const keel::f64 rem = b - a;
        if (rem <= 1e-15) break;
        b = 1.0 / rem;
    }
    if (k1 == 1)
        return keel::format("{}", neg ? -h1 : h1);
    return keel::format("{}/{}", neg ? -h1 : h1, k1);
}

static keel::String fmtDoubleWithStyle(keel::f64 v, NumericDisplayStyle style, bool isSingle = false)
{
    if (style == NumericDisplayStyle::Hex) {
        if (isSingle)
            return fmtHexU32(keel::bit_cast<keel::u32>(keel::as<keel::f32>(v)));
        return fmtHexU64(keel::bit_cast<keel::u64>(v));
    }
    if (style == NumericDisplayStyle::Plus) {
        if (keel::is_nan(v)) return keel::String::from(" ");
        if (v > 0.0) return keel::String::from("+");
        if (v < 0.0) return keel::String::from("-");
        return keel::String::from(" ");
    }
    if (style == NumericDisplayStyle::Rat)
        return fmtRatScalar(v);

    if (keel::is_nan(v)) return keel::String::from("NaN");
    if (keel::is_inf(v)) return keel::String::from(v > 0.0 ? "Inf" : "-Inf");

    keel::FixedString<64> buf;
    keel::usize len = 0u;
    switch (style) {
    case NumericDisplayStyle::Short:
        return fmtDoubleDefault(v);
    case NumericDisplayStyle::Long: {
        const keel::i32 prec = isSingle ? 7 : 15;
        if (v == 0.0) return keel::String::from("0");
        if (keel::abs(v) < 1e15 && v == keel::as<keel::f64>(keel::floor_i64(v)))
            return keel::format("{}", keel::as<keel::i64>(v));
        len = keel::format_f64_general(v, prec, false, buf.inline_buffer(), 63u);
        break;
    }
    case NumericDisplayStyle::ShortE:
        len = keel::format_f64_scientific(v, 4, false, buf.inline_buffer(), 63u);
        break;
    case NumericDisplayStyle::LongE:
        len = keel::format_f64_scientific(v, isSingle ? 7 : 15, false, buf.inline_buffer(), 63u);
        break;
    case NumericDisplayStyle::ShortG:
        len = keel::format_f64_general(v, 5, false, buf.inline_buffer(), 63u);
        break;
    case NumericDisplayStyle::LongG:
        len = keel::format_f64_general(v, isSingle ? 7 : 15, false, buf.inline_buffer(), 63u);
        break;
    case NumericDisplayStyle::Bank:
        len = keel::format_f64_fixed(v, 2, buf.inline_buffer(), 63u);
        break;
    default:
        return fmtDoubleDefault(v);
    }
    buf.set_inline_size(len);
    return keel::String::from(buf);
}

static keel::String fmtComplex(const keel::c64 &c, NumericDisplayStyle style, bool isSingle = false)
{
    keel::String os;
    if (c.real() != 0.0 || c.imag() == 0.0)
        os.append(fmtDoubleWithStyle(c.real(), style, isSingle));
    if (c.imag() != 0.0) {
        if (c.real() != 0.0 && c.imag() > 0.0) os.append(" + ");
        else if (c.real() != 0.0 && c.imag() < 0.0) os.append(" - ");
        keel::f64 ai = keel::abs(c.imag());
        if (ai == 1.0 && style == NumericDisplayStyle::Short) {
            os.push_back('i');
        } else {
            os.append(fmtDoubleWithStyle(ai, style, isSingle));
            os.push_back('i');
        }
    }
    return os;
}

keel::String Value::formatDisplay(keel::StringRef name, keel::Allocator *alloc) const
{
    return formatDisplay(name, DisplayFormat{}, alloc);
}

keel::String Value::formatDisplay(keel::StringRef name, DisplayFormat fmt,
                                  keel::Allocator *alloc) const
{
    keel::String os(alloc);
    const bool compact = (fmt.spacing == DisplayLineSpacing::Compact);

    if (!name.empty()) {
        keel::format_into(os, "{} =\n", name);
        if (!compact)
            os.push_back('\n');
    }

    ValueType t = type();

    if (isSparse()) {
        sparseFormatDisplay(*this, os);
    } else switch (t) {
    case ValueType::DOUBLE: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n", fmtDoubleWithStyle(toScalar(), fmt.style, false));
        } else if (isEmpty()) {
            os.append("     []\n");
        } else {
            auto &d = dims();
            const keel::usize R = d.rows(), C = d.cols();
            const keel::i32 nd = d.ndim();
            const keel::f64 *base0 = doubleData();
            forEachOuterPage(d, [&](keel::usize plin, const keel::usize *outerCoords) {
                if (nd >= 3) {
                    os.append("\n(:,:");
                    for (keel::i32 i = 2; i < nd; ++i)
                        keel::format_into(os, ",{}", outerCoords[i - 2] + 1);
                    os.append(compact ? ") =\n" : ") =\n\n");
                }
                const keel::f64 *page = base0 + plin * R * C;
                keel::Array<keel::String> cells(R * C);
                keel::SmallArray<keel::usize, 32> colWidth(C, keel::usize{0});
                for (keel::usize r = 0; r < R; ++r) {
                    for (keel::usize c = 0; c < C; ++c) {
                        keel::String cell = fmtDoubleWithStyle(page[c * R + r], fmt.style, false);
                        colWidth[c] = keel::max(colWidth[c], cell.size());
                        cells[r * C + c] = keel::move(cell);
                    }
                }
                for (keel::usize r = 0; r < R; ++r) {
                    os.append("   ");
                    for (keel::usize c = 0; c < C; ++c) {
                        const keel::String &cell = cells[r * C + c];
                        keel::usize pad = colWidth[c] > cell.size()
                                         ? colWidth[c] - cell.size()
                                         : 0;
                        for (keel::usize i = 0; i < pad + 1; ++i) os.push_back(' ');
                        os.append(cell);
                    }
                    os.push_back('\n');
                }
            });
        }
        break;
    }
    case ValueType::CHAR: {
        auto &d = dims();
        if (d.rows() <= 1) {
            keel::format_into(os, "   '{}'\n", asStringRef());
        } else {
            for (keel::usize r = 0; r < d.rows(); ++r)
                keel::format_into(os, "   '{}'\n", charRow(r));
        }
        break;
    }
    case ValueType::STRING:
        if (isScalar()) {
            keel::format_into(os, "   \"{}\"\n", asStringRef());
        } else {
            auto &d = dims();
            keel::format_into(os, "  {}x{} string array\n", d.rows(), d.cols());
            for (keel::usize i = 0; i < numel() && i < 20; ++i)
                keel::format_into(os, "    \"{}\"\n", stringElemRef(i));
        }
        break;
    case ValueType::LOGICAL: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n", toBool() ? "1" : "0");
        } else {
            auto &d = dims();
            for (keel::usize p = 0; p < d.pages(); ++p) {
                if (d.is3D())
                    keel::format_into(os, "\n(:,:,{}) =\n\n", p + 1);
                for (keel::usize r = 0; r < d.rows(); ++r) {
                    os.append("   ");
                    for (keel::usize c = 0; c < d.cols(); ++c) {
                        keel::usize idx = d.is3D() ? (p * d.rows() * d.cols() + c * d.rows() + r)
                                              : d.sub2ind(r, c);
                        os.append(logicalData()[idx] ? " 1" : " 0");
                    }
                    os.push_back('\n');
                }
            }
        }
        break;
    }
    case ValueType::COMPLEX:
    case ValueType::COMPLEX_SINGLE: {
        const bool isSgl = (t == ValueType::COMPLEX_SINGLE);
        if (isScalar()) {
            keel::format_into(os, "   {}\n", fmtComplex(toComplex(), fmt.style, isSgl));
        } else {
            auto &d = dims();
            const keel::usize R = d.rows(), C = d.cols();
            keel::Array<keel::String> cells(R * C);
            keel::SmallArray<keel::usize, 32> colWidth(C, keel::usize{0});
            for (keel::usize r = 0; r < R; ++r) {
                for (keel::usize c = 0; c < C; ++c) {
                    const keel::c64 z = !isSgl
                        ? complexElem(r, c)
                        : keel::c64(complexSingleElem(r, c).real(), complexSingleElem(r, c).imag());
                    keel::String cell = fmtComplex(z, fmt.style, isSgl);
                    colWidth[c] = keel::max(colWidth[c], cell.size());
                    cells[r * C + c] = keel::move(cell);
                }
            }
            for (keel::usize r = 0; r < R; ++r) {
                os.append("   ");
                for (keel::usize c = 0; c < C; ++c) {
                    const keel::String &cell = cells[r * C + c];
                    keel::usize pad = colWidth[c] > cell.size()
                                     ? colWidth[c] - cell.size()
                                     : 0;
                    for (keel::usize i = 0; i < pad + 1; ++i) os.push_back(' ');
                    os.append(cell);
                }
                os.push_back('\n');
            }
        }
        break;
    }
    case ValueType::SINGLE: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n",
                              fmtDoubleWithStyle(keel::as<keel::f64>(*singleData()), fmt.style, true));
        } else if (isEmpty()) {
            os.append("     []\n");
        } else {
            auto &d = dims();
            const keel::f32 *fd = singleData();
            for (keel::usize p = 0; p < d.pages(); ++p) {
                if (d.is3D())
                    keel::format_into(os, "\n(:,:,{}) =\n\n", p + 1);
                for (keel::usize r = 0; r < d.rows(); ++r) {
                    os.append("   ");
                    for (keel::usize c = 0; c < d.cols(); ++c) {
                        keel::usize idx = d.is3D() ? d.sub2ind(r, c, p) : d.sub2ind(r, c);
                        keel::format_into(os, " {}",
                                          fmtDoubleWithStyle(keel::as<keel::f64>(fd[idx]),
                                                             fmt.style, true));
                    }
                    os.push_back('\n');
                }
            }
        }
        break;
    }
    case ValueType::INT8:
    case ValueType::INT16:
    case ValueType::INT32:
    case ValueType::INT64:
    case ValueType::UINT8:
    case ValueType::UINT16:
    case ValueType::UINT32:
    case ValueType::UINT64: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n", keel::as<keel::i64>(toScalar()));
        } else if (isEmpty()) {
            os.append("     []\n");
        } else {
            auto &d = dims();
            for (keel::usize p = 0; p < d.pages(); ++p) {
                if (d.is3D())
                    keel::format_into(os, "\n(:,:,{}) =\n\n", p + 1);
                for (keel::usize r = 0; r < d.rows(); ++r) {
                    os.append("   ");
                    for (keel::usize c = 0; c < d.cols(); ++c) {
                        keel::usize idx = d.is3D() ? d.sub2ind(r, c, p) : d.sub2ind(r, c);
                        const void *raw = rawData();
                        keel::i64 val = 0;
                        switch (t) {
                        case ValueType::INT8:   val = static_cast<const keel::i8*>(raw)[idx]; break;
                        case ValueType::INT16:  val = static_cast<const keel::i16*>(raw)[idx]; break;
                        case ValueType::INT32:  val = static_cast<const keel::i32*>(raw)[idx]; break;
                        case ValueType::INT64:  val = static_cast<const keel::i64*>(raw)[idx]; break;
                        case ValueType::UINT8:  val = static_cast<const keel::u8*>(raw)[idx]; break;
                        case ValueType::UINT16: val = static_cast<const keel::u16*>(raw)[idx]; break;
                        case ValueType::UINT32: val = static_cast<const keel::u32*>(raw)[idx]; break;
                        case ValueType::UINT64: val = keel::as<keel::i64>(static_cast<const keel::u64*>(raw)[idx]); break;
                        default: break;
                        }
                        keel::format_into(os, " {}", val);
                    }
                    os.push_back('\n');
                }
            }
        }
        break;
    }
    case ValueType::STRUCT: {
        const auto names = fieldNamesInOrder();
        if (isStructArray()) {
            const auto &d = dims();
            keel::format_into(os, "  {}x{} struct array with fields:\n\n", d.rows(), d.cols());
            if (numel() > 0) {
                for (const auto &k : names)
                    keel::format_into(os, "    {}\n", k);
            }
        } else {
            os.append("  struct with fields:\n\n");
            if (numel() > 0) {
                const auto &m = structArrayElem(0);
                for (const auto &k : names) {
                    if (const Value *vp = m.get(k))
                        keel::format_into(os, "    {}: {}\n", k, vp->debugString());
                }
            }
        }
        break;
    }
    case ValueType::FUNC_HANDLE:
        keel::format_into(os, "   @{}\n", funcHandleNameRef());
        break;
    case ValueType::CELL: {
        auto &d = dims();
        keel::format_into(os, "  {{{}x{}", d.rows(), d.cols());
        if (d.is3D()) keel::format_into(os, "x{}", d.pages());
        os.append(" cell}\n");
        for (keel::usize i = 0; i < numel() && i < 20; ++i)
            keel::format_into(os, "    {{{}}}: {}\n", i + 1, cellAt(i).debugString());
        if (numel() > 20)
            keel::format_into(os, "    ... ({} more)\n", numel() - 20);
        break;
    }
    case ValueType::EMPTY:
        os.append("     []\n");
        break;
    default:
        keel::format_into(os, "   {}\n", debugString());
        break;
    }

    if (!compact)
        os.push_back('\n');
    return os;
}


} // namespace numkit
