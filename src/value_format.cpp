#include "value_internal.hpp"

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

static keel::String fmtDouble(keel::f64 v)
{
    if (keel::is_nan(v)) return keel::String::from("NaN");
    if (keel::is_inf(v)) return keel::String::from(v > 0 ? "Inf" : "-Inf");
    if (v == 0.0) return keel::String::from("0");
    // Integer check
    if (keel::abs(v) < 1e15 && v == keel::as<keel::f64>(keel::floor_i64(v)))
        return keel::format("{}", keel::as<keel::i64>(v));
    return keel::String::from(fmtGeneral(v));
}

static keel::String fmtComplex(const keel::c64 &c)
{
    keel::String os;
    if (c.real() != 0.0 || c.imag() == 0.0)
        os.append(fmtDouble(c.real()));
    if (c.imag() != 0.0) {
        if (c.real() != 0.0 && c.imag() > 0) os.append(" + ");
        else if (c.real() != 0.0 && c.imag() < 0) os.append(" - ");
        keel::f64 ai = keel::abs(c.imag());
        if (ai == 1.0) {
            os.push_back('i');
        } else {
            os.append(fmtDouble(ai));
            os.push_back('i');
        }
    }
    return os;
}

keel::String Value::formatDisplay(keel::StringRef name, keel::Allocator *alloc) const
{
    keel::String os(alloc);

    if (!name.empty())
        keel::format_into(os, "{} =\n", name);

    ValueType t = type();

    switch (t) {
    case ValueType::DOUBLE: {
        if (isScalar()) {
            keel::format_into(os, "   {}\n", fmtDouble(toScalar()));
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
                    os.append(") =\n\n");
                }
                const keel::f64 *page = base0 + plin * R * C;
                keel::Array<keel::String> cells(R * C);
                keel::SmallArray<keel::usize, 32> colWidth(C, keel::usize{0});
                for (keel::usize r = 0; r < R; ++r) {
                    for (keel::usize c = 0; c < C; ++c) {
                        keel::String cell = fmtDouble(page[c * R + r]);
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
        if (isScalar()) {
            keel::format_into(os, "   {}\n", fmtComplex(toComplex()));
        } else {
            auto &d = dims();
            const keel::usize R = d.rows(), C = d.cols();
            keel::Array<keel::String> cells(R * C);
            keel::SmallArray<keel::usize, 32> colWidth(C, keel::usize{0});
            for (keel::usize r = 0; r < R; ++r) {
                for (keel::usize c = 0; c < C; ++c) {
                    const keel::c64 z = (t == ValueType::COMPLEX)
                        ? complexElem(r, c)
                        : keel::c64(complexSingleElem(r, c).real(), complexSingleElem(r, c).imag());
                    keel::String cell = fmtComplex(z);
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
            keel::format_into(os, "   {}\n", fmtGeneral(keel::as<keel::f64>(*singleData())));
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
                        keel::format_into(os, " {}", fmtGeneral(keel::as<keel::f64>(fd[idx])));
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

    os.push_back('\n');
    return os;
}


} // namespace numkit
