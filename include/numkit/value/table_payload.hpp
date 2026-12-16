// include/numkit/value/table_payload.hpp
//
// L0 opaque payload for tabular containers (`table` and `timetable`).
// Lives in numkit::value so both L2 runtime container implementations and
// L3 toolbox plugins (e.g. stats::fitlm / stats::predict) can inspect
// tabular values without any upward dependency on L2.
#pragma once

#include <numkit/value/cell_ops.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/value.hpp>

#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

namespace numkit {

struct TablePayload : NativePayload
{
    keel::usize nrows = 0;
    keel::Array<keel::String> varNames;
    keel::Array<Value> cols;
    keel::Array<keel::String> rowNames;
    keel::Array<keel::String> dimNames;
    keel::String description;
    keel::Array<keel::String> varUnits;
    keel::Array<keel::String> varDescriptions;
    bool isTimetable = false;
    Value rowTimes;
    keel::String rowTimesName;

    explicit TablePayload(keel::Allocator *alloc = keel::default_allocator())
        : varNames(alloc)
        , cols(alloc)
        , rowNames(alloc)
        , dimNames(alloc)
        , description(alloc)
        , varUnits(alloc)
        , varDescriptions(alloc)
        , rowTimesName(keel::String::from("Time", alloc))
    {
        dimNames.push_back(keel::String::from("Row", alloc));
        dimNames.push_back(keel::String::from("Variables", alloc));
    }

    keel::Arc<TablePayload> cloneTable(keel::Allocator *alloc = nullptr) const
    {
        auto *res = alloc ? alloc : keel::default_allocator();
        auto copy = keel::make_arc_in<TablePayload>(res, res);
        copy->nrows = nrows;
        copy->varNames = varNames.clone(res);
        copy->cols = cols.clone(res);
        copy->rowNames = rowNames.clone(res);
        copy->dimNames = dimNames.clone(res);
        copy->description = description.clone(res);
        copy->varUnits = varUnits.clone(res);
        copy->varDescriptions = varDescriptions.clone(res);
        copy->isTimetable = isTimetable;
        copy->rowTimes = rowTimes;
        copy->rowTimesName = rowTimesName.clone(res);
        return copy;
    }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        return cloneTable(alloc);
    }

    keel::usize deepBytes() const noexcept override
    {
        keel::usize total = description.size() + rowTimesName.size();
        for (keel::usize i = 0u; i < varNames.size(); ++i)
            total += varNames[i].size();
        for (keel::usize i = 0u; i < rowNames.size(); ++i)
            total += rowNames[i].size();
        for (keel::usize i = 0u; i < dimNames.size(); ++i)
            total += dimNames[i].size();
        for (keel::usize i = 0u; i < varUnits.size(); ++i)
            total += varUnits[i].size();
        for (keel::usize i = 0u; i < varDescriptions.size(); ++i)
            total += varDescriptions[i].size();
        for (keel::usize i = 0u; i < cols.size(); ++i)
            total += cols[i].deepBytes();
        if (!rowTimes.isEmpty())
            total += rowTimes.deepBytes();
        return total;
    }

    keel::usize width() const { return cols.size(); }

    keel::i32 findVar(keel::StringRef name) const
    {
        for (keel::usize i = 0; i < varNames.size(); ++i)
            if (varNames[i] == name)
                return keel::as<keel::i32>(i);
        return -1;
    }

    keel::i32 findRow(keel::StringRef name) const
    {
        for (keel::usize i = 0; i < rowNames.size(); ++i)
            if (rowNames[i] == name)
                return keel::as<keel::i32>(i);
        return -1;
    }

    static keel::Array<keel::String> extractNames(const Value &v, keel::StringRef fn, keel::StringRef argName,
                                                  keel::Allocator *alloc = keel::default_allocator())
    {
        keel::Array<keel::String> out(alloc);
        if (v.isEmpty() && !v.isChar() && !v.isString())
            return out;
        if (v.isChar()) {
            if (v.dims().rows() <= 1) {
                if (v.numel() > 0)
                    out.push_back(keel::String::from(v.toString().as_ref(), alloc));
            } else {
                const keel::ArrayRef<char> cd = v.span<char>();
                keel::usize r = v.dims().rows(), c = v.dims().cols();
                for (keel::usize i = 0; i < r; ++i) {
                    keel::String s(alloc);
                    for (keel::usize j = 0; j < c; ++j)
                        s.push_back(cd[i + j * r]);
                    while (!s.empty() && s[s.size() - 1] == ' ')
                        s.pop_back();
                    out.push_back(keel::move(s));
                }
            }
            return out;
        }
        if (v.isString()) {
            ConstStringView sv(v);
            for (keel::usize i = 0; i < sv.size(); ++i)
                out.push_back(keel::String::from(sv.elemRef(i), alloc));
            return out;
        }
        if (v.isCell()) {
            ConstCellView cv(v);
            for (keel::usize i = 0; i < cv.size(); ++i) {
                const Value &el = cv[i];
                if (!el.isChar() && !el.isString())
                    throw Error(keel::format("{}: '{}' must contain text strings", fn, argName),
                                0, 0, fn, "", keel::format("numkit:{}:invalidNames", fn));
                out.push_back(keel::String::from(el.toString().as_ref(), alloc));
            }
            return out;
        }
        throw Error(keel::format("{}: '{}' must be a cell array of char vectors or string array", fn, argName),
                    0, 0, fn, "", keel::format("numkit:{}:invalidNames", fn));
    }

    static void validateUniqueNames(const keel::Array<keel::String> &names,
                                    keel::usize expectedCount,
                                    keel::StringRef fn,
                                    keel::StringRef kind)
    {
        if (names.size() != expectedCount) {
            throw Error(keel::format("{}: number of {} ({}) must match expected count ({})",
                                     fn, kind, names.size(), expectedCount),
                        0, 0, fn, "", keel::format("numkit:{}:nameCountMismatch", fn));
        }
        for (keel::usize i = 0; i < names.size(); ++i) {
            if (names[i].empty())
                throw Error(keel::format("{}: {} cannot be empty", fn, kind),
                            0, 0, fn, "", keel::format("numkit:{}:emptyName", fn));
            for (keel::usize j = i + 1; j < names.size(); ++j) {
                if (names[i] == names[j])
                    throw Error(keel::format("{}: duplicate name '{}' in {}", fn, names[i], kind),
                                0, 0, fn, "", keel::format("numkit:{}:duplicateName", fn));
            }
        }
    }

    Value buildProperties(keel::Allocator *mr) const
    {
        Value st = structs::create(mr);
        MutStructView stv(st);
        Value vn = cells::create(1, varNames.size(), mr);
        {
            MutCellView vnv(vn);
            for (keel::usize i = 0; i < varNames.size(); ++i)
                vnv[i] = Value::fromString(varNames[i], mr);
        }
        stv.field("VariableNames") = keel::move(vn);

        if (rowNames.empty()) {
            stv.field("RowNames") = cells::create(0, 0, mr);
        } else {
            Value rn = cells::create(rowNames.size(), 1, mr);
            MutCellView rnv(rn);
            for (keel::usize i = 0; i < rowNames.size(); ++i)
                rnv[i] = Value::fromString(rowNames[i], mr);
            stv.field("RowNames") = keel::move(rn);
        }

        Value dn = cells::create(1, 2, mr);
        {
            MutCellView dnv(dn);
            dnv[0] = Value::fromString(dimNames.size() > 0 ? dimNames[0].as_ref() : keel::StringRef("Row"), mr);
            dnv[1] = Value::fromString(dimNames.size() > 1 ? dimNames[1].as_ref() : keel::StringRef("Variables"), mr);
        }
        stv.field("DimensionNames") = keel::move(dn);

        stv.field("Description") = Value::fromString(description, mr);

        if (varUnits.empty()) {
            stv.field("VariableUnits") = cells::create(1, 0, mr);
        } else {
            Value vu = cells::create(1, varUnits.size(), mr);
            MutCellView vuv(vu);
            for (keel::usize i = 0; i < varUnits.size(); ++i)
                vuv[i] = Value::fromString(varUnits[i], mr);
            stv.field("VariableUnits") = keel::move(vu);
        }

        if (varDescriptions.empty()) {
            stv.field("VariableDescriptions") = cells::create(1, 0, mr);
        } else {
            Value vd = cells::create(1, varDescriptions.size(), mr);
            MutCellView vdv(vd);
            for (keel::usize i = 0; i < varDescriptions.size(); ++i)
                vdv[i] = Value::fromString(varDescriptions[i], mr);
            stv.field("VariableDescriptions") = keel::move(vd);
        }
        return st;
    }

    void applyProperties(const Value &st)
    {
        ConstStructView stv(st);
        if (!stv)
            throw Error("table: Properties must be a scalar struct",
                        0, 0, "table", "", "numkit:table:invalidProperties");
        if (stv.hasField("VariableNames")) {
            auto vn = extractNames(stv.field("VariableNames"), "table", "VariableNames");
            validateUniqueNames(vn, cols.size(), "table", "VariableNames");
            varNames = keel::move(vn);
        }
        if (stv.hasField("RowNames")) {
            const Value &rnv = stv.field("RowNames");
            if (rnv.isEmpty()) {
                rowNames.clear();
            } else {
                auto rn = extractNames(rnv, "table", "RowNames");
                validateUniqueNames(rn, nrows, "table", "RowNames");
                rowNames = keel::move(rn);
            }
        }
        if (stv.hasField("DimensionNames")) {
            auto dn = extractNames(stv.field("DimensionNames"), "table", "DimensionNames");
            validateUniqueNames(dn, 2, "table", "DimensionNames");
            dimNames = keel::move(dn);
        }
        if (stv.hasField("Description")) {
            description.assign(stv.field("Description").toString().as_ref());
        }
        if (stv.hasField("VariableUnits")) {
            const Value &vuv = stv.field("VariableUnits");
            if (vuv.isEmpty()) {
                varUnits.clear();
            } else {
                auto vu = extractNames(vuv, "table", "VariableUnits");
                if (vu.size() != cols.size())
                    throw Error("table: VariableUnits length must match table width",
                                0, 0, "table", "", "numkit:table:invalidVariableUnits");
                varUnits = keel::move(vu);
            }
        }
        if (stv.hasField("VariableDescriptions")) {
            const Value &vdv = stv.field("VariableDescriptions");
            if (vdv.isEmpty()) {
                varDescriptions.clear();
            } else {
                auto vd = extractNames(vdv, "table", "VariableDescriptions");
                if (vd.size() != cols.size())
                    throw Error("table: VariableDescriptions length must match table width",
                                0, 0, "table", "", "numkit:table:invalidVariableDescriptions");
                varDescriptions = keel::move(vd);
            }
        }
    }
};

inline const TablePayload *tablePayloadConst(const Value &v)
{
    if (!v.isObject() || (objects::classNameRef(v) != "table" && objects::classNameRef(v) != "timetable"))
        return nullptr;
    const auto *st = objects::stateConst(v);
    return st ? static_cast<const TablePayload *>(st->native.get()) : nullptr;
}

inline TablePayload *tablePayloadMut(Value &v)
{
    if (!v.isObject() || (objects::classNameRef(v) != "table" && objects::classNameRef(v) != "timetable"))
        return nullptr;
    auto *st = objects::stateMut(v);
    return st ? static_cast<TablePayload *>(st->native.get()) : nullptr;
}

inline Value makeTableValue(keel::Arc<TablePayload> payload, keel::Allocator *mr)
{
    if (!mr)
        mr = keel::default_allocator();
    auto st = keel::make_arc_in<ObjectState>(mr, mr);
    const keel::StringRef clsName = (payload && payload->isTimetable) ? "timetable" : "table";
    st->native = keel::move(payload);
    return objects::create(clsName, keel::move(st), false, mr);
}

} // namespace numkit
