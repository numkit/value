// src/dictionary_map.cpp
//
// Key-value container payloads (`dictionary` value semantics and `containers.Map`
// handle semantics) plus the C++ API in `numkit::containers`.

#include <numkit/value/containers.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/table_payload.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace numkit {
namespace {

inline constexpr keel::StringRef kKVPayloadClass = "numkit.KVPayload";

struct KVPayload final : NativePayload {
    enum KeyKind : keel::u8 { None = 0u, Str = 1u, Num = 2u };
    KeyKind keyKind = None;
    keel::Array<keel::String> skeys;
    keel::Array<keel::f64> nkeys;
    keel::Array<Value> vals;
    bool configured = false;
    keel::String keyType, valType;

    explicit KVPayload(keel::Allocator *alloc = keel::default_allocator())
        : skeys(alloc), nkeys(alloc), vals(alloc)
        , keyType(keel::String::from("char", alloc)), valType(keel::String::from("any", alloc)) {}

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        keel::Allocator *res = alloc ? alloc : keel::default_allocator();
        auto copy = keel::make_arc_in<KVPayload>(res, res);
        copy->keyKind = keyKind; copy->skeys = skeys.clone(res); copy->nkeys = nkeys.clone(res);
        copy->vals = vals.clone(res); copy->configured = configured;
        copy->keyType = keyType.clone(res); copy->valType = valType.clone(res);
        return copy;
    }

    keel::StringRef concreteClassName() const noexcept override { return kKVPayloadClass; }
    keel::usize deepBytes() const noexcept override
    {
        keel::usize total = keyType.size() + valType.size() + nkeys.size() * sizeof(keel::f64);
        for (keel::usize i = 0u; i < skeys.size(); ++i)
            total += skeys[i].size();
        for (keel::usize i = 0u; i < vals.size(); ++i)
            total += vals[i].deepBytes();
        return total;
    }
    keel::usize count() const noexcept { return vals.size(); }

    keel::i32 find(const Value &key) const
    {
        if (keyKind == Str && key.isText()) {
            const keel::StringRef s = key.asStringRef();
            for (keel::usize i = 0u; i < skeys.size(); ++i) if (skeys[i] == s) return keel::as<keel::i32>(i);
        } else if (keyKind == Num && (key.isNumeric() || key.isLogical())) {
            const keel::f64 d = key.toScalar();
            for (keel::usize i = 0u; i < nkeys.size(); ++i) if (nkeys[i] == d) return keel::as<keel::i32>(i);
        }
        return -1;
    }

    void put(const Value &key, const Value &val)
    {
        if (keyKind == None) {
            keyKind = (key.isNumeric() || key.isLogical()) ? Num : Str;
            keyType.assign((keyKind == Num) ? "double" : "char");
        }
        const keel::i32 idx = find(key);
        if (idx >= 0) { vals[keel::as<keel::usize>(idx)] = val; return; }
        if (keyKind == Str) skeys.push_back(key.toString()); else nkeys.push_back(key.toScalar());
        vals.push_back(val);
        configured = true;
        valType.assign(mtypeName(val.type()));
    }
};

const KVPayload *requireConst(const Value &m)
{
    if (const auto *st = objects::stateConst(m); st && st->native && st->native->concreteClassName() == kKVPayloadClass)
        return static_cast<const KVPayload *>(st->native.get());
    throw Error("expected a containers.Map or dictionary", 0, 0, "containers", "", "numkit:containers:invalidObject");
}

KVPayload *requireMut(Value &m)
{
    if (auto *st = objects::stateMut(m); st && st->native && st->native->concreteClassName() == kKVPayloadClass)
        return static_cast<KVPayload *>(st->native.get());
    throw Error("expected a containers.Map or dictionary", 0, 0, "containers", "", "numkit:containers:invalidObject");
}

void extractSeq(const Value &v, keel::Array<Value> &out, keel::Allocator *mr)
{
    if (v.isCell())        for (keel::usize i = 0u; i < v.numel(); ++i) out.push_back(cells::at(v, i));
    else if (v.isString()) for (keel::usize i = 0u; i < v.numel(); ++i) out.push_back(strings::scalar(strings::elemRef(v, i), mr));
    else if (v.isChar())   out.push_back(v);
    else                   for (keel::usize i = 0u; i < v.numel(); ++i) out.push_back(elemAt(v, i, mr));
}

keel::Array<keel::usize> outputOrder(const Value &m, const KVPayload *p, keel::Allocator *mr)
{
    keel::Array<keel::usize> idx(mr); idx.resize(p->count());
    keel::iota(idx.begin(), idx.end(), keel::usize{0u});
    if (objects::classNameRef(m) == "containers.Map")
        keel::sort(idx.begin(), idx.end(), [&](keel::usize a, keel::usize b) { return (p->keyKind == KVPayload::Num) ? (p->nkeys[a] < p->nkeys[b]) : (p->skeys[a] < p->skeys[b]); });
    return idx;
}

Value keyAt(const KVPayload *p, keel::usize idx, keel::Allocator *mr) { return (p->keyKind == KVPayload::Num) ? Value::scalar(p->nkeys[idx], mr) : strings::scalar(p->skeys[idx].as_ref(), mr); }

Value makeContainer(keel::StringRef cls, bool isHandle, keel::Allocator *mr)
{
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::make_arc_in<KVPayload>(a, a);
    return objects::create(cls, keel::move(st), isHandle, a);
}

} // namespace

namespace containers {

Value makeDictionary(keel::Allocator *mr) { return makeContainer("dictionary", false, mr); }
Value makeDictionary(const Value &ksArg, const Value &vsArg, keel::Allocator *mr) { return insert(makeDictionary(mr), ksArg, vsArg, mr); }
Value makeContainersMap(keel::Allocator *mr) { return makeContainer("containers.Map", true, mr); }

Value makeContainersMap(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    Value m = makeContainersMap(mr);
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    const bool isOpts = args.size() >= 2u && args[0].isText() && args[0].numel() == 1u &&
                        (args[0].asStringRef() == "KeyType" || args[0].asStringRef() == "ValueType");
    if (args.size() >= 2u && !isOpts) {
        keel::ArenaTemp scratch = keel::get_scratch(a);
        keel::Array<Value> ks(scratch.allocator()), vs(scratch.allocator());
        extractSeq(args[0], ks, a); extractSeq(args[1], vs, a);
        for (keel::usize i = 0u; i < ks.size() && i < vs.size(); ++i) set(m, ks[i], vs[i]);
    } else if (isOpts) {
        KVPayload *p = requireMut(m);
        for (keel::usize i = 0u; i + 1u < args.size(); i += 2u) {
            if (args[i].asStringRef() == "KeyType") p->keyType.assign(args[i + 1u].asStringRef());
            else if (args[i].asStringRef() == "ValueType") p->valType.assign(args[i + 1u].asStringRef());
        }
    }
    return m;
}

void set(Value &m, const Value &key, const Value &val) { requireMut(m)->put(key, val); }

Value get(const Value &m, const Value &key)
{
    const KVPayload *p = requireConst(m);
    const keel::i32 idx = p->find(key);
    if (idx < 0) throw Error("the specified key is not present in this container", 0, 0, "lookup", "", "numkit:dictionary:keyNotFound");
    return p->vals[keel::as<keel::usize>(idx)];
}

Value insert(const Value &m, const Value &keysArg, const Value &valsArg, keel::Allocator *mr)
{
    Value out = m;
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    keel::ArenaTemp scratch = keel::get_scratch(a);
    keel::Array<Value> ks(scratch.allocator()), vs(scratch.allocator());
    extractSeq(keysArg, ks, a); extractSeq(valsArg, vs, a);
    if (ks.size() != vs.size()) {
        if (vs.size() == 1u) vs.resize(ks.size(), vs[0]);
        else throw Error("insert: keys and values must match in number", 0, 0, "insert", "", "numkit:dictionary:sizeMismatch");
    }
    for (keel::usize i = 0u; i < ks.size(); ++i) set(out, ks[i], vs[i]);
    return out;
}

void removeInPlace(Value &m, const Value &key)
{
    KVPayload *p = requireMut(m);
    const keel::i32 idx = p->find(key);
    if (idx < 0) return;
    const keel::usize uidx = keel::as<keel::usize>(idx);
    if (p->keyKind == KVPayload::Num) p->nkeys.remove_at(uidx); else p->skeys.remove_at(uidx);
    p->vals.remove_at(uidx);
}

Value remove(const Value &m, const Value &keysArg, keel::Allocator *mr)
{
    Value out = m;
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    keel::ArenaTemp scratch = keel::get_scratch(a);
    keel::Array<Value> ks(scratch.allocator());
    extractSeq(keysArg, ks, a);
    for (keel::usize i = 0u; i < ks.size(); ++i) removeInPlace(out, ks[i]);
    return out;
}

Value lookup(const Value &m, const Value &keysArg, const Value &fallback, keel::Allocator *mr)
{
    const KVPayload *p = requireConst(m);
    auto getOrFallback = [&](const Value &k) -> Value {
        const keel::i32 idx = p->find(k);
        if (idx >= 0) return p->vals[keel::as<keel::usize>(idx)];
        if (!fallback.isUnset()) return fallback;
        throw Error("lookup: specified key is not present in dictionary", 0, 0, "lookup", "", "numkit:dictionary:keyNotFound");
    };
    if (!keysArg.isCell() && (keysArg.isChar() || keysArg.numel() == 1u)) return getOrFallback(keysArg);
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    keel::ArenaTemp scratch = keel::get_scratch(a);
    keel::Array<Value> ks(scratch.allocator()), res(scratch.allocator());
    extractSeq(keysArg, ks, a); res.reserve(ks.size());
    bool allDouble = !ks.empty();
    for (keel::usize i = 0u; i < ks.size(); ++i) {
        Value v = getOrFallback(ks[i]);
        if (!v.isScalar() || v.type() != ValueType::DOUBLE) allDouble = false;
        res.push_back(keel::move(v));
    }
    const keel::usize r = keysArg.dims().rows(), c = keysArg.dims().cols();
    Value out = allDouble ? Value::matrix(r, c, ValueType::DOUBLE, a) : cells::create(r, c, a);
    for (keel::usize i = 0u; i < res.size(); ++i) {
        if (allDouble) out.dataMut<keel::f64>()[i] = res[i].toScalar(); else cells::atMut(out, i) = keel::move(res[i]);
    }
    return out;
}

Value keys(const Value &m, keel::Allocator *mr)
{
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    const KVPayload *p = requireConst(m);
    const auto ord = outputOrder(m, p, a);
    if (objects::classNameRef(m) == "containers.Map") {
        Value c = cells::create(1u, p->count(), a);
        for (keel::usize i = 0u; i < ord.size(); ++i)
            cells::atMut(c, i) = (p->keyKind == KVPayload::Num) ? Value::scalar(p->nkeys[ord[i]], a) : Value::fromString(p->skeys[ord[i]].as_ref(), a);
        return c;
    }
    if (p->keyKind == KVPayload::Num) {
        Value v = Value::matrix(p->count(), 1u, ValueType::DOUBLE, a);
        for (keel::usize i = 0u; i < ord.size(); ++i) v.dataMut<keel::f64>()[i] = p->nkeys[ord[i]];
        return v;
    }
    Value v = strings::array(p->count(), 1u, a);
    for (keel::usize i = 0u; i < ord.size(); ++i) strings::elemSet(v, i, p->skeys[ord[i]].as_ref());
    return v;
}

Value values(const Value &m, keel::Allocator *mr)
{
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    const KVPayload *p = requireConst(m);
    const auto ord = outputOrder(m, p, a);
    if (objects::classNameRef(m) == "containers.Map") {
        Value c = cells::create(1u, p->count(), a);
        for (keel::usize i = 0u; i < ord.size(); ++i) cells::atMut(c, i) = p->vals[ord[i]];
        return c;
    }
    bool allNum = !p->vals.empty();
    for (const auto &v : p->vals) if (!(v.isScalar() && v.type() == ValueType::DOUBLE)) allNum = false;
    Value out = allNum ? Value::matrix(p->count(), 1u, ValueType::DOUBLE, a) : cells::create(p->count(), 1u, a);
    for (keel::usize i = 0u; i < ord.size(); ++i) {
        if (allNum) out.dataMut<keel::f64>()[i] = p->vals[ord[i]].toScalar(); else cells::atMut(out, i) = p->vals[ord[i]];
    }
    return out;
}

Value entries(const Value &m, const Value &format, keel::Allocator *mr)
{
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    const KVPayload *p = requireConst(m);
    const auto ord = outputOrder(m, p, a);
    const keel::StringRef fmt = (!format.isUnset() && !format.isEmpty() && format.isText()) ? format.asStringRef() : keel::StringRef("table");
    if (fmt == "cell") {
        const keel::usize n = ord.size();
        Value c = cells::create(n, 2u, a);
        for (keel::usize i = 0u; i < n; ++i) { cells::atMut(c, i) = keyAt(p, ord[i], a); cells::atMut(c, n + i) = p->vals[ord[i]]; }
        return c;
    }
    if (fmt == "struct") {
        Value s = structs::createArray(ord.size(), 1u, a);
        for (keel::usize i = 0u; i < ord.size(); ++i) { structs::setField(s, i, "Key", keyAt(p, ord[i], a)); structs::setField(s, i, "Value", p->vals[ord[i]]); }
        return s;
    }
    if (fmt == "table") {
        auto tp = keel::make_arc_in<TablePayload>(a, a);
        tp->nrows = p->count();
        tp->varNames.push_back(keel::String::from("Key", a)); tp->varNames.push_back(keel::String::from("Value", a));
        tp->cols.push_back(keys(m, a)); tp->cols.push_back(values(m, a));
        return makeTableValue(keel::move(tp), a);
    }
    throw Error("entries: format must be 'table', 'struct', or 'cell'", 0, 0, "entries", "", "numkit:entries:badFormat");
}

bool hasKey(const Value &m, const Value &key) { return requireConst(m)->find(key) >= 0; }

Value isKey(const Value &m, const Value &keysArg, keel::Allocator *mr)
{
    keel::Allocator *a = mr ? mr : keel::default_allocator();
    if (!keysArg.isCell() && (keysArg.isChar() || keysArg.numel() == 1u)) return Value::logicalScalar(hasKey(m, keysArg), a);
    keel::ArenaTemp scratch = keel::get_scratch(a);
    keel::Array<Value> ks(scratch.allocator());
    extractSeq(keysArg, ks, a);
    Value out = Value::matrix(keysArg.dims().rows(), keysArg.dims().cols(), ValueType::LOGICAL, a);
    for (keel::usize i = 0u; i < ks.size(); ++i) out.logicalSpanMut().data()[i] = hasKey(m, ks[i]) ? keel::u8{1u} : keel::u8{0u};
    return out;
}

keel::usize count(const Value &m) { return requireConst(m)->count(); }
Value numEntries(const Value &m, keel::Allocator *mr) { return Value::scalar(keel::as<keel::f64>(count(m)), mr); }
Value isconfigured(const Value &m, keel::Allocator *mr) { return Value::logicalScalar(requireConst(m)->configured, mr); }

} // namespace containers

} // namespace numkit
