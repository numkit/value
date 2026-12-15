#pragma once

#include <numkit/value/dims.hpp>
#include <numkit/value/value_type.hpp>

#include <keel/complex.h>
#include <keel/md_ref.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>

#include <initializer_list>

namespace numkit {

struct HeapObject;

namespace detail {
/// Compile-time map from C++ element type -> `numkit::ValueType`.
template<class T> struct value_type_for;

template<> struct value_type_for<keel::f64> { static constexpr ValueType type = ValueType::DOUBLE;  };
template<> struct value_type_for<keel::f32> { static constexpr ValueType type = ValueType::SINGLE;  };
template<> struct value_type_for<keel::i8>  { static constexpr ValueType type = ValueType::INT8;    };
template<> struct value_type_for<keel::i16> { static constexpr ValueType type = ValueType::INT16;   };
template<> struct value_type_for<keel::i32> { static constexpr ValueType type = ValueType::INT32;   };
template<> struct value_type_for<keel::i64> { static constexpr ValueType type = ValueType::INT64;   };
template<> struct value_type_for<keel::u8>  { static constexpr ValueType type = ValueType::UINT8;   };
template<> struct value_type_for<keel::u16> { static constexpr ValueType type = ValueType::UINT16;  };
template<> struct value_type_for<keel::u32> { static constexpr ValueType type = ValueType::UINT32;  };
template<> struct value_type_for<keel::u64> { static constexpr ValueType type = ValueType::UINT64;  };
template<> struct value_type_for<keel::c64> { static constexpr ValueType type = ValueType::COMPLEX; };
template<> struct value_type_for<keel::c32> { static constexpr ValueType type = ValueType::COMPLEX_SINGLE; };
template<> struct value_type_for<char>      { static constexpr ValueType type = ValueType::CHAR; };

template <class C, class RealT, class NativeT>
concept ComplexLike = (!keel::IsSame<keel::RemoveCvRef<C>, NativeT>)
    && keel::IsTriviallyCopyable<C> && (sizeof(C) == 2 * sizeof(RealT))
    && requires(const C &z) {
           typename C::value_type;
           requires keel::IsSame<keel::RemoveCv<typename C::value_type>, RealT>;
           requires keel::IsSame<keel::RemoveCvRef<decltype(z.real())>, RealT>;
           requires keel::IsSame<keel::RemoveCvRef<decltype(z.imag())>, RealT>;
       };

template <ComplexLike<keel::f64, keel::c64> C>
struct value_type_for<C> { static constexpr ValueType type = ValueType::COMPLEX; };

template <ComplexLike<keel::f32, keel::c32> C>
struct value_type_for<C> { static constexpr ValueType type = ValueType::COMPLEX_SINGLE; };

template <class T> inline constexpr bool is_array_ref_v = false;
template <class U> inline constexpr bool is_array_ref_v<keel::ArrayRef<U>> = true;

template <class T> inline constexpr bool is_md_ref_v = false;
template <class U, keel::usize R, keel::IsMdLayout L> inline constexpr bool is_md_ref_v<keel::MdRef<U, R, L>> = true;
template <class U, keel::usize R, keel::IsMdLayout L> inline constexpr bool is_md_ref_v<keel::MutMdRef<U, R, L>> = true;
template <class U, keel::usize R> inline constexpr bool is_md_ref_v<keel::StridedMdRef<U, R>> = true;
template <class U, keel::usize R> inline constexpr bool is_md_ref_v<keel::MutStridedMdRef<U, R>> = true;

template <class T> inline constexpr bool is_native_value_elem_v =
    keel::IsSame<T, keel::RemoveCvRef<T>>
    && (!ComplexLike<T, keel::f64, keel::c64>) && (!ComplexLike<T, keel::f32, keel::c32>)
    && requires { value_type_for<T>::type; };
} // namespace detail

// ============================================================
// Value — 16-byte tagged pointer value
//
// Layout:
//   keel::f64   scalar_ (8 bytes) — inline scalar value
//   HeapObject *heap_   (8 bytes) — tag / heap pointer
// ============================================================
class Value
{
public:
    Value();
    ~Value() noexcept;

    Value(const Value &other);
    Value &operator=(const Value &other);
    Value(Value &&other) noexcept;
    Value &operator=(Value &&other) noexcept;

    void swap(Value &other) noexcept;

    // ── Ergonomic ctors — owning, COPY ────────────────────────
    // Build a 1xN row vector from common C++ / keel sources.

    Value(std::initializer_list<keel::f64> il, keel::Allocator *alloc = nullptr);

    template<class T>
        requires(!keel::IsSame<keel::RemoveCv<T>, char>) && requires { detail::value_type_for<T>::type; }
    Value(keel::ArrayRef<T> data, keel::Allocator *alloc = nullptr) : Value()
    {
        *this = makeContiguous(data.data(), data.size(), detail::value_type_for<T>::type, sizeof(T), alloc);
    }

    template<class R>
        requires(!keel::IsSame<keel::RemoveCvRef<R>, Value>)
             && (!detail::is_array_ref_v<keel::RemoveCvRef<R>>)
             && (!detail::is_md_ref_v<keel::RemoveCvRef<R>>)
             && requires(const R &r) {
                    r.data(); r.size();
                    requires keel::IsPointer<decltype(r.data())>;
                    requires(!keel::IsSame<keel::RemoveCv<keel::RemovePointer<decltype(r.data())>>, char>);
                    detail::value_type_for<keel::RemoveCv<keel::RemovePointer<decltype(r.data())>>>::type;
                }
    Value(const R &range, keel::Allocator *alloc = nullptr) : Value()
    {
        using ElemT = keel::RemoveCv<keel::RemovePointer<decltype(range.data())>>;
        *this = makeContiguous(range.data(), keel::as<keel::usize>(range.size()), detail::value_type_for<ElemT>::type, sizeof(ElemT), alloc);
    }

    static Value view(const void *data, ValueType type, Dims dims);

    template <class T, keel::usize Rank>
        requires detail::is_native_value_elem_v<T>
    static Value view(keel::MdRef<T, Rank, keel::LayoutLeft> src)
    {
        constexpr ValueType vt = detail::value_type_for<T>::type;
        if (src.empty()) return view(nullptr, vt, Dims(0, 0));
        if constexpr (Rank == 1) return view(src.data(), vt, Dims(1, src.extent(0)));
        else if constexpr (Rank == 2) return view(src.data(), vt, Dims(src.extent(0), src.extent(1)));
        else if constexpr (Rank == 3) return view(src.data(), vt, Dims(src.extent(0), src.extent(1), src.extent(2)));
        else return view(src.data(), vt, Dims(src.shape().data(), keel::as<keel::i32>(Rank)));
    }

    template <class T, keel::usize Rank>
        requires detail::is_native_value_elem_v<T>
    static Value view(keel::MutMdRef<T, Rank, keel::LayoutLeft> src) { return view(src.as_ref()); }

    template <class T, keel::usize Rank, keel::IsMdLayout Layout>
        requires detail::is_native_value_elem_v<T>
    static Value fromMdRef(keel::MdRef<T, Rank, Layout> src, keel::Allocator *alloc = nullptr)
    {
        constexpr ValueType vt = detail::value_type_for<T>::type;
        if (src.empty()) return Value::matrix(0, 0, vt, alloc);
        if constexpr (Rank == 1) return makeContiguous(src.data(), src.size(), vt, sizeof(T), alloc);
        Value out = (Rank == 2)
                        ? Value::matrix(src.extent(0), src.extent(1), vt, alloc)
                        : Value::matrixND(src.shape().data(), keel::as<keel::i32>(Rank), vt, alloc);
        T *dstPtr = out.dataMut<T>();
        if constexpr (keel::IsSame<Layout, keel::LayoutLeft>) keel::mem_copy(dstPtr, src.data(), src.size() * sizeof(T));
        else copyLayoutRightToColMajor(src.data(), dstPtr, src.shape().data(), Rank, sizeof(T));
        return out;
    }

    template <class T, keel::usize Rank, keel::IsMdLayout Layout>
        requires detail::is_native_value_elem_v<T>
    static Value fromMdRef(keel::MutMdRef<T, Rank, Layout> src, keel::Allocator *alloc = nullptr) { return fromMdRef(src.as_ref(), alloc); }

    /// Empty 0x0 DOUBLE matrix sentinel (`[]`).
    static const Value Empty;

    // ── Factories — real ─────────────────────────────────────
    static Value scalar(keel::f64 v, keel::Allocator *alloc = nullptr);
    static Value logicalScalar(bool v, keel::Allocator *alloc = nullptr);
    static Value matrix(keel::usize rows, keel::usize cols, ValueType t = ValueType::DOUBLE, keel::Allocator *alloc = nullptr);
    static Value matrixUninit(keel::usize rows, keel::usize cols, ValueType t = ValueType::DOUBLE, keel::Allocator *alloc = nullptr);
    static Value matrix3d(keel::usize rows, keel::usize cols, keel::usize pages, ValueType t = ValueType::DOUBLE, keel::Allocator *alloc = nullptr);
    static Value matrix3dUninit(keel::usize rows, keel::usize cols, keel::usize pages, ValueType t = ValueType::DOUBLE, keel::Allocator *alloc = nullptr);
    static Value matrixND(const keel::usize *dims, keel::i32 nd, ValueType t = ValueType::DOUBLE, keel::Allocator *alloc = nullptr);
    static Value matrixNDUninit(const keel::usize *dims, keel::i32 nd, ValueType t = ValueType::DOUBLE, keel::Allocator *alloc = nullptr);
    static Value forDims(const Dims &d, ValueType t = ValueType::DOUBLE, keel::Allocator *alloc = nullptr);
    static Value forDimsUninit(const Dims &d, ValueType t = ValueType::DOUBLE, keel::Allocator *alloc = nullptr);
    static Value like(const Value &proto, ValueType t, keel::Allocator *alloc = nullptr) { return forDims(proto.dims(), t, alloc); }
    static Value likeUninit(const Value &proto, ValueType t, keel::Allocator *alloc = nullptr) { return forDimsUninit(proto.dims(), t, alloc); }
    static Value like(const Value &proto, keel::Allocator *alloc = nullptr) { return forDims(proto.dims(), proto.type(), alloc); }
    static Value likeUninit(const Value &proto, keel::Allocator *alloc = nullptr) { return forDimsUninit(proto.dims(), proto.type(), alloc); }

    static Value fromString(keel::StringRef s, keel::Allocator *alloc = nullptr);
    static Value deleted();

    // ── Factories — complex scalars ──────────────────────────
    static Value complexScalar(keel::c64 v, keel::Allocator *alloc = nullptr);
    static Value complexScalar(keel::f64 re, keel::f64 im, keel::Allocator *alloc = nullptr);
    static Value complexSingleScalar(keel::c32 v, keel::Allocator *alloc = nullptr);
    static Value complexSingleScalar(keel::f32 re, keel::f32 im, keel::Allocator *alloc = nullptr);

    // ── Type queries ─────────────────────────────────────────
    ValueType type() const;
    const Dims &dims() const;
    keel::usize numel() const;
    bool isScalar() const;
    bool isEmpty() const;
    bool isNonEmptyVector() const noexcept { return numel() > 0u && dims().isVector(); }
    bool isNumeric() const;

    bool isUnset() const { return heap_ == emptyTag(); }
    bool isDeleted() const { return heap_ == deletedTag(); }
    bool isComplex() const;
    bool isLogical() const;
    bool isChar() const;
    bool isCell() const;
    bool isStruct() const;
    bool isFuncHandle() const;
    bool isString() const;
    bool isText() const noexcept { return isChar() || isString(); }
    bool isObject() const;
    bool isCsl() const;
    bool isSparse() const noexcept;
    [[nodiscard]] bool isUniquelyOwnedDense() const noexcept;
    [[nodiscard]] bool isUniquelyOwnedDense(ValueType expectedType) const noexcept;

    // ── Raw & scalar access ──────────────────────────────────
    const void *rawData() const;
    void *rawDataMut();
    keel::usize rawBytes() const;
    keel::usize deepBytes() const;
    keel::f64 toScalar() const;
    keel::c64 toComplexScalar() const;
    bool toBool() const;
    keel::StringRef asStringRef() const;
    keel::String toString(keel::Allocator *alloc = nullptr) const;
    [[nodiscard]] bool sharesStorageWith(const Value &other) const noexcept;

    [[nodiscard]] keel::ByteRef byteView() const noexcept
    {
        const void *ptr = rawData();
        const keel::usize nb = rawBytes();
        return (ptr != nullptr && nb > 0u) ? keel::ByteRef(static_cast<const keel::u8 *>(ptr), nb) : keel::ByteRef{};
    }
    [[nodiscard]] keel::MutByteRef byteViewMut()
    {
        const keel::usize nb = rawBytes();
        if (nb == 0u) return keel::MutByteRef{};
        void *ptr = rawDataMut();
        return (ptr != nullptr) ? keel::MutByteRef(static_cast<keel::u8 *>(ptr), nb) : keel::MutByteRef{};
    }

    // ── Typed pointers & zero-copy views ─────────────────────
    template <class T> requires detail::is_native_value_elem_v<T>
    [[nodiscard]] const T *data() const { return static_cast<const T *>(checkedDataPtr(detail::value_type_for<T>::type)); }
    template <class T> requires detail::is_native_value_elem_v<T>
    [[nodiscard]] T *dataMut() { return static_cast<T *>(checkedDataMutPtr(detail::value_type_for<T>::type)); }

    template <class T> requires detail::is_native_value_elem_v<T>
    [[nodiscard]] keel::ArrayRef<T> span() const
    {
        const T *ptr = data<T>();
        const keel::usize n = numel();
        return (ptr != nullptr && n > 0u) ? keel::ArrayRef<T>(ptr, n) : keel::ArrayRef<T>{};
    }
    template <class T> requires detail::is_native_value_elem_v<T>
    [[nodiscard]] keel::MutArrayRef<T> spanMut()
    {
        T *ptr = dataMut<T>();
        const keel::usize n = numel();
        return (ptr != nullptr && n > 0u) ? keel::MutArrayRef<T>(ptr, n) : keel::MutArrayRef<T>{};
    }

    [[nodiscard]] keel::ArrayRef<keel::u8> logicalSpan() const;
    [[nodiscard]] keel::MutArrayRef<keel::u8> logicalSpanMut();

    template <class T> requires detail::is_native_value_elem_v<T>
    [[nodiscard]] keel::MatRef<T> matRef() const { return keel::MatRef<T>(span<T>(), dims().rows(), dims().cols()); }
    template <class T> requires detail::is_native_value_elem_v<T>
    [[nodiscard]] keel::MutMatRef<T> mutMatRef() { return keel::MutMatRef<T>(spanMut<T>(), dims().rows(), dims().cols()); }

    template <class T, keel::usize Rank> requires detail::is_native_value_elem_v<T> && (Rank >= 1)
    keel::MdRef<T, Rank, keel::LayoutLeft> asMdRef() const { return makeMdRefImpl<keel::MdRef<T, Rank, keel::LayoutLeft>, Rank>(span<T>(), dims()); }
    template <class T, keel::usize Rank> requires detail::is_native_value_elem_v<T> && (Rank >= 1)
    keel::MutMdRef<T, Rank, keel::LayoutLeft> asMutMdRef() { return makeMdRefImpl<keel::MutMdRef<T, Rank, keel::LayoutLeft>, Rank>(spanMut<T>(), dims()); }

private:
    // ── 16-byte layout ───────────────────────────────────────
    keel::f64 scalar_ = 0.0;
    HeapObject *heap_;

    // ── Tag constants ────────────────────────────────────────
    static HeapObject *emptyTag()        { return reinterpret_cast<HeapObject *>(keel::usize(1)); }
    static HeapObject *logicalTrueTag()  { return reinterpret_cast<HeapObject *>(keel::usize(2)); }
    static HeapObject *logicalFalseTag() { return reinterpret_cast<HeapObject *>(keel::usize(3)); }
    static HeapObject *deletedTag()      { return reinterpret_cast<HeapObject *>(keel::usize(4)); }

    // ── Internal helpers ─────────────────────────────────────
    bool isTag() const { keel::usize u = reinterpret_cast<keel::usize>(heap_); return u >= 1 && u <= 4; }
    bool isHeap() const { return reinterpret_cast<keel::usize>(heap_) > 4; }

    void releaseHeap() noexcept;
    void detach();
    HeapObject *mutableHeap();

    static const Dims sScalarDims;
    static const Dims sEmptyDims;

    static Value makeContiguous(const void *src, keel::usize count, ValueType type, keel::usize elemSize, keel::Allocator *alloc);
    static void copyLayoutRightToColMajor(const void *src, void *dst, const keel::usize *extents, keel::usize rank, keel::usize elemSize) noexcept;
    [[noreturn]] static void throwRankMismatch(keel::i32 actualRank, keel::usize requestedRank);

    const void *checkedDataPtr(ValueType expected) const;
    void *checkedDataMutPtr(ValueType expected);

    template <class MdT, keel::usize Rank, class FlatT>
    static MdT makeMdRefImpl(FlatT flat, const Dims &d)
    {
        if constexpr (Rank == 1) return MdT(flat);
        if (d.ndim() > keel::as<keel::i32>(Rank)) throwRankMismatch(d.ndim(), Rank);
        if (flat.empty()) return {};
        keel::StaticArray<keel::usize, Rank> shape{};
        for (keel::usize k = 0; k < Rank; ++k) shape[k] = d.dim(keel::as<keel::i32>(k));
        return MdT(flat, shape);
    }

    friend struct ValueInternalAccess;
    friend struct SparseValueAccess;
    friend struct VmValueAccess;
};

template <keel::usize N> struct ValueTuple;
template <> struct ValueTuple<1u> { using Type = Value; };
template <> struct ValueTuple<2u> { using Type = keel::Tuple<Value, Value>; };
template <> struct ValueTuple<3u> { using Type = keel::Tuple<Value, Value, Value>; };
template <> struct ValueTuple<4u> { using Type = keel::Tuple<Value, Value, Value, Value>; };
template <> struct ValueTuple<5u> { using Type = keel::Tuple<Value, Value, Value, Value, Value>; };
template <> struct ValueTuple<6u> { using Type = keel::Tuple<Value, Value, Value, Value, Value, Value>; };
template <> struct ValueTuple<7u> { using Type = keel::Tuple<Value, Value, Value, Value, Value, Value, Value>; };
template <> struct ValueTuple<8u> { using Type = keel::Tuple<Value, Value, Value, Value, Value, Value, Value, Value>; };

template <keel::usize N>
using ValueOut = typename ValueTuple<N>::Type;

template <keel::usize N>
inline ValueOut<N> moveValueOut(Value (&buf)[N]) noexcept
{
    if constexpr (N == 1u) return keel::move(buf[0]);
    else if constexpr (N == 2u) return {keel::move(buf[0]), keel::move(buf[1])};
    else if constexpr (N == 3u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2])};
    else if constexpr (N == 4u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3])};
    else if constexpr (N == 5u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3]), keel::move(buf[4])};
    else if constexpr (N == 6u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3]), keel::move(buf[4]), keel::move(buf[5])};
    else if constexpr (N == 7u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3]), keel::move(buf[4]), keel::move(buf[5]), keel::move(buf[6])};
    else if constexpr (N == 8u) return {keel::move(buf[0]), keel::move(buf[1]), keel::move(buf[2]), keel::move(buf[3]), keel::move(buf[4]), keel::move(buf[5]), keel::move(buf[6]), keel::move(buf[7])};
}

} // namespace numkit
