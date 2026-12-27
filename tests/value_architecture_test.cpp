#include <gtest/gtest.h>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/detail/data_buffer.hpp>
#include <numkit/value/detail/heap_object.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/text_format.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>
#include <numkit/value/vm_fast.hpp>

namespace {

using numkit::Value;
using numkit::ValueType;

template <class T, class Arg>
concept ConstructibleFrom = requires(Arg &&a) { T(keel::forward<Arg>(a)); };

static_assert(sizeof(Value) == 16u, "numkit::Value must stay a 16-byte tagged pointer");
static_assert(alignof(Value) == 8u, "numkit::Value alignment must match 8-byte scalar/pointer");
static_assert(!ConstructibleFrom<Value, keel::StringRef>, "Value must not implicitly construct from StringRef");
static_assert(!ConstructibleFrom<Value, keel::String>, "Value must not implicitly construct from String");
static_assert(!ConstructibleFrom<Value, keel::ArrayRef<char>>, "Value must not implicitly construct from ArrayRef<char>");
static_assert(ConstructibleFrom<Value, keel::ArrayRef<keel::f64>>, "Value must construct from ArrayRef<f64>");

TEST(ValueArchitectureTest, TypedDataSpanAndCowDetach)
{
    keel::Allocator *mr = keel::default_allocator();
    Value a = Value::matrixUninit(1u, 3u, ValueType::DOUBLE, mr);
    keel::f64 *ad = a.dataMut<keel::f64>();
    ad[0] = 1.5;
    ad[1] = 2.5;
    ad[2] = 3.5;

    Value b = a;
    EXPECT_TRUE(a.sharesStorageWith(b));
    auto bs = b.spanMut<keel::f64>();
    ASSERT_EQ(bs.size(), 3u);
    bs[1] = 99.0;

    EXPECT_FALSE(a.sharesStorageWith(b));
    EXPECT_DOUBLE_EQ(a.span<keel::f64>()[1], 2.5);
    EXPECT_DOUBLE_EQ(b.data<keel::f64>()[1], 99.0);
}

TEST(ValueArchitectureTest, CharAccessAndLogicalScalarPromotion)
{
    keel::Allocator *mr = keel::default_allocator();
    Value ch = Value::matrix(1u, 3u, ValueType::CHAR, mr);
    char *cd = ch.dataMut<char>();
    cd[0] = 'x';
    cd[1] = 'y';
    cd[2] = 'z';
    EXPECT_EQ(ch.span<char>().size(), 3u);
    EXPECT_EQ(ch.data<char>()[2], 'z');
    EXPECT_EQ(ch.toString(mr), "xyz");

    Value l1 = Value::logicalScalar(true, mr);
    EXPECT_EQ(l1.logicalSpan().size(), 1u);
    EXPECT_EQ(l1.logicalSpan()[0], 1u);

    Value lOrig = Value::logicalScalar(false, mr);
    Value lMut = lOrig;
    auto mutSpan = lMut.logicalSpanMut();
    ASSERT_EQ(mutSpan.size(), 1u);
    mutSpan[0] = 1u;
    EXPECT_FALSE(lOrig.toBool());
    EXPECT_TRUE(lMut.toBool());
}

TEST(ValueArchitectureTest, ContainerAndObjectSingleDetachViews)
{
    keel::Allocator *mr = keel::default_allocator();

    // Strings
    Value s1 = numkit::strings::scalar("alpha", mr);
    Value s2 = s1;
    EXPECT_TRUE(s1.sharesStorageWith(s2));
    {
        numkit::MutStringView sv(s2);
        sv.elemSet(0u, "beta");
    }
    EXPECT_FALSE(s1.sharesStorageWith(s2));
    EXPECT_EQ(numkit::ConstStringView(s1).elemRef(0u), "alpha");
    EXPECT_EQ(numkit::ConstStringView(s2).elemRef(0u), "beta");

    // Cells
    Value c1 = numkit::cells::create(1u, 2u, mr);
    numkit::cells::atMut(c1, 0u) = Value::scalar(10.0, mr);
    Value c2 = c1;
    EXPECT_TRUE(c1.sharesStorageWith(c2));
    {
        numkit::MutCellView cv(c2);
        cv.at(0u) = Value::scalar(20.0, mr);
    }
    EXPECT_FALSE(c1.sharesStorageWith(c2));
    EXPECT_DOUBLE_EQ(numkit::ConstCellView(c1).at(0u).toScalar(), 10.0);
    EXPECT_DOUBLE_EQ(numkit::ConstCellView(c2).at(0u).toScalar(), 20.0);

    // Structs
    Value st1 = numkit::structs::create(mr);
    numkit::structs::setFieldAll(st1, "k", Value::scalar(7.0, mr));
    Value st2 = st1;
    EXPECT_TRUE(st1.sharesStorageWith(st2));
    {
        numkit::MutStructView mv(st2);
        mv.setField(0u, "k", Value::scalar(8.0, mr));
    }
    EXPECT_FALSE(st1.sharesStorageWith(st2));
    EXPECT_DOUBLE_EQ(numkit::ConstStructView(st1).field("k").toScalar(), 7.0);
    EXPECT_DOUBLE_EQ(numkit::ConstStructView(st2).field("k").toScalar(), 8.0);

    // Value objects & COW detach
    auto stObj = keel::make_arc_in<numkit::ObjectState>(mr, mr);
    stObj->props.put(keel::String("x", mr), Value::scalar(1.0, mr));
    Value o1 = numkit::objects::create("Point", stObj, /*isHandle=*/false, mr);
    Value o2 = o1;
    EXPECT_TRUE(o1.sharesStorageWith(o2));
    {
        numkit::MutObjectView ov(o2);
        EXPECT_TRUE(ov.valid());
        ASSERT_NE(ov.stateMut(), nullptr);
        ov.stateMut()->props.put(keel::String("x", mr), Value::scalar(2.0, mr));
    }
    EXPECT_FALSE(o1.sharesStorageWith(o2));
    EXPECT_DOUBLE_EQ(numkit::objects::stateConst(o1)->props.get("x")->toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(numkit::objects::stateConst(o2)->props.get("x")->toScalar(), 2.0);

    // FuncHandles
    Value f1 = numkit::fn_handle::create("f", mr);
    numkit::fn_handle::setSource(f1, "@(x) x+1");
    Value cap = Value::scalar(42.0, mr);
    numkit::fn_handle::setCaptures(f1, &cap, 1u);
    Value f2 = f1;
    {
        numkit::MutFuncHandleView fv(f2);
        fv.setSource("@(x) x+2");
    }
    EXPECT_EQ(numkit::fn_handle::sourceRef(f1), "@(x) x+1");
    EXPECT_EQ(numkit::fn_handle::sourceRef(f2), "@(x) x+2");
    EXPECT_EQ(numkit::fn_handle::captureCount(f1), 1u);
    EXPECT_DOUBLE_EQ(numkit::fn_handle::capture(f1, 0u).toScalar(), 42.0);
}

TEST(ValueArchitectureTest, CoerceNamespaceHelpers)
{
    keel::Allocator *mr = keel::default_allocator();
    Value c = Value::complexScalar(3.0, 0.0, mr);
    EXPECT_DOUBLE_EQ(numkit::coerce::toComplex(c).real(), 3.0);
    EXPECT_FLOAT_EQ(numkit::coerce::toComplexSingle(c).real(), 3.0f);

    Value realNarrow = numkit::coerce::narrowComplex(c, mr);
    EXPECT_EQ(realNarrow.type(), ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(realNarrow.toScalar(), 3.0);

    const keel::i32 rawIdx[3] = {1, 3, 2};
    Value idxVal(keel::ArrayRef<keel::i32>(rawIdx, 3u), mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto dv = numkit::coerce::viewDouble(idxVal, scratch);
    ASSERT_EQ(dv.size(), 3u);
    EXPECT_DOUBLE_EQ(dv[1], 3.0);

    Value dvVal = numkit::coerce::toDoubleValue(idxVal, mr);
    EXPECT_EQ(dvVal.type(), ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(dvVal.data<keel::f64>()[2], 2.0);

    auto arr = numkit::coerce::toDoubleArray(idxVal, mr);
    ASSERT_EQ(arr.size(), 3u);
    EXPECT_DOUBLE_EQ(arr[2], 2.0);

    Value buf[2] = {Value::scalar(1.0, mr), Value::scalar(2.0, mr)};
    numkit::ValueOut<2u> packed = numkit::moveValueOut(buf);
    EXPECT_DOUBLE_EQ(keel::get<0>(packed).toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(keel::get<1>(packed).toScalar(), 2.0);

    keel::usize zeroBased[3]{};
    EXPECT_TRUE(numkit::coerce::tryCopyIndices1BasedTo0Based(
        idxVal, keel::MutArrayRef<keel::usize>(zeroBased, 3u), 3u));
    EXPECT_EQ(zeroBased[0], 0u);
    EXPECT_EQ(zeroBased[1], 2u);
    EXPECT_EQ(zeroBased[2], 1u);
}

namespace {
struct CountingAllocCtx {
    keel::usize allocs = 0u;
    keel::usize frees  = 0u;
    keel::isize live   = 0;
};

void *countingAlloc(void *ctx, keel::usize size, keel::usize align) noexcept
{
    auto *c = static_cast<CountingAllocCtx *>(ctx);
    ++c->allocs;
    ++c->live;
    return keel::default_allocator()->alloc(keel::default_allocator()->ctx, size, align);
}
void *countingRealloc(void *ctx, void *ptr, keel::usize oldSize, keel::usize newSize, keel::usize align) noexcept
{
    auto *c = static_cast<CountingAllocCtx *>(ctx);
    if (!ptr) { ++c->allocs; ++c->live; }
    return keel::default_allocator()->realloc(keel::default_allocator()->ctx, ptr, oldSize, newSize, align);
}
void countingFree(void *ctx, void *ptr, keel::usize size, keel::usize align) noexcept
{
    auto *c = static_cast<CountingAllocCtx *>(ctx);
    if (ptr) { ++c->frees; --c->live; }
    keel::default_allocator()->free(keel::default_allocator()->ctx, ptr, size, align);
}
} // namespace

TEST(ValueArchitectureTest, Stage0InlineScalarsAndNoneZeroAlloc)
{
    // Verify HeapObject keeps 0-byte header overhead for isRankedMatrix + explicitRank.
    if constexpr (sizeof(void *) == 8u) {
        EXPECT_EQ(offsetof(numkit::HeapObject, dims), 8u);
    }

    CountingAllocCtx actx;
    keel::Allocator mr{&countingAlloc, &countingRealloc, &countingFree, &actx};

    Value n = Value::none();
    EXPECT_EQ(n.type(), ValueType::NONE);
    EXPECT_TRUE(n.isNone());
    EXPECT_FALSE(n.isEmpty());
    EXPECT_FALSE(n.isUnset());
    EXPECT_FALSE(n.isScalar());
    EXPECT_FALSE(n.isUnrankedScalar());
    EXPECT_EQ(n.numel(), 0u);
    EXPECT_EQ(n.rawData(), nullptr);
    EXPECT_EQ(n.rawBytes(), 0u);
    EXPECT_TRUE(numkit::valuesEqual(n, Value::none(), false, &mr));
    EXPECT_FALSE(numkit::valuesEqual(n, Value::Empty, false, &mr));
    EXPECT_EQ(numkit::debugString(n, &mr), "none");
    EXPECT_THROW(keel::discard(n.toScalar()), numkit::Error);
    EXPECT_THROW(keel::discard(n.toBool()), numkit::Error);

    // Zero heap allocations across all 11 inline scalar types + bool + none.
    const keel::usize baseAllocs = actx.allocs;
    Value vd   = Value::scalar(3.5, &mr);
    Value vf   = Value::singleScalar(1.25f, &mr);
    Value vc32 = Value::complexSingleScalar(keel::c32(2.0f, -3.0f), &mr);
    Value vb   = Value::logicalScalar(true, &mr);
    Value vi8  = Value::intScalar(keel::i8(-7), &mr);
    Value vi16 = Value::intScalar(keel::i16(-1234), &mr);
    Value vi32 = Value::intScalar(keel::i32(-123456), &mr);
    Value vi64 = Value::intScalar(keel::i64(-1234567890123LL), &mr);
    Value vu8  = Value::intScalar(keel::u8(250), &mr);
    Value vu16 = Value::intScalar(keel::u16(65000), &mr);
    Value vu32 = Value::intScalar(keel::u32(4000000000u), &mr);
    Value vu64 = Value::intScalar(keel::u64(18000000000000000000ULL), &mr);

    // Copies & reads stay inline (0 allocs).
    Value vi32Copy = vi32;
    Value vfCopy = vf;
    Value vcCopy = vc32;
    EXPECT_DOUBLE_EQ(vd.toScalar(), 3.5);
    EXPECT_FLOAT_EQ(vfCopy.data<keel::f32>()[0], 1.25f);
    EXPECT_DOUBLE_EQ(vfCopy.toScalar(), 1.25);
    EXPECT_FLOAT_EQ(vcCopy.data<keel::c32>()[0].real(), 2.0f);
    EXPECT_FLOAT_EQ(vcCopy.data<keel::c32>()[0].imag(), -3.0f);
    EXPECT_EQ(vcCopy.toComplexScalar().imag(), -3.0);
    EXPECT_THROW(keel::discard(vcCopy.toScalar()), numkit::Error);
    EXPECT_TRUE(vb.toBool());
    EXPECT_EQ(vi8.data<keel::i8>()[0], keel::i8(-7));
    EXPECT_EQ(vi16.data<keel::i16>()[0], keel::i16(-1234));
    EXPECT_EQ(vi32Copy.data<keel::i32>()[0], keel::i32(-123456));
    EXPECT_EQ(vi64.data<keel::i64>()[0], keel::i64(-1234567890123LL));
    EXPECT_EQ(vu8.data<keel::u8>()[0], keel::u8(250));
    EXPECT_EQ(vu16.data<keel::u16>()[0], keel::u16(65000));
    EXPECT_EQ(vu32.data<keel::u32>()[0], keel::u32(4000000000u));
    EXPECT_EQ(vu64.data<keel::u64>()[0], keel::u64(18000000000000000000ULL));
    EXPECT_EQ(actx.allocs, baseAllocs);

    // elemAt on integer / single vector returns inline scalar (0 allocs).
    Value iv = Value::matrixUninit(1u, 2u, ValueType::INT32, &mr);
    iv.dataMut<keel::i32>()[0] = 42;
    iv.dataMut<keel::i32>()[1] = -99;
    const keel::usize beforeElemAt = actx.allocs;
    Value e0 = numkit::elemAt(iv, 0u, &mr);
    EXPECT_EQ(e0.type(), ValueType::INT32);
    EXPECT_EQ(e0.data<keel::i32>()[0], 42);
    EXPECT_EQ(actx.allocs, beforeElemAt);

    // Promotion on dataMut<T>() and indexed growth (ensureSize / resize2D).
    *vi32Copy.dataMut<keel::i32>() = 777;
    EXPECT_EQ(vi32.data<keel::i32>()[0], keel::i32(-123456));
    EXPECT_EQ(vi32Copy.data<keel::i32>()[0], 777);
    numkit::ensureSize(vfCopy, 2u, &mr);
    EXPECT_EQ(vfCopy.type(), ValueType::SINGLE);
    EXPECT_EQ(vfCopy.numel(), 3u);
    EXPECT_FLOAT_EQ(vfCopy.data<keel::f32>()[0], 1.25f);
    EXPECT_FLOAT_EQ(vf.data<keel::f32>()[0], 1.25f);

    // promoteToComplex on inline single stays inline (0 allocs).
    const keel::usize beforePromote = actx.allocs;
    numkit::coerce::promoteToComplex(vf, &mr);
    EXPECT_EQ(vf.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_FLOAT_EQ(vf.data<keel::c32>()[0].real(), 1.25f);
    EXPECT_FLOAT_EQ(vf.data<keel::c32>()[0].imag(), 0.0f);
    EXPECT_EQ(actx.allocs, beforePromote);
}

TEST(ValueArchitectureTest, Stage0NkMatrixMetadataAndNarrowComplexGuard)
{
    keel::Allocator *mr = keel::default_allocator();
    Value sc = Value::scalar(5.0, mr);
    EXPECT_FALSE(sc.isRankedMatrix());
    EXPECT_TRUE(sc.isUnrankedScalar());
    EXPECT_EQ(sc.explicitRank(), 0u);

    Value m1 = Value::rankedMatrix(1u, 1u, ValueType::DOUBLE, mr);
    EXPECT_TRUE(m1.isRankedMatrix());
    EXPECT_FALSE(m1.isUnrankedScalar());
    EXPECT_TRUE(m1.isScalar()); // geometric 1x1 compatibility with .m / toolboxes
    EXPECT_EQ(m1.explicitRank(), 2u);

    // Logical rank 3 preserved on 2x3x1 across copy, like, likeUninit, and reshapeDims.
    Value m3 = Value::rankedMatrix(numkit::Dims(2u, 3u, 1u), ValueType::DOUBLE, 3u, mr);
    EXPECT_TRUE(m3.isRankedMatrix());
    EXPECT_EQ(m3.explicitRank(), 3u);
    Value m3Copy = m3;
    EXPECT_EQ(m3Copy.explicitRank(), 3u);
    Value m3Like = Value::like(m3, ValueType::SINGLE, mr);
    EXPECT_TRUE(m3Like.isRankedMatrix());
    EXPECT_EQ(m3Like.explicitRank(), 3u);
    EXPECT_EQ(m3Like.type(), ValueType::SINGLE);
    Value m3LikeU = Value::likeUninit(m3, ValueType::INT32, mr);
    EXPECT_TRUE(m3LikeU.isRankedMatrix());
    EXPECT_EQ(m3LikeU.explicitRank(), 3u);
    Value m2r = numkit::reshape2D(m3, 6u, 1u, mr);
    EXPECT_TRUE(m2r.isRankedMatrix());
    EXPECT_EQ(m2r.explicitRank(), 2u);
    Value m1to3 = m1;
    m1to3.stampRankedMatrix(3u);
    EXPECT_TRUE(m1to3.isRankedMatrix());
    EXPECT_EQ(m1to3.explicitRank(), 3u);
    Value m1to2 = numkit::reshapeDims(m1to3, numkit::Dims(1u, 1u, 1u), mr); // Dims normalizes trailing 1s to 2D
    EXPECT_TRUE(m1to2.isRankedMatrix());
    EXPECT_EQ(m1to2.explicitRank(), 2u);
    Value m2to3 = numkit::reshapeDims(m2r, numkit::Dims(2u, 1u, 3u), mr);
    EXPECT_TRUE(m2to3.isRankedMatrix());
    EXPECT_EQ(m2to3.explicitRank(), 3u);

    // coerce::narrowComplex must NOT demote .nk complex matrices.
    Value cz = Value::rankedMatrix(1u, 2u, ValueType::COMPLEX, mr);
    cz.dataMut<keel::c64>()[0] = keel::c64(1.0, 0.0);
    cz.dataMut<keel::c64>()[1] = keel::c64(2.0, 0.0);
    Value narrowed = numkit::coerce::narrowComplex(cz, mr);
    EXPECT_EQ(narrowed.type(), ValueType::COMPLEX);
    EXPECT_TRUE(narrowed.isRankedMatrix());

    // Non-POD .nk matrices: STRING, CELL, STRUCT + reshape2D/reshapeDims preservation.
    Value ms = Value::rankedMatrix(numkit::Dims(2u, 3u, 1u), ValueType::STRING, 3u, mr);
    EXPECT_TRUE(ms.isRankedMatrix());
    EXPECT_TRUE(ms.isString());
    EXPECT_EQ(ms.explicitRank(), 3u);
    numkit::strings::elemSet(ms, 0u, "hello");
    EXPECT_EQ(numkit::strings::elemRef(ms, 0u), "hello");
    Value ms2Same = numkit::reshape2D(ms, 2u, 3u, mr);
    EXPECT_TRUE(ms2Same.isRankedMatrix());
    EXPECT_EQ(ms2Same.explicitRank(), 2u);
    EXPECT_EQ(numkit::strings::elemRef(ms2Same, 0u), "hello");
    Value msLike = Value::like(ms, ValueType::STRING, mr);
    EXPECT_TRUE(msLike.isRankedMatrix());
    EXPECT_EQ(msLike.explicitRank(), 3u);
    Value ms3 = numkit::reshapeDims(ms2Same, numkit::Dims(2u, 1u, 3u), mr);
    EXPECT_TRUE(ms3.isRankedMatrix());
    EXPECT_EQ(ms3.explicitRank(), 3u);

    Value mc = Value::rankedMatrix(2u, 2u, ValueType::CELL, mr);
    EXPECT_TRUE(mc.isRankedMatrix());
    EXPECT_TRUE(mc.isCell());
    numkit::cells::atMut(mc, 0u) = Value::scalar(12.0, mr);
    Value mcR = numkit::reshape2D(mc, 1u, 4u, mr);
    EXPECT_TRUE(mcR.isRankedMatrix());
    EXPECT_EQ(mcR.explicitRank(), 2u);
    EXPECT_DOUBLE_EQ(numkit::cells::at(mcR, 0u).toScalar(), 12.0);
    Value mc3 = numkit::reshapeDims(mcR, numkit::Dims(2u, 1u, 2u), mr);
    EXPECT_TRUE(mc3.isRankedMatrix());
    EXPECT_EQ(mc3.explicitRank(), 3u);

    Value mst = Value::rankedMatrix(2u, 2u, ValueType::STRUCT, mr);
    EXPECT_TRUE(mst.isRankedMatrix());
    EXPECT_TRUE(mst.isStruct());
    numkit::structs::setField(mst, 0u, "x", Value::scalar(42.0, mr));
    Value mstR = numkit::reshape2D(mst, 4u, 1u, mr);
    EXPECT_TRUE(mstR.isRankedMatrix());
    EXPECT_EQ(mstR.explicitRank(), 2u);
    Value mst3 = numkit::reshapeDims(mstR, numkit::Dims(2u, 1u, 2u), mr);
    EXPECT_TRUE(mst3.isRankedMatrix());
    EXPECT_EQ(mst3.explicitRank(), 3u);

    // elemAt / indexGet / indexGetByDouble / indexGet2D / indexGet3D / logicalIndex on .nk matrices.
    Value czElem = numkit::elemAt(cz, 0u, mr);
    EXPECT_EQ(czElem.type(), ValueType::COMPLEX);
    EXPECT_FALSE(czElem.isRankedMatrix());
    Value mCz = Value::matrix(1u, 2u, ValueType::COMPLEX, mr);
    mCz.dataMut<keel::c64>()[0] = keel::c64(3.0, 0.0);
    mCz.dataMut<keel::c64>()[1] = keel::c64(4.0, 0.0);
    Value mCzElem = numkit::elemAt(mCz, 0u, mr);
    EXPECT_EQ(mCzElem.type(), ValueType::DOUBLE);

    const keel::usize idx2[2] = {0u, 1u};
    Value czSlice1D = numkit::indexGet(cz, idx2, 2u, mr);
    EXPECT_TRUE(czSlice1D.isRankedMatrix());
    EXPECT_EQ(czSlice1D.type(), ValueType::COMPLEX);

    Value oneIdx = Value::scalar(1.0, mr);
    Value czByDbl = numkit::indexGetByDouble(cz, oneIdx, mr);
    EXPECT_TRUE(czByDbl.isRankedMatrix());
    EXPECT_EQ(czByDbl.type(), ValueType::COMPLEX);

    Value bigCz = Value::rankedMatrix(4u, 10u, ValueType::COMPLEX, mr);
    for (keel::usize i = 0u; i < 40u; ++i)
        bigCz.dataMut<keel::c64>()[i] = keel::c64(keel::as<keel::f64>(i), 0.0);
    Value bigSlice = numkit::indexGet2D(bigCz, nullptr, 4u, nullptr, 10u, mr); // >=32 COW makeSliceView path
    EXPECT_TRUE(bigSlice.isRankedMatrix());
    EXPECT_EQ(bigSlice.type(), ValueType::COMPLEX);

    Value smallCz2D = numkit::indexGet2D(bigCz, idx2, 2u, idx2, 2u, mr); // small copy path
    EXPECT_TRUE(smallCz2D.isRankedMatrix());
    EXPECT_EQ(smallCz2D.type(), ValueType::COMPLEX);

    Value cz3 = Value::rankedMatrix(numkit::Dims(2u, 2u, 2u), ValueType::COMPLEX, 3u, mr);
    for (keel::usize i = 0u; i < 8u; ++i)
        cz3.dataMut<keel::c64>()[i] = keel::c64(keel::as<keel::f64>(i), 0.0);
    Value cz3Slice = numkit::indexGet3D(cz3, idx2, 2u, idx2, 2u, idx2, 1u, mr);
    EXPECT_TRUE(cz3Slice.isRankedMatrix());
    EXPECT_EQ(cz3Slice.explicitRank(), 2u);
    EXPECT_EQ(cz3Slice.type(), ValueType::COMPLEX);

    const keel::u8 mask[2] = {1u, 0u};
    Value czMasked = numkit::logicalIndex(cz, mask, 2u, mr);
    EXPECT_TRUE(czMasked.isRankedMatrix());
    EXPECT_EQ(czMasked.explicitRank(), 2u);
    EXPECT_EQ(czMasked.type(), ValueType::COMPLEX);

    Value strSlice = numkit::indexGet(ms, idx2, 2u, mr);
    EXPECT_TRUE(strSlice.isRankedMatrix());
    EXPECT_TRUE(strSlice.isString());
    Value cellSlice = numkit::indexGet(mc, idx2, 2u, mr);
    EXPECT_TRUE(cellSlice.isRankedMatrix());
    EXPECT_TRUE(cellSlice.isCell());

    // sharesStorageWith on 1x1 heap objects / views vs inline scalars, plus int toBool() fast path.
    keel::f64 sharedVal = 5.0;
    Value v1 = Value::view(&sharedVal, ValueType::DOUBLE, numkit::Dims(1u, 1u));
    Value v2 = Value::view(&sharedVal, ValueType::DOUBLE, numkit::Dims(1u, 1u));
    EXPECT_TRUE(v1.sharesStorageWith(v2));
    Value nk1 = Value::rankedMatrix(1u, 1u, ValueType::DOUBLE, mr);
    Value nk1Copy = nk1;
    EXPECT_TRUE(nk1.sharesStorageWith(nk1Copy));
    EXPECT_FALSE(Value::scalar(5.0, mr).sharesStorageWith(Value::scalar(5.0, mr)));
    EXPECT_FALSE(Value::intScalar(keel::u64(0), mr).toBool());
    EXPECT_TRUE(Value::intScalar(keel::u64(1ULL << 60), mr).toBool());
    EXPECT_FALSE(Value::intScalar(keel::i32(0), mr).toBool());
    EXPECT_TRUE(Value::intScalar(keel::i32(-1), mr).toBool());
}

TEST(ValueArchitectureTest, Stage0BorrowPinCountIsolationAndDeferredFree)
{
    CountingAllocCtx actx;
    keel::Allocator mr{&countingAlloc, &countingRealloc, &countingFree, &actx};
    {
        Value m = Value::rankedMatrix(1u, 4u, ValueType::DOUBLE, &mr);
        keel::f64 *init = m.dataMut<keel::f64>();
        init[0] = 10.0; init[1] = 20.0; init[2] = 30.0; init[3] = 40.0;

        // Dual borrow (`swap(&m[1], &m[2])`) shares the exact same buffer without cloning.
        numkit::DataBuffer *b1 = m.detachForElementBorrow();
        numkit::BorrowPinGuard pin1(b1);
        numkit::DataBuffer *b2 = m.detachForElementBorrow();
        numkit::BorrowPinGuard pin2(b2);
        EXPECT_EQ(b1, b2);
        EXPECT_EQ(b1->borrowPinCount(), 2u);
        EXPECT_FALSE(m.isUniquelyOwnedDense());
        EXPECT_EQ(numkit::vm::heapRefCount(m), 2);

        // Snapshot taken while pinned MUST clone independently.
        Value snap = m;
        EXPECT_FALSE(snap.sharesStorageWith(m));
        EXPECT_EQ(snap.data<keel::f64>()[0], 10.0);

        // reshape2D and slice while pinned MUST also clone independently.
        Value reshaped = numkit::reshape2D(m, 2u, 2u, &mr);
        EXPECT_FALSE(reshaped.sharesStorageWith(m));

        keel::f64 *p1 = b1->as<keel::f64>() + 0;
        keel::f64 *p2 = b2->as<keel::f64>() + 1;
        keel::swap(*p1, *p2);
        EXPECT_DOUBLE_EQ(m.data<keel::f64>()[0], 20.0);
        EXPECT_DOUBLE_EQ(m.data<keel::f64>()[1], 10.0);
        EXPECT_DOUBLE_EQ(snap.data<keel::f64>()[0], 10.0); // isolated!
        EXPECT_DOUBLE_EQ(reshaped.data<keel::f64>()[0], 10.0);

        // Whole-container overwrite while pinned defers freeing the old DataBuffer.
        m = Value::rankedMatrix(1u, 2u, ValueType::DOUBLE, &mr);
        pin1.reset();
        EXPECT_DOUBLE_EQ(*p2, 10.0); // still valid under pin2
        *p2 = 999.0;
        EXPECT_DOUBLE_EQ(*p2, 999.0);
        pin2.reset(); // deferred free completes here

        // materializeForThreadSend clones custom-allocator buffers to default_allocator.
        Value local = Value::rankedMatrix(1u, 2u, ValueType::DOUBLE, &mr);
        local.dataMut<keel::f64>()[0] = 7.0;
        Value sent = local.materializeForThreadSend();
        EXPECT_FALSE(sent.sharesStorageWith(local));
        EXPECT_DOUBLE_EQ(sent.data<keel::f64>()[0], 7.0);
    }
    EXPECT_EQ(actx.live, 0);
}

} // namespace
