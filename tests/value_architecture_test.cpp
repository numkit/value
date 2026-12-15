#include <gtest/gtest.h>

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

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

} // namespace
