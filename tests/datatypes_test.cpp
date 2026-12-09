#include <gtest/gtest.h>
#include <keel/memory.h>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value.hpp>

namespace {

TEST(DatatypesTest, TextCastsAndStrvcat)
{
    keel::Allocator *mr = keel::default_allocator();
    const keel::f64 raw[3] = {65.0, 66.0, 67.0};
    numkit::Value codes = numkit::Value::fromRow(keel::ArrayRef<keel::f64>(raw, 3u), mr);
    numkit::Value ch = numkit::toChar(codes, mr);
    EXPECT_TRUE(ch.isChar());
    EXPECT_EQ(ch.toString(), "ABC");

    numkit::Value s = numkit::toString(codes, mr);
    EXPECT_TRUE(s.isString());
    EXPECT_EQ(s.dims().cols(), 3u);
    EXPECT_EQ(s.stringElem(0u), "65");
    EXPECT_EQ(s.stringElem(2u), "67");

    numkit::Value emptyStr = numkit::string({}, mr);
    EXPECT_TRUE(emptyStr.isString());
    EXPECT_EQ(emptyStr.stringElem(0u), "");

    numkit::Value catArgs[2] = {
        numkit::Value::fromString("", mr),
        numkit::Value::fromString("world", mr)
    };
    numkit::Value sv = numkit::strvcat(catArgs, mr);
    EXPECT_TRUE(sv.isChar());
    EXPECT_EQ(sv.dims().rows(), 1u);
    EXPECT_EQ(sv.dims().cols(), 5u);
    EXPECT_EQ(sv.toString(), "world");
}

TEST(DatatypesTest, StructFieldHelpers)
{
    keel::Allocator *mr = keel::default_allocator();
    numkit::Value st = numkit::setfield(numkit::Value::Empty, "alpha", numkit::Value::scalar(10.0, mr), mr);
    st = numkit::setfield(st, "beta", numkit::Value::fromString("ok", mr), mr);

    EXPECT_TRUE(numkit::isfield(st, "alpha", mr).toScalar() != 0.0);
    EXPECT_FALSE(numkit::isfield(st, "gamma", mr).toScalar() != 0.0);
    EXPECT_DOUBLE_EQ(numkit::getfield(st, "alpha", mr).toScalar(), 10.0);
    EXPECT_EQ(numkit::getfield(st, "beta", mr).toString(), "ok");

    numkit::Value st2 = numkit::rmfield(st, "alpha", mr);
    EXPECT_FALSE(numkit::isfield(st2, "alpha", mr).toScalar() != 0.0);
    EXPECT_TRUE(numkit::isfield(st2, "beta", mr).toScalar() != 0.0);
}

TEST(DatatypesTest, ValidateAttributes)
{
    keel::Allocator *mr = keel::default_allocator();
    numkit::Value mat = numkit::Value::matrixUninit(2u, 2u, numkit::ValueType::DOUBLE, mr);
    keel::f64 *md = mat.doubleDataMut();
    md[0] = 1.0; md[1] = 2.0; md[2] = 3.0; md[3] = 4.0;

    numkit::Value cls = numkit::Value::cellFromGrid(
        1u, 1u, mr,
        [mr](keel::usize, keel::usize) { return numkit::Value::fromString("double", mr); });

    const char *okWords[3] = {"2d", "positive", "integer"};
    numkit::Value okAttrs = numkit::Value::cellFromGrid(
        1u, 3u, mr,
        [mr, &okWords](keel::usize, keel::usize c) {
            return numkit::Value::fromString(okWords[c], mr);
        });
    EXPECT_NO_THROW(numkit::validateattributes(mat, cls, okAttrs, numkit::Value{}, numkit::Value{}, numkit::Value{}, mr));

    numkit::Value badAttrs = numkit::Value::cellFromGrid(
        1u, 1u, mr,
        [mr](keel::usize, keel::usize) { return numkit::Value::fromString("vector", mr); });
    EXPECT_ANY_THROW(numkit::validateattributes(mat, cls, badAttrs, numkit::Value{}, numkit::Value{}, numkit::Value{}, mr));
}

TEST(DatatypesTest, MakeValidName)
{
    keel::Allocator *mr = keel::default_allocator();
    EXPECT_EQ(numkit::makeValidIdentifier("1st Col$Name", mr), "x1st_Col_Name");

    auto [s1, m1] = numkit::makeValidName<2u>(numkit::Value::fromString("validName", mr), {}, mr);
    EXPECT_EQ(s1.toString(), "validName");
    EXPECT_FALSE(m1.toBool());

    auto [s2, m2] = numkit::makeValidName<2u>(numkit::Value::fromString(" 99 bottles ", mr), {}, mr);
    EXPECT_EQ(s2.toString(), "x99_bottles");
    EXPECT_TRUE(m2.toBool());

    numkit::Value sa = numkit::Value::stringArray(1u, 2u, mr);
    sa.stringElemSet(0u, "a b");
    sa.stringElemSet(1u, "ok");
    numkit::Value saOut = numkit::makeValidName(sa, {}, mr);
    EXPECT_TRUE(saOut.isString());
    EXPECT_EQ(saOut.stringElem(0u), "a_b");
    EXPECT_EQ(saOut.stringElem(1u), "ok");
}

} // namespace
