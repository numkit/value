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

TEST(DatatypesTest, CellConstructorsAndConversions)
{
    keel::Allocator *mr = keel::default_allocator();

    numkit::Value c1 = numkit::cell(2u, mr);
    EXPECT_TRUE(c1.isCell());
    EXPECT_EQ(c1.dims().rows(), 2u);
    EXPECT_EQ(c1.dims().cols(), 2u);

    numkit::Value c2 = numkit::cell(2u, 3u, mr);
    EXPECT_EQ(c2.dims().rows(), 2u);
    EXPECT_EQ(c2.dims().cols(), 3u);

    numkit::Value c3 = numkit::cell(2u, 3u, 4u, mr);
    EXPECT_EQ(c3.dims().ndim(), 3);
    EXPECT_EQ(c3.dims().dim(2), 4u);

    numkit::Value dimArgs[3] = {
        numkit::Value::scalar(2.0, mr),
        numkit::Value::scalar(2.0, mr),
        numkit::Value::scalar(3.0, mr),
    };
    numkit::Value cNd = numkit::cell(keel::ArrayRef<numkit::Value>(dimArgs, 3u), mr);
    EXPECT_EQ(cNd.dims().ndim(), 3);
    EXPECT_EQ(cNd.numel(), 12u);

    numkit::Value mat = numkit::Value::matrixUninit(2u, 3u, numkit::ValueType::DOUBLE, mr);
    for (keel::usize i = 0u; i < 6u; ++i) mat.doubleDataMut()[i] = keel::as<keel::f64>(i + 1u);

    numkit::Value nc1 = numkit::num2cell(mat, numkit::Value{}, mr);
    EXPECT_TRUE(nc1.isCell());
    EXPECT_EQ(nc1.dims().rows(), 2u);
    EXPECT_EQ(nc1.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(nc1.cellAt(5u).toScalar(), 6.0);

    numkit::Value ncDim = numkit::num2cell(mat, numkit::Value::scalar(1.0, mr), mr);
    EXPECT_EQ(ncDim.dims().rows(), 1u);
    EXPECT_EQ(ncDim.dims().cols(), 3u);
    EXPECT_EQ(ncDim.cellAt(1u).dims().rows(), 2u);
    EXPECT_DOUBLE_EQ(ncDim.cellAt(1u).doubleData()[1], 4.0);

    numkit::Value back = numkit::cell2mat(ncDim, mr);
    EXPECT_EQ(back.dims().rows(), 2u);
    EXPECT_EQ(back.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(back.doubleData()[5], 6.0);

    const keel::f64 rSizesRaw[2] = {1.0, 1.0};
    const keel::f64 cSizesRaw[2] = {1.0, 2.0};
    numkit::Value rSizes = numkit::Value::fromRow(keel::ArrayRef<keel::f64>(rSizesRaw, 2u), mr);
    numkit::Value cSizes = numkit::Value::fromRow(keel::ArrayRef<keel::f64>(cSizesRaw, 2u), mr);
    numkit::Value m2c = numkit::mat2cell(mat, rSizes, cSizes, mr);
    EXPECT_EQ(m2c.dims().rows(), 2u);
    EXPECT_EQ(m2c.dims().cols(), 2u);
    EXPECT_EQ(m2c.cellAt(2u).dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(numkit::cell2mat(m2c, mr).doubleData()[4], 5.0);

    numkit::Value charMat = numkit::Value::matrix(2u, 4u, numkit::ValueType::CHAR, mr);
    const char *rowsTxt[2] = {"hi  ", "bye "};
    for (keel::usize r = 0u; r < 2u; ++r)
        for (keel::usize c = 0u; c < 4u; ++c)
            charMat.charDataMut()[r + c * 2u] = rowsTxt[r][c];
    numkit::Value cs = numkit::cellstr(charMat, mr);
    EXPECT_TRUE(numkit::iscellstr(cs, mr).toBool());
    EXPECT_EQ(cs.cellAt(0u).toString(), "hi");
    EXPECT_EQ(cs.cellAt(1u).toString(), "bye");
    EXPECT_FALSE(numkit::iscellstr(mat, mr).toBool());
}

TEST(DatatypesTest, StructConstructionOrderAndChains)
{
    keel::Allocator *mr = keel::default_allocator();

    numkit::Value emptySt = numkit::structure(mr);
    EXPECT_TRUE(emptySt.isStruct());
    EXPECT_EQ(numkit::fieldnames(emptySt, mr).numel(), 0u);

    numkit::Value vals = numkit::Value::cell(1u, 2u, mr);
    vals.cellAt(0u) = numkit::Value::scalar(10.0, mr);
    vals.cellAt(1u) = numkit::Value::scalar(20.0, mr);
    numkit::Value nv[4] = {
        numkit::Value::fromString("zeta", mr), vals,
        numkit::Value::fromString("alpha", mr), numkit::Value::scalar(99.0, mr),
    };
    numkit::Value sArr = numkit::structure(keel::ArrayRef<numkit::Value>(nv, 4u), mr);
    EXPECT_TRUE(sArr.isStructArray());
    EXPECT_EQ(sArr.numel(), 2u);
    EXPECT_TRUE(numkit::isfield(sArr, "alpha", mr).toBool());
    EXPECT_FALSE(numkit::isfield(sArr, "missing", mr).toBool());

    numkit::Value subIdx = numkit::Value::cell(1u, 1u, mr);
    subIdx.cellAt(0u) = numkit::Value::scalar(2.0, mr);
    numkit::Value getArgs[2] = {subIdx, numkit::Value::fromString("zeta", mr)};
    EXPECT_DOUBLE_EQ(numkit::getfieldChain(sArr, keel::ArrayRef<numkit::Value>(getArgs, 2u), mr).toScalar(), 20.0);

    numkit::Value setArgs[3] = {subIdx, numkit::Value::fromString("zeta", mr), numkit::Value::scalar(77.0, mr)};
    numkit::Value sArr2 = numkit::setfieldChain(sArr, keel::ArrayRef<numkit::Value>(setArgs, 3u), mr);
    EXPECT_DOUBLE_EQ(numkit::getfieldChain(sArr2, keel::ArrayRef<numkit::Value>(getArgs, 2u), mr).toScalar(), 77.0);

    numkit::Value ordOuts[2];
    numkit::orderfields(sArr, numkit::Value{}, keel::MutArrayRef<numkit::Value>(ordOuts, 2u), mr);
    numkit::Value fns = numkit::fieldnames(ordOuts[0], mr);
    EXPECT_EQ(fns.cellAt(0u).toString(), "alpha");
    EXPECT_EQ(fns.cellAt(1u).toString(), "zeta");
    EXPECT_DOUBLE_EQ(ordOuts[1].doubleData()[0], 2.0);
    EXPECT_DOUBLE_EQ(ordOuts[1].doubleData()[1], 1.0);

    numkit::Value sc = numkit::struct2cell(ordOuts[0], mr);
    EXPECT_EQ(sc.dims().ndim(), 3);
    EXPECT_EQ(sc.dims().rows(), 2u);
    EXPECT_EQ(sc.dims().cols(), 1u);
    EXPECT_EQ(sc.dims().dim(2), 2u);
    EXPECT_DOUBLE_EQ(sc.cellAt(0u).toScalar(), 99.0);
    EXPECT_DOUBLE_EQ(sc.cellAt(1u).toScalar(), 10.0);
    EXPECT_DOUBLE_EQ(sc.cellAt(3u).toScalar(), 20.0);

    numkit::Value roundTrip = numkit::cell2struct(sc, fns, numkit::Value::scalar(1.0, mr), mr);
    EXPECT_TRUE(roundTrip.isStructArray());
    EXPECT_DOUBLE_EQ(numkit::getfieldChain(roundTrip, keel::ArrayRef<numkit::Value>(getArgs, 2u), mr).toScalar(), 20.0);
}

TEST(DatatypesTest, StorageViewsAndRealNumericVisitor)
{
    keel::Allocator *mr = keel::default_allocator();
    numkit::Value a = numkit::Value::matrix(1u, 3u, numkit::ValueType::INT16, mr);
    numkit::Value b = a;
    numkit::Value c = numkit::Value::matrix(1u, 3u, numkit::ValueType::INT16, mr);
    EXPECT_TRUE(a.sharesStorageWith(b));
    EXPECT_FALSE(a.sharesStorageWith(c));

    bool visited = a.visitRealNumericMut([]<class T>(keel::MutArrayRef<T> buf) {
        buf[0u] = keel::as<T>(11);
        buf[1u] = keel::as<T>(22);
        buf[2u] = keel::as<T>(33);
    });
    EXPECT_TRUE(visited);
    EXPECT_FALSE(a.sharesStorageWith(b));
    EXPECT_EQ(a.int16Data()[1u], keel::i16{22});

    const keel::ByteRef bv = a.byteView();
    EXPECT_EQ(bv.size(), 6u);
    keel::MutByteRef mbv = c.byteViewMut();
    EXPECT_EQ(mbv.size(), 6u);
    keel::mem_copy(mbv.data(), bv.data(), 6u);
    EXPECT_EQ(c.int16Data()[2u], keel::i16{33});

    numkit::Value cellVal = numkit::Value::cell(1u, 1u, mr);
    EXPECT_FALSE(cellVal.visitRealNumericMut([](auto) {}));
}

} // namespace
