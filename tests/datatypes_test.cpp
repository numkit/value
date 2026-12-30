#include <gtest/gtest.h>
#include <keel/complex.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/value/broadcast.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/containers.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/reductions.hpp>
#include <numkit/value/table_payload.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace {

TEST(DatatypesTest, TextCastsAndStrvcat)
{
    keel::Allocator *mr = keel::default_allocator();
    const keel::f64 raw[3] = {65.0, 66.0, 67.0};
    numkit::Value codes = numkit::fromRow(keel::ArrayRef<keel::f64>(raw, 3u), mr);
    numkit::Value ch = numkit::toChar(codes, mr);
    EXPECT_TRUE(ch.isChar());
    EXPECT_EQ(ch.toString(), "ABC");

    // Unicode code points (> 127, BMP, and UTF-16 surrogate pairs) encode cleanly to UTF-8.
    numkit::Value minusCh = numkit::toChar(numkit::Value::scalar(8722.0, mr), mr);
    EXPECT_TRUE(minusCh.isChar());
    EXPECT_EQ(minusCh.toString(), "\xE2\x88\x92"); // U+2212 MINUS SIGN
    const keel::f64 surr[2] = {55356.0, 57220.0}; // U+1F384 CHRISTMAS TREE
    numkit::Value treeCh = numkit::toChar(numkit::fromRow(keel::ArrayRef<keel::f64>(surr, 2u), mr), mr);
    EXPECT_EQ(treeCh.toString(), "\xF0\x9F\x8E\x84");

    numkit::Value s = numkit::toString(codes, mr);
    EXPECT_TRUE(s.isString());
    EXPECT_EQ(s.dims().cols(), 3u);
    EXPECT_EQ(numkit::strings::elem(s, 0u), "65");
    EXPECT_EQ(numkit::strings::elem(s, 2u), "67");

    numkit::Value emptyStr = numkit::string({}, mr);
    EXPECT_TRUE(emptyStr.isString());
    EXPECT_EQ(numkit::strings::elem(emptyStr, 0u), "");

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
    keel::f64 *md = mat.dataMut<keel::f64>();
    md[0] = 1.0; md[1] = 2.0; md[2] = 3.0; md[3] = 4.0;

    numkit::Value cls = numkit::cells::fromGrid(
        1u, 1u, mr,
        [mr](keel::usize, keel::usize) { return numkit::Value::fromString("double", mr); });

    const char *okWords[3] = {"2d", "positive", "integer"};
    numkit::Value okAttrs = numkit::cells::fromGrid(
        1u, 3u, mr,
        [mr, &okWords](keel::usize, keel::usize c) {
            return numkit::Value::fromString(okWords[c], mr);
        });
    EXPECT_NO_THROW(numkit::validateattributes(mat, cls, okAttrs, numkit::Value{}, numkit::Value{}, numkit::Value{}, mr));

    numkit::Value badAttrs = numkit::cells::fromGrid(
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

    numkit::Value sa = numkit::strings::array(1u, 2u, mr);
    numkit::strings::elemSet(sa, 0u, "a b");
    numkit::strings::elemSet(sa, 1u, "ok");
    numkit::Value saOut = numkit::makeValidName(sa, {}, mr);
    EXPECT_TRUE(saOut.isString());
    EXPECT_EQ(numkit::strings::elem(saOut, 0u), "a_b");
    EXPECT_EQ(numkit::strings::elem(saOut, 1u), "ok");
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
    for (keel::usize i = 0u; i < 6u; ++i) mat.dataMut<keel::f64>()[i] = keel::as<keel::f64>(i + 1u);

    numkit::Value nc1 = numkit::num2cell(mat, numkit::Value{}, mr);
    EXPECT_TRUE(nc1.isCell());
    EXPECT_EQ(nc1.dims().rows(), 2u);
    EXPECT_EQ(nc1.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(numkit::cells::at(nc1, 5u).toScalar(), 6.0);

    numkit::Value ncDim = numkit::num2cell(mat, numkit::Value::scalar(1.0, mr), mr);
    EXPECT_EQ(ncDim.dims().rows(), 1u);
    EXPECT_EQ(ncDim.dims().cols(), 3u);
    EXPECT_EQ(numkit::cells::at(ncDim, 1u).dims().rows(), 2u);
    EXPECT_DOUBLE_EQ(numkit::cells::at(ncDim, 1u).data<keel::f64>()[1], 4.0);

    numkit::Value back = numkit::cell2mat(ncDim, mr);
    EXPECT_EQ(back.dims().rows(), 2u);
    EXPECT_EQ(back.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(back.data<keel::f64>()[5], 6.0);

    const keel::f64 rSizesRaw[2] = {1.0, 1.0};
    const keel::f64 cSizesRaw[2] = {1.0, 2.0};
    numkit::Value rSizes = numkit::fromRow(keel::ArrayRef<keel::f64>(rSizesRaw, 2u), mr);
    numkit::Value cSizes = numkit::fromRow(keel::ArrayRef<keel::f64>(cSizesRaw, 2u), mr);
    numkit::Value m2c = numkit::mat2cell(mat, rSizes, cSizes, mr);
    EXPECT_EQ(m2c.dims().rows(), 2u);
    EXPECT_EQ(m2c.dims().cols(), 2u);
    EXPECT_EQ(numkit::cells::at(m2c, 2u).dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(numkit::cell2mat(m2c, mr).data<keel::f64>()[4], 5.0);

    numkit::Value charMat = numkit::Value::matrix(2u, 4u, numkit::ValueType::CHAR, mr);
    const char *rowsTxt[2] = {"hi  ", "bye "};
    for (keel::usize r = 0u; r < 2u; ++r)
        for (keel::usize c = 0u; c < 4u; ++c)
            charMat.dataMut<char>()[r + c * 2u] = rowsTxt[r][c];
    numkit::Value cs = numkit::cellstr(charMat, mr);
    EXPECT_TRUE(numkit::iscellstr(cs, mr).toBool());
    EXPECT_EQ(numkit::cells::at(cs, 0u).toString(), "hi");
    EXPECT_EQ(numkit::cells::at(cs, 1u).toString(), "bye");
    EXPECT_FALSE(numkit::iscellstr(mat, mr).toBool());
}

TEST(DatatypesTest, StructConstructionOrderAndChains)
{
    keel::Allocator *mr = keel::default_allocator();

    numkit::Value emptySt = numkit::structure(mr);
    EXPECT_TRUE(emptySt.isStruct());
    EXPECT_EQ(numkit::fieldnames(emptySt, mr).numel(), 0u);

    numkit::Value vals = numkit::cells::create(1u, 2u, mr);
    numkit::cells::atMut(vals, 0u) = numkit::Value::scalar(10.0, mr);
    numkit::cells::atMut(vals, 1u) = numkit::Value::scalar(20.0, mr);
    numkit::Value nv[4] = {
        numkit::Value::fromString("zeta", mr), vals,
        numkit::Value::fromString("alpha", mr), numkit::Value::scalar(99.0, mr),
    };
    numkit::Value sArr = numkit::structure(keel::ArrayRef<numkit::Value>(nv, 4u), mr);
    EXPECT_TRUE(numkit::structs::isArray(sArr));
    EXPECT_EQ(sArr.numel(), 2u);
    EXPECT_TRUE(numkit::isfield(sArr, "alpha", mr).toBool());
    EXPECT_FALSE(numkit::isfield(sArr, "missing", mr).toBool());

    numkit::Value subIdx = numkit::cells::create(1u, 1u, mr);
    numkit::cells::atMut(subIdx, 0u) = numkit::Value::scalar(2.0, mr);
    numkit::Value getArgs[2] = {subIdx, numkit::Value::fromString("zeta", mr)};
    EXPECT_DOUBLE_EQ(numkit::getfieldChain(sArr, keel::ArrayRef<numkit::Value>(getArgs, 2u), mr).toScalar(), 20.0);

    numkit::Value setArgs[3] = {subIdx, numkit::Value::fromString("zeta", mr), numkit::Value::scalar(77.0, mr)};
    numkit::Value sArr2 = numkit::setfieldChain(sArr, keel::ArrayRef<numkit::Value>(setArgs, 3u), mr);
    EXPECT_DOUBLE_EQ(numkit::getfieldChain(sArr2, keel::ArrayRef<numkit::Value>(getArgs, 2u), mr).toScalar(), 77.0);

    numkit::Value ordOuts[2];
    numkit::orderfields(sArr, numkit::Value{}, keel::MutArrayRef<numkit::Value>(ordOuts, 2u), mr);
    numkit::Value fns = numkit::fieldnames(ordOuts[0], mr);
    EXPECT_EQ(numkit::cells::at(fns, 0u).toString(), "alpha");
    EXPECT_EQ(numkit::cells::at(fns, 1u).toString(), "zeta");
    EXPECT_DOUBLE_EQ(ordOuts[1].data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(ordOuts[1].data<keel::f64>()[1], 1.0);

    numkit::Value sc = numkit::struct2cell(ordOuts[0], mr);
    EXPECT_EQ(sc.dims().ndim(), 3);
    EXPECT_EQ(sc.dims().rows(), 2u);
    EXPECT_EQ(sc.dims().cols(), 1u);
    EXPECT_EQ(sc.dims().dim(2), 2u);
    EXPECT_DOUBLE_EQ(numkit::cells::at(sc, 0u).toScalar(), 99.0);
    EXPECT_DOUBLE_EQ(numkit::cells::at(sc, 1u).toScalar(), 10.0);
    EXPECT_DOUBLE_EQ(numkit::cells::at(sc, 3u).toScalar(), 20.0);

    numkit::Value roundTrip = numkit::cell2struct(sc, fns, numkit::Value::scalar(1.0, mr), mr);
    EXPECT_TRUE(numkit::structs::isArray(roundTrip));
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

    bool visited = numkit::visitRealNumericMut(a, []<class T>(keel::MutArrayRef<T> buf) {
        buf[0u] = keel::as<T>(11);
        buf[1u] = keel::as<T>(22);
        buf[2u] = keel::as<T>(33);
    });
    EXPECT_TRUE(visited);
    EXPECT_FALSE(a.sharesStorageWith(b));
    EXPECT_EQ(a.data<keel::i16>()[1u], keel::i16{22});

    const keel::ByteRef bv = a.byteView();
    EXPECT_EQ(bv.size(), 6u);
    keel::MutByteRef mbv = c.byteViewMut();
    EXPECT_EQ(mbv.size(), 6u);
    keel::mem_copy(mbv.data(), bv.data(), 6u);
    EXPECT_EQ(c.data<keel::i16>()[2u], keel::i16{33});

    numkit::Value cellVal = numkit::cells::create(1u, 1u, mr);
    EXPECT_FALSE(numkit::visitRealNumericMut(cellVal, [](auto) {}));
}

TEST(DatatypesTest, CoercionsDispatchTransformAndReductions)
{
    keel::Allocator *mr = keel::default_allocator();

    const keel::f32 sRaw[2] = {1.5f, -2.5f};
    numkit::Value sVec = numkit::fromRow(keel::ArrayRef<keel::f32>(sRaw, 2u), mr);
    numkit::Value dVec = numkit::coerce::widenSingleToDouble(sVec, mr);
    EXPECT_EQ(dVec.type(), numkit::ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(dVec.data<keel::f64>()[0], 1.5);
    EXPECT_DOUBLE_EQ(dVec.data<keel::f64>()[1], -2.5);

    numkit::Value sBack = numkit::coerce::narrowDoubleToSingle(dVec, mr);
    EXPECT_EQ(sBack.type(), numkit::ValueType::SINGLE);
    EXPECT_FLOAT_EQ(sBack.data<keel::f32>()[1], -2.5f);

    numkit::Value cz = numkit::Value::complexScalar(3.0, 0.0, mr);
    numkit::Value czDemoted = numkit::coerce::narrowComplex(cz, mr);
    EXPECT_EQ(czDemoted.type(), numkit::ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(czDemoted.toScalar(), 3.0);

    const keel::i32 iRaw[2] = {10, 20};
    numkit::Value iVec = numkit::fromRow(keel::ArrayRef<keel::i32>(iRaw, 2u), mr);
    numkit::Value asD = numkit::coerce::toDoubleValue(iVec, mr);
    EXPECT_EQ(asD.type(), numkit::ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(asD.data<keel::f64>()[0], 10.0);
    EXPECT_DOUBLE_EQ(asD.data<keel::f64>()[1], 20.0);

    numkit::Value narrowed = numkit::coerce::narrowDoubleToType(asD, numkit::ValueType::UINT8, mr);
    EXPECT_EQ(narrowed.type(), numkit::ValueType::UINT8);
    EXPECT_EQ(narrowed.data<keel::u8>()[0], keel::u8{10u});
    EXPECT_EQ(narrowed.data<keel::u8>()[1], keel::u8{20u});

    EXPECT_EQ(numkit::coerce::preservedSetOpType(numkit::ValueType::SINGLE, numkit::ValueType::DOUBLE),
              numkit::ValueType::SINGLE);
    EXPECT_EQ(numkit::coerce::preservedSetOpType(numkit::ValueType::COMPLEX_SINGLE, numkit::ValueType::DOUBLE),
              numkit::ValueType::COMPLEX_SINGLE);

    numkit::Value scaled = numkit::coerce::scaleRealOrComplexRow(asD, 2.0, mr);
    EXPECT_DOUBLE_EQ(scaled.data<keel::f64>()[0], 20.0);
    EXPECT_DOUBLE_EQ(scaled.data<keel::f64>()[1], 40.0);

    numkit::Value strCodes = numkit::coerce::toDoubleMatrixWithStringCodes(numkit::Value::fromString("AB", mr), mr);
    EXPECT_EQ(strCodes.type(), numkit::ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(strCodes.data<keel::f64>()[0], 65.0);
    EXPECT_DOUBLE_EQ(strCodes.data<keel::f64>()[1], 66.0);

    numkit::Value bcastSum = numkit::elementwiseDouble(
        asD, numkit::Value::scalar(5.0, mr),
        [](keel::f64 a, keel::f64 b) { return a + b; }, mr);
    EXPECT_DOUBLE_EQ(bcastSum.data<keel::f64>()[0], 15.0);
    EXPECT_DOUBLE_EQ(bcastSum.data<keel::f64>()[1], 25.0);

    numkit::Value mapped = numkit::mapUnaryDouble(
        asD, [](keel::f64 v) { return v * 3.0; }, mr, false);
    EXPECT_DOUBLE_EQ(mapped.data<keel::f64>()[0], 30.0);
    EXPECT_DOUBLE_EQ(mapped.data<keel::f64>()[1], 60.0);

    numkit::Value pairSum = numkit::mapSameNumelDouble(
        [](keel::f64 a, keel::f64 b) { return a + b; },
        mr, "pairSum", asD, numkit::Value::scalar(2.0, mr));
    EXPECT_DOUBLE_EQ(pairSum.data<keel::f64>()[0], 12.0);
    EXPECT_DOUBLE_EQ(pairSum.data<keel::f64>()[1], 22.0);

    numkit::Value mat = numkit::Value::matrixUninit(2u, 2u, numkit::ValueType::DOUBLE, mr);
    mat.dataMut<keel::f64>()[0] = 1.0; mat.dataMut<keel::f64>()[1] = 2.0;
    mat.dataMut<keel::f64>()[2] = 3.0; mat.dataMut<keel::f64>()[3] = 4.0;
    numkit::Value colSums = numkit::applyAlongDim(
        mat, 1,
        [](keel::usize, keel::f64 *slice, keel::usize n) {
            keel::f64 s = 0.0;
            for (keel::usize i = 0u; i < n; ++i) s += slice[i];
            return s;
        },
        mr);
    EXPECT_EQ(colSums.dims().rows(), 1u);
    EXPECT_EQ(colSums.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(colSums.data<keel::f64>()[0], 3.0);
    EXPECT_DOUBLE_EQ(colSums.data<keel::f64>()[1], 7.0);

    numkit::Value minI8 = numkit::intmin("int8", mr);
    numkit::Value absMin = numkit::absIntegerSaturate(minI8, mr);
    EXPECT_EQ(absMin.type(), numkit::ValueType::INT8);
    EXPECT_EQ(absMin.data<keel::i8>()[0], keel::Limits<keel::i8>::kMax);
}

TEST(DatatypesTest, CastsTypecastSwapbytesEqualityAndLimits)
{
    keel::Allocator *mr = keel::default_allocator();

    numkit::Value d = numkit::toDouble(numkit::Value::scalar(300.0, mr), mr);
    EXPECT_EQ(d.type(), numkit::ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(d.toScalar(), 300.0);

    numkit::Value u8 = numkit::uint8(d, mr);
    EXPECT_EQ(u8.type(), numkit::ValueType::UINT8);
    EXPECT_EQ(u8.data<keel::u8>()[0], keel::u8{255u});

    numkit::Value i32v = numkit::cast(numkit::Value::scalar(5.0, mr), "int32", mr);
    EXPECT_EQ(i32v.type(), numkit::ValueType::INT32);
    EXPECT_EQ(i32v.data<keel::i32>()[0], keel::i32{5});

    numkit::Value protoC32 = numkit::Value::complexSingleScalar(1.0f, 2.0f, mr);
    numkit::Value likeC32 = numkit::cast(
        numkit::Value::scalar(7.0, mr), numkit::Value::fromString("like", mr), protoC32, mr);
    EXPECT_EQ(likeC32.type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_FLOAT_EQ(numkit::coerce::toComplexSingle(likeC32).real(), 7.0f);
    EXPECT_FLOAT_EQ(numkit::coerce::toComplexSingle(likeC32).imag(), 0.0f);

    numkit::Value protoC64 = numkit::Value::complexScalar(1.0, 2.0, mr);
    numkit::Value likeC64 = numkit::cast(
        numkit::Value::scalar(7.0, mr), numkit::Value::fromString("like", mr), protoC64, mr);
    EXPECT_EQ(likeC64.type(), numkit::ValueType::COMPLEX);
    EXPECT_DOUBLE_EQ(numkit::coerce::toComplex(likeC64).real(), 7.0);
    EXPECT_DOUBLE_EQ(numkit::coerce::toComplex(likeC64).imag(), 0.0);

    numkit::Value u32v = numkit::Value::matrix(1u, 1u, numkit::ValueType::UINT32, mr);
    u32v.dataMut<keel::u32>()[0] = keel::u32{0x04030201u};
    numkit::Value tc = numkit::typecast(u32v, "uint8", mr);
    EXPECT_EQ(tc.type(), numkit::ValueType::UINT8);
    EXPECT_EQ(tc.numel(), 4u);

    numkit::Value u16v = numkit::Value::matrix(1u, 1u, numkit::ValueType::UINT16, mr);
    u16v.dataMut<keel::u16>()[0] = keel::u16{0x1234u};
    numkit::Value sb = numkit::swapbytes(u16v, mr);
    EXPECT_EQ(sb.data<keel::u16>()[0], keel::u16{0x3412u});

    numkit::Value nanVal = numkit::Value::scalar(keel::Limits<keel::f64>::quiet_nan(), mr);
    EXPECT_FALSE(numkit::isequal(nanVal, nanVal, mr).toBool());
    EXPECT_TRUE(numkit::isequaln(nanVal, nanVal, mr).toBool());
    EXPECT_TRUE(numkit::valuesEqual(numkit::Value::scalar(5.0, mr), i32v, false, mr));

    EXPECT_DOUBLE_EQ(numkit::eps(mr).toScalar(), keel::Limits<keel::f64>::kEpsilon);
    EXPECT_DOUBLE_EQ(numkit::epsEntry(numkit::Value{}, mr).toScalar(), keel::Limits<keel::f64>::kEpsilon);
    EXPECT_FLOAT_EQ(numkit::eps("single", mr).data<keel::f32>()[0], keel::Limits<keel::f32>::kEpsilon);
    EXPECT_DOUBLE_EQ(numkit::eps(numkit::Value::scalar(1.0, mr), mr).toScalar(), keel::ulp(1.0));
    EXPECT_DOUBLE_EQ(numkit::flintmax("double", mr).toScalar(), 9007199254740992.0);
    EXPECT_DOUBLE_EQ(numkit::realmax("double", mr).toScalar(), keel::Limits<keel::f64>::kMax);
    EXPECT_DOUBLE_EQ(numkit::realmin("double", mr).toScalar(), keel::Limits<keel::f64>::kMin);
    EXPECT_EQ(numkit::intmax("int16", mr).data<keel::i16>()[0], keel::Limits<keel::i16>::kMax);
    EXPECT_EQ(numkit::intmin("int16", mr).data<keel::i16>()[0], keel::Limits<keel::i16>::kMin);

    EXPECT_TRUE(numkit::isnumeric(d, mr).toBool());
    EXPECT_TRUE(numkit::isfloat(d, mr).toBool());
    EXPECT_TRUE(numkit::isinteger(i32v, mr).toBool());
    EXPECT_TRUE(numkit::allfinite(d, mr).toBool());
    EXPECT_TRUE(numkit::anynan(nanVal, mr).toBool());
    EXPECT_TRUE(numkit::anymissing(nanVal, mr).toBool());
    EXPECT_EQ(numkit::classOf(protoC32, mr).toString(), "single");

    const keel::f64 uRaw[3] = {1.0, 2.0, 3.0};
    numkit::Value uVec = numkit::fromRow(keel::ArrayRef<keel::f64>(uRaw, 3u), mr);
    EXPECT_TRUE(numkit::isuniform(uVec, mr).toBool());
    EXPECT_TRUE(numkit::issorted(uVec, numkit::Value::Empty, mr).toBool());
}

TEST(DatatypesTest, ContainersDictionaryAndMap)
{
    keel::Allocator *mr = keel::default_allocator();

    numkit::Value emptyDict = numkit::containers::makeDictionary(mr);
    EXPECT_TRUE(emptyDict.isObject());
    EXPECT_FALSE(numkit::containers::isconfigured(emptyDict, mr).toBool());
    EXPECT_EQ(numkit::containers::count(emptyDict), 0u);

    numkit::Value kArr = numkit::strings::array(1u, 2u, mr);
    numkit::strings::elemSet(kArr, 0u, "beta");
    numkit::strings::elemSet(kArr, 1u, "alpha");
    const keel::f64 vRaw[2] = {20.0, 10.0};
    numkit::Value vArr = numkit::fromRow(keel::ArrayRef<keel::f64>(vRaw, 2u), mr);

    numkit::Value d = numkit::containers::makeDictionary(kArr, vArr, mr);
    EXPECT_TRUE(numkit::containers::isconfigured(d, mr).toBool());
    EXPECT_EQ(numkit::containers::count(d), 2u);
    EXPECT_DOUBLE_EQ(numkit::containers::numEntries(d, mr).toScalar(), 2.0);
    EXPECT_TRUE(numkit::containers::hasKey(d, numkit::Value::fromString("alpha", mr)));
    EXPECT_FALSE(numkit::containers::hasKey(d, numkit::Value::fromString("gamma", mr)));

    numkit::Value d2 = numkit::containers::insert(
        d, numkit::Value::fromString("gamma", mr), numkit::Value::scalar(30.0, mr), mr);
    EXPECT_EQ(numkit::containers::count(d), 2u);
    EXPECT_EQ(numkit::containers::count(d2), 3u);

    EXPECT_DOUBLE_EQ(
        numkit::containers::lookup(d2, numkit::Value::fromString("gamma", mr), numkit::Value{}, mr).toScalar(),
        30.0);
    EXPECT_DOUBLE_EQ(
        numkit::containers::lookup(
            d2, numkit::Value::fromString("missing", mr), numkit::Value::scalar(-1.0, mr), mr).toScalar(),
        -1.0);
    EXPECT_ANY_THROW(
        (void)numkit::containers::lookup(d2, numkit::Value::fromString("missing", mr), numkit::Value{}, mr));

    numkit::Value d3 = numkit::containers::remove(d2, numkit::Value::fromString("beta", mr), mr);
    EXPECT_EQ(numkit::containers::count(d3), 2u);
    EXPECT_FALSE(numkit::containers::hasKey(d3, numkit::Value::fromString("beta", mr)));

    numkit::Value tblEntries = numkit::containers::entries(d3, numkit::Value::fromString("table", mr), mr);
    EXPECT_NE(numkit::tablePayloadConst(tblEntries), nullptr);
    numkit::Value cellEntries = numkit::containers::entries(d3, numkit::Value::fromString("cell", mr), mr);
    EXPECT_TRUE(cellEntries.isCell());
    EXPECT_EQ(cellEntries.dims().rows(), 2u);
    EXPECT_EQ(cellEntries.dims().cols(), 2u);

    numkit::Value mapArgs[2] = {kArr, vArr};
    numkit::Value m = numkit::containers::makeContainersMap(keel::ArrayRef<numkit::Value>(mapArgs, 2u), mr);
    numkit::Value mAlias = m;
    numkit::containers::set(mAlias, numkit::Value::fromString("gamma", mr), numkit::Value::scalar(30.0, mr));
    EXPECT_EQ(numkit::containers::count(m), 3u);
    numkit::Value mKeys = numkit::containers::keys(m, mr);
    EXPECT_TRUE(mKeys.isCell());
    EXPECT_EQ(numkit::cells::at(mKeys, 0u).toString(), "alpha");
    EXPECT_EQ(numkit::cells::at(mKeys, 1u).toString(), "beta");
    EXPECT_EQ(numkit::cells::at(mKeys, 2u).toString(), "gamma");
}

TEST(DatatypesTest, SelfChildCopyAndMoveAssignment)
{
    keel::Allocator *mr = keel::default_allocator();

    // Unique ownership (refcount == 1): copy-assigning an element of `v` onto `v`.
    numkit::Value cUnique = numkit::cells::create(1u, 1u, mr);
    numkit::cells::atMut(cUnique, 0u) = numkit::Value::scalar(42.0, mr);
    cUnique = numkit::cells::at(cUnique, 0u);
    ASSERT_TRUE(cUnique.isScalar() && cUnique.type() == numkit::ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(cUnique.toScalar(), 42.0);

    // Shared ownership (refcount == 2 -> COW detach): MutCellView / atMut detaches to refcount 1
    // right before operator= releases `cShared`, which used to destroy the source element.
    numkit::Value cShared = numkit::cells::create(1u, 1u, mr);
    numkit::cells::atMut(cShared, 0u) = numkit::Value::fromString("ok", mr);
    numkit::Value alias = cShared;
    cShared = numkit::cells::atMut(cShared, 0u);
    ASSERT_TRUE(cShared.isChar());
    EXPECT_EQ(cShared.toString(), "ok");
    ASSERT_TRUE(alias.isCell());
    EXPECT_EQ(numkit::cells::at(alias, 0u).toString(), "ok");

    // Move-assigning a child element out of `v` onto `v`.
    numkit::Value cMove = numkit::cells::create(1u, 1u, mr);
    numkit::cells::atMut(cMove, 0u) = numkit::Value::scalar(99.0, mr);
    cMove = keel::move(numkit::cells::atMut(cMove, 0u));
    ASSERT_TRUE(cMove.isScalar() && cMove.type() == numkit::ValueType::DOUBLE);
    EXPECT_DOUBLE_EQ(cMove.toScalar(), 99.0);
}

} // namespace
