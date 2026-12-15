#include <gtest/gtest.h>
#include <keel/memory.h>
#include <numkit/value/error.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/sparse_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>

namespace {

numkit::Value makeMat2x2(keel::f64 a0, keel::f64 a1, keel::f64 a2, keel::f64 a3, keel::Allocator *mr)
{
    numkit::Value m = numkit::Value::matrixUninit(2u, 2u, numkit::ValueType::DOUBLE, mr);
    keel::f64 *d = m.dataMut<keel::f64>();
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    return m;
}

TEST(TensorOpsTest, ConstructAndQueries)
{
    keel::Allocator *mr = keel::default_allocator();
    numkit::Value z = numkit::zeros(2u, 3u, 0u, mr);
    EXPECT_EQ(z.dims().rows(), 2u);
    EXPECT_EQ(z.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(z.data<keel::f64>()[0], 0.0);

    numkit::Value e = numkit::eye(3u, 3u, mr);
    EXPECT_DOUBLE_EQ(e.data<keel::f64>()[0], 1.0);
    EXPECT_DOUBLE_EQ(e.data<keel::f64>()[1], 0.0);
    EXPECT_DOUBLE_EQ(e.data<keel::f64>()[4], 1.0);

    numkit::Value colArgs[3] = {
        numkit::Value::scalar(1.0, mr),
        numkit::Value::scalar(2.0, mr),
        numkit::Value::scalar(5.0, mr)
    };
    numkit::Value c = numkit::colon(colArgs, mr);
    EXPECT_EQ(c.numel(), 3u);
    EXPECT_DOUBLE_EQ(c.data<keel::f64>()[1], 3.0);

    EXPECT_DOUBLE_EQ(numkit::length(z, mr).toScalar(), 3.0);
    EXPECT_DOUBLE_EQ(numkit::numel(z, mr).toScalar(), 6.0);
    EXPECT_DOUBLE_EQ(numkit::ndims(z, mr).toScalar(), 2.0);
}

TEST(TensorOpsTest, ShapePermuteCatAndSub2Ind)
{
    keel::Allocator *mr = keel::default_allocator();
    numkit::Value v = numkit::Value::matrixUninit(2u, 3u, numkit::ValueType::DOUBLE, mr);
    keel::f64 *vd = v.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < 6u; ++i) vd[i] = keel::as<keel::f64>(i + 1u);

    numkit::Value r = numkit::reshape(v, 3u, 2u, 0u, mr);
    EXPECT_EQ(r.dims().rows(), 3u);
    EXPECT_EQ(r.dims().cols(), 2u);

    const keel::i32 order[2] = {2, 1};
    numkit::Value p = numkit::permute(v, order, mr);
    EXPECT_EQ(p.dims().rows(), 3u);
    EXPECT_EQ(p.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(p.data<keel::f64>()[1], 3.0);

    numkit::Value ip = numkit::ipermute(p, order, mr);
    EXPECT_EQ(ip.dims().rows(), 2u);
    EXPECT_DOUBLE_EQ(ip.data<keel::f64>()[2], 3.0);

    numkit::Value pair[2] = {
        numkit::Value::scalar(1.0, mr),
        numkit::Value::scalar(2.0, mr)
    };
    numkit::Value h = numkit::horzcat(pair, mr);
    EXPECT_EQ(h.dims().rows(), 1u);
    EXPECT_EQ(h.dims().cols(), 2u);

    const keel::f64 sizRaw[2] = {2.0, 3.0};
    numkit::Value siz = numkit::fromRow(keel::ArrayRef<keel::f64>(sizRaw, 2u), mr);
    numkit::Value subs[2] = {
        numkit::Value::scalar(2.0, mr),
        numkit::Value::scalar(3.0, mr)
    };
    numkit::Value idx = numkit::sub2ind(siz, subs, mr);
    EXPECT_DOUBLE_EQ(idx.toScalar(), 6.0);

    auto ij = numkit::ind2sub(siz, idx, 2u, mr);
    EXPECT_DOUBLE_EQ(ij[0].toScalar(), 2.0);
    EXPECT_DOUBLE_EQ(ij[1].toScalar(), 3.0);
}

TEST(TensorOpsTest, FlipRotRepmatPadResize)
{
    keel::Allocator *mr = keel::default_allocator();
    numkit::Value v = makeMat2x2(1.0, 3.0, 2.0, 4.0, mr);
    numkit::Value lr = numkit::fliplr(v, mr);
    EXPECT_DOUBLE_EQ(lr.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(lr.data<keel::f64>()[2], 1.0);

    numkit::Value r90 = numkit::rot90(v, 1, mr);
    EXPECT_DOUBLE_EQ(r90.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(r90.data<keel::f64>()[1], 1.0);
    EXPECT_DOUBLE_EQ(r90.data<keel::f64>()[2], 4.0);
    EXPECT_DOUBLE_EQ(r90.data<keel::f64>()[3], 3.0);

    numkit::Value rep = numkit::repmat(v, 1u, 2u, mr);
    EXPECT_EQ(rep.dims().rows(), 2u);
    EXPECT_EQ(rep.dims().cols(), 4u);

    const keel::f64 vecRaw[3] = {10.0, 20.0, 30.0};
    numkit::Value vec = numkit::fromRow(keel::ArrayRef<keel::f64>(vecRaw, 3u), mr);
    numkit::Value pad = numkit::paddata(vec, 5u, 2, "right", -1.0, mr);
    EXPECT_EQ(pad.dims().cols(), 5u);
    EXPECT_DOUBLE_EQ(pad.data<keel::f64>()[4], -1.0);

    numkit::Value trm = numkit::trimdata(pad, 2u, 2, "right", mr);
    EXPECT_EQ(trm.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(trm.data<keel::f64>()[1], 20.0);

    numkit::Value colVec = numkit::fromCol(keel::ArrayRef<keel::f64>(vecRaw, 3u), mr);
    numkit::Value h = numkit::head(colVec, 2u, mr);
    EXPECT_EQ(h.dims().rows(), 2u);
    EXPECT_EQ(h.dims().cols(), 1u);
}

TEST(TensorOpsTest, SortFindAndSparse)
{
    keel::Allocator *mr = keel::default_allocator();
    const keel::f64 vecRaw[4] = {3.0, 1.0, 4.0, 2.0};
    numkit::Value vec = numkit::fromRow(keel::ArrayRef<keel::f64>(vecRaw, 4u), mr);
    auto [sv, si] = numkit::sort(vec, 2, false, numkit::NanPlace::Auto, mr);
    EXPECT_DOUBLE_EQ(sv.data<keel::f64>()[0], 1.0);
    EXPECT_DOUBLE_EQ(si.data<keel::f64>()[0], 2.0);
    EXPECT_TRUE(numkit::issorted(sv, numkit::Value::Empty, mr).toScalar() != 0.0);

    const keel::f64 colRaw[3] = {5.0, 9.0, 2.0};
    auto [tk, tki] = numkit::topkrows(
        numkit::fromCol(keel::ArrayRef<keel::f64>(colRaw, 3u), mr), 2u, {}, {}, mr);
    EXPECT_EQ(tk.dims().rows(), 2u);
    EXPECT_DOUBLE_EQ(tk.data<keel::f64>()[0], 9.0);
    EXPECT_DOUBLE_EQ(tki.data<keel::f64>()[0], 2.0);

    const keel::f64 nzRaw[4] = {0.0, 5.0, 0.0, 7.0};
    numkit::Value nzVec = numkit::fromRow(keel::ArrayRef<keel::f64>(nzRaw, 4u), mr);
    EXPECT_DOUBLE_EQ(numkit::nnz(nzVec, mr).toScalar(), 2.0);
    numkit::Value fi = numkit::find(nzVec, mr);
    EXPECT_EQ(fi.numel(), 2u);
    EXPECT_DOUBLE_EQ(fi.data<keel::f64>()[0], 2.0);

    numkit::Value d = makeMat2x2(4.0, 0.0, 0.0, 9.0, mr);
    numkit::Value spArgs[1] = {d};
    numkit::Value sp = numkit::sparse(spArgs, mr);
    EXPECT_TRUE(sp.isSparse());
    EXPECT_EQ(sp.type(), numkit::ValueType::DOUBLE);
    numkit::Value L = numkit::ichol(sp, numkit::Value(), mr);
    EXPECT_EQ(L.type(), numkit::ValueType::DOUBLE);
    numkit::Value df = numkit::full(L, mr);
    EXPECT_DOUBLE_EQ(df.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(df.data<keel::f64>()[3], 3.0);

    const keel::f64 ii[2] = {1.0, 2.0};
    const keel::f64 jj[2] = {1.0, 2.0};
    const keel::f64 vv[2] = {5.0, 7.0};
    numkit::Value tripArgs[3] = {
        numkit::fromRow(keel::ArrayRef<keel::f64>(ii, 2u), mr),
        numkit::fromRow(keel::ArrayRef<keel::f64>(jj, 2u), mr),
        numkit::fromRow(keel::ArrayRef<keel::f64>(vv, 2u), mr)
    };
    numkit::Value sp2 = numkit::sparse(tripArgs, mr);
    EXPECT_TRUE(sp2.isSparse());
    EXPECT_EQ(numkit::sparseNnz(sp2), 2u);
    EXPECT_EQ(sp2.dims().rows(), 2u);
    EXPECT_EQ(sp2.dims().cols(), 2u);
    numkit::Value sp2Full = numkit::full(sp2, mr);
    EXPECT_DOUBLE_EQ(sp2Full.data<keel::f64>()[0], 5.0);
    EXPECT_DOUBLE_EQ(sp2Full.data<keel::f64>()[3], 7.0);
}

TEST(TensorOpsTest, SortCellstrAndStringArray)
{
    keel::Allocator *mr = keel::default_allocator();

    numkit::Value c = numkit::cells::create(1u, 3u, mr);
    numkit::cells::atMut(c, 0u) = numkit::Value::fromString("pear", mr);
    numkit::cells::atMut(c, 1u) = numkit::Value::fromString("apple", mr);
    numkit::cells::atMut(c, 2u) = numkit::Value::fromString("banana", mr);
    auto [sc, ci] = numkit::sort(c, 2, false, numkit::NanPlace::Auto, mr);
    EXPECT_EQ(numkit::cells::at(sc, 0u).toString(), "apple");
    EXPECT_EQ(numkit::cells::at(sc, 1u).toString(), "banana");
    EXPECT_EQ(numkit::cells::at(sc, 2u).toString(), "pear");
    EXPECT_DOUBLE_EQ(ci.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(ci.data<keel::f64>()[1], 3.0);
    EXPECT_DOUBLE_EQ(ci.data<keel::f64>()[2], 1.0);

    numkit::Value s = numkit::strings::array(3u, 1u, mr);
    numkit::strings::elemSet(s, 0u, "zeta");
    numkit::strings::elemSet(s, 1u, "alpha");
    numkit::strings::elemSet(s, 2u, "beta");
    auto [ss, si] = numkit::sort(s, 1, true, numkit::NanPlace::Auto, mr);
    EXPECT_EQ(numkit::strings::elem(ss, 0u), "zeta");
    EXPECT_EQ(numkit::strings::elem(ss, 1u), "beta");
    EXPECT_EQ(numkit::strings::elem(ss, 2u), "alpha");
    EXPECT_DOUBLE_EQ(si.data<keel::f64>()[0], 1.0);
    EXPECT_DOUBLE_EQ(si.data<keel::f64>()[1], 3.0);
    EXPECT_DOUBLE_EQ(si.data<keel::f64>()[2], 2.0);

    numkit::Value badCell = numkit::cells::create(1u, 2u, mr);
    numkit::cells::atMut(badCell, 0u) = numkit::Value::fromString("ok", mr);
    numkit::cells::atMut(badCell, 1u) = numkit::Value::scalar(42.0, mr);
    EXPECT_THROW((void)numkit::sort(badCell, 2, false, numkit::NanPlace::Auto, mr), numkit::Error);
}

} // namespace
