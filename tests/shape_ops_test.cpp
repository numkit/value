#include <gtest/gtest.h>

#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/dims_args.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/vecdim.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/subscripts.hpp>

namespace {

using numkit::Dims;
using numkit::Value;
using numkit::ValueType;

TEST(ValueShapeOpsTest, PermuteAndIpermute3D)
{
    auto *mr = keel::default_allocator();
    Value x = Value::matrix3dUninit(2u, 3u, 4u, ValueType::DOUBLE, mr);
    keel::f64 *xd = x.dataMut<keel::f64>();
    for (keel::usize i = 0u; i < 24u; ++i)
        xd[i] = keel::as<keel::f64>(i + 1u);

    const keel::i32 order[3] = {3, 1, 2};
    Value p = numkit::permute(x, keel::ArrayRef<keel::i32>(order, 3u), mr);
    EXPECT_EQ(p.dims().rows(), 4u);
    EXPECT_EQ(p.dims().cols(), 2u);
    EXPECT_EQ(p.dims().pages(), 3u);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(p, 0u, 0u, 0u), numkit::doubleElem(x, 0u, 0u, 0u));
    EXPECT_DOUBLE_EQ(numkit::doubleElem(p, 1u, 0u, 2u), numkit::doubleElem(x, 0u, 2u, 1u));

    Value inv = numkit::ipermute(p, keel::ArrayRef<keel::i32>(order, 3u), mr);
    EXPECT_EQ(inv.dims(), x.dims());
    for (keel::usize i = 0u; i < 24u; ++i)
        EXPECT_DOUBLE_EQ(numkit::doubleElem(inv, i), numkit::doubleElem(x, i));
}

TEST(ValueShapeOpsTest, FlipAndShiftdim)
{
    auto *mr = keel::default_allocator();
    Value a = Value::matrixUninit(2u, 3u, ValueType::INT32, mr);
    keel::i32 *ad = a.dataMut<keel::i32>();
    for (keel::usize i = 0u; i < 6u; ++i)
        ad[i] = keel::as<keel::i32>(i + 1u);

    Value f1 = numkit::flip(a, 1, mr);
    EXPECT_EQ(f1.data<keel::i32>()[0], 2);
    EXPECT_EQ(f1.data<keel::i32>()[1], 1);

    Value f2 = numkit::flip(a, 2, mr);
    EXPECT_EQ(f2.data<keel::i32>()[0], 5);
    EXPECT_EQ(f2.data<keel::i32>()[4], 1);

    const keel::usize sdims[3] = {1u, 1u, 3u};
    Value s = Value::matrixND(sdims, 3, ValueType::DOUBLE, mr);
    s.dataMut<keel::f64>()[0] = 10.0;
    s.dataMut<keel::f64>()[1] = 20.0;
    s.dataMut<keel::f64>()[2] = 30.0;
    auto [shifted, k] = numkit::shiftdimAuto(s, mr);
    EXPECT_EQ(k, 2);
    EXPECT_EQ(shifted.dims().rows(), 3u);
    EXPECT_EQ(shifted.dims().cols(), 1u);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(shifted, 1u), 20.0);

    Value prep = numkit::shiftdim(shifted, -1, mr);
    EXPECT_EQ(prep.dims().ndim(), 2);
    EXPECT_EQ(prep.dims().dim(0), 1u);
    EXPECT_EQ(prep.dims().dim(1), 3u);
    EXPECT_EQ(prep.dims().dim(2), 1u);
}

TEST(ValueShapeOpsTest, StandardizeMissingAndL0Headers)
{
    auto *mr = keel::default_allocator();
    const keel::f64 raw[3] = {1.0, -99.0, 2.0};
    Value x = numkit::fromRow(keel::ArrayRef<keel::f64>(raw, 3u), mr);
    Value ind = Value::scalar(-99.0, mr);
    Value cleaned = numkit::standardizeMissing(x, ind, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(cleaned, 0u), 1.0);
    EXPECT_TRUE(keel::is_nan(numkit::doubleElem(cleaned, 1u)));
    EXPECT_DOUBLE_EQ(numkit::doubleElem(cleaned, 2u), 2.0);

    const keel::usize idx0[2] = {0u, 3u};
    Value oneBased = numkit::fromIndices0Based(keel::ArrayRef<keel::usize>(idx0, 2u), true, mr);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(oneBased, 0u), 1.0);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(oneBased, 1u), 4.0);

    Value zerosMat = numkit::createMatrix({2u, 3u, 0u}, ValueType::DOUBLE, mr);
    EXPECT_EQ(zerosMat.dims().rows(), 2u);
    EXPECT_EQ(zerosMat.dims().cols(), 3u);

    const keel::i32 vset[1] = {2};
    Value col = numkit::vecdim::collapseDims(
        Value::matrix(2u, 3u, ValueType::DOUBLE, mr),
        keel::ArrayRef<keel::i32>(vset, 1u), mr);
    EXPECT_EQ(col.dims().rows(), 2u);
    EXPECT_EQ(col.dims().cols(), 3u);
}

} // namespace
