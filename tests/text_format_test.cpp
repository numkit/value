#include <gtest/gtest.h>
#include <keel/memory.h>
#include <numkit/value/text_format.hpp>
#include <numkit/value/value.hpp>

namespace {

TEST(TextFormatTest, FormatCyclicAndSprintf)
{
    keel::Allocator *mr = keel::default_allocator();
    const keel::f64 raw[3] = {1.0, 2.5, -3.0};
    numkit::Value nums = numkit::Value::fromRow(keel::ArrayRef<keel::f64>(raw, 3u), mr);
    numkit::Value args[1] = {nums};

    keel::String s = numkit::formatCyclic("%0.2f ", args, 0u, mr);
    EXPECT_EQ(s, "1.00 2.50 -3.00 ");

    numkit::Value fmt = numkit::Value::fromString("n=%+d, s=%s", mr);
    numkit::Value spArgs[2] = {numkit::Value::scalar(42.0, mr),
                               numkit::Value::fromString("ok", mr)};
    numkit::Value res = numkit::sprintfValue(fmt, spArgs, mr);
    EXPECT_TRUE(res.isChar());
    EXPECT_EQ(res.toString(), "n=+42, s=ok");
}

TEST(TextFormatTest, FormatNegativeZeroAndSpecials)
{
    keel::Allocator *mr = keel::default_allocator();
    numkit::Value args[2] = {numkit::Value::scalar(-0.0, mr),
                               numkit::Value::scalar(255.0, mr)};
    keel::String s = numkit::formatCyclic("%g %#x", args, 0u, mr);
    EXPECT_EQ(s, "-0 0xff");

    EXPECT_EQ(numkit::countFormatSpecs("%*.*f %% %s"), 4u);
}

TEST(TextFormatTest, DispFormat)
{
    keel::Allocator *mr = keel::default_allocator();
    EXPECT_EQ(numkit::dispFormat(numkit::Value::scalar(5.0, mr)), "5\n");
    EXPECT_EQ(numkit::dispFormat(numkit::Value::fromString("abc", mr)), "abc\n");
}

TEST(TextFormatTest, ParseReadSizeAndSscanf)
{
    keel::Allocator *mr = keel::default_allocator();
    const keel::f64 szRaw[2] = {2.0, 3.0};
    numkit::SizeSpec sz = numkit::parseReadSize(
        numkit::Value::fromRow(keel::ArrayRef<keel::f64>(szRaw, 2u), mr), "sscanf");
    EXPECT_TRUE(sz.matrix());
    EXPECT_EQ(sz.rows, 2u);
    EXPECT_EQ(sz.cols, 3u);

    numkit::Value input = numkit::Value::fromString("10 20 30 40", mr);
    numkit::Value fmt = numkit::Value::fromString("%d", mr);
    const keel::f64 sz2Raw[2] = {2.0, 2.0};
    numkit::Value sizeArg = numkit::Value::fromRow(keel::ArrayRef<keel::f64>(sz2Raw, 2u), mr);
    numkit::Value inArgs[3] = {input, fmt, sizeArg};
    numkit::Value outs[3];
    numkit::sscanf(inArgs, outs, mr);

    EXPECT_EQ(outs[0].dims().rows(), 2u);
    EXPECT_EQ(outs[0].dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(outs[0].doubleData()[0], 10.0);
    EXPECT_DOUBLE_EQ(outs[0].doubleData()[3], 40.0);
    EXPECT_DOUBLE_EQ(outs[1].toScalar(), 4.0);
}

TEST(TextFormatTest, ScanfMixedTokensAndStringOutput)
{
    keel::Allocator *mr = keel::default_allocator();
    numkit::Value inputStr = numkit::Value::fromString("alpha beta", mr);
    numkit::Value fmtStr = numkit::Value::fromString("%s", mr);
    numkit::Value strArgs[2] = {inputStr, fmtStr};
    numkit::Value strOuts[2];
    numkit::sscanf(strArgs, strOuts, mr);
    EXPECT_TRUE(strOuts[0].isChar());
    EXPECT_EQ(strOuts[0].toString(), "alphabeta");
    EXPECT_DOUBLE_EQ(strOuts[1].toScalar(), 9.0);

    numkit::Value input = numkit::Value::fromString("alpha 3.5", mr);
    numkit::Value fmt = numkit::Value::fromString("%s %f", mr);
    numkit::Value inArgs[2] = {input, fmt};
    numkit::Value outs[2];
    numkit::sscanf(inArgs, outs, mr);
    EXPECT_EQ(outs[0].type(), numkit::ValueType::DOUBLE);
    EXPECT_EQ(outs[0].numel(), 6u);
    EXPECT_DOUBLE_EQ(outs[0].doubleData()[0], 97.0);
    EXPECT_DOUBLE_EQ(outs[0].doubleData()[5], 3.5);
    EXPECT_DOUBLE_EQ(outs[1].toScalar(), 6.0);
}

TEST(TextFormatTest, DisplayFormatStylesAndSpacing)
{
    keel::Allocator *mr = keel::default_allocator();
    const numkit::Value x = numkit::Value::scalar(3.141592653589793, mr);
    const numkit::Value neg = numkit::Value::scalar(-2.0, mr);
    const numkit::Value zero = numkit::Value::scalar(0.0, mr);
    const numkit::Value half = numkit::Value::scalar(0.5, mr);

    const keel::String dLong = x.formatDisplay("x", {numkit::NumericDisplayStyle::Long,
                                                      numkit::DisplayLineSpacing::Compact}, mr);
    EXPECT_TRUE(dLong.as_ref().contains("x =\n   3.14159265358979"));

    const keel::String dHex = numkit::Value::scalar(1.0, mr).formatDisplay(
        "h", {numkit::NumericDisplayStyle::Hex, numkit::DisplayLineSpacing::Compact}, mr);
    EXPECT_TRUE(dHex.as_ref().contains("3ff0000000000000"));

    const keel::String dBank = x.formatDisplay("b", {numkit::NumericDisplayStyle::Bank,
                                                      numkit::DisplayLineSpacing::Compact}, mr);
    EXPECT_TRUE(dBank.as_ref().contains("3.14"));

    const keel::String dSci = x.formatDisplay("e", {numkit::NumericDisplayStyle::ShortE,
                                                     numkit::DisplayLineSpacing::Compact}, mr);
    EXPECT_TRUE(dSci.as_ref().contains("e+00") || dSci.as_ref().contains("e+0"));

    const keel::String dRat = half.formatDisplay("r", {numkit::NumericDisplayStyle::Rat,
                                                        numkit::DisplayLineSpacing::Compact}, mr);
    EXPECT_TRUE(dRat.as_ref().contains("1/2"));

    EXPECT_TRUE(x.formatDisplay("p", {numkit::NumericDisplayStyle::Plus,
                                       numkit::DisplayLineSpacing::Compact}, mr).as_ref().contains("   +\n"));
    EXPECT_TRUE(neg.formatDisplay("p", {numkit::NumericDisplayStyle::Plus,
                                         numkit::DisplayLineSpacing::Compact}, mr).as_ref().contains("   -\n"));
    EXPECT_TRUE(zero.formatDisplay("p", {numkit::NumericDisplayStyle::Plus,
                                          numkit::DisplayLineSpacing::Compact}, mr).as_ref().contains("    \n"));

    const keel::String dLoose = numkit::Value::scalar(5.0, mr).formatDisplay(
        "v", {numkit::NumericDisplayStyle::Short, numkit::DisplayLineSpacing::Loose}, mr);
    EXPECT_EQ(dLoose, "v =\n\n   5\n\n");
}

} // namespace
