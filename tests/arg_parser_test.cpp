#include <gtest/gtest.h>

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/transform.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/string_ops.hpp>
#include <numkit/value/struct_ops.hpp>

namespace {

using numkit::Error;
using numkit::Value;
using numkit::argcheck::ArgParser;
using numkit::argcheck::EnumChoice;
using numkit::argcheck::isTextScalar;
using numkit::argcheck::optBool;
using numkit::argcheck::optCustom;
using numkit::argcheck::optEnum;
using numkit::argcheck::optFlag;
using numkit::argcheck::optInt;
using numkit::argcheck::optPair;
using numkit::argcheck::optReal;
using numkit::argcheck::optSize;
using numkit::argcheck::optString;
using numkit::argcheck::optValue;

enum class Mode {
    Fast,
    Accurate,
    Balanced,
};

constexpr EnumChoice<Mode> kModes[] = {
    {"fast", Mode::Fast},
    {"accurate", Mode::Accurate},
    {"balanced", Mode::Balanced},
};

TEST(ArgParserTest, TextScalarPredicate)
{
    auto *mr = keel::default_allocator();
    EXPECT_TRUE(isTextScalar(Value::fromString("abc", mr)));
    EXPECT_TRUE(isTextScalar(Value::fromString("", mr)));
    EXPECT_TRUE(isTextScalar(numkit::strings::scalar("abc", mr)));

    Value mat2d = Value::matrix(2u, 3u, numkit::ValueType::CHAR, mr);
    EXPECT_FALSE(isTextScalar(mat2d));

    Value emptyStr = numkit::strings::array(0u, 0u, mr);
    EXPECT_FALSE(isTextScalar(emptyStr));

    Value arrStr = numkit::strings::array(1u, 2u, mr);
    EXPECT_FALSE(isTextScalar(arrStr));

    EXPECT_FALSE(isTextScalar(Value::scalar(1.0, mr)));
    EXPECT_FALSE(isTextScalar(numkit::structs::create(mr)));
}

TEST(ArgParserTest, OptIntAndSizeValidation)
{
    auto *mr = keel::default_allocator();
    keel::i32 n = 13;
    keel::usize len = 64u;
    bool seenN = false;

    Value args[] = {
        Value::fromString("NumCoeffs", mr), Value::scalar(20.0, mr),
        numkit::strings::scalar("FFTLength", mr), Value::scalar(256.0, mr),
    };
    ArgParser p(args, "testFn", 2u);
    p.parse(
        optInt(n, "NumCoeffs", 2.0, 50.0).track(seenN).tag("BadN"),
        optSize(len, "FFTLength", 1.0)
    );
    EXPECT_EQ(n, 20);
    EXPECT_EQ(len, 256u);
    EXPECT_TRUE(seenN);

    Value badRange[] = {Value::fromString("NumCoeffs", mr), Value::scalar(1.0, mr)};
    ArgParser pBadRange(badRange, "testFn", 2u);
    try {
        pBadRange.parse(optInt(n, "NumCoeffs", 2.0).tag("BadN"));
        FAIL() << "Expected Error";
    } catch (const Error &e) {
        EXPECT_STREQ(e.identifier().c_str(), "numkit:testFn:BadN");
    }

    Value badInt[] = {Value::fromString("NumCoeffs", mr), Value::scalar(2.5, mr)};
    ArgParser pBadInt(badInt, "testFn", 2u);
    EXPECT_THROW(pBadInt.parse(optInt(n, "NumCoeffs", 2.0)), Error);

    Value badNeg[] = {Value::fromString("FFTLength", mr), Value::scalar(-4.0, mr)};
    ArgParser pBadNeg(badNeg, "testFn", 2u);
    EXPECT_THROW(pBadNeg.parse(optSize(len, "FFTLength", 1.0)), Error);
}

TEST(ArgParserTest, OptRealExclusiveAndNonFinite)
{
    auto *mr = keel::default_allocator();
    keel::f64 thresh = 0.5;
    keel::Optional<keel::f64> gain;

    Value args[] = {
        Value::fromString("Threshold", mr), Value::scalar(0.0, mr),
        Value::fromString("Gain", mr), Value::scalar(1.5, mr),
    };
    ArgParser p(args, "testFn", 2u);
    p.parse(
        optReal(thresh, "Threshold", 0.0, 1.0, true, false),
        optReal(gain, "Gain").minBound(0.0, false)
    );
    EXPECT_DOUBLE_EQ(thresh, 0.0);
    ASSERT_TRUE(gain.has_value());
    EXPECT_DOUBLE_EQ(*gain, 1.5);

    Value eqHi[] = {Value::fromString("Threshold", mr), Value::scalar(1.0, mr)};
    ArgParser pHi(eqHi, "testFn", 2u);
    EXPECT_THROW(pHi.parse(optReal(thresh, "Threshold", 0.0, 1.0, true, false)), Error);

    Value infVal[] = {
        Value::fromString("Gain", mr),
        Value::scalar(keel::Limits<keel::f64>::infinity(), mr),
    };
    ArgParser pInf(infVal, "testFn", 2u);
    EXPECT_THROW(pInf.parse(optReal(gain, "Gain")), Error);
}

TEST(ArgParserTest, OptBoolStringValueAndFlag)
{
    auto *mr = keel::default_allocator();
    bool flag = false;
    bool normalize = false;
    keel::String title;
    keel::Optional<Value> win;

    Value w = Value::matrix(4u, 1u, numkit::ValueType::DOUBLE, mr);
    Value args[] = {
        Value::fromString("Verbose", mr),
        Value::fromString("Normalize", mr), Value::logicalScalar(true, mr),
        Value::fromString("Title", mr), numkit::strings::scalar("hello", mr),
        Value::fromString("Window", mr), w,
    };
    ArgParser p(args, "testFn", 2u);
    p.parse(
        optFlag(flag, "Verbose"),
        optBool(normalize, "Normalize"),
        optString(title, "Title"),
        optValue(win, "Window")
    );
    EXPECT_TRUE(flag);
    EXPECT_TRUE(normalize);
    EXPECT_STREQ(title.c_str(), "hello");
    ASSERT_TRUE(win.has_value());
    EXPECT_EQ(win->numel(), 4u);

    Value badBool[] = {Value::fromString("Normalize", mr), Value::scalar(2.0, mr)};
    ArgParser pBadBool(badBool, "testFn", 2u);
    EXPECT_THROW(pBadBool.parse(optBool(normalize, "Normalize")), Error);

    Value badStr[] = {Value::fromString("Title", mr), Value::scalar(123.0, mr)};
    ArgParser pBadStr(badStr, "testFn", 2u);
    EXPECT_THROW(pBadStr.parse(optString(title, "Title")), Error);
}

TEST(ArgParserTest, OptEnumPrefixAliasAndExact)
{
    auto *mr = keel::default_allocator();
    keel::Optional<Mode> mode;
    bool seen = false;

    Value args[] = {Value::fromString("m", mr), Value::fromString("acc", mr)};
    ArgParser p(args, "testFn", 2u);
    p.parse(optEnum(mode, "Method", kModes).alias("m").track(seen));
    ASSERT_TRUE(mode.has_value());
    EXPECT_EQ(*mode, Mode::Accurate);
    EXPECT_TRUE(seen);

    Value noPrefixVal[] = {Value::fromString("Method", mr), Value::fromString("acc", mr)};
    ArgParser pNoPre(noPrefixVal, "testFn", 2u);
    EXPECT_THROW(pNoPre.parse(optEnum(mode, "Method", kModes).allowValuePrefix(false)), Error);
}

TEST(ArgParserTest, OptPairAndCustom)
{
    auto *mr = keel::default_allocator();
    keel::f64 lo = 50.0;
    keel::f64 hi = 400.0;
    keel::i32 norm = 2;

    Value range = Value::matrix(1u, 2u, numkit::ValueType::DOUBLE, mr);
    range.dataMut<keel::f64>()[0] = 80.0;
    range.dataMut<keel::f64>()[1] = 250.0;

    Value args[] = {
        Value::fromString("Range", mr), range,
        Value::fromString("NormType", mr), Value::scalar(1.0, mr),
    };
    ArgParser p(args, "testFn", 2u);
    p.parse(
        optPair(lo, hi, "Range").positive().ordered(),
        optCustom("NormType", [&](const Value &v, keel::i32 pos, keel::StringRef fn) {
            const keel::f64 d = numkit::argcheck::expectedReal(v, pos, "NormType", fn);
            if (d != 1.0 && d != 2.0)
                throw Error("bad norm", 0, 0, fn, "", "numkit:testFn:BadNorm");
            norm = keel::as<keel::i32>(d);
        })
    );
    EXPECT_DOUBLE_EQ(lo, 80.0);
    EXPECT_DOUBLE_EQ(hi, 250.0);
    EXPECT_EQ(norm, 1);

    Value badOrder = Value::matrix(1u, 2u, numkit::ValueType::DOUBLE, mr);
    badOrder.dataMut<keel::f64>()[0] = 300.0;
    badOrder.dataMut<keel::f64>()[1] = 100.0;
    Value argsBad[] = {Value::fromString("Range", mr), badOrder};
    ArgParser pBad(argsBad, "testFn", 2u);
    EXPECT_THROW(pBad.parse(optPair(lo, hi, "Range").positive().ordered()), Error);
}

TEST(ArgParserTest, PrefixDisambiguationAndErrors)
{
    auto *mr = keel::default_allocator();
    keel::f64 r = 0.0;
    keel::i32 rm = 0;
    keel::i32 rec = 0;

    // Exact match 'Range' must beat prefix collision with 'RangeMode'.
    Value exactArgs[] = {Value::fromString("Range", mr), Value::scalar(10.0, mr)};
    ArgParser pExact(exactArgs, "testFn", 2u);
    pExact.parse(optReal(r, "Range"), optInt(rm, "RangeMode"));
    EXPECT_DOUBLE_EQ(r, 10.0);

    // Ambiguous prefix 'R' matches Range, RangeMode, Rect.
    Value ambigArgs[] = {Value::fromString("R", mr), Value::scalar(1.0, mr)};
    ArgParser pAmbig(ambigArgs, "testFn", 2u);
    EXPECT_THROW(pAmbig.parse(optReal(r, "Range"), optInt(rm, "RangeMode"), optInt(rec, "Rect")), Error);

    // Empty key rejects cleanly (no prefix match).
    Value emptyKey[] = {Value::fromString("", mr), Value::scalar(1.0, mr)};
    ArgParser pEmpty(emptyKey, "testFn", 2u);
    EXPECT_THROW(pEmpty.parse(optReal(r, "Range")), Error);

    // Missing value rejects cleanly.
    Value oddArgs[] = {Value::fromString("Range", mr)};
    ArgParser pOdd(oddArgs, "testFn", 2u);
    EXPECT_THROW(pOdd.parse(optReal(r, "Range")), Error);

    // Non-text key rejects cleanly.
    Value numKey[] = {Value::scalar(5.0, mr), Value::scalar(1.0, mr)};
    ArgParser pNumKey(numKey, "testFn", 2u);
    EXPECT_THROW(pNumKey.parse(optReal(r, "Range")), Error);
}

TEST(ArgParserTest, StructAndPositionalSupport)
{
    auto *mr = keel::default_allocator();
    Value st = numkit::structs::create(mr);
    numkit::structs::fieldMut(st, "NumCoeffs") = Value::scalar(8.0, mr);
    numkit::structs::fieldMut(st, "Method") = Value::fromString("fast", mr);

    keel::f64 pct = 0.95;
    keel::i32 nc = 13;
    Mode mode = Mode::Balanced;

    Value args[] = {
        Value::scalar(0.85, mr),
        st,
        Value::fromString("NumCoeffs", mr), Value::scalar(12.0, mr),
    };
    ArgParser p(args, "testFn", 3u);
    EXPECT_TRUE(p.optionalPositionalReal(pct, "Threshold"));
    p.allowStruct(true).parse(
        optInt(nc, "NumCoeffs", 2.0),
        optEnum(mode, "Method", kModes)
    );
    EXPECT_DOUBLE_EQ(pct, 0.85);
    EXPECT_EQ(nc, 12);
    EXPECT_EQ(mode, Mode::Fast);
}

TEST(ArgParserTest, LeadingStructsAndRawNvPairs)
{
    auto *mr = keel::default_allocator();
    Value s1 = numkit::structs::create(mr);
    numkit::structs::fieldMut(s1, "RelTol") = Value::scalar(1e-4, mr);
    Value s2 = numkit::structs::create(mr);
    numkit::structs::fieldMut(s2, "AbsTol") = Value::scalar(1e-8, mr);

    Value args[] = {s1, s2, Value::fromString("MaxStep", mr), Value::scalar(0.1, mr)};
    ArgParser p(args, "odeset", 1u);

    Value out = numkit::structs::create(mr);
    p.consumeLeadingStructs([&](const Value &s) {
        for (const auto &fn : numkit::structs::fieldNamesInOrder(s))
            numkit::structs::fieldMut(out, fn) = numkit::structs::field(s, fn);
    });
    p.forEachRawNvPair([&](keel::StringRef k, const Value &v) {
        numkit::structs::fieldMut(out, k) = v;
    });

    EXPECT_DOUBLE_EQ(numkit::structs::field(out, "RelTol").toScalar(), 1e-4);
    EXPECT_DOUBLE_EQ(numkit::structs::field(out, "AbsTol").toScalar(), 1e-8);
    EXPECT_DOUBLE_EQ(numkit::structs::field(out, "MaxStep").toScalar(), 0.1);
}

TEST(ArgParserTest, SlotParserTrailingEnumAndMiddleUnset)
{
    using numkit::argcheck::SlotParser;
    auto *mr = keel::default_allocator();

    static constexpr EnumChoice<bool> kSymChoices[] = {
        {"symmetric", true},
        {"nonsymmetric", false},
    };
    static constexpr EnumChoice<bool> kDataTypeChoices[] = {
        {"double", false},
        {"native", true},
    };

    // Trim trailing Value() while preserving middle Value() placeholder (ifft(M, Value(), 1, "symmetric")).
    const Value unset;
    const Value dimArg = Value::scalar(1.0, mr);
    const Value symArg = Value::fromString("symmetric", mr);

    bool symmetric = false;
    keel::i32 nVal = -1;
    SlotParser s1("ifft", 2u, unset, dimArg, symArg);
    EXPECT_EQ(s1.remaining(), 3u);
    EXPECT_TRUE(s1.consumeTrailingEnum(symmetric, kSymChoices, "symflag", "badOption", false));
    EXPECT_TRUE(symmetric);
    EXPECT_EQ(s1.remaining(), 2u);
    EXPECT_FALSE(s1.optionalInt(nVal, "n"));
    EXPECT_EQ(nVal, -1);
    const Value *gotDim = s1.consumeIfPresent(false);
    EXPECT_EQ(gotDim, &dimArg);
    s1.expectEnd("badOption");

    // Trailing Value() trimmed; [] placeholder omitted when treatEmptyAsOmitted=true.
    const Value emptyArg = Value::matrix(0u, 0u, numkit::ValueType::DOUBLE, mr);
    SlotParser s2("xcorr", 2u, emptyArg, unset, unset);
    EXPECT_EQ(s2.remaining(), 1u);
    EXPECT_EQ(s2.consumeIfPresent(true), nullptr);
    s2.expectEnd();

    // Pointer identity preserved (zero-copy) + optionalInt reads integer.
    const Value yMat = Value::matrix(2u, 2u, numkit::ValueType::DOUBLE, mr);
    const Value lagArg = Value::scalar(4.0, mr);
    SlotParser s3("xcorr", 2u, yMat, lagArg, unset);
    EXPECT_EQ(s3.consumeIfPresent(true), &yMat);
    keel::i32 maxlag = -1;
    EXPECT_TRUE(s3.optionalInt(maxlag, "maxlag"));
    EXPECT_EQ(maxlag, 4);
    s3.expectEnd();

    // Invalid trailing enum rejects immediately with expected identifier.
    const Value badStr = Value::fromString("foobar", mr);
    bool nativeType = false;
    SlotParser sBadEnum("audioread", 2u, badStr, unset);
    try {
        sBadEnum.consumeTrailingEnum(nativeType, kDataTypeChoices, "dataType", "dataType");
        FAIL() << "Expected Error";
    } catch (const Error &e) {
        EXPECT_STREQ(e.identifier().c_str(), "numkit:audioread:dataType");
    }

    // Reversed order ('native', [1 10]) fails cleanly when positional slot is left unconsumed -> expectEnd.
    const Value natArg = Value::fromString("native", mr);
    const Value rangeArg = Value::matrix(1u, 2u, numkit::ValueType::DOUBLE, mr);
    SlotParser sRev("audioread", 2u, natArg, rangeArg);
    EXPECT_FALSE(sRev.consumeTrailingEnum(nativeType, kDataTypeChoices, "dataType", "dataType"));
    EXPECT_EQ(sRev.consumeIfPresent(true), &natArg);
    EXPECT_EQ(sRev.consumeIfPresent(true), &rangeArg);
    SlotParser sExcess("audioread", 2u, rangeArg, natArg);
    EXPECT_TRUE(sExcess.consumeTrailingEnum(nativeType, kDataTypeChoices, "dataType", "dataType"));
    EXPECT_THROW(sExcess.expectEnd(), Error);
}

TEST(ArgParserTest, ArgParserTrailingEnumAndExpectEnd)
{
    auto *mr = keel::default_allocator();
    Mode m = Mode::Fast;
    Value args[] = {Value::scalar(10.0, mr), Value::fromString("acc", mr)};
    ArgParser p(args, "testFn", 2u);
    EXPECT_TRUE(p.consumeTrailingEnum(m, kModes, "Mode"));
    EXPECT_EQ(m, Mode::Accurate);
    keel::f64 x = 0.0;
    EXPECT_TRUE(p.optionalPositionalReal(x, "x"));
    EXPECT_DOUBLE_EQ(x, 10.0);
    p.expectEnd();

    Value badOrder[] = {Value::fromString("acc", mr), Value::scalar(10.0, mr)};
    ArgParser pBad(badOrder, "testFn", 2u);
    EXPECT_FALSE(pBad.consumeTrailingEnum(m, kModes, "Mode"));
    EXPECT_THROW(pBad.expectEnd(), Error);
}

TEST(ArgParserTest, SlotParserOptionalSizeRealAndStrictNonEmpty)
{
    using numkit::argcheck::SlotParser;
    auto *mr = keel::default_allocator();

    const Value unset;
    const Value empty = Value::matrix(0u, 0u, numkit::ValueType::DOUBLE, mr);
    const Value tpqnV = Value::scalar(480.0, mr);
    const Value tempoV = Value::scalar(128.5, mr);

    keel::u16 tpqn = 120u;
    keel::f64 tempo = 60.0;
    SlotParser s("midiwrite", 3u, tpqnV, tempoV);
    EXPECT_TRUE(s.optionalSize(tpqn, "tpqn", 1.0, 65535.0, "tpqn", true));
    EXPECT_TRUE(s.optionalReal(tempo, "tempo", 0.0, keel::Limits<keel::f64>::infinity(),
                               false, false, "tempo", true));
    EXPECT_EQ(tpqn, 480u);
    EXPECT_DOUBLE_EQ(tempo, 128.5);
    s.expectEnd();

    // Omitted Value() uses default, while explicit [] rejects when allowEmpty = false.
    keel::i32 nc = 13;
    SlotParser sOmit("mfcc", 3u, unset);
    EXPECT_FALSE(sOmit.optionalInt(nc, "numCoeffs", 2.0, "BadN", false));
    EXPECT_EQ(nc, 13);

    SlotParser sStrict("mfcc", 3u, empty);
    EXPECT_THROW(sStrict.optionalInt(nc, "numCoeffs", 2.0, "BadN", false), Error);

    // Non-positive exclusive bound rejected by optionalReal.
    const Value zeroTempo = Value::scalar(0.0, mr);
    SlotParser sBadTempo("midiwrite", 3u, empty, zeroTempo);
    EXPECT_FALSE(sBadTempo.optionalSize(tpqn, "tpqn", 1.0, 65535.0, "tpqn", true));
    EXPECT_THROW(sBadTempo.optionalReal(tempo, "tempo", 0.0, keel::Limits<keel::f64>::infinity(),
                                        false, false, "tempo", true),
                 Error);
}

TEST(ValueHelpersTest, DimsAndStructAndArgcheckHelpers)
{
    using numkit::Dims;
    using numkit::Value;
    using numkit::argcheck::PrefixMatchStatus;

    auto *mr = keel::default_allocator();
    const Dims d(1u, 3u, 4u);
    EXPECT_EQ(d.firstNonSingletonDim(), 2);
    EXPECT_EQ(d.firstNonSingletonExtent(), 3u);
    EXPECT_EQ(d.trailingProduct(1), 12u);

    keel::usize padded[4]{};
    d.toPaddedArray(keel::MutArrayRef<keel::usize>(padded, 4u), 1u);
    EXPECT_EQ(padded[0], 1u);
    EXPECT_EQ(padded[1], 3u);
    EXPECT_EQ(padded[2], 4u);
    EXPECT_EQ(padded[3], 1u);

    const Dims dWith = d.withDim(3, 5u);
    EXPECT_EQ(dWith.ndim(), 4);
    EXPECT_EQ(dWith.dim(3), 5u);

    const keel::usize prefix[2] = {2u, 6u};
    const Dims dPref = d.withLeadingDims(keel::ArrayRef<keel::usize>(prefix, 2u));
    EXPECT_EQ(dPref.dim(0), 2u);
    EXPECT_EQ(dPref.dim(1), 6u);
    EXPECT_EQ(dPref.dim(2), 4u);

    const Dims dRep2 = d.replaceLeading2(7u, 8u);
    EXPECT_EQ(dRep2.dim(0), 7u);
    EXPECT_EQ(dRep2.dim(1), 8u);
    EXPECT_EQ(dRep2.dim(2), 4u);

    const char *const kFields[] = {"AbsTol", "MaxStep", "RelTol"};
    Value s = numkit::structs::createWithFields(keel::ArrayRef<const char *const>(kFields, 3u), Value::Empty, mr);
    EXPECT_NE(numkit::structs::tryField(s, "MaxStep"), nullptr);
    EXPECT_EQ(numkit::structs::tryField(s, "maxstep"), nullptr);
    numkit::structs::fieldMut(s, "RelTol") = Value::scalar(1e-5, mr);
    const Value *tolPtr = numkit::structs::tryFieldIgnoreCase(s, "reltol");
    ASSERT_NE(tolPtr, nullptr);
    EXPECT_DOUBLE_EQ(tolPtr->toScalar(), 1e-5);

    Value patch = numkit::structs::create(mr);
    numkit::structs::fieldMut(patch, "MaxStep") = Value::scalar(0.25, mr);
    numkit::structs::fieldMut(patch, "ExtraIgnored") = Value::scalar(99.0, mr);
    numkit::structs::mergeFields(s, patch, keel::ArrayRef<const char *const>(kFields, 3u), false);
    EXPECT_DOUBLE_EQ(numkit::structs::field(s, "MaxStep").toScalar(), 0.25);
    EXPECT_EQ(numkit::structs::tryField(s, "ExtraIgnored"), nullptr);

    keel::usize idx = 99u, sec = 99u;
    EXPECT_EQ(numkit::argcheck::resolvePrefixChoice(
                  "maxs", keel::ArrayRef<const char *const>(kFields, 3u), idx, &sec),
              PrefixMatchStatus::ExactOrUnique);
    EXPECT_EQ(idx, 1u);

    const char *const kAmb[] = {"MaxFunEvals", "MaxIter"};
    EXPECT_EQ(numkit::argcheck::resolvePrefixChoice(
                  "max", keel::ArrayRef<const char *const>(kAmb, 2u), idx, &sec),
              PrefixMatchStatus::Ambiguous);
    EXPECT_EQ(idx, 0u);
    EXPECT_EQ(sec, 1u);

    keel::Array<keel::usize> szOut;
    Value szMat = Value::matrix(1u, 3u, numkit::ValueType::DOUBLE, mr);
    szMat.dataMut<keel::f64>()[0] = 4.0;
    szMat.dataMut<keel::f64>()[1] = 2.0;
    szMat.dataMut<keel::f64>()[2] = 8.0;
    numkit::argcheck::extractPositiveSizeVector(szMat, "fftn", "numkit:fftn:badSize", szOut, mr);
    ASSERT_EQ(szOut.size(), 3u);
    EXPECT_EQ(szOut[0], 4u);
    EXPECT_EQ(szOut[1], 2u);
    EXPECT_EQ(szOut[2], 8u);
}

TEST(ValueHelpersTest, DeclarativeRequireEngineAndScalarExtractors)
{
    using namespace numkit::argcheck;
    using numkit::Error;
    using numkit::Value;
    using numkit::ValueType;

    auto *mr = keel::default_allocator();

    // toComplexScalar: real, complex, int/logical scalar, rejects non-scalar/struct
    EXPECT_EQ(Value::scalar(3.5, mr).toComplexScalar(), keel::c64(3.5, 0.0));
    EXPECT_EQ(Value::complexScalar(1.0, -2.5, mr).toComplexScalar(), keel::c64(1.0, -2.5));
    EXPECT_EQ(Value::logicalScalar(true, mr).toComplexScalar(), keel::c64(1.0, 0.0));
    Value cxMat = numkit::createComplexMatrix(2u, 2u, mr);
    EXPECT_THROW(cxMat.toComplexScalar(), Error);
    EXPECT_THROW(numkit::structs::create(mr).toComplexScalar(), Error);

    // isNonEmptyVector
    Value vecRow = Value::matrix(1u, 3u, ValueType::DOUBLE, mr);
    Value mat2 = Value::matrix(2u, 2u, ValueType::DOUBLE, mr);
    Value emptyRow = Value::matrix(1u, 0u, ValueType::DOUBLE, mr);
    EXPECT_TRUE(vecRow.isNonEmptyVector());
    EXPECT_FALSE(mat2.isNonEmptyVector());
    EXPECT_FALSE(emptyRow.isNonEmptyVector());

    // require: class gates & real/complex voice tags
    Value cpxScalar = Value::complexScalar(2.0, 1.0, mr);
    requireFloat(cpxScalar, "fn", "x", 1);
    EXPECT_THROW(requireRealFloat(cpxScalar, "fn", "x", 1), Error);
    ArgVoice stubV;
    try {
        require(cpxScalar, "fn", "x", 1, kRealFloat, Attr::ComplexUnsupported, stubV);
        FAIL();
    } catch (const Error &e) {
        EXPECT_STREQ(e.identifier().c_str(), "numkit:fn:complexUnsupported");
    }

    // geometry gates
    Value colVec = Value::matrix(3u, 1u, ValueType::SINGLE, mr);
    requireRealFloat(colVec, "fn", "w", 1, Attr::Nonempty | Attr::Column | Attr::Finite);
    EXPECT_THROW(require(vecRow, "fn", "w", 1, kFloat, Attr::Column), Error);
    EXPECT_THROW(require(colVec, "fn", "w", 1, kFloat, Attr::Row), Error);
    EXPECT_THROW(require(colVec, "fn", "w", 1, kFloat, Attr::Square), Error);
    require(mat2, "fn", "A", 1, kFloat, Attr::Matrix2D | Attr::Square);
    require2DMatrix(mat2, "fn", "A", 1);
    Value v3d = Value::matrix3d(2u, 2u, 2u, ValueType::DOUBLE, mr);
    EXPECT_THROW(require2DMatrix(v3d, "fn", "A", 1), Error);

    // O(1) integer fast paths + NaN/Inf ordering with Nonnegative | Finite
    Value u8Mat = Value::matrix(2u, 2u, ValueType::UINT8, mr);
    requireNumeric(u8Mat, "fn", "u", 1, Attr::Nonnegative | Attr::Finite | Attr::NonNan | Attr::Integer);
    Value nanNegTest = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    nanNegTest.dataMut<keel::f64>()[0] = 1.0;
    nanNegTest.dataMut<keel::f64>()[1] = keel::Limits<keel::f64>::quiet_nan();
    ArgVoice vFlux;
    vFlux.negative = "mustBeNonnegative";
    vFlux.notFinite = "mustBeFinite";
    try {
        require(nanNegTest, "spectralFlux", "f", 2, kNumericLogical, Attr::Nonnegative | Attr::Finite, vFlux);
        FAIL();
    } catch (const Error &e) {
        EXPECT_STREQ(e.identifier().c_str(), "numkit:spectralFlux:mustBeNonnegative");
    }
    nanNegTest.dataMut<keel::f64>()[1] = keel::Limits<keel::f64>::infinity();
    try {
        require(nanNegTest, "spectralFlux", "f", 2, kNumericLogical, Attr::Nonnegative | Attr::Finite, vFlux);
        FAIL();
    } catch (const Error &e) {
        EXPECT_STREQ(e.identifier().c_str(), "numkit:spectralFlux:mustBeFinite");
    }

    // expectedComplex & expectedTextScalar & requireStruct
    EXPECT_EQ(expectedComplex(cpxScalar, 3, "W", "czt", "wNotScalar"), keel::c64(2.0, 1.0));
    EXPECT_THROW(expectedComplex(vecRow, 3, "W", "czt", "wNotScalar"), Error);
    EXPECT_EQ(expectedTextScalar(Value::fromString("abc", mr), 2, "name", "odeget"), "abc");
    EXPECT_EQ(expectedTextScalar(numkit::strings::scalar("xyz", mr), 2, "name", "odeget"), "xyz");
    EXPECT_THROW(expectedTextScalar(Value::scalar(1.0, mr), 2, "name", "odeget"), Error);
    requireStruct(numkit::structs::create(mr), "odeget", "options", 1);
    EXPECT_THROW(requireStruct(Value::scalar(1.0, mr), "odeget", "options", 1), Error);
}

TEST(ValueHelpersTest, PrototypeFactoriesAndBulkBufferTransforms)
{
    using numkit::Dims;
    using numkit::Value;
    using numkit::ValueType;

    auto *mr = keel::default_allocator();

    // Value::like / Value::likeUninit preserve 3D dims and COMPLEX_SINGLE
    Value scxProto = Value::matrix3d(2u, 1u, 2u, ValueType::COMPLEX_SINGLE, mr);
    Value scxLike = Value::like(scxProto, mr);
    EXPECT_EQ(scxLike.dims(), scxProto.dims());
    EXPECT_EQ(scxLike.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_TRUE(scxLike.isComplex());
    Value scxUninit = Value::likeUninit(scxProto, mr);
    EXPECT_EQ(scxUninit.dims(), scxProto.dims());
    EXPECT_EQ(scxUninit.type(), ValueType::COMPLEX_SINGLE);

    // Value::transformTo skips callback on empties and fills non-empty buffers
    bool called = false;
    Value emptyC = Value::matrix(0u, 3u, ValueType::CHAR, mr);
    Value emptyOut = transformTo<keel::f64>(emptyC, mr, [&](keel::f64 *, keel::usize) {
        called = true;
    });
    EXPECT_FALSE(called);
    EXPECT_TRUE(emptyOut.dims() == Dims(keel::usize(0), keel::usize(3)));
    EXPECT_EQ(emptyOut.type(), ValueType::DOUBLE);

    Value charSrc = Value::fromString("AB", mr);
    Value charDoubles = transformTo<keel::f64>(charSrc, mr, [&](keel::f64 *dst, keel::usize n) {
        ASSERT_EQ(n, 2u);
        dst[0] = keel::as<keel::f64>(charSrc.data<char>()[0]);
        dst[1] = keel::as<keel::f64>(charSrc.data<char>()[1]);
    });
    EXPECT_DOUBLE_EQ(charDoubles.data<keel::f64>()[0], 65.0);
    EXPECT_DOUBLE_EQ(charDoubles.data<keel::f64>()[1], 66.0);

    // Value::tryTransformSameRealNumeric covers DOUBLE, SINGLE, INT8..UINT64
    auto addTwo = [](const auto *src, auto *dst, keel::usize n) {
        using ElemT = keel::RemoveConst<keel::RemovePointer<decltype(src)>>;
        for (keel::usize i = 0u; i < n; ++i)
            dst[i] = src[i] + ElemT{2};
    };
    const ValueType realTypes[] = {
        ValueType::DOUBLE, ValueType::SINGLE,
        ValueType::INT8,   ValueType::INT16,  ValueType::INT32,  ValueType::INT64,
        ValueType::UINT8,  ValueType::UINT16, ValueType::UINT32, ValueType::UINT64,
    };
    const keel::f64 vals[2] = {1.0, 3.0};
    for (ValueType vt : realTypes) {
        Value in = numkit::fromVector(keel::ArrayRef<keel::f64>(vals, 2u), false, vt, mr);
        Value out;
        EXPECT_TRUE(tryTransformSameRealNumeric(in, out, mr, addTwo));
        EXPECT_EQ(out.type(), vt);
        EXPECT_EQ(out.dims(), in.dims());
        EXPECT_DOUBLE_EQ(elemAsDouble(out, 0u), 3.0);
        EXPECT_DOUBLE_EQ(elemAsDouble(out, 1u), 5.0);
    }

    Value emptyI32 = Value::matrix(0u, 2u, ValueType::INT32, mr);
    Value emptyI32Out;
    bool emptyCalled = false;
    EXPECT_TRUE(tryTransformSameRealNumeric(
        emptyI32, emptyI32Out, mr,
        [&](const auto *, auto *, keel::usize) { emptyCalled = true; }));
    EXPECT_FALSE(emptyCalled);
    EXPECT_EQ(emptyI32Out.type(), ValueType::INT32);
    EXPECT_TRUE(emptyI32Out.dims() == Dims(keel::usize(0), keel::usize(2)));

    Value unused;
    EXPECT_FALSE(tryTransformSameRealNumeric(Value::complexScalar(1.0, 1.0, mr), unused, mr, addTwo));
    EXPECT_FALSE(tryTransformSameRealNumeric(Value::logicalScalar(true, mr), unused, mr, addTwo));
    EXPECT_FALSE(tryTransformSameRealNumeric(numkit::structs::create(mr), unused, mr, addTwo));

    // Value::transformByElemWidth across 1/2/4/8/16-byte elements + EMPTY
    auto reverseWidth = []<class Elem>(keel::ArrayRef<Elem> src, keel::MutArrayRef<Elem> dst) {
        for (keel::usize i = 0u; i < src.size(); ++i)
            dst[i] = src[src.size() - 1u - i];
    };
    const ValueType widthTypes[] = {
        ValueType::CHAR, ValueType::UINT16, ValueType::SINGLE, ValueType::DOUBLE,
        ValueType::COMPLEX_SINGLE, ValueType::COMPLEX
    };
    for (ValueType vt : widthTypes) {
        Value in = Value::matrix(1u, 3u, vt, mr);
        if (vt == ValueType::COMPLEX) {
            in.dataMut<keel::c64>()[0] = keel::c64(10.0, 1.0);
            in.dataMut<keel::c64>()[2] = keel::c64(30.0, 3.0);
        } else if (vt == ValueType::COMPLEX_SINGLE) {
            in.dataMut<keel::c32>()[0] = keel::c32(10.0f, 1.0f);
            in.dataMut<keel::c32>()[2] = keel::c32(30.0f, 3.0f);
        } else if (vt == ValueType::CHAR) {
            in.dataMut<char>()[0] = 'x';
            in.dataMut<char>()[2] = 'z';
        } else if (vt == ValueType::UINT16) {
            in.dataMut<keel::u16>()[0] = 10u;
            in.dataMut<keel::u16>()[2] = 30u;
        } else if (vt == ValueType::SINGLE) {
            in.dataMut<keel::f32>()[0] = 10.0f;
            in.dataMut<keel::f32>()[2] = 30.0f;
        } else {
            in.dataMut<keel::f64>()[0] = 10.0;
            in.dataMut<keel::f64>()[2] = 30.0;
        }
        Value out = transformByElemWidth(in, mr, reverseWidth);
        EXPECT_EQ(out.type(), vt);
        if (vt == ValueType::COMPLEX) {
            EXPECT_EQ(out.data<keel::c64>()[0], keel::c64(30.0, 3.0));
            EXPECT_EQ(out.data<keel::c64>()[2], keel::c64(10.0, 1.0));
        } else if (vt == ValueType::COMPLEX_SINGLE) {
            EXPECT_EQ(out.data<keel::c32>()[0], keel::c32(30.0f, 3.0f));
            EXPECT_EQ(out.data<keel::c32>()[2], keel::c32(10.0f, 1.0f));
        } else if (vt == ValueType::CHAR) {
            EXPECT_EQ(out.data<char>()[0], 'z');
            EXPECT_EQ(out.data<char>()[2], 'x');
        } else {
            EXPECT_DOUBLE_EQ(elemAsDouble(out, 0u), 30.0);
            EXPECT_DOUBLE_EQ(elemAsDouble(out, 2u), 10.0);
        }
    }
    EXPECT_TRUE(transformByElemWidth(Value::Empty, mr, reverseWidth).isEmpty());
}

TEST(ValueMatrixPrimitivesTest, EyeFromDiagDiagColAndSliceCols)
{
    using numkit::Dims;
    using numkit::ValueType;
    auto *mr = keel::default_allocator();

    // eye
    Value id0 = createEye(0u, 0u, ValueType::DOUBLE, mr);
    EXPECT_TRUE(id0.isEmpty());
    Value id1d = createEye(1u, ValueType::DOUBLE, mr);
    EXPECT_DOUBLE_EQ(id1d.toScalar(), 1.0);
    Value id1b = createEye(1u, ValueType::LOGICAL, mr);
    EXPECT_TRUE(id1b.toBool());
    Value id32 = createEye(2u, 3u, ValueType::SINGLE, mr);
    EXPECT_EQ(id32.type(), ValueType::SINGLE);
    EXPECT_FLOAT_EQ(id32.data<keel::f32>()[0], 1.0f);
    EXPECT_FLOAT_EQ(id32.data<keel::f32>()[3], 1.0f);
    EXPECT_FLOAT_EQ(id32.data<keel::f32>()[4], 0.0f);

    // fromDiag
    const keel::f64 dvals[] = {2.0, 5.0};
    Value dmat = numkit::fromDiag(keel::ArrayRef<keel::f64>(dvals, 2u), 2u, 3u, ValueType::COMPLEX, mr);
    EXPECT_EQ(dmat.type(), ValueType::COMPLEX);
    EXPECT_EQ(dmat.dims().rows(), 2u);
    EXPECT_EQ(dmat.dims().cols(), 3u);
    EXPECT_EQ(dmat.data<keel::c64>()[0], keel::c64(2.0, 0.0));
    EXPECT_EQ(dmat.data<keel::c64>()[3], keel::c64(5.0, 0.0));
    EXPECT_EQ(dmat.data<keel::c64>()[5], keel::c64(0.0, 0.0));
    Value dsq = numkit::fromDiag(keel::ArrayRef<keel::f64>(dvals, 2u), mr);
    EXPECT_DOUBLE_EQ(dsq.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(dsq.data<keel::f64>()[3], 5.0);

    // diagCol
    Value m23 = Value::matrix(2u, 3u, ValueType::COMPLEX_SINGLE, mr);
    m23.dataMut<keel::c32>()[0] = keel::c32(1.0f, 2.0f);
    m23.dataMut<keel::c32>()[3] = keel::c32(4.0f, -1.0f);
    Value dc = numkit::diagCol(m23, mr);
    EXPECT_EQ(dc.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(dc.dims().rows(), 2u);
    EXPECT_EQ(dc.dims().cols(), 1u);
    EXPECT_EQ(dc.data<keel::c32>()[0], keel::c32(1.0f, 2.0f));
    EXPECT_EQ(dc.data<keel::c32>()[1], keel::c32(4.0f, -1.0f));
    EXPECT_TRUE(numkit::diagCol(Value::matrix(0u, 3u, ValueType::DOUBLE, mr), mr).dims() == Dims(keel::usize(0), keel::usize(1)));

    // sliceCols
    Value sc = numkit::sliceCols(m23, 1u, 2u, mr);
    EXPECT_EQ(sc.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(sc.dims().rows(), 2u);
    EXPECT_EQ(sc.dims().cols(), 2u);
    EXPECT_EQ(sc.data<keel::c32>()[1], keel::c32(4.0f, -1.0f));
    EXPECT_THROW((void)numkit::sliceCols(m23, 2u, 2u, mr), Error);

    // fromDiagRect & sliceBlock
    Value rectD = numkit::fromDiagRect(keel::ArrayRef<keel::f64>(dvals, 2u), 3u, 4u, mr);
    EXPECT_EQ(rectD.dims().rows(), 3u);
    EXPECT_EQ(rectD.dims().cols(), 4u);
    EXPECT_DOUBLE_EQ(rectD.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(rectD.data<keel::f64>()[4], 5.0);
    Value blk = numkit::sliceBlock(rectD, 2u, 2u, mr);
    EXPECT_EQ(blk.dims().rows(), 2u);
    EXPECT_EQ(blk.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(blk.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(blk.data<keel::f64>()[3], 5.0);

    // convertSaturateRound
    const keel::f64 srcVals[] = {-200.6, 42.4, 300.2};
    Value srcD = numkit::fromVector(keel::ArrayRef<keel::f64>(srcVals, 3u), true, ValueType::DOUBLE, mr);
    Value satI8 = numkit::coerce::convertSaturateRound(srcD, ValueType::INT8, mr);
    EXPECT_EQ(satI8.type(), ValueType::INT8);
    EXPECT_EQ(satI8.data<keel::i8>()[0], -128);
    EXPECT_EQ(satI8.data<keel::i8>()[1], 42);
    EXPECT_EQ(satI8.data<keel::i8>()[2], 127);

    // fromPerm0 & permMatrixToRowVec1
    const keel::usize perm0[] = {2u, 0u, 1u};
    Value pvec = numkit::fromPerm0(keel::ArrayRef<keel::usize>(perm0, 3u), false, false, mr);
    EXPECT_EQ(pvec.dims().rows(), 1u);
    EXPECT_EQ(pvec.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(pvec.data<keel::f64>()[0], 3.0);
    EXPECT_DOUBLE_EQ(pvec.data<keel::f64>()[1], 1.0);
    EXPECT_DOUBLE_EQ(pvec.data<keel::f64>()[2], 2.0);
    Value pmat = numkit::fromPerm0(keel::ArrayRef<keel::usize>(perm0, 3u), true, false, mr);
    EXPECT_DOUBLE_EQ(pmat.data<keel::f64>()[2], 1.0);
    EXPECT_DOUBLE_EQ(pmat.data<keel::f64>()[3], 1.0);
    EXPECT_DOUBLE_EQ(pmat.data<keel::f64>()[7], 1.0);
    Value pback = numkit::permMatrixToRowVec1(pmat, mr);
    EXPECT_DOUBLE_EQ(pback.data<keel::f64>()[0], 2.0);
    EXPECT_DOUBLE_EQ(pback.data<keel::f64>()[1], 3.0);
    EXPECT_DOUBLE_EQ(pback.data<keel::f64>()[2], 1.0);

    // unwrapSingletonCells
    Value c1 = numkit::cells::create(1u, 1u, mr);
    numkit::cells::atMut(c1, 0u) = Value::scalar(42.0, mr);
    Value c2 = numkit::cells::create(1u, 1u, mr);
    numkit::cells::atMut(c2, 0u) = c1;
    EXPECT_DOUBLE_EQ(numkit::cells::unwrapSingletons(c2).toScalar(), 42.0);

    // cellFromGrid
    Value grid = numkit::cells::fromGrid(2u, 3u, mr, [&](keel::usize r, keel::usize c) {
        return Value::scalar(keel::as<keel::f64>(r * 10u + c), mr);
    });
    EXPECT_EQ(grid.dims().rows(), 2u);
    EXPECT_EQ(grid.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(numkit::cells::at(grid, 0u).toScalar(), 0.0);
    EXPECT_DOUBLE_EQ(numkit::cells::at(grid, 1u).toScalar(), 10.0);
    EXPECT_DOUBLE_EQ(numkit::cells::at(grid, 5u).toScalar(), 12.0);

    // indexRows & indexCols
    Value mat = Value::matrix(3u, 3u, ValueType::DOUBLE, mr);
    for (keel::usize i = 0u; i < 9u; ++i) mat.dataMut<keel::f64>()[i] = keel::as<keel::f64>(i + 1u);
    const keel::usize rIds[] = {2u, 0u};
    Value rSub = numkit::indexRows(mat, rIds, 2u, mr);
    EXPECT_EQ(rSub.dims().rows(), 2u);
    EXPECT_EQ(rSub.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(rSub.data<keel::f64>()[0], 3.0);
    EXPECT_DOUBLE_EQ(rSub.data<keel::f64>()[1], 1.0);
    const keel::usize cIds[] = {1u};
    Value cSub = numkit::indexCols(mat, cIds, 1u, mr);
    EXPECT_EQ(cSub.dims().rows(), 3u);
    EXPECT_EQ(cSub.dims().cols(), 1u);
    EXPECT_DOUBLE_EQ(cSub.data<keel::f64>()[0], 4.0);
    EXPECT_DOUBLE_EQ(cSub.data<keel::f64>()[2], 6.0);

    // fillDimsOutputs
    Value dOuts[3];
    const keel::usize dimsArr[] = {4u, 7u};
    numkit::fillDimsOutputs(keel::ArrayRef<keel::usize>(dimsArr, 2u), 3u,
                           keel::MutArrayRef<Value>(dOuts, 3u), mr);
    EXPECT_DOUBLE_EQ(dOuts[0].toScalar(), 4.0);
    EXPECT_DOUBLE_EQ(dOuts[1].toScalar(), 7.0);
    EXPECT_DOUBLE_EQ(dOuts[2].toScalar(), 1.0);

    // forEachCell
    keel::f64 sumCells = 0.0;
    numkit::cells::forEach(grid, [&](keel::usize /*idx*/, const Value &elem) { sumCells += elem.toScalar(); });
    EXPECT_DOUBLE_EQ(sumCells, 36.0);
    EXPECT_THROW(numkit::cells::forEach(mat, [&](keel::usize, const Value &) {}), Error);

    // fillOutputs
    Value fnOuts[2];
    numkit::fillOutputs(keel::MutArrayRef<Value>(fnOuts, 2u), 4u, [&](keel::usize idx) {
        return Value::scalar(keel::as<keel::f64>(idx * 3u + 1u), mr);
    });
    EXPECT_DOUBLE_EQ(fnOuts[0].toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(fnOuts[1].toScalar(), 4.0);
}

TEST(ValueApiTest, Empty3DForDimsAndTypedViews)
{
    using numkit::ValueType;
    auto *mr = keel::default_allocator();
    const numkit::Dims d3Empty(2u, 3u, 0u);
    Value vEmpty = Value::forDims(d3Empty, ValueType::DOUBLE, mr);
    EXPECT_EQ(vEmpty.dims().ndim(), 3);
    EXPECT_EQ(vEmpty.dims().rows(), 2u);
    EXPECT_EQ(vEmpty.dims().cols(), 3u);
    EXPECT_EQ(vEmpty.dims().pages(), 0u);
    EXPECT_EQ(vEmpty.numel(), 0u);

    Value vEmptyU = Value::forDimsUninit(d3Empty, ValueType::SINGLE, mr);
    EXPECT_EQ(vEmptyU.dims().ndim(), 3);
    EXPECT_EQ(vEmptyU.dims().pages(), 0u);
    EXPECT_EQ(vEmptyU.type(), ValueType::SINGLE);

    Value m = numkit::createMatrixUninitTyped<keel::f64>(2u, 2u, mr);
    m.dataMut<keel::f64>()[0] = 1.5;
    m.mutMatRef<keel::f64>()(1u, 1u) = 4.5;
    EXPECT_DOUBLE_EQ(m.data<keel::f64>()[0], 1.5);
    EXPECT_DOUBLE_EQ(m.matRef<keel::f64>()(1u, 1u), 4.5);

    Value z = numkit::createMatrixTyped<keel::c64>(1u, 2u, mr);
    EXPECT_EQ(z.type(), ValueType::COMPLEX);
    EXPECT_DOUBLE_EQ(z.data<keel::c64>()[1].real(), 0.0);

    Value v3d = Value::matrix3d(2u, 2u, 2u, ValueType::DOUBLE, mr);
    try {
        numkit::argcheck::require2DMatrix(v3d, "pinv", "A", 1, "notMatrix", "pagepinv");
        FAIL();
    } catch (const Error &e) {
        EXPECT_STREQ(e.identifier().c_str(), "numkit:pinv:notMatrix");
        EXPECT_NE(e.message().find("pagepinv"), keel::String::npos);
    }
}

TEST(ValueApiTest, OrientVectorZeroCopyAndEmptyPreserving)
{
    using numkit::ValueType;
    auto *mr = keel::default_allocator();

    Value e0 = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    EXPECT_EQ(orientVector(e0, true, mr).dims().rows(), 0u);
    EXPECT_EQ(orientVector(e0, true, mr).dims().cols(), 0u);
    Value e03 = Value::matrix(0u, 3u, ValueType::INT16, mr);
    EXPECT_EQ(orientVector(e03, false, mr).dims().rows(), 0u);
    EXPECT_EQ(orientVector(e03, false, mr).dims().cols(), 3u);

    Value sc = Value::scalar(7.5, mr);
    Value scCol = orientVector(sc, true, mr);
    EXPECT_EQ(scCol.dims().rows(), 1u);
    EXPECT_EQ(scCol.dims().cols(), 1u);
    EXPECT_DOUBLE_EQ(scCol.toScalar(), 7.5);

    Value row = Value::matrix(1u, 3u, ValueType::DOUBLE, mr);
    row.dataMut<keel::f64>()[0] = 1.0;
    row.dataMut<keel::f64>()[1] = 2.0;
    row.dataMut<keel::f64>()[2] = 3.0;
    Value asCol = orientVector(row, true, mr);
    EXPECT_EQ(asCol.dims().rows(), 3u);
    EXPECT_EQ(asCol.dims().cols(), 1u);
    EXPECT_EQ(asCol.rawData(), row.rawData());
    Value backRow = orientVector(asCol, false, mr);
    EXPECT_EQ(backRow.dims().rows(), 1u);
    EXPECT_EQ(backRow.dims().cols(), 3u);
    EXPECT_EQ(backRow.rawData(), row.rawData());

    Value mat = Value::matrix(2u, 2u, ValueType::INT16, mr);
    Value matCol = orientVector(mat, true, mr);
    EXPECT_EQ(matCol.type(), ValueType::INT16);
    EXPECT_EQ(matCol.dims().rows(), 4u);
    EXPECT_EQ(matCol.dims().cols(), 1u);

    Value cx = Value::matrix(1u, 2u, ValueType::COMPLEX, mr);
    cx.dataMut<keel::c64>()[0] = keel::c64(1.0, -2.0);
    cx.dataMut<keel::c64>()[1] = keel::c64(3.0, 4.0);
    Value cxCol = orientVector(cx, true, mr);
    EXPECT_EQ(cxCol.type(), ValueType::COMPLEX);
    EXPECT_EQ(cxCol.dims().rows(), 2u);
    EXPECT_EQ(cxCol.dims().cols(), 1u);
    EXPECT_DOUBLE_EQ(cxCol.data<keel::c64>()[1].imag(), 4.0);
}

} // namespace

