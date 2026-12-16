#include <gtest/gtest.h>

#include <format>
#include <limits>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "halo/core/error.h"
#include "halo/core/log.h"

#include "bitwise.h"
#include "tokens.h"

TEST(Error, CarriesTypedCodeAndPrefix) {
    try {
        halo::throw_error(halo::ErrorCode::Model, "tensor {} missing", "blk.0.attn_q.weight");
        FAIL() << "expected throw";
    } catch (const halo::Error& e) {
        EXPECT_EQ(e.code(), halo::ErrorCode::Model);
        EXPECT_STREQ(e.what(), "MODEL_ERROR: tensor blk.0.attn_q.weight missing");
    }
}

TEST(Error, CheckMacroThrowsOnlyWhenFalse) {
    EXPECT_NO_THROW(HALO_CHECK(1 + 1 == 2, halo::ErrorCode::Config, "never"));
    EXPECT_THROW(HALO_CHECK(false, halo::ErrorCode::Config, "bad {}", 1), halo::Error);
}

TEST(Log, ParsesLevelsCaseInsensitively) {
    halo::log::Level l{};
    ASSERT_TRUE(halo::log::parse_level("warn", l));
    EXPECT_EQ(l, halo::log::Level::Warn);
    EXPECT_FALSE(halo::log::parse_level("loud", l));
}

namespace {
// A value whose formatter throws, standing in for anything that makes std::format fail at run
// time (std::bad_alloc under memory pressure, a user formatter that throws).
struct ThrowsWhenFormatted {};
}  // namespace

template <>
struct std::formatter<ThrowsWhenFormatted> {
    constexpr auto parse(std::format_parse_context& ctx) { return ctx.begin(); }
    auto format(const ThrowsWhenFormatted&, std::format_context& ctx) const -> std::format_context::iterator {
        throw std::runtime_error("formatter \"boom\"");
        return ctx.out();
    }
};

// Logging runs in destructors and noexcept paths (sqlite Connection/Transaction, GdnState::reset),
// where an escaping exception is std::terminate. A message that can't be built is dropped with a
// one-line notice instead, in the configured format.
TEST(Log, NeverThrowsAndReportsADroppedMessage) {
    // Arguments built first: constructing a std::format_string from a literal is consteval but
    // not noexcept, which would hide what logf itself promises.
    static constexpr std::format_string<ThrowsWhenFormatted> fmt = "{}";
    static constexpr std::string_view comp = "c";
    static_assert(noexcept(halo::log::logf(halo::log::Level::Error, comp, fmt, ThrowsWhenFormatted{})),
                  "halo::log::logf must be noexcept: destructors log");
    static_assert(noexcept(halo::log::write(halo::log::Level::Error, comp, comp)), "halo::log::write must be noexcept");
    halo::log::set_level(halo::log::Level::Info);

    testing::internal::CaptureStderr();
    EXPECT_NO_THROW(HALO_ERROR("autotune", "close failed: {}", ThrowsWhenFormatted{}));
    std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(err, "[ERROR] autotune: (log message dropped: formatter \"boom\")\n")
        << "text-mode notice for a message whose formatting threw";

    halo::log::set_json(true);
    testing::internal::CaptureStderr();
    EXPECT_NO_THROW(HALO_WARN("auto\"tune\n", "x {}", ThrowsWhenFormatted{}));
    err = testing::internal::GetCapturedStderr();
    halo::log::set_json(false);
    ASSERT_FALSE(err.empty()) << "json-mode notice missing";
    ASSERT_EQ(err.back(), '\n') << "json-mode notice must be one line: " << err;
    const auto j = nlohmann::json::parse(err, nullptr, /*allow_exceptions=*/false);
    ASSERT_FALSE(j.is_discarded()) << "json-mode notice is not valid JSON: " << err;
    EXPECT_EQ(j.value("level", ""), "WARN") << err;
    EXPECT_EQ(j.value("component", ""), "auto\"tune\n") << err;
    EXPECT_EQ(j.value("msg", ""), "(log message dropped: formatter \"boom\")") << err;
    EXPECT_TRUE(j.contains("ts_ms") && j["ts_ms"].is_number_integer()) << err;

    testing::internal::CaptureStderr();
    HALO_INFO("ok", "still logging {}", 1);
    EXPECT_EQ(testing::internal::GetCapturedStderr(), "[INFO] ok: still logging 1\n")
        << "a normal message after a dropped one";
}

// halo::test::bitwise (tests/unit/bitwise.h) is the bit-for-bit gate of the kernel and device tests: it must compare bit patterns (not
// values) and, on failure, say where the arrays diverge so a log is enough to start debugging.
TEST(TestUtil, BitwiseComparesBitPatternsAndNamesTheFirstDifferingFloat) {
    using halo::test::bitwise;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> a{1.0f, 0.0f, nan, 3.0f, 4.0f};

    const ::testing::AssertionResult same = bitwise(a, std::vector<float>(a));
    EXPECT_TRUE(same) << "identical arrays (incl. the same NaN) must compare equal: " << same.message();
    EXPECT_EQ(std::string(same.message()), "all 5 floats bit-identical");

    std::vector<float> b = a;
    b[1] = -0.0f;  // == 0.0f as a value, a different bit pattern
    b[4] = 5.0f;
    const ::testing::AssertionResult diff = bitwise(a, b);
    EXPECT_FALSE(diff) << "+0 vs -0 and 4 vs 5 must fail the bitwise gate";
    EXPECT_EQ(std::string(diff.message()), "2 of 5 floats differ; first at [1]: 0 (0x00000000) vs -0 (0x80000000); last at [4]; zeros 1 vs 1, non-finite 1 vs 1");

    std::vector<float> c = a;
    c[2] = -nan;  // a NaN with the sign bit set: unequal bits even though both are NaN
    EXPECT_FALSE(bitwise(a, c)) << "NaNs with different bits must fail";

    const ::testing::AssertionResult sizes = bitwise(a, std::span(a).first(4));
    EXPECT_FALSE(sizes);
    EXPECT_EQ(std::string(sizes.message()), "sizes differ: 5 vs 4");

    EXPECT_TRUE(bitwise(a.data() + 3, b.data() + 3, 1)) << "pointer form over a matching 1-float row";
    EXPECT_FALSE(bitwise(a.data() + 3, b.data() + 3, 2)) << "pointer form over a row with 4 vs 5";
}

// Q-0086: the GPU gate's bitwise flakes give wholly wrong outputs (relative L2 ~1, some exactly 1). The failure
// message must show the shape of such a diff from the log alone: where it ends, and whether a side is all zeros
// or holds NaN / Inf, since the flake does not reproduce on demand.
TEST(TestUtil, BitwiseFailureCountsZerosAndNonFiniteFloatsOfEachSide) {
    using halo::test::bitwise;
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> want{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> zeroed(6, 0.0f);
    const ::testing::AssertionResult all_zero = bitwise(zeroed, want);
    EXPECT_FALSE(all_zero) << "an all-zero output must fail against a non-zero one";
    EXPECT_EQ(std::string(all_zero.message()),
              "6 of 6 floats differ; first at [0]: 0 (0x00000000) vs 1 (0x3f800000); last at [5]; zeros 6 vs 0, non-finite 0 vs 0")
        << "the message must say the first side is all zeros and the diff spans the whole array";

    std::vector<float> tail = want;
    tail[3] = std::numeric_limits<float>::quiet_NaN();
    tail[4] = -inf;
    const ::testing::AssertionResult partial = bitwise(want, tail);
    EXPECT_FALSE(partial);
    EXPECT_EQ(std::string(partial.message()),
              "2 of 6 floats differ; first at [3]: 4 (0x40800000) vs nan (0x7fc00000); last at [4]; zeros 0 vs 0, non-finite 0 vs 2")
        << "the message must bound the diff to [3, 4] and count the second side's NaN and -Inf";
}

// Q-0086's token-level flakes (VulkanEngine.*, VulkanSpec.*) used to print two bare token vectors. same_tokens
// (tests/unit/tokens.h) must say where the generations diverge and show a one-id run, the shape all-zero
// logits leave after argmax, so the log alone tells a wholly wrong side from a late one-token drift.
TEST(TestUtil, SameTokensNamesTheFirstDivergingStepAndTheLongestOneIdRun) {
    using halo::test::same_tokens;
    const std::vector<std::int32_t> want{5, 9, 7, 3, 8, 2};

    const ::testing::AssertionResult same = same_tokens(want, want, "replay vs plain");
    EXPECT_TRUE(same) << same.message();
    EXPECT_EQ(std::string(same.message()), "all 6 tokens equal");

    const std::vector<std::int32_t> zeroed{5, 9, 0, 0, 0, 0};  // logits went all zero after step 1
    const ::testing::AssertionResult wrong = same_tokens(zeroed, want, "replay vs plain");
    EXPECT_FALSE(wrong) << "a generation that collapses to id 0 must fail";
    EXPECT_EQ(std::string(wrong.message()),
              "replay vs plain: 4 of 6 tokens differ; first at step 2: 0 vs 7; last at step 5; longest one-id run from step 2: "
              "4 x id 0 vs 1 x id 7\n  got  [5 9 0 0 0 0]\n  want [5 9 7 3 8 2]")
        << "the message must name step 2 as the first divergence and the 4-token run of id 0";

    const std::vector<std::int32_t> drift{5, 9, 7, 3, 8, 4};
    EXPECT_EQ(std::string(same_tokens(drift, want).message()),
              "1 of 6 tokens differ; first at step 5: 4 vs 2; last at step 5; longest one-id run from step 5: 1 x id 4 vs 1 x id 2"
              "\n  got  [5 9 7 3 8 4]\n  want [5 9 7 3 8 2]")
        << "a late single-token drift has no name prefix when none is given";

    const ::testing::AssertionResult shorter = same_tokens(std::span(want).first(4), want);
    EXPECT_FALSE(shorter) << "a prefix is not the whole generation";
    EXPECT_EQ(std::string(shorter.message()),
              "sizes differ: 4 vs 6; the first 4 tokens are equal; longest one-id run from step 4: none vs 1 x id 8"
              "\n  got  [5 9 7 3]\n  want [5 9 7 3 8 2]");
    EXPECT_EQ(halo::test::common_prefix(zeroed, want), 2u);
}

TEST(TestUtil, BitwiseWithANamePrefixesOnlyAFailure) {
    using halo::test::bitwise;
    const std::vector<float> a{1.0f, 2.0f};
    const std::vector<float> b{1.0f, 2.5f};
    const ::testing::AssertionResult same = bitwise(a, a, "logits");
    EXPECT_TRUE(same);
    EXPECT_EQ(std::string(same.message()), "all 2 floats bit-identical");
    const ::testing::AssertionResult diff = bitwise(a, b, "logits of seq 1");
    EXPECT_FALSE(diff) << "2 vs 2.5 must fail";
    EXPECT_EQ(std::string(diff.message()), "logits of seq 1: 1 of 2 floats differ; first at [1]: 2 (0x40000000) vs 2.5 (0x40200000); last at [1]; zeros 0 vs 0, non-finite 0 vs 0");
}
