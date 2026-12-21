// Qwen4-only CPU reference operators: values worked out by hand, and agreement with the shared
// operators where the two must coincide.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "halo/backends/cpu/qwen4_ops.h"
#include "halo/core/error.h"

namespace {

using namespace halo::cpu;  // NOLINT(google-build-using-namespace)
using Cells = std::vector<std::uint32_t>;

std::vector<float> noise(std::size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (float& x : v) x = d(gen);
    return v;
}

TEST(Qwen4Ops, HcMixIsTheGatedMeanAndCombineScattersIt) {
    const std::vector<float> xn{1, 2, 3, 4};  // two streams of two
    const std::vector<float> gate{0, 0, 100, -100};
    std::vector<float> out(2);
    hc_mix(ConstRows(xn, 1, 4), ConstRows(gate, 1, 4), 2, Rows(std::span(out), 1, 2));
    EXPECT_FLOAT_EQ(out[0], (0.5f * 1 + 3) / 2);
    EXPECT_FLOAT_EQ(out[1], (0.5f * 2 + 0) / 2);
    std::vector<float> res{1, 1, 1, 1};
    const std::vector<float> block{10, 20};
    const std::vector<float> inject{0, -100};  // weights 1 and 0
    hc_combine(Rows(std::span(res), 1, 4), ConstRows(block, 1, 2), ConstRows(inject, 1, 2));
    EXPECT_FLOAT_EQ(res[0], 11);
    EXPECT_FLOAT_EQ(res[1], 21);
    EXPECT_FLOAT_EQ(res[2], 1);
    EXPECT_FLOAT_EQ(res[3], 1);
}

TEST(Qwen4Ops, QsaSelectPicksBlocksByRectifiedScoreAndKeepsTheTail) {
    // One head, D = 1: block scores are max(0, key). Blocks of 2 cells.
    const std::vector<float> keys{1, 5, -3, 4, 9};
    const std::vector<float> q{1};
    const ConstRows pooled(keys, 5, 1);
    EXPECT_EQ(qsa_select(q, pooled, 1, 2, 2, 8), (Cells{2, 3, 6, 7, 8}));   // block 4 is not complete at row 8
    EXPECT_EQ(qsa_select(q, pooled, 1, 2, 2, 9), (Cells{2, 3, 8, 9}));      // and is visible at its last cell
    EXPECT_EQ(qsa_select(q, pooled, 1, 2, 2, 4), (Cells{0, 1, 2, 3, 4}));   // within the budget: everything
    EXPECT_EQ(qsa_select(q, pooled, 1, 2, 2, 0), (Cells{0}));
    const std::vector<float> none{-1};  // every score but block 2's is 0: ties keep the lower block
    EXPECT_EQ(qsa_select(none, pooled, 1, 2, 2, 9), (Cells{0, 1, 4, 5}));
    EXPECT_THROW((void)qsa_select(q, pooled, 1, 2, 2, 11), halo::Error);
}

TEST(Qwen4Ops, AttentionOverAllCellsIsAttentionGqa) {
    const AttentionDims dims{.n_head = 4, .n_kv_head = 2, .head_dim = 8};
    constexpr std::size_t kCells = 13;
    const auto q = noise(32, 1);
    const auto k = noise(kCells * 16, 2);
    const auto v = noise(kCells * 16, 3);
    const auto kp = PagedRows::contiguous(k.data(), kCells, 16, 16);
    const auto vp = PagedRows::contiguous(v.data(), kCells, 16, 16);
    std::vector<float> dense(32);
    std::vector<float> listed(32);
    attention_gqa(dims, ConstRows(q, 1, 32), kp, vp, kCells - 1, 0.35f, Rows(std::span(dense), 1, 32));
    Cells cells(kCells);
    std::iota(cells.begin(), cells.end(), 0u);
    attention_gqa_cells(dims, q, kp, vp, cells, 0.35f, listed);
    for (std::size_t i = 0; i < 32; ++i) EXPECT_NEAR(listed[i], dense[i], 1e-6) << i;
    EXPECT_THROW(attention_gqa_cells(dims, q, kp, vp, Cells{kCells}, 1.0f, listed), halo::Error);
}

TEST(Qwen4Ops, MoeRouteRenormalizesTheTopExperts) {
    const std::vector<float> logits{std::log(1.0f), std::log(6.0f), std::log(1.0f), std::log(2.0f)};
    const auto r = moe_route(logits, 2, 0.5f);
    ASSERT_EQ(r.size(), 2u);
    EXPECT_EQ(r[0].expert, 1u);
    EXPECT_NEAR(r[0].weight, 0.375f, 1e-6);
    EXPECT_EQ(r[1].expert, 3u);
    EXPECT_NEAR(r[1].weight, 0.125f, 1e-6);
    EXPECT_EQ(moe_route(logits, 3)[0].expert, 0u);  // the tie of 0 and 2 keeps the lower index
}

TEST(Qwen4Ops, DilatedConvolutionReachesBackAndSplits) {
    constexpr std::size_t kT = 11;
    std::vector<float> impulse(kT, 0.0f);
    impulse[0] = 1.0f;
    const std::vector<float> taps{4, 3, 2, 1};  // tap 3 is the current input
    std::vector<float> hist(9, 0.0f);
    std::vector<float> out(kT);
    causal_conv1d_dilated(ConstRows(impulse, kT, 1), ConstRows(taps, 1, 4), 3, Rows(std::span(hist), 9, 1),
                          Rows(std::span(out), kT, 1));
    EXPECT_EQ(out, (std::vector<float>{1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0}));

    const auto x = noise(kT * 5, 4);
    const auto w = noise(5 * 4, 5);
    std::vector<float> h1(9 * 5, 0.0f);
    std::vector<float> h2 = h1;
    std::vector<float> whole(kT * 5);
    std::vector<float> parts(kT * 5);
    causal_conv1d_dilated(ConstRows(x, kT, 5), ConstRows(w, 5, 4), 3, Rows(std::span(h1), 9, 5), Rows(std::span(whole), kT, 5));
    for (std::size_t at = 0, n = 0; at < kT; at += n) {
        n = std::min<std::size_t>(at == 0 ? 2 : 4, kT - at);
        causal_conv1d_dilated(ConstRows(x.data() + at * 5, n, 5, 5), ConstRows(w, 5, 4), 3, Rows(std::span(h2), 9, 5),
                              Rows(parts.data() + at * 5, n, 5, 5));
    }
    EXPECT_EQ(parts, whole);
    EXPECT_EQ(h2, h1);
}

TEST(Qwen4Ops, PleGateTakesASignedSquareRoot) {
    const std::vector<float> key{2, 0, 2, 0, 0, 0};  // three streams, E = 2
    const std::vector<float> query{4, 0, -4, 0, 1, 1};
    const std::vector<float> value{1, 10};
    std::vector<float> out(6);
    ple_gate(ConstRows(key, 1, 6), ConstRows(query, 1, 6), ConstRows(value, 1, 2), Rows(std::span(out), 1, 6));
    const float m = std::sqrt(8.0f / std::sqrt(2.0f));
    EXPECT_NEAR(out[0], 1.0f / (1.0f + std::exp(-m)), 1e-6);
    EXPECT_NEAR(out[3], 10.0f / (1.0f + std::exp(m)), 1e-6);
    EXPECT_FLOAT_EQ(out[4], 0.5f);
}

}  // namespace
