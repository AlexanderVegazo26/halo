// Differential tests of the Qwen4 operators (DECISIONS D-018) against halo::cpu on the same arrays, and of the
// expert gemv against the plain gemv, which it must match bit for bit.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "cpu_kernels/reference.h"
#include "halo/backends/cpu/qwen4_ops.h"
#include "halo/backends/vulkan/ops.h"
#include "halo/core/error.h"
#include "vk_test_util.h"

namespace hv = halo::vulkan;
namespace hc = halo::cpu;
namespace ct = halo::cpu::test;
using halo::DType;
using hv::BufferView;
using hv::test::bitwise;
using hv::test::download;
using hv::test::upload;

namespace {

void expect_close(const std::vector<float>& got, const std::vector<float>& want, double rel, double abs) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double w = static_cast<double>(want[i]);
        ASSERT_NEAR(static_cast<double>(got[i]), w, rel * std::abs(w) + abs) << "element " << i;
    }
}

// Rows of a K-quant with random payload and small finite scales.
std::vector<std::uint8_t> random_blocks(DType t, std::uint64_t bytes, std::uint64_t seed) {
    const std::size_t block = t == DType::Q4_K ? 144 : t == DType::Q5_K ? 176 : 210;
    ct::Rng rng(seed);
    std::vector<std::uint8_t> b(bytes);
    const std::vector<float> r = rng.normal(bytes, 40.0f);
    for (std::size_t i = 0; i < bytes; ++i) b[i] = static_cast<std::uint8_t>(static_cast<int>(r[i]) & 0xFF);
    for (std::size_t at = 0; at < bytes; at += block) {
        const std::uint16_t d = 0x1400, m = 0x1000;  // small positive binary16 values
        std::memcpy(&b[t == DType::Q6_K ? at + 208 : at], &d, 2);
        if (t != DType::Q6_K) std::memcpy(&b[at + 2], &m, 2);
    }
    return b;
}

}  // namespace

TEST(VkQwen4, GroupedNormAndHyperConnectionsMatchTheCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    constexpr std::uint32_t T = 3, S = 4, E = 320, pad = 7;
    ct::Rng rng(11);
    const auto x = rng.normal(std::size_t{T} * S * E, 2.0f);
    const auto gate = rng.normal(x.size(), 3.0f);
    const auto w = rng.normal(std::size_t{S} * E, 1.0f);
    const auto block = rng.normal(std::size_t{T} * E, 1.0f);
    const auto inject = rng.normal(std::size_t{T} * S, 2.0f);
    std::vector<float> xn(x.size()), mix(std::size_t{T} * E), res = x;
    hc::grouped_rms_norm({x.data(), T, S * E, S * E}, S, w, 1e-6f, {xn.data(), T, S * E, S * E});
    hc::hc_mix({xn.data(), T, S * E, S * E}, {gate.data(), T, S * E, S * E}, S, {mix.data(), T, E, E});
    hc::hc_combine({res.data(), T, S * E, S * E}, {block.data(), T, E, E}, {inject.data(), T, S, S});

    const auto bx = upload<float>(ctx, x), bg = upload<float>(ctx, gate), bw = upload<float>(ctx, w);
    const auto bb = upload<float>(ctx, block), bj = upload<float>(ctx, inject), br = upload<float>(ctx, x);
    const auto bn = upload<float>(ctx, std::vector<float>(x.size()));
    // A padded output with an offset, so stride and offset handling is exercised.
    const auto bm = upload<float>(ctx, std::vector<float>(1 + std::size_t{T} * (E + pad), 99.0f));
    hv::Stream s(ctx);
    ops.grouped_rms_norm(s, bx, bw, bn, T, S, E, 1e-6f);
    ops.hc_mix(s, bn, bg, BufferView(bm, 4, 0, (E + pad) * 4), T, S, E);
    ops.hc_combine(s, br, bb, bj, T, S, E);
    s.submit_and_wait();
    expect_close(download<float>(bn, xn.size()), xn, 1e-5, 1e-7);
    expect_close(download<float>(br, res.size()), res, 1e-5, 1e-6);
    const auto padded = download<float>(bm, 1 + std::size_t{T} * (E + pad));
    std::vector<float> got;
    for (std::uint32_t t = 0; t < T; ++t) {
        const auto at = padded.begin() + 1 + static_cast<std::ptrdiff_t>(t * (E + pad));
        got.insert(got.end(), at, at + E);
        if (t + 1 < T) EXPECT_TRUE(std::all_of(at + E, at + E + pad, [](float v) { return v == 99.0f; }));
    }
    expect_close(got, mix, 1e-5, 1e-6);
}

TEST(VkQwen4, MoeRouteMatchesTheCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    constexpr std::uint32_t T = 9;
    for (const std::uint32_t n : {5u, 100u, 256u}) {
        for (const std::uint32_t k : {1u, 4u, 5u}) {
            SCOPED_TRACE("n=" + std::to_string(n) + " k=" + std::to_string(k));
            ct::Rng rng(n * 10 + k);
            auto logits = rng.normal(std::size_t{T} * n, 4.0f);
            for (std::size_t i = 0; i < n; ++i) logits[i] = static_cast<float>(i % 3);      // ties
            for (std::size_t i = 0; i < n; ++i) logits[n + i] += 500.0f;                    // exp would overflow
            const auto bl = upload<float>(ctx, logits);
            const auto br = upload<std::uint32_t>(ctx, std::vector<std::uint32_t>(std::size_t{T} * k * 2, 0xABCDu));
            hv::Stream s(ctx);
            ops.moe_route(s, bl, br, T, n, k, 0.75f);
            s.submit_and_wait();
            const auto got = download<std::uint32_t>(br, std::size_t{T} * k * 2);
            for (std::uint32_t t = 0; t < T; ++t) {
                const auto want = hc::moe_route(std::span(logits).subspan(std::size_t{t} * n, n), k, 0.75f);
                ASSERT_EQ(want.size(), k);
                for (std::uint32_t j = 0; j < k; ++j) {
                    const std::size_t o = 2 * (std::size_t{t} * k + j);
                    EXPECT_EQ(got[o], want[j].expert) << "token " << t << " slot " << j;
                    EXPECT_NEAR(std::bit_cast<float>(got[o + 1]), want[j].weight, 2e-5f * want[j].weight + 1e-30f);
                }
            }
        }
    }
    // NaN logits must still leave every written expert in range (the forward reports the NaN at the LM head).
    const std::vector<float> nan(16, std::numeric_limits<float>::quiet_NaN());
    const auto bl = upload<float>(ctx, nan);
    const auto br = upload<std::uint32_t>(ctx, std::vector<std::uint32_t>(8, 0u));
    hv::Stream s(ctx);
    ops.moe_route(s, bl, br, 1, 16, 4, 1.0f);
    s.submit_and_wait();
    const auto got = download<std::uint32_t>(br, 8);
    for (std::size_t j = 0; j < 4; ++j) EXPECT_LT(got[2 * j], 16u);
}

TEST(VkQwen4, ExpertGemvIsBitForBitThePlainGemvOfTheRoutedExperts) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    constexpr std::uint32_t kExperts = 6, kRows = 24, kCols = 512, T = 3, K = 2;
    const std::vector<std::uint32_t> experts{0, 5, 2, 3, 2, 4};  // expert 2 serves two tokens
    std::vector<std::uint32_t> routes;
    for (const std::uint32_t e : experts) routes.insert(routes.end(), {e, std::bit_cast<std::uint32_t>(0.5f)});
    const auto br = upload<std::uint32_t>(ctx, routes);
    for (const DType type : {DType::Q4_K, DType::Q5_K, DType::Q6_K}) {
        const std::uint64_t rb = hv::matvec_row_bytes(type, kCols);
        const std::uint64_t base = 34;  // an unaligned tensor start takes the byte-reader path
        for (const std::uint64_t lead : {std::uint64_t{0}, base}) {
            auto w = random_blocks(type, rb * kRows * kExperts, 77);
            w.insert(w.begin(), lead, std::uint8_t{0xEE});
            w.resize((w.size() + 7) / 4 * 4);
            const auto bw = upload<std::uint8_t>(ctx, w);
            for (const bool per_expert : {false, true}) {
                SCOPED_TRACE("type " + std::to_string(static_cast<int>(type)) + " lead " + std::to_string(lead) +
                             (per_expert ? " x per expert" : " x per token"));
                ct::Rng rng(5);
                const std::uint32_t nx = per_expert ? T * K : T;
                const auto x = rng.normal(std::size_t{nx} * kCols, 1.0f);
                const auto bx = upload<float>(ctx, x);
                const auto by = upload<float>(ctx, std::vector<float>(experts.size() * kRows));
                const auto bp = upload<float>(ctx, std::vector<float>(experts.size() * kRows));
                hv::Stream s(ctx);
                ops.gemv_experts(s, {type, BufferView(bw, lead), bx, br, by, kExperts, kRows, kCols, T, K, per_expert});
                for (std::size_t slot = 0; slot < experts.size(); ++slot) {
                    const std::size_t xr = per_expert ? slot : slot / K;
                    ops.matvec(s, type, BufferView(bw, lead + experts[slot] * kRows * rb), BufferView(bx, xr * kCols * 4),
                               BufferView(bp, slot * kRows * 4), kRows, kCols);
                }
                s.submit_and_wait();
                const auto want = download<float>(bp, experts.size() * kRows);
                EXPECT_TRUE(std::any_of(want.begin(), want.end(), [](float v) { return std::abs(v) > 1e-3f; }));
                EXPECT_TRUE(bitwise(download<float>(by, want.size()), want));
            }
        }
    }
}

TEST(VkQwen4, MoeCombineWeighsTheExpertsAndGatesTheSharedOne) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    constexpr std::uint32_t T = 3, K = 4, E = 300;
    ct::Rng rng(3);
    const auto y = rng.normal(std::size_t{T} * K * E, 1.0f), sh = rng.normal(std::size_t{T} * E, 1.0f);
    const auto gate = rng.normal(T, 1.0f), weight = rng.normal(std::size_t{T} * K, 1.0f);
    std::vector<std::uint32_t> routes;
    for (const float v : weight) routes.insert(routes.end(), {7u, std::bit_cast<std::uint32_t>(v)});
    std::vector<float> want(std::size_t{T} * E);
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t i = 0; i < E; ++i) {
            double acc = static_cast<double>(sh[t * E + i]) / (1.0 + std::exp(-static_cast<double>(gate[t])));
            for (std::size_t j = 0; j < K; ++j)
                acc += static_cast<double>(weight[t * K + j]) * static_cast<double>(y[(t * K + j) * E + i]);
            want[t * E + i] = static_cast<float>(acc);
        }
    const auto br = upload<std::uint32_t>(ctx, routes);
    const auto by = upload<float>(ctx, y), bs = upload<float>(ctx, sh), bg = upload<float>(ctx, gate);
    const auto bo = upload<float>(ctx, std::vector<float>(want.size()));
    hv::Stream s(ctx);
    ops.moe_combine(s, br, by, bs, bg, bo, T, K, E);
    s.submit_and_wait();
    expect_close(download<float>(bo, want.size()), want, 1e-5, 2e-6);
}

TEST(VkQwen4, RejectsBadArguments) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const auto b = upload<float>(ctx, std::vector<float>(4096));
    const auto o = upload<float>(ctx, std::vector<float>(4096));
    hv::Stream s(ctx);
    EXPECT_THROW(ops.moe_route(s, b, o, 1, 8, 9, 1.0f), halo::Error);     // k > n
    EXPECT_THROW(ops.moe_route(s, b, o, 1, 1024, 8, 1.0f), halo::Error);  // more experts than a workgroup
    EXPECT_THROW(ops.moe_route(s, b, b, 1, 8, 2, 1.0f), halo::Error);     // aliasing
    EXPECT_THROW(ops.hc_mix(s, b, b, b, 1, 4, 8), halo::Error);
    EXPECT_THROW(ops.hc_combine(s, b, o, o, 1, 4, 2048), halo::Error);    // too small
    EXPECT_THROW(ops.gemv_experts(s, {DType::F32, b, b, b, o, 2, 2, 256, 1, 1, false}), halo::Error);
}
