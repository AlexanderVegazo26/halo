// Batched GEMV, LM head (logits GEMV + argmax) and TOP_K of the Vulkan backend (WS-F2 V3),
// differentially tested against halo::cpu / halo::tensor on the same inputs (TRD §30; code
// review M-2). Verified on lavapipe only (DECISIONS D-001).
//
//  - GEMV: y[t] vs cpu::matmul (T rows) under the matvec bound of test_vk_ops.cpp
//      |vk - cpu| <= (s(cols, WG) + s(cols, 8)) * sum_c |W[r,c] x[t][c]|,
//      s(n, w) = (ceil(n / w) + log2 w + 4) u
//    and, bitwise, vector t of a batch == a separate n_vec = 1 matvec of x[t] (the batch does not
//    change the arithmetic).
//  - LM head: logits bitwise == gemv; the argmax index and value bitwise == cpu::argmax on those
//    same logits; and vs the CPU's own logits, the chosen row is a CPU maximum up to the GEMV
//    bound (a near-tie may legitimately pick another row). NaN -> read_argmax throws, as
//    cpu::matmul_argmax.
//  - TOP_K: only comparisons, so ids and values must be BIT-IDENTICAL to cpu::top_k (duplicates,
//    +-0, -inf included); NaN -> k_status_nan, as cpu::top_k throws.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "halo/backends/cpu/ops.h"
#include "halo/backends/cpu/weight_matrix.h"
#include "halo/backends/vulkan/ops.h"
#include "halo/core/error.h"
#include "halo/tensor/fp16.h"
#include "halo/tensor/quant.h"
#include "halo/tensor/repack.h"
#include "reference.h"
#include "vk_test_util.h"

namespace hv = halo::vulkan;
namespace hc = halo::cpu;
namespace ref = halo::vulkan::ref;
using hv::test::bitwise;
using hv::test::same_bits;
using hv::test::download;
using hv::test::upload;

namespace {

constexpr std::uint32_t k_cpu_lanes = 8;
constexpr double k_floor = 1e-37;

double sum_factor(std::uint32_t n, std::uint32_t wg) {
    return (std::ceil(double(n) / wg) + std::log2(double(wg)) + 4.0) * ref::k_u;
}

const char* tname(ref::WType t) {
    switch (t) {
        case ref::WType::F32: return "F32";
        case ref::WType::Q8_0: return "Q8_0";
        case ref::WType::Q4_K: return "Q4_K";
        case ref::WType::Q5_K: return "Q5_K";
        case ref::WType::Q6_K: return "Q6_K";
        case ref::WType::IQ4_XS: return "IQ4_XS";
        case ref::WType::IQ4_NL: return "IQ4_NL";
        case ref::WType::Q3_K: return "Q3_K";
        case ref::WType::IQ3_S: return "IQ3_S";
    }
    return "?";
}

hc::WeightMatrix weight_matrix(const ref::Weights& w, ref::WType t, std::uint32_t rows, std::uint32_t cols) {
    if (t == ref::WType::F32) return hc::WeightMatrix::dense(hc::ConstRows(w.deq.data(), rows, cols, cols));
    const std::size_t rb = halo::tensor::row_bytes(ref::dtype(t), cols);
    return hc::WeightMatrix::dequantized(rows, cols, [&w, t, rb, cols](std::size_t first, std::size_t n,
                                                                       std::span<float> out) {
        for (std::size_t r = 0; r < n; ++r) {
            halo::tensor::dequantize_row(ref::dtype(t), std::as_bytes(std::span(w.bytes)).data() + (first + r) * rb,
                                         out.data() + r * cols, cols);
        }
    });
}

}  // namespace

// ---------------------------------------------------------------- batched GEMV

TEST(VkHead, GemvBatchedMatchesCpuMatmulAndEqualsPerVectorMatvecBitwise) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    // Both reductions: the shared-memory tree (default) and subgroupAdd (OpsOptions::subgroup_reduce,
    // next.md step 1). Each must hold the CPU bound AND keep a batch row bitwise its own n_vec = 1 matvec,
    // which MTP verify (R > 1) vs plain decode (R = 1) relies on for identical greedy output.
    for (const bool sg : {false, true}) {
        hv::Ops ops(ctx, hv::OpsOptions{.subgroup_reduce = sg});
        if (sg && !ops.subgroup_reduce()) {
            std::cout << "[vk-head] subgroupAdd matvec unsupported on this device: tree only\n";
            continue;
        }
        SCOPED_TRACE(sg ? "subgroupAdd reduction" : "tree reduction");
        const std::uint32_t wg = ops.options().reduce_workgroup;
        for (const ref::WType t : {ref::WType::F32, ref::WType::Q8_0, ref::WType::Q4_K, ref::WType::Q5_K,
                                   ref::WType::Q6_K, ref::WType::IQ4_XS, ref::WType::IQ4_NL, ref::WType::Q3_K,
                                   ref::WType::IQ3_S}) {
            for (const std::uint32_t n_vec : {1u, 3u, 8u, 11u, 17u}) {
                SCOPED_TRACE(std::string(tname(t)) + " n_vec " + std::to_string(n_vec));
                const std::uint32_t rows = 37, cols = t == ref::WType::F32 ? 300 : 512;
                std::mt19937 rng(static_cast<unsigned>(t) * 100 + n_vec);
                const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
                // x: n_vec vectors with a row stride > cols, at a lead of 3 floats; y likewise.
                const std::uint32_t xs = cols + 5, ys = rows + 3, lead = 3;
                std::vector<float> xbuf(lead + std::size_t{n_vec} * xs, 1e30f);
                std::vector<float> xd(std::size_t{n_vec} * cols);  // dense copy for the CPU
                for (std::uint32_t v = 0; v < n_vec; ++v) {
                    const auto xv = ref::random_vec(cols, rng);
                    std::copy(xv.begin(), xv.end(), xbuf.begin() + lead + std::size_t{v} * xs);
                    std::copy(xv.begin(), xv.end(), xd.begin() + std::size_t{v} * cols);
                }
                std::vector<float> ycpu(std::size_t{n_vec} * rows);
                hc::matmul(hc::ConstRows(xd.data(), n_vec, cols, cols), weight_matrix(w, t, rows, cols),
                           hc::Rows(ycpu.data(), n_vec, rows, rows));

                hv::Buffer bw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
                hv::Buffer bx = upload(ctx, std::span<const float>(xbuf));
                const std::vector<float> yinit(lead + std::size_t{n_vec} * ys, -7.0f);
                hv::Buffer by = upload(ctx, std::span<const float>(yinit), hv::MemoryUsage::HostCached);
                hv::Buffer by1 = hv::Buffer::create(ctx, std::uint64_t{n_vec} * rows * 4, hv::MemoryUsage::HostCached);
                hv::Stream s(ctx);
                hv::GemvArgs g;
                g.wtype = ref::dtype(t);
                g.w = bw;
                g.x = hv::BufferView(bx, lead * 4, 0, xs * 4);
                g.y = hv::BufferView(by, lead * 4, 0, ys * 4);
                g.rows = rows;
                g.cols = cols;
                g.n_vec = n_vec;
                ops.gemv(s, g);
                for (std::uint32_t v = 0; v < n_vec; ++v) {  // the same vectors one at a time
                    ops.matvec(s, ref::dtype(t), bw, hv::BufferView(bx, (lead + std::uint64_t{v} * xs) * 4, cols * 4),
                               hv::BufferView(by1, std::uint64_t{v} * rows * 4, rows * 4), rows, cols);
                }
                s.submit_and_wait();
                const auto yb = download<float>(by, yinit.size());
                const auto y1 = download<float>(by1, std::size_t{n_vec} * rows);
                const double f = sum_factor(cols, wg) + sum_factor(cols, k_cpu_lanes);
                double worst = 0;
                for (std::uint32_t v = 0; v < n_vec; ++v) {
                    const float* got = yb.data() + lead + std::size_t{v} * ys;
                    EXPECT_TRUE(bitwise(std::span(got, rows), std::span(y1.data() + std::size_t{v} * rows, rows)))
                        << "vector " << v << " of the batch != its own matvec";
                    for (std::uint32_t r = 0; r < ys - rows; ++r) EXPECT_EQ(got[rows + r], -7.0f) << "gap written";
                    const float* xv = xd.data() + std::size_t{v} * cols;
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        double scale = 0;
                        for (std::uint32_t c = 0; c < cols; ++c)
                            scale += double(w.mag[std::size_t{r} * cols + c]) * std::fabs(double(xv[c]));
                        const double d = std::fabs(double(got[r]) - double(ycpu[std::size_t{v} * rows + r]));
                        const double b = f * scale + k_floor;
                        worst = std::max(worst, d / b);
                        EXPECT_LE(d, b) << "v " << v << " r " << r;
                    }
                }
                std::cout << "[vk-head] gemv" << (sg ? "(sg) " : " ") << tname(t) << " n_vec " << n_vec
                          << ": worst |vk-cpu|/bound = " << worst << "\n";
            }
        }
    }
}

TEST(VkHead, GemvSubgroupReduceRunsTheSgShaderForEverySwarType) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    // next.md step 1: with subgroup_reduce on, every type on a SWAR main (the 27B's Q4_K / Q5_K / Q6_K /
    // IQ4_XS trunk AND its IQ4_NL / Q3_K / IQ3_S tensors) runs the matvec_<type>_sg shader. The test above
    // checks the CPU bound and batch == single, which the tree shader passes too; this one proves the _sg
    // shader ran: its subgroupAdd order differs from the halving tree, so some output's bits differ (on RADV
    // ~2/3 of the outputs do). A driver whose subgroupAdd adds in exactly the tree's order would fail this
    // without a routing bug; check the "outputs differ" lines of the other types before blaming ops.cpp.
    hv::Ops tree(ctx, hv::OpsOptions{.subgroup_reduce = false});
    hv::Ops sg(ctx, hv::OpsOptions{.subgroup_reduce = true});
    if (!sg.subgroup_reduce()) GTEST_SKIP() << "subgroupAdd matvec unsupported on this device";
    for (const ref::WType t : {ref::WType::Q4_K, ref::WType::Q5_K, ref::WType::Q6_K, ref::WType::IQ4_XS,
                               ref::WType::IQ4_NL, ref::WType::Q3_K, ref::WType::IQ3_S}) {
        for (const std::uint32_t n_vec : {1u, 8u}) {
            SCOPED_TRACE(std::string(tname(t)) + " n_vec " + std::to_string(n_vec));
            const std::uint32_t rows = 37, cols = 2048;
            std::mt19937 rng(static_cast<unsigned>(t) * 7 + n_vec);
            const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
            std::vector<float> xs;
            for (std::uint32_t v = 0; v < n_vec; ++v) {
                const auto xv = ref::random_vec(cols, rng);
                xs.insert(xs.end(), xv.begin(), xv.end());
            }
            hv::Buffer bw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
            hv::Buffer bx = upload(ctx, std::span<const float>(xs));
            const std::size_t n_out = std::size_t{n_vec} * rows;
            hv::Buffer by_tree = hv::Buffer::create(ctx, n_out * 4, hv::MemoryUsage::HostCached);
            hv::Buffer by_sg = hv::Buffer::create(ctx, n_out * 4, hv::MemoryUsage::HostCached);
            hv::Stream s(ctx);
            hv::GemvArgs g{ref::dtype(t), bw, hv::BufferView(bx, 0, 0, cols * 4),
                           hv::BufferView(by_tree, 0, 0, rows * 4), rows, cols, n_vec};
            tree.gemv(s, g);
            g.y = hv::BufferView(by_sg, 0, 0, rows * 4);
            sg.gemv(s, g);
            s.submit_and_wait();
            const auto yt = download<float>(by_tree, n_out);
            const auto ys = download<float>(by_sg, n_out);
            std::size_t differ = 0;
            for (std::size_t i = 0; i < n_out; ++i) differ += same_bits(yt[i], ys[i]) ? 0 : 1;
            EXPECT_GT(differ, 0u) << tname(t) << ": all " << n_out
                                  << " outputs with subgroup_reduce on are bitwise the tree shader's, so the "
                                     "matvec_<type>_sg shader did not run for this type (ops.cpp sg_reduce)";
            std::cout << "[vk-head] gemv(sg) " << tname(t) << " n_vec " << n_vec << ": " << differ << " of "
                      << n_out << " outputs differ from the tree in the last bits\n";
        }
    }
}

TEST(VkHead, GemvValidation) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    hv::Buffer w = hv::Buffer::create(ctx, 4 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer x = hv::Buffer::create(ctx, 3 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer y = hv::Buffer::create(ctx, 3 * 4 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx);
    hv::GemvArgs g{halo::DType::F32, w, x, y, 4, 64, 3};
    EXPECT_NO_THROW(ops.gemv(s, g));
    g.n_vec = 4;  // x and y too small
    EXPECT_THROW(ops.gemv(s, g), halo::Error);
    g.n_vec = 3;
    g.y = hv::BufferView(x, 0, 3 * 4 * 4);  // y overlaps x
    EXPECT_THROW(ops.gemv(s, g), halo::Error);
    g = hv::GemvArgs{halo::DType::Q4_0, w, x, y, 4, 64, 3};
    EXPECT_THROW(ops.gemv(s, g), halo::Error);
    g = hv::GemvArgs{halo::DType::F32, w, x, y, 4, 64, 0};
    EXPECT_THROW(ops.gemv(s, g), halo::Error);
    s.submit_and_wait();
}

// ---------------------------------------------------------------- LM head

TEST(VkHead, LmHeadArgmaxMatchesCpuOnTheSameLogitsAndCpuMatmulArgmax) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const std::uint32_t wg = ops.options().reduce_workgroup;
    for (const ref::WType t : {ref::WType::Q6_K, ref::WType::Q4_K, ref::WType::F32}) {
        for (const bool logits_out : {true, false}) {
            SCOPED_TRACE(std::string(tname(t)) + (logits_out ? " logits in y" : " logits in workspace"));
            const std::uint32_t rows = 5000, cols = 512, n_vec = 3;
            std::mt19937 rng(static_cast<unsigned>(t) + (logits_out ? 50u : 60u));
            const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
            std::vector<float> x;
            for (std::uint32_t v = 0; v < n_vec; ++v) {
                const auto xv = ref::random_vec(cols, rng);
                x.insert(x.end(), xv.begin(), xv.end());
            }
            const hc::WeightMatrix wm = weight_matrix(w, t, rows, cols);
            std::vector<float> ycpu(std::size_t{n_vec} * rows);
            hc::matmul(hc::ConstRows(x.data(), n_vec, cols, cols), wm, hc::Rows(ycpu.data(), n_vec, rows, rows));

            hv::Buffer bw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
            hv::Buffer bx = upload(ctx, std::span<const float>(x));
            hv::Buffer by = hv::Buffer::create(ctx, std::uint64_t{n_vec} * rows * 4, hv::MemoryUsage::HostCached);
            hv::Buffer bref = hv::Buffer::create(ctx, std::uint64_t{n_vec} * rows * 4, hv::MemoryUsage::HostCached);
            const std::uint64_t ws_bytes = ops.lm_head_workspace_bytes(rows, n_vec, !logits_out);
            hv::Buffer bws = hv::Buffer::create(ctx, ws_bytes + 8, hv::MemoryUsage::DeviceLocal);
            hv::Buffer bres = hv::Buffer::create(ctx, 4 + n_vec * hv::k_argmax_result_bytes, hv::MemoryUsage::HostCached);
            hv::LmHeadArgs a;
            a.gemv = hv::GemvArgs{ref::dtype(t), bw, bx, logits_out ? hv::BufferView(by) : hv::BufferView(), rows, cols,
                                  n_vec};
            a.workspace = hv::BufferView(bws, 8, ws_bytes);
            a.result = hv::BufferView(bres, 4, n_vec * hv::k_argmax_result_bytes);
            hv::Stream s(ctx);
            ops.lm_head(s, a);
            ops.gemv(s, hv::GemvArgs{ref::dtype(t), bw, bx, bref, rows, cols, n_vec});
            s.submit_and_wait();
            const auto logits = download<float>(bref, std::size_t{n_vec} * rows);
            if (logits_out) EXPECT_TRUE(bitwise(download<float>(by, logits.size()), logits)) << "logits != gemv";
            const double f = sum_factor(cols, wg) + sum_factor(cols, k_cpu_lanes);
            for (std::uint32_t v = 0; v < n_vec; ++v) {
                const hv::ArgmaxResult r = hv::read_argmax(bres, 4 + std::uint64_t{v} * hv::k_argmax_result_bytes);
                const std::span<const float> lv(logits.data() + std::size_t{v} * rows, rows);
                const hc::TopKEntry c = hc::argmax(lv);
                EXPECT_EQ(r.index, static_cast<std::uint32_t>(c.index)) << "v " << v << " vs cpu::argmax on vk logits";
                EXPECT_TRUE(same_bits(r.value, c.value))
                    << "v " << v << ": vk argmax value " << r.value << ", cpu " << c.value;
                // vs the CPU's own logits: the chosen row is a CPU maximum up to the GEMV bound.
                const std::span<const float> xv(x.data() + std::size_t{v} * cols, cols);
                const hc::TopKEntry cm = hc::matmul_argmax(xv, wm);
                auto bound = [&](std::uint32_t row) {
                    double sc = 0;
                    for (std::uint32_t cc = 0; cc < cols; ++cc)
                        sc += double(w.mag[std::size_t{row} * cols + cc]) * std::fabs(double(xv[cc]));
                    return f * sc + k_floor;
                };
                const double gap = double(cm.value) - double(ycpu[std::size_t{v} * rows + r.index]);
                EXPECT_LE(gap, bound(r.index) + bound(static_cast<std::uint32_t>(cm.index)))
                    << "v " << v << ": vk picked " << r.index << ", cpu " << cm.index;
                std::cout << "[vk-head] lm_head " << tname(t) << " v" << v << ": vk " << r.index << " cpu "
                          << cm.index << (r.index == static_cast<std::uint32_t>(cm.index) ? " (same)" : " (near-tie)")
                          << "\n";
            }
        }
    }
}

TEST(VkHead, LmHeadNanRaisesLikeCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const std::uint32_t rows = 300, cols = 64, n_vec = 2;
    std::mt19937 rng(3);  // NOLINT(bugprone-random-generator-seed): fixed seed = reproducible test data
    std::vector<float> wv = ref::random_vec(std::size_t{rows} * cols, rng);
    wv[std::size_t{123} * cols + 5] = std::numeric_limits<float>::quiet_NaN();  // row 123
    std::vector<float> x = ref::random_vec(std::size_t{n_vec} * cols, rng);
    EXPECT_THROW((void)hc::matmul_argmax(std::span(x).first(cols),
                                         hc::WeightMatrix::dense(hc::ConstRows(wv.data(), rows, cols, cols))),
                 halo::Error);
    hv::Buffer bw = upload(ctx, std::span<const float>(wv));
    hv::Buffer bx = upload(ctx, std::span<const float>(x));
    const std::uint64_t ws_bytes = ops.lm_head_workspace_bytes(rows, n_vec, true);
    hv::Buffer bws = hv::Buffer::create(ctx, ws_bytes, hv::MemoryUsage::DeviceLocal);
    hv::Buffer bres = hv::Buffer::create(ctx, n_vec * hv::k_argmax_result_bytes, hv::MemoryUsage::HostCached);
    hv::Stream s(ctx);
    ops.lm_head(s, hv::LmHeadArgs{hv::GemvArgs{halo::DType::F32, bw, bx, {}, rows, cols, n_vec}, bws, bres});
    s.submit_and_wait();
    for (std::uint32_t v = 0; v < n_vec; ++v) {
        EXPECT_THROW((void)hv::read_argmax(bres, std::uint64_t{v} * hv::k_argmax_result_bytes), halo::Error)
            << "vector " << v;
    }
}

TEST(VkHead, LmHeadValidRowsExcludesPaddedRowsFromArgmaxButNotFromLogits) {
    // M2: rows at/after valid_rows (GGUF LM-head padding) never win the argmax, but their raw
    // values still land in the logits; mirrors the CPU backend test of the same name.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const std::uint32_t rows = 20, cols = 4, valid_rows = 15;
    std::mt19937 rng(7);  // NOLINT(bugprone-random-generator-seed): fixed seed = reproducible test data
    std::vector<float> w = ref::random_vec(std::size_t{rows} * cols, rng);
    for (std::uint32_t r = 0; r < rows; ++r) w[std::size_t{r} * cols] = 0.0f;
    w[10 * cols] = 1.0f;    // best real row (< valid_rows)
    w[17 * cols] = 100.0f;  // padded row (>= valid_rows): an unclamped argmax would pick it
    std::vector<float> x(cols, 0.0f);
    x[0] = 1.0f;  // one-hot: every weight row's dot product is its w[row][0]
    hv::Buffer bw = upload(ctx, std::span<const float>(w));
    hv::Buffer bx = upload(ctx, std::span<const float>(x));
    hv::Buffer by = hv::Buffer::create(ctx, std::uint64_t{rows} * 4, hv::MemoryUsage::HostCached);
    const std::uint64_t ws_bytes = ops.lm_head_workspace_bytes(rows, 1, false);
    hv::Buffer bws = hv::Buffer::create(ctx, ws_bytes, hv::MemoryUsage::DeviceLocal);
    hv::Buffer bres = hv::Buffer::create(ctx, hv::k_argmax_result_bytes, hv::MemoryUsage::HostCached);
    hv::LmHeadArgs a;
    a.gemv = hv::GemvArgs{halo::DType::F32, bw, bx, by, rows, cols, 1};
    a.workspace = bws;
    a.result = bres;
    a.valid_rows = valid_rows;
    hv::Stream s(ctx);
    ops.lm_head(s, a);
    s.submit_and_wait();
    const hv::ArgmaxResult r = hv::read_argmax(bres);
    EXPECT_EQ(r.index, 10u) << "the padded row (17) must never win, even though its raw logit is larger";
    EXPECT_EQ(r.value, 1.0f);
    const auto logits = download<float>(by, rows);
    EXPECT_EQ(logits[17], 100.0f) << "the padded row's raw logit is still reported";
    // valid_rows == 0 is "no clamp": the larger (padded) logit wins as before.
    a.valid_rows = 0;
    ops.lm_head(s, a);
    s.submit_and_wait();
    EXPECT_EQ(hv::read_argmax(bres).index, 17u);
    // The clamp does not hide poison: a NaN in a padded row still fails the vector.
    std::vector<float> wn = w;
    wn[18 * cols] = std::numeric_limits<float>::quiet_NaN();
    hv::Buffer bwn = upload(ctx, std::span<const float>(wn));
    a.valid_rows = valid_rows;
    a.gemv.w = bwn;
    ops.lm_head(s, a);
    s.submit_and_wait();
    EXPECT_THROW((void)hv::read_argmax(bres), halo::Error) << "a NaN in a padded row must still poison the vector";
}

TEST(VkHead, LmHeadValidation) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const std::uint32_t rows = 300, cols = 64, n_vec = 2;
    hv::Buffer w = hv::Buffer::create(ctx, rows * cols * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer x = hv::Buffer::create(ctx, n_vec * cols * 4, hv::MemoryUsage::DeviceLocal);
    const std::uint64_t ws_bytes = ops.lm_head_workspace_bytes(rows, n_vec, true);
    hv::Buffer ws = hv::Buffer::create(ctx, ws_bytes, hv::MemoryUsage::DeviceLocal);
    hv::Buffer res = hv::Buffer::create(ctx, n_vec * 12, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx);
    const hv::GemvArgs g{halo::DType::F32, w, x, {}, rows, cols, n_vec};
    EXPECT_NO_THROW(ops.lm_head(s, hv::LmHeadArgs{g, ws, res}));
    EXPECT_THROW(ops.lm_head(s, hv::LmHeadArgs{g, hv::BufferView(ws, 0, ws_bytes - 4), res}), halo::Error);
    EXPECT_THROW(ops.lm_head(s, hv::LmHeadArgs{g, ws, hv::BufferView(res, 0, 12)}), halo::Error);
    EXPECT_THROW(ops.lm_head(s, hv::LmHeadArgs{g, ws, hv::BufferView(ws, 0, n_vec * 12)}), halo::Error);
    const std::uint32_t before = s.dispatch_count();
    EXPECT_THROW(ops.lm_head(s, hv::LmHeadArgs{g, ws, hv::BufferView(ws, 0, n_vec * 12)}), halo::Error);
    EXPECT_EQ(s.dispatch_count(), before) << "a rejected lm_head recorded work";
    s.submit_and_wait();
}

// ---------------------------------------------------------------- TOP_K

namespace {

void topk_case(const std::shared_ptr<hv::Context>& ctx, std::uint32_t n, std::uint32_t k, std::uint32_t n_vec,
               std::uint64_t seed, bool with_nan = false) {
    const std::string what = "top_k n " + std::to_string(n) + " k " + std::to_string(k) + " n_vec " +
                             std::to_string(n_vec) + (with_nan ? " NaN" : "");
    SCOPED_TRACE(what);
    hv::Ops ops(ctx);
    std::mt19937 rng(static_cast<unsigned>(seed));
    // Few distinct levels (many exact ties), +-0, -inf and a wide range.
    std::uniform_int_distribution<int> lvl(-40, 40);
    const std::uint32_t stride = n + 7;
    std::vector<float> lg(std::size_t{n_vec} * stride, 1e30f);
    for (std::uint32_t v = 0; v < n_vec; ++v) {
        float* row = lg.data() + std::size_t{v} * stride;
        for (std::uint32_t i = 0; i < n; ++i) {
            const int l = lvl(rng);
            row[i] = l == 0 ? ((rng() & 1u) ? 0.0f : -0.0f)
                            : (l == -40 ? -std::numeric_limits<float>::infinity() : 0.37f * float(l));
        }
        if (with_nan && v == n_vec - 1) row[n / 2] = std::numeric_limits<float>::quiet_NaN();
    }
    hv::Buffer bl = upload(ctx, std::span<const float>(lg));
    const std::uint64_t ws = hv::topk_workspace_bytes(n, k, n_vec);
    hv::Buffer bws = hv::Buffer::create(ctx, ws + 16, hv::MemoryUsage::DeviceLocal);
    hv::Buffer bi = hv::Buffer::create(ctx, std::uint64_t{n_vec} * k * 4 + 8, hv::MemoryUsage::HostCached);
    hv::Buffer bv = hv::Buffer::create(ctx, std::uint64_t{n_vec} * k * 4 + 12, hv::MemoryUsage::HostCached);
    const std::vector<std::uint32_t> st{0xDEADBEEFu, 0xDEADBEEFu};
    hv::Buffer bs = upload(ctx, std::span<const std::uint32_t>(st), hv::MemoryUsage::HostCached);
    hv::TopKArgs a;
    a.logits = hv::BufferView(bl, 0, 0, std::uint64_t{stride} * 4);
    a.n = n;
    a.k = k;
    a.n_vec = n_vec;
    a.workspace = hv::BufferView(bws, 4, ws == 0 ? 4 : ws);
    a.ids = hv::BufferView(bi, 8, std::uint64_t{n_vec} * k * 4);
    a.values = hv::BufferView(bv, 12, std::uint64_t{n_vec} * k * 4);
    a.status = hv::BufferView(bs, 4, 4);
    hv::Stream s(ctx);
    ops.top_k(s, a);
    s.submit_and_wait();
    const std::uint32_t status = hv::read_status(bs, 4);
    if (with_nan) {
        EXPECT_EQ(status, hv::k_status_nan);
        EXPECT_THROW(hv::check_status(status, "top_k"), halo::Error);
        EXPECT_THROW((void)hc::top_k(std::span<const float>(lg.data() + std::size_t{n_vec - 1} * stride, n), k),
                     halo::Error);
        return;
    }
    EXPECT_EQ(status, 0u);
    std::vector<std::int32_t> ids(std::size_t{n_vec} * k);
    std::vector<float> vals(ids.size());
    bi.download(std::span<std::int32_t>(ids), 8);
    bv.download(std::span<float>(vals), 12);
    std::size_t bad = 0;
    for (std::uint32_t v = 0; v < n_vec; ++v) {
        const auto want = hc::top_k(std::span<const float>(lg.data() + std::size_t{v} * stride, n), k);
        for (std::uint32_t i = 0; i < k; ++i) {
            const std::size_t o = std::size_t{v} * k + i;
            const bool same = ids[o] == want[i].index && same_bits(vals[o], want[i].value);
            if (!same && bad++ < 3) {
                ADD_FAILURE() << "v " << v << " rank " << i << ": vk (" << ids[o] << ", " << vals[o] << ") cpu ("
                              << want[i].index << ", " << want[i].value << ")";
            }
        }
    }
    EXPECT_EQ(bad, 0u);
    std::cout << "[vk-head] " << what << ": " << bad << " entries differ from cpu::top_k\n";
}

}  // namespace

TEST(VkHead, TopKIsBitIdenticalToCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    topk_case(ctx, 5, 5, 1, 1);         // k = n
    topk_case(ctx, 5, 1, 2, 2);         // k = 1
    topk_case(ctx, 2048, 40, 2, 3);     // exactly one chunk
    topk_case(ctx, 2049, 40, 2, 4);     // two chunks, the second holding one entry
    topk_case(ctx, 2049, 1024, 1, 5);   // max k: two passes
    topk_case(ctx, 248320, 40, 2, 6);   // the qwen35 vocabulary: three passes
    topk_case(ctx, 248320, 1024, 1, 7); // max k over the vocabulary: several passes
}

TEST(VkHead, TopKNanSetsStatusLikeCpuThrows) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    topk_case(ctx, 3000, 10, 2, 8, /*with_nan=*/true);
}

TEST(VkHead, TopKValidation) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const std::uint32_t n = 5000, k = 16;
    hv::Buffer lg = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::DeviceLocal);
    const std::uint64_t ws = hv::topk_workspace_bytes(n, k, 1);
    hv::Buffer bws = hv::Buffer::create(ctx, ws, hv::MemoryUsage::DeviceLocal);
    hv::Buffer out = hv::Buffer::create(ctx, 2 * k * 4 + 4, hv::MemoryUsage::DeviceLocal);
    auto base = [&] {
        hv::TopKArgs a;
        a.logits = lg;
        a.n = n;
        a.k = k;
        a.workspace = bws;
        a.ids = hv::BufferView(out, 0, k * 4);
        a.values = hv::BufferView(out, k * 4, k * 4);
        a.status = hv::BufferView(out, 2 * k * 4, 4);
        return a;
    };
    hv::Stream s(ctx);
    EXPECT_NO_THROW(ops.top_k(s, base()));
    auto a = base();
    a.k = 1025;
    try {
        ops.top_k(s, a);
        ADD_FAILURE() << "k 1025 accepted";
    } catch (const halo::Error& e) {
        EXPECT_EQ(e.code(), halo::ErrorCode::Unsupported);
    }
    a = base();
    a.k = 0;
    EXPECT_THROW(ops.top_k(s, a), halo::Error);
    a = base();
    a.n = 10;
    a.k = 11;
    EXPECT_THROW(ops.top_k(s, a), halo::Error);
    a = base();
    a.workspace = hv::BufferView(bws, 0, ws - 4);
    EXPECT_THROW(ops.top_k(s, a), halo::Error);
    a = base();
    a.values = hv::BufferView(out, 4, k * 4);  // overlaps ids
    EXPECT_THROW(ops.top_k(s, a), halo::Error);
    a = base();
    a.workspace = hv::BufferView(lg, 0, ws);  // workspace inside logits
    EXPECT_THROW(ops.top_k(s, a), halo::Error);
    EXPECT_EQ(hv::topk_workspace_bytes(2048, 40, 3), 0u);
    s.submit_and_wait();
}

TEST(VkHead, GemvSplitsWeightsLargerThanOneBindingIntoRowSlabs) {
    // A W larger than one binding (the 248320-row LM head) runs as row slabs; the arithmetic
    // per output row is unchanged, so the split result is bitwise the unsplit one.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const std::uint32_t rows = 53, cols = 512, n_vec = 3;
    std::mt19937 rng(21);  // NOLINT(bugprone-random-generator-seed): fixed seed = reproducible test data
    const ref::Weights w = ref::random_weights(ref::WType::Q4_K, rows, cols, rng, 14);
    std::vector<float> x;
    for (std::uint32_t v = 0; v < n_vec; ++v) {
        const auto xv = ref::random_vec(cols, rng);
        x.insert(x.end(), xv.begin(), xv.end());
    }
    hv::Buffer bw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
    hv::Buffer bx = upload(ctx, std::span<const float>(x));
    std::vector<std::vector<float>> ys;
    for (const std::uint64_t limit : {std::uint64_t{0}, std::uint64_t{3000}, std::uint64_t{400}}) {
        hv::OpsOptions o;
        o.max_binding_bytes = limit;
        hv::Ops ops(ctx, o);
        hv::Buffer by = hv::Buffer::create(ctx, std::uint64_t{n_vec} * (rows + 2) * 4, hv::MemoryUsage::HostCached);
        hv::Stream s(ctx);
        ops.gemv(s, hv::GemvArgs{halo::DType::Q4_K, bw, bx, hv::BufferView(by, 0, 0, (rows + 2) * 4), rows, cols, n_vec});
        std::cout << "[vk-head] gemv max_binding_bytes " << limit << ": " << s.dispatch_count() << " dispatch(es)\n";
        if (limit != 0) EXPECT_GT(s.dispatch_count(), 1u) << "W was not split";
        s.submit_and_wait();
        auto y = download<float>(by, std::size_t{n_vec} * (rows + 2));
        for (std::uint32_t v = 0; v < n_vec; ++v) y[std::size_t{v} * (rows + 2) + rows] = y[std::size_t{v} * (rows + 2) + rows + 1] = 0;
        ys.push_back(std::move(y));
    }
    for (std::size_t i = 1; i < ys.size(); ++i) EXPECT_TRUE(bitwise(ys[i], ys[0])) << "split run " << i;
}

// ---------------------------------------------------------------- repacked GEMV (next.md step 8)

TEST(VkHead, GemvRepackedIsBitwiseTheRawGemv) {
    // HALO_REPACK=1 uploads Q5_K / Q6_K / IQ4_XS Mats in the planar tensor::gemv_repack layout and runs
    // matvec_<type>_rp (Ops::gemv_repacked). The layout only reorders bytes, so every output must be bit
    // for bit the raw-layout tree-reduction gemv on the original blocks: the flag cannot change greedy
    // output. Covered: block counts 1, 3, 20 (row padding 0 or > 0: Q6_K 210 B blocks, IQ4_XS 408 B
    // rows), n_vec 1..17 (decode, MTP verify, more than one dispatch chunk), view offsets (below), and
    // subgroup_reduce on (the _rp shaders keep the tree
    // reduction, so a repacked Mat is bitwise the same with or without HALO_SUBGROUP_REDUCE).
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops tree(ctx, hv::OpsOptions{.subgroup_reduce = false});
    // View offsets: 48 is 16-aligned but (on most devices) not a multiple of the binding alignment, so the
    // shader sees a 16-aligned remainder; 8 is accepted where the binding alignment absorbs it (RADV: 4),
    // because rows only need to start 16-aligned relative to the bound range.
    std::vector<std::uint64_t> leads{0, 48};
    if (8 % ctx->info().min_storage_buffer_offset_alignment == 0) leads.push_back(8);
    for (const bool sg : {false, true}) {
        hv::Ops ops(ctx, hv::OpsOptions{.subgroup_reduce = sg});
        SCOPED_TRACE(sg ? "Ops with subgroup_reduce on" : "Ops with subgroup_reduce off");
        for (const ref::WType t : {ref::WType::Q5_K, ref::WType::Q6_K, ref::WType::IQ4_XS}) {
            const halo::DType dt = ref::dtype(t);
            for (const std::uint32_t cols : {256u, 768u, 5120u}) {
                const std::uint32_t rows = 37;
                std::mt19937 rng(static_cast<unsigned>(t) * 1000 + cols);
                const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
                const std::size_t rb = halo::tensor::row_bytes(dt, cols);
                const std::size_t stride = halo::tensor::gemv_repack_row_stride(dt, cols);
                ASSERT_EQ(stride % 16, 0u) << tname(t) << " cols " << cols << ": repacked row stride " << stride;
                ASSERT_GE(stride, rb) << tname(t) << " cols " << cols;
                hv::Buffer braw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
                for (const std::uint64_t lead : leads) {
                    std::vector<std::byte> packed(lead + rows * stride, std::byte{0xA5});
                    halo::tensor::gemv_repack(dt, std::as_bytes(std::span(w.bytes)).first(rows * rb), rows, cols,
                                              std::span(packed).subspan(lead));
                    const std::span<const std::uint8_t> packed_u8(reinterpret_cast<const std::uint8_t*>(packed.data()),
                                                                  packed.size());
                    hv::Buffer brp = upload(ctx, packed_u8);
                    const hv::BufferView wrp(brp, lead, (rows - 1) * stride + rb, stride);
                    for (const std::uint32_t n_vec : {1u, 3u, 8u, 17u}) {
                        const std::string what = std::string(tname(t)) + " cols " + std::to_string(cols) + " n_vec " +
                                                 std::to_string(n_vec) + " view offset " + std::to_string(lead) +
                                                 (sg ? " (sg Ops)" : "");
                        SCOPED_TRACE(what);
                        std::vector<float> x;
                        for (std::uint32_t v = 0; v < n_vec; ++v) {
                            const auto xv = ref::random_vec(cols, rng);
                            x.insert(x.end(), xv.begin(), xv.end());
                        }
                        hv::Buffer bx = upload(ctx, std::span<const float>(x));
                        const std::uint64_t ybytes = std::uint64_t{n_vec} * rows * 4;
                        hv::Buffer yraw = hv::Buffer::create(ctx, ybytes, hv::MemoryUsage::HostCached);
                        hv::Buffer yrp = hv::Buffer::create(ctx, ybytes, hv::MemoryUsage::HostCached);
                        hv::Stream s(ctx);
                        tree.gemv(s, hv::GemvArgs{dt, braw, bx, yraw, rows, cols, n_vec});
                        ops.gemv_repacked(s, hv::GemvArgs{dt, wrp, bx, yrp, rows, cols, n_vec});
                        s.submit_and_wait();
                        const auto a = download<float>(yraw, std::size_t{n_vec} * rows);
                        const auto b = download<float>(yrp, std::size_t{n_vec} * rows);
                        std::size_t diff = 0, first = a.size();
                        for (std::size_t i = 0; i < a.size(); ++i) {
                            if (!same_bits(a[i], b[i])) {
                                ++diff;
                                first = std::min(first, i);
                            }
                        }
                        EXPECT_EQ(diff, 0u) << what << ": " << diff << " of " << a.size()
                                            << " outputs differ from the raw gemv; first at vector " << first / rows
                                            << " row " << first % rows << ": raw "
                                            << (first < a.size() ? a[first] : 0.0f) << " repacked "
                                            << (first < b.size() ? b[first] : 0.0f);
                    }
                }
            }
        }
    }
}

TEST(VkHead, GemvRepackedSplitsIntoRowSlabsAtTheRepackedStride) {
    // A repacked W larger than one binding runs as row slabs stepping by the repacked stride (not the
    // GGUF row size): the split result stays bitwise the unsplit one and the raw gemv.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const std::uint32_t rows = 29, cols = 512, n_vec = 3;
    const halo::DType dt = halo::DType::Q6_K;  // 420 B rows, 432 B repacked stride
    std::mt19937 rng(77);  // NOLINT(bugprone-random-generator-seed): fixed seed = reproducible test data
    const ref::Weights w = ref::random_weights(ref::WType::Q6_K, rows, cols, rng, 14);
    const std::size_t rb = halo::tensor::row_bytes(dt, cols);
    const std::size_t stride = halo::tensor::gemv_repack_row_stride(dt, cols);
    ASSERT_NE(stride, rb) << "this case needs row padding";
    std::vector<std::byte> packed(rows * stride);
    halo::tensor::gemv_repack(dt, std::as_bytes(std::span(w.bytes)).first(rows * rb), rows, cols, packed);
    std::vector<float> x;
    for (std::uint32_t v = 0; v < n_vec; ++v) {
        const auto xv = ref::random_vec(cols, rng);
        x.insert(x.end(), xv.begin(), xv.end());
    }
    hv::Buffer braw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
    hv::Buffer brp =
        upload(ctx, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(packed.data()), packed.size()));
    hv::Buffer bx = upload(ctx, std::span<const float>(x));
    const std::size_t n = std::size_t{n_vec} * rows;
    std::vector<float> want;
    {
        hv::Ops tree(ctx, hv::OpsOptions{.subgroup_reduce = false});
        hv::Buffer by = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::HostCached);
        hv::Stream s(ctx);
        tree.gemv(s, hv::GemvArgs{dt, braw, bx, by, rows, cols, n_vec});
        s.submit_and_wait();
        want = download<float>(by, n);
    }
    for (const std::uint64_t limit : {std::uint64_t{0}, std::uint64_t{3000}, std::uint64_t{1000}}) {
        hv::OpsOptions o;
        o.max_binding_bytes = limit;
        hv::Ops ops(ctx, o);
        hv::Buffer by = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::HostCached);
        hv::Stream s(ctx);
        ops.gemv_repacked(s, hv::GemvArgs{dt, hv::BufferView(brp, 0, (rows - 1) * stride + rb, stride), bx, by, rows,
                                          cols, n_vec});
        if (limit != 0) EXPECT_GT(s.dispatch_count(), 1u) << "max_binding_bytes " << limit << ": W was not split";
        s.submit_and_wait();
        EXPECT_TRUE(bitwise(download<float>(by, n), want)) << "max_binding_bytes " << limit << ": repacked != raw gemv";
    }
}

TEST(VkHead, GemvRepackedRejectsUnsupportedTypesAndMisalignedRows) {
    // Repacked bytes are not GGUF blocks: gemv_repacked never falls back to the raw kernels, it throws.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const std::uint32_t rows = 4, cols = 256;
    const std::uint64_t stride = halo::tensor::gemv_repack_row_stride(halo::DType::Q5_K, cols);  // 176
    hv::Buffer w = hv::Buffer::create(ctx, 1024 + rows * 224, hv::MemoryUsage::DeviceLocal);
    hv::Buffer x = hv::Buffer::create(ctx, cols * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer y = hv::Buffer::create(ctx, rows * 4, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx);
    const auto args = [&](halo::DType t, std::uint64_t off, std::uint64_t st) {
        return hv::GemvArgs{t, hv::BufferView(w, off, (rows - 1) * st + halo::tensor::row_bytes(t, cols), st), x, y,
                            rows, cols, 1};
    };
    EXPECT_NO_THROW(ops.gemv_repacked(s, args(halo::DType::Q5_K, 16, stride)));
    EXPECT_THROW(ops.gemv_repacked(s, args(halo::DType::Q4_K, 0, 144)), halo::Error) << "Q4_K has no repacked layout";
    // Rows must start 16-aligned relative to the bound range: the view offset's remainder past the binding
    // alignment. A remainder of 4 can only be produced where that alignment is larger than 4.
    const std::uint64_t align = ctx->info().min_storage_buffer_offset_alignment;
    if (align > 4) {
        EXPECT_THROW(ops.gemv_repacked(s, args(halo::DType::Q5_K, align + 4, stride)), halo::Error)
            << "view offset " << align + 4 << " leaves a 4-byte remainder past the binding alignment " << align;
    }
    EXPECT_THROW(ops.gemv_repacked(s, args(halo::DType::Q5_K, 0, stride + 8)), halo::Error)
        << "row stride 184 is not 16-aligned";
    s.submit_and_wait();
}

// ---------------------------------------------------------------- fused-norm GEMV (next.md step 10)

namespace {

/// One fused-norm case: `n_vec` raw rows x (lead `x_lead` floats, row stride cols + 7), norm weight nw
/// (lead `nw_lead` floats). Returns {fused per row, rms_norm then the batched tree gemv}: the unfused
/// forward a model runs at R == n_vec, whose rows the fused R == 1 decode must reproduce bit for bit.
/// `batched`: one fused gemv over all n_vec rows (the MTP-verify form; `allow_gemm` set too, which a fused
/// norm must ignore) instead of n_vec fused decode calls.
struct NormedRun {
    std::vector<float> fused, separate;
};

NormedRun normed_case(const std::shared_ptr<hv::Context>& ctx, hv::Ops& ops, hv::Ops& tree, ref::WType t,
                      std::uint32_t rows, std::uint32_t cols, std::uint32_t n_vec, std::uint32_t x_lead,
                      std::uint32_t nw_lead, std::mt19937& rng, bool batched = false) {
    const halo::DType dt = ref::dtype(t);
    const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
    const std::uint32_t xs = cols + 7;
    std::vector<float> x(x_lead + std::size_t{n_vec} * xs, 1e30f);  // gaps poisoned: must never be read
    for (std::uint32_t v = 0; v < n_vec; ++v) {
        // Row magnitudes far apart (1e-3 .. 1e2): the RMS, not the raw scale, sets the gemv input.
        const float scale = v % 3 == 0 ? 1.0f : v % 3 == 1 ? 1e2f : 1e-3f;
        const auto xv = ref::random_vec(cols, rng, scale);
        std::copy(xv.begin(), xv.end(), x.begin() + x_lead + std::size_t{v} * xs);
    }
    std::vector<float> nw(nw_lead + std::size_t{cols}, 1e30f);
    const auto nv = ref::random_vec(cols, rng, 2.0f);
    std::copy(nv.begin(), nv.end(), nw.begin() + nw_lead);
    const float eps = 1e-6f;

    hv::Buffer bw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
    hv::Buffer bx = upload(ctx, std::span<const float>(x));
    hv::Buffer bnw = upload(ctx, std::span<const float>(nw));
    const std::size_t n = std::size_t{n_vec} * rows;
    hv::Buffer bxn = hv::Buffer::create(ctx, std::uint64_t{n_vec} * cols * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer ysep = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::HostCached);
    hv::Buffer yfused = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::HostCached);
    hv::Stream s(ctx);
    const hv::BufferView nwv(bnw, std::uint64_t{nw_lead} * 4, std::uint64_t{cols} * 4);
    tree.rms_norm(s, hv::BufferView(bx, std::uint64_t{x_lead} * 4, 0, std::uint64_t{xs} * 4), nwv,
                  hv::BufferView(bxn, 0, 0, std::uint64_t{cols} * 4), n_vec, cols, eps);
    tree.gemv(s, hv::GemvArgs{dt, bw, bxn, ysep, rows, cols, n_vec});
    if (batched) {
        hv::GemvArgs g{dt, bw, hv::BufferView(bx, std::uint64_t{x_lead} * 4, 0, std::uint64_t{xs} * 4), yfused, rows,
                       cols, n_vec};
        g.norm_w = nwv;
        g.norm_eps = eps;
        g.allow_gemm = true;
        ops.gemv(s, g);
    }
    for (std::uint32_t v = 0; v < n_vec && !batched; ++v) {
        hv::GemvArgs g{dt, bw, hv::BufferView(bx, (x_lead + std::uint64_t{v} * xs) * 4, std::uint64_t{cols} * 4),
                       hv::BufferView(yfused, std::uint64_t{v} * rows * 4, std::uint64_t{rows} * 4), rows, cols, 1};
        g.norm_w = nwv;
        g.norm_eps = eps;
        ops.gemv(s, g);
    }
    s.submit_and_wait();
    return {download<float>(yfused, n), download<float>(ysep, n)};
}

std::string first_diff(std::span<const float> a, std::span<const float> b, std::uint32_t rows) {
    std::size_t diff = 0, first = a.size();
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!same_bits(a[i], b[i])) {
            ++diff;
            first = std::min(first, i);
        }
    }
    if (diff == 0) return {};
    return std::to_string(diff) + " of " + std::to_string(a.size()) + " outputs differ; first at vector " +
           std::to_string(first / rows) + " row " + std::to_string(first % rows) + ": fused " +
           std::to_string(a[first]) + " separate " + std::to_string(b[first]);
}

}  // namespace

TEST(VkHead, GemvFusedNormIsBitwiseRmsNormThenTheBatchedGemv) {
    // HALO_FUSE_NORM=1 replaces the FFN gate/up input norm at R == 1 with the gemv's own prologue
    // (matvec_<type>_normed), while R > 1 forwards (MTP verify, prefill) keep rms_norm + the batched gemv.
    // Greedy output with MTP on and off stays identical only if every fused row is bit for bit that
    // row of the unfused batch. Covered: the six fusable types (F32 and Q8_0 on the shared matvec_quant_main body,
    // whose decode form reads through the same HALO_X hook; Q8_0 is the 27B's GDN beta / alpha and most attn_v
    // weights, so the attention-side input norm can fuse only with it), cols 256 / 768 / 5120 (the 27B's
    // n_embd) / 16384 and 20480 (past the old shared-memory cap of 16047 on RADV: the shader used to stage
    // the normed row there, and 16384 crashed RADV's compiler), rows far apart in magnitude, and x / norm_w
    // view offsets (element remainders the shader must add). Before the norm math was `precise` on both sides, about a third of the outputs
    // were 1 ulp off: the compiler contracted / rewrote the separate and fused RMS differently.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops tree(ctx, hv::OpsOptions{.subgroup_reduce = false});
    ASSERT_EQ(tree.options().reduce_workgroup, 256u) << "the bitwise claim is for the default reduce workgroup";
    for (const ref::WType t : {ref::WType::F32, ref::WType::Q8_0, ref::WType::Q4_K, ref::WType::Q5_K,
                               ref::WType::Q6_K, ref::WType::IQ4_XS}) {
        for (const std::uint32_t cols : {256u, 768u, 5120u, 16384u, 20480u}) {
            for (const auto [x_lead, nw_lead] : {std::pair{0u, 0u}, std::pair{3u, 5u}}) {
                const std::string what = std::string(tname(t)) + " cols " + std::to_string(cols) + " x lead " +
                                         std::to_string(x_lead) + " norm_w lead " + std::to_string(nw_lead);
                SCOPED_TRACE(what);
                std::mt19937 rng(static_cast<unsigned>(t) * 7919 + cols + x_lead);
                const NormedRun r = normed_case(ctx, tree, tree, t, 37, cols, 4, x_lead, nw_lead, rng);
                EXPECT_EQ(first_diff(r.fused, r.separate, 37), "") << what;
                for (const float y : r.fused) ASSERT_TRUE(std::isfinite(y)) << what << ": non-finite fused output";
            }
        }
    }
}

TEST(VkHead, GemvFusedNormBatchedIsBitwiseRmsNormThenTheBatchedGemv) {
    // The MTP-verify form (R > 1) of the fused norm: one matvec_<type>_normed call over n_vec raw rows, each
    // normalized by its own RMS (the prologue runs one rms_norm tree per vector, HALO_SET_VEC picks the vector's
    // inv_rms and norm-weight index). Every row must be bit for bit rms_norm over the batch + the batched gemv,
    // so a fused R > 1 verify agrees with the fused R == 1 decode. n_vec 9 spans two dispatches (8 + 1: the
    // second chunk's raw rows start at x_stride * 8, its y at y_stride * 8); row magnitudes 1e-3 .. 1e2 alternate
    // so a vector read with another vector's inv_rms or norm-weight offset cannot pass. allow_gemm is set (the
    // coopmat GEMM itself: VkHead.CoopmatNeverRunsAFusedNormGemv).
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops tree(ctx, hv::OpsOptions{.subgroup_reduce = false});
    for (const ref::WType t : {ref::WType::F32, ref::WType::Q8_0, ref::WType::Q4_K, ref::WType::Q5_K,
                               ref::WType::Q6_K, ref::WType::IQ4_XS}) {
        for (const std::uint32_t n_vec : {2u, 4u, 8u, 9u}) {
            for (const auto [cols, x_lead, nw_lead] : {std::tuple{256u, 0u, 0u}, std::tuple{5120u, 3u, 5u}}) {
                const std::string what = std::string(tname(t)) + " n_vec " + std::to_string(n_vec) + " cols " +
                                         std::to_string(cols) + " x lead " + std::to_string(x_lead) +
                                         " norm_w lead " + std::to_string(nw_lead);
                SCOPED_TRACE(what);
                std::mt19937 rng(static_cast<unsigned>(t) * 104729 + n_vec * 31 + cols);
                const NormedRun r = normed_case(ctx, tree, tree, t, 29, cols, n_vec, x_lead, nw_lead, rng, true);
                EXPECT_EQ(first_diff(r.fused, r.separate, 29), "") << what;
                for (const float y : r.fused) ASSERT_TRUE(std::isfinite(y)) << what << ": non-finite fused output";
            }
        }
    }
}

TEST(VkHead, GemvFusedNormKeepsTheTreeReductionAndSplitsIntoRowSlabs) {
    // The _normed shaders have no subgroupAdd form: with subgroup_reduce on they still give the tree result
    // (so a model must not fuse there: Limits::max_fused_norm_cols is 0, VulkanBackend test). A W larger than one
    // binding runs as row slabs that each recompute the norm: still bitwise the unsplit result.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops tree(ctx, hv::OpsOptions{.subgroup_reduce = false});
    hv::Ops sg(ctx, hv::OpsOptions{.subgroup_reduce = true});
    hv::OpsOptions small;
    small.subgroup_reduce = false;
    small.max_binding_bytes = 3000;  // 768 cols = 432 B (Q4_K) / 816 B (Q8_0) rows: several slabs
    hv::Ops slabs(ctx, small);
    for (const ref::WType t : {ref::WType::Q4_K, ref::WType::Q8_0}) {
        for (hv::Ops* ops : {&sg, &slabs}) {
            const std::string what = std::string(tname(t)) +
                                     (ops == &sg ? ": Ops with subgroup_reduce on" : ": W split into row slabs");
            std::mt19937 rng(4242);  // NOLINT(bugprone-random-generator-seed): fixed seed = reproducible test data
            const NormedRun r = normed_case(ctx, *ops, tree, t, 53, 768, 3, 3, 5, rng);
            EXPECT_EQ(first_diff(r.fused, r.separate, 53), "") << what;
            std::mt19937 rngb(4243);  // NOLINT(bugprone-random-generator-seed): fixed seed = reproducible test data
            const NormedRun rb = normed_case(ctx, *ops, tree, t, 53, 768, 3, 3, 5, rngb, true);
            EXPECT_EQ(first_diff(rb.fused, rb.separate, 53), "") << what << " (one batched call)";
        }
    }
}

TEST(VkHead, GemvFusedNormRejectsWhatItCannotFuse) {
    // A fused norm the shader cannot honour must throw, never silently run an unnormalized gemv. The width is
    // not one of them: the shader keeps nothing row-sized in shared memory (it once did, and cols 16384
    // crashed RADV's compiler with SIGFPE), so any cols runs.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    EXPECT_EQ(ops.fused_norm_max_cols(), std::numeric_limits<std::uint32_t>::max())
        << "fused_norm_max_cols: no shared-memory cap on the fused width";
    const std::uint32_t rows = 4, cols = 16384;
    hv::Buffer w = hv::Buffer::create(ctx, rows * halo::tensor::row_bytes(halo::DType::Q4_K, cols) + 64,
                                      hv::MemoryUsage::DeviceLocal);
    hv::Buffer x = hv::Buffer::create(ctx, 2 * cols * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer nw = hv::Buffer::create(ctx, cols * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer y = hv::Buffer::create(ctx, 2 * rows * 4, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx);
    const auto args = [&](halo::DType t, std::uint32_t c, std::uint32_t n_vec) {
        hv::GemvArgs g{t, hv::BufferView(w, 0, rows * halo::tensor::row_bytes(t, c)), x, y, rows, c, n_vec};
        g.norm_w = hv::BufferView(nw, 0, std::uint64_t{c} * 4);
        return g;
    };
    EXPECT_NO_THROW(ops.gemv(s, args(halo::DType::Q4_K, cols, 1))) << "cols " << cols << ": no width cap";
    EXPECT_NO_THROW(ops.gemv(s, args(halo::DType::Q4_K, 256, 2))) << "n_vec 2: the batched _normed form";
    EXPECT_NO_THROW(ops.gemv(s, args(halo::DType::F32, 256, 1))) << "F32 runs matvec_f32_normed";
    EXPECT_NO_THROW(ops.gemv(s, args(halo::DType::Q8_0, 256, 1))) << "Q8_0 runs matvec_q8_0_normed";
    EXPECT_NO_THROW(ops.gemv(s, args(halo::DType::Q8_0, 256, 2))) << "Q8_0 n_vec 2: the shared body's batched _normed form";
    EXPECT_THROW(ops.gemv(s, args(halo::DType::IQ4_NL, 256, 1)), halo::Error) << "IQ4_NL has no _normed shader";
    EXPECT_THROW(ops.gemv_repacked(s, args(halo::DType::Q5_K, 256, 1)), halo::Error) << "repacked rows are not GGUF blocks";
    s.submit_and_wait();
}


// ---------------------------------------------------------------- GDN gates epilogue (next.md step 6)

namespace {

/// One gates-epilogue case: W = 2 * nv rows (beta rows, then alpha rows) of `cols`, n_vec input rows, dt_bias /
/// ssm_a views `lead` floats into poisoned buffers. Returns the fused gemv's output and the reference: the plain
/// gemv, then gdn_gates on its two row halves into separate buffers (as qwen35 ran it before), laid out like the
/// fused output; plus the alpha rows' softplus inputs s = y + dt_bias and the dispatch counts of both forms.
/// `fused_ops` runs the fused gemv (e.g. with a small binding limit: row slabs).
struct GatesRun {
    std::vector<float> fused, separate, s_in;
    std::uint32_t fused_dispatches = 0, separate_dispatches = 0;
};

GatesRun gates_case(const std::shared_ptr<hv::Context>& ctx, hv::Ops& ops, hv::Ops& fused_ops, ref::WType t,
                    std::uint32_t nv, std::uint32_t cols, std::uint32_t n_vec, std::uint32_t lead, std::mt19937& rng) {
    const halo::DType dt = ref::dtype(t);
    const std::uint32_t rows = 2 * nv;
    const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
    std::vector<float> x;
    for (std::uint32_t v = 0; v < n_vec; ++v) {
        const auto xv = ref::random_vec(cols, rng, v % 2 == 0 ? 1.0f : 8.0f);
        x.insert(x.end(), xv.begin(), xv.end());
    }
    hv::Buffer bw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
    hv::Buffer bx = upload(ctx, std::span<const float>(x));
    const std::size_t n = std::size_t{n_vec} * rows, nh = std::size_t{n_vec} * nv;
    hv::Buffer yraw = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::HostCached);
    {
        hv::Stream s(ctx);
        ops.gemv(s, hv::GemvArgs{dt, bw, bx, yraw, rows, cols, n_vec});
        s.submit_and_wait();
    }
    const auto raw = download<float>(yraw, n);
    // dt_bias puts vector 0's softplus input s = y + dt_bias on each branch of halo_softplus, whatever the gemv
    // gave (random Q8_0 scales reach |y| ~ 1e3): s ~ 25 (> 20: returns s), s ~ -3 (exp(s) <= 0.5: log1p
    // series), s ~ 1.5 (log(1 + e)). ssm_a = -exp(A_log) <= 0 as in a GGUF.
    std::vector<float> dtb(lead + std::size_t{nv}, 1e30f), sa(lead + std::size_t{nv}, 1e30f);
    for (std::uint32_t j = 0; j < nv; ++j) {
        const float target = j % 3 == 0 ? 25.0f : j % 3 == 1 ? -3.0f : 1.5f;
        dtb[lead + j] = target - raw[nv + j];
        sa[lead + j] = -std::abs(ref::random_vec(1, rng, 4.0f)[0]) - 0.01f;
    }
    hv::Buffer bdt = upload(ctx, std::span<const float>(dtb));
    hv::Buffer bsa = upload(ctx, std::span<const float>(sa));
    hv::Buffer beta = hv::Buffer::create(ctx, nh * 4, hv::MemoryUsage::HostCached);
    hv::Buffer g = hv::Buffer::create(ctx, nh * 4, hv::MemoryUsage::HostCached);
    hv::Buffer yfused = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::HostCached);
    const hv::BufferView dtv(bdt, std::uint64_t{lead} * 4, std::uint64_t{nv} * 4);
    const hv::BufferView sav(bsa, std::uint64_t{lead} * 4, std::uint64_t{nv} * 4);
    const std::uint64_t ys = std::uint64_t{rows} * 4;
    GatesRun out;
    {
        hv::Stream s(ctx);
        ops.gemv(s, hv::GemvArgs{dt, bw, bx, yraw, rows, cols, n_vec});
        ops.gdn_gates(s, hv::GdnGateArgs{hv::BufferView(yraw, 0, 0, ys), hv::BufferView(yraw, std::uint64_t{nv} * 4, 0, ys),
                                         dtv, sav, beta, g, n_vec, nv});
        out.separate_dispatches = s.dispatch_count();
        s.submit_and_wait();
    }
    {
        hv::Stream s(ctx);
        hv::GemvArgs ga{dt, bw, bx, yfused, rows, cols, n_vec};
        ga.gate_n_v = nv;
        ga.gate_dt_bias = dtv;
        ga.gate_ssm_a = sav;
        fused_ops.gemv(s, ga);
        out.fused_dispatches = s.dispatch_count();
        s.submit_and_wait();
    }
    out.fused = download<float>(yfused, n);
    const auto vb = download<float>(beta, nh), vg = download<float>(g, nh);
    out.separate.resize(n);
    out.s_in.resize(nh);
    for (std::size_t v = 0; v < n_vec; ++v) {
        std::copy_n(vb.begin() + v * nv, nv, out.separate.begin() + v * rows);
        std::copy_n(vg.begin() + v * nv, nv, out.separate.begin() + v * rows + nv);
        for (std::size_t j = 0; j < nv; ++j) out.s_in[v * nv + j] = raw[v * rows + nv + j] + dtb[lead + j];
    }
    return out;
}

}  // namespace

TEST(VkHead, GemvGdnGatesIsBitwiseTheGemvThenGdnGates) {
    // qwen35's fused beta|alpha gemv (HALO_FUSE_GEMV=ba) stores the gated values itself when the backend has
    // GemvArgs::gates (matvec_<type>_gates): one dispatch per 8 vectors instead of gemv + gdn_gates. Greedy
    // output is unchanged only if every output is bit for bit the separate path's: beta rows sigmoid(y), alpha
    // row j ssm_a[j] * softplus(y + dt_bias[j]). Covered: F32 (tiny models) and Q8_0 (the 27B's beta/alpha),
    // nv 48 at the 27B's 5120 cols and a small odd shape, n_vec 1 (decode), 3 (MTP verify) and 9 (two dispatch
    // chunks), dt_bias / ssm_a view offsets, all three softplus branches; and with W split into row slabs.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    for (const ref::WType t : {ref::WType::F32, ref::WType::Q8_0}) {
        for (const auto [nv, cols] : {std::pair{48u, 5120u}, std::pair{5u, 96u}}) {
            for (const std::uint32_t n_vec : {1u, 3u, 9u}) {
                for (const std::uint32_t lead : {0u, 3u}) {
                    const std::string what = std::string(tname(t)) + " nv " + std::to_string(nv) + " cols " +
                                             std::to_string(cols) + " n_vec " + std::to_string(n_vec) + " lead " +
                                             std::to_string(lead);
                    SCOPED_TRACE(what);
                    std::mt19937 rng(static_cast<unsigned>(t) * 7919 + nv * 31 + cols + n_vec + lead);
                    const GatesRun r = gates_case(ctx, ops, ops, t, nv, cols, n_vec, lead, rng);
                    EXPECT_EQ(first_diff(r.fused, r.separate, 2 * nv), "") << what << " (fused vs gemv + gdn_gates)";
                    const std::uint32_t chunks = (n_vec + 7) / 8;
                    EXPECT_EQ(r.fused_dispatches, chunks) << what << ": the epilogue must not add dispatches";
                    EXPECT_EQ(r.separate_dispatches, chunks + 1) << what << ": reference = gemv chunks + one gdn_gates";
                    // Vector 0's softplus inputs: one per branch (see gates_case).
                    bool big = false, series = false, log_branch = false;
                    for (std::size_t j = 0; j < nv; ++j) {
                        const float sv = r.s_in[j];
                        big = big || sv > 20.0f;
                        series = series || std::exp(sv) <= 0.5f;
                        log_branch = log_branch || (sv <= 20.0f && std::exp(sv) > 0.5f);
                    }
                    EXPECT_TRUE(big && series && log_branch) << what << ": softplus branches covered: s > 20 " << big
                                                             << ", exp(s) <= 0.5 " << series << ", log(1 + e) "
                                                             << log_branch;
                }
            }
        }
    }
}

TEST(VkHead, GemvGdnGatesKeepsTheRowBaseAcrossRowSlabs) {
    // A W larger than one binding runs as row slabs whose dispatches restart at row 0: the epilogue must still
    // gate rows by their index in the whole W (gate_row0), including a slab that straddles beta and alpha rows.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    for (const ref::WType t : {ref::WType::F32, ref::WType::Q8_0}) {
        hv::OpsOptions small;
        small.max_binding_bytes = t == ref::WType::F32 ? 5 * 96 * 4 : 5 * 102;  // 5 rows of 96 cols per slab
        hv::Ops slabs(ctx, small);
        const std::string what = std::string(tname(t)) + " nv 7 cols 96, 5-row slabs";
        std::mt19937 rng(static_cast<unsigned>(t) + 515);
        const GatesRun r = gates_case(ctx, ops, slabs, t, 7, 96, 3, 3, rng);
        EXPECT_GE(r.fused_dispatches, 3u) << what << ": W was not split into row slabs";
        EXPECT_EQ(first_diff(r.fused, r.separate, 14), "") << what << " (slabbed fused vs gemv + gdn_gates)";
    }
}

TEST(VkHead, GemvGdnGatesRejectsWhatItCannotFuse) {
    // The epilogue tells beta from alpha rows by the row index and exists only on the shared quant matvec body
    // (F32, Q8_0): anything else must throw, never store plain y where the model expects gated values.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const std::uint32_t nv = 8, cols = 256;
    hv::Buffer w = hv::Buffer::create(ctx, 2 * nv * cols * 4 + 64, hv::MemoryUsage::DeviceLocal);
    hv::Buffer x = hv::Buffer::create(ctx, cols * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer v = hv::Buffer::create(ctx, 2 * nv * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer y = hv::Buffer::create(ctx, 2 * nv * 4, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx);
    const auto args = [&](halo::DType t, std::uint32_t rows, std::uint32_t c) {
        hv::GemvArgs g{t, hv::BufferView(w, 0, rows * halo::tensor::row_bytes(t, c)), hv::BufferView(x, 0, c * 4),
                       hv::BufferView(y, 0, rows * 4), rows, c, 1};
        g.gate_n_v = nv;
        g.gate_dt_bias = hv::BufferView(v, 0, nv * 4);
        g.gate_ssm_a = hv::BufferView(v, nv * 4, nv * 4);
        return g;
    };
    EXPECT_NO_THROW(ops.gemv(s, args(halo::DType::F32, 2 * nv, cols))) << "F32, 2 * gate_n_v rows";
    EXPECT_NO_THROW(ops.gemv(s, args(halo::DType::Q8_0, 2 * nv, cols))) << "Q8_0, 2 * gate_n_v rows";
    EXPECT_THROW(ops.gemv(s, args(halo::DType::F32, 2 * nv - 1, cols)), halo::Error) << "rows != 2 * gate_n_v";
    EXPECT_THROW(ops.gemv(s, args(halo::DType::Q4_K, 2 * nv, cols)), halo::Error) << "Q4_K has no _gates shader";
    EXPECT_THROW(ops.gemv_repacked(s, args(halo::DType::Q6_K, 2 * nv, cols)), halo::Error) << "repacked rows";
    for (const halo::DType t : {halo::DType::F32, halo::DType::Q8_0}) {
        // F32 / Q8_0 also have a fused-norm (_normed) build, but it has no gates tail: it must not run and leave
        // raw sums where the GDN expects sigmoid(beta) / a * softplus(alpha + dt).
        hv::GemvArgs g = args(t, 2 * nv, cols);
        g.norm_w = hv::BufferView(x, 0, cols * 4);
        EXPECT_THROW(ops.gemv(s, g), halo::Error) << "gates + fused norm, type id " << static_cast<int>(t);
    }
    s.submit_and_wait();
}

// ---------------------------------------------------------------- SwiGLU epilogue (GemvArgs::swiglu)

namespace {

struct SwigluRun {
    std::vector<float> fused, separate;  // n_vec rows of n_ff (the dense output rows, stride removed)
    std::vector<float> gate;             // the plain gemv's gate half (vector-major), to check coverage
    std::uint32_t fused_dispatches = 0, separate_dispatches = 0;
};

// W = [gate rows; up rows] (2 n_ff rows). Reference: the plain gemv into [n_vec, 2 n_ff], then ops.swiglu on
// its two row halves; fused: one gemv with swiglu into a y view of row stride n_ff + pad starting `lead`
// floats in (both the view offset and y_stride of the epilogue's store are exercised).
SwigluRun swiglu_case(const std::shared_ptr<hv::Context>& ctx, hv::Ops& ops, ref::WType t, std::uint32_t n_ff,
                      std::uint32_t cols, std::uint32_t n_vec, std::uint32_t lead, std::mt19937& rng) {
    const halo::DType dt = ref::dtype(t);
    const std::uint32_t rows = 2 * n_ff, pad = lead == 0 ? 0 : 5;
    const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
    std::vector<float> x;
    for (std::uint32_t v = 0; v < n_vec; ++v) {
        const auto xv = ref::random_vec(cols, rng, v % 2 == 0 ? 1.0f : 8.0f);
        x.insert(x.end(), xv.begin(), xv.end());
    }
    hv::Buffer bw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
    hv::Buffer bx = upload(ctx, std::span<const float>(x));
    const std::size_t n = std::size_t{n_vec} * rows, nh = std::size_t{n_vec} * n_ff;
    const std::uint64_t ys = std::uint64_t{rows} * 4, fs = std::uint64_t{n_ff + pad} * 4;
    const std::size_t fused_floats = lead + std::size_t{n_vec} * (n_ff + pad);
    hv::Buffer yraw = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::HostCached);
    hv::Buffer ysep = hv::Buffer::create(ctx, nh * 4, hv::MemoryUsage::HostCached);
    hv::Buffer yfused = upload(ctx, std::span<const float>(std::vector<float>(fused_floats, 1e30f)));
    SwigluRun out;
    {
        hv::Stream s(ctx);
        ops.gemv(s, hv::GemvArgs{dt, bw, bx, yraw, rows, cols, n_vec});
        ops.swiglu(s, hv::EltwiseArgs{hv::BufferView(yraw, 0, 0, ys), hv::BufferView(yraw, std::uint64_t{n_ff} * 4, 0, ys),
                                      ysep, n_vec, n_ff});
        out.separate_dispatches = s.dispatch_count();
        s.submit_and_wait();
    }
    {
        hv::Stream s(ctx);
        hv::GemvArgs g{dt, bw, bx, hv::BufferView(yfused, std::uint64_t{lead} * 4, 0, fs), rows, cols, n_vec};
        g.swiglu = true;
        ops.gemv(s, g);
        out.fused_dispatches = s.dispatch_count();
        s.submit_and_wait();
    }
    out.separate = download<float>(ysep, nh);
    const auto f = download<float>(yfused, fused_floats);
    const auto raw = download<float>(yraw, n);
    for (std::size_t v = 0; v < n_vec; ++v) {
        out.fused.insert(out.fused.end(), f.begin() + lead + v * (n_ff + pad), f.begin() + lead + v * (n_ff + pad) + n_ff);
        out.gate.insert(out.gate.end(), raw.begin() + v * rows, raw.begin() + v * rows + n_ff);
        // The epilogue writes the n_ff outputs of each row and nothing else (lead and pad keep their sentinel).
        for (std::size_t p = 0; p < pad; ++p)
            EXPECT_EQ(f[lead + v * (n_ff + pad) + n_ff + p], 1e30f) << "vector " << v << " pad " << p << " was written";
    }
    for (std::size_t p = 0; p < lead; ++p) EXPECT_EQ(f[p], 1e30f) << "lead float " << p << " was written";
    return out;
}

hv::OpsOptions tree_ops() {
    hv::OpsOptions o;
    o.subgroup_reduce = false;  // the _swiglu shaders are tree builds; pin it against HALO_SUBGROUP_REDUCE in the env
    return o;
}

}  // namespace

TEST(VkHead, GemvSwigluIsBitwiseTheGemvThenSwiglu) {
    // qwen35's fused gate|up gemv (HALO_FUSE_GEMV=ffn) stores silu(gate) * up itself when the backend has
    // GemvArgs::swiglu (matvec_<type>_swiglu): one dispatch per 8 vectors instead of gemv + swiglu, and no
    // [R, 2 n_ff] intermediate. Greedy output is unchanged only if every output is bit for bit the separate
    // path's. Covered: every gemv weight type (F32 / Q8_0 on the shared quant body, the 7 SWAR mains), n_vec 1
    // (decode), 3 (MTP verify) and 9 (two dispatch chunks), a y view with an offset and a padded row stride.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx, tree_ops());
    for (const ref::WType t : {ref::WType::F32, ref::WType::Q8_0, ref::WType::Q4_K, ref::WType::Q5_K, ref::WType::Q6_K,
                               ref::WType::IQ4_XS, ref::WType::IQ4_NL, ref::WType::Q3_K, ref::WType::IQ3_S}) {
        bool pos = false, neg = false;  // over every case of this type
        for (const auto [n_ff, cols] : {std::pair{40u, 512u}, std::pair{7u, 256u}}) {
            for (const std::uint32_t n_vec : {1u, 3u, 9u}) {
                for (const std::uint32_t lead : {0u, 3u}) {
                    const std::string what = std::string(tname(t)) + " n_ff " + std::to_string(n_ff) + " cols " +
                                             std::to_string(cols) + " n_vec " + std::to_string(n_vec) + " lead " +
                                             std::to_string(lead);
                    SCOPED_TRACE(what);
                    std::mt19937 rng(static_cast<unsigned>(t) * 7919 + n_ff * 31 + cols + n_vec + lead);
                    const SwigluRun r = swiglu_case(ctx, ops, t, n_ff, cols, n_vec, lead, rng);
                    EXPECT_EQ(first_diff(r.fused, r.separate, n_ff), "") << what << " (fused vs gemv + swiglu)";
                    const std::uint32_t chunks = (n_vec + 7) / 8;
                    EXPECT_EQ(r.fused_dispatches, chunks) << what << ": the epilogue must not add dispatches";
                    EXPECT_EQ(r.separate_dispatches, chunks + 1) << what << ": reference = gemv chunks + one swiglu";
                    pos = pos || std::ranges::any_of(r.gate, [](float g) { return g > 0.5f; });
                    neg = neg || std::ranges::any_of(r.gate, [](float g) { return g < -0.5f; });
                }
            }
        }
        // Both signs of the gate reach silu (silu(g) * u is not symmetric in g and u, so swapped halves or one half
        // read twice cannot pass the bitwise checks by accident).
        EXPECT_TRUE(pos && neg) << tname(t) << ": gate sums cover both signs: > 0.5 " << pos << ", < -0.5 " << neg;
    }
}

TEST(VkHead, GemvSwigluRejectsWhatItCannotFuse) {
    // The epilogue pairs W row r with row r + rows / 2 inside one workgroup of a tree-built matvec: anything it
    // cannot do that way must throw, never store plain y where the model expects silu(gate) * up.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx, tree_ops());
    const std::uint32_t n_ff = 8, cols = 256;
    hv::Buffer w = hv::Buffer::create(ctx, 2 * n_ff * cols * 4 + 64, hv::MemoryUsage::DeviceLocal);
    hv::Buffer x = hv::Buffer::create(ctx, cols * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer v = hv::Buffer::create(ctx, 2 * n_ff * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer y = hv::Buffer::create(ctx, 2 * n_ff * 4, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx);
    const auto args = [&](halo::DType t, std::uint32_t rows) {
        hv::GemvArgs g{t, hv::BufferView(w, 0, rows * halo::tensor::row_bytes(t, cols)), hv::BufferView(x, 0, cols * 4),
                       hv::BufferView(y, 0, (rows / 2) * 4), rows, cols, 1};
        g.swiglu = true;
        return g;
    };
    EXPECT_GE(ops.swiglu_max_weight_bytes(), std::uint64_t{2} * n_ff * cols * 4) << "tree reduction: W fits";
    EXPECT_NO_THROW(ops.gemv(s, args(halo::DType::F32, 2 * n_ff))) << "F32, even rows";
    EXPECT_NO_THROW(ops.gemv(s, args(halo::DType::Q4_K, 2 * n_ff))) << "Q4_K, even rows";
    EXPECT_THROW(ops.gemv(s, args(halo::DType::F32, 2 * n_ff - 1)), halo::Error) << "odd rows";
    {
        hv::GemvArgs g = args(halo::DType::F32, 2 * n_ff);
        g.gate_n_v = n_ff;
        g.gate_dt_bias = hv::BufferView(v, 0, n_ff * 4);
        g.gate_ssm_a = hv::BufferView(v, n_ff * 4, n_ff * 4);
        EXPECT_THROW(ops.gemv(s, g), halo::Error) << "swiglu + GDN gates";
    }
    {
        hv::GemvArgs g = args(halo::DType::Q4_K, 2 * n_ff);
        g.norm_w = hv::BufferView(x, 0, cols * 4);
        EXPECT_THROW(ops.gemv(s, g), halo::Error) << "swiglu + fused norm";
    }
    EXPECT_THROW(ops.gemv_repacked(s, args(halo::DType::Q6_K, 2 * n_ff)), halo::Error) << "repacked rows";
    {
        hv::OpsOptions small = tree_ops();
        small.max_binding_bytes = 5 * cols * 4;  // 5 F32 rows per slab: W runs as row slabs
        hv::Ops slabs(ctx, small);
        EXPECT_LT(slabs.swiglu_max_weight_bytes(), std::uint64_t{2} * n_ff * cols * 4)
            << "swiglu_max_weight_bytes must report that this W does not fit (models then keep gemv + swiglu)";
        EXPECT_THROW(slabs.gemv(s, args(halo::DType::F32, 2 * n_ff)), halo::Error) << "row slabs";
    }
    {
        hv::OpsOptions sg;
        sg.subgroup_reduce = true;
        hv::Ops sg_ops(ctx, sg);
        if (sg_ops.subgroup_reduce()) {
            EXPECT_EQ(sg_ops.swiglu_max_weight_bytes(), 0u) << "subgroup_reduce on: no epilogue";
            EXPECT_THROW(sg_ops.gemv(s, args(halo::DType::Q4_K, 2 * n_ff)), halo::Error) << "subgroup_reduce on";
        }
    }
    s.submit_and_wait();
}

// ---------------------------------------------------------------- cooperative-matrix prefill GEMM (HALO_COOPMAT)

namespace {

// Round-to-nearest-even to fp16 and back: what `float16_t(v)` must do to x and the dequantized W in
// matmul_cm_main.glsl before the tensor cores multiply them.
float to_half(float v) { return halo::tensor::fp16_to_fp32(halo::tensor::fp32_to_fp16(v)); }

std::shared_ptr<hv::Context> coopmat_context(bool on) {
    hv::ContextOptions o;
    o.coopmat = on;
    return hv::Context::create(o);
}

}  // namespace

TEST(VkHead, CoopmatGemmIsTheFp16RoundedProductWithFp32Accumulation) {
    // next.md step 7: with cooperative matrices enabled, gemv on a SWAR-main weight (Q4_K / Q5_K / Q6_K /
    // IQ4_XS / IQ4_NL / Q3_K / IQ3_S) with more than
    // 8 vectors (prefill) runs matmul_cm_<type>: x and the dequantized W are rounded to fp16 and the
    // products accumulated in fp32. A product of two halves is exact in fp32, so against the fp64 sum of
    // h(W[r,c]) * h(x[t][c]) (h = fp16 round-to-nearest-even) the only error left is the fp32
    // summation: |vk - ref| <= (cols + 4) u sum_c |h(W) h(x)|. The fp32 matvec misses that bound by
    // ~100x (its inputs are not rounded to fp16), so passing it also proves the GEMM ran. Edge tiles
    // (n_vec and rows not multiples of the 32 x 32 subgroup tile), strided x / y views with a lead,
    // and that nothing outside the y rows is written.
    if (auto why = hv::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    const auto ctx = coopmat_context(true);
    if (!ctx->coopmat_enabled()) {
        GTEST_SKIP() << "device '" << ctx->info().name
                     << "' lacks f16 x f16 -> f32 16x16x16 cooperative matrices: matmul_cm_* never runs there";
    }
    hv::Ops ops(ctx);
    for (const ref::WType t : {ref::WType::Q4_K, ref::WType::Q5_K, ref::WType::Q6_K, ref::WType::IQ4_XS,
                               ref::WType::IQ4_NL, ref::WType::Q3_K, ref::WType::IQ3_S}) {
        // IQ4_NL (32-value blocks of 18 bytes) is what llama.cpp mixes use for widths that are not a multiple
        // of 256, so it also runs 288 (9 blocks: the K loop's last step is a lone block, row strides not
        // 4-byte aligned).
        std::vector<std::uint32_t> widths{256u, 1280u};
        if (t == ref::WType::IQ4_NL) widths.push_back(288u);
        for (const std::uint32_t cols : widths) {
            for (const std::uint32_t rows : {37u, 64u}) {
                for (const std::uint32_t n_vec : {9u, 31u, 32u, 33u, 70u}) {
                    const std::string what = std::string(tname(t)) + " rows " + std::to_string(rows) + " cols " +
                                             std::to_string(cols) + " n_vec " + std::to_string(n_vec);
                    SCOPED_TRACE(what);
                    std::mt19937 rng(static_cast<unsigned>(t) * 10007 + cols * 101 + rows * 7 + n_vec);
                    const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
                    const std::uint32_t xs = cols + 5, ys = rows + 3, lead = 3;
                    std::vector<float> xbuf(lead + std::size_t{n_vec} * xs, 1e30f);
                    for (std::uint32_t v = 0; v < n_vec; ++v) {
                        const auto xv = ref::random_vec(cols, rng);
                        std::copy(xv.begin(), xv.end(), xbuf.begin() + lead + std::size_t{v} * xs);
                    }
                    hv::Buffer bw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
                    hv::Buffer bx = upload(ctx, std::span<const float>(xbuf));
                    const std::vector<float> yinit(lead + std::size_t{n_vec} * ys, -7.0f);
                    hv::Buffer by = upload(ctx, std::span<const float>(yinit), hv::MemoryUsage::HostCached);
                    hv::Stream s(ctx);
                    hv::GemvArgs g;
                    g.wtype = ref::dtype(t);
                    g.w = bw;
                    g.x = hv::BufferView(bx, lead * 4, 0, xs * 4);
                    g.y = hv::BufferView(by, lead * 4, 0, ys * 4);
                    g.rows = rows;
                    g.cols = cols;
                    g.n_vec = n_vec;
                    g.allow_gemm = true;  // the prefill opt-in (GemvArgs::allow_gemm)
                    ops.gemv(s, g);
                    s.submit_and_wait();
                    const auto yb = download<float>(by, yinit.size());
                    for (std::uint32_t i = 0; i < lead; ++i) ASSERT_EQ(yb[i], -7.0f) << "y lead " << i << " written";
                    std::vector<float> hw(w.deq.size());
                    std::transform(w.deq.begin(), w.deq.end(), hw.begin(), to_half);
                    double worst = 0;
                    std::size_t bad = 0;
                    std::string first_bad;
                    for (std::uint32_t v = 0; v < n_vec; ++v) {
                        const float* xv = xbuf.data() + lead + std::size_t{v} * xs;
                        const float* got = yb.data() + lead + std::size_t{v} * ys;
                        for (std::uint32_t r = 0; r < ys - rows; ++r) {
                            ASSERT_EQ(got[rows + r], -7.0f) << "vector " << v << ": gap row " << rows + r
                                                            << " past the " << rows << " weight rows was written";
                        }
                        for (std::uint32_t r = 0; r < rows; ++r) {
                            double exact = 0, scale = 0;
                            for (std::uint32_t c = 0; c < cols; ++c) {
                                const double p = double(hw[std::size_t{r} * cols + c]) * double(to_half(xv[c]));
                                exact += p;
                                scale += std::fabs(p);
                            }
                            const double d = std::fabs(double(got[r]) - exact);
                            const double b = (cols + 4.0) * ref::k_u * scale + k_floor;
                            worst = std::max(worst, d / b);
                            if (!(d <= b) && bad++ == 0) {
                                first_bad = "vector " + std::to_string(v) + " row " + std::to_string(r) +
                                            ": got " + std::to_string(got[r]) + ", fp16-product reference " +
                                            std::to_string(exact) + ", |diff| " + std::to_string(d) + " > bound " +
                                            std::to_string(b);
                            }
                        }
                    }
                    EXPECT_EQ(bad, 0u) << what << ": " << bad << " of " << std::size_t{n_vec} * rows
                                       << " outputs outside the fp32-accumulation bound; first: " << first_bad;
                    std::cout << "[vk-head] coopmat " << what << ": worst |vk-ref|/bound = " << worst << "\n";
                }
            }
        }
    }
}

TEST(VkHead, CoopmatNeverRunsAFusedNormGemv) {
    // The coopmat GEMM has no norm prologue: a fused-norm gemv over more than 8 vectors with allow_gemm set
    // must still run the batched matvec_<type>_normed on a context with cooperative matrices enabled (where a
    // plain gemv of that shape takes matmul_cm_<type>), or it would multiply the raw, un-normalized rows.
    // Bit for bit rms_norm + the batched tree gemv, which the fp16 GEMM never is.
    if (auto why = hv::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    const auto ctx = coopmat_context(true);
    if (!ctx->coopmat_enabled()) {
        GTEST_SKIP() << "device '" << ctx->info().name
                     << "' lacks f16 x f16 -> f32 16x16x16 cooperative matrices: matmul_cm_* never runs there";
    }
    hv::Ops tree(ctx, hv::OpsOptions{.subgroup_reduce = false});
    for (const ref::WType t : {ref::WType::Q4_K, ref::WType::Q6_K, ref::WType::IQ4_XS}) {
        const std::string what = std::string(tname(t)) + " n_vec 12, coopmat context, allow_gemm";
        std::mt19937 rng(static_cast<unsigned>(t) * 613 + 12);
        const NormedRun r = normed_case(ctx, tree, tree, t, 33, 512, 12, 3, 5, rng, true);
        EXPECT_EQ(first_diff(r.fused, r.separate, 33), "") << what;
    }
}

TEST(VkHead, CoopmatOnlyReplacesSwarQuantGemvsOverEightVectors) {
    // The GEMM is not bitwise the matvec, so where it may run is part of the contract: only SWAR-main
    // (Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL / Q3_K / IQ3_S) gemvs with n_vec > 8 that opt in (GemvArgs::allow_gemm, prefill rows) on a
    // context that enabled it. Without the opt-in (decode / MTP verify, which can exceed 8 vectors:
    // mtp_max_draft 8, or several sequences per forward) and for every other weight type the batch rows
    // (F32, Q8_0) stay bitwise their own n_vec = 1 matvec; coopmat = false never enables it, whatever
    // HALO_COOPMAT says.
    if (auto why = hv::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    EXPECT_FALSE(coopmat_context(false)->coopmat_enabled()) << "ContextOptions::coopmat = false enabled it";
    const auto ctx = coopmat_context(true);
    if (!ctx->coopmat_enabled()) GTEST_SKIP() << "device '" << ctx->info().name << "' lacks cooperative matrices";
    hv::Ops ops(ctx);
    const std::uint32_t rows = 37, cols = 512;
    for (const ref::WType t : {ref::WType::F32, ref::WType::Q8_0, ref::WType::Q4_K, ref::WType::Q5_K, ref::WType::Q6_K,
                               ref::WType::IQ4_XS, ref::WType::IQ4_NL, ref::WType::Q3_K, ref::WType::IQ3_S}) {
        const bool cm_type = t != ref::WType::F32 && t != ref::WType::Q8_0;
        for (const std::uint32_t n_vec : {1u, 8u, 9u, 20u}) {
            for (const bool allow : {true, false}) {
                const std::string what = std::string(tname(t)) + " n_vec " + std::to_string(n_vec) + (allow ? " allow_gemm" : " exact");
                SCOPED_TRACE(what);
                std::mt19937 rng(static_cast<unsigned>(t) * 31 + n_vec);
                const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
                std::vector<float> x;
                for (std::uint32_t v = 0; v < n_vec; ++v) {
                    const auto xv = ref::random_vec(cols, rng);
                    x.insert(x.end(), xv.begin(), xv.end());
                }
                hv::Buffer bw = upload(ctx, std::span<const std::uint8_t>(w.bytes));
                hv::Buffer bx = upload(ctx, std::span<const float>(x));
                const std::uint64_t ybytes = std::uint64_t{n_vec} * rows * 4;
                hv::Buffer yb = hv::Buffer::create(ctx, ybytes, hv::MemoryUsage::HostCached);
                hv::Buffer y1 = hv::Buffer::create(ctx, ybytes, hv::MemoryUsage::HostCached);
                hv::Stream s(ctx);
                hv::GemvArgs g{ref::dtype(t), bw, bx, yb, rows, cols, n_vec};
                g.allow_gemm = allow;
                ops.gemv(s, g);
                for (std::uint32_t v = 0; v < n_vec; ++v) {
                    ops.matvec(s, ref::dtype(t), bw, hv::BufferView(bx, std::uint64_t{v} * cols * 4, cols * 4),
                               hv::BufferView(y1, std::uint64_t{v} * rows * 4, rows * 4), rows, cols);
                }
                s.submit_and_wait();
                const auto a = download<float>(yb, std::size_t{n_vec} * rows);
                const auto b = download<float>(y1, std::size_t{n_vec} * rows);
                if (cm_type && n_vec > 8 && allow) {
                    EXPECT_FALSE(bitwise(a, b)) << what << ": bitwise the per-vector matvec, so the GEMM did not run";
                } else {
                    EXPECT_TRUE(bitwise(a, b)) << what << ": not bitwise the per-vector matvec, so the GEMM (or "
                                                          "something else) replaced the matvec where it must not";
                }
            }
        }
    }
}

// ---------------------------------------------------------------- batch cost (micro-benchmark)

// next.md step 1's target is R = 3 costing <= 1.1x R = 1. Disabled, so no gate or CI runs it: it asserts
// no timing, it prints one line per type, reduction and batch size. Run it with nothing else on the GPU
// (gpu_busy_percent <= 5), else the numbers are not measurements:
//   test_vulkan_head --gtest_also_run_disabled_tests --gtest_filter=VkHead.DISABLED_GemvBatchCost
// GB/s counts the weight bytes once per gemv, so a batch that reads them once shows the same GB/s as R = 1.
TEST(VkHead, DISABLED_GemvBatchCost) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    // ~14 MB of Q5_K weights per copy. One copy fits the last-level cache of a Strix Halo (32 MB), so the
    // gemvs rotate over several copies: each one reads its weights from memory, as a trunk layer does.
    constexpr std::uint32_t rows = 4096, cols = 5120, copies = 8, per_submit = 2 * copies, repeats = 7;
    for (const ref::WType t : {ref::WType::Q4_K, ref::WType::Q5_K, ref::WType::Q6_K, ref::WType::IQ4_XS}) {
        std::mt19937 rng(static_cast<unsigned>(t));
        const ref::Weights w = ref::random_weights(t, rows, cols, rng, 14);
        const auto xv = ref::random_vec(std::size_t{4} * cols, rng);
        std::vector<hv::Buffer> bw;
        bw.reserve(copies);
        for (std::uint32_t i = 0; i < copies; ++i) bw.push_back(upload(ctx, std::span<const std::uint8_t>(w.bytes)));
        hv::Buffer bx = upload(ctx, std::span<const float>(xv));
        hv::Buffer by = hv::Buffer::create(ctx, std::uint64_t{4} * rows * 4, hv::MemoryUsage::DeviceLocal);
        for (const bool sg : {false, true}) {
            hv::Ops ops(ctx, hv::OpsOptions{.subgroup_reduce = sg});
            if (sg && !ops.subgroup_reduce()) continue;
            hv::Stream s(ctx);
            double one = 0;
            for (const std::uint32_t n_vec : {1u, 2u, 3u, 4u}) {
                hv::GemvArgs g{ref::dtype(t), bw[0], hv::BufferView(bx, 0, 0, cols * 4),
                               hv::BufferView(by, 0, 0, rows * 4), rows, cols, n_vec};
                double best = std::numeric_limits<double>::infinity();
                // Round 0 is the warm-up (pipeline creation, clocks) and is not counted.
                for (std::uint32_t round = 0; round <= repeats; ++round) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (std::uint32_t i = 0; i < per_submit; ++i) {
                        g.w = bw[i % copies];
                        ops.gemv(s, g);
                    }
                    s.submit_and_wait();
                    const std::chrono::duration<double> d = std::chrono::steady_clock::now() - t0;
                    if (round > 0) best = std::min(best, d.count() / per_submit);
                }
                if (n_vec == 1) one = best;
                std::cout << "[vk-head] batch cost " << tname(t) << (sg ? " sg  " : " tree") << " R " << n_vec
                          << ": " << best * 1e3 << " ms per gemv, " << double(w.bytes.size()) / best / 1e9
                          << " GB/s, " << best / one << "x R=1\n";
            }
        }
    }
}
