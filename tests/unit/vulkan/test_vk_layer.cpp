// Differential tests of the Vulkan layer operators (WS-F2 V1) against halo::cpu on the SAME
// host arrays (TRD §30; code review M-2). Verified on lavapipe only (DECISIONS D-001).
//
// Where the Vulkan kernel does only IEEE +, *, sqrt-free arithmetic in the CPU op's order
// (uncontracted, `precise`), the result must be BIT-IDENTICAL:
//   ADD, the h of ADD+RMS_NORM, PARTIAL_ROPE (host cos/sin table), the conv1d state and
//   slots (copies of inputs).
// Where a transcendental is involved, the bound is per element, relative to the CPU value:
//   |vk - cpu| <= f * u * |cpu| + FLT_MIN   (u = 2^-24; FLT_MIN absorbs a device that flushes
//                                            denormal results)
// with f from Vulkan's precision rules (exp: 3 + 2|x| ULP; division: 2.5 ULP; + - *
// correctly rounded) plus the CPU's (libm exp / log1p <= 1 ULP), term by term:
//   sigmoid(x) = 1/(1+exp(-x)):  vk 3+2|x| (exp) + 1 (add) + 2.5 (div)  + cpu 3        -> 10 + 2|x|  (12 used)
//   silu(x)    = x/(1+exp(-x)):  same                                                   -> 12 + 2|x|
//   swiglu     = silu(g)*up, mul_sigmoid = a*sigmoid(g): + 1 (vk mul) + 1 (cpu mul)     -> 14 + 2|g|
//   softplus(s) = log1p(exp(s)): exp 3+2|s| (the condition of log1p(e) in e is <= 1), plus
//     halo_log1p (series: 24 Horner steps ~ 6 ULP; log branch: 2^-21 absolute on a result
//     >= log 1.5 ~ 20 ULP) + cpu 2                                                      -> 26 + 2|s|
//   g = ssm_a * softplus(s): + 2 (one mul each side)  (s = a + dt is the same IEEE add)  -> 28 + 2|s| (32 used)
//   gated norm: the rms_norm bound of test_vk_ops (reduction of cols squares on both
//     sides + sqrt/div) + silu(z) (12 + 2|z|) + 3 muls per side                        -> rtol + (18 + 2|z|)
//   conv1d out = silu(acc), acc bit-identical                                           -> 12 + 2|acc|
// Every bound is fixed a priori; observed ratios are printed.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "cpu_kernels/reference.h"
#include "halo/backends/cpu/ops.h"
#include "halo/backends/vulkan/ops.h"
#include "halo/core/error.h"
#include "vk_test_util.h"

#pragma GCC diagnostic ignored "-Wdouble-promotion"

namespace hv = halo::vulkan;
namespace hc = halo::cpu;
namespace ct = halo::cpu::test;
using hv::test::bitwise;
using hv::test::download;
using hv::test::upload;

namespace {

constexpr double k_u = 0x1p-24;
constexpr double k_floor = 1.1754943508222875e-38;  // FLT_MIN
constexpr std::uint32_t k_cpu_lanes = 8;

/// max over i of |vk - cpu| / (f(i) * u * |cpu| + floor); EXPECTs <= 1; prints the ratio.
template <class F>
double check_rel(std::span<const float> vk, std::span<const float> cpu, F f, const std::string& what) {
    EXPECT_EQ(vk.size(), cpu.size()) << what;
    double worst = 0;
    std::size_t at = 0;
    for (std::size_t i = 0; i < std::min(vk.size(), cpu.size()); ++i) {
        const double d = std::abs(double(vk[i]) - double(cpu[i]));
        const double tol = f(i) * k_u * std::abs(double(cpu[i])) + k_floor;
        const double r = std::isfinite(double(vk[i])) ? d / tol : std::numeric_limits<double>::infinity();
        if (r > worst) {
            worst = r;
            at = i;
        }
    }
    EXPECT_LE(worst, 1.0) << what << ": worst at " << at << " vk " << vk[at] << " cpu " << cpu[at];
    std::cout << "[vk-layer] " << what << ": worst |vk-cpu|/bound = " << worst << "\n";
    return worst;
}

double rms_rtol(std::uint32_t cols, std::uint32_t wg) {
    return (std::ceil(double(cols) / wg) + std::log2(double(wg)) + 16.0) +
           (std::ceil(double(cols) / k_cpu_lanes) + std::log2(double(k_cpu_lanes)) + 16.0);
}

hc::ConstRows crows(const std::vector<float>& v, std::size_t rows, std::size_t cols, std::size_t stride = 0) {
    return {v.data(), rows, cols, stride == 0 ? cols : stride};
}
hc::Rows mrows(std::vector<float>& v, std::size_t rows, std::size_t cols, std::size_t stride = 0) {
    return {v.data(), rows, cols, stride == 0 ? cols : stride};
}

}  // namespace

// ---------------------------------------------------------------- CONV1D_SHORT

namespace {

void conv_case(const std::shared_ptr<hv::Context>& ctx, std::uint32_t T, std::uint32_t C, std::uint32_t K,
               std::uint32_t n_slots, bool in_place, std::uint64_t seed) {
    const std::string what = "conv1d T=" + std::to_string(T) + " C=" + std::to_string(C) + " K=" + std::to_string(K) +
                             " slots=" + std::to_string(n_slots) + (in_place ? " in-place" : "");
    hv::Ops ops(ctx);
    ct::Rng rng(seed);
    const std::vector<float> x = rng.normal(std::size_t{T} * C, 1.5f);
    const std::vector<float> w = rng.normal(std::size_t{C} * K, 0.6f);
    const std::size_t hist = K - 1;
    const std::vector<float> s0 = rng.normal(hist * C, 1.0f);
    const float sentinel = 99.0f;
    // CPU on the same arrays.
    std::vector<float> st_cpu = s0, out_cpu(x.size()), sl_cpu(std::size_t{n_slots} * hist * C, sentinel);
    hc::causal_conv1d_silu(crows(x, T, C), crows(w, C, K), mrows(st_cpu, hist, C), mrows(out_cpu, T, C), nullptr,
                           sl_cpu);
    // Vulkan.
    hv::Buffer bx = upload(ctx, std::span<const float>(x), hv::MemoryUsage::HostCached);
    hv::Buffer bw = upload(ctx, std::span<const float>(w));
    hv::Buffer bs = upload(ctx, std::span<const float>(s0.empty() ? std::vector<float>{0.0f} : s0),
                           hv::MemoryUsage::HostCached);
    hv::Buffer bo = hv::Buffer::create(ctx, x.size() * 4, hv::MemoryUsage::HostCached);
    const std::vector<float> sl_init(std::max<std::size_t>(sl_cpu.size(), 1), sentinel);
    hv::Buffer bsl = upload(ctx, std::span<const float>(sl_init), hv::MemoryUsage::HostCached);
    hv::Conv1dArgs a;
    a.x = bx;
    a.weight = bw;
    if (hist > 0) a.conv_state = bs;
    a.out = in_place ? hv::BufferView(bx) : hv::BufferView(bo);
    if (n_slots > 0) a.state_slots = bsl;
    a.n_tokens = T;
    a.channels = C;
    a.kernel = K;
    a.n_slots = n_slots;
    hv::Stream s(ctx);
    ops.causal_conv1d_silu(s, a);
    s.submit_and_wait();
    const auto out = download<float>(in_place ? bx : bo, x.size());
    // |acc| (fp64, error-bound scale only).
    std::vector<double> acc(x.size());
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t c = 0; c < C; ++c) {
            double v = 0;
            for (std::size_t j = 0; j < K; ++j) {
                const std::ptrdiff_t src = std::ptrdiff_t(t) - std::ptrdiff_t(hist) + std::ptrdiff_t(j);
                const double in = src >= 0 ? x[std::size_t(src) * C + c] : s0[std::size_t(std::ptrdiff_t(hist) + src) * C + c];
                v += double(w[c * K + j]) * in;
            }
            acc[t * C + c] = std::abs(v);
        }
    check_rel(out, out_cpu, [&](std::size_t i) { return 12.0 + 2.0 * acc[i] * 1.001 + 1.0; }, what + " out");
    if (hist > 0) {
        EXPECT_TRUE(bitwise(download<float>(bs, s0.size()), st_cpu)) << what << ": conv_state not bit-identical";
    }
    if (n_slots > 0) {
        EXPECT_TRUE(bitwise(download<float>(bsl, sl_cpu.size()), sl_cpu))
            << what << ": slots not bit-identical (incl. untouched slots >= T)";
    }
}

}  // namespace

TEST(VkLayer, Conv1dSiluMatchesCpuStateAndSlotsBitwise) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    conv_case(ctx, 1, 10240, 4, 0, false, 1);   // decode, real channels
    conv_case(ctx, 5, 10240, 4, 4, false, 2);   // MTP verify with slots
    conv_case(ctx, 3, 300, 4, 6, false, 3);     // slots beyond T untouched
    conv_case(ctx, 70, 257, 4, 0, true, 4);     // prefill-like, out aliases x
    conv_case(ctx, 4, 64, 8, 2, false, 5);      // max kernel
    conv_case(ctx, 3, 50, 1, 0, false, 6);      // kernel 1 (no state)
}

namespace {

/// Ring form (ADR-001 §5.3) vs the legacy conv_state + slots form: bit-identical values at
/// modular slab positions; the input slot and unwritten physical slots stay untouched.
void conv_ring_case(const std::shared_ptr<hv::Context>& ctx, std::uint32_t T, std::uint32_t C, std::uint32_t K,
                    std::uint32_t n_slots, std::uint32_t P, std::uint32_t live, std::uint64_t seed) {
    const std::string what = "conv1d ring T=" + std::to_string(T) + " C=" + std::to_string(C) + " K=" +
                             std::to_string(K) + " slots=" + std::to_string(n_slots) + " P=" + std::to_string(P) +
                             " live=" + std::to_string(live);
    hv::Ops ops(ctx);
    ct::Rng rng(seed);
    const std::vector<float> x = rng.normal(std::size_t{T} * C, 1.5f);
    const std::vector<float> w = rng.normal(std::size_t{C} * K, 0.6f);
    const std::size_t hist = K - 1;
    const std::size_t sn = hist * C;
    const std::vector<float> s0 = rng.normal(sn, 1.0f);
    const float sentinel = 99.0f;
    // CPU reference: the ring overload over a host slab (bit-identical to the slot form,
    // tests/unit/cpu_kernels) — the Vulkan kernel must match it bit for bit (state/slots are
    // pure copies; the conv accumulation order is shared).
    std::vector<float> slab_cpu(std::size_t{P} * sn, sentinel);
    std::copy(s0.begin(), s0.end(), slab_cpu.begin() + static_cast<std::ptrdiff_t>(live * sn));
    // The device starts from this untouched slab (sentinel + live state), not from the CPU's
    // result: uploading slab_cpu after the CPU call would pre-fill every expected value and hide
    // a slot or final-state store the kernel skipped.
    const std::vector<float> slab_in = slab_cpu;
    std::vector<float> out_cpu(x.size());
    hc::causal_conv1d_silu(crows(x, T, C), crows(w, C, K),
                           hc::StateRingView{std::span<float>(slab_cpu), P, live, n_slots}, mrows(out_cpu, T, C));
    // Vulkan.
    hv::Buffer bx = upload(ctx, std::span<const float>(x), hv::MemoryUsage::HostCached);
    hv::Buffer bw = upload(ctx, std::span<const float>(w));
    hv::Buffer bs = upload(ctx, std::span<const float>(slab_in), hv::MemoryUsage::HostCached);
    hv::Buffer bo = hv::Buffer::create(ctx, x.size() * 4, hv::MemoryUsage::HostCached);
    hv::Conv1dArgs a;
    a.x = bx;
    a.weight = bw;
    if (hist > 0) a.conv_state = bs;
    a.out = bo;
    a.n_tokens = T;
    a.channels = C;
    a.kernel = K;
    a.n_slots = n_slots;
    a.ring = hv::GdnRing{P, live};
    hv::Stream s(ctx);
    ops.causal_conv1d_silu(s, a);
    s.submit_and_wait();
    // out uses the device exp in SiLU (same bound as the legacy form's test); the state
    // placement is pure copies and must be bit-identical to the CPU ring overload's slab.
    const auto out = download<float>(bo, x.size());
    std::vector<double> acc(x.size());
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t c = 0; c < C; ++c) {
            double v = 0;
            for (std::size_t j = 0; j < K; ++j) {
                const std::ptrdiff_t src = std::ptrdiff_t(t) - std::ptrdiff_t(hist) + std::ptrdiff_t(j);
                const double in = src >= 0 ? x[std::size_t(src) * C + c] : s0[std::size_t(std::ptrdiff_t(hist) + src) * C + c];
                v += double(w[c * K + j]) * in;
            }
            acc[t * C + c] = std::abs(v);
        }
    check_rel(out, out_cpu, [&](std::size_t i) { return 12.0 + 2.0 * acc[i] * 1.001 + 1.0; }, what + " out");
    if (hist > 0) {
        EXPECT_TRUE(bitwise(download<float>(bs, slab_cpu.size()), slab_cpu)) << what << ": slab not bit-identical";
    }
}

}  // namespace

TEST(VkLayer, Conv1dRingMatchesCpuBitwise) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    conv_ring_case(ctx, 1, 10240, 4, 0, 2, 0, 11);     // decode, real channels
    conv_ring_case(ctx, 1, 300, 4, 0, 2, 1, 12);       // decode at live=1 (wrap)
    conv_ring_case(ctx, 5, 10240, 4, 4, 5, 3, 13);     // verify with slots
    conv_ring_case(ctx, 3, 300, 4, 5, 6, 5, 14);       // slots past T untouched, wrap
    conv_ring_case(ctx, 70, 257, 4, 0, 3, 2, 15);      // prefill-like
}

TEST(VkLayer, Conv1dRingValidation) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    hv::Buffer x = hv::Buffer::create(ctx, 4 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer w = hv::Buffer::create(ctx, 64 * 4 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer slab = hv::Buffer::create(ctx, 3 * 3 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer o = hv::Buffer::create(ctx, 4 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx);
    auto base = [&] {
        hv::Conv1dArgs a;
        a.x = x;
        a.weight = w;
        a.conv_state = slab;
        a.out = o;
        a.n_tokens = 4;
        a.channels = 64;
        a.kernel = 4;
        a.ring = hv::GdnRing{3, 0};
        return a;
    };
    EXPECT_NO_THROW(ops.causal_conv1d_silu(s, base()));
    auto a = base();
    a.ring = hv::GdnRing{1, 0};  // P < 2
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error);
    a = base();
    a.ring = hv::GdnRing{3, 3};  // live >= P
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error);
    a = base();
    a.n_slots = 3;  // slots > P-1
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error);
    a = base();
    a.state_slots = slab;  // slots view must be unset with a ring
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error);
    s.submit_and_wait();
}

// Replayable ring form (next.md step 4): the live slot read from a device word. One recording,
// replayed over rewritten words, must equal a push-constant ring call at the same live slot bit
// for bit (out and the whole slab); a word >= p sets k_status_bad_index and writes nothing.
TEST(VkLayer, Conv1dRingReadsItsLiveSlotOnTheDeviceAndReplaysAtNewSlots) {
    for (const char* name : {"HALO_VK_OP_TIMINGS", "HALO_VK_SYNC_EVERY"}) {
        if (const char* v = std::getenv(name); v != nullptr && *v != '\0')
            GTEST_SKIP() << name << " is set: no recording is replayable";
    }
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    struct Case {
        std::uint32_t T, C, n_slots, P;
        std::vector<std::uint32_t> lives;  // [0] is recorded, the rest replayed
    };
    // MTP-verify shape with slots over two workgroups of channels: a slot, the wrap (live p-1),
    // slot 0, one past p, a word that would wrap the slot arithmetic, a clean slot again. Then
    // the real 27B decode shape (T = 1, 10240 channels, P = 2).
    const Case cases[] = {{3, 300, 2, 4, {1, 3, 0, 4, 0xFFFFFFFFu, 2}}, {1, 10240, 0, 2, {0, 1, 2, 0}}};
    constexpr std::uint32_t K = 4;
    for (const Case& c : cases) {
        const std::string label = "T=" + std::to_string(c.T) + " C=" + std::to_string(c.C) + " P=" + std::to_string(c.P);
        SCOPED_TRACE(label);
        hv::Ops ops(ctx);
        ct::Rng rng(500 + c.T);
        const std::vector<float> x = rng.normal(std::size_t{c.T} * c.C, 1.5f);
        const std::vector<float> w = rng.normal(std::size_t{c.C} * K, 0.6f);
        const std::size_t sn = std::size_t{K - 1} * c.C;
        // Every physical slot holds its own state, so reading the wrong one shows in out.
        const std::vector<float> img = rng.normal(std::size_t{c.P} * sn, 1.0f);
        hv::Buffer bx = upload(ctx, std::span<const float>(x));
        hv::Buffer bw = upload(ctx, std::span<const float>(w));
        hv::Buffer slab_d = upload(ctx, std::span<const float>(img), hv::MemoryUsage::HostCached);
        hv::Buffer slab_r = upload(ctx, std::span<const float>(img), hv::MemoryUsage::HostCached);
        hv::Buffer out_d = hv::Buffer::create(ctx, x.size() * 4, hv::MemoryUsage::HostCached);
        hv::Buffer out_r = hv::Buffer::create(ctx, x.size() * 4, hv::MemoryUsage::HostCached);
        // The word sits at byte 8 and the status at byte 4, so their view offsets are used.
        hv::Buffer word = hv::Buffer::create(ctx, 16, hv::MemoryUsage::HostCached);
        hv::Buffer status = hv::Buffer::create(ctx, 8, hv::MemoryUsage::HostCached);
        word.upload(std::span<const std::uint32_t>(std::vector<std::uint32_t>{7, 7, c.lives[0], 7}));
        auto args = [&](hv::Buffer& slab, hv::Buffer& out, std::uint32_t live) {
            hv::Conv1dArgs a;
            a.x = bx;
            a.weight = bw;
            a.conv_state = slab;
            a.out = out;
            a.n_tokens = c.T;
            a.channels = c.C;
            a.kernel = K;
            a.n_slots = c.n_slots;
            a.ring = hv::GdnRing{c.P, live};
            return a;
        };
        hv::Conv1dArgs dev = args(slab_d, out_d, 0);
        dev.live_word = hv::BufferView(word, 8, 4);
        dev.live_status = hv::BufferView(status, 4, 4);
        hv::Stream ds(ctx);
        std::vector<std::uint32_t> prev_out;
        for (std::size_t i = 0; i < c.lives.size(); ++i) {
            const std::uint32_t live = c.lives[i];
            SCOPED_TRACE("step " + std::to_string(i) + " live word " + std::to_string(live));
            if (i == 0) {
                ops.causal_conv1d_silu(ds, dev);
                ds.submit_and_wait();
                ASSERT_TRUE(ds.replayable()) << "a lone conv recording should be replayable";
            } else {
                slab_d.upload(std::span<const float>(img));  // every step starts from the same slab
                word.upload(std::span<const std::uint32_t>(&live, 1), 8);
                ds.replay();
                ds.wait();
            }
            const bool valid = live < c.P;
            EXPECT_EQ(hv::read_status(status, 4), valid ? 0u : hv::k_status_bad_index)
                << "device live index status: word " << live << " vs ring p " << c.P;
            const std::vector<std::uint32_t> got_out = download<std::uint32_t>(out_d, x.size());
            const std::vector<float> got_slab = download<float>(slab_d, img.size());
            if (!valid) {
                EXPECT_TRUE(bitwise(got_slab, img)) << "a live word >= p must leave the whole slab untouched";
                EXPECT_EQ(got_out, prev_out) << "a live word >= p must leave out untouched";
                continue;
            }
            slab_r.upload(std::span<const float>(img));
            hv::Stream rs(ctx);
            ops.causal_conv1d_silu(rs, args(slab_r, out_r, live));
            rs.submit_and_wait();
            EXPECT_EQ(got_out, download<std::uint32_t>(out_r, x.size()))
                << "out differs from a push-constant ring call at live " << live;
            const std::vector<float> want_slab = download<float>(slab_r, img.size());
            for (std::uint32_t p = 0; p < c.P; ++p) {
                EXPECT_TRUE(bitwise(std::vector<float>(got_slab.begin() + std::ptrdiff_t(p * sn),
                                                       got_slab.begin() + std::ptrdiff_t((p + 1) * sn)),
                                    std::vector<float>(want_slab.begin() + std::ptrdiff_t(p * sn),
                                                       want_slab.begin() + std::ptrdiff_t((p + 1) * sn))))
                    << "physical slot " << p << " differs from a push-constant ring call at live " << live;
            }
            prev_out = got_out;
        }
    }
}

TEST(VkLayer, Conv1dRingDeviceLiveIndexValidation) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    hv::Buffer x = hv::Buffer::create(ctx, 4 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer w = hv::Buffer::create(ctx, 64 * 4 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer slab = hv::Buffer::create(ctx, 3 * 3 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer o = hv::Buffer::create(ctx, 4 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer misc = hv::Buffer::create(ctx, 64, hv::MemoryUsage::DeviceLocal);
    misc.upload(std::span<const std::uint32_t>(std::vector<std::uint32_t>(16, 0u)));  // live word 0: a valid slot
    hv::Stream s(ctx);
    auto base = [&] {
        hv::Conv1dArgs a;
        a.x = x;
        a.weight = w;
        a.conv_state = slab;
        a.out = o;
        a.n_tokens = 4;
        a.channels = 64;
        a.kernel = 4;
        a.ring = hv::GdnRing{3, 0};
        a.live_word = hv::BufferView(misc, 0, 4);
        a.live_status = hv::BufferView(misc, 32, 4);
        return a;
    };
    EXPECT_NO_THROW(ops.causal_conv1d_silu(s, base())) << "the device live index form should be accepted";
    auto a = base();
    a.ring = hv::GdnRing{3, 1};
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "ring.live != 0 with live_word";
    a = base();
    a.ring.reset();
    a.conv_state = hv::BufferView(slab, 0, 3 * 64 * 4);
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "live_word without a ring";
    a = base();
    a.kernel = 1;  // no conv state: nothing for a live index to select
    a.conv_state = {};
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "live_word with kernel 1";
    a = base();
    a.live_status = {};
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "live_word without live_status";
    a = base();
    a.live_word = {};
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "live_status without live_word";
    a = base();
    a.live_word = hv::BufferView(o, 0, 4);
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "live_word overlapping out";
    a = base();
    a.live_word = hv::BufferView(slab, 0, 4);
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "live_word overlapping the slab";
    a = base();
    a.live_status = hv::BufferView(misc, 0, 4);
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "live_status overlapping live_word";
    a = base();
    a.live_status = hv::BufferView(x, 0, 4);
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "live_status overlapping x";
    a = base();
    a.live_status = hv::BufferView(slab, 0, 4);
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error) << "live_status overlapping the slab";
    s.submit_and_wait();
    EXPECT_EQ(hv::read_status(misc, 32), 0u) << "the accepted call's live word 0 is inside the ring";
}

TEST(VkLayer, Conv1dValidation) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    hv::Buffer x = hv::Buffer::create(ctx, 4 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer w = hv::Buffer::create(ctx, 64 * 4 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer st = hv::Buffer::create(ctx, 3 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer o = hv::Buffer::create(ctx, 4 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx);
    auto base = [&] {
        hv::Conv1dArgs a;
        a.x = x;
        a.weight = w;
        a.conv_state = st;
        a.out = o;
        a.n_tokens = 4;
        a.channels = 64;
        a.kernel = 4;
        return a;
    };
    EXPECT_NO_THROW(ops.causal_conv1d_silu(s, base()));
    auto a = base();
    a.kernel = 9;
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error);
    a = base();
    a.out = hv::BufferView(x, 4, 4 * 64 * 4 - 4);  // partial overlap with x
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error);
    a = base();
    a.conv_state = hv::BufferView(o, 0, 3 * 64 * 4);  // state overlaps out
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error);
    a = base();
    a.n_slots = 2;  // no slots view
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error);
    a = base();
    a.n_tokens = 5;  // x too small
    EXPECT_THROW(ops.causal_conv1d_silu(s, a), halo::Error);
    s.submit_and_wait();
}

// ---------------------------------------------------------------- GATED_NORM, per-head RMS_NORM

TEST(VkLayer, GatedRmsNormMatchesCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    for (const bool in_place : {false, true}) {
        hv::Ops ops(ctx);
        const std::uint32_t rows = 3 * 48, cols = 128;  // T = 3 tokens x 48 value heads, d_v 128
        ct::Rng rng(20 + in_place);
        auto x = rng.normal(std::size_t{rows} * cols, 2.0f);
        // Rows 0..7 are tiny (mean x^2 ~ 1e-6, the size of eps), so eps changes them by
        // tens of percent: a kernel that drops or misplaces eps is visible (it is not on
        // O(1) rows, where eps moves the result by ~2 ULP).
        for (std::size_t i = 0; i < 8 * std::size_t{cols}; ++i) x[i] *= 5e-4f;
        const auto z = rng.normal(std::size_t{rows} * cols, 3.0f);
        const auto w = rng.normal(cols, 1.0f);
        std::vector<float> cpu(x.size());
        hc::gated_rms_norm(crows(x, rows, cols), w, crows(z, rows, cols), 1e-6f, mrows(cpu, rows, cols));
        hv::Buffer bx = upload(ctx, std::span<const float>(x), hv::MemoryUsage::HostCached);
        hv::Buffer bz = upload(ctx, std::span<const float>(z));
        hv::Buffer bw = upload(ctx, std::span<const float>(w));
        hv::Buffer bo = hv::Buffer::create(ctx, x.size() * 4, hv::MemoryUsage::HostCached);
        hv::Stream s(ctx);
        ops.gated_rms_norm(s, hv::GatedNormArgs{bx, bz, bw, in_place ? hv::BufferView(bx) : hv::BufferView(bo), rows,
                                                cols, 1e-6f});
        s.submit_and_wait();
        const auto got = download<float>(in_place ? bx : bo, x.size());
        const double rt = rms_rtol(cols, ops.options().reduce_workgroup);
        check_rel(got, cpu, [&](std::size_t i) { return rt + 18.0 + 2.0 * std::abs(double(z[i])); },
                  std::string("gated_rms_norm 144x128") + (in_place ? " in place (out = x)" : ""));
    }
}

// The tolerance test above can't see the operation order: (w * (x * inv)) * silu(z) and, say,
// ((w * x) * inv) * silu(z) are both well inside its bound. This pins it: IEEE * is commutative,
// so the HF order is bit for bit Ops::swiglu(z, Ops::rms_norm(x, w)) = silu(z) * ((x * inv) * w),
// with the same reduction (both norm kernels take sum/tree/inv from common/rms_norm_tree.glsl at
// reduce_workgroup) and the same `precise` halo_silu. cpu::gated_rms_norm has the same order.
TEST(VkLayer, GatedRmsNormIsRmsNormThenSwigluBitwise) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    struct Shape {
        std::uint32_t rows, cols;
    };
    // 144x128: the model's T x n_v_heads x d_v (cols < workgroup: idle lanes add 0); 3x640: a
    // row longer than the workgroup (several squares per lane), cols not a multiple of it.
    for (const Shape sh : {Shape{3 * 48, 128}, Shape{3, 640}}) {
        hv::Ops ops(ctx);
        const std::size_t n = std::size_t{sh.rows} * sh.cols;
        ct::Rng rng(90 + sh.cols);
        auto x = rng.normal(n, 2.0f);
        for (std::size_t i = 0; i < 2 * std::size_t{sh.cols}; ++i) x[i] *= 5e-4f;  // eps-sized rows
        const auto z = rng.normal(n, 3.0f);
        const auto w = rng.normal(sh.cols, 1.0f);
        hv::Buffer bx = upload(ctx, std::span<const float>(x));
        hv::Buffer bz = upload(ctx, std::span<const float>(z));
        hv::Buffer bw = upload(ctx, std::span<const float>(w));
        hv::Buffer bg = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::HostCached);
        hv::Buffer bn = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::DeviceLocal);
        hv::Buffer bc = hv::Buffer::create(ctx, n * 4, hv::MemoryUsage::HostCached);
        hv::Stream s(ctx);
        ops.gated_rms_norm(s, hv::GatedNormArgs{bx, bz, bw, bg, sh.rows, sh.cols, 1e-6f});
        ops.rms_norm(s, bx, bw, bn, sh.rows, sh.cols, 1e-6f);
        ops.swiglu(s, hv::EltwiseArgs{bz, bn, bc, sh.rows, sh.cols});
        s.submit_and_wait();
        const std::string what = "gated_rms_norm " + std::to_string(sh.rows) + "x" + std::to_string(sh.cols) +
                                 " wg" + std::to_string(ops.options().reduce_workgroup);
        EXPECT_TRUE(bitwise(download<float>(bg, n), download<float>(bc, n), what))
            << "gated_rms_norm != Ops::swiglu(z, Ops::rms_norm(x, w)): its order is no longer "
            << "(w * (x * inv)) * silu(z) with rms_norm's inv";
    }
}

TEST(VkLayer, PerHeadQkRmsNormOnInterleavedQGateRows) {
    // attn_q output rows are [n_head x (256 Q | 256 gate)] (D-004). Per-head q-norm reads the
    // Q halves as rows = T * n_head of 256 with row stride 512 (no de-interleave copy); the
    // k-norm reads dense [n_kv x 256] rows. Output into distinct buffers (ADR-001 §5.2).
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const std::uint32_t T = 3, nh = 24, nkv = 4, hd = 256;
    ct::Rng rng(30);
    const auto qg = rng.normal(std::size_t{T} * nh * 2 * hd, 2.0f);
    const auto k = rng.normal(std::size_t{T} * nkv * hd, 2.0f);
    const auto wq = rng.normal(hd), wk = rng.normal(hd);
    std::vector<float> q_cpu(std::size_t{T} * nh * hd), k_cpu(k.size());
    hc::rms_norm(hc::ConstRows(qg.data(), T * nh, hd, 2 * hd), wq, 1e-6f, mrows(q_cpu, T * nh, hd));
    hc::rms_norm(crows(k, T * nkv, hd), wk, 1e-6f, mrows(k_cpu, T * nkv, hd));
    hv::Buffer bqg = upload(ctx, std::span<const float>(qg));
    hv::Buffer bk = upload(ctx, std::span<const float>(k));
    hv::Buffer bwq = upload(ctx, std::span<const float>(wq)), bwk = upload(ctx, std::span<const float>(wk));
    hv::Buffer bq_out = hv::Buffer::create(ctx, q_cpu.size() * 4, hv::MemoryUsage::HostCached);
    hv::Buffer bk_out = hv::Buffer::create(ctx, k_cpu.size() * 4, hv::MemoryUsage::HostCached);
    hv::Stream s(ctx);
    ops.rms_norm(s, hv::BufferView(bqg, 0, 0, 2 * hd * 4), bwq, bq_out, T * nh, hd, 1e-6f);
    ops.rms_norm(s, bk, bwk, bk_out, T * nkv, hd, 1e-6f);
    s.submit_and_wait();
    const double rt = rms_rtol(hd, ops.options().reduce_workgroup);
    check_rel(download<float>(bq_out, q_cpu.size()), q_cpu, [&](std::size_t) { return rt; },
              "q-norm on interleaved [Q|gate] (stride 512)");
    check_rel(download<float>(bk_out, k_cpu.size()), k_cpu, [&](std::size_t) { return rt; }, "k-norm dense");
}

// ---------------------------------------------------------------- PARTIAL_ROPE

namespace {

void rope_case(const std::shared_ptr<hv::Context>& ctx, std::uint32_t T, std::uint32_t nh, std::uint32_t hd,
               std::uint32_t rot, std::uint32_t head_stride, float theta, const std::vector<std::int32_t>& pos,
               const std::string& what) {
    hv::Ops ops(ctx);
    ct::Rng rng(40 + T + nh + head_stride);
    const std::uint32_t hs = head_stride == 0 ? hd : head_stride;
    const std::size_t row = std::size_t{nh} * hs;
    const auto x0 = rng.normal(T * row, 2.0f);
    // CPU: its views are dense per head, so apply it head by head on a [T, head_dim] view
    // with row stride = the interleaved row (one head at a time, n_heads = 1). This is the
    // same per-element operation (the CPU op is element-wise per (token, head, pair)).
    std::vector<float> cpu = x0;
    for (std::uint32_t h = 0; h < nh; ++h) {
        hc::partial_rope_neox(hc::Rows(cpu.data() + h * hs, T, hd, row), 1, hd, pos, rot, theta);
    }
    hv::Buffer bx = upload(ctx, std::span<const float>(x0), hv::MemoryUsage::HostCached);
    const std::vector<float> table = hv::rope_cos_sin_table(pos, rot, theta);
    hv::Buffer bt = upload(ctx, std::span<const float>(table));
    hv::RopeArgs a;
    a.x = hv::BufferView(bx, 0, 0, row * 4);
    a.cos_sin = bt;
    a.n_tokens = T;
    a.n_heads = nh;
    a.head_dim = hd;
    a.rot_dims = rot;
    a.head_stride = head_stride;
    hv::Stream s(ctx);
    ops.partial_rope_neox(s, a);
    s.submit_and_wait();
    const auto got = download<float>(bx, x0.size());
    EXPECT_TRUE(bitwise(got, cpu)) << what << ": not bit-identical to cpu::partial_rope_neox";
    std::size_t diff = 0;
    for (std::size_t i = 0; i < got.size(); ++i) diff += got[i] != cpu[i];
    std::cout << "[vk-layer] " << what << ": " << diff << " elements differ from halo::cpu\n";
}

}  // namespace

TEST(VkLayer, PartialRopeWithHeadStrideIsBitIdenticalToCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const std::vector<std::int32_t> pos{0, 1, 7, 1000, 32767, 131071, 262143};
    // qwen35 Q in place inside the interleaved [Q | gate] row: head_dim 256, stride 512,
    // rot 64, theta 1e7 (D-004). The gate halves must be untouched (checked by bitwise
    // equality with the CPU run, which never touches them either).
    rope_case(ctx, 7, 24, 256, 64, 512, 1e7f, pos, "rope Q in [Q|gate] rows (24 heads, stride 512)");
    rope_case(ctx, 7, 4, 256, 64, 0, 1e7f, pos, "rope K dense (4 heads)");
    rope_case(ctx, 3, 2, 64, 64, 96, 10000.0f, {5, 6, 900}, "rope full rotation, stride 96");
}

TEST(VkLayer, RopeTableEqualsCpuInvFreqAngles) {
    // The host table is the CPU op's own fp32 angle / double cos-sin (checked against
    // cpu::rope_inv_freq directly).
    const std::vector<std::int32_t> pos{0, 3, 131071};
    const auto t = hv::rope_cos_sin_table(pos, 64, 1e7f);
    const auto inv = hc::rope_inv_freq(64, 1e7f);
    for (std::size_t p = 0; p < pos.size(); ++p)
        for (std::size_t i = 0; i < 32; ++i) {
            const float angle = static_cast<float>(pos[p]) * inv[i];
            EXPECT_EQ(t[p * 64 + i], static_cast<float>(std::cos(static_cast<double>(angle))));
            EXPECT_EQ(t[p * 64 + 32 + i], static_cast<float>(std::sin(static_cast<double>(angle))));
        }
    EXPECT_THROW((void)hv::rope_cos_sin_table(pos, 63, 1e7f), halo::Error);
}

namespace {

/// x0 roped on the CPU at `pos` (head by head, as rope_case).
std::vector<float> cpu_rope(std::vector<float> x, std::uint32_t T, std::uint32_t nh, std::uint32_t hd, std::uint32_t hs,
                            std::uint32_t rot, float theta, const std::vector<std::int32_t>& pos) {
    for (std::uint32_t h = 0; h < nh; ++h) {
        hc::partial_rope_neox(hc::Rows(x.data() + h * hs, T, hd, std::size_t{nh} * hs), 1, hd, pos, rot, theta);
    }
    return x;
}

}  // namespace

// The indexed form reads each token's row of a positions 0..rows-1 table through a positions
// buffer on the device, so nothing per step is baked into the recording: a replay over a
// rewritten positions buffer ropes by the new positions (next.md step 4, slice 2).
TEST(VkLayer, IndexedRopeTableReadsPositionsOnTheDeviceAndReplaysOverNewOnes) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    for (const char* name : {"HALO_VK_OP_TIMINGS", "HALO_VK_SYNC_EVERY"}) {
        if (const char* v = std::getenv(name); v != nullptr && *v != '\0') GTEST_SKIP() << name << " is set: no replay";
    }
    hv::Ops ops(ctx);
    const std::uint32_t T = 5, nh = 6, hd = 256, hs = 512, rot = 64, rows = 4096;
    const float theta = 1e7f;
    std::vector<std::int32_t> all(rows);
    for (std::uint32_t i = 0; i < rows; ++i) all[i] = static_cast<std::int32_t>(i);
    hv::Buffer bt = upload(ctx, std::span<const float>(hv::rope_cos_sin_table(all, rot, theta)));
    ct::Rng rng(41);
    const auto x0 = rng.normal(std::size_t{T} * nh * hs, 2.0f);
    hv::Buffer bx = upload(ctx, std::span<const float>(x0), hv::MemoryUsage::HostCached);
    // Positions at a nonzero offset inside a larger host-visible buffer: 5 ints of padding, not a multiple
    // of a 16-byte storage offset alignment (lavapipe), so pos_off is nonzero there (always 0 on RADV, 4).
    const std::vector<std::int32_t> first{9, 10, 11, 12, 13};
    std::vector<std::int32_t> padded(5 + T, -7);
    std::copy(first.begin(), first.end(), padded.begin() + 5);
    hv::Buffer bp = upload(ctx, std::span<const std::int32_t>(padded), hv::MemoryUsage::HostCached);
    ASSERT_TRUE(bx.host_visible() && bp.host_visible()) << "the test rewrites x and positions through mapped memory";
    hv::RopeArgs a;
    a.x = hv::BufferView(bx, 0, 0, std::uint64_t{nh} * hs * 4);
    a.cos_sin = bt;
    a.positions = hv::BufferView(bp, 5 * 4, T * 4);
    a.table_rows = rows;
    a.n_tokens = T;
    a.n_heads = nh;
    a.head_dim = hd;
    a.rot_dims = rot;
    a.head_stride = hs;
    // The status word sits at a nonzero offset too, preset to garbage: the op must zero it itself.
    hv::Buffer bs = upload(ctx, std::span<const std::uint32_t>(std::vector<std::uint32_t>{0xdeadu, 0xffffffffu}),
                           hv::MemoryUsage::HostCached);
    a.status = hv::BufferView(bs, 4, 4);
    hv::Stream s(ctx);
    ops.partial_rope_neox(s, a);
    s.submit_and_wait();
    EXPECT_TRUE(bitwise(download<float>(bx, x0.size()), cpu_rope(x0, T, nh, hd, hs, rot, theta, first)))
        << "indexed rope at positions 9..13 (offset 5 ints) should be bit-identical to cpu::partial_rope_neox";
    EXPECT_EQ(hv::read_status(bs, 4), 0u) << "positions 9..13 are all inside the 4096-row table: the op zeroes the word";
    EXPECT_EQ(hv::read_status(bs, 0), 0xdeadu) << "the word before the status view must stay untouched";
    ASSERT_TRUE(s.replayable()) << "a one-dispatch rope recording should be replayable";
    // Replays: new positions (the decode step's next ones, a jump, the table's last row), same x0.
    for (const std::vector<std::int32_t>& next : {std::vector<std::int32_t>{14, 15, 16, 17, 18},
                                                  std::vector<std::int32_t>{0, 4095, 7, 2048, 1}}) {
        std::copy(next.begin(), next.end(), padded.begin() + 5);
        bp.upload(std::span<const std::int32_t>(padded));
        bx.upload(std::span<const float>(x0));
        s.replay();
        s.wait();
        EXPECT_TRUE(bitwise(download<float>(bx, x0.size()), cpu_rope(x0, T, nh, hd, hs, rot, theta, next)))
            << "a replay after rewriting the positions to {" << next[0] << ", " << next[1] << ", ...} should rope "
            << "by the new positions, bit-identical to cpu::partial_rope_neox";
        EXPECT_EQ(hv::read_status(bs, 4), 0u) << "replay at in-table positions {" << next[0] << ", ...}: no status bit";
    }
    // A position outside [0, rows) leaves only its own token untouched (and reads nothing out of bounds),
    // and flags k_status_bad_index: a replay past the recorded table fails loudly (next.md step 4, slice 3).
    // Each bad position alone first (every kind must flag, not just one of them), then all together.
    const std::vector<std::int32_t> bad{3, -1, 4096, 5, 2147483647};
    for (std::uint32_t t = 0; t < T; ++t) {
        std::vector<std::int32_t> one{1, 2, 3, 4, 5};
        one[t] = bad[t];
        const bool in = bad[t] >= 0 && bad[t] < static_cast<std::int32_t>(rows);
        std::copy(one.begin(), one.end(), padded.begin() + 5);
        bp.upload(std::span<const std::int32_t>(padded));
        s.replay();
        s.wait();
        EXPECT_EQ(hv::read_status(bs, 4), in ? 0u : hv::k_status_bad_index)
            << "replay with token " << t << " at position " << bad[t] << " (table rows " << rows << ") should "
            << (in ? "leave the status word 0" : "set k_status_bad_index");
    }
    std::copy(bad.begin(), bad.end(), padded.begin() + 5);
    bp.upload(std::span<const std::int32_t>(padded));
    bx.upload(std::span<const float>(x0));
    s.replay();
    s.wait();
    EXPECT_EQ(hv::read_status(bs, 4), hv::k_status_bad_index) << "positions {3, -1, 4096, 5, INT_MAX}: bad index bit";
    EXPECT_EQ(hv::read_status(bs, 0), 0xdeadu) << "the word before the status view must stay untouched";
    const auto got = download<float>(bx, x0.size());
    const auto want_in = cpu_rope(x0, T, nh, hd, hs, rot, theta, {3, 0, 0, 5, 0});
    const std::size_t row = std::size_t{nh} * hs;
    for (std::uint32_t t = 0; t < T; ++t) {
        const bool in = bad[t] >= 0 && bad[t] < static_cast<std::int32_t>(rows);
        const std::vector<float>& want = in ? want_in : x0;
        EXPECT_TRUE(std::equal(got.begin() + t * row, got.begin() + (t + 1) * row, want.begin() + t * row))
            << "token " << t << " at position " << bad[t] << " should be " << (in ? "roped" : "left untouched");
    }
    // The replay after a flagged one starts from a zeroed word again (the recorded fill runs on every replay).
    std::copy(first.begin(), first.end(), padded.begin() + 5);
    bp.upload(std::span<const std::int32_t>(padded));
    s.replay();
    s.wait();
    EXPECT_EQ(hv::read_status(bs, 4), 0u) << "a clean replay after a flagged one must read status 0 (word re-zeroed)";
    // Without a status word (a caller that checked the positions on the host) the op neither zeroes nor flags
    // anything: same rotation, bad tokens still untouched, the word keeps whatever it held.
    s.discard();
    hv::RopeArgs no_status = a;
    no_status.status = {};
    std::copy(bad.begin(), bad.end(), padded.begin() + 5);
    bp.upload(std::span<const std::int32_t>(padded));
    bx.upload(std::span<const float>(x0));
    bs.upload(std::span<const std::uint32_t>(std::vector<std::uint32_t>{0xdeadu, 0x40u}));
    ops.partial_rope_neox(s, no_status);
    s.submit_and_wait();
    EXPECT_TRUE(bitwise(download<float>(bx, x0.size()), got)) << "indexed rope without a status word over the bad "
                                                                 "positions should equal the run with one";
    EXPECT_EQ(hv::read_status(bs, 4), 0x40u) << "indexed rope without a status word must not touch the word";
    // That call binds the table in the unused status slot: nothing may be ORed into it.
    EXPECT_TRUE(bitwise(download<float>(bt, std::size_t{rows} * rot), hv::rope_cos_sin_table(all, rot, theta)))
        << "indexed rope without a status word must leave the cos/sin table (bound in its status slot) unchanged";
    // The status word must lie apart from x / cos_sin / positions, and only the indexed form takes one.
    hv::RopeArgs status_in_pos = a;
    status_in_pos.status = hv::BufferView(bp, 5 * 4, 4);
    EXPECT_THROW(ops.partial_rope_neox(s, status_in_pos), halo::Error) << "status word inside the positions view";
    hv::RopeArgs per_token_status = a;
    per_token_status.table_rows = 0;
    per_token_status.cos_sin = hv::BufferView(bt, 0, std::uint64_t{T} * rot * 4);
    EXPECT_THROW(ops.partial_rope_neox(s, per_token_status), halo::Error) << "status word on the per-token form";
    // The table must hold table_rows rows, and positions n_tokens ints.
    hv::RopeArgs short_table = a;
    short_table.table_rows = rows + 1;
    EXPECT_THROW(ops.partial_rope_neox(s, short_table), halo::Error) << "table_rows one past the table";
    hv::RopeArgs short_pos = a;
    short_pos.positions = hv::BufferView(bp, 5 * 4, (T - 1) * 4);
    EXPECT_THROW(ops.partial_rope_neox(s, short_pos), halo::Error) << "positions one int short";
    s.discard();
}

// ---------------------------------------------------------------- SWIGLU, MUL_SIGMOID, ADD

TEST(VkLayer, SwigluMulSigmoidAddMatchCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    const std::uint32_t T = 3;
    ct::Rng rng(50);
    {  // SWIGLU over the FFN width, out distinct and out = gate in place.
        const std::uint32_t cols = 17408;
        const auto gate = rng.uniform(std::size_t{T} * cols, -12.0f, 12.0f);
        const auto up = rng.normal(std::size_t{T} * cols, 2.0f);
        std::vector<float> cpu(gate.size());
        hc::swiglu(crows(gate, T, cols), crows(up, T, cols), mrows(cpu, T, cols));
        for (const bool in_place : {false, true}) {
            hv::Buffer bg = upload(ctx, std::span<const float>(gate), hv::MemoryUsage::HostCached);
            hv::Buffer bu = upload(ctx, std::span<const float>(up));
            hv::Buffer bo = hv::Buffer::create(ctx, gate.size() * 4, hv::MemoryUsage::HostCached);
            hv::Stream s(ctx);
            ops.swiglu(s, hv::EltwiseArgs{bg, bu, in_place ? hv::BufferView(bg) : hv::BufferView(bo), T, cols});
            s.submit_and_wait();
            check_rel(download<float>(in_place ? bg : bo, gate.size()), cpu,
                      [&](std::size_t i) { return 14.0 + 2.0 * std::abs(double(gate[i])); },
                      std::string("swiglu 3x17408") + (in_place ? " in place" : ""));
        }
    }
    {  // MUL_SIGMOID with the gate read in place from the interleaved [Q | gate] rows.
        const std::uint32_t nh = 24, hd = 256;
        const auto att = rng.normal(std::size_t{T} * nh * hd, 1.0f);
        const auto qg = rng.uniform(std::size_t{T} * nh * 2 * hd, -10.0f, 10.0f);
        std::vector<float> cpu(att.size());
        hc::mul_sigmoid(crows(att, T * nh, hd), hc::ConstRows(qg.data() + hd, T * nh, hd, 2 * hd),
                        mrows(cpu, T * nh, hd));
        hv::Buffer ba = upload(ctx, std::span<const float>(att));
        hv::Buffer bq = upload(ctx, std::span<const float>(qg));
        hv::Buffer bo = hv::Buffer::create(ctx, att.size() * 4, hv::MemoryUsage::HostCached);
        hv::Stream s(ctx);
        ops.mul_sigmoid(s, hv::EltwiseArgs{ba, hv::BufferView(bq, hd * 4, 0, 2 * hd * 4), bo, T * nh, hd});
        s.submit_and_wait();
        check_rel(download<float>(bo, att.size()), cpu,
                  [&](std::size_t i) {
                      const std::size_t r = i / hd, c = i % hd;
                      return 14.0 + 2.0 * std::abs(double(qg[r * 2 * hd + hd + c]));
                  },
                  "mul_sigmoid att x sigmoid(gate half of [Q|gate])");
    }
    {  // ADD: bit-identical; h = a in place.
        const std::uint32_t cols = 5120;
        const auto a = rng.normal(std::size_t{T} * cols, 3.0f), b = rng.normal(std::size_t{T} * cols, 3.0f);
        std::vector<float> cpu(a.size());
        hc::add(crows(a, T, cols), crows(b, T, cols), mrows(cpu, T, cols));
        for (const bool in_place : {false, true}) {
            hv::Buffer ba = upload(ctx, std::span<const float>(a), hv::MemoryUsage::HostCached);
            hv::Buffer bb = upload(ctx, std::span<const float>(b));
            hv::Buffer bo = hv::Buffer::create(ctx, a.size() * 4, hv::MemoryUsage::HostCached);
            hv::Stream s(ctx);
            ops.add(s, hv::EltwiseArgs{ba, bb, in_place ? hv::BufferView(ba) : hv::BufferView(bo), T, cols});
            s.submit_and_wait();
            EXPECT_TRUE(bitwise(download<float>(in_place ? ba : bo, a.size()), cpu))
                << "add" << (in_place ? " in place" : "") << " not bit-identical to cpu::add";
        }
    }
}

TEST(VkLayer, EltwiseAliasingRules) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Ops ops(ctx);
    hv::Buffer a = hv::Buffer::create(ctx, 2 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer b = hv::Buffer::create(ctx, 2 * 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx);
    EXPECT_NO_THROW(ops.add(s, hv::EltwiseArgs{a, b, a, 2, 64}));                              // exact alias
    EXPECT_THROW(ops.add(s, hv::EltwiseArgs{a, b, hv::BufferView(a, 4, 2 * 64 * 4 - 4), 2, 63}), halo::Error);
    EXPECT_THROW(ops.swiglu(s, hv::EltwiseArgs{a, b, hv::BufferView(a, 0, 0, 64 * 4), 2, 32}), halo::Error);  // same start, other stride (hence other end)
    s.submit_and_wait();
}

// ---------------------------------------------------------------- ADD + RMS_NORM

TEST(VkLayer, AddRmsNormMatchesCpuCompositionAndSeparateVulkanOpsBitwise) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    for (const bool in_place : {false, true}) {
        hv::Ops ops(ctx);
        const std::uint32_t rows = 3, cols = 5120;
        ct::Rng rng(60 + in_place);
        const auto a = rng.normal(std::size_t{rows} * cols, 3.0f), b = rng.normal(std::size_t{rows} * cols, 1.0f);
        const auto w = rng.normal(cols, 1.0f);
        // CPU composition (ADR-001 §5.4): cpu::add then cpu::rms_norm.
        std::vector<float> h_cpu(a.size()), y_cpu(a.size());
        hc::add(crows(a, rows, cols), crows(b, rows, cols), mrows(h_cpu, rows, cols));
        hc::rms_norm(crows(h_cpu, rows, cols), w, 1e-6f, mrows(y_cpu, rows, cols));
        hv::Buffer ba = upload(ctx, std::span<const float>(a), hv::MemoryUsage::HostCached);
        hv::Buffer bb = upload(ctx, std::span<const float>(b));
        hv::Buffer bw = upload(ctx, std::span<const float>(w));
        hv::Buffer bh = hv::Buffer::create(ctx, a.size() * 4, hv::MemoryUsage::HostCached);
        hv::Buffer by = hv::Buffer::create(ctx, a.size() * 4, hv::MemoryUsage::HostCached);
        hv::Stream s(ctx);
        ops.add_rms_norm(s, hv::AddRmsNormArgs{ba, bb, in_place ? hv::BufferView(ba) : hv::BufferView(bh), bw, by, rows,
                                               cols, 1e-6f});
        s.submit_and_wait();
        const std::string what = std::string("add_rms_norm 3x5120") + (in_place ? " (h = a)" : "");
        const auto h = download<float>(in_place ? ba : bh, a.size());
        const auto y = download<float>(by, a.size());
        EXPECT_TRUE(bitwise(h, h_cpu)) << what << ": h not bit-identical to cpu::add";
        const double rt = rms_rtol(cols, ops.options().reduce_workgroup);
        check_rel(y, y_cpu, [&](std::size_t) { return rt; }, what + " y");
        // Fused == separate Vulkan rms_norm(h), bit for bit.
        hv::Buffer bh2 = upload(ctx, std::span<const float>(h));
        hv::Buffer by2 = hv::Buffer::create(ctx, a.size() * 4, hv::MemoryUsage::HostCached);
        hv::Stream s2(ctx);
        ops.rms_norm(s2, bh2, bw, by2, rows, cols, 1e-6f);
        s2.submit_and_wait();
        EXPECT_TRUE(bitwise(y, download<float>(by2, a.size()))) << what << ": fused y != Ops::rms_norm(h)";
    }
    HALO_VK_CONTEXT_OR_SKIP(ctx2);
    hv::Ops ops(ctx2);
    hv::Buffer x = hv::Buffer::create(ctx2, 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Buffer w = hv::Buffer::create(ctx2, 64 * 4, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx2);
    EXPECT_THROW(ops.add_rms_norm(s, hv::AddRmsNormArgs{x, w, x, w, x, 1, 64, 1e-6f}), halo::Error);  // y = h
    s.submit_and_wait();
}

// ---------------------------------------------------------------- GDN gates

TEST(VkLayer, GdnGatesMatchCpuForwardSequence) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    for (const bool in_place : {false, true}) {
        hv::Ops ops(ctx);
        const std::uint32_t rows = 5, nv = 48;
        ct::Rng rng(70 + in_place);
        auto b = rng.normal(std::size_t{rows} * nv, 3.0f);
        auto a = rng.uniform(std::size_t{rows} * nv, -40.0f, 30.0f);  // spans the log1p series, log and > 20 branches
        const auto dt = rng.normal(nv, 1.0f);
        std::vector<float> ssm_a(nv);
        for (auto& v : ssm_a) v = -std::exp(rng.normal(1, 1.0f)[0]);
        b[0] = 0.0f;
        a[1] = 20.5f - dt[1];  // just above the softplus threshold
        a[2] = 100.0f;         // exp(s) overflows fp32: only the threshold keeps g finite
        // The CPU forward's exact sequence (src/models/qwen35.cpp).
        std::vector<float> beta_cpu(b.size()), alpha = a;
        hc::sigmoid(crows(b, rows, nv), mrows(beta_cpu, rows, nv));
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t j = 0; j < nv; ++j) alpha[r * nv + j] += dt[j];
        const std::vector<float> s_host = alpha;  // a + dt (for the bound's |s|)
        hc::softplus(crows(alpha, rows, nv), mrows(alpha, rows, nv));
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t j = 0; j < nv; ++j) alpha[r * nv + j] = ssm_a[j] * alpha[r * nv + j];
        hv::Buffer bb = upload(ctx, std::span<const float>(b), hv::MemoryUsage::HostCached);
        hv::Buffer ba = upload(ctx, std::span<const float>(a), hv::MemoryUsage::HostCached);
        hv::Buffer bdt = upload(ctx, std::span<const float>(dt));
        hv::Buffer bsa = upload(ctx, std::span<const float>(ssm_a));
        hv::Buffer bbeta = hv::Buffer::create(ctx, b.size() * 4, hv::MemoryUsage::HostCached);
        hv::Buffer bg = hv::Buffer::create(ctx, a.size() * 4, hv::MemoryUsage::HostCached);
        hv::Stream s(ctx);
        ops.gdn_gates(s, hv::GdnGateArgs{bb, ba, bdt, bsa, in_place ? hv::BufferView(bb) : hv::BufferView(bbeta),
                                         in_place ? hv::BufferView(ba) : hv::BufferView(bg), rows, nv});
        s.submit_and_wait();
        const std::string suffix = in_place ? " in place" : "";
        check_rel(download<float>(in_place ? bb : bbeta, b.size()), beta_cpu,
                  [&](std::size_t i) { return 12.0 + 2.0 * std::abs(double(b[i])); }, "gdn beta" + suffix);
        check_rel(download<float>(in_place ? ba : bg, a.size()), alpha,
                  [&](std::size_t i) { return 32.0 + 2.0 * std::abs(double(s_host[i])); }, "gdn g" + suffix);
    }
}
