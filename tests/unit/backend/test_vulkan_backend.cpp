// The Vulkan backend adapter (src/backend/vulkan_adapter.*, WS-F2 V5) against the CPU backend
// on the same host inputs, op by op, through the halo::backend interface. Verified on lavapipe
// only (DECISIONS D-001).
//
// What this file checks is the ADAPTER: argument mapping (a swapped operand or a wrong stride is
// a large error), the interface rules (ownership, the neutral aliasing rule, status / kernel
// choices), memory semantics (zero-fill, import write-back, abort, download ordering) and the
// device data errors surfacing at Stream::wait(). Kernel accuracy is accepted by the per-kernel
// differential tests in tests/unit/vulkan (a-priori bounds); here ops that are bit-identical
// there are compared bitwise, and the others with a wiring tolerance of 1e-4 relative to the
// largest CPU magnitude (orders of magnitude above their kernel bounds, orders below any
// mis-wiring).

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "backend/vulkan_adapter.h"
#include "halo/backend/backend.h"
#include "halo/backends/cpu/ops.h"
#include "halo/backends/vulkan/buffer.h"
#include "halo/backends/vulkan/context.h"
#include "halo/core/error.h"
#include "halo/kv_cache/paged_kv.h"
#include "halo/state/gdn_state.h"
#include "halo/tensor/quant.h"
#include "vulkan/vk_test_util.h"

namespace hb = halo::backend;
namespace hv = halo::vulkan;

namespace {

constexpr double k_wiring = 1e-4;

std::vector<float> randn(std::size_t n, std::uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

/// One backend plus a stream and the buffers of one test.
struct Dev {
    hb::Backend& be;
    std::unique_ptr<hb::Stream> s;
    std::vector<std::unique_ptr<hb::Buffer>> bufs;

    explicit Dev(hb::Backend& b) : be(b), s(b.create_stream()) {}

    hb::TensorRef put_bytes(std::span<const std::byte> bytes) {
        bufs.push_back(be.allocate(bytes.size(), hb::Tier::Vram));
        const hb::TensorRef r = hb::TensorRef::of(*bufs.back());
        be.upload(*s, r, bytes);
        return r;
    }
    template <class T>
    hb::TensorRef put(const std::vector<T>& v) {
        return put_bytes(std::as_bytes(std::span(v)));
    }
    hb::TensorRef zeros(std::size_t bytes, hb::Tier tier = hb::Tier::Vram) {
        bufs.push_back(be.allocate(bytes, tier));
        return hb::TensorRef::of(*bufs.back());
    }
    hb::TensorRef import_ro(std::span<const std::byte> bytes) {
        bufs.push_back(be.import_host_readonly(bytes));
        return hb::TensorRef::of(*bufs.back());
    }
    hb::TensorRef import_step(std::span<const std::byte> bytes) {
        bufs.push_back(be.import_step_readonly(bytes));
        return hb::TensorRef::of(*bufs.back());
    }
    hb::TensorRef import_rw(std::span<std::byte> bytes) {
        bufs.push_back(be.import_host(bytes));
        return hb::TensorRef::of(*bufs.back());
    }
    template <class T>
    std::vector<T> get(hb::TensorRef r, std::size_t n) {
        std::vector<T> out(n);
        be.download(*s, r, std::as_writable_bytes(std::span(out)));
        sync();
        return out;
    }
    void sync() {
        s->submit();
        s->wait();
    }
};

/// The CPU reference backend and the Vulkan backend under test.
struct Pair {
    std::unique_ptr<hb::Backend> cpu, vk;
};

Pair make_pair(const std::shared_ptr<hv::Context>& ctx, const hb::VulkanBackendOptions& o = {}) {
    return {hb::make_cpu_backend(nullptr), hb::make_vulkan_backend(ctx, o)};
}

::testing::AssertionResult close(std::span<const float> vk, std::span<const float> cpu, double rtol, const std::string& what) {
    if (vk.size() != cpu.size()) return ::testing::AssertionFailure() << what << ": size " << vk.size() << " vs " << cpu.size();
    double mag = 0, worst = 0;
    std::size_t at = 0;
    for (float c : cpu) mag = std::max(mag, std::abs(double(c)));
    for (std::size_t i = 0; i < vk.size(); ++i) {
        const double d = std::isfinite(double(vk[i])) ? std::abs(double(vk[i]) - double(cpu[i])) : 1e300;
        if (d > worst) {
            worst = d;
            at = i;
        }
    }
    const double tol = rtol * mag + 1e-30;
    std::cout << "[vk-backend] " << what << ": max|vk-cpu| / (rtol * max|cpu|) = " << worst / tol << "\n";
    if (worst <= tol) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure() << what << ": |vk-cpu| " << worst << " at " << at << " (vk " << vk[at] << ", cpu "
                                         << cpu[at] << ") > " << tol;
}

// bitwise(vk, cpu, what): tests/unit/bitwise.h, named failure with the first differing float's bits.
using halo::test::bitwise;
using halo::vulkan::test::op_timings_profile;
using halo::vulkan::test::Profile;

template <class F>
void expect_code(F&& f, halo::ErrorCode code, const std::string& what) {
    try {
        f();
        ADD_FAILURE() << what << ": accepted";
    } catch (const halo::Error& e) {
        EXPECT_EQ(e.code(), code) << what << ": " << e.what();
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------
// Identity, limits, memory
// ---------------------------------------------------------------------------------------

TEST(VulkanBackend, IdentityLimitsVariantsAndZeroFill) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    EXPECT_EQ(be->kind(), hb::Kind::Vulkan);
    EXPECT_NE(be->describe().find("vulkan"), std::string::npos);
    const hb::Limits l = be->limits();
    EXPECT_TRUE(l.gdn_chunked);
    EXPECT_EQ(l.max_gdn_chunk, 64u);
    EXPECT_EQ(l.max_head_dim, 256u);
    EXPECT_EQ(l.max_conv_k, 8u);
    EXPECT_EQ(l.max_top_k, 1024u);
    EXPECT_EQ(l.max_gdn_dk, 256u);
    // Every op has the default variant 0; Gemv also registers the opt-in repacked-weights
    // variant kGemvRepacked (backend.h), and no other op has a second variant.
    for (std::size_t i = 0; i < hb::kOpCount; ++i) {
        const auto op = static_cast<hb::OpId>(i);
        const auto v = be->variants(op);
        const std::size_t want = op == hb::OpId::Gemv ? 2u : 1u;
        ASSERT_EQ(v.size(), want) << "variants of op " << i << ": expected " << want << ", got " << v.size();
        for (std::size_t j = 0; j < v.size(); ++j) {
            EXPECT_EQ(v[j].op, op) << "op " << i << " variant " << j << " is registered under another op";
        }
        EXPECT_EQ(v[0].id, 0u) << "op " << i << ": the first variant must be the default id 0";
        EXPECT_EQ(v[0].name, "vulkan") << "op " << i;
        if (op == hb::OpId::Gemv) {
            EXPECT_EQ(v[1].id, hb::kGemvRepacked) << "Gemv's second variant must be kGemvRepacked";
            EXPECT_EQ(v[1].name, "vulkan_repacked") << "Gemv variant " << v[1].id;
        }
    }
    Dev d(*be);
    for (const hb::Tier t : {hb::Tier::Vram, hb::Tier::Gtt, hb::Tier::Host}) {
        const hb::TensorRef z = d.zeros(1003, t);
        EXPECT_EQ(z.buffer->bytes(), 1003u);
        EXPECT_EQ(z.buffer->host_data(), nullptr);
        EXPECT_EQ(z.buffer->host_ptr(), nullptr);
        EXPECT_TRUE(z.buffer->writable());
        const auto bytes = d.get<std::uint8_t>(z, 1003);
        EXPECT_TRUE(std::all_of(bytes.begin(), bytes.end(), [](std::uint8_t b) { return b == 0; })) << "tier " << int(t);
    }
}

TEST(VulkanBackend, FusedNormIsOfferedOnlyWhereItIsBitwiseTheSeparateGemv) {
    // HALO_FUSE_NORM: qwen35 fuses the FFN input norm into the R == 1 gemvs only up to Limits::max_fused_norm_cols,
    // where the fused result equals rms_norm + the unfused gemv bit for bit (VkHead.GemvFusedNorm*). The
    // _normed shaders reduce with the shared-memory tree at the RMS of rms_norm.comp's WG 256, so with
    // subgroupAdd matvecs (HALO_SUBGROUP_REDUCE) or another reduce workgroup, R == 1 decode would round
    // differently from the R > 1 MTP verify and could change greedy output.
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    EXPECT_EQ(hb::make_vulkan_backend(ctx, {.ops = {.subgroup_reduce = false}})->limits().max_fused_norm_cols,
              hv::Ops(ctx, hv::OpsOptions{.subgroup_reduce = false}).fused_norm_max_cols())
        << "tree reduction, reduce_workgroup 256: the fused norm is bitwise the separate path at any width";
    hv::OpsOptions wg128{.subgroup_reduce = false};
    wg128.reduce_workgroup = 128;
    EXPECT_EQ(hb::make_vulkan_backend(ctx, {.ops = wg128})->limits().max_fused_norm_cols, 0u)
        << "reduce_workgroup 128: rms_norm's RMS no longer matches the _normed prologue's 256-lane tree";
    if (hv::Ops(ctx, hv::OpsOptions{.subgroup_reduce = true}).subgroup_reduce()) {
        EXPECT_EQ(hb::make_vulkan_backend(ctx, {.ops = {.subgroup_reduce = true}})->limits().max_fused_norm_cols, 0u)
            << "subgroupAdd matvecs: the _normed shaders still use the tree, so decode != verify";
    } else {
        std::cout << "[vk-backend] subgroupAdd matvec unsupported on this device: sg case not run\n";
    }
    EXPECT_EQ(hb::make_cpu_backend(nullptr)->limits().max_fused_norm_cols, 0u) << "the CPU backend rejects norm_w";
}

TEST(VulkanBackend, ImportsAreDeviceMirrorsWrittenBackAtWait) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    Dev d(*be);
    std::vector<float> host(64, 1.5f), other(16, 0.0f);
    const hb::TensorRef rw = d.import_rw(std::as_writable_bytes(std::span(host)));
    const std::vector<float> src = randn(64, 1);
    const hb::TensorRef in = d.put(src);
    // Recorded, not yet waited: the host memory is unchanged.
    be->copy(*d.s, hb::CopyArgs{in, rw, 64 * 4, {}});
    EXPECT_EQ(host[0], 1.5f);
    d.sync();
    EXPECT_TRUE(bitwise(host, src, "import written back at wait"));
    // Overlapping writable imports are rejected; disjoint ones are fine.
    expect_code([&] { (void)be->import_host(std::as_writable_bytes(std::span(host).subspan(8, 8))); }, halo::ErrorCode::Kernel,
                "overlapping writable import");
    EXPECT_NO_THROW((void)d.import_rw(std::as_writable_bytes(std::span(other))));
    // A read-only import is not an output.
    const std::vector<float> ro(8, 2.0f);
    const hb::TensorRef r = d.import_ro(std::as_bytes(std::span(ro)));
    EXPECT_FALSE(r.buffer->writable());
    expect_code([&] { be->copy(*d.s, hb::CopyArgs{in, r, 32, {}}); }, halo::ErrorCode::Kernel, "write to read-only import");
}

TEST(VulkanBackend, AbortDiscardsTheRecordingAndNeverWritesBack) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    Dev d(*be);
    std::vector<float> host(32, 3.0f);
    const hb::TensorRef rw = d.import_rw(std::as_writable_bytes(std::span(host)));
    const hb::TensorRef in = d.put(randn(32, 2));
    d.sync();
    be->copy(*d.s, hb::CopyArgs{in, rw, 32 * 4, {}});
    d.s->abort();
    EXPECT_TRUE(std::all_of(host.begin(), host.end(), [](float x) { return x == 3.0f; }));
    // The discarded copy never ran: a later wait writes back the unchanged device copy.
    d.sync();
    EXPECT_TRUE(std::all_of(host.begin(), host.end(), [](float x) { return x == 3.0f; })) << "aborted copy executed";
    // The stream is reusable.
    be->copy(*d.s, hb::CopyArgs{in, rw, 32 * 4, {}});
    d.sync();
    EXPECT_NE(host[0], 3.0f);
}

TEST(VulkanBackend, DownloadsSnapshotAtTheirStreamPosition) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    Dev d(*be);
    const std::vector<float> a = randn(16, 3), b = randn(16, 4);
    const hb::TensorRef x = d.put(a);
    const hb::TensorRef y = d.put(b);
    std::vector<float> first(16), second(16);
    be->download(*d.s, x, std::as_writable_bytes(std::span(first)));
    be->copy(*d.s, hb::CopyArgs{y, x, 64, {}});
    be->download(*d.s, x, std::as_writable_bytes(std::span(second)));
    d.sync();
    EXPECT_TRUE(bitwise(first, a, "download before the copy"));
    EXPECT_TRUE(bitwise(second, b, "download after the copy"));
}

// next.md step 4 ("keep the MTP hidden state on the device"): forward() hands the trunk hidden to
// mtp_forward() as a Stream download and a Stream upload of a Vram buffer. Both are recorded into
// the stream (host-mapped staging + a recorded copy), so they ride the stream's own fence: with
// HALO_VK_OP_TIMINGS set, the round trip adds no "# transfer" line (the context's blocking
// transfer fence, VkContext.OpTimingsProfileMarksEachTransferFenceWithItsBytes) and the one
// submission waits once.
TEST(VulkanBackend, StreamUploadAndDownloadRideTheStreamFenceNotATransferFence) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    if (ctx->force_staging()) GTEST_SKIP() << "context forces staged host copies (ContextOptions::force_staging)";
    auto be = hb::make_vulkan_backend(ctx);
    constexpr std::size_t kRow = 5120;  // one 27B hidden row (n_embd floats)
    const std::vector<float> h = randn(2 * kRow, 11);
    std::vector<float> back(kRow);
    const Profile prof = op_timings_profile("stream", [&] {
        Dev d(*be);
        const hb::TensorRef dev = d.zeros(2 * kRow * sizeof(float));
        be->upload(*d.s, dev, std::as_bytes(std::span(h)));
        be->download(*d.s, dev.shifted(kRow * sizeof(float)), std::as_writable_bytes(std::span(back)));
        d.sync();
    });
    EXPECT_TRUE(bitwise(back, std::span(h).subspan(kRow), "second row after a stream upload + download"));
    EXPECT_EQ(prof.marks, std::vector<std::string>{"# wait"})
        << "a stream upload of " << h.size() * sizeof(float) << " B and download of " << back.size() * sizeof(float)
        << " B into/from a Vram buffer should add no '# transfer' line (no context transfer fence) and exactly one "
        << "'# wait' for the stream's submission; " << prof.shown;
}

// next.md step 4 (per-forward transfer fences): every forward imports its token ids, positions,
// KV block tables and tree parents through Step::import_ro. As import_host_readonly each was a
// device-local copy staged behind the context's blocking transfer fence (one "# transfer" line
// per import). import_step_readonly keeps them host-visible, so the import is a memcpy: a step
// that gathers rows by imported ids and ropes by imported positions submits and waits once with
// no "# transfer" line, and the ops still read the right values (bitwise the CPU backend; RoPE
// still finds the positions on the host). The same step over import_host_readonly shows the
// profile does see those transfers when device-local memory is not host-visible.
TEST(VulkanBackend, StepReadonlyImportsNeedNoTransferFence) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    if (ctx->force_staging()) GTEST_SKIP() << "context forces staged host copies (ContextOptions::force_staging)";
    Pair p = make_pair(ctx);
    constexpr std::uint32_t kRows = 6, kHeads = 2, kHd = 16, kRot = 8;
    constexpr std::uint32_t kCols = kHeads * kHd;
    const std::vector<float> table = randn(std::size_t{kRows} * kCols, 41);
    const std::vector<std::int32_t> ids{4, 0, 5};
    const std::vector<std::int32_t> pos{9, 10, 11};
    const auto n = static_cast<std::uint32_t>(ids.size());
    // Gathers rows of `table` by `ids`, ropes them in place by `pos`, returns them.
    const auto run = [&](hb::Backend& be, bool step_import) {
        Dev d(be);
        const hb::TensorRef tb = d.put(table);
        const auto imp = [&](std::span<const std::byte> b) { return step_import ? d.import_step(b) : d.import_ro(b); };
        const hb::TensorRef rid = imp(std::as_bytes(std::span(ids)));
        const hb::TensorRef rpos = imp(std::as_bytes(std::span(pos)));
        for (std::size_t i = d.bufs.size() - 2; i < d.bufs.size(); ++i) {
            EXPECT_FALSE(d.bufs[i]->writable())
                << be.describe() << ": " << (step_import ? "import_step_readonly" : "import_host_readonly") << " of the "
                << (i + 2 == d.bufs.size() ? "ids" : "positions") << " must be read-only (writable() false)";
        }
        const hb::TensorRef x = d.zeros(std::size_t{n} * kCols * sizeof(float));
        be.get_rows(*d.s, hb::GetRowsArgs{halo::DType::F32, tb, rid, x, kRows, kCols, n, {}, {}});
        be.partial_rope(*d.s, hb::RopeArgs{x, rpos, n, kHeads, kHd, kRot, 1e7f, 0, {}});
        return d.get<float>(x, std::size_t{n} * kCols);
    };
    const std::vector<float> want = run(*p.cpu, true);
    std::vector<float> got;
    const Profile step = op_timings_profile("step", [&] { got = run(*p.vk, true); });
    EXPECT_TRUE(bitwise(got, want, "rows gathered by step-imported ids, roped by step-imported positions"));
    EXPECT_EQ(step.marks, std::vector<std::string>{"# wait"})
        << "importing " << ids.size() * 4 << " B of ids and " << pos.size() * 4 << " B of positions with "
        << "import_step_readonly should add no '# transfer' line (no context transfer fence) and exactly one '# wait' "
        << "for the step's submission; " << step.shown;
    if (hv::Buffer::create(ctx, 4, hv::MemoryUsage::DeviceLocal).host_visible()) {
        std::cout << "[vk-backend] device-local memory is host-visible here: no staged import to contrast\n";
        return;
    }
    std::vector<float> got_ro;
    const Profile ro = op_timings_profile("readonly", [&] { got_ro = run(*p.vk, false); });
    EXPECT_TRUE(bitwise(got_ro, want, "same step over import_host_readonly"));
    EXPECT_EQ(ro.transfers(), 2U) << "the same two imports through import_host_readonly are device-local copies, one "
                                     "staged transfer each; " << ro.shown;
}

TEST(VulkanBackend, InterfaceRules) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    Dev d(*p.vk), c(*p.cpu);
    const hb::TensorRef a = d.put(randn(64, 5)), b = d.put(randn(64, 6)), out = d.zeros(256);
    const hb::TensorRef foreign = c.zeros(256);
    // Neutral aliasing rule (backend.h): only ADD's out == a may alias.
    EXPECT_NO_THROW(p.vk->add(*d.s, hb::EltwiseArgs{a, b, a, 4, 16, {}}));
    expect_code([&] { p.vk->add(*d.s, hb::EltwiseArgs{a, b, b, 4, 16, {}}); }, halo::ErrorCode::Kernel, "add out == b");
    expect_code([&] { p.vk->swiglu(*d.s, hb::EltwiseArgs{a, b, a, 4, 16, {}}); }, halo::ErrorCode::Kernel, "swiglu out == a");
    expect_code([&] { p.vk->mul_sigmoid(*d.s, hb::EltwiseArgs{a, b, b, 4, 16, {}}); }, halo::ErrorCode::Kernel,
                "mul_sigmoid out == b");
    expect_code([&] { p.vk->gated_rms_norm(*d.s, hb::GatedNormArgs{a, b, b.shifted(0), a, 4, 16, 1e-6f, {}}); },
                halo::ErrorCode::Kernel, "gated_norm out == x");
    expect_code([&] { p.vk->rms_norm(*d.s, hb::RmsNormArgs{a, b, a, 4, 16, 1e-6f, {}}); }, halo::ErrorCode::Kernel,
                "rms_norm out == x");
    expect_code(
        [&] {
            p.vk->conv1d_silu(*d.s, hb::Conv1dArgs{a, b, out, a, {}, 4, 16, 4, 0, {}});
        },
        halo::ErrorCode::Kernel, "conv out == x");
    expect_code([&] { p.vk->gdn_gates(*d.s, hb::GdnGateArgs{a, b, out, out.shifted(64), a, out.shifted(128), 1, 16, {}}); },
                halo::ErrorCode::Kernel, "gdn_gates g_out == alpha");
    // Ownership, streams, kernel choice, status words.
    expect_code([&] { p.vk->add(*d.s, hb::EltwiseArgs{foreign, b, out, 4, 16, {}}); }, halo::ErrorCode::Kernel,
                "buffer of the cpu backend");
    expect_code([&] { p.vk->add(*c.s, hb::EltwiseArgs{a, b, out, 4, 16, {}}); }, halo::ErrorCode::Api, "stream of the cpu backend");
    expect_code([&] { p.vk->add(*d.s, hb::EltwiseArgs{a, b, out, 4, 16, {1}}); }, halo::ErrorCode::Config, "variant 1");
    hb::GetRowsArgs gr{halo::DType::F32, a, b, out, 4, 16, 1, {}, {}};
    gr.status.word = 0;
    expect_code([&] { p.vk->get_rows(*d.s, gr); }, halo::ErrorCode::Unsupported, "non-empty StatusRef");
    // Range: a view past the buffer end.
    expect_code([&] { p.vk->add(*d.s, hb::EltwiseArgs{a, b, out.shifted(200), 4, 16, {}}); }, halo::ErrorCode::Kernel,
                "out past the buffer");
    d.sync();
}

// ---------------------------------------------------------------------------------------
// Op by op against the CPU backend
// ---------------------------------------------------------------------------------------

TEST(VulkanBackend, NormsAndElementwiseMatchCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t T = 3, nh = 4, hd = 64;
    const auto qg = randn(std::size_t{T} * nh * 2 * hd, 7, 2.0f);
    const auto w = randn(hd, 8), z = randn(std::size_t{T} * nh * hd, 9, 2.0f), resid = randn(std::size_t{T} * nh * hd, 10);
    const auto up = randn(std::size_t{T} * nh * hd, 11);
    auto run = [&](hb::Backend& be) {
        Dev d(be);
        const hb::TensorRef rqg = d.put(qg), rw = d.put(w), rz = d.put(z), rr = d.put(resid), ru = d.put(up);
        const std::size_t n = std::size_t{T} * nh * hd;
        const hb::TensorRef q = d.zeros(n * 4), h = d.put(resid), y = d.zeros(n * 4), gn = d.zeros(n * 4),
                            sg = d.zeros(n * 4), ms = d.zeros(n * 4);
        // Per-head q norm straight out of the interleaved [Q | gate] rows (stride 2 * hd).
        be.rms_norm(*d.s, hb::RmsNormArgs{rqg.with_stride(2 * hd * 4), rw, q, T * nh, hd, 1e-6f, {}});
        be.add_rms_norm(*d.s, hb::AddRmsNormArgs{h, q, h, rw, y, T * nh, hd, 1e-6f, {}});  // h == a
        be.gated_rms_norm(*d.s, hb::GatedNormArgs{y, rz, rw, gn, T * nh, hd, 1e-6f, {}});
        be.swiglu(*d.s, hb::EltwiseArgs{gn, ru, sg, T * nh, hd, {}});
        be.mul_sigmoid(*d.s, hb::EltwiseArgs{sg, rqg.shifted(hd * 4).with_stride(2 * hd * 4), ms, T * nh, hd, {}});
        be.add(*d.s, hb::EltwiseArgs{ms, rr, ms, T * nh, hd, {}});  // out == a
        (void)rr;
        return std::array<std::vector<float>, 6>{d.get<float>(q, n), d.get<float>(h, n), d.get<float>(y, n),
                                                 d.get<float>(gn, n), d.get<float>(sg, n), d.get<float>(ms, n)};
    };
    const auto c = run(*p.cpu), v = run(*p.vk);
    EXPECT_TRUE(close(v[0], c[0], k_wiring, "rms_norm strided"));
    EXPECT_TRUE(close(v[1], c[1], k_wiring, "add_rms_norm h"));
    EXPECT_TRUE(close(v[2], c[2], k_wiring, "add_rms_norm y"));
    EXPECT_TRUE(close(v[3], c[3], k_wiring, "gated_rms_norm"));
    EXPECT_TRUE(close(v[4], c[4], k_wiring, "swiglu"));
    EXPECT_TRUE(close(v[5], c[5], k_wiring, "mul_sigmoid(gate half) + add"));
}

TEST(VulkanBackend, GemvGetRowsLmHeadArgmaxTopKCopyMatchCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t rows = 300, cols = 256, n_vec = 3;
    // A Q8_0 table with normal fp16 scales (bytes shared by both backends).
    std::mt19937 rng(12);  // NOLINT(bugprone-random-generator-seed): fixed seed = reproducible test data
    const std::size_t rb = halo::tensor::row_bytes(halo::DType::Q8_0, cols);
    std::vector<std::uint8_t> q8(rb * rows);
    for (auto& b : q8) b = static_cast<std::uint8_t>(rng());
    for (std::size_t blk = 0; blk < q8.size() / 34; ++blk) {
        const std::uint16_t h = static_cast<std::uint16_t>(0x2000 + (rng() % 0x800));  // positive normal fp16 scale
        std::memcpy(&q8[blk * 34], &h, 2);
    }
    const auto x = randn(std::size_t{n_vec} * cols, 13);
    const std::vector<std::int32_t> ids{0, 299, 17, 17};
    auto run = [&](hb::Backend& be) {
        Dev d(be);
        const hb::TensorRef w = d.import_ro(std::as_bytes(std::span(q8)));
        const hb::TensorRef rx = d.put(x), rid = d.import_ro(std::as_bytes(std::span(ids)));
        const hb::TensorRef y = d.zeros(std::size_t{n_vec} * rows * 4), emb = d.zeros(ids.size() * cols * 4);
        const hb::TensorRef logits = d.zeros(std::size_t{n_vec} * rows * 4);
        const hb::TensorRef res = d.zeros(n_vec * hb::kArgmaxResultBytes), res2 = d.zeros(n_vec * hb::kArgmaxResultBytes);
        const hb::TensorRef tid = d.zeros(n_vec * 8 * 4), tval = d.zeros(n_vec * 8 * 4), cp = d.zeros(cols * 4);
        be.gemv(*d.s, hb::GemvArgs{halo::DType::Q8_0, w, rx, y, rows, cols, n_vec, {}});
        be.get_rows(*d.s, hb::GetRowsArgs{halo::DType::Q8_0, w, rid, emb, rows, cols, 4, {}, {}});
        be.lm_head(*d.s, hb::LmHeadArgs{hb::GemvArgs{halo::DType::Q8_0, w, rx, logits, rows, cols, n_vec, {}}, res, {}, {}});
        be.argmax(*d.s, hb::ArgmaxArgs{y, res2, rows, n_vec, {}, {}});
        be.top_k(*d.s, hb::TopKArgs{y, tid, tval, rows, 8, n_vec, {}, {}});
        be.copy(*d.s, hb::CopyArgs{rx.shifted(cols * 4), cp, cols * 4, {}});
        struct R {
            std::vector<float> y, emb, logits, tval, cp;
            std::vector<std::byte> res, res2;
            std::vector<std::int32_t> tid;
        } r;
        r.y = d.get<float>(y, std::size_t{n_vec} * rows);
        r.emb = d.get<float>(emb, ids.size() * cols);
        r.logits = d.get<float>(logits, std::size_t{n_vec} * rows);
        r.res = d.get<std::byte>(res, n_vec * hb::kArgmaxResultBytes);
        r.res2 = d.get<std::byte>(res2, n_vec * hb::kArgmaxResultBytes);
        r.tid = d.get<std::int32_t>(tid, n_vec * 8);
        r.tval = d.get<float>(tval, n_vec * 8);
        r.cp = d.get<float>(cp, cols);
        return r;
    };
    const auto c = run(*p.cpu);
    const auto v = run(*p.vk);
    EXPECT_TRUE(close(v.y, c.y, k_wiring, "gemv Q8_0 n_vec 3"));
    EXPECT_TRUE(bitwise(v.emb, c.emb, "get_rows Q8_0"));
    EXPECT_TRUE(close(v.logits, c.logits, k_wiring, "lm_head logits"));
    EXPECT_TRUE(bitwise(v.cp, c.cp, "copy"));
    // Argmax / top_k on the Vulkan logits: exact functions of their input, so compare with
    // the CPU functions applied to the Vulkan gemv output.
    const auto best = hb::decode_argmax(v.res2);
    for (std::uint32_t i = 0; i < n_vec; ++i) {
        const auto want = halo::cpu::argmax(std::span<const float>(v.y).subspan(std::size_t{i} * rows, rows));
        EXPECT_EQ(best[i].index, want.index) << "argmax vector " << i;
        const auto tk = halo::cpu::top_k(std::span<const float>(v.y).subspan(std::size_t{i} * rows, rows), 8);
        for (std::size_t j = 0; j < 8; ++j) {
            EXPECT_EQ(v.tid[i * 8 + j], tk[j].index) << "top_k " << i << " rank " << j;
            EXPECT_EQ(std::bit_cast<std::uint32_t>(v.tval[i * 8 + j]), std::bit_cast<std::uint32_t>(tk[j].value));
        }
    }
    // LM head vs the CPU's own head: same token (the random table has no near-ties here).
    const auto vb = hb::decode_argmax(v.res), cb = hb::decode_argmax(c.res);
    for (std::uint32_t i = 0; i < n_vec; ++i) EXPECT_EQ(vb[i].index, cb[i].index) << "lm_head vector " << i;
}

// LmHeadArgs::ids_scatter (argmax_ids_scatter): each vector's id also lands at its slot, in the same op;
// untouched scatter elements keep their contents, a poisoned (NaN) vector writes id 0 to both outputs.
TEST(VulkanBackend, LmHeadIdsScatterWritesEachIdAtItsSlotLikeCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t rows = 40, cols = 16, n_vec = 4;
    auto w = randn(std::size_t{rows} * cols, 31);
    std::vector<float> x(std::size_t{n_vec} * cols, 0.0f);
    // Vector t is one-hot at column t and row 7t+3 holds the only large value there: winners 3, 10, 17, 24.
    for (std::uint32_t t = 0; t < n_vec; ++t) {
        x[std::size_t{t} * cols + t] = 1.0f;
        w[std::size_t{7 * t + 3} * cols + t] = 50.0f;
    }
    x[std::size_t{2} * cols + 5] = std::nanf("");  // vector 2 is poisoned: id 0 everywhere it is written
    const std::vector<std::uint32_t> slots{5, 0, 3, 6};
    const std::vector<std::int32_t> sentinel(8, -7);
    const auto run = [&](hb::Backend& be) {
        Dev d(be);
        const hb::TensorRef rw = d.put(w), rx = d.put(x), sl = d.import_ro(std::as_bytes(std::span(slots)));
        const hb::TensorRef res = d.zeros(n_vec * hb::kArgmaxResultBytes), ids = d.zeros(n_vec * 4), scat = d.put(sentinel);
        hb::LmHeadArgs a{hb::GemvArgs{halo::DType::F32, rw, rx, {}, rows, cols, n_vec, {}}, res, {}, {}};
        a.ids = ids;
        a.ids_slots = sl;
        a.ids_scatter = scat;
        be.lm_head(*d.s, a);
        return std::pair{d.get<std::int32_t>(ids, n_vec), d.get<std::int32_t>(scat, sentinel.size())};
    };
    const auto [c_ids, c_scat] = run(*p.cpu);
    const auto [v_ids, v_scat] = run(*p.vk);
    const std::vector<std::int32_t> want_ids{3, 10, 0, 24};
    const std::vector<std::int32_t> want_scat{10, -7, -7, 0, -7, 3, 24, -7};  // slot 5 <- 3, 0 <- 10, 3 <- 0 (NaN), 6 <- 24
    EXPECT_EQ(c_ids, want_ids) << "CPU dense ids (vector 2 is NaN-poisoned -> 0)";
    EXPECT_EQ(c_scat, want_scat) << "CPU scatter: each id at slots {5, 0, 3, 6}, other elements untouched (-7)";
    EXPECT_EQ(v_ids, want_ids) << "Vulkan dense ids with a scatter (argmax_ids_scatter must still write ids)";
    EXPECT_EQ(v_scat, want_scat) << "Vulkan scatter: each id at slots {5, 0, 3, 6}, other elements untouched (-7)";

    // Argument rules, both backends: slots and scatter go together, and only with ids.
    for (hb::Backend* be : {p.cpu.get(), p.vk.get()}) {
        Dev d(*be);
        const hb::TensorRef rw = d.put(w), rx = d.put(x), sl = d.import_ro(std::as_bytes(std::span(slots)));
        const hb::TensorRef res = d.zeros(n_vec * hb::kArgmaxResultBytes), ids = d.zeros(n_vec * 4), scat = d.zeros(8 * 4);
        const hb::LmHeadArgs base{hb::GemvArgs{halo::DType::F32, rw, rx, {}, rows, cols, n_vec, {}}, res, {}, {}};
        hb::LmHeadArgs no_slots = base, no_ids = base, no_scatter = base;
        no_slots.ids = ids;
        no_slots.ids_scatter = scat;
        no_ids.ids_slots = sl;
        no_ids.ids_scatter = scat;
        no_scatter.ids = ids;
        no_scatter.ids_slots = sl;
        EXPECT_THROW(be->lm_head(*d.s, no_slots), halo::Error) << hb::to_string(be->kind()) << ": ids_scatter without ids_slots";
        EXPECT_THROW(be->lm_head(*d.s, no_ids), halo::Error) << hb::to_string(be->kind()) << ": ids_scatter without ids";
        EXPECT_THROW(be->lm_head(*d.s, no_scatter), halo::Error) << hb::to_string(be->kind()) << ": ids_slots without ids_scatter";
        hb::LmHeadArgs slots_alias_ids = base;  // the same dispatch writes ids and reads ids_slots
        slots_alias_ids.ids = ids;
        slots_alias_ids.ids_slots = ids;
        slots_alias_ids.ids_scatter = scat;
        EXPECT_THROW(be->lm_head(*d.s, slots_alias_ids), halo::Error) << hb::to_string(be->kind()) << ": ids_slots aliasing ids";
    }
}

// LmHeadArgs::id_map (argmax_ids_map / argmax_ids_scatter_map; next.md step 2, a gathered draft head): ids and
// the scatter carry id_map[winning row], the result triple keeps the row, a poisoned vector still writes 0.
TEST(VulkanBackend, LmHeadIdMapWritesTheMappedTokenIdsLikeCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t rows = 40, cols = 16, n_vec = 4;
    auto w = randn(std::size_t{rows} * cols, 37);
    std::vector<float> x(std::size_t{n_vec} * cols, 0.0f);
    for (std::uint32_t t = 0; t < n_vec; ++t) {  // winners: rows 3, 10, 17, 24
        x[std::size_t{t} * cols + t] = 1.0f;
        w[std::size_t{7 * t + 3} * cols + t] = 50.0f;
    }
    x[std::size_t{2} * cols + 5] = std::nanf("");  // vector 2 poisoned
    std::vector<std::uint32_t> map(rows);
    for (std::uint32_t r = 0; r < rows; ++r) map[r] = 100000u + 7u * r;  // token ids far past the head's rows
    const std::vector<std::uint32_t> slots{5, 0, 3, 6};
    const std::vector<std::int32_t> sentinel(8, -7);
    for (const bool scatter : {false, true}) {
        SCOPED_TRACE(scatter ? "argmax_ids_scatter_map" : "argmax_ids_map");
        const auto run = [&](hb::Backend& be) {
            Dev d(be);
            const hb::TensorRef rw = d.put(w), rx = d.put(x), mp = d.import_ro(std::as_bytes(std::span(map)));
            const hb::TensorRef sl = d.import_ro(std::as_bytes(std::span(slots)));
            const hb::TensorRef res = d.zeros(n_vec * hb::kArgmaxResultBytes), ids = d.zeros(n_vec * 4), scat = d.put(sentinel);
            hb::LmHeadArgs a{hb::GemvArgs{halo::DType::F32, rw, rx, {}, rows, cols, n_vec, {}}, res, {}, {}};
            a.ids = ids;
            a.id_map = mp;
            if (scatter) {
                a.ids_slots = sl;
                a.ids_scatter = scat;
            }
            be.lm_head(*d.s, a);
            return std::tuple{d.get<std::int32_t>(ids, n_vec), d.get<std::int32_t>(scat, sentinel.size()),
                              hb::decode_argmax(d.get<std::byte>(res, n_vec * hb::kArgmaxResultBytes))};
        };
        const std::vector<std::int32_t> want_ids{100021, 100070, 0, 100168};  // map[3], map[10], poisoned, map[24]
        const std::vector<std::int32_t> want_scat =
            scatter ? std::vector<std::int32_t>{100070, -7, -7, 0, -7, 100021, 100168, -7} : sentinel;
        for (hb::Backend* be : {p.cpu.get(), p.vk.get()}) {
            const std::string who(hb::to_string(be->kind()));
            const auto [ids, scat, best] = run(*be);
            EXPECT_EQ(ids, want_ids) << who << ": ids must be id_map[winning row] (vector 2 is NaN-poisoned -> 0)";
            EXPECT_EQ(scat, want_scat) << who << ": scatter must carry the mapped ids at slots {5, 0, 3, 6}";
            ASSERT_EQ(best.size(), n_vec);
            EXPECT_EQ(best[0].index, 3) << who << ": the result triple keeps the row, not the mapped id";
            EXPECT_EQ(best[3].index, 24) << who << ": the result triple keeps the row, not the mapped id";
            EXPECT_EQ(best[2].index, -1) << who << ": vector 2 is poisoned";
        }
    }
    // Argument rules, both backends: id_map only with ids, and it must hold one id per head row.
    for (hb::Backend* be : {p.cpu.get(), p.vk.get()}) {
        Dev d(*be);
        const hb::TensorRef rw = d.put(w), rx = d.put(x), mp = d.import_ro(std::as_bytes(std::span(map)));
        const hb::TensorRef short_map = d.import_ro(std::as_bytes(std::span(map).first(rows - 1)));
        const hb::TensorRef res = d.zeros(n_vec * hb::kArgmaxResultBytes), ids = d.zeros(n_vec * 4);
        hb::LmHeadArgs no_ids{hb::GemvArgs{halo::DType::F32, rw, rx, {}, rows, cols, n_vec, {}}, res, {}, {}};
        no_ids.id_map = mp;
        EXPECT_THROW(be->lm_head(*d.s, no_ids), halo::Error) << hb::to_string(be->kind()) << ": id_map without ids";
        hb::LmHeadArgs short_args = no_ids;
        short_args.ids = ids;
        short_args.id_map = short_map;
        EXPECT_THROW(be->lm_head(*d.s, short_args), halo::Error) << hb::to_string(be->kind()) << ": id_map one row short";
    }
}

TEST(VulkanBackend, RopeKvWriteAttentionMatchCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t T = 3, nh = 4, nkv = 2, hd = 64, rot = 32, bt = 4, layers = 2, layer = 1, blocks = 6;
    const std::uint32_t kvd = nkv * hd, start = 5;
    const auto qg = randn(std::size_t{T} * nh * 2 * hd, 20), kin = randn(std::size_t{T} * kvd, 21), vin = randn(std::size_t{T} * kvd, 22);
    const std::vector<std::int32_t> pos{5, 6, 7};
    const std::vector<std::uint32_t> table{4, 1, 3};  // fragmented; rows 0..7 in blocks 4, 1
    const std::size_t pool_floats = std::size_t{blocks} * layers * 2 * bt * kvd;
    const auto pool0 = randn(pool_floats, 23);
    auto run = [&](hb::Backend& be, std::vector<float>& pool) {
        Dev d(be);
        const hb::TensorRef rq = d.put(qg), rk = d.put(kin), rv = d.put(vin);
        const hb::TensorRef rpos = d.import_ro(std::as_bytes(std::span(pos)));
        const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table)));
        const hb::TensorRef rp = d.put_bytes(std::as_bytes(std::span(pool)));  // State-arena style: backend buffer
        const hb::TensorRef out = d.zeros(std::size_t{T} * nh * hd * 4);
        // Q in place inside [Q | gate] (head stride 2 * hd), K dense.
        be.partial_rope(*d.s, hb::RopeArgs{rq.with_stride(nh * 2 * hd * 4), rpos, T, nh, hd, rot, 1e7f, 2 * hd, {}});
        be.partial_rope(*d.s, hb::RopeArgs{rk, rpos, T, nkv, hd, rot, 1e7f, 0, {}});
        be.kv_write(*d.s, hb::KvWriteArgs{rp, rt, rk, rv, blocks, layers, layer, bt, kvd, 3, start, T, {}, {}});
        hb::AttentionArgs at;
        at.q = rq.with_stride(nh * 2 * hd * 4);
        at.q_head_stride = 2 * hd;
        at.kv_pool = rp;
        at.block_table = rt;
        at.out = out;
        at.n_pool_blocks = blocks;
        at.n_layers = layers;
        at.layer = layer;
        at.block_tokens = bt;
        at.n_block_table = 3;
        at.n_head = nh;
        at.n_kv_head = nkv;
        at.head_dim = hd;
        at.n_tokens = T;
        at.q_offset = start;
        at.scale = 0.125f;
        be.attention(*d.s, at);
        std::array<std::vector<float>, 4> r{d.get<float>(rq, qg.size()), d.get<float>(rk, kin.size()),
                                            d.get<float>(out, std::size_t{T} * nh * hd), d.get<float>(rp, pool_floats)};
        return r;
    };
    std::vector<float> pc = pool0, pv = pool0;
    const auto c = run(*p.cpu, pc);
    const auto v = run(*p.vk, pv);
    EXPECT_TRUE(bitwise(v[0], c[0], "rope Q in [Q|gate] (head stride)"));
    EXPECT_TRUE(bitwise(v[1], c[1], "rope K dense"));
    EXPECT_TRUE(bitwise(v[3], c[3], "KV pool after kv_write (device-resident readback)"));
    EXPECT_TRUE(close(v[2], c[2], k_wiring, "attention (head-strided q, fragmented table, layer 1)"));
    // Positions that live only on the device cannot feed the host cos/sin table.
    Dev d(*p.vk);
    const hb::TensorRef dev_pos = d.put(pos), x = d.put(kin);
    expect_code([&] { p.vk->partial_rope(*d.s, hb::RopeArgs{x, dev_pos, T, nkv, hd, rot, 1e7f, 0, {}}); },
                halo::ErrorCode::Unsupported, "device-resident positions");
}

// PARTIAL_ROPE reads positions in [0, 64 MiB / row) from a table built once per (rot_dims, theta),
// grown as positions climb past it; negative positions and positions past that cap take the per-step
// host table. Every form is bit-identical to the CPU backend, and so is each step after a growth.
TEST(VulkanBackend, RopeIsBitwiseCpuAcrossTableGrowthAndThePerStepFallback) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t T = 4, nh = 3, hd = 128;
    // Q in place inside [Q | gate] rows (head stride 2 * hd) and a second theta / rot_dims in the
    // same backend: tables are per (rot_dims, theta).
    struct Case {
        std::uint32_t rot;
        float theta;
        std::uint32_t head_stride;
    };
    for (const Case c : {Case{64, 1e7f, 2 * hd}, Case{64, 10000.0f, 0}, Case{32, 1e7f, 0}}) {
        const std::uint32_t hs = c.head_stride == 0 ? hd : c.head_stride;
        const auto cap = static_cast<std::int32_t>((std::uint64_t{64} << 20) / (std::uint64_t{c.rot} * 4));
        const std::vector<std::vector<std::int32_t>> steps{
            {0, 1, 2, 3},              // first table (4096 rows)
            {4092, 4093, 4094, 4095},  // its last rows
            {4095, 4096, 4097, 9000},  // grows it (16384 rows)
            {5, 6, 7, 8},              // the grown table, low rows
            {-3, 0, 1, 2},             // negative: per-step table
            {cap - 1, 1, 2, 3},        // the last position under the 64 MiB cap
            {cap, 0, 1, 2},            // past the cap: per-step table
            {2147483647, 0, 1, 2},
        };
        for (std::size_t i = 0; i < steps.size(); ++i) {
            const auto& pos = steps[i];
            const auto x0 = randn(std::size_t{T} * nh * hs, 40 + static_cast<std::uint32_t>(i));
            auto run = [&](hb::Backend& be) {
                Dev d(be);
                const hb::TensorRef rx = d.put(x0);
                const hb::TensorRef rpos = d.import_ro(std::as_bytes(std::span(pos)));
                be.partial_rope(*d.s, hb::RopeArgs{rx.with_stride(std::uint64_t{nh} * hs * 4), rpos, T, nh, hd,
                                                   c.rot, c.theta, c.head_stride, {}});
                return d.get<float>(rx, x0.size());
            };
            const auto want = run(*p.cpu);
            const auto got = run(*p.vk);
            EXPECT_TRUE(bitwise(got, want,
                                std::format("rope rot {} theta {} head stride {} at positions {{{}, {}, {}, {}}}", c.rot,
                                            c.theta, c.head_stride, pos[0], pos[1], pos[2], pos[3])));
        }
    }
    // A bad rot_dims is an error before any table is built (it used to divide by zero sizing one).
    Dev d(*p.vk);
    const std::vector<std::int32_t> pos{0, 1, 2, 3};
    const hb::TensorRef x = d.put(randn(std::size_t{T} * nh * hd, 49));
    const hb::TensorRef rpos = d.import_ro(std::as_bytes(std::span(pos)));
    for (const std::uint32_t bad_rot : {0u, 3u, hd + 2}) {
        expect_code([&] { p.vk->partial_rope(*d.s, hb::RopeArgs{x, rpos, T, nh, hd, bad_rot, 1e7f, 0, {}}); },
                    halo::ErrorCode::Kernel, std::format("rot_dims {} with head_dim {}", bad_rot, hd));
    }
}

// An outgrown indexed RoPE table stays alive exactly while a stream's recording binds it: a
// recording submitted before the growth still reads the old table (same bits as the CPU op), and
// its stream's wait(), abort() or destruction frees it. A growth nothing binds frees it at once.
TEST(VulkanBackend, OutgrownRopeTablesAreFreedOnceNoRecordingBindsThem) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t T = 4, nh = 2, hd = 64, rot = 64;
    const float theta = 1e7f;
    const auto stats = [&] { return hb::vulkan_rope_table_stats(*p.vk); };
    // One rope call recorded (not waited) into d's stream at `pos`; returns the rotated tensor.
    struct Call {
        hb::TensorRef x;
        std::vector<float> x0;
    };
    const auto record = [&](Dev& d, const std::vector<std::int32_t>& pos, std::uint32_t seed) {
        Call c{{}, randn(std::size_t{T} * nh * hd, seed)};
        c.x = d.put(c.x0);
        const hb::TensorRef rpos = d.import_ro(std::as_bytes(std::span(pos)));
        p.vk->partial_rope(*d.s, hb::RopeArgs{c.x, rpos, T, nh, hd, rot, theta, 0, {}});
        return c;
    };
    const auto cpu_rope = [&](const Call& c, const std::vector<std::int32_t>& pos) {
        Dev d(*p.cpu);
        const hb::TensorRef rx = d.put(c.x0);
        const hb::TensorRef rpos = d.import_ro(std::as_bytes(std::span(pos)));
        p.cpu->partial_rope(*d.s, hb::RopeArgs{rx, rpos, T, nh, hd, rot, theta, 0, {}});
        return d.get<float>(rx, c.x0.size());
    };
    const std::vector<std::int32_t> low{0, 1, 2, 3}, mid{4096, 5, 6, 7}, high{20000, 8, 9, 10}, top{40000, 1, 2, 3};

    // wait(): a recording submitted against the 4096-row table, then a growth (16384 rows) from another stream.
    {
        Dev a(*p.vk);
        const Call ca = record(a, low, 70);
        a.s->submit();
        EXPECT_EQ(stats().live, 1u) << "one (rot_dims, theta) table after the first rope";
        EXPECT_EQ(stats().retired, 0u) << "nothing outgrown yet";
        {
            Dev b(*p.vk);
            const Call cb = record(b, mid, 71);
            EXPECT_EQ(stats().retired, 1u) << "the 4096-row table is outgrown but a's submitted recording binds it";
            EXPECT_EQ(stats().retired_bytes, std::uint64_t{4096} * rot * 4) << "the retired table is the 4096-row one";
            EXPECT_TRUE(bitwise(b.get<float>(cb.x, cb.x0.size()), cpu_rope(cb, mid), "rope at {4096, 5, 6, 7} after growth"));
        }
        EXPECT_EQ(stats().retired, 1u) << "b's wait() released the new table only; a still binds the old one";
        EXPECT_TRUE(bitwise(a.get<float>(ca.x, ca.x0.size()), cpu_rope(ca, low),
                            "rope recorded on the outgrown table, executed after the growth"));
        EXPECT_EQ(stats().retired, 0u) << "a's wait() released the last recording binding the outgrown table";
    }
    // A growth no recording binds frees the outgrown table at once.
    {
        Dev d(*p.vk);
        const Call c = record(d, high, 72);  // 16384 -> 32768 rows; the old table is bound by nobody
        EXPECT_EQ(stats().retired, 0u) << "the 16384-row table had no recording left: freed at the growth";
        EXPECT_TRUE(bitwise(d.get<float>(c.x, c.x0.size()), cpu_rope(c, high), "rope at {20000, 8, 9, 10}"));
    }
    // abort() and stream destruction release too.
    {
        Dev a(*p.vk);
        (void)record(a, low, 73);  // binds the 32768-row table
        Dev b(*p.vk);
        (void)record(b, top, 74);  // grows to 65536 rows
        EXPECT_EQ(stats().retired, 1u) << "a's unsubmitted recording binds the 32768-row table";
        a.s->abort();
        EXPECT_EQ(stats().retired, 0u) << "abort() discarded the recording binding the outgrown table";
        EXPECT_EQ(stats().live, 1u) << "growth replaces the (rot_dims, theta) table, it doesn't add one";
    }
    {
        Dev a(*p.vk);
        (void)record(a, low, 76);
        {
            Dev b(*p.vk);
            (void)record(b, std::vector<std::int32_t>{70000, 0, 1, 2}, 77);  // 131072 rows
            EXPECT_EQ(stats().retired, 1u) << "a binds the 65536-row table";
        }
        a.s.reset();
        EXPECT_EQ(stats().retired, 0u) << "destroying a's stream released the outgrown table";
    }
    expect_code([&] { (void)hb::vulkan_rope_table_stats(*p.cpu); }, halo::ErrorCode::Api, "stats of the CPU backend");
}

// On a hung device the GPU may still run a recording its stream gave up on: abort() then keeps the
// outgrown tables it binds (until the backend goes away) instead of returning their memory to the
// context's recycle cache for reuse.
TEST(VulkanBackend, AbortOnAHungDeviceKeepsTheOutgrownRopeTablesItBinds) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t T = 4, nh = 2, hd = 64, rot = 64;
    const auto record = [&](Dev& d, const std::vector<std::int32_t>& pos, std::uint32_t seed) {
        const hb::TensorRef x = d.put(randn(std::size_t{T} * nh * hd, seed));
        const hb::TensorRef rpos = d.import_ro(std::as_bytes(std::span(pos)));
        p.vk->partial_rope(*d.s, hb::RopeArgs{x, rpos, T, nh, hd, rot, 1e7f, 0, {}});
    };
    Dev a(*p.vk);
    record(a, {0, 1, 2, 3}, 80);  // binds the 4096-row table
    Dev b(*p.vk);
    record(b, {9000, 0, 1, 2}, 81);  // grows it to 16384 rows
    ASSERT_EQ(hb::vulkan_rope_table_stats(*p.vk).retired, 1u) << "a binds the outgrown 4096-row table";
    ctx->mark_hung();
    a.s->abort();
    EXPECT_EQ(hb::vulkan_rope_table_stats(*p.vk).retired, 1u)
        << "abort() on a hung device freed (recycled) a table the device may still read";
    b.s->abort();
    EXPECT_EQ(hb::vulkan_rope_table_stats(*p.vk).retired, 1u) << "b's abort kept nothing outgrown";
}

// RopeArgs::replay_positions: a replayable rope sizes the indexed table for every position a replay
// may write, up front. Recorded at {0..3} with replay range 10000, a later rope at 9000 must not grow
// (outgrow) the table the first recording binds; without the range it does. Positions outside the
// range are refused by both backends, and a range past the table cap by Vulkan.
TEST(VulkanBackend, RopeReplayRangeSizesTheIndexedTableUpFront) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const std::uint32_t T = 4, nh = 2, hd = 64, rot = 64;
    const float theta = 1e7f;
    const std::vector<std::int32_t> low{0, 1, 2, 3}, high{9000, 4, 5, 9999};
    const auto rope = [&](hb::Backend& be, Dev& d, const std::vector<float>& x0, const std::vector<std::int32_t>& pos,
                          std::uint32_t replay) {
        const hb::TensorRef x = d.put(x0);
        const hb::TensorRef rpos = d.import_ro(std::as_bytes(std::span(pos)));
        be.partial_rope(*d.s, hb::RopeArgs{x, rpos, T, nh, hd, rot, theta, 0, {}, replay});
        return x;
    };
    for (const std::uint32_t replay : {0u, 10000u}) {
        Pair p = make_pair(ctx);
        const auto x_low = randn(std::size_t{T} * nh * hd, 90), x_high = randn(std::size_t{T} * nh * hd, 91);
        Dev a(*p.vk);
        const hb::TensorRef ra = rope(*p.vk, a, x_low, low, replay);
        a.s->submit();
        Dev b(*p.vk);
        const hb::TensorRef rb = rope(*p.vk, b, x_high, high, replay);
        const auto stats = hb::vulkan_rope_table_stats(*p.vk);
        if (replay == 0) {
            EXPECT_EQ(stats.retired, 1u) << "without a replay range the 4096-row table a binds is outgrown by 9999";
        } else {
            EXPECT_EQ(stats.retired, 0u) << "replay_positions 10000 at {0..3}: the table must already cover 9999 "
                                            "(it was outgrown, so a replay of a at 9000 would skip those tokens)";
        }
        EXPECT_EQ(stats.live, 1u) << "one (rot_dims, theta) table, replay " << replay;
        Dev c(*p.cpu);
        const hb::TensorRef ca = rope(*p.cpu, c, x_low, low, replay);
        const hb::TensorRef cb = rope(*p.cpu, c, x_high, high, replay);
        EXPECT_TRUE(bitwise(b.get<float>(rb, x_high.size()), c.get<float>(cb, x_high.size()),
                            std::format("rope at {{9000, 4, 5, 9999}}, replay {}", replay)));
        EXPECT_TRUE(bitwise(a.get<float>(ra, x_low.size()), c.get<float>(ca, x_low.size()),
                            std::format("rope at {{0..3}}, replay {}", replay)));
    }
    Pair p = make_pair(ctx);
    const auto x0 = randn(std::size_t{T} * nh * hd, 92);
    for (hb::Backend* be : {p.cpu.get(), p.vk.get()}) {
        const char* name = be == p.cpu.get() ? "cpu" : "vulkan";
        Dev d(*be);
        expect_code([&] { (void)rope(*be, d, x0, {0, 1, 10000, 3}, 10000); }, halo::ErrorCode::Kernel,
                    std::format("{}: position 10000 = the replay range's end", name));
        expect_code([&] { (void)rope(*be, d, x0, {0, -1, 2, 3}, 10000); }, halo::ErrorCode::Kernel,
                    std::format("{}: negative position with a replay range", name));
    }
    Dev d(*p.vk);
    expect_code([&] { (void)rope(*p.vk, d, x0, low, 262145); }, halo::ErrorCode::Unsupported,
                "vulkan: replay range one past the 262144-row cap at rot_dims 64");
    (void)rope(*p.vk, d, x0, low, 262144);  // exactly the cap is fine
    EXPECT_EQ(hb::vulkan_rope_table_stats(*p.vk).live, 1u) << "the capped table";
}

// next.md step 4, slice 3's backend primitive: Stream::replay() runs the last recording again over
// the buffers' current contents. A forward rewrites its inputs in place and replays: here another
// stream rewrites the ids GET_ROWS gathers by. Each replay's wait() copies the download into the
// same host memory again and checks the op's device status word again (an id past the table, written
// before a replay, raises Error(Kernel) at that replay's wait()), and a second wait() with nothing
// recorded keeps the recording replayable.
TEST(VulkanBackend, StreamReplayRerunsTheRecordingWithItsDownloadsAndStatusWords) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    constexpr std::uint32_t kRows = 7, kCols = 24, kIds = 3;
    const std::vector<float> table = randn(std::size_t{kRows} * kCols, 120);
    const auto rows_of = [&](const std::vector<std::int32_t>& ids) {
        std::vector<float> out;
        for (const std::int32_t id : ids) {
            const auto row = std::span(table).subspan(std::size_t(id) * kCols, kCols);
            out.insert(out.end(), row.begin(), row.end());
        }
        return out;
    };
    Dev d(*be);
    const hb::TensorRef tb = d.put(table);
    const hb::TensorRef ids = d.put(std::vector<std::int32_t>{2, 0, 6});
    const hb::TensorRef out = d.zeros(std::size_t{kIds} * kCols * sizeof(float));
    be->copy(*d.s, hb::CopyArgs{tb, out, std::size_t{kIds} * kCols * sizeof(float), {}});  // out's zero-fill runs here
    d.sync();
    EXPECT_FALSE(d.s->replayable()) << "the setup recording zero-filled fresh buffers: a replay would zero them again";

    std::vector<float> got(std::size_t{kIds} * kCols, -1.0f);
    be->get_rows(*d.s, hb::GetRowsArgs{halo::DType::F32, tb, ids, out, kRows, kCols, kIds, {}, {}});
    be->download(*d.s, out, std::as_writable_bytes(std::span(got)));
    d.sync();
    ASSERT_TRUE(bitwise(got, rows_of({2, 0, 6}), "recorded GET_ROWS at ids {2, 0, 6}"));
    ASSERT_TRUE(d.s->replayable()) << "one recording over already-filled buffers, completed through wait()";
    d.s->wait();
    EXPECT_TRUE(d.s->replayable()) << "a second wait() with nothing recorded must keep the recording";

    const auto rewrite_ids = [&](const std::vector<std::int32_t>& v) {
        Dev w(*be);  // another stream: d's recording stays the last one
        be->upload(*w.s, ids, std::as_bytes(std::span(v)));
        w.sync();
    };
    for (const std::vector<std::int32_t>& v : {std::vector<std::int32_t>{5, 5, 1}, std::vector<std::int32_t>{3, 6, 0}}) {
        rewrite_ids(v);
        std::ranges::fill(got, -1.0f);
        d.s->replay();
        d.s->wait();
        EXPECT_TRUE(bitwise(got, rows_of(v), std::format("replayed GET_ROWS after the ids became {{{}, {}, {}}}: the "
                                                         "download must land in the same host memory again",
                                                         v[0], v[1], v[2])));
        EXPECT_TRUE(d.s->replayable()) << "a clean replay keeps the recording replayable";
    }
    rewrite_ids({1, kRows, 2});  // an id past the table
    d.s->replay();
    expect_code([&] { d.s->wait(); }, halo::ErrorCode::Kernel,
                "replay over an id past the table: its GET_ROWS status word must be checked again");
    EXPECT_FALSE(d.s->replayable()) << "a replay that raised a device data error is dropped";
    expect_code([&] { d.s->replay(); }, halo::ErrorCode::Kernel, "replay after a data error");
}

// A replay's writes to a writable import reach the caller's memory at that replay's wait(), like the
// first run's (the write ranges are marked for write-back again).
TEST(VulkanBackend, StreamReplayWritesImportsBackAgain) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    Dev d(*be);
    const std::vector<float> first = randn(32, 124), second = randn(32, 125);
    const hb::TensorRef in = d.put(first);
    std::vector<float> host(32, 0.0f);
    const hb::TensorRef rw = d.import_rw(std::as_writable_bytes(std::span(host)));
    d.sync();
    be->copy(*d.s, hb::CopyArgs{in, rw, 32 * 4, {}});
    d.sync();
    ASSERT_TRUE(bitwise(host, first, "recorded copy into the import"));
    ASSERT_TRUE(d.s->replayable());
    {
        Dev w(*be);
        be->upload(*w.s, in, std::as_bytes(std::span(second)));
        w.sync();
    }
    std::ranges::fill(host, -7.0f);
    d.s->replay();
    d.s->wait();
    EXPECT_TRUE(bitwise(host, second, "replayed copy into the import: written back at the replay's wait()"));
}

// Two streams with writes in flight: a wait() mirrors its own stream's import writes only. It must not
// take over the other's (the device may not have run them yet), or their own wait() mirrors nothing.
TEST(VulkanBackend, AWaitLeavesAnotherStreamsImportWritesToItsOwnWait) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    Dev a(*be), b(*be);
    const std::vector<float> first = randn(32, 126), second = randn(32, 127), before(32, 3.0f);
    const hb::TensorRef in = b.put(first), in_a = a.put(second);
    std::vector<float> host = before, host_a = before;
    const hb::TensorRef rw = b.import_rw(std::as_writable_bytes(std::span(host)));
    const hb::TensorRef rw_a = a.import_rw(std::as_writable_bytes(std::span(host_a)));
    a.sync();
    b.sync();
    be->copy(*b.s, hb::CopyArgs{in, rw, 32 * 4, {}});
    be->copy(*a.s, hb::CopyArgs{in_a, rw_a, 32 * 4, {}});
    a.sync();
    EXPECT_TRUE(bitwise(host_a, second, "stream a's import at a's wait()"));
    EXPECT_TRUE(bitwise(host, before, "stream b's import at a's wait(): b's copy is not submitted yet"));
    b.sync();
    EXPECT_TRUE(bitwise(host, first, "stream b's import at b's own wait(), after a's wait()"));
    // The same between a replay and its wait().
    ASSERT_TRUE(b.s->replayable());
    be->upload(*a.s, in, std::as_bytes(std::span(second)));
    a.sync();
    b.s->replay();
    a.sync();
    std::ranges::fill(host, -7.0f);
    b.s->wait();
    EXPECT_TRUE(bitwise(host, second, "stream b's import at its replay's wait(), after a's wait()"));
}

// The write-back covers exactly the bytes the ops wrote, wherever they start in the import, once
// per stretch: two touching writes, one apart from them, and nothing in between.
TEST(VulkanBackend, ImportWritesPastTheStartAreWrittenBackAndNothingElseIs) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    Dev d(*be);
    const std::vector<float> src = randn(64, 128);
    const hb::TensorRef in = d.put(src);
    std::vector<float> host(64, 0.0f);
    const hb::TensorRef rw = d.import_rw(std::as_writable_bytes(std::span(host)));
    d.sync();
    auto copy = [&](std::uint64_t at, std::uint64_t n) {
        hb::TensorRef from = in, to = rw;
        from.offset = to.offset = at * 4;
        from.bytes = to.bytes = n * 4;
        be->copy(*d.s, hb::CopyArgs{from, to, n * 4, {}});
    };
    copy(48, 8);
    copy(24, 8);
    copy(16, 8);
    std::ranges::fill(host, -7.0f);  // shows which bytes the wait() stores
    d.sync();
    std::vector<float> want(64, -7.0f);
    std::copy_n(src.begin() + 16, 16, want.begin() + 16);
    std::copy_n(src.begin() + 48, 8, want.begin() + 48);
    EXPECT_TRUE(bitwise(host, want, "floats [16, 32) and [48, 56) written, the rest left alone"));
    // A write-only import stops at its write-back prefix, for a write that starts inside it too.
    std::vector<float> slots(64, -7.0f);
    const auto wo = be->import_host_writeonly(std::as_writable_bytes(std::span(slots)), 24 * 4);
    hb::TensorRef from = in, to = hb::TensorRef::of(*wo);
    from.offset = to.offset = 16 * 4;
    from.bytes = to.bytes = 32 * 4;
    be->copy(*d.s, hb::CopyArgs{from, to, 32 * 4, {}});
    d.sync();
    std::vector<float> want_slots(64, -7.0f);
    std::copy_n(src.begin() + 16, 8, want_slots.begin() + 16);
    EXPECT_TRUE(bitwise(slots, want_slots, "write-only import, prefix of 24 floats, floats [16, 48) written"));
}

// A run that raised a data error keeps the caller's bytes for good: a later wait() must not bring
// its import writes back.
TEST(VulkanBackend, AFailedRunsImportWritesNeverReachTheHost) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    Dev d(*be);
    const std::vector<float> before(32, 3.0f);
    std::vector<float> host = before;
    const hb::TensorRef in = d.put(randn(32, 129));
    const hb::TensorRef rw = d.import_rw(std::as_writable_bytes(std::span(host)));
    const std::vector<std::int32_t> bad{3, 10};
    const hb::TensorRef tb = d.put(randn(4 * 8, 130)), ids = d.import_ro(std::as_bytes(std::span(bad))), emb = d.zeros(2 * 8 * 4);
    be->copy(*d.s, hb::CopyArgs{in, rw, 32 * 4, {}});
    be->get_rows(*d.s, hb::GetRowsArgs{halo::DType::F32, tb, ids, emb, 4, 8, 2, {}, {}});
    expect_code([&] { d.sync(); }, halo::ErrorCode::Kernel, "bad row id at wait");
    EXPECT_TRUE(bitwise(host, before, "import after the failed run"));
    d.sync();
    EXPECT_TRUE(bitwise(host, before, "import after the next successful wait()"));
}

// An op refused at validation may already have marked its output. When the caller then releases that
// import, wait() must not touch it, nor another import that got its address.
TEST(VulkanBackend, AReleasedImportIsNotWrittenBack) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    Dev d(*be);
    const std::vector<float> before(32, 5.0f);
    std::vector<float> old_host(32, 1.0f), new_host = before;
    auto old_import = be->import_host(std::as_writable_bytes(std::span(old_host)));
    hb::TensorRef from = hb::TensorRef::of(*old_import), to = from;
    from.bytes = to.bytes = 16 * 4;
    to.offset = 8 * 4;
    expect_code([&] { be->copy(*d.s, hb::CopyArgs{from, to, 16 * 4, {}}); }, halo::ErrorCode::Kernel, "overlapping copy");
    std::ranges::fill(old_host, -7.0f);
    old_import.reset();
    const auto next = be->import_host_writeonly(std::as_writable_bytes(std::span(new_host)), 32 * 4);
    d.sync();
    EXPECT_TRUE(bitwise(old_host, std::vector<float>(32, -7.0f), "the released import's memory"));
    EXPECT_TRUE(bitwise(new_host, before, "a new import no op wrote"));
}

// next.md step 4, slice 3's host-writable step inputs: a replayed forward reads its next ids and
// positions from the same import_step_readonly buffers. The caller rewrites its host bytes in place
// and calls refresh_step_input; the replay then gathers by the new ids and ropes by the new
// positions, bit for bit the CPU ops at the new values.
TEST(VulkanBackend, RefreshedStepInputsFeedAReplayTheRewrittenIdsAndPositions) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    hb::Backend& be = *p.vk;
    constexpr std::uint32_t kRows = 9, kCols = 128, T = 3, nh = 1, hd = 128, rot = 64;
    constexpr float theta = 1e7f;
    const std::vector<float> table = randn(std::size_t{kRows} * kCols, 130);
    std::vector<std::int32_t> ids{4, 0, 8}, pos{0, 1, 2};
    Dev d(be);
    const hb::TensorRef tb = d.put(table);
    const hb::TensorRef x = d.zeros(std::size_t{T} * kCols * sizeof(float));
    const hb::TensorRef rids = d.import_step(std::as_bytes(std::span(ids)));
    const hb::TensorRef rpos = d.import_step(std::as_bytes(std::span(pos)));
    be.copy(*d.s, hb::CopyArgs{tb, x, std::size_t{T} * kCols * sizeof(float), {}});  // x's zero-fill runs here
    d.sync();

    std::vector<float> got(std::size_t{T} * kCols, -1.0f);
    be.get_rows(*d.s, hb::GetRowsArgs{halo::DType::F32, tb, rids, x, kRows, kCols, T, {}, {}});
    be.partial_rope(*d.s, hb::RopeArgs{x, rpos, T, nh, hd, rot, theta, 0, {}, 4096});
    be.download(*d.s, x, std::as_writable_bytes(std::span(got)));
    d.sync();
    ASSERT_TRUE(d.s->replayable()) << "GET_ROWS + RoPE over filled buffers, completed through wait()";

    const auto cpu_step = [&](const std::vector<std::int32_t>& i, const std::vector<std::int32_t>& q) {
        Dev c(*p.cpu);
        const hb::TensorRef ctb = c.put(table);
        const hb::TensorRef cx = c.zeros(std::size_t{T} * kCols * sizeof(float));
        p.cpu->get_rows(*c.s, hb::GetRowsArgs{halo::DType::F32, ctb, c.import_step(std::as_bytes(std::span(i))), cx,
                                              kRows, kCols, T, {}, {}});
        p.cpu->partial_rope(*c.s, hb::RopeArgs{cx, c.import_step(std::as_bytes(std::span(q))), T, nh, hd, rot, theta, 0,
                                               {}, 4096});
        return c.get<float>(cx, std::size_t{T} * kCols);
    };
    ASSERT_TRUE(bitwise(got, cpu_step(ids, pos), "recorded step at ids {4, 0, 8}, positions {0, 1, 2}"));

    for (const auto& [ni, np] : {std::pair{std::vector<std::int32_t>{1, 1, 7}, std::vector<std::int32_t>{3, 4, 5}},
                                 std::pair{std::vector<std::int32_t>{8, 2, 3}, std::vector<std::int32_t>{4000, 6, 4095}}}) {
        std::ranges::copy(ni, ids.begin());
        std::ranges::copy(np, pos.begin());
        be.refresh_step_input(*rids.buffer);
        be.refresh_step_input(*rpos.buffer);
        std::ranges::fill(got, -1.0f);
        d.s->replay();
        d.s->wait();
        EXPECT_TRUE(bitwise(got, cpu_step(ids, pos),
                            std::format("replay after refreshing ids {{{}, {}, {}}} and positions {{{}, {}, {}}}", ids[0],
                                        ids[1], ids[2], pos[0], pos[1], pos[2])));
        EXPECT_TRUE(d.s->replayable()) << "refreshing step inputs between replays keeps the recording";
    }
}

// refresh_step_input runs only between recordings: never while an op that reads the buffer is
// recorded, submitted or replaying (the device may read the old copy, and ops may have read the
// host bytes at record time), on any stream; and only on step imports.
TEST(VulkanBackend, RefreshStepInputRefusesWhileARecordingReadsIt) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    hb::Backend& be = *p.vk;
    std::vector<std::int32_t> host(8, 1);
    Dev d(be);
    const hb::TensorRef in = d.import_step(std::as_bytes(std::span(host)));
    const hb::TensorRef out = d.zeros(32);
    be.copy(*d.s, hb::CopyArgs{in, out, 32, {}});  // out's zero-fill runs here
    d.sync();
    const auto copy = [&](Dev& s) { be.copy(*s.s, hb::CopyArgs{in, out, 32, {}}); };
    const auto refused = [&](const std::string& what) {
        expect_code([&] { be.refresh_step_input(*in.buffer); }, halo::ErrorCode::Kernel, what);
    };
    be.refresh_step_input(*in.buffer);  // idle: fine

    copy(d);
    refused("an op that reads it is recorded, not submitted");
    d.s->submit();
    refused("submitted, not waited");
    d.s->wait();
    be.refresh_step_input(*in.buffer);
    ASSERT_TRUE(d.s->replayable());
    d.s->replay();
    refused("a replay is in flight");
    d.s->wait();
    be.refresh_step_input(*in.buffer);

    {
        Dev o(be);  // another stream reading it blocks the refresh too
        copy(o);
        refused("another stream recorded a read of it");
        o.s->abort();
        be.refresh_step_input(*in.buffer);
        copy(o);
        refused("another stream, recorded again");
    }  // the stream's end releases it
    be.refresh_step_input(*in.buffer);

    {
        // A stream that outlives the step input releases it safely (Step's arena may go first).
        std::vector<std::int32_t> tmp(8, 2);
        auto s = be.create_stream();
        {
            auto b = be.import_step_readonly(std::as_bytes(std::span(tmp)));
            be.copy(*s, hb::CopyArgs{hb::TensorRef::of(*b), out, 32, {}});
            expect_code([&] { be.refresh_step_input(*b); }, halo::ErrorCode::Kernel, "fresh import, recorded read");
        }  // the import goes first, its read still recorded
        s->abort();  // discards the recording (never runs) and releases the dead import's mark
    }

    {
        // An op that fails validation after resolving the step input records nothing: it blocks a
        // refresh until wait()/abort(), but the kept recording stays replayable.
        expect_code([&] { be.copy(*d.s, hb::CopyArgs{in, in, 32, {}}); }, halo::ErrorCode::Kernel,
                    "copy into the read-only step input");
        refused("a failed op resolved it");
        EXPECT_TRUE(d.s->replayable()) << "an op that recorded nothing must not drop the kept recording";
        d.s->replay();
        d.s->wait();
        be.refresh_step_input(*in.buffer);
    }

    {
        // A kept recording whose RoPE baked the positions in on the host (no replay range) pins them:
        // a replay would rope by the old positions (or skip a token past the recorded table).
        std::vector<std::int32_t> pos{0, 1};
        Dev r(be);
        const hb::TensorRef x = r.put(randn(2 * 64, 131));
        const hb::TensorRef rp = r.import_step(std::as_bytes(std::span(pos)));
        r.sync();
        for (const std::uint32_t replay : {0u, 64u}) {
            be.partial_rope(*r.s, hb::RopeArgs{x, rp, 2, 1, 64, 64, 1e4f, 0, {}, replay});
            r.sync();
            ASSERT_TRUE(r.s->replayable()) << "replay range " << replay;
            if (replay == 0) {
                expect_code([&] { be.refresh_step_input(*rp.buffer); }, halo::ErrorCode::Kernel,
                            "kept RoPE recording without a replay range baked the positions in");
                r.s->replay();
                expect_code([&] { be.refresh_step_input(*rp.buffer); }, halo::ErrorCode::Kernel,
                            "while its replay runs");
                r.s->wait();
                expect_code([&] { be.refresh_step_input(*rp.buffer); }, halo::ErrorCode::Kernel,
                            "kept again after the replay's wait()");
            } else {
                be.refresh_step_input(*rp.buffer);  // the new recording replaced the pinning one
            }
        }
        be.partial_rope(*r.s, hb::RopeArgs{x, rp, 2, 1, 64, 64, 1e4f, 0, {}, 0});
        r.sync();
        expect_code([&] { be.refresh_step_input(*rp.buffer); }, halo::ErrorCode::Kernel, "pinned again");
        r.s->abort();
        be.refresh_step_input(*rp.buffer);  // abort() drops the kept recording
    }

    expect_code([&] { be.refresh_step_input(*out.buffer); }, halo::ErrorCode::Api, "vulkan: an allocate()d buffer");
    const hb::TensorRef ro = d.import_ro(std::as_bytes(std::span(host)));
    expect_code([&] { be.refresh_step_input(*ro.buffer); }, halo::ErrorCode::Api,
                "vulkan: an import_host_readonly copy (device-local)");
    Dev c(*p.cpu);
    const hb::TensorRef cin = c.import_step(std::as_bytes(std::span(host)));
    p.cpu->refresh_step_input(*cin.buffer);  // zero-copy: a check only
    expect_code([&] { p.cpu->refresh_step_input(*c.zeros(32).buffer); }, halo::ErrorCode::Api, "cpu: an allocate()d buffer");
    expect_code([&] { be.refresh_step_input(*cin.buffer); }, halo::ErrorCode::Api, "vulkan: the CPU backend's import");
    expect_code([&] { p.cpu->refresh_step_input(*in.buffer); }, halo::ErrorCode::Api, "cpu: the Vulkan backend's import");
}

// What is not replayable at the backend level, and what ends a kept recording.
TEST(VulkanBackend, StreamReplayRefusesWhatItCannotRunAgainWhole) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    {
        Dev c(*p.cpu);
        const hb::TensorRef x = c.put(std::vector<float>(8, 1.0f));
        const hb::TensorRef y = c.zeros(32);
        p.cpu->copy(*c.s, hb::CopyArgs{x, y, 32, {}});
        c.sync();
        EXPECT_FALSE(c.s->replayable()) << "the CPU backend runs ops eagerly";
        expect_code([&] { c.s->replay(); }, halo::ErrorCode::Unsupported, "cpu: replay");
    }
    hb::Backend& be = *p.vk;
    Dev d(be);
    EXPECT_FALSE(d.s->replayable()) << "a new stream has nothing to replay";
    expect_code([&] { d.s->replay(); }, halo::ErrorCode::Kernel, "replay on a new stream");
    const hb::TensorRef x = d.put(randn(16, 121));
    const hb::TensorRef y = d.put(randn(16, 122));
    d.sync();
    const auto copy = [&] { be.copy(*d.s, hb::CopyArgs{x, y, 64, {}}); };

    copy();
    d.sync();
    ASSERT_TRUE(d.s->replayable()) << "a copy between filled buffers";
    copy();  // a new recording begins: the kept one is gone (its command buffer was reset)
    EXPECT_FALSE(d.s->replayable()) << "a recording in progress";
    expect_code([&] { d.s->replay(); }, halo::ErrorCode::Kernel, "replay while recording");
    d.sync();
    EXPECT_TRUE(d.s->replayable()) << "the new recording replaces the kept one";

    // A replay in flight: not replayable until its wait(), and a second replay() is refused.
    d.s->replay();
    EXPECT_FALSE(d.s->replayable()) << "a replay is in flight";
    expect_code([&] { d.s->replay(); }, halo::ErrorCode::Kernel, "replay() twice without a wait()");
    d.s->wait();
    EXPECT_TRUE(d.s->replayable()) << "the replay's wait() keeps it";

    // Ops recorded after replay() and before wait() begin a second command buffer: not one recording.
    d.s->replay();
    copy();
    d.sync();
    EXPECT_FALSE(d.s->replayable()) << "replay() then more ops before wait(): two command buffers in one window";

    // Two recordings between waits (submit, then more work): replay() would only rerun the second.
    copy();
    d.s->submit();
    copy();
    d.sync();
    EXPECT_FALSE(d.s->replayable()) << "submit() then more ops before wait(): two command buffers in one window";

    copy();
    d.sync();
    ASSERT_TRUE(d.s->replayable());
    const hb::TensorRef z = d.zeros(64);
    const std::vector<float> twos(16, 2.0f);
    be.upload(*d.s, z, std::as_bytes(std::span(twos)));  // zero-fill + staged copy
    d.sync();
    EXPECT_FALSE(d.s->replayable()) << "the recording zero-filled a fresh buffer";

    copy();
    d.sync();
    ASSERT_TRUE(d.s->replayable());
    d.s->abort();
    EXPECT_FALSE(d.s->replayable()) << "abort() drops the kept recording";
    expect_code([&] { d.s->replay(); }, halo::ErrorCode::Kernel, "replay after abort()");
}

// A kept recording holds the outgrown RoPE tables it binds until a later recording's wait(), so a
// replay after another stream grew the table still reads the table it was recorded against (before:
// the hold ended at the first wait(), and a replay could bind a freed buffer).
TEST(VulkanBackend, AKeptRecordingHoldsTheRopeTablesItBindsUntilTheNextRecording) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t T = 4, nh = 2, hd = 64, rot = 64;
    const std::vector<std::int32_t> pos{0, 1, 2, 3};
    const auto x0 = randn(std::size_t{T} * nh * hd, 123);
    const auto stats = [&] { return hb::vulkan_rope_table_stats(*p.vk); };
    // CPU reference: the rope applied `times` times in place.
    const auto cpu_rope = [&](int times) {
        Dev c(*p.cpu);
        const hb::TensorRef x = c.put(x0);
        const hb::TensorRef rp = c.import_ro(std::as_bytes(std::span(pos)));
        for (int i = 0; i < times; ++i) p.cpu->partial_rope(*c.s, hb::RopeArgs{x, rp, T, nh, hd, rot, 1e7f, 0, {}, 8});
        return c.get<float>(x, x0.size());
    };
    Dev a(*p.vk);
    const hb::TensorRef x = a.put(x0);
    const hb::TensorRef rp = a.import_step(std::as_bytes(std::span(pos)));
    a.sync();
    std::vector<float> got(x0.size());
    p.vk->partial_rope(*a.s, hb::RopeArgs{x, rp, T, nh, hd, rot, 1e7f, 0, {}, 8});  // binds the 4096-row table
    p.vk->download(*a.s, x, std::as_writable_bytes(std::span(got)));
    a.sync();
    ASSERT_TRUE(a.s->replayable()) << "a rope over filled buffers";
    EXPECT_TRUE(bitwise(got, cpu_rope(1), "recorded rope"));
    {
        Dev b(*p.vk);
        const hb::TensorRef xb = b.put(x0);
        const std::vector<std::int32_t> far{9000, 0, 1, 2};
        const hb::TensorRef rb = b.import_ro(std::as_bytes(std::span(far)));
        p.vk->partial_rope(*b.s, hb::RopeArgs{xb, rb, T, nh, hd, rot, 1e7f, 0, {}});  // grows to 16384 rows
        b.sync();
    }
    EXPECT_EQ(stats().retired, 1u) << "a's kept (replayable) recording binds the outgrown 4096-row table: it must "
                                      "stay alive after a's wait()";
    a.s->replay();
    a.s->wait();
    EXPECT_TRUE(bitwise(got, cpu_rope(2), "replayed rope on the outgrown table, after another stream grew it"));
    EXPECT_EQ(stats().retired, 1u) << "the replay keeps holding it";
    p.vk->download(*a.s, x, std::as_writable_bytes(std::span(got)));  // a new recording, binding no table
    a.sync();
    EXPECT_EQ(stats().retired, 0u) << "the next recording's wait() released the kept one's tables";

    // abort() releases a kept recording's tables too.
    Dev c(*p.vk);
    const hb::TensorRef xc = c.put(x0);
    const std::vector<std::int32_t> mid{9500, 0, 1, 2};
    const hb::TensorRef rc = c.import_ro(std::as_bytes(std::span(mid)));
    c.sync();
    p.vk->partial_rope(*c.s, hb::RopeArgs{xc, rc, T, nh, hd, rot, 1e7f, 0, {}, 16384});  // binds the 16384-row table
    c.sync();
    ASSERT_TRUE(c.s->replayable());
    {
        Dev b(*p.vk);
        const hb::TensorRef xb = b.put(x0);
        const std::vector<std::int32_t> far{20000, 0, 1, 2};
        const hb::TensorRef rb = b.import_ro(std::as_bytes(std::span(far)));
        p.vk->partial_rope(*b.s, hb::RopeArgs{xb, rb, T, nh, hd, rot, 1e7f, 0, {}});  // grows to 32768 rows
        b.sync();
    }
    EXPECT_EQ(stats().retired, 1u) << "c's kept recording binds the outgrown 16384-row table";
    c.s->abort();
    EXPECT_EQ(stats().retired, 0u) << "abort() must release the kept recording's tables";
}

TEST(VulkanBackend, ConvAndGatedDeltaRuleBothFormsMatchCpu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t T = 11, nk = 2, nv = 4, dk = 32, dv = 32, K = 4, n_slots = 3;
    const std::uint32_t C = 2 * nk * dk + nv * dv;
    const auto qkv = randn(std::size_t{T} * C, 30), cw = randn(std::size_t{C} * K, 31, 0.5f);
    const auto alpha = randn(std::size_t{T} * nv, 32), bin = randn(std::size_t{T} * nv, 33);
    const auto dt = randn(nv, 34);
    std::vector<float> ssm_a(nv);
    for (std::uint32_t j = 0; j < nv; ++j) ssm_a[j] = -0.5f - 0.1f * float(j);
    const auto cs0 = randn(std::size_t{K - 1} * C, 35), s0 = randn(std::size_t{nv} * dk * dv, 36, 0.3f);
    const std::size_t sn = std::size_t{nv} * dk * dv;
    std::array<std::vector<float>, 2> recurrent_out, chunked_out;  // {cpu, vk}
    for (const hb::GdnForm form : {hb::GdnForm::Recurrent, hb::GdnForm::Chunked}) {
        const bool ch = form == hb::GdnForm::Chunked;
        SCOPED_TRACE(ch ? "chunked" : "recurrent");
        struct Host {
            std::vector<float> conv_state, conv_slots, state, slots;
        };
        auto run = [&](hb::Backend& be, Host& h) {
            Dev d(be);
            const hb::TensorRef rqkv = d.put(qkv), rcw = d.put(cw), ral = d.put(alpha), rb = d.put(bin), rdt = d.put(dt),
                                ra = d.put(ssm_a);
            const hb::TensorRef rcs = d.import_rw(std::as_writable_bytes(std::span(h.conv_state)));
            const hb::TensorRef rcsl = d.import_rw(std::as_writable_bytes(std::span(h.conv_slots)));
            const hb::TensorRef rst = d.import_rw(std::as_writable_bytes(std::span(h.state)));
            const hb::TensorRef rsl = d.import_rw(std::as_writable_bytes(std::span(h.slots)));
            const hb::TensorRef conv = d.zeros(std::size_t{T} * C * 4), g = d.zeros(std::size_t{T} * nv * 4),
                                bs = d.zeros(std::size_t{T} * nv * 4), o = d.zeros(std::size_t{T} * nv * dv * 4);
            be.gdn_gates(*d.s, hb::GdnGateArgs{ral, rb, rdt, ra, g, bs, T, nv, {}});
            be.conv1d_silu(*d.s, hb::Conv1dArgs{rqkv, rcw, rcs, conv, ch ? hb::TensorRef{} : rcsl, T, C, K, ch ? 0 : n_slots, {}});
            hb::GdnArgs ga;
            ga.form = form;
            ga.q = conv.with_stride(C * 4);
            ga.k = conv.shifted(nk * dk * 4).with_stride(C * 4);
            ga.v = conv.shifted(2 * nk * dk * 4).with_stride(C * 4);
            ga.g = g;
            ga.beta = bs;
            ga.state = rst;
            ga.state_slots = rsl;
            ga.out = o;
            ga.n_k = nk;
            ga.n_v = nv;
            ga.d_k = dk;
            ga.d_v = dv;
            ga.n_tokens = T;
            ga.n_slots = n_slots;
            ga.qk_l2norm = true;
            ga.q_scale = 1.0f / std::sqrt(float(dk));
            ga.chunk_size = 4;  // several chunks + a partial one
            be.gated_delta_rule(*d.s, ga);
            std::array<std::vector<float>, 4> r{d.get<float>(g, std::size_t{T} * nv), d.get<float>(bs, std::size_t{T} * nv),
                                                d.get<float>(conv, std::size_t{T} * C), d.get<float>(o, std::size_t{T} * nv * dv)};
            return r;
        };
        Host hc{cs0, std::vector<float>(std::size_t{n_slots} * (K - 1) * C, 9.0f), s0, std::vector<float>(n_slots * sn, 9.0f)};
        Host hv_ = hc;
        const auto c = run(*p.cpu, hc);
        const auto v = run(*p.vk, hv_);
        EXPECT_TRUE(close(v[0], c[0], k_wiring, "gdn_gates g (alpha, dt_bias, a)"));
        EXPECT_TRUE(close(v[1], c[1], k_wiring, "gdn_gates beta (beta)"));
        EXPECT_TRUE(close(v[2], c[2], k_wiring, "conv1d_silu out"));
        EXPECT_TRUE(bitwise(hv_.conv_state, hc.conv_state, "conv state written back"));
        EXPECT_TRUE(bitwise(hv_.conv_slots, hc.conv_slots, "conv slots written back"));
        EXPECT_TRUE(close(v[3], c[3], k_wiring, "gated_delta_rule out"));
        EXPECT_TRUE(close(hv_.state, hc.state, k_wiring, "gated_delta_rule state written back"));
        EXPECT_TRUE(close(hv_.slots, hc.slots, k_wiring, "gated_delta_rule slots written back"));
        // The two forms are different computations (chunked is not bitwise the recurrent form on
        // either backend): guards against a form that is silently ignored.
        (ch ? chunked_out : recurrent_out) = {c[3], v[3]};
    }
    EXPECT_FALSE(bitwise(recurrent_out[0], chunked_out[0], "recurrent vs chunked")) << "cpu forms";
    EXPECT_FALSE(bitwise(recurrent_out[1], chunked_out[1], "recurrent vs chunked")) << "vulkan forms";
    for (std::size_t s = 0; s < 2; ++s) {
        double m = 0;
        for (std::size_t i = 0; i < recurrent_out[s].size(); ++i) {
            m = std::max(m, std::abs(double(recurrent_out[s][i]) - double(chunked_out[s][i])));
        }
        std::cout << "[vk-backend] " << (s == 0 ? "cpu" : "vulkan") << " max|recurrent - chunked| = " << m << "\n";
    }
}

TEST(VulkanBackend, DeviceDataErrorsRaiseAtWaitAndSkipWriteBack) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t T = 5, nv = 2, dk = 16, dv = 16;
    const auto q = randn(std::size_t{T} * dk, 40), k = randn(std::size_t{T} * dk, 41), v = randn(std::size_t{T} * nv * dv, 42);
    std::vector<float> g(std::size_t{T} * nv, -0.5f);
    g[7] = 0.25f;  // a positive g: cpu::gated_delta_rule_chunked throws
    const std::vector<float> beta(std::size_t{T} * nv, 0.5f);
    const std::vector<float> s0 = randn(std::size_t{nv} * dk * dv, 43);
    auto args = [&](Dev& d, std::vector<float>& state, hb::TensorRef out) {
        hb::GdnArgs a;
        a.form = hb::GdnForm::Chunked;
        a.q = d.put(q);
        a.k = d.put(k);
        a.v = d.put(v);
        a.g = d.put(g);
        a.beta = d.put(beta);
        a.state = d.import_rw(std::as_writable_bytes(std::span(state)));
        a.out = out;
        a.n_k = 1;
        a.n_v = nv;
        a.d_k = dk;
        a.d_v = dv;
        a.n_tokens = T;
        a.chunk_size = 2;
        return a;
    };
    {
        Dev c(*p.cpu);
        std::vector<float> st = s0;
        const hb::GdnArgs a = args(c, st, c.zeros(std::size_t{T} * nv * dv * 4));
        EXPECT_THROW(p.cpu->gated_delta_rule(*c.s, a), halo::Error) << "cpu: synchronous";
    }
    Dev d(*p.vk);
    std::vector<float> st = s0;
    const hb::GdnArgs a = args(d, st, d.zeros(std::size_t{T} * nv * dv * 4));
    ASSERT_NO_THROW(p.vk->gated_delta_rule(*d.s, a)) << "vulkan: detected on the device";
    d.s->submit();
    expect_code([&] { d.s->wait(); }, halo::ErrorCode::Kernel, "positive g at wait");
    EXPECT_TRUE(bitwise(st, s0, "state not written back after a data error"));
    // Bad block id in KV write / attention, bad row id in GET_ROWS: also at wait.
    const std::vector<std::uint32_t> table{0, 99};
    std::vector<float> pool(std::size_t{2} * 2 * 4 * 8, 0.0f);
    const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table)));
    const hb::TensorRef rp = d.import_rw(std::as_writable_bytes(std::span(pool)));
    const hb::TensorRef kv = d.put(randn(8, 44));
    p.vk->kv_write(*d.s, hb::KvWriteArgs{rp, rt, kv, kv, 2, 1, 0, 4, 8, 2, 4, 1, {}, {}});
    d.s->submit();
    expect_code([&] { d.s->wait(); }, halo::ErrorCode::Kernel, "bad block id at wait");
    const std::vector<std::int32_t> bad{3, 10};
    const hb::TensorRef tb = d.put(randn(4 * 8, 45)), ids = d.import_ro(std::as_bytes(std::span(bad))),
                        emb = d.zeros(2 * 8 * 4);
    p.vk->get_rows(*d.s, hb::GetRowsArgs{halo::DType::F32, tb, ids, emb, 4, 8, 2, {}, {}});
    d.s->submit();
    expect_code([&] { d.s->wait(); }, halo::ErrorCode::Kernel, "bad row id at wait");
    // The stream stays usable.
    EXPECT_NO_THROW(d.sync());
}

// ADR-001 §5.3 "Failure" + §5.5 step atomicity for the state ring: a device data error
// (here: a bad KV block id, detected on the device, raised at wait()) must leave the
// sequence bit-for-bit at its pre-step state — live is not advanced, slab[live] is never
// written — and re-running the step cleanly must give the state of an uninterrupted run.
TEST(VulkanBackend, GdnRingStateIsUntouchedByAFailedStep) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    const std::uint32_t nv = 2, dk = 16, dv = 16;
    const std::uint32_t T1 = 3, T2 = 2;
    const auto q1 = randn(std::size_t{T1} * dk, 50), k1 = randn(std::size_t{T1} * dk, 51),
               v1 = randn(std::size_t{T1} * nv * dv, 52);
    const auto q2 = randn(std::size_t{T2} * dk, 53), k2 = randn(std::size_t{T2} * dk, 54),
               v2 = randn(std::size_t{T2} * nv * dv, 55);
    const std::vector<float> g1(std::size_t{T1} * nv, -0.3f), beta1(std::size_t{T1} * nv, 0.5f);
    const std::vector<float> g2(std::size_t{T2} * nv, -0.7f), beta2(std::size_t{T2} * nv, 0.4f);

    const halo::state::GdnShape shape{1, nv, dk, dv, 4, 8};
    halo::state::GdnState ga(shape, 2), gb(shape, 2);  // P = 3
    ga.attach(*p.vk);
    gb.attach(*p.vk);

    // Imports must outlive their buffers: these live for the whole test.
    const std::vector<std::uint32_t> bad_table{0, 99};
    std::vector<float> bad_pool(std::size_t{2} * 2 * 4 * 8, 0.0f);

    const auto ring_step = [&](halo::state::GdnState& st, Dev& d, const std::vector<float>& q,
                               const std::vector<float>& k, const std::vector<float>& v, const std::vector<float>& g,
                               const std::vector<float>& beta, std::uint32_t T, bool fail) {
        st.begin_step(T, 1);
        hb::GdnArgs a;
        a.q = d.put(q);
        a.k = d.put(k);
        a.v = d.put(v);
        a.g = d.put(g);
        a.beta = d.put(beta);
        a.state = st.recurrent_ref(0);
        a.out = d.zeros(std::size_t{T} * nv * dv * 4);
        a.n_k = 1;
        a.n_v = nv;
        a.d_k = dk;
        a.d_v = dv;
        a.n_tokens = T;
        a.n_slots = 1;
        a.ring = hb::StateRing{static_cast<std::uint32_t>(st.ring_size()), st.live()};
        p.vk->gated_delta_rule(*d.s, a);
        if (fail) {
            // A device-detected data error in the same step: bad block id in a KV write.
            const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(bad_table)));
            const hb::TensorRef rp = d.import_rw(std::as_writable_bytes(std::span(bad_pool)));
            const hb::TensorRef kv = d.put(randn(8, 44));
            p.vk->kv_write(*d.s, hb::KvWriteArgs{rp, rt, kv, kv, 2, 1, 0, 4, 8, 2, 4, 1, {}, {}});
        }
    };

    Dev da(*p.vk), db(*p.vk);
    // Step 1 (clean) on both.
    ring_step(ga, da, q1, k1, v1, g1, beta1, T1, false);
    ring_step(gb, db, q1, k1, v1, g1, beta1, T1, false);
    da.sync();
    db.sync();
    ga.mark_slots_written(T1, 1);
    gb.mark_slots_written(T1, 1);
    ga.drop_slots();
    gb.drop_slots();
    ASSERT_EQ(ga.live(), 1u);
    // Step 2 on A fails at wait() (bad block id): nothing is committed.
    ga.pull();
    const std::vector<float> pre_step(ga.slab().begin(), ga.slab().end());
    ring_step(ga, da, q2, k2, v2, g2, beta2, T2, true);
    da.s->submit();
    expect_code([&] { da.s->wait(); }, halo::ErrorCode::Kernel, "bad block id at wait");
    EXPECT_EQ(ga.live(), 1u) << "a failed step must not advance live";
    ga.pull();
    const std::size_t sn = shape.recurrent_floats();
    EXPECT_TRUE(bitwise(ga.slab().subspan(std::size_t{ga.live()} * sn, sn),
                        std::span<const float>(pre_step).subspan(std::size_t{ga.live()} * sn, sn),
                        "slab[live] after the failed step"));
    // Retry the same step cleanly; B runs it uninterrupted. Final live states must match
    // bit for bit (the failed attempt's writes went to slots the retry overwrites).
    ring_step(ga, da, q2, k2, v2, g2, beta2, T2, false);
    ring_step(gb, db, q2, k2, v2, g2, beta2, T2, false);
    da.sync();
    db.sync();
    ga.mark_slots_written(T2, 1);
    gb.mark_slots_written(T2, 1);
    ga.drop_slots();
    gb.drop_slots();
    ASSERT_EQ(ga.live(), gb.live());
    ga.pull();
    gb.pull();
    EXPECT_TRUE(bitwise(ga.slab().subspan(std::size_t{ga.live()} * sn, sn),
                        gb.slab().subspan(std::size_t{gb.live()} * sn, sn),
                        "live state: failed-then-retried == uninterrupted"));
}

// ADR-001 §5.2: a device-resident KvPool keeps prefix sharing + copy-on-write correct:
// reserve() copying a shared block runs a synchronous device-side copy, so the shared
// block's content is never modified and the sequence's new block holds the same bytes.
TEST(VulkanBackend, KvPoolDeviceResidentCopyOnWrite) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    namespace kvc = halo::kv_cache;
    const std::size_t layers = 2, kvd = 8, bt = 4;  // block_floats = 2 * 2 * 4 * 8 = 128
    kvc::KvPool pool({layers, kvd, bt}, 4);
    kvc::SequenceKv a(pool), b(pool);
    // Six rows of A on the host (pool still host-resident): blocks 0 (rows 0..3) and 1
    // (rows 4..5). K row i of layer l: all i + l; V: -(i + l).
    a.reserve(6);
    for (std::size_t l = 0; l < layers; ++l)
        for (std::size_t i = 0; i < 6; ++i) {
            const std::vector<float> k(kvd, static_cast<float>(i + l)), v(kvd, -static_cast<float>(i + l));
            a.write(l, i, k, v);
        }
    a.commit(6);
    b.share_prefix(a, 5);  // b references blocks 0 and 1 (row 4 sits in block 1)
    ASSERT_EQ(pool.refcount(a.blocks()[1]), 2u);
    pool.attach(*p.vk);  // device-resident from here; the content carries over
    // B appends row 5: block 1 is shared -> reserve() COW-copies it on the device.
    b.reserve(1);
    b.commit(1);
    ASSERT_EQ(pool.refcount(a.blocks()[1]), 1u) << "the COW dropped the sharing";
    // Write B's row 5 through the backend (into the copied block).
    const auto k5 = randn(kvd, 60), v5 = randn(kvd, 61);
    {
        Dev d(*p.vk);
        const hb::TensorRef rt = d.import_ro(std::as_bytes(b.blocks()));
        const hb::TensorRef rk = d.put(k5), rv = d.put(v5);
        p.vk->kv_write(*d.s, hb::KvWriteArgs{pool.storage_ref(), rt, rk, rv, 4, 2, 0, 4, 8, 2, 5, 1, {}, {}});
        d.sync();
    }
    const std::vector<float> img = pool.read_all();
    // Block layout: block[layer][K|V][token][kv_dim], block_floats = 128, layer slab = 64.
    const std::size_t bf = 128;
    const std::size_t a1 = std::size_t{a.blocks()[1]} * bf, b1 = std::size_t{b.blocks()[1]} * bf;
    // In a layer slab (64 floats): K tokens first (token t at t*kv_dim), then V tokens.
    // A's block 1, layer 0: K tokens 0..1 = rows 4..5 (4, 5), V tokens 0..1 = (-4, -5) — the
    // shared block was not modified by B's COW + write.
    std::vector<float> awant(64, 0.0f);  // tokens 2..3 stay zero (fresh pool)
    std::fill_n(awant.data() + 0 * kvd, kvd, 4.0f);
    std::fill_n(awant.data() + 1 * kvd, kvd, 5.0f);
    std::fill_n(awant.data() + 32 + 0 * kvd, kvd, -4.0f);
    std::fill_n(awant.data() + 32 + 1 * kvd, kvd, -5.0f);
    EXPECT_TRUE(bitwise(std::span<const float>(img).subspan(a1, 64), awant, "A's shared block (layer 0)"));
    // B's copied block, layer 0: row 4 from the copy, row 5 is B's kv_write row.
    std::vector<float> bwant(64, 0.0f);
    std::fill_n(bwant.data() + 0 * kvd, kvd, 4.0f);
    std::copy(k5.begin(), k5.end(), bwant.data() + 1 * kvd);
    std::fill_n(bwant.data() + 32 + 0 * kvd, kvd, -4.0f);
    std::copy(v5.begin(), v5.end(), bwant.data() + 32 + 1 * kvd);
    EXPECT_TRUE(bitwise(std::span<const float>(img).subspan(b1, 64), bwant, "B's copied block (layer 0)"));
    // Layer 1 (not written this step) was copied whole.
    EXPECT_TRUE(bitwise(std::span<const float>(img).subspan(a1 + 64, 64),
                        std::span<const float>(img).subspan(b1 + 64, 64), "layer 1 copied whole"));
}

// Segmented KV pool on the device: a Placement::PerLayer pool (one device buffer per attention layer,
// addressed with the layer's own buffer and (n_layers = 1, layer = 0)) behaves like the contiguous
// pool through prefix sharing, the device-side copy-on-write (one copy per segment) and kv_write.
// Also pins the limit the engine sizes pools against.
TEST(VulkanBackend, PerLayerKvPoolMatchesTheContiguousPoolOnTheDevice) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    namespace kvc = halo::kv_cache;
    const hb::Limits lim = p.vk->limits();
    EXPECT_GT(lim.max_pool_buffer_bytes, 0u) << "the Vulkan backend must report its per-buffer pool cap";
    EXPECT_LE(lim.max_pool_buffer_bytes, lim.max_import_bytes == 0 ? lim.max_pool_buffer_bytes : lim.max_import_bytes);
    const std::size_t layers = 3, kvd = 8, bt = 4, n_blocks = 6;
    const auto build = [&](kvc::Placement placement) {
        kvc::KvPool pool({layers, kvd, bt}, n_blocks, placement);
        kvc::SequenceKv a(pool), b(pool);
        a.reserve(6);  // host writes before attach carry over to the device buffers
        for (std::size_t l = 0; l < layers; ++l)
            for (std::size_t i = 0; i < 6; ++i) {
                const std::vector<float> k(kvd, static_cast<float>(i + l)), v(kvd, -static_cast<float>(i + l));
                a.write(l, i, k, v);
            }
        a.commit(6);
        b.share_prefix(a, 5);  // b shares blocks 0 and 1 (row 4 sits in block 1)
        pool.attach(*p.vk);
        b.reserve(1);          // the shared block 1 is copied on the device, in every segment
        b.commit(1);
        EXPECT_EQ(pool.refcount(a.blocks()[1]), 1u) << "the COW dropped the sharing";
        // kv_write through each layer's own image: B's row 5, then four more rows of A.
        a.reserve(4);
        for (std::size_t l = 0; l < layers; ++l) {
            const kvc::KvPool::LayerImage img = pool.layer_image(l);
            const auto kb = randn(kvd, static_cast<std::uint32_t>(70 + l)), vb = randn(kvd, static_cast<std::uint32_t>(80 + l));
            const auto ka = randn(4 * kvd, static_cast<std::uint32_t>(90 + l)), va = randn(4 * kvd, static_cast<std::uint32_t>(100 + l));
            Dev d(*p.vk);
            const hb::TensorRef rtb = d.import_ro(std::as_bytes(b.blocks())), rta = d.import_ro(std::as_bytes(a.blocks()));
            hb::KvWriteArgs wb{};
            wb.kv_pool = img.ref;
            wb.block_table = rtb;
            wb.k = d.put(kb);
            wb.v = d.put(vb);
            wb.n_pool_blocks = n_blocks;
            wb.n_layers = img.n_layers;
            wb.layer = img.layer;
            wb.block_tokens = bt;
            wb.kv_dim = kvd;
            wb.n_block_table = static_cast<std::uint32_t>(b.blocks().size());
            wb.start = 5;
            wb.n_tokens = 1;
            p.vk->kv_write(*d.s, wb);
            hb::KvWriteArgs wa = wb;
            wa.block_table = rta;
            wa.k = d.put(ka);
            wa.v = d.put(va);
            wa.n_block_table = static_cast<std::uint32_t>(a.blocks().size());
            wa.start = 6;
            wa.n_tokens = 4;
            p.vk->kv_write(*d.s, wa);
            d.sync();
        }
        a.commit(4);
        // Vulkan ATTENTION per layer through the layer's own buffer ((n_layers, layer) = (1, 0) on a
        // per-layer pool): the production shape of a segmented pool. Two queries at the end of each sequence.
        constexpr std::uint32_t nh = 4, nkv = 2, hd = 4, T = 2;  // nkv * hd == kvd
        std::vector<std::vector<float>> att;
        const kvc::SequenceKv* seqs[2] = {&a, &b};
        for (std::size_t si = 0; si < 2; ++si) {
            const kvc::SequenceKv& s = *seqs[si];
            for (std::size_t l = 0; l < layers; ++l) {
                const kvc::KvPool::LayerImage img = pool.layer_image(l);
                Dev d(*p.vk);
                const hb::TensorRef rt = d.import_ro(std::as_bytes(s.blocks()));
                hb::AttentionArgs at{};
                at.q = d.put(randn(T * nh * hd, static_cast<std::uint32_t>(110 + si * 10 + l)));
                at.kv_pool = img.ref;
                at.block_table = rt;
                at.out = d.zeros(T * nh * hd * sizeof(float));
                at.n_pool_blocks = n_blocks;
                at.n_layers = img.n_layers;
                at.layer = img.layer;
                at.block_tokens = bt;
                at.n_block_table = static_cast<std::uint32_t>(s.blocks().size());
                at.n_head = nh;
                at.n_kv_head = nkv;
                at.head_dim = hd;
                at.n_tokens = T;
                at.q_offset = static_cast<std::uint32_t>(s.length() - T);
                at.scale = 0.5f;
                p.vk->attention(*d.s, at);
                d.sync();
                att.push_back(d.get<float>(at.out, T * nh * hd));
            }
        }
        return std::tuple{pool.read_all(),
                          std::pair{std::vector<kvc::BlockId>(a.blocks().begin(), a.blocks().end()),
                                    std::vector<kvc::BlockId>(b.blocks().begin(), b.blocks().end())},
                          att};
    };
    const auto single = build(kvc::Placement::Single);
    const auto per = build(kvc::Placement::PerLayer);
    EXPECT_EQ(std::get<1>(per), std::get<1>(single)) << "same allocation order, same block tables";
    EXPECT_TRUE(bitwise(std::get<0>(per), std::get<0>(single), "the logical pool image, per-layer vs contiguous"));
    ASSERT_EQ(std::get<2>(per).size(), 2 * layers);
    for (std::size_t i = 0; i < std::get<2>(per).size(); ++i) {
        // Same shader, same bytes: attention through a layer's own buffer is bitwise the contiguous result.
        EXPECT_TRUE(bitwise(std::get<2>(per)[i], std::get<2>(single)[i], "attention per (sequence, layer)")) << "index " << i;
    }
}

// next.md step 4, slice 2 at the backend level: KvWriteArgs::start_row / replay_rows. The start row
// lives in a step import, so a replayed recording writes at whatever row the caller stored there and
// refreshed since: each replay over rewritten K/V and a refreshed start word leaves the pool bit for
// bit as the CPU backend's push-constant writes at the same rows, and a replayed start past the replay
// range fails at that replay's wait() (the op's status word).
TEST(VulkanBackend, KvWriteReplayFormWritesAtTheRefreshedStartRow) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    constexpr std::uint32_t T = 2, bt = 4, layers = 2, layer = 1, blocks = 6, kvd = 8, cap = 16, n_table = 4;
    const std::vector<std::uint32_t> table{4, 1, 5, 2};  // fragmented; rows 0..15
    const std::size_t pool_floats = std::size_t{blocks} * layers * 2 * bt * kvd;
    const std::vector<float> pool0 = randn(pool_floats, 140);
    const auto kv_of = [&](std::uint32_t seed) { return std::pair{randn(std::size_t{T} * kvd, seed), randn(std::size_t{T} * kvd, seed + 50)}; };
    // The CPU backend's push-constant writes (start, K/V seed), in order, over pool0.
    const auto cpu_ref = [&](const std::vector<std::pair<std::uint32_t, std::uint32_t>>& writes) {
        Dev c(*p.cpu);
        const hb::TensorRef rp = c.put(pool0), rt = c.import_ro(std::as_bytes(std::span(table)));
        for (const auto& [start, seed] : writes) {
            const auto [k, v] = kv_of(seed);
            p.cpu->kv_write(*c.s, hb::KvWriteArgs{rp, rt, c.put(k), c.put(v), blocks, layers, layer, bt, kvd, n_table, start, T, {}, {}});
        }
        return c.get<float>(rp, pool_floats);
    };
    const auto replay_args = [&](hb::TensorRef rp, hb::TensorRef rt, hb::TensorRef rk, hb::TensorRef rv, hb::TensorRef rs) {
        hb::KvWriteArgs a{rp, rt, rk, rv, blocks, layers, layer, bt, kvd, n_table, 0, T, {}, {}};
        a.start_row = rs;
        a.replay_rows = cap;
        return a;
    };

    // The CPU backend's replay form writes at the word's row.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> writes{{5, 141}};
    {
        Dev c(*p.cpu);
        const std::vector<std::int32_t> word{5};
        const auto [k, v] = kv_of(141);
        const hb::TensorRef rp = c.put(pool0);
        p.cpu->kv_write(*c.s, replay_args(rp, c.import_ro(std::as_bytes(std::span(table))), c.put(k), c.put(v),
                                          c.import_step(std::as_bytes(std::span(word)))));
        EXPECT_TRUE(bitwise(c.get<float>(rp, pool_floats), cpu_ref(writes), "CPU replay-form kv_write at start word 5"));
    }

    // Vulkan: one recording, replayed at refreshed start words over rewritten K/V.
    hb::Backend& be = *p.vk;
    Dev d(be);
    std::vector<std::int32_t> word{5};
    const auto [k0, v0] = kv_of(141);
    const hb::TensorRef rp = d.put(pool0), rk = d.put(k0), rv = d.put(v0);
    const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table)));
    const hb::TensorRef rs = d.import_step(std::as_bytes(std::span(word)));
    d.sync();
    std::vector<float> got(pool_floats, -1.0f);
    be.kv_write(*d.s, replay_args(rp, rt, rk, rv, rs));
    be.download(*d.s, rp, std::as_writable_bytes(std::span(got)));
    d.sync();
    ASSERT_TRUE(bitwise(got, cpu_ref(writes), "Vulkan replay-form kv_write recorded at start word 5"));
    ASSERT_TRUE(d.s->replayable()) << "kv_write + download over filled buffers, completed through wait()";
    for (const auto& [start, seed] : {std::pair<std::uint32_t, std::uint32_t>{0, 142}, {14, 143}, {9, 144}}) {
        {
            Dev w(be);  // another stream: d's recording stays the last one
            const auto [k, v] = kv_of(seed);
            be.upload(*w.s, rk, std::as_bytes(std::span(k)));
            be.upload(*w.s, rv, std::as_bytes(std::span(v)));
            w.sync();
        }
        word[0] = static_cast<std::int32_t>(start);
        be.refresh_step_input(*rs.buffer);  // the kept recording reads the word on the device: not pinned
        writes.emplace_back(start, seed);
        std::ranges::fill(got, -1.0f);
        d.s->replay();
        d.s->wait();
        EXPECT_TRUE(bitwise(got, cpu_ref(writes), std::format("replay at refreshed start word {}: the pool must equal "
                                                              "push-constant writes at the same rows", start)));
        EXPECT_TRUE(d.s->replayable()) << "a clean replay keeps the recording replayable (start " << start << ")";
    }
    word[0] = cap - T + 1;  // row 16 is past the replay range
    be.refresh_step_input(*rs.buffer);
    d.s->replay();
    expect_code([&] { d.s->wait(); }, halo::ErrorCode::Kernel,
                "replay at a start word past the replay range: the KV_WRITE status word must flag it");
}

// The replay form's argument rules, alike on the CPU and Vulkan backends.
TEST(VulkanBackend, KvWriteReplayFormValidation) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    constexpr std::uint32_t T = 2, bt = 4, blocks = 4, kvd = 8, cap = 16, n_table = 4;
    const std::vector<std::uint32_t> table{3, 1, 0, 2};
    const std::vector<float> kv = randn(std::size_t{T} * kvd, 150);
    for (hb::Backend* be : {p.cpu.get(), p.vk.get()}) {
        const std::string who(hb::to_string(be->kind()));
        Dev d(*be);
        const hb::TensorRef rp = d.zeros(std::size_t{blocks} * 2 * bt * kvd * 4);
        const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table)));
        const hb::TensorRef rk = d.put(kv);
        std::vector<std::int32_t> word{14};
        const hb::TensorRef rs = d.import_step(std::as_bytes(std::span(word)));
        d.sync();
        const auto args = [&] {
            hb::KvWriteArgs a{rp, rt, rk, rk, blocks, 1, 0, bt, kvd, n_table, 0, T, {}, {}};
            a.start_row = rs;
            a.replay_rows = cap;
            return a;
        };
        be->kv_write(*d.s, args());  // start 14 + 2 tokens = the range's end: fine
        d.sync();
        {
            // Only the written rows' table entries must name pool blocks (as for the push form): a tail
            // not reserved yet (a sentinel) is fine while the word points before it.
            const std::vector<std::uint32_t> tail{3, 1, 0xFFFFFFFFu, 0xFFFFFFFFu};
            const std::vector<std::int32_t> w2{2};
            hb::KvWriteArgs a = args();
            a.block_table = d.import_ro(std::as_bytes(std::span(tail)));
            a.start_row = d.import_ro(std::as_bytes(std::span(w2)));
            be->kv_write(*d.s, a);
            EXPECT_NO_THROW(d.sync()) << who << ": rows 2..3 sit in block 3; the unreserved tail is never read";
        }
        const auto refused = [&](hb::KvWriteArgs a, halo::ErrorCode code, const std::string& what) {
            expect_code([&] { be->kv_write(*d.s, a); }, code, std::format("{}: {}", who, what));
            d.s->abort();
        };
        hb::KvWriteArgs a = args();
        a.replay_rows = 0;
        refused(a, halo::ErrorCode::Kernel, "start_row without replay_rows");
        a = args();
        a.start_row = {};
        refused(a, halo::ErrorCode::Kernel, "replay_rows without start_row");
        a = args();
        a.start = 3;
        refused(a, halo::ErrorCode::Kernel, "a push start beside start_row");
        a = args();
        a.replay_rows = cap + 1;
        refused(a, halo::ErrorCode::Kernel, "replay_rows past the block table's 16 rows");
        for (const std::int32_t bad : {-1, 15, 1 << 30}) {
            word[0] = bad;
            be->refresh_step_input(*rs.buffer);
            refused(args(), halo::ErrorCode::Kernel, std::format("start word {} outside [0, {} - {}]", bad, cap, T));
        }
    }
    // Vulkan checks the word on the host: a device-only word is refused.
    Dev d(*p.vk);
    const std::vector<std::int32_t> w{0};
    const hb::TensorRef dev_word = d.put(w), rp = d.zeros(std::size_t{blocks} * 2 * bt * kvd * 4), rk = d.put(kv);
    const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table)));
    hb::KvWriteArgs a{rp, rt, rk, rk, blocks, 1, 0, bt, kvd, n_table, 0, T, {}, {}};
    a.start_row = dev_word;
    a.replay_rows = cap;
    expect_code([&] { p.vk->kv_write(*d.s, a); }, halo::ErrorCode::Unsupported, "Vulkan: device-resident start word");
}

// The replay form through the adapter for the fp16 and Q8 pools (their own kv_write shader): one
// recording replayed at a refreshed start word leaves the pool bit for bit as push-constant writes
// at the same rows on the same backend.
TEST(VulkanBackend, KvWriteReplayFormCoversTheQuantizedPools) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    constexpr std::uint32_t T = 2, bt = 4, blocks = 4, kvd = 64, cap = 16, n_table = 4;
    const std::vector<std::uint32_t> table{2, 0, 3, 1};
    const std::size_t pool_bytes = std::size_t{blocks} * 2 * bt * kvd * 4;  // the fp32 size bounds fp16 / Q8
    for (const hb::KvType type : {hb::KvType::F16, hb::KvType::Q8}) {
        const std::string who(hb::to_string(type));
        const auto [k1, v1] = std::pair{randn(std::size_t{T} * kvd, 160), randn(std::size_t{T} * kvd, 161)};
        const auto [k2, v2] = std::pair{randn(std::size_t{T} * kvd, 162), randn(std::size_t{T} * kvd, 163)};
        // Push-constant writes at rows 5 then 11 (k1/v1, then k2/v2).
        std::vector<std::byte> want(pool_bytes);
        {
            Dev c(*be);
            const hb::TensorRef rp = c.zeros(pool_bytes), rt = c.import_ro(std::as_bytes(std::span(table)));
            for (const auto& [start, k, v] : {std::tuple{5u, &k1, &v1}, std::tuple{11u, &k2, &v2}}) {
                hb::KvWriteArgs a{rp, rt, c.put(*k), c.put(*v), blocks, 1, 0, bt, kvd, n_table, start, T, {}, {}};
                a.kv_type = type;
                be->kv_write(*c.s, a);
            }
            want = c.get<std::byte>(rp, pool_bytes);
        }
        Dev d(*be);
        std::vector<std::int32_t> word{5};
        const hb::TensorRef rp = d.zeros(pool_bytes), rk = d.put(k1), rv = d.put(v1);
        const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table)));
        const hb::TensorRef rs = d.import_step(std::as_bytes(std::span(word)));
        be->copy(*d.s, hb::CopyArgs{rp, d.zeros(4), 4, {}});  // the setup recording: rp's zero-fill runs here
        d.sync();
        hb::KvWriteArgs a{rp, rt, rk, rv, blocks, 1, 0, bt, kvd, n_table, 0, T, {}, {}};
        a.kv_type = type;
        a.start_row = rs;
        a.replay_rows = cap;
        std::vector<std::byte> got(pool_bytes);
        be->kv_write(*d.s, a);
        be->download(*d.s, rp, std::as_writable_bytes(std::span(got)));
        d.sync();
        ASSERT_TRUE(d.s->replayable()) << who;
        {
            Dev w(*be);
            be->upload(*w.s, rk, std::as_bytes(std::span(k2)));
            be->upload(*w.s, rv, std::as_bytes(std::span(v2)));
            w.sync();
        }
        word[0] = 11;
        be->refresh_step_input(*rs.buffer);
        d.s->replay();
        d.s->wait();
        EXPECT_TRUE(got == want) << who << ": replay-form writes at words 5 then 11 must equal push writes at rows 5 then 11";
    }
}

// next.md step 4, slice 2 at the backend level: AttentionArgs::q_offset_word / replay_rows. The history
// length lives in a step import, so a replayed recording attends however many rows the caller stored
// there and refreshed since: each replay over a rewritten q and a refreshed length word gives out bit for
// bit as push-constant attention at the same q_offset on the same backend (and close to the CPU backend),
// and a replayed length past the replay range fails at that replay's wait() (the op's status word).
TEST(VulkanBackend, AttentionReplayFormAttendsTheRefreshedLength) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    constexpr std::uint32_t T = 2, nh = 4, nkv = 2, hd = 64, bt = 4, layers = 2, layer = 1, blocks = 6, cap = 16;
    constexpr std::uint32_t kvd = nkv * hd, n_table = 4;
    const std::vector<std::uint32_t> table{4, 1, 5, 2};  // fragmented; rows 0..15
    const std::size_t pool_floats = std::size_t{blocks} * layers * 2 * bt * kvd, out_floats = std::size_t{T} * nh * hd;
    const std::vector<float> pool0 = randn(pool_floats, 170);
    const auto args = [&](hb::TensorRef rq, hb::TensorRef rp, hb::TensorRef rt, hb::TensorRef out) {
        hb::AttentionArgs at;
        at.q = rq;
        at.kv_pool = rp;
        at.block_table = rt;
        at.out = out;
        at.n_pool_blocks = blocks;
        at.n_layers = layers;
        at.layer = layer;
        at.block_tokens = bt;
        at.n_block_table = n_table;
        at.n_head = nh;
        at.n_kv_head = nkv;
        at.head_dim = hd;
        at.n_tokens = T;
        at.scale = 0.125f;
        return at;
    };
    // Push-constant attention at q_offset over q = randn(seed), on either backend.
    const auto push_ref = [&](hb::Backend& be, std::uint32_t q_offset, std::uint32_t seed) {
        Dev c(be);
        const hb::TensorRef out = c.zeros(out_floats * 4);
        hb::AttentionArgs at = args(c.put(randn(out_floats, seed)), c.put(pool0), c.import_ro(std::as_bytes(std::span(table))), out);
        at.q_offset = q_offset;
        be.attention(*c.s, at);
        return c.get<float>(out, out_floats);
    };
    const auto replay_args = [&](hb::TensorRef rq, hb::TensorRef rp, hb::TensorRef rt, hb::TensorRef out, hb::TensorRef w) {
        hb::AttentionArgs at = args(rq, rp, rt, out);
        at.q_offset_word = w;
        at.replay_rows = cap;
        return at;
    };

    // The CPU backend's replay form attends the word's length.
    {
        Dev c(*p.cpu);
        const std::vector<std::int32_t> word{5};
        const hb::TensorRef out = c.zeros(out_floats * 4);
        p.cpu->attention(*c.s, replay_args(c.put(randn(out_floats, 171)), c.put(pool0), c.import_ro(std::as_bytes(std::span(table))),
                                           out, c.import_step(std::as_bytes(std::span(word)))));
        EXPECT_TRUE(bitwise(c.get<float>(out, out_floats), push_ref(*p.cpu, 5, 171), "CPU replay-form attention at length word 5"));
    }

    // Vulkan: one recording, replayed at refreshed length words over a rewritten q.
    hb::Backend& be = *p.vk;
    Dev d(be);
    std::vector<std::int32_t> word{5};
    // out filled in the setup recording: a fresh buffer's zero-fill inside the recording would make it non-replayable.
    const hb::TensorRef rq = d.put(randn(out_floats, 171)), rp = d.put(pool0), out = d.put(std::vector<float>(out_floats, 0.0f));
    const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table)));
    const hb::TensorRef rw = d.import_step(std::as_bytes(std::span(word)));
    d.sync();
    std::vector<float> got(out_floats, -1.0f);
    be.attention(*d.s, replay_args(rq, rp, rt, out, rw));
    be.download(*d.s, out, std::as_writable_bytes(std::span(got)));
    d.sync();
    ASSERT_TRUE(bitwise(got, push_ref(be, 5, 171), "Vulkan replay-form attention recorded at length word 5"));
    EXPECT_TRUE(close(got, push_ref(*p.cpu, 5, 171), k_wiring, "Vulkan replay-form attention at 5 vs CPU"));
    ASSERT_TRUE(d.s->replayable()) << "attention + download over filled buffers, completed through wait()";
    // Shorter, zero history, the range's end, across a block boundary.
    for (const auto& [len, seed] : {std::pair<std::uint32_t, std::uint32_t>{0, 172}, {14, 173}, {9, 174}, {3, 175}}) {
        {
            Dev w(be);  // another stream: d's recording stays the last one
            const std::vector<float> qn = randn(out_floats, seed);
            be.upload(*w.s, rq, std::as_bytes(std::span(qn)));
            w.sync();
        }
        word[0] = static_cast<std::int32_t>(len);
        be.refresh_step_input(*rw.buffer);  // the kept recording reads the word on the device: not pinned
        std::ranges::fill(got, -1.0f);
        d.s->replay();
        d.s->wait();
        EXPECT_TRUE(bitwise(got, push_ref(be, len, seed),
                            std::format("replay at refreshed length word {}: out must equal push-constant attention at "
                                        "q_offset {}", len, len)));
        EXPECT_TRUE(close(got, push_ref(*p.cpu, len, seed), k_wiring, std::format("replay at length {} vs CPU", len)));
        EXPECT_TRUE(d.s->replayable()) << "a clean replay keeps the recording replayable (length " << len << ")";
    }
    word[0] = cap - T + 1;  // attends row 16, past the replay range
    be.refresh_step_input(*rw.buffer);
    std::ranges::fill(got, -1.0f);
    d.s->replay();
    expect_code([&] { d.s->wait(); }, halo::ErrorCode::Kernel,
                "replay at a length word past the replay range: the ATTENTION status word must flag it");
}

// The replay form through the adapter for the fp16 and Q8 pools (their own attention shaders): one
// recording replayed at a refreshed length word gives out bit for bit as push-constant attention at the
// same q_offset on the same backend.
TEST(VulkanBackend, AttentionReplayFormCoversTheQuantizedPools) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    auto be = hb::make_vulkan_backend(ctx);
    constexpr std::uint32_t T = 2, nh = 4, nkv = 2, hd = 64, bt = 4, blocks = 4, cap = 16, n_table = 4;
    constexpr std::uint32_t kvd = nkv * hd;
    const std::vector<std::uint32_t> table{2, 0, 3, 1};
    const std::size_t pool_bytes = std::size_t{blocks} * 2 * bt * kvd * 4;  // the fp32 size bounds fp16 / Q8
    const std::size_t out_floats = std::size_t{T} * nh * hd;
    const std::vector<float> kall = randn(std::size_t{cap} * kvd, 180), vall = randn(std::size_t{cap} * kvd, 181);
    const std::vector<float> q1 = randn(out_floats, 182), q2 = randn(out_floats, 183);
    for (const hb::KvType type : {hb::KvType::F16, hb::KvType::Q8}) {
        const std::string who(hb::to_string(type));
        // Fills all 16 rows of a fresh pool in this format (push-constant kv_write).
        const auto filled_pool = [&](Dev& c, hb::TensorRef rt) {
            const hb::TensorRef rp = c.zeros(pool_bytes);
            hb::KvWriteArgs w{rp, rt, c.put(kall), c.put(vall), blocks, 1, 0, bt, kvd, n_table, 0, cap, {}, {}};
            w.kv_type = type;
            be->kv_write(*c.s, w);
            return rp;
        };
        const auto args = [&](hb::TensorRef rq, hb::TensorRef rp, hb::TensorRef rt, hb::TensorRef out) {
            hb::AttentionArgs at;
            at.q = rq;
            at.kv_pool = rp;
            at.block_table = rt;
            at.out = out;
            at.n_pool_blocks = blocks;
            at.block_tokens = bt;
            at.n_block_table = n_table;
            at.n_head = nh;
            at.n_kv_head = nkv;
            at.head_dim = hd;
            at.n_tokens = T;
            at.scale = 0.125f;
            at.kv_type = type;
            return at;
        };
        // Push-constant attention at q_offset 11 over q2.
        std::vector<float> want;
        {
            Dev c(*be);
            const hb::TensorRef rt = c.import_ro(std::as_bytes(std::span(table)));
            const hb::TensorRef rp = filled_pool(c, rt), out = c.zeros(out_floats * 4);
            hb::AttentionArgs at = args(c.put(q2), rp, rt, out);
            at.q_offset = 11;
            be->attention(*c.s, at);
            want = c.get<float>(out, out_floats);
        }
        Dev d(*be);
        std::vector<std::int32_t> word{5};
        const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table)));
        const hb::TensorRef rp = filled_pool(d, rt), rq = d.put(q1), out = d.put(std::vector<float>(out_floats, 0.0f));
        const hb::TensorRef rw = d.import_step(std::as_bytes(std::span(word)));
        d.sync();  // the setup recording: the fill and q upload run here
        hb::AttentionArgs at = args(rq, rp, rt, out);
        at.q_offset_word = rw;
        at.replay_rows = cap;
        std::vector<float> got(out_floats, -1.0f);
        be->attention(*d.s, at);
        be->download(*d.s, out, std::as_writable_bytes(std::span(got)));
        d.sync();
        ASSERT_TRUE(d.s->replayable()) << who;
        {
            Dev w(*be);
            be->upload(*w.s, rq, std::as_bytes(std::span(q2)));
            w.sync();
        }
        word[0] = 11;
        be->refresh_step_input(*rw.buffer);
        std::ranges::fill(got, -1.0f);
        d.s->replay();
        d.s->wait();
        EXPECT_TRUE(bitwise(got, want, std::format("{}: replay at length word 11 must equal push-constant attention at "
                                                   "q_offset 11", who)));
    }
}

// The replay form's argument rules, alike on the CPU and Vulkan backends.
TEST(VulkanBackend, AttentionReplayFormValidation) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    constexpr std::uint32_t T = 2, nh = 2, nkv = 1, hd = 64, bt = 4, blocks = 4, cap = 16, n_table = 4;
    constexpr std::uint32_t kvd = nkv * hd;
    const std::vector<std::uint32_t> table{3, 1, 0, 2};
    const std::size_t out_floats = std::size_t{T} * nh * hd;
    const std::vector<float> q = randn(out_floats, 190);
    const std::vector<std::int32_t> parents{-1, 0};
    for (hb::Backend* be : {p.cpu.get(), p.vk.get()}) {
        const std::string who(hb::to_string(be->kind()));
        Dev d(*be);
        const hb::TensorRef rp = d.put(randn(std::size_t{blocks} * 2 * bt * kvd, 191)), rq = d.put(q);
        const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table)));
        const hb::TensorRef out = d.zeros(out_floats * 4), rpar = d.import_ro(std::as_bytes(std::span(parents)));
        std::vector<std::int32_t> word{14};
        const hb::TensorRef rw = d.import_step(std::as_bytes(std::span(word)));
        d.sync();
        const auto args = [&] {
            hb::AttentionArgs at;
            at.q = rq;
            at.kv_pool = rp;
            at.block_table = rt;
            at.out = out;
            at.n_pool_blocks = blocks;
            at.block_tokens = bt;
            at.n_block_table = n_table;
            at.n_head = nh;
            at.n_kv_head = nkv;
            at.head_dim = hd;
            at.n_tokens = T;
            at.scale = 0.125f;
            at.q_offset_word = rw;
            at.replay_rows = cap;
            return at;
        };
        be->attention(*d.s, args());  // length 14 + 2 tokens = the range's end: fine
        EXPECT_NO_THROW(d.sync()) << who << ": length 14 + 2 tokens ends exactly at replay_rows";
        {
            // Only the attended rows' table entries must name pool blocks: a tail not reserved yet (a
            // sentinel) is fine while the word stops before it.
            const std::vector<std::uint32_t> tail{3, 1, 0xFFFFFFFFu, 0xFFFFFFFFu};
            const std::vector<std::int32_t> w2{2};
            hb::AttentionArgs a = args();
            a.block_table = d.import_ro(std::as_bytes(std::span(tail)));
            a.q_offset_word = d.import_ro(std::as_bytes(std::span(w2)));
            be->attention(*d.s, a);
            EXPECT_NO_THROW(d.sync()) << who << ": rows 0..3 sit in blocks 3, 1; the unreserved tail is never read";
        }
        const auto refused = [&](hb::AttentionArgs a, halo::ErrorCode code, const std::string& what) {
            expect_code([&] { be->attention(*d.s, a); }, code, std::format("{}: {}", who, what));
            d.s->abort();
        };
        hb::AttentionArgs a = args();
        a.replay_rows = 0;
        refused(a, halo::ErrorCode::Kernel, "q_offset_word without replay_rows");
        a = args();
        a.q_offset_word = {};
        refused(a, halo::ErrorCode::Kernel, "replay_rows without q_offset_word");
        a = args();
        a.q_offset = 3;
        refused(a, halo::ErrorCode::Kernel, "a push q_offset beside q_offset_word");
        a = args();
        a.replay_rows = cap + 1;
        refused(a, halo::ErrorCode::Kernel, "replay_rows past the block table's 16 rows");
        a = args();
        a.tree_parent = rpar;
        refused(a, halo::ErrorCode::Unsupported, "tree attention with q_offset_word");
        for (const std::int32_t bad : {-1, 15, 1 << 30}) {
            word[0] = bad;
            be->refresh_step_input(*rw.buffer);
            refused(args(), halo::ErrorCode::Kernel, std::format("length word {} outside [0, {} - {}]", bad, cap, T));
        }
        // The range is replay_rows, not the table: with replay_rows 12 under a 16-row table, length 11 (rows
        // up to 13, all in the table) is still outside it, and so is -1 (which wraps to 1 row unchecked).
        for (const std::int32_t bad : {11, -1}) {
            word[0] = bad;
            be->refresh_step_input(*rw.buffer);
            a = args();
            a.replay_rows = 12;
            refused(a, halo::ErrorCode::Kernel, std::format("length word {} outside [0, 12 - {}] (table has 16 rows)", bad, T));
        }
    }
    {
        // The word must not overlap out: here it is out's first word (host-writable on the CPU backend; Vulkan
        // refuses any word that isn't a read-only host import, see below).
        Dev d(*p.cpu);
        const hb::TensorRef rp = d.put(randn(std::size_t{blocks} * 2 * bt * kvd, 193)), rq = d.put(q);
        const hb::TensorRef out = d.put(std::vector<float>(out_floats, 0.0f));  // word 0 = length 0
        hb::AttentionArgs a;
        a.q = rq;
        a.kv_pool = rp;
        a.block_table = d.import_ro(std::as_bytes(std::span(table)));
        a.out = out;
        a.n_pool_blocks = blocks;
        a.block_tokens = bt;
        a.n_block_table = n_table;
        a.n_head = nh;
        a.n_kv_head = nkv;
        a.head_dim = hd;
        a.n_tokens = T;
        a.q_offset_word = hb::TensorRef{out.buffer, 0, 4, 0};
        a.replay_rows = cap;
        expect_code([&] { p.cpu->attention(*d.s, a); }, halo::ErrorCode::Kernel, "CPU: q_offset_word inside out");
    }
    // Vulkan checks the word on the host: a device-only word is refused.
    Dev d(*p.vk);
    const std::vector<std::int32_t> w{0};
    const hb::TensorRef dev_word = d.put(w), rp = d.put(randn(std::size_t{blocks} * 2 * bt * kvd, 192)), rq = d.put(q);
    const hb::TensorRef rt = d.import_ro(std::as_bytes(std::span(table))), out = d.zeros(out_floats * 4);
    hb::AttentionArgs a;
    a.q = rq;
    a.kv_pool = rp;
    a.block_table = rt;
    a.out = out;
    a.n_pool_blocks = blocks;
    a.block_tokens = bt;
    a.n_block_table = n_table;
    a.n_head = nh;
    a.n_kv_head = nkv;
    a.head_dim = hd;
    a.n_tokens = T;
    a.q_offset_word = dev_word;
    a.replay_rows = cap;
    expect_code([&] { p.vk->attention(*d.s, a); }, halo::ErrorCode::Unsupported, "Vulkan: device-resident length word");
}

// next.md step 4, slice 2 at the backend level: StateRing::live_word for the recurrent GDN and the conv. The
// ring's live slot lives in a step import, so a replayed recording reads and writes the slab slots the caller
// stored there and refreshed since: each replay over rewritten inputs, a reset slab and a refreshed live word
// gives out and the whole slab bit for bit as a push-constant ring call at the same live slot on the same
// backend, and a replayed slot past the ring fails at that replay's wait() (the op's status word) and writes no
// slab slot.
namespace {
constexpr std::uint32_t kRingP = 4, kRingT = 2, kRingSlots = 2, kRingNv = 2, kRingD = 16, kRingC = 24, kRingK = 4;
std::size_t ring_slab_floats(bool gdn) {
    return std::size_t{kRingP} * (gdn ? std::size_t{kRingNv} * kRingD * kRingD : std::size_t{kRingK - 1} * kRingC);
}
std::size_t ring_out_floats(bool gdn) { return std::size_t{kRingT} * (gdn ? std::size_t{kRingNv} * kRingD : kRingC); }
// The ring op's read-only inputs for `seed`: GDN q, k, v, g (< 0), beta (in (0, 1)); conv x, weight.
std::vector<std::vector<float>> ring_inputs(bool gdn, std::uint32_t seed) {
    if (!gdn) return {randn(std::size_t{kRingT} * kRingC, seed), randn(std::size_t{kRingC} * kRingK, seed + 1)};
    std::vector<float> g = randn(std::size_t{kRingT} * kRingNv, seed + 3), beta = randn(std::size_t{kRingT} * kRingNv, seed + 4);
    for (float& e : g) e = -0.1f - std::abs(e);
    for (float& e : beta) e = 1.0f / (1.0f + std::exp(-e));
    return {randn(std::size_t{kRingT} * kRingD, seed), randn(std::size_t{kRingT} * kRingD, seed + 1),
            randn(std::size_t{kRingT} * kRingNv * kRingD, seed + 2), g, beta};
}
void ring_op(hb::Backend& be, hb::Stream& s, bool gdn, const std::vector<hb::TensorRef>& in, hb::TensorRef slab,
             hb::TensorRef out, const hb::StateRing& ring, hb::GdnForm form = hb::GdnForm::Recurrent,
             std::uint32_t kernel = kRingK) {
    if (gdn) {
        hb::GdnArgs a;
        a.form = form;
        a.q = in[0];
        a.k = in[1];
        a.v = in[2];
        a.g = in[3];
        a.beta = in[4];
        a.state = slab;
        a.out = out;
        a.n_k = 1;
        a.n_v = kRingNv;
        a.d_k = kRingD;
        a.d_v = kRingD;
        a.n_tokens = kRingT;
        a.n_slots = kRingSlots;
        a.ring = ring;
        be.gated_delta_rule(s, a);
        return;
    }
    be.conv1d_silu(s, hb::Conv1dArgs{in[0], in[1], slab, out, {}, kRingT, kRingC, kernel, kRingSlots, ring});
}
std::vector<hb::TensorRef> put_all(Dev& d, const std::vector<std::vector<float>>& vs) {
    std::vector<hb::TensorRef> r;
    r.reserve(vs.size());
    for (const auto& v : vs) r.push_back(d.put(v));
    return r;
}
}  // namespace

TEST(VulkanBackend, RingReplayFormRunsAtTheRefreshedLiveSlot) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    for (const bool gdn : {true, false}) {
        const std::string who = gdn ? "GATED_DELTANET" : "CONV1D_SHORT";
        const std::vector<float> slab0 = randn(ring_slab_floats(gdn), 200);
        const std::size_t on = ring_out_floats(gdn), sn = slab0.size();
        // A push-constant ring call at `live` over slab0 and ring_inputs(seed): {out, slab}.
        const auto push_ref = [&](hb::Backend& be, std::uint32_t live, std::uint32_t seed) {
            Dev c(be);
            const std::vector<hb::TensorRef> in = put_all(c, ring_inputs(gdn, seed));
            const hb::TensorRef slab = c.put(slab0), out = c.zeros(on * 4);
            ring_op(be, *c.s, gdn, in, slab, out, hb::StateRing{kRingP, live});
            std::vector<float> o = c.get<float>(out, on);
            return std::pair{std::move(o), c.get<float>(slab, sn)};
        };

        // The CPU backend's replay form runs at the word's slot.
        {
            Dev c(*p.cpu);
            const std::vector<std::int32_t> word{2};
            const std::vector<hb::TensorRef> in = put_all(c, ring_inputs(gdn, 210));
            const hb::TensorRef slab = c.put(slab0), out = c.zeros(on * 4);
            ring_op(*p.cpu, *c.s, gdn, in, slab, out, hb::StateRing{kRingP, 0, c.import_step(std::as_bytes(std::span(word)))});
            const auto want = push_ref(*p.cpu, 2, 210);
            EXPECT_TRUE(bitwise(c.get<float>(out, on), want.first, who + ": CPU replay-form out at live word 2"));
            EXPECT_TRUE(bitwise(c.get<float>(slab, sn), want.second, who + ": CPU replay-form slab at live word 2"));
        }

        // Vulkan: one recording, replayed at refreshed live words over rewritten inputs and a reset slab.
        hb::Backend& be = *p.vk;
        Dev d(be);
        std::vector<std::int32_t> word{1};
        const std::vector<hb::TensorRef> in = put_all(d, ring_inputs(gdn, 211));
        const hb::TensorRef slab = d.put(slab0), out = d.put(std::vector<float>(on, 0.0f));
        const hb::TensorRef rw = d.import_step(std::as_bytes(std::span(word)));
        d.sync();
        std::vector<float> got_out(on, -1.0f), got_slab(sn, -1.0f);
        ring_op(be, *d.s, gdn, in, slab, out, hb::StateRing{kRingP, 0, rw});
        be.download(*d.s, out, std::as_writable_bytes(std::span(got_out)));
        be.download(*d.s, slab, std::as_writable_bytes(std::span(got_slab)));
        d.sync();
        const auto check = [&](std::uint32_t live, std::uint32_t seed, const std::string& when) {
            const auto want = push_ref(be, live, seed);
            EXPECT_TRUE(bitwise(got_out, want.first, std::format("{} {}: out must equal a push ring call at live {}", who, when, live)));
            EXPECT_TRUE(bitwise(got_slab, want.second,
                                std::format("{} {}: every slab slot must equal a push ring call at live {}", who, when, live)));
        };
        check(1, 211, "recorded at live word 1");
        ASSERT_TRUE(d.s->replayable()) << who << ": the ring op + downloads over filled buffers, completed through wait()";
        // The wrap (final state and slots land in slab 0, 1), slot 0, then a middle slot.
        for (const auto& [live, seed] : {std::pair<std::uint32_t, std::uint32_t>{3, 212}, {0, 213}, {2, 214}}) {
            {
                Dev w(be);  // another stream: d's recording stays the last one
                const std::vector<std::vector<float>> vs = ring_inputs(gdn, seed);
                for (std::size_t i = 0; i < vs.size(); ++i) be.upload(*w.s, in[i], std::as_bytes(std::span(vs[i])));
                be.upload(*w.s, slab, std::as_bytes(std::span(slab0)));
                w.sync();
            }
            word[0] = static_cast<std::int32_t>(live);
            be.refresh_step_input(*rw.buffer);  // the kept recording reads the word on the device: not pinned
            std::ranges::fill(got_out, -1.0f);
            std::ranges::fill(got_slab, -1.0f);
            d.s->replay();
            d.s->wait();
            check(live, seed, std::format("replay at refreshed live word {}", live));
            EXPECT_TRUE(d.s->replayable()) << who << ": a clean replay keeps the recording replayable (live " << live << ")";
        }
        {
            Dev w(be);
            be.upload(*w.s, slab, std::as_bytes(std::span(slab0)));
            w.sync();
        }
        word[0] = static_cast<std::int32_t>(kRingP);  // past the ring
        be.refresh_step_input(*rw.buffer);
        d.s->replay();
        expect_code([&] { d.s->wait(); }, halo::ErrorCode::Kernel,
                    who + ": replay at live word 4 = p: the op's status word must flag it");
        Dev w(be);
        EXPECT_TRUE(bitwise(w.get<float>(slab, sn), slab0, who + ": a replay at a live word past the ring writes no slab slot"));
    }
}

// The ring replay form's argument rules, alike on the CPU and Vulkan backends.
TEST(VulkanBackend, RingReplayFormValidation) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    Pair p = make_pair(ctx);
    for (hb::Backend* be : {p.cpu.get(), p.vk.get()}) {
        for (const bool gdn : {true, false}) {
            const std::string who = std::format("{} {}", hb::to_string(be->kind()), gdn ? "GATED_DELTANET" : "CONV1D_SHORT");
            Dev d(*be);
            const std::vector<hb::TensorRef> in = put_all(d, ring_inputs(gdn, 220));
            const hb::TensorRef slab = d.put(randn(ring_slab_floats(gdn), 221)), out = d.zeros(ring_out_floats(gdn) * 4);
            std::vector<std::int32_t> word{static_cast<std::int32_t>(kRingP - 1)};
            const hb::TensorRef rw = d.import_step(std::as_bytes(std::span(word)));
            d.sync();
            ring_op(*be, *d.s, gdn, in, slab, out, hb::StateRing{kRingP, 0, rw});
            EXPECT_NO_THROW(d.sync()) << who << ": live word 3 = p - 1 is in range";
            const auto refused = [&](const std::function<void()>& f, halo::ErrorCode code, const std::string& what) {
                expect_code(f, code, std::format("{}: {}", who, what));
                d.s->abort();
            };
            refused([&] { ring_op(*be, *d.s, gdn, in, slab, out, hb::StateRing{kRingP, 1, rw}); }, halo::ErrorCode::Kernel,
                    "ring.live 1 beside the live word");
            for (const std::int32_t bad : {-1, static_cast<std::int32_t>(kRingP), 1 << 30}) {
                word[0] = bad;
                be->refresh_step_input(*rw.buffer);
                refused([&] { ring_op(*be, *d.s, gdn, in, slab, out, hb::StateRing{kRingP, 0, rw}); }, halo::ErrorCode::Kernel,
                        std::format("live word {} outside [0, {})", bad, kRingP));
            }
            word[0] = 1;
            be->refresh_step_input(*rw.buffer);
            if (gdn) {
                refused([&] { ring_op(*be, *d.s, gdn, in, slab, out, hb::StateRing{kRingP, 0, rw}, hb::GdnForm::Chunked); },
                        halo::ErrorCode::Unsupported, "chunked GDN with the live word");
            } else {
                refused([&] { ring_op(*be, *d.s, gdn, in, slab, out, hb::StateRing{kRingP, 0, rw}, hb::GdnForm::Recurrent, 1); },
                        halo::ErrorCode::Kernel, "kernel_size 1 conv with the live word");
            }
        }
    }
    // Vulkan checks the word on the host: a device-only word is refused (both ops).
    for (const bool gdn : {true, false}) {
        Dev d(*p.vk);
        const std::vector<hb::TensorRef> in = put_all(d, ring_inputs(gdn, 222));
        const hb::TensorRef slab = d.put(randn(ring_slab_floats(gdn), 223)), out = d.zeros(ring_out_floats(gdn) * 4);
        const hb::TensorRef dev_word = d.put(std::vector<std::int32_t>{0});
        d.sync();
        expect_code([&] { ring_op(*p.vk, *d.s, gdn, in, slab, out, hb::StateRing{kRingP, 0, dev_word}); },
                    halo::ErrorCode::Unsupported,
                    std::format("Vulkan {}: device-resident live word", gdn ? "GATED_DELTANET" : "CONV1D_SHORT"));
    }
}
