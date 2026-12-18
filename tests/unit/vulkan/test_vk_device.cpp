// Device-level tests: context, ICD report, buffers (direct + staging), streams, kernel
// validation, pipeline cache. Skip (reported) when no Vulkan device exists.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "halo/backends/vulkan/buffer.h"
#include "halo/backends/vulkan/context.h"
#include "halo/backends/vulkan/kernel.h"
#include "halo/backends/vulkan/ops.h"
#include "halo/backends/vulkan/shaders.h"
#include "vk_test_util.h"

namespace hv = halo::vulkan;
using hv::test::bitwise;
using hv::test::download;
using hv::test::op_timings_profile;
using hv::test::Profile;
using hv::test::upload;

TEST(VkDevice, DescribeReportsDriverPolicyAndMemoryHonestly) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const hv::DeviceInfo& d = ctx->info();
    const nlohmann::json j = ctx->describe();
    std::cout << "[vk-device] " << j.dump(2) << "\n";
    EXPECT_EQ(j["available"], true);
    EXPECT_EQ(j["selected"], ctx->selection().index);
    ASSERT_TRUE(j["devices"].is_array());
    ASSERT_LT(ctx->selection().index, j["devices"].size());
    const auto& jd = j["devices"][ctx->selection().index];
    EXPECT_EQ(jd["name"], d.name);
    EXPECT_EQ(jd["driver"], std::string(hv::to_string(d.driver)));
    EXPECT_FALSE(jd["memory_heaps"].empty());
    EXPECT_FALSE(jd["memory_types"].empty());
    EXPECT_GT(d.subgroup_size, 0u);
    EXPECT_GE(d.api_version, hv::k_min_api_version);
    EXPECT_TRUE(d.compute_queue_family.has_value());
    if (d.driver == hv::DriverKind::Lavapipe) {
        EXPECT_TRUE(d.correctness_only);
        EXPECT_EQ(j["correctness_only"], true);
        bool warned = false;
        for (const auto& w : ctx->selection().warnings) warned = warned || w.find("correctness-only") != std::string::npos;
        EXPECT_TRUE(warned);
    }
    // describe_devices() works without creating a logical device.
    const nlohmann::json dd = hv::describe_devices();
    EXPECT_EQ(dd["available"], true);
    EXPECT_EQ(dd["devices"].size(), j["devices"].size());
    EXPECT_EQ(dd["selected"], j["selected"]);
}

namespace {

// Every embedded shader this context may load gets the device features its SPIR-V needs
// (VUID-RuntimeSpirv-LocalSizeId-06434 / -vulkanMemoryModel-06265: undefined behaviour otherwise).
void expect_shader_needs_enabled(const hv::Context& ctx, std::string_view label) {
    for (const hv::EmbeddedShader* s : hv::embedded_shaders()) {
        if (s->name.starts_with("matmul_cm_") && !ctx.coopmat_enabled()) continue;  // never loaded then
        const hv::ShaderDeviceNeeds n = hv::scan_device_needs(s->spirv);
        if (n.maintenance4) {
            EXPECT_TRUE(ctx.maintenance4_enabled())
                << label << ": " << s->name << " uses LocalSizeId but maintenance4 is not enabled";
        }
        if (n.vulkan_memory_model) {
            EXPECT_TRUE(ctx.coopmat_enabled())
                << label << ": " << s->name << " uses the Vulkan memory model, enabled only with coopmat";
        }
        if (n.device_scope && ctx.coopmat_enabled()) {  // coopmat turns vulkanMemoryModel on device-wide
            EXPECT_TRUE(ctx.memory_model_device_scope_enabled())
                << label << ": " << s->name
                << " uses Device scope with vulkanMemoryModel on, but vulkanMemoryModelDeviceScope is not enabled";
        }
    }
}

}  // namespace

TEST(VkContext, EnablesTheDeviceFeaturesEveryEmbeddedShaderNeeds) {
    hv::ContextOptions plain;
    plain.coopmat = false;
    HALO_VK_CONTEXT_OR_SKIP(ctx, plain);
    EXPECT_TRUE(ctx->maintenance4_enabled()) << "every embedded shader uses LocalSizeId";
    EXPECT_FALSE(ctx->memory_model_device_scope_enabled()) << "nothing beyond maintenance4 without coopmat";
    expect_shader_needs_enabled(*ctx, "default context");

    hv::ContextOptions cm;
    cm.coopmat = true;
    const std::shared_ptr<hv::Context> cm_ctx = hv::Context::create(cm);
    std::cout << "[vk-features] coopmat_enabled=" << cm_ctx->coopmat_enabled()
              << " device_scope=" << cm_ctx->memory_model_device_scope_enabled() << "\n";
    EXPECT_EQ(cm_ctx->memory_model_device_scope_enabled(), cm_ctx->coopmat_enabled())
        << "vulkanMemoryModelDeviceScope goes with the coopmat feature chain";
    expect_shader_needs_enabled(*cm_ctx, "coopmat context");
}

TEST(VkBuffer, DirectRoundTripAllUsages) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    for (const auto usage : {hv::MemoryUsage::DeviceLocal, hv::MemoryUsage::HostVisible, hv::MemoryUsage::HostCached}) {
        std::vector<std::uint32_t> src(1000);
        std::iota(src.begin(), src.end(), 7u);
        hv::Buffer b = upload(ctx, std::span<const std::uint32_t>(src), usage);
        EXPECT_EQ(b.size(), src.size() * 4);
        std::cout << "[vk-buffer] usage=" << hv::to_string(usage) << " type=" << b.memory_type()
                  << " tier=" << hv::to_string(b.tier()) << " host_visible=" << b.host_visible() << "\n";
        EXPECT_EQ(download<std::uint32_t>(b, src.size()), src);
        // Partial upload/download at an offset.
        const std::vector<std::uint32_t> patch{0xDEADBEEFu, 0xCAFEF00Du};
        b.upload(std::span<const std::uint32_t>(patch), 40);
        std::vector<std::uint32_t> got(2);
        b.download(std::span<std::uint32_t>(got), 40);
        EXPECT_EQ(got, patch);
    }
}

TEST(VkBuffer, StagingRoundTripExercisesGpuCopyPath) {
    hv::ContextOptions opts;
    opts.force_staging = true;
    HALO_VK_CONTEXT_OR_SKIP(ctx, opts);
    ASSERT_TRUE(ctx->force_staging());
    std::vector<float> src(4099);
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i) * 0.5f - 3.0f;
    hv::Buffer b = upload(ctx, std::span<const float>(src));
    EXPECT_EQ(download<float>(b, src.size()), src);
    const std::vector<float> patch{1.0f, 2.0f, 3.0f};
    b.upload(std::span<const float>(patch), 12);  // offset 12 bytes, 3 floats
    std::vector<float> got(5);
    b.download(std::span<float>(got), 8);
    EXPECT_EQ(got, (std::vector<float>{src[2], 1.0f, 2.0f, 3.0f, src[6]}));
}

TEST(VkBuffer, StagingIsBoundedReusedAndChunked) {
    // Code review N-1: one staging buffer per context, capacity ContextOptions::staging_bytes,
    // reused by every staged transfer; larger transfers are split into chunks. A 4 KiB
    // capacity forces many chunks, including a partial last one and odd offsets.
    hv::ContextOptions opts;
    opts.force_staging = true;
    opts.staging_bytes = 4096;
    HALO_VK_CONTEXT_OR_SKIP(ctx, opts);
    EXPECT_EQ(ctx->staging_stats().allocations, 0u) << "staging is created lazily";
    const std::size_t n = 100003;  // bytes: 24 full chunks + a 1715-byte tail
    std::vector<std::uint8_t> src(n);
    for (std::size_t i = 0; i < n; ++i) src[i] = static_cast<std::uint8_t>((i * 131u + 7u) >> 3);
    hv::Buffer b = hv::Buffer::create(ctx, n + 16, hv::MemoryUsage::DeviceLocal);
    const std::vector<std::uint8_t> zeros(n + 16, 0);
    b.upload(std::span<const std::uint8_t>(zeros));
    const std::uint64_t chunks0 = ctx->staging_stats().chunks;
    b.upload(std::span<const std::uint8_t>(src), 5);  // odd destination offset
    const std::uint64_t per = (n + 4095) / 4096;
    EXPECT_EQ(ctx->staging_stats().chunks - chunks0, per);
    std::vector<std::uint8_t> got(n);
    b.download(std::span<std::uint8_t>(got), 5);
    EXPECT_EQ(got, src) << "chunked upload + download round trip";
    std::vector<std::uint8_t> edges(16);
    b.download(std::span<std::uint8_t>(edges.data(), 5), 0);
    b.download(std::span<std::uint8_t>(edges.data() + 5, 11), n + 5);
    EXPECT_TRUE(std::all_of(edges.begin(), edges.end(), [](std::uint8_t x) { return x == 0; }))
        << "bytes outside [5, 5 + n) were written";
    // A small transfer after the large ones reuses the same buffer.
    const std::vector<std::uint8_t> tiny{1, 2, 3};
    b.upload(std::span<const std::uint8_t>(tiny), 4097);
    std::vector<std::uint8_t> tiny_back(3);
    b.download(std::span<std::uint8_t>(tiny_back), 4097);
    EXPECT_EQ(tiny_back, tiny);
    const hv::Context::StagingStats st = ctx->staging_stats();
    EXPECT_EQ(st.allocations, 1u) << "one staging buffer for the whole context";
    EXPECT_EQ(st.capacity, 4096u);
    std::cout << "[vk-staging] capacity " << st.capacity << " B, allocations " << st.allocations << ", chunks "
              << st.chunks << "\n";

    hv::ContextOptions bad;
    bad.staging_bytes = 0;
    EXPECT_THROW((void)hv::Context::create(bad), halo::Error);
}

TEST(VkBuffer, RejectsZeroSizeAndOutOfRangeTransfers) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    EXPECT_THROW((void)hv::Buffer::create(ctx, 0, hv::MemoryUsage::DeviceLocal), halo::Error);
    hv::Buffer b = hv::Buffer::create(ctx, 64, hv::MemoryUsage::DeviceLocal);
    std::vector<std::byte> big(65);
    EXPECT_THROW(b.upload(std::span<const std::byte>(big)), halo::Error);
    std::vector<std::byte> four(4);
    EXPECT_THROW(b.upload(std::span<const std::byte>(four), 61), halo::Error);
    EXPECT_THROW(b.download(std::span<std::byte>(four), 62), halo::Error);
    EXPECT_NO_THROW(b.download(std::span<std::byte>(four), 60));
    const hv::DeviceInfo& d = ctx->info();
    if (d.max_memory_allocation_size > 0 && d.max_memory_allocation_size < UINT64_MAX) {
        EXPECT_THROW((void)hv::Buffer::create(ctx, d.max_memory_allocation_size + 1, hv::MemoryUsage::DeviceLocal),
                     halo::Error);
    }
}

TEST(VkBuffer, StagedTransfersRefuseOnAHungDeviceWithoutTouchingTheTransferCommandBuffer) {
    // After a fence wait fails, the transfer command buffer may still be pending on the GPU:
    // re-recording it (or refilling the staging buffer it reads) is invalid and can corrupt the
    // command stream the GPU is executing. Staged transfers must refuse instead, like streams.
    hv::ContextOptions opts;
    opts.force_staging = true;
    opts.staging_bytes = 4096;
    HALO_VK_CONTEXT_OR_SKIP(ctx, opts);
    hv::Buffer b = hv::Buffer::create(ctx, 64, hv::MemoryUsage::DeviceLocal);
    const std::vector<std::uint32_t> before{1, 2, 3, 4};
    b.upload(std::span<const std::uint32_t>(before));
    const std::uint64_t chunks0 = ctx->staging_stats().chunks;

    ctx->mark_hung();
    const auto expect_hung_refusal = [](const auto& transfer, const char* what) {
        try {
            transfer();
            ADD_FAILURE() << what << " on a hung device: expected Error(Backend) 'device is hung', got no throw";
        } catch (const halo::Error& e) {
            EXPECT_EQ(e.code(), halo::ErrorCode::Backend) << what << ": " << e.what();
            EXPECT_NE(std::string(e.what()).find("hung"), std::string::npos)
                << what << ": message should say the device is hung, got: " << e.what();
        }
    };
    const std::vector<std::uint32_t> after{9, 9, 9, 9};
    expect_hung_refusal([&] { b.upload(std::span<const std::uint32_t>(after)); }, "staged upload");
    std::vector<std::uint32_t> got(4);
    expect_hung_refusal([&] { b.download(std::span<std::uint32_t>(got)); }, "staged download");
    expect_hung_refusal([&] { ctx->copy_buffer_sync(b.handle(), b.handle(), 0, 32, 16); }, "copy_buffer_sync");
    EXPECT_EQ(ctx->staging_stats().chunks, chunks0) << "no GPU copy may be issued once the device is hung";
}

TEST(VkBuffer, TransfersWithoutTheCompletionMarkThrowTransferLostAndMarkTheContextHung) {
    // Q-0086: a ring reset can cancel a submission and still signal its fence. The context's own
    // transfer copies (staged upload, staged download, copy_buffer_sync) end with a completion
    // mark like Stream's; a missing mark must throw instead of leaving the copy silently unwritten.
    const auto expect_lost = [](const std::shared_ptr<hv::Context>& ctx, const auto& transfer, const char* what) {
        try {
            transfer();
            ADD_FAILURE() << what << " with a lost submission: expected Error(Backend) 'transfer lost', got no throw";
        } catch (const halo::Error& e) {
            EXPECT_EQ(e.code(), halo::ErrorCode::Backend) << what << ": " << e.what();
            EXPECT_NE(std::string(e.what()).find("transfer lost"), std::string::npos)
                << what << ": the message should say the transfer was lost, got: " << e.what();
        }
        EXPECT_TRUE(ctx->hung()) << what << ": a lost transfer should mark the context hung";
    };
    const std::vector<std::uint32_t> data{1, 2, 3, 4};
    for (int which = 0; which < 3; ++which) {
        hv::ContextOptions opts;
        opts.force_staging = true;  // Buffer::upload / download go through the staged transfer copies
        opts.staging_bytes = 4096;
        HALO_VK_CONTEXT_OR_SKIP(ctx, opts);
        hv::Buffer b = hv::Buffer::create(ctx, 64, hv::MemoryUsage::DeviceLocal);
        // Completed transfers pass the check, again and again.
        for (int i = 0; i < 3; ++i) b.upload(std::span<const std::uint32_t>(data));
        ctx->copy_buffer_sync(b.handle(), b.handle(), 0, 32, 16);
        std::vector<std::uint32_t> got(8);
        b.download(std::span<std::uint32_t>(got));
        std::vector<std::uint32_t> copied(4);
        b.download(std::span<std::uint32_t>(copied), 32);
        EXPECT_EQ(std::vector<std::uint32_t>(got.begin(), got.begin() + 4), data) << "case " << which << ": upload";
        EXPECT_EQ(copied, data) << "case " << which << ": copy_buffer_sync of [0, 16) to [32, 48)";
        ASSERT_FALSE(ctx->hung()) << "completed transfers must not mark the context hung";

        ctx->lose_next_transfer_for_testing();
        if (which == 0) {
            expect_lost(ctx, [&] { b.upload(std::span<const std::uint32_t>(data)); }, "staged upload");
        } else if (which == 1) {
            expect_lost(ctx, [&] { b.download(std::span<std::uint32_t>(got)); }, "staged download");
        } else {
            expect_lost(ctx, [&] { ctx->copy_buffer_sync(b.handle(), b.handle(), 0, 32, 16); }, "copy_buffer_sync");
        }
        EXPECT_THROW(b.upload(std::span<const std::uint32_t>(data)), halo::Error)
            << "case " << which << ": transfers on the hung context should be refused";
    }
}

TEST(VkBuffer, MoveTransfersOwnership) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Buffer a = hv::Buffer::create(ctx, 256, hv::MemoryUsage::HostVisible);
    const VkBuffer h = a.handle();
    hv::Buffer b = std::move(a);
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move): moved-from state is specified
    EXPECT_FALSE(a.valid());
    EXPECT_EQ(b.handle(), h);
    hv::Buffer c = hv::Buffer::create(ctx, 128, hv::MemoryUsage::DeviceLocal);
    c = std::move(b);
    EXPECT_EQ(c.handle(), h);
    EXPECT_EQ(c.size(), 256u);
}

TEST(VkBuffer, ResourcesMayOutliveTheirContextHandle) {
    // Buffers keep the device alive (shared ownership, TRD §32).
    hv::Buffer b;
    {
        HALO_VK_CONTEXT_OR_SKIP(ctx);
        b = hv::Buffer::create(ctx, 16, hv::MemoryUsage::HostVisible);
    }
    const std::vector<std::uint32_t> v{1, 2, 3, 4};
    b.upload(std::span<const std::uint32_t>(v));
    EXPECT_EQ(download<std::uint32_t>(b, 4), v);
}

TEST(VkStream, CopyTimestampsAndReuse) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    std::vector<std::uint32_t> src(1 << 16);
    std::iota(src.begin(), src.end(), 0u);
    hv::Buffer a = upload(ctx, std::span<const std::uint32_t>(src));
    hv::Buffer b = hv::Buffer::create(ctx, a.size(), hv::MemoryUsage::HostCached);
    hv::Stream s(ctx);
    const auto t0 = s.timestamp();
    s.copy(a, 0, b, 0, a.size());
    const auto t1 = s.timestamp();
    s.submit_and_wait();
    EXPECT_EQ(download<std::uint32_t>(b, src.size()), src);
    if (ctx->info().timestamps_supported()) {
        if (!t0 || !t1) {
            GTEST_FAIL() << "timestamps are supported but timestamp() returned no query (t0 "
                         << (t0 ? "set" : "empty") << ", t1 " << (t1 ? "set" : "empty") << ")";
        }
        const auto ns = s.elapsed_ns(*t0, *t1);
        if (!ns) GTEST_FAIL() << "elapsed_ns(t0, t1) around a 256 KiB copy returned no value";
        EXPECT_GT(*ns, 0.0) << "timestamps around a 256 KiB copy did not advance";
        std::cout << "[vk-timing] 256 KiB copy: " << *ns << " ns — "
                  << (ctx->info().correctness_only ? "lavapipe (CPU) timing — not a GPU performance number"
                                                   : "unvalidated GPU timing")
                  << "\n";
    } else {
        EXPECT_FALSE(t0.has_value());
    }
    // Second recording on the same stream (pool/fence reuse), copying back a shifted range.
    s.copy(b, 4, a, 0, 16);
    s.submit_and_wait();
    const auto back = download<std::uint32_t>(a, 4);
    EXPECT_EQ(back, (std::vector<std::uint32_t>{1, 2, 3, 4}));
    EXPECT_THROW(s.copy(a, 0, b, 1, a.size()), halo::Error);
}

// HALO_VK_OP_TIMINGS (next.md step 3): each completed fence wait appends that submission's
// "<kernel> <ns>" lines and then one "# wait" line, so scripts/op_profile.py can count fences
// (and dispatches per fence) from the profile alone. A wait() with nothing submitted adds nothing.
TEST(VkStream, OpTimingsProfileMarksEachFenceWaitAfterItsDispatches) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const Profile prof = op_timings_profile("fences", [&] {
        constexpr std::uint32_t rows = 2, cols = 64;
        const std::vector<float> x(rows * cols, 0.5f), w(cols, 1.0f);
        hv::Buffer xb = upload(ctx, std::span<const float>(x));
        hv::Buffer wb = upload(ctx, std::span<const float>(w));
        hv::Buffer yb = hv::Buffer::create(ctx, xb.size(), hv::MemoryUsage::DeviceLocal);
        hv::Ops ops(ctx);
        hv::Stream s(ctx);
        ops.rms_norm(s, xb, wb, yb, rows, cols, 1e-6f);
        ops.rms_norm(s, yb, wb, xb, rows, cols, 1e-6f);
        s.submit_and_wait();  // submission 1: two dispatches
        s.wait();             // nothing in flight: no marker
        s.copy(xb, 0, yb, 0, xb.size());
        s.submit_and_wait();  // submission 2: a copy, no dispatch
    });
    // Kernel lines reduced to their name. The input uploads may be staged ("# transfer <bytes>",
    // depending on the device's memory types); VkContext.OpTimingsProfileMarksEachTransferFence*
    // pins those, so this Stream test ignores them.
    std::vector<std::string> shape;
    shape.reserve(prof.lines.size());
    for (const std::string& l : prof.lines) {
        if (l.starts_with("# transfer ")) continue;
        shape.push_back(l.starts_with('#') ? l : l.substr(0, l.find(' ')));
    }
    const std::vector<std::string> want =
        ctx->info().timestamps_supported()
            ? std::vector<std::string>{"rms_norm", "rms_norm", "# wait", "# wait"}
            : std::vector<std::string>{"# wait", "# wait"};
    EXPECT_EQ(shape, want) << "the profile should hold each submission's dispatch lines followed by one "
                           << "'# wait' per completed fence wait (2 here; the idle wait() adds none); " << prof.shown;
}

// HALO_VK_OP_TIMINGS (next.md step 4): staged uploads/downloads wait on the context's transfer
// fence, not a Stream's, so each completed staged copy appends "# transfer <bytes>" (one per
// staging chunk, in order) and a Stream fence wait still appends only "# wait". Nothing is
// written while the variable is unset.
TEST(VkContext, OpTimingsProfileMarksEachTransferFenceWithItsBytes) {
    hv::ContextOptions opts;
    opts.force_staging = true;
    opts.staging_bytes = 4096;
    HALO_VK_CONTEXT_OR_SKIP(ctx, opts);
    std::vector<std::uint8_t> src(10000);
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<std::uint8_t>(i * 37u + 11u);
    hv::Buffer a = hv::Buffer::create(ctx, src.size(), hv::MemoryUsage::DeviceLocal);
    hv::Buffer b = hv::Buffer::create(ctx, src.size(), hv::MemoryUsage::DeviceLocal);
    std::vector<std::uint8_t> got(5000);
    bool written_while_unset = false;
    std::string unset_path;
    const Profile prof = op_timings_profile("transfers", [&](const std::filesystem::path& path) {
        ::unsetenv("HALO_VK_OP_TIMINGS");
        a.upload(std::span<const std::uint8_t>(src));  // unset: no profile written
        written_while_unset = std::filesystem::exists(path);
        unset_path = path.string();
        ::setenv("HALO_VK_OP_TIMINGS", path.c_str(), 1);
        b.upload(std::span<const std::uint8_t>(src));    // 4096 + 4096 + 1808
        b.download(std::span<std::uint8_t>(got), 3000);  // 4096 + 904
        hv::Stream s(ctx);
        s.copy(a, 0, b, 0, a.size());
        s.submit_and_wait();  // a Stream fence: "# wait", not a transfer
    });
    EXPECT_FALSE(written_while_unset) << "a staged upload with HALO_VK_OP_TIMINGS unset created " << unset_path;
    EXPECT_EQ(got, std::vector<std::uint8_t>(src.begin() + 3000, src.begin() + 8000)) << "staged round trip";
    const std::vector<std::string> want{"# transfer 4096", "# transfer 4096", "# transfer 1808",
                                        "# transfer 4096", "# transfer 904",  "# wait"};
    EXPECT_EQ(prof.lines, want) << "the profile should hold one '# transfer <bytes>' per staged chunk "
                                << "(upload 10000 B, download 5000 B at 4 KiB staging) and one '# wait' for the "
                                << "Stream fence; " << prof.shown;
}

TEST(VkKernel, DispatchValidatesBindingsPushAndGroups) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::KernelDesc d;
    d.shader = &hv::find_shader("matvec_f32");
    d.num_buffers = 3;
    d.push_constant_bytes = 8;
    d.spec_constants = {{0, 64}};
    d.local_size = {64, 1, 1};
    hv::Kernel k(ctx, d);
    hv::Buffer w = hv::Buffer::create(ctx, 4096, hv::MemoryUsage::DeviceLocal);
    hv::Buffer x = hv::Buffer::create(ctx, 4096, hv::MemoryUsage::DeviceLocal);
    hv::Buffer y = hv::Buffer::create(ctx, 4096, hv::MemoryUsage::DeviceLocal);
    const std::uint32_t push[2] = {1, 1};
    const std::array<hv::BufferBinding, 3> ok{hv::BufferBinding{&w}, hv::BufferBinding{&x}, hv::BufferBinding{&y}};
    hv::Stream s(ctx);
    const auto bytes = std::as_bytes(std::span(push));
    EXPECT_THROW(s.dispatch(k, std::span(ok).first(2), bytes, {1, 1, 1}), halo::Error);  // binding count
    EXPECT_THROW(s.dispatch(k, ok, bytes.first(4), {1, 1, 1}), halo::Error);              // push size
    EXPECT_THROW(s.dispatch(k, ok, bytes, {0, 1, 1}), halo::Error);                       // zero groups
    EXPECT_THROW(s.dispatch(k, ok, bytes, {ctx->info().max_workgroup_count[0] + 1u, 1, 1}), halo::Error);
    std::array<hv::BufferBinding, 3> bad = ok;
    bad[1].offset = 4096;  // offset == size
    EXPECT_THROW(s.dispatch(k, bad, bytes, {1, 1, 1}), halo::Error);
    bad[1] = {&x, 0, 8192};  // range past end
    EXPECT_THROW(s.dispatch(k, bad, bytes, {1, 1, 1}), halo::Error);
    if (ctx->info().min_storage_buffer_offset_alignment > 1) {
        bad[1] = {&x, 1, 0};  // misaligned offset
        EXPECT_THROW(s.dispatch(k, bad, bytes, {1, 1, 1}), halo::Error);
    }
    bad[1] = {nullptr};
    EXPECT_THROW(s.dispatch(k, bad, bytes, {1, 1, 1}), halo::Error);
    EXPECT_NO_THROW(s.dispatch(k, ok, bytes, {1, 1, 1}));
    EXPECT_NO_THROW(s.submit_and_wait());
    EXPECT_EQ(s.dispatch_count(), 1u);

    hv::KernelDesc too_big = d;
    too_big.local_size = {ctx->info().max_workgroup_size[0] + 1u, 1, 1};
    EXPECT_THROW(hv::Kernel(ctx, too_big), halo::Error);
    hv::KernelDesc bad_push = d;
    bad_push.push_constant_bytes = 6;
    EXPECT_THROW(hv::Kernel(ctx, bad_push), halo::Error);
}

namespace {

/// `n` dependent rms_norm dispatches (600 = past the stream's 512-dispatch submit split, so the
/// recording continues in the stream's second command buffer with its own descriptor pools)
/// ping-ponging between two offset views of one buffer; `flush_every` > 0 submits and waits after
/// every that many dispatches instead (no split). Returns the final rows and the stream's
/// descriptor pool count.
std::pair<std::vector<float>, std::size_t> rms_norm_chain(const std::shared_ptr<hv::Context>& ctx, int n = 600,
                                                          int flush_every = 0, bool* split_buffer = nullptr) {
    constexpr std::uint32_t rows = 4, cols = 256;
    constexpr std::uint64_t region = 4096;  // bytes; rows * cols * 4, aligned for any device's offset rule
    std::vector<float> x0(2 * rows * cols), w(cols);
    for (std::size_t i = 0; i < x0.size(); ++i) x0[i] = static_cast<float>((i * 2654435761u) % 1000u) / 250.0f - 2.0f;
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.75f + static_cast<float>(i % 7u) / 16.0f;
    hv::Buffer xb = upload(ctx, std::span<const float>(x0));
    hv::Buffer wb = upload(ctx, std::span<const float>(w));
    hv::Ops ops(ctx);
    hv::Stream s(ctx);
    for (int i = 0; i < n; ++i) {
        const std::uint64_t src = (i % 2) * region, dst = region - src;
        ops.rms_norm(s, hv::BufferView(xb, src, region), wb, hv::BufferView(xb, dst, region), rows, cols, 1e-6f);
        if (flush_every > 0 && (i + 1) % flush_every == 0) s.submit_and_wait();
    }
    s.submit_and_wait();
    if (split_buffer != nullptr) *split_buffer = s.has_split_buffer();
    return {download<float>(xb, x0.size()), s.descriptor_pool_count()};
}

hv::ContextOptions push_options(bool on) {
    hv::ContextOptions o;
    o.push_descriptors = on;
    return o;
}

}  // namespace

// next.md step 4 (per-dispatch CPU cost): with ContextOptions::push_descriptors the stream pushes each
// dispatch's bindings instead of allocating and writing a descriptor set. Same buffers and offsets bound,
// so every output is bit for bit the descriptor-set path's, and the stream never creates a pool.
TEST(VkStream, PushDescriptorsBindTheSameBuffersWithoutDescriptorSets) {
    HALO_VK_CONTEXT_OR_SKIP(off, push_options(false));
    EXPECT_FALSE(off->push_descriptors_enabled()) << "ContextOptions::push_descriptors = false enabled them";
    const auto on = hv::Context::create(push_options(true));
    if (!on->push_descriptors_enabled())
        GTEST_SKIP() << "device '" << on->info().name << "' lacks VK_KHR_push_descriptor (maxPushDescriptors >= "
                     << hv::Context::kMaxBindings << ")";
    const auto [want, pools_off] = rms_norm_chain(off);
    const auto [got, pools_on] = rms_norm_chain(on);
    EXPECT_GE(pools_off, 1u) << "the descriptor-set path allocated no pool: the comparison is vacuous";
    EXPECT_EQ(pools_on, 0u) << "push descriptors on, yet the stream created " << pools_on << " descriptor pool(s)";
    ASSERT_EQ(got.size(), want.size());
    std::size_t diff = 0, first = got.size();
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want[i])) {
            if (diff++ == 0) first = i;
        }
    }
    EXPECT_EQ(diff, 0u) << diff << " of " << got.size() << " floats differ after 600 rms_norm dispatches; first at "
                        << first << ": push " << (first < got.size() ? got[first] : 0.0f) << " vs set "
                        << (first < got.size() ? want[first] : 0.0f);
}

// next.md step 4: the 512-dispatch submit split no longer makes the host wait mid-recording. The
// full command buffer is submitted and recording goes on in the stream's second one behind a full
// barrier; only a third buffer's worth waits (for the oldest, which is then reused). So a 600-dispatch
// chain completes with one fence wait (two before) and an 1100-dispatch chain with two (three before),
// and every dependent dispatch still sees its predecessor's output across the splits: the result is
// bit for bit a chain that submits and waits every 100 dispatches. Profiling doesn't add waits: the
// 8192 timestamp slots are a ring that each split refills from the parts already done, so a
// 5000-dispatch chain (10 command buffers, 10000 timestamps) waits 9 times like an unprofiled one
// (8 before: past ~4096 dispatches the split fell back to a full wait), and every kernel line is
// still the time of its own dispatch.
TEST(VkStream, SubmitSplitKeepsRecordingWithoutAFenceWait) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const bool timestamps = ctx->info().timestamps_supported();
    for (const int n : {600, 1100, 5000}) {
        const std::vector<float> want = rms_norm_chain(ctx, n, 100).first;
        std::vector<float> got;
        const Profile prof = op_timings_profile(std::to_string(n), [&] {
            got = rms_norm_chain(ctx, n).first;
        });
        std::size_t waits = 0, kernels = 0, other = 0, implausible = 0;
        std::string shown, first_implausible;
        for (const std::string& l : prof.lines) {
            if (l == "# wait") {
                ++waits;
                shown += "\n  # wait (after " + std::to_string(kernels) + " kernel lines)";
            } else if (l.starts_with("rms_norm ")) {
                // A dispatch's own begin/end timestamps: a slot read from the wrong part gives a
                // wrapped or stale delta (far beyond a second), one never read back gives 0.
                const double ns = std::strtod(l.c_str() + 9, nullptr);
                if (!(ns > 0.0 && ns < 1e9) && implausible++ == 0)
                    first_implausible = "kernel line " + std::to_string(kernels) + ": '" + l + "'";
                ++kernels;
            } else if (!l.starts_with("# transfer ")) {  // staged input uploads, see VkContext.OpTimings*
                ++other;
                shown += "\n  " + l;
            }
        }
        // ceil(n / 512) command buffers: the first split waits for nothing, each later one for
        // the oldest buffer, then the final wait.
        const std::size_t buffers = (static_cast<std::size_t>(n) + 511) / 512;
        const std::size_t want_waits = buffers - 1;
        EXPECT_EQ(waits, want_waits) << n << " dispatches in one recording (" << buffers << " command buffers) "
                                     << "should need " << want_waits << " fence wait(s) with HALO_VK_OP_TIMINGS "
                                     << "as without: the split submits without waiting, only a third command "
                                     << "buffer waits for the oldest, and the timestamp slots are reused, not "
                                     << "waited out; profile:" << shown;
        EXPECT_EQ(kernels, timestamps ? static_cast<std::size_t>(n) : 0u)
            << "every dispatch of the " << n << "-dispatch chain should have its kernel line in the profile";
        EXPECT_EQ(implausible, 0u) << implausible << " of " << kernels << " kernel times of the " << n
                                   << "-dispatch chain are outside (0, 1 s); first: " << first_implausible;
        EXPECT_EQ(other, 0u) << "unexpected profile lines:" << shown;
        ASSERT_EQ(got.size(), want.size());
        std::size_t diff = 0, first = got.size();
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want[i])) {
                if (diff++ == 0) first = i;
            }
        }
        EXPECT_EQ(diff, 0u) << diff << " of " << got.size() << " floats differ after " << n
                            << " dependent rms_norm dispatches split without a wait vs flushed every 100; first at "
                            << first << ": split " << (first < got.size() ? got[first] : 0.0f) << " vs flushed "
                            << (first < got.size() ? want[first] : 0.0f);
    }
}

// The timestamp slots are a ring that only a submit split refills: a recording that never splits
// gets exactly max_timestamps ids, then nullopt (an id past that would overwrite a slot whose
// value was not read back yet), and the ids it got still time their own work.
TEST(VkStream, TimestampsRunOutAtThePoolSizeWithinOneCommandBuffer) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    if (!ctx->info().timestamps_supported()) GTEST_SKIP() << "the compute queue has no timestamps";
    constexpr std::uint32_t pool = 4;
    hv::Buffer a = hv::Buffer::create(ctx, 1 << 20, hv::MemoryUsage::DeviceLocal);
    hv::Buffer b = hv::Buffer::create(ctx, 1 << 20, hv::MemoryUsage::DeviceLocal);
    hv::Stream s(ctx, pool);
    std::vector<std::optional<std::uint32_t>> ids;
    for (std::uint32_t i = 0; i <= pool; ++i) {
        ids.push_back(s.timestamp());
        s.copy(a, 0, b, 0, a.size());
    }
    s.submit_and_wait();
    std::string shown;
    for (const auto& id : ids) shown += " " + (id ? std::to_string(*id) : std::string("nullopt"));
    for (std::uint32_t i = 0; i < pool; ++i) {
        EXPECT_EQ(ids[i], std::optional<std::uint32_t>(i))
            << "timestamp " << i << " of a " << pool << "-slot pool should get id " << i << "; ids:" << shown;
    }
    EXPECT_FALSE(ids[pool].has_value()) << "timestamp " << pool << " of a " << pool << "-slot pool with nothing "
                                        << "read back should be nullopt; ids:" << shown;
    for (std::uint32_t i = 0; i + 1 < pool; ++i) {
        const std::optional<double> ns = s.elapsed_ns(i, i + 1);
        EXPECT_TRUE(ns.has_value()) << "elapsed_ns(" << i << ", " << i + 1 << ") returned nullopt";
        EXPECT_GT(ns.value_or(0.0), 0.0) << "a 1 MiB copy between timestamps " << i << " and " << i + 1
                                         << " took no time";
        EXPECT_LT(ns.value_or(0.0), 1e9) << "a 1 MiB copy between timestamps " << i << " and " << i + 1;
    }
}

// next.md step 4 (stream setup cost): a Stream is created per forward by default, and a decode
// forward records ~400 dispatches, so it never splits. The second command buffer and fence a split
// continues in are therefore created by the first split, not by the constructor: up to 512
// dispatches the stream has none, past 512 it has one, and the split chain is still bit for bit a
// chain flushed every 100 dispatches (which never splits either).
TEST(VkStream, SecondCommandBufferIsCreatedOnlyByASubmitSplit) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    for (const int n : {1, 512, 513, 1100}) {
        bool flushed_split = true, split = false;
        const std::vector<float> want = rms_norm_chain(ctx, n, 100, &flushed_split).first;
        const std::vector<float> got = rms_norm_chain(ctx, n, 0, &split).first;
        EXPECT_FALSE(flushed_split) << n << " dispatches submitted every 100 never split, yet the stream "
                                    << "created a second command buffer";
        EXPECT_EQ(split, n > 512) << n << " dispatches in one recording: the second command buffer should "
                                  << (n > 512 ? "exist (the 513th dispatch splits)" : "not exist (no split)");
        ASSERT_EQ(got.size(), want.size());
        std::size_t diff = 0, first = got.size();
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want[i])) {
                if (diff++ == 0) first = i;
            }
        }
        EXPECT_EQ(diff, 0u) << diff << " of " << got.size() << " floats differ after " << n
                            << " dependent rms_norm dispatches in one recording vs flushed every 100; first at "
                            << first << ": one recording " << (first < got.size() ? got[first] : 0.0f)
                            << " vs flushed " << (first < got.size() ? want[first] : 0.0f);
    }
}

TEST(VkKernel, PipelineCacheRoundTripsIntoANewContext) {
    std::vector<std::byte> data;
    {
        HALO_VK_CONTEXT_OR_SKIP(ctx);
        hv::Ops ops(ctx);
        hv::Buffer x = hv::Buffer::create(ctx, 1024, hv::MemoryUsage::DeviceLocal);
        hv::Buffer w = hv::Buffer::create(ctx, 1024, hv::MemoryUsage::DeviceLocal);
        hv::Buffer y = hv::Buffer::create(ctx, 1024, hv::MemoryUsage::DeviceLocal);
        const std::size_t empty_size = ctx->pipeline_cache_data().size();
        hv::Stream s(ctx);
        ops.rms_norm(s, x, w, y, 1, 256, 1e-6f);  // builds the pipeline through the cache
        data = ctx->pipeline_cache_data();
        std::cout << "[vk-cache] pipeline cache " << empty_size << " B empty -> " << data.size()
                  << " B after one pipeline\n";
        EXPECT_FALSE(data.empty());
        if (ctx->info().correctness_only) {
            // Measured: lavapipe keeps only the 32-byte header, so cache population is not
            // observable on it; the growth check applies to real GPU drivers.
            std::cout << "[vk-cache] CPU device: pipeline-cache population not observable here\n";
        } else {
            EXPECT_GT(data.size(), empty_size) << "pipeline creation did not go through the VkPipelineCache";
        }
    }
    hv::ContextOptions opts;
    opts.pipeline_cache_data = data;
    auto ctx2 = hv::Context::create(opts);
    EXPECT_FALSE(ctx2->pipeline_cache_data().empty());
    // Garbage cache data is rejected by the driver header check and the context still works.
    hv::ContextOptions junk;
    junk.pipeline_cache_data.assign(64, std::byte{0x5A});
    auto ctx3 = hv::Context::create(junk);
    EXPECT_NE(ctx3->pipeline_cache(), VK_NULL_HANDLE);
}

// next.md step 4 ("record the fixed-shape decode command buffer once and replay it"): Stream::replay()
// resubmits the last recording as is. Its dispatches read the buffers' current contents, so rewriting
// the input in place and replaying is bit for bit a fresh recording over the new input, with no new
// dispatch recorded and no descriptor pool created; two replays in a row continue the chain where the
// first left it, like one recording twice as long.
namespace {

constexpr std::uint32_t kReplayRows = 4, kReplayCols = 256;
constexpr std::uint64_t kReplayRegion = 4096;  // bytes per ping-pong half, aligned for any offset rule

std::vector<float> replay_input(std::uint32_t seed) {
    std::vector<float> x(2 * kReplayRows * kReplayCols);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = static_cast<float>(((i + seed * 7919u) * 2654435761u) % 1000u) / 250.0f - 2.0f;
    return x;
}

/// Records n dependent rms_norm dispatches ping-ponging between the two halves of xb (n even: the
/// result lands back in the first half, where the next run starts).
void record_replay_chain(hv::Ops& ops, hv::Stream& s, const hv::Buffer& xb, const hv::Buffer& wb, int n) {
    for (int i = 0; i < n; ++i) {
        const std::uint64_t src = (i % 2) * kReplayRegion, dst = kReplayRegion - src;
        ops.rms_norm(s, hv::BufferView(xb, src, kReplayRegion), wb, hv::BufferView(xb, dst, kReplayRegion),
                     kReplayRows, kReplayCols, 1e-6f);
    }
}

/// A fresh stream's recording of n chained dispatches over `x0`.
std::vector<float> fresh_replay_chain(const std::shared_ptr<hv::Context>& ctx, const hv::Buffer& wb,
                                      const std::vector<float>& x0, int n) {
    hv::Buffer xb = upload(ctx, std::span<const float>(x0), hv::MemoryUsage::HostCached);
    hv::Ops ops(ctx);
    hv::Stream s(ctx);
    record_replay_chain(ops, s, xb, wb, n);
    s.submit_and_wait();
    return download<float>(xb, x0.size());
}

/// HALO_VK_OP_TIMINGS / HALO_VK_SYNC_EVERY (debug runs) make every recording non-replayable.
std::optional<std::string> replay_disabled_by_env() {
    for (const char* name : {"HALO_VK_OP_TIMINGS", "HALO_VK_SYNC_EVERY"}) {
        if (const char* v = std::getenv(name); v != nullptr && *v != '\0')
            return std::string(name) + " is set: no recording is replayable";
    }
    return std::nullopt;
}

std::vector<float> replay_weights() {
    std::vector<float> w(kReplayCols);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.75f + static_cast<float>(i % 7u) / 16.0f;
    return w;
}

}  // namespace

TEST(VkStream, ReplayRerunsTheRecordingOverTheBuffersCurrentContents) {
    if (const auto why = replay_disabled_by_env()) GTEST_SKIP() << *why;
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    constexpr int n = 8;
    const std::vector<float> w = replay_weights();
    hv::Buffer wb = upload(ctx, std::span<const float>(w));
    hv::Buffer xb = upload(ctx, std::span<const float>(replay_input(0)), hv::MemoryUsage::HostCached);
    ASSERT_TRUE(xb.host_visible()) << "the test rewrites the input through a mapped HostCached buffer";
    hv::Ops ops(ctx);
    hv::Stream s(ctx);
    record_replay_chain(ops, s, xb, wb, n);
    s.submit_and_wait();
    ASSERT_TRUE(s.replayable()) << "a submitted " << n << "-dispatch recording without timestamps should be "
                                << "replayable";
    const std::uint32_t dispatches = s.dispatch_count();
    const std::size_t pools = s.descriptor_pool_count();
    for (std::uint32_t seed = 1; seed <= 3; ++seed) {
        const std::vector<float> x0 = replay_input(seed);
        xb.upload(std::span<const float>(x0));
        s.replay();
        s.wait();
        const std::vector<float> want = fresh_replay_chain(ctx, wb, x0, n);
        EXPECT_TRUE(bitwise(download<float>(xb, x0.size()), want))
            << "replay " << seed << " over rewritten input (seed " << seed << ") should equal a fresh recording "
            << "of the same " << n << " dispatches over that input";
        EXPECT_EQ(s.dispatch_count(), dispatches) << "replay " << seed << " recorded dispatches";
        EXPECT_EQ(s.descriptor_pool_count(), pools) << "replay " << seed << " created descriptor pools";
        EXPECT_TRUE(s.replayable()) << "the recording stops being replayable after replay " << seed;
    }
    // Back to back: the second replay waits for the first (Submitted -> wait) and reads its output.
    const std::vector<float> x0 = replay_input(9);
    xb.upload(std::span<const float>(x0));
    s.replay();
    s.replay();
    s.wait();
    EXPECT_TRUE(bitwise(download<float>(xb, x0.size()), fresh_replay_chain(ctx, wb, x0, 2 * n)))
        << "two replays in a row of an " << n << "-dispatch chain should equal one " << 2 * n
        << "-dispatch recording";
}

// replay() only resubmits a whole, completed-or-in-flight recording with nothing per-run in it; every
// other case throws instead of running a partial or stale command buffer.
TEST(VkStream, ReplayRefusesWhatItCannotResubmitWhole) {
    if (const auto why = replay_disabled_by_env()) GTEST_SKIP() << *why;
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const std::vector<float> w = replay_weights();
    hv::Buffer wb = upload(ctx, std::span<const float>(w));
    hv::Buffer xb = upload(ctx, std::span<const float>(replay_input(0)), hv::MemoryUsage::HostCached);
    hv::Ops ops(ctx);
    {
        hv::Stream s(ctx);
        EXPECT_FALSE(s.replayable()) << "a new stream has nothing to replay";
        EXPECT_THROW(s.replay(), halo::Error) << "replay() on a new stream";
        record_replay_chain(ops, s, xb, wb, 2);
        EXPECT_FALSE(s.replayable()) << "an unsubmitted recording is not replayable";
        EXPECT_THROW(s.replay(), halo::Error) << "replay() while recording";
        s.submit();
        EXPECT_TRUE(s.replayable()) << "a submitted (in flight) recording is replayable";
        s.wait();
        record_replay_chain(ops, s, xb, wb, 2);
        EXPECT_FALSE(s.replayable()) << "a new recording replaced the replayable one";
        s.submit_and_wait();
        EXPECT_TRUE(s.replayable());
        s.discard();
        EXPECT_FALSE(s.replayable()) << "discard() should clear the replayable recording";
        EXPECT_THROW(s.replay(), halo::Error) << "replay() after discard()";
    }
    for (const int n : {512, 513}) {
        hv::Stream s(ctx);
        record_replay_chain(ops, s, xb, wb, n);
        s.submit_and_wait();
        EXPECT_EQ(s.replayable(), n <= 512) << n << " dispatches: " << (n <= 512 ? "one command buffer, replayable"
                                                                               : "split into two command buffers, "
                                                                                 "only the last part is in the stream's "
                                                                                 "current one: not replayable");
        if (n > 512) EXPECT_THROW(s.replay(), halo::Error) << "replay() of a split " << n << "-dispatch recording";
    }
    if (ctx->info().timestamps_supported()) {
        hv::Stream s(ctx);
        (void)s.timestamp();
        record_replay_chain(ops, s, xb, wb, 2);
        s.submit_and_wait();
        EXPECT_FALSE(s.replayable()) << "a recording with timestamps is not replayable (a replay would overwrite "
                                     << "the read-back values)";
        EXPECT_THROW(s.replay(), halo::Error) << "replay() of a recording with timestamps";
    }
}

// Q-0086: on gfx1151 / RADV a ring reset can cancel a submission and still signal its fence, so a
// wait() returned and the caller read all-zero outputs. Every command buffer now ends with a
// completion mark that each fence wait checks: a lost submission throws Error(Backend) "submission
// lost" and marks the context hung, whether it was a plain submit, a submit split's earlier part
// (checked at the final wait or when a third buffer waits for it) or a replay.
namespace {

/// Runs `fn`, which must throw Error(Backend) naming a lost submission of `what`; then the context
/// must be hung and the stream must refuse new work.
template <typename Fn>
void expect_lost(const std::shared_ptr<hv::Context>& ctx, hv::Stream& s, const hv::Buffer& b, Fn&& fn,
                 const std::string& what, const std::string& case_name) {
    try {
        fn();
        ADD_FAILURE() << case_name << ": expected Error(Backend) 'submission lost' for " << what
                      << ", got no throw (the lost work would be read as a result)";
        return;
    } catch (const halo::Error& e) {
        EXPECT_EQ(e.code(), halo::ErrorCode::Backend) << case_name << ": " << e.what();
        const std::string msg = e.what();
        EXPECT_NE(msg.find("submission lost"), std::string::npos)
            << case_name << ": the message should say the submission was lost, got: " << msg;
        EXPECT_NE(msg.find(what), std::string::npos)
            << case_name << ": the message should name " << what << ", got: " << msg;
    }
    EXPECT_TRUE(ctx->hung()) << case_name << ": a lost submission should mark the context hung";
    EXPECT_FALSE(s.replayable()) << case_name << ": nothing is replayable on a hung context";
    EXPECT_THROW(s.fill(b, 0, 16, 1u), halo::Error) << case_name << ": new work on the hung context should be refused";
}

}  // namespace

TEST(VkStream, WaitWithoutTheCompletionMarkThrowsSubmissionLostAndMarksTheContextHung) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    hv::Buffer b = hv::Buffer::create(ctx, 64, hv::MemoryUsage::HostVisible);
    hv::Stream s(ctx);
    // A completed submission passes the check (and keeps doing so across submissions).
    for (std::uint32_t v : {7u, 8u}) {
        s.fill(b, 0, 64, v);
        s.submit_and_wait();
        EXPECT_EQ(download<std::uint32_t>(b, 16), std::vector<std::uint32_t>(16, v))
            << "fill " << v << " should run and pass the completion check";
    }
    ASSERT_FALSE(ctx->hung()) << "completed submissions must not mark the context hung";
    s.fill(b, 0, 64, 9u);
    s.lose_next_submission_for_testing();
    s.submit();
    expect_lost(ctx, s, b, [&] { s.wait(); }, "the last submission", "plain submit");
}

TEST(VkStream, SplitPartWithoutTheCompletionMarkThrowsAtTheFinalWait) {
    if (const auto why = replay_disabled_by_env()) GTEST_SKIP() << *why << " (and syncs split the recording otherwise)";
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const std::vector<float> w = replay_weights();
    hv::Buffer wb = upload(ctx, std::span<const float>(w));
    hv::Buffer xb = upload(ctx, std::span<const float>(replay_input(0)));
    hv::Ops ops(ctx);
    hv::Stream s(ctx);
    s.lose_next_submission_for_testing();  // the split's submit of the first 512 dispatches
    record_replay_chain(ops, s, xb, wb, 600);
    ASSERT_TRUE(s.has_split_buffer()) << "600 dispatches should split the recording";
    s.submit();
    expect_lost(ctx, s, xb, [&] { s.wait(); }, "a split part", "600 dispatches, final wait");
}

TEST(VkStream, SplitPartWithoutTheCompletionMarkThrowsWhenAThirdBufferWaitsForIt) {
    if (const auto why = replay_disabled_by_env()) GTEST_SKIP() << *why << " (and syncs split the recording otherwise)";
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const std::vector<float> w = replay_weights();
    hv::Buffer wb = upload(ctx, std::span<const float>(w));
    hv::Buffer xb = upload(ctx, std::span<const float>(replay_input(0)));
    hv::Ops ops(ctx);
    hv::Stream s(ctx);
    s.lose_next_submission_for_testing();
    // Dispatch 1025 needs a third command buffer: the split waits for the first part, inside dispatch().
    expect_lost(ctx, s, xb, [&] { record_replay_chain(ops, s, xb, wb, 1100); }, "a split part",
                "1100 dispatches, split wait");
}

TEST(VkStream, ReplayWithoutTheCompletionMarkThrowsSubmissionLost) {
    if (const auto why = replay_disabled_by_env()) GTEST_SKIP() << *why;
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const std::vector<float> w = replay_weights();
    hv::Buffer wb = upload(ctx, std::span<const float>(w));
    hv::Buffer xb = upload(ctx, std::span<const float>(replay_input(0)), hv::MemoryUsage::HostCached);
    hv::Ops ops(ctx);
    hv::Stream s(ctx);
    record_replay_chain(ops, s, xb, wb, 8);
    s.submit_and_wait();
    s.replay();  // a completed replay passes: the mark is re-armed and rewritten
    s.wait();
    ASSERT_TRUE(s.replayable()) << "the 8-dispatch recording should stay replayable after a completed replay";
    // The replayed command buffer wrote the same mark last time: replay() must re-arm the slot, or
    // a cancelled replay would read the previous run's mark and pass.
    s.lose_next_submission_for_testing();
    s.replay();
    expect_lost(ctx, s, xb, [&] { s.wait(); }, "the last submission", "replay");
}
