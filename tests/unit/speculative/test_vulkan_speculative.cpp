// next.md step 4 on the device: the host round-trip flags of MTP speculative decoding, run by the
// Speculator over the Vulkan backend on the tiny f32 model.
//
//   SpecConfig::device_hidden  (HALO_MTP_DEVICE_HIDDEN)  the MTP hidden stays on the device between depths
//   SpecConfig::chain          (HALO_MTP_CHAIN)          every draft depth in one submit (mtp_draft_chain)
//   Qwen35Options::reuse_streams (HALO_STREAM_REUSE)     pooled backend streams instead of one per forward
//
// and next.md step 6, Qwen35Options::fuse_gemv (HALO_FUSE_GEMV): gate|up, beta|alpha and q|k|v
// loaded row-concatenated as one gemv each. Every W row is reduced by its own workgroup in a fixed
// order, so fused rows must equal the separate gemvs' bit for bit, at R == 1 (decode, one fused
// dispatch for qkv) and R > 1 (prefill / MTP verify, row slices of the fused buffer).
//
// And next.md step 5, SpecConfig::tree (HALO_MTP_TREE): the verify forward carries [x, d1..dk, d1']
// with d1' a second child of x, attended through attention_tree.comp (virtual keys in plain-decode
// order), and a kept runner-up moves its KV row and GDN ring slot into place. Greedy output and
// the committed state must equal plain decoding exactly, whichever branch wins.
//
// And next.md step 2, Qwen35Options::mtp_draft_vocab (HALO_MTP_DRAFT_VOCAB): an Argmax MTP step
// scores only the first N token rows of the MTP head. Each draft must be exactly the argmax of the
// full head's logits over [0, min(N, valid_vocab)) (lowest index on ties), a Full step must still get
// the whole head, and the chained drafts must equal the per-depth path's under the same N.
//
// None of them may change what greedy decoding emits: with each flag (and combined), for k = 1..3,
// the drafts of every tick must equal the per-depth host path's drafts bit for bit, the emitted
// tokens must equal plain greedy decoding (MTP off), and the sequence state (trunk KV, GDN state,
// carried hidden, MTP KV after a flush) must equal the plain sequence's exactly.
//
// On this random tiny model the real MTP almost never agrees with the trunk, so acceptance stays
// near 0 and the drafts themselves carry the signal: a wrong device hidden or a wrong chained
// embedding lookup changes depth >= 2 drafts, which the per-tick draft comparison catches.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <unistd.h>

#include "backend/vulkan_adapter.h"
#include "chain_verify_case.h"
#include "halo/backend/backend.h"
#include "halo/kv_cache/paged_kv.h"
#include "halo/models/qwen35.h"
#include "halo/speculative/speculative.h"
#include "models/tiny_golden.h"
#include "vulkan/vk_test_util.h"

namespace hb = halo::backend;
namespace hm = halo::models;
using halo::kv_cache::KvPool;
using halo::speculative::GateMode;
using halo::speculative::kDeviceFlushChunks;
using halo::speculative::SpecConfig;
using halo::speculative::Speculator;
using halo::speculative::StepRequest;
using halo::speculative::Tick;
using halo::state::SequenceState;
using halo::vulkan::test::op_timings_profile;
using halo::vulkan::test::Profile;

namespace {

using Toks = std::vector<std::int32_t>;
constexpr std::size_t k_blocks = 512;
constexpr std::size_t k_slots = 4;  // k + 1 GDN slots for k <= 3
constexpr std::size_t k_tokens = 16;

/// The tiny model over one Vulkan backend, with its own pools.
struct VkModel {
    std::unique_ptr<hb::Backend> be;
    std::unique_ptr<hm::Qwen35> model;
    std::unique_ptr<KvPool> kv_pool, mtp_pool;

    VkModel(const std::shared_ptr<halo::vulkan::Context>& ctx, const halo::model::NormalizedModel& nm, bool reuse)
        : VkModel(ctx, nm, hm::Qwen35Options{.reuse_streams = reuse, .fuse_gemv = "", .mtp_draft_vocab = 0}) {}
    VkModel(const std::shared_ptr<halo::vulkan::Context>& ctx, const halo::model::NormalizedModel& nm, const hm::Qwen35Options& o,
            const hb::VulkanBackendOptions& bo = {})
        : be(hb::make_vulkan_backend(ctx, bo)) {
        model = std::make_unique<hm::Qwen35>(nm, *be, o);
        kv_pool = std::make_unique<KvPool>(model->kv_layout(), k_blocks);
        mtp_pool = std::make_unique<KvPool>(model->mtp_kv_layout(), k_blocks);
    }
    [[nodiscard]] std::unique_ptr<SequenceState> seq(std::size_t slots = k_slots) const {
        return std::make_unique<SequenceState>(*kv_pool, mtp_pool.get(), model->gdn_shape(), slots);
    }
    [[nodiscard]] Speculator spec(GateMode mode, bool device_hidden, bool chain) const {
        SpecConfig c;
        c.max_draft = 3;
        c.gate.mode = mode;
        c.device_hidden = device_hidden;
        c.chain = chain;
        return Speculator(*model, c);
    }
    /// Tree verification on (next.md step 5); the sequence needs max_draft + 2 GDN slots for the leaf.
    /// chain stays off explicitly: HALO_MTP_CHAIN drafts yield no runner-up, so tree_ok refuses them.
    [[nodiscard]] Speculator spec_tree(std::size_t max_draft, bool device_hidden) const {
        SpecConfig c;
        c.max_draft = max_draft;
        c.gate.mode = GateMode::Always;
        c.device_hidden = device_hidden;
        c.chain = false;
        c.tree = true;
        return Speculator(*model, c);
    }
};

struct Flags {
    const char* name;
    bool device_hidden;
    bool chain;
};
constexpr Flags k_host{"host per-depth", false, false};
constexpr Flags k_variants[] = {{"device_hidden", true, false}, {"chain", false, true}, {"chain+device_hidden", true, true}};

/// Emitted tokens plus the drafts each tick verified, in order.
struct SpecRun {
    Toks tokens;
    std::vector<Toks> drafts;
};

Tick step1(Speculator& sp, const StepRequest& r) {
    Tick t;
    sp.step(std::span(&r, 1), t);
    return t;
}

/// Greedy generation of n tokens (the first from the prefill), k drafts per tick.
SpecRun generate(Speculator& sp, SequenceState& s, std::span<const std::int32_t> prompt, std::size_t n, std::size_t k) {
    SpecRun run;
    StepRequest pre;
    pre.seq = &s;
    pre.prefill = prompt;
    run.tokens = step1(sp, pre).out.at(0).tokens;
    while (run.tokens.size() < n) {
        StepRequest r;
        r.seq = &s;
        r.token = run.tokens.back();
        r.max_draft = k;
        r.max_emit = n - run.tokens.size();
        const Tick t = step1(sp, r);
        if (t.out.at(0).tokens.empty()) {
            ADD_FAILURE() << "tick " << run.drafts.size() << " emitted no token";
            break;
        }
        run.drafts.push_back(t.out[0].drafts);
        run.tokens.insert(run.tokens.end(), t.out[0].tokens.begin(), t.out[0].tokens.end());
    }
    return run;
}

/// Plain decode of `toks` one at a time (the reference history); returns the argmaxes.
Toks feed_plain(Speculator& sp, SequenceState& s, std::span<const std::int32_t> toks) {
    Toks out;
    for (const std::int32_t t : toks) {
        StepRequest r;
        r.seq = &s;
        r.token = t;
        out.push_back(step1(sp, r).out.at(0).tokens.at(0));
    }
    return out;
}

/// Prefill `p` (the first generated token is discarded: the caller already knows it).
void prefill(Speculator& sp, SequenceState& s, std::span<const std::int32_t> p) {
    StepRequest r;
    r.seq = &s;
    r.prefill = p;
    (void)step1(sp, r);
}

/// The sequence's K and V rows [0, length) of every layer. The pool is device-resident on Vulkan,
/// so this reads the logical block-major image (KvPool::read_all: block, then layer, then K|V,
/// then the block's token rows) through the sequence's block table.
std::vector<float> dump_kv(const halo::kv_cache::SequenceKv& kv) {
    const std::vector<float> image = kv.pool().read_all();
    const auto& l = kv.pool().layout();
    const std::size_t block_floats = 2 * l.n_layers * l.block_tokens * l.kv_dim;
    EXPECT_EQ(image.size(), block_floats * kv.pool().total_blocks()) << "unexpected fp32 KV image size";
    std::vector<float> out;
    for (std::size_t layer = 0; layer < l.n_layers; ++layer) {
        for (std::size_t half = 0; half < 2; ++half) {  // 0 = K, 1 = V
            for (std::size_t r = 0; r < kv.length(); ++r) {
                const auto block = static_cast<std::size_t>(kv.blocks()[r / l.block_tokens]);
                const std::size_t at = block * block_floats + (layer * 2 + half) * l.block_tokens * l.kv_dim + (r % l.block_tokens) * l.kv_dim;
                if (at + l.kv_dim > image.size()) {
                    ADD_FAILURE() << "KV row " << r << " of layer " << layer << " lies outside the pool image";
                    return out;
                }
                out.insert(out.end(), image.begin() + static_cast<std::ptrdiff_t>(at),
                           image.begin() + static_cast<std::ptrdiff_t>(at + l.kv_dim));
            }
        }
    }
    return out;
}

/// Bitwise equality of two sequences' state; each side's MTP queue is flushed by its own speculator.
void expect_same_state(Speculator& sa, SequenceState& a, Speculator& sb, SequenceState& b, const std::string& what) {
    SequenceState* pa[] = {&a};
    SequenceState* pb[] = {&b};
    sa.flush_mtp(pa);
    sb.flush_mtp(pb);
    EXPECT_EQ(a.length(), b.length()) << what << ": sequence length";
    EXPECT_TRUE(dump_kv(a.kv) == dump_kv(b.kv)) << what << ": trunk KV rows differ from the reference";
    EXPECT_TRUE(a.gdn.snapshot().data == b.gdn.snapshot().data) << what << ": GDN recurrent/conv state differs";
    EXPECT_TRUE(a.last_hidden == b.last_hidden) << what << ": carried trunk hidden differs";
    if (!a.mtp_kv) GTEST_FAIL() << what << ": the subject sequence has no MTP KV";
    if (!b.mtp_kv) GTEST_FAIL() << what << ": the reference sequence has no MTP KV";
    EXPECT_EQ(a.mtp_kv->length(), b.mtp_kv->length()) << what << ": MTP KV length";
    EXPECT_TRUE(dump_kv(*a.mtp_kv) == dump_kv(*b.mtp_kv)) << what << ": MTP KV rows differ from the reference";
}

std::string str(const Toks& t) {
    std::string s = "[";
    for (std::size_t i = 0; i < t.size(); ++i) s += (i ? " " : "") + std::to_string(t[i]);
    return s + "]";
}

/// First tick whose drafts differ, or -1.
std::ptrdiff_t first_draft_diff(const std::vector<Toks>& a, const std::vector<Toks>& b) {
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        if (a[i] != b[i]) return static_cast<std::ptrdiff_t>(i);
    return a.size() == b.size() ? -1 : static_cast<std::ptrdiff_t>(std::min(a.size(), b.size()));
}

class VulkanSpec : public ::testing::Test {
protected:
    void SetUp() override {
        golden_ = halo::test::Golden::load();
        if (!golden_) GTEST_SKIP() << "golden data missing under " << halo::test::tiny_dir();
        const auto p = halo::test::tiny_dir() / "tiny-f32.gguf";
        if (!std::filesystem::exists(p)) GTEST_SKIP() << "tiny model missing: " << p;
        nm_ = std::make_unique<halo::model::NormalizedModel>(halo::model::NormalizedModel::load(p));
    }
    [[nodiscard]] Toks prompt(const char* p) const {
        if (!golden_) throw std::logic_error(std::string("VulkanSpec::prompt(\"") + p + "\"): golden data not loaded");
        return golden_->i32(std::string(p) + ".tokens");
    }

    std::optional<halo::test::Golden> golden_;
    std::unique_ptr<halo::model::NormalizedModel> nm_;
};

}  // namespace

// The per-depth host path is the reference; each flag must reproduce its drafts and plain greedy exactly.
TEST_F(VulkanSpec, DeviceHiddenAndChainedDraftsEqualTheHostPathAndPlainGreedy) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    ASSERT_TRUE(vk.model->has_mtp()) << "tiny-f32.gguf has no MTP head";
    ASSERT_TRUE(vk.be->limits().lm_head_ids) << "the Vulkan backend must support device token ids, or chain silently falls back";
    ASSERT_FALSE(vk.model->reuse_streams());
    for (const char* p : {"p0", "p1", "p2"}) {
        SCOPED_TRACE(p);
        const Toks pr = prompt(p);
        auto off = vk.spec(GateMode::Off, false, false);
        auto so = vk.seq();
        const SpecRun plain = generate(off, *so, pr, k_tokens, 0);
        ASSERT_EQ(plain.tokens.size(), k_tokens);
        for (std::size_t k = 1; k <= 3; ++k) {
            SCOPED_TRACE("k=" + std::to_string(k));
            auto host = vk.spec(GateMode::Always, k_host.device_hidden, k_host.chain);
            ASSERT_FALSE(*host.config().chain || *host.config().device_hidden) << "explicit false must override the env";
            auto sh = vk.seq();
            const SpecRun ref = generate(host, *sh, pr, k_tokens, k);
            EXPECT_EQ(ref.tokens, plain.tokens) << "host-path MTP greedy " << str(ref.tokens) << " != plain " << str(plain.tokens);
            EXPECT_GT(host.metrics().drafted, 0u) << "MTP drafting never ran";
            expect_same_state(host, *sh, off, *so, std::string(k_host.name));
            for (const Flags& f : k_variants) {
                SCOPED_TRACE(f.name);
                auto sp = vk.spec(GateMode::Always, f.device_hidden, f.chain);
                ASSERT_EQ(*sp.config().chain, f.chain);
                ASSERT_EQ(*sp.config().device_hidden, f.device_hidden);
                auto s = vk.seq();
                const SpecRun got = generate(sp, *s, pr, k_tokens, k);
                EXPECT_EQ(got.tokens, plain.tokens) << f.name << " greedy " << str(got.tokens) << " != plain " << str(plain.tokens);
                const auto d = first_draft_diff(got.drafts, ref.drafts);
                EXPECT_EQ(d, -1) << f.name << ": drafts of tick " << d << " differ from the host path: got "
                                 << (d >= 0 && std::size_t(d) < got.drafts.size() ? str(got.drafts[d]) : "<none>") << ", host "
                                 << (d >= 0 && std::size_t(d) < ref.drafts.size() ? str(ref.drafts[d]) : "<none>");
                EXPECT_EQ(sp.metrics().drafted, host.metrics().drafted) << f.name << ": drafted count";
                expect_same_state(sp, *s, off, *so, f.name);
            }
            std::printf("[%s k=%zu] ticks %zu, drafted %llu, accepted %llu\n", p, k, ref.drafts.size(),
                        static_cast<unsigned long long>(host.metrics().drafted),
                        static_cast<unsigned long long>(host.metrics().accepted));
        }
    }
}

// Pooled streams (one model, many forwards reusing the same command pools, fences and descriptor
// pools) must give the same tokens, drafts and state as a model that creates a stream per forward.
TEST_F(VulkanSpec, StreamReuseIsBitwiseNeutral) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel fresh(ctx, *nm_, /*reuse=*/false);
    const VkModel pooled(ctx, *nm_, /*reuse=*/true);
    ASSERT_TRUE(pooled.model->reuse_streams()) << "Qwen35Options::reuse_streams = true was not applied";
    ASSERT_FALSE(fresh.model->reuse_streams()) << "Qwen35Options::reuse_streams = false must override HALO_STREAM_REUSE";
    for (const char* p : {"p0", "p1", "p2"}) {
        SCOPED_TRACE(p);
        const Toks pr = prompt(p);
        for (const Flags& f : {k_host, k_variants[2]}) {
            for (const std::size_t k : {std::size_t{0}, std::size_t{3}}) {
                SCOPED_TRACE(std::string(f.name) + " k=" + std::to_string(k));
                const GateMode mode = k == 0 ? GateMode::Off : GateMode::Always;
                auto sf = fresh.spec(mode, f.device_hidden, f.chain);
                auto sp = pooled.spec(mode, f.device_hidden, f.chain);
                auto qf = fresh.seq();
                auto qp = pooled.seq();
                const SpecRun a = generate(sf, *qf, pr, k_tokens, k);
                const SpecRun b = generate(sp, *qp, pr, k_tokens, k);
                EXPECT_EQ(b.tokens, a.tokens) << "pooled " << str(b.tokens) << " != fresh " << str(a.tokens);
                const auto d = first_draft_diff(b.drafts, a.drafts);
                EXPECT_EQ(d, -1) << "pooled drafts of tick " << d << " differ from fresh streams";
                expect_same_state(sp, *qp, sf, *qf, "pooled vs fresh");
            }
        }
    }
}

// next.md step 4 slice 3: trunk forwards recorded in the replay forms (Qwen35Options::replay_form: RoPE over the
// indexed table sized to the block-table capacity, KV write start / attention length / GDN and conv ring live slot
// read from step-import words on the device, each with its status word) must give the same tokens, drafts and
// sequence state as the plain forms: plain decode (R = 1), MTP verify forwards (R = 4) on the per-depth and the
// chained draft paths, and tree verification (tree rows keep the plain attention and GDN leaf ring).
TEST_F(VulkanSpec, ReplayFormForwardsAreBitwiseThePlainForms) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel replay(ctx, *nm_,
                         hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true});
    ASSERT_TRUE(replay.model->replay_form()) << "Qwen35Options::replay_form = true was not applied";
    ASSERT_FALSE(plain.model->replay_form());
    for (const char* p : {"p0", "p1", "p2"}) {
        SCOPED_TRACE(p);
        const Toks pr = prompt(p);
        for (const Flags& f : {k_host, k_variants[1]}) {
            for (const std::size_t k : {std::size_t{0}, std::size_t{3}}) {
                SCOPED_TRACE(std::string(f.name) + " k=" + std::to_string(k));
                const GateMode mode = k == 0 ? GateMode::Off : GateMode::Always;
                auto sa = plain.spec(mode, f.device_hidden, f.chain);
                auto sb = replay.spec(mode, f.device_hidden, f.chain);
                auto qa = plain.seq();
                auto qb = replay.seq();
                const SpecRun a = generate(sa, *qa, pr, k_tokens, k);
                const SpecRun b = generate(sb, *qb, pr, k_tokens, k);
                ASSERT_EQ(a.tokens.size(), k_tokens);
                EXPECT_EQ(b.tokens, a.tokens) << "replay form " << str(b.tokens) << " != plain form " << str(a.tokens);
                const auto d = first_draft_diff(b.drafts, a.drafts);
                EXPECT_EQ(d, -1) << "replay-form drafts of tick " << d << " differ from the plain form";
                expect_same_state(sb, *qb, sa, *qa, "replay form vs plain form");
            }
        }
        SCOPED_TRACE("tree k=2");
        auto ta = plain.spec_tree(2, false);
        auto tb = replay.spec_tree(2, false);
        auto qa = plain.seq(4);
        auto qb = replay.seq(4);
        const SpecRun a = generate(ta, *qa, pr, k_tokens, 2);
        const SpecRun b = generate(tb, *qb, pr, k_tokens, 2);
        EXPECT_GT(tb.metrics().tree_steps, 0u) << "no tick verified a tree (tree_ok refused?)";
        EXPECT_EQ(b.tokens, a.tokens) << "tree, replay form " << str(b.tokens) << " != plain form " << str(a.tokens);
        const auto d = first_draft_diff(b.drafts, a.drafts);
        EXPECT_EQ(d, -1) << "tree: replay-form drafts of tick " << d << " differ from the plain form";
        expect_same_state(tb, *qb, ta, *qa, "tree: replay form vs plain form");
    }
}

// next.md step 4 slice 3b: Qwen35Options::replay_decode keeps the recording of a plain decode step (R = 1) and
// replays it with the token, position and ring live words rewritten in place while the sequence and its block
// table hold, re-recording otherwise. Every step must give the plain model's argmax token and logit bits and
// StepResult::cost, and the sequences end with the same KV rows and GDN state: one sequence decoding 64 tokens
// (its table grows past four 16-row blocks, 3 -> 4 without moving the block vector), two sequences alternating (every step re-records), a want_hidden
// decode step in between (another shape: it records, and so does the next plain step), then the first sequence again
// (its kept recording replays once more).
TEST_F(VulkanSpec, ReplayedDecodeStepsAreBitwiseThePlainForward) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    ASSERT_TRUE(rep.model->replay_decode()) << "Qwen35Options::replay_decode = true was not applied";
    ASSERT_FALSE(plain.model->replay_decode());
    auto pa = plain.seq(), pb = plain.seq(), ra = rep.seq(), rb = rep.seq();
    struct Drop {  // the kept recording binds ra / rb: drop it before they go, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    const auto step = [](SequenceState& q, std::span<const std::int32_t> toks, std::span<const std::size_t> rows, bool prefill,
                         bool hidden) {
        hm::SeqStep s;
        s.tokens = toks;
        s.kv = &q.kv;
        s.gdn = &q.gdn;
        s.logit_rows = rows;
        s.logits = hm::LogitsMode::Argmax;
        s.prefill = prefill;
        s.want_hidden = hidden;
        return s;
    };
    std::int32_t next_a = 0, next_b = 0;
    std::size_t decode_steps = 0, n_step = 0;
    // One forward on both models; checks they agree and returns the plain model's argmax.
    const auto both = [&](SequenceState& qp, SequenceState& qr, std::span<const std::int32_t> toks, bool prefill, bool hidden) {
        SCOPED_TRACE("forward " + std::to_string(n_step++) + " at length " + std::to_string(qp.length()));
        const std::array<std::size_t, 1> row{toks.size() - 1};
        hm::StepResult op, orr;
        plain.model->forward(std::vector{step(qp, toks, row, prefill, hidden)}, op);
        rep.model->forward(std::vector{step(qr, toks, row, prefill, hidden)}, orr);
        if (!prefill) ++decode_steps;  // every decode step, want_hidden too, goes through the kept recording
        const auto& a = op.seqs.at(0).argmax.at(0);
        const auto& b = orr.seqs.at(0).argmax.at(0);
        EXPECT_EQ(b.index, a.index) << "argmax token, replay_decode vs plain";
        EXPECT_EQ(std::bit_cast<std::uint32_t>(b.value), std::bit_cast<std::uint32_t>(a.value))
            << "argmax logit bits, replay_decode " << b.value << " vs plain " << a.value;
        EXPECT_EQ(orr.cost.kv_bytes, op.cost.kv_bytes) << "StepResult::cost.kv_bytes";
        EXPECT_EQ(orr.cost.activation_bytes, op.cost.activation_bytes) << "StepResult::cost.activation_bytes";
        EXPECT_EQ(orr.cost.total(), op.cost.total()) << "StepResult::cost.total()";
        EXPECT_EQ(orr.cost.weight_passes, op.cost.weight_passes) << "StepResult::cost.weight_passes";
        EXPECT_EQ(orr.seqs[0].hidden.size(), op.seqs[0].hidden.size()) << "want_hidden rows";
        EXPECT_TRUE(orr.seqs[0].hidden == op.seqs[0].hidden) << "the hidden rows differ from the plain model's";
        return a.index;
    };
    const auto decode = [&](SequenceState& qp, SequenceState& qr, std::int32_t& tok, bool hidden = false) {
        const std::array<std::int32_t, 1> t{tok};
        tok = both(qp, qr, t, false, hidden);
    };
    const Toks p0 = prompt("p0"), p1 = prompt("p1");
    next_a = both(*pa, *ra, p0, true, false);
    next_b = both(*pb, *rb, p1, true, false);
    // 64 steps: the table grows to 4+ blocks, and 3 -> 4 keeps the vector's storage (only its size tells).
    for (int i = 0; i < 64; ++i) decode(*pa, *ra, next_a);
    const hm::ReplayStats lone = rep.model->replay_stats();
    EXPECT_GE(lone.replayed, 50u) << "a lone sequence's decode steps should mostly replay; recorded " << lone.recorded;
    for (int i = 0; i < 5; ++i) {
        decode(*pb, *rb, next_b);
        decode(*pa, *ra, next_a);
    }
    decode(*pa, *ra, next_a, /*hidden=*/true);  // a new shape (want_hidden): records, hidden rows downloaded
    const hm::ReplayStats hid = rep.model->replay_stats();
    decode(*pa, *ra, next_a, /*hidden=*/true);  // the same shape: replays, its hidden rows written again
    EXPECT_EQ(rep.model->replay_stats().replayed, hid.replayed + 1) << "a second want_hidden decode step should replay";
    for (int i = 0; i < 6; ++i) decode(*pa, *ra, next_a);
    const hm::ReplayStats st = rep.model->replay_stats();
    EXPECT_EQ(st.recorded + st.replayed, decode_steps) << "every plain decode step goes through the kept recording";
    EXPECT_GE(st.replayed, lone.replayed + 5) << "the steps after the alternation and the hidden steps should replay";
    EXPECT_EQ(plain.model->replay_stats().recorded + plain.model->replay_stats().replayed, 0u);
    EXPECT_TRUE(st.kept) << "the last decode step's recording must be kept";
    EXPECT_FALSE(plain.model->replay_stats().kept) << "replay_decode off keeps nothing";
    rep.model->drop_replays(&rb->kv);
    EXPECT_TRUE(rep.model->replay_stats().kept) << "drop_replays(other sequence) must keep sequence a's recording";
    rep.model->drop_replays(&ra->kv);
    EXPECT_FALSE(rep.model->replay_stats().kept) << "drop_replays(its sequence) must free the kept recording";
    for (const auto& [p, r, name] : {std::tuple{pa.get(), ra.get(), "a"}, std::tuple{pb.get(), rb.get(), "b"}}) {
        SCOPED_TRACE(std::string("sequence ") + name);
        EXPECT_EQ(r->length(), p->length());
        EXPECT_EQ(r->gdn.live(), p->gdn.live()) << "GDN ring live slot";
        EXPECT_TRUE(dump_kv(r->kv) == dump_kv(p->kv)) << "trunk KV rows differ from the plain model's";
        EXPECT_TRUE(r->gdn.snapshot().data == p->gdn.snapshot().data) << "GDN recurrent/conv state differs";
    }
}

// The kept recording binds the sequence's GDN slab: a GdnState destroyed without drop_replays() and a new one built
// at the same address (beside the same SequenceKv, cleared, so even its block table keeps its storage) must not
// replay the old recording, which would read and write the freed slab. Its first decode step records afresh, and
// the new sequence matches the plain model.
TEST_F(VulkanSpec, ReplayedDecodeNeverRunsOnANewStateAtAnOldAddress) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    halo::kv_cache::SequenceKv kv(*rep.kv_pool);
    std::optional<halo::state::GdnState> gdn;  // emplace() twice: the second state lives at the first one's address
    struct Drop {  // declared after kv and gdn: runs before they go
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    const auto fwd = [](const hm::Qwen35& m, halo::kv_cache::SequenceKv& k, halo::state::GdnState& g,
                        std::span<const std::int32_t> toks) {
        const std::array<std::size_t, 1> row{toks.size() - 1};
        hm::SeqStep s;
        s.tokens = toks;
        s.kv = &k;
        s.gdn = &g;
        s.logit_rows = row;
        s.prefill = toks.size() > 1;
        hm::StepResult o;
        m.forward(std::vector{s}, o);
        return o.seqs.at(0).argmax.at(0).index;
    };
    // Prefill p0, then n decode steps; returns the decoded tokens.
    const auto run = [&](const hm::Qwen35& m, halo::kv_cache::SequenceKv& k, halo::state::GdnState& g, std::size_t n) {
        std::int32_t tok = fwd(m, k, g, prompt("p0"));
        Toks out;
        for (std::size_t i = 0; i < n; ++i) {
            const std::array<std::int32_t, 1> t{tok};
            tok = fwd(m, k, g, t);
            out.push_back(tok);
        }
        return out;
    };
    constexpr std::size_t n = 3;
    gdn.emplace(rep.model->gdn_shape(), k_slots);
    const halo::state::GdnState* first = &*gdn;
    const std::uint64_t first_id = gdn->storage_id();
    (void)run(*rep.model, kv, *gdn, n);
    const hm::ReplayStats before = rep.model->replay_stats();
    ASSERT_GT(before.replayed, 0u) << "the first state's decode steps should replay";
    const auto* table = kv.blocks().data();
    const std::size_t n_table = kv.blocks().size();
    kv.clear();    // keeps the block vector's storage
    gdn.reset();   // no drop_replays(): the kept recording still binds the destroyed slab
    gdn.emplace(rep.model->gdn_shape(), k_slots);
    ASSERT_EQ(&*gdn, first) << "std::optional reuses its storage";
    EXPECT_NE(gdn->storage_id(), first_id) << "a new GdnState must get a new storage id";
    const Toks got = run(*rep.model, kv, *gdn, n);
    ASSERT_EQ(kv.blocks().data(), table) << "the cleared SequenceKv should reuse its block vector (else this test proves less)";
    ASSERT_EQ(kv.blocks().size(), n_table) << "the same prompt and steps should use as many blocks";
    EXPECT_GT(rep.model->replay_stats().recorded, before.recorded)
        << "the new state's first decode step must record, not replay the recording bound to the old slab";
    auto ref = plain.seq();
    const Toks want = run(*plain.model, ref->kv, ref->gdn, n);
    EXPECT_EQ(got, want) << "the new state at the old address " << str(got) << " != plain " << str(want);
    EXPECT_TRUE(gdn->snapshot().data == ref->gdn.snapshot().data) << "GDN state of the new sequence";
    EXPECT_TRUE(dump_kv(kv) == dump_kv(ref->kv)) << "trunk KV rows of the new sequence";
}

// next.md step 4 slice 3d: with per-depth MTP drafting (the default, HALO_MTP_CHAIN off) every tick verifies through
// forward() with R = k + 1 rows, k + 1 GDN rollback slots, the argmax of every row and the hidden rows the MTP
// drafts from. replay_decode keeps that verify recording and replays it with the k + 1 token / position words and the
// ring live word rewritten. Tick by tick the Speculator over the replaying model must emit the plain model's
// tokens and drafts with the same measured StepCost, end with the same trunk KV, GDN state, carried hidden and MTP KV,
// and most verify steps must replay (the sequence's 16-row blocks grow every few ticks, which re-records).
TEST_F(VulkanSpec, ReplayedVerifyStepsAreBitwiseThePlainSpeculator) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    constexpr std::size_t n_tokens = 48;
    for (const char* p : {"p0", "p1"}) {
        for (const Flags& f : {k_host, k_variants[0]}) {
            for (const std::size_t k : {std::size_t{1}, std::size_t{3}}) {
                SCOPED_TRACE(std::string(p) + " " + f.name + " k=" + std::to_string(k));
                auto sa = plain.spec(GateMode::Always, f.device_hidden, /*chain=*/false);
                auto sb = rep.spec(GateMode::Always, f.device_hidden, /*chain=*/false);
                auto qa = plain.seq();
                auto qb = rep.seq();
                struct Drop {  // the kept recording binds qb: drop it before qb goes, even on an early return
                    const hm::Qwen35& m;
                    ~Drop() { m.drop_replays(); }
                } const drop{*rep.model};
                const hm::ReplayStats before = rep.model->replay_stats();
                const Toks pr = prompt(p);
                StepRequest pre;
                pre.prefill = pr;
                pre.seq = qa.get();
                Toks ta = step1(sa, pre).out.at(0).tokens;
                pre.seq = qb.get();
                const Toks tb = step1(sb, pre).out.at(0).tokens;
                ASSERT_EQ(tb, ta) << "prefill token";
                std::size_t ticks = 0;
                while (ta.size() < n_tokens) {
                    StepRequest r;
                    r.token = ta.back();
                    r.max_draft = k;
                    r.max_emit = n_tokens - ta.size();
                    r.seq = qa.get();
                    const Tick a = step1(sa, r);
                    r.seq = qb.get();
                    const Tick b = step1(sb, r);
                    SCOPED_TRACE("tick " + std::to_string(ticks) + " at length " + std::to_string(qa->length()));
                    ASSERT_FALSE(a.out.at(0).tokens.empty()) << "the plain speculator emitted no token";
                    EXPECT_EQ(b.out.at(0).drafts, a.out[0].drafts) << "drafts, replay_decode vs plain";
                    ASSERT_EQ(b.out[0].tokens, a.out[0].tokens)
                        << "emitted tokens, replay_decode " << str(b.out[0].tokens) << " vs plain " << str(a.out[0].tokens);
                    const hm::StepCost& ca = sa.metrics().last_cost;
                    const hm::StepCost& cb = sb.metrics().last_cost;
                    EXPECT_EQ(cb.kv_bytes, ca.kv_bytes) << "tick StepCost::kv_bytes";
                    EXPECT_EQ(cb.activation_bytes, ca.activation_bytes) << "tick StepCost::activation_bytes";
                    EXPECT_EQ(cb.total(), ca.total()) << "tick StepCost::total()";
                    ta.insert(ta.end(), a.out[0].tokens.begin(), a.out[0].tokens.end());
                    ++ticks;
                }
                const hm::ReplayStats st = rep.model->replay_stats();
                const std::uint64_t rec = st.recorded - before.recorded, played = st.replayed - before.replayed;
                EXPECT_EQ(rec + played, ticks) << "every tick's verify forward goes through the kept recording";
                EXPECT_GE(played * 2, ticks) << "most verify steps should replay: " << played << " of " << ticks
                                              << " (recorded " << rec << ")";
                // Every per-depth draft goes through the kept MTP recordings: host hidden (slice 3d-ii-b) and the
                // device-hidden depths (slice 3f).
                const std::uint64_t mrec = st.mtp_recorded - before.mtp_recorded, mplayed = st.mtp_replayed - before.mtp_replayed;
                EXPECT_GE(mrec + mplayed, ticks) << "every tick drafts through the kept MTP recording at least once";
                if (k > 1) EXPECT_GT(mrec + mplayed, ticks) << "the deeper drafts go through the kept MTP recordings too";
                EXPECT_GT(mplayed, 0u) << "some MTP drafts should replay (recorded " << mrec << ")";
                expect_same_state(sb, *qb, sa, *qa, "replayed verify vs plain");
            }
        }
    }
    EXPECT_EQ(plain.model->replay_stats().recorded + plain.model->replay_stats().replayed, 0u);
    EXPECT_EQ(plain.model->replay_stats().mtp_recorded + plain.model->replay_stats().mtp_replayed, 0u);
}

// next.md step 4 slice 3d at the forward level, where every row counts (the tiny model's MTP drafts are almost
// always rejected, so the Speculator test above never reads rows 1..k): verify-shaped forwards (k + 1 linear rows,
// Argmax of every row, hidden rows) through the replaying model, then the Speculator's commit (KV truncated to the
// kept rows, GDN ring live moved by commit_rows_kept). Rows 1..k carry varying tokens, the kept count cycles, and
// the shape changes now and then (R = 2 with and without rollback slots, R = 4 without them, no hidden rows), each of
// which must re-record. Every row's argmax token and logit bits, the hidden rows and StepResult::cost must equal
// the plain model's, the sequences must end with the same KV rows and GDN state, and the repeated shapes replay.
TEST_F(VulkanSpec, ReplayedVerifyForwardsAreBitwiseThePlainForwardOnEveryRow) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    auto qp = plain.seq(), qr = rep.seq();
    struct Drop {  // the kept recording binds qr: drop it before qr goes, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    const auto vocab = static_cast<std::int32_t>(plain.model->n_vocab());
    struct Shape {
        std::size_t rows, slots;
        bool hidden;
    };
    // Mostly R = 4 verify steps; the others are each a different kept shape.
    const auto shape_of = [](std::size_t i) {
        switch (i % 12) {
            case 5: return Shape{2, 2, true};
            case 6: return Shape{2, 0, true};
            case 7: return Shape{4, 0, true};  // only the row count changes
            case 9: return Shape{4, 4, false};
            default: return Shape{4, 4, true};
        }
    };
    const Toks pr = prompt("p0");
    std::int32_t next = 0;
    {
        const std::array<std::size_t, 1> last{pr.size() - 1};
        hm::SeqStep s;
        s.tokens = pr;
        s.logit_rows = last;
        s.prefill = true;
        hm::StepResult op, orr;
        s.kv = &qp->kv;
        s.gdn = &qp->gdn;
        plain.model->forward(std::vector{s}, op);
        s.kv = &qr->kv;
        s.gdn = &qr->gdn;
        rep.model->forward(std::vector{s}, orr);
        next = op.seqs.at(0).argmax.at(0).index;
        ASSERT_EQ(orr.seqs.at(0).argmax.at(0).index, next) << "prefill argmax";
    }
    const hm::ReplayStats before = rep.model->replay_stats();
    constexpr std::size_t n_steps = 36;
    for (std::size_t i = 0; i < n_steps; ++i) {
        const Shape sh = shape_of(i);
        SCOPED_TRACE("verify step " + std::to_string(i) + " (R " + std::to_string(sh.rows) + ", slots " +
                     std::to_string(sh.slots) + (sh.hidden ? ", hidden" : "") + ") at length " + std::to_string(qp->length()));
        Toks toks{next};
        for (std::size_t j = 1; j < sh.rows; ++j) {
            toks.push_back(static_cast<std::int32_t>((static_cast<std::size_t>(next) * 7 + j * 13 + i * 5) % static_cast<std::size_t>(vocab)));
        }
        std::vector<std::size_t> rows(sh.rows);
        for (std::size_t j = 0; j < sh.rows; ++j) rows[j] = j;
        hm::SeqStep s;
        s.tokens = toks;
        s.logit_rows = rows;
        s.want_hidden = sh.hidden;
        s.n_state_slots = sh.slots;
        s.gdn_path = hm::GdnPath::Recurrent;
        hm::StepResult op, orr;
        s.kv = &qp->kv;
        s.gdn = &qp->gdn;
        plain.model->forward(std::vector{s}, op);
        s.kv = &qr->kv;
        s.gdn = &qr->gdn;
        const std::uint64_t rec0 = rep.model->replay_stats().recorded;
        rep.model->forward(std::vector{s}, orr);
        if (i > 0) {
            const Shape pv = shape_of(i - 1);
            if (pv.rows != sh.rows || pv.slots != sh.slots || pv.hidden != sh.hidden) {
                EXPECT_EQ(rep.model->replay_stats().recorded, rec0 + 1) << "a new shape must re-record, not replay";
            }
        }
        ASSERT_EQ(orr.seqs.at(0).argmax.size(), op.seqs.at(0).argmax.size()) << "argmax rows";
        for (std::size_t j = 0; j < sh.rows; ++j) {
            const auto& a = op.seqs[0].argmax[j];
            const auto& b = orr.seqs[0].argmax[j];
            EXPECT_EQ(b.index, a.index) << "row " << j << " argmax token (fed " << toks[j] << ")";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(b.value), std::bit_cast<std::uint32_t>(a.value))
                << "row " << j << " argmax logit bits, replay_decode " << b.value << " vs plain " << a.value;
        }
        EXPECT_EQ(orr.seqs[0].hidden.size(), op.seqs[0].hidden.size()) << "hidden rows";
        EXPECT_TRUE(orr.seqs[0].hidden == op.seqs[0].hidden) << "the hidden rows differ from the plain model's";
        EXPECT_EQ(orr.cost.kv_bytes, op.cost.kv_bytes) << "StepResult::cost.kv_bytes";
        EXPECT_EQ(orr.cost.activation_bytes, op.cost.activation_bytes) << "StepResult::cost.activation_bytes";
        EXPECT_EQ(orr.cost.total(), op.cost.total()) << "StepResult::cost.total()";
        // The Speculator's commit: keep 1..R rows (cycling; every row without rollback slots), continue from the
        // last kept row's argmax.
        const std::size_t kept = sh.slots > 0 ? 1 + i % sh.rows : sh.rows;
        for (SequenceState* q : {qp.get(), qr.get()}) {
            q->kv.truncate(q->kv.length() - sh.rows + kept);
            if (sh.slots > 0) q->gdn.commit_rows_kept(sh.rows, kept);
        }
        next = op.seqs[0].argmax[kept - 1].index;
    }
    const hm::ReplayStats st = rep.model->replay_stats();
    const std::uint64_t rec = st.recorded - before.recorded, played = st.replayed - before.replayed;
    EXPECT_EQ(rec + played, n_steps) << "every verify-shaped forward goes through the kept recording";
    // Per 12 steps 6 change shape and the table grows every ~6 steps (16-row blocks): about a quarter replay.
    EXPECT_GE(played, n_steps / 6) << "the repeated R = 4 shape should replay between changes; recorded " << rec;
    EXPECT_EQ(qr->length(), qp->length());
    EXPECT_EQ(qr->gdn.live(), qp->gdn.live()) << "GDN ring live slot";
    EXPECT_TRUE(dump_kv(qr->kv) == dump_kv(qp->kv)) << "trunk KV rows differ from the plain model's";
    EXPECT_TRUE(qr->gdn.snapshot().data == qp->gdn.snapshot().data) << "GDN recurrent/conv state differs";
}

// next.md step 4 slice 3g-i: a batch of several sequences' linear decode rows (plain decode R = 1 beside MTP verify
// steps R = k + 1 with rollback slots, hidden rows on some) keeps one recording for the whole batch and replays it
// while the same sequences come in the same order with the same keys. Each key field changes alone after a
// replayable step (the batch order, one sequence's row count, rollback slots and want_hidden, the batch size both
// ways), so a key check that missed one would replay the wrong recording; tokens change every step, the verify rows
// are rolled back by a cycling count (positions and ring live slots move per sequence), and each table grows every
// 16 rows.
// Every row's argmax token and logit bits, every sequence's hidden rows, StepResult::cost and the final KV / GDN
// state of every sequence must equal the plain model's; the repeated batch must replay, and drop_replays() of any
// sequence in the kept batch frees it.
TEST_F(VulkanSpec, ReplayedBatchedDecodeStepsAreBitwiseThePlainForward) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    constexpr std::size_t n_seq = 3;
    std::array<std::unique_ptr<SequenceState>, n_seq> qp, qr;
    for (std::size_t i = 0; i < n_seq; ++i) {
        qp[i] = plain.seq();
        qr[i] = rep.seq();
    }
    struct Drop {  // the kept recording binds qr: drop it before they go, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    const auto vocab = static_cast<std::size_t>(plain.model->n_vocab());
    std::array<std::int32_t, n_seq> next{};
    {
        Toks p2 = prompt("p1");
        std::reverse(p2.begin(), p2.end());
        const std::array<Toks, n_seq> prompts{prompt("p0"), prompt("p1"), p2};
        for (std::size_t i = 0; i < n_seq; ++i) {
            const std::array<std::size_t, 1> last{prompts[i].size() - 1};
            hm::SeqStep s;
            s.tokens = prompts[i];
            s.logit_rows = last;
            s.prefill = true;
            hm::StepResult op, orr;
            s.kv = &qp[i]->kv;
            s.gdn = &qp[i]->gdn;
            plain.model->forward(std::vector{s}, op);
            s.kv = &qr[i]->kv;
            s.gdn = &qr[i]->gdn;
            rep.model->forward(std::vector{s}, orr);
            next[i] = op.seqs.at(0).argmax.at(0).index;
            ASSERT_EQ(orr.seqs.at(0).argmax.at(0).index, next[i]) << "prefill argmax of sequence " << i;
        }
    }
    struct Member {
        std::size_t seq, rows, slots;
        bool hidden;
        bool operator==(const Member&) const = default;
    };
    // Mostly [0: plain decode, 1: R = 3 verify with hidden]; five entries per 24 change one key field alone. The
    // three-sequence batch runs long enough to replay, so the two-sequence step after it meets a replayable recording
    // of more sequences than it brings (a key check that only compared the shared prefix would replay it).
    constexpr std::size_t n_main = 73;  // ends on the default batch
    const auto batch_of = [&](std::size_t i) -> std::vector<Member> {
        const Member a{0, 1, 0, false}, b{1, 3, 3, true};
        if (i >= n_main) {  // lone ticks of sequence 2 between batches of [1, 0]
            return i % 2 == 0 ? std::vector<Member>{{2, 1, 0, false}} : std::vector<Member>{b, a};
        }
        switch (i % 24) {
            case 5: return {b, a};                                  // the order alone
            case 9: return {{0, 1, 0, true}, b};                    // sequence 0's want_hidden alone
            case 13: return {a, {1, 2, 2, true}};                   // sequence 1's row count (and its slots)
            case 17: return {a, {1, 3, 0, true}};                   // sequence 1's rollback slots alone
            case 21:
            case 22:
            case 23: return {a, b, {2, 2, 2, false}};               // a third sequence joins for 3 steps (replays)
            default: return {a, b};
        }
    };
    const hm::ReplayStats before = rep.model->replay_stats();
    // Then lone and batched ticks alternate (a request joining and leaving every tick): the lone step and the batch
    // keep separate recordings, so after each has recorded both replay instead of evicting each other.
    constexpr std::size_t n_alt = 16, n_steps = n_main + n_alt;
    std::uint64_t alt_replayed = 0;
    for (std::size_t i = 0; i < n_steps; ++i) {
        const std::vector<Member> batch = batch_of(i);
        std::string what = "batched step " + std::to_string(i) + ":";
        for (const Member& m : batch) {
            what += " [seq " + std::to_string(m.seq) + " R " + std::to_string(m.rows) + " slots " + std::to_string(m.slots) +
                    (m.hidden ? " hidden" : "") + " at length " + std::to_string(qp[m.seq]->length()) + "]";
        }
        SCOPED_TRACE(what);
        std::vector<Toks> toks(batch.size());
        std::vector<std::vector<std::size_t>> rows(batch.size());
        std::vector<hm::SeqStep> sp(batch.size()), sr(batch.size());
        for (std::size_t bi = 0; bi < batch.size(); ++bi) {
            const Member& m = batch[bi];
            toks[bi].push_back(next[m.seq]);
            for (std::size_t j = 1; j < m.rows; ++j) {
                toks[bi].push_back(static_cast<std::int32_t>((static_cast<std::size_t>(next[m.seq]) * 7 + j * 13 + i * 5 + m.seq * 3) % vocab));
            }
            for (std::size_t j = 0; j < m.rows; ++j) rows[bi].push_back(j);
            for (auto* v : {&sp, &sr}) {
                hm::SeqStep& s = (*v)[bi];
                s.tokens = toks[bi];
                s.logit_rows = rows[bi];
                s.want_hidden = m.hidden;
                s.n_state_slots = m.slots;
                s.gdn_path = hm::GdnPath::Recurrent;
            }
            sp[bi].kv = &qp[m.seq]->kv;
            sp[bi].gdn = &qp[m.seq]->gdn;
            sr[bi].kv = &qr[m.seq]->kv;
            sr[bi].gdn = &qr[m.seq]->gdn;
        }
        hm::StepResult op, orr;
        plain.model->forward(sp, op);
        const hm::ReplayStats s0 = rep.model->replay_stats();
        rep.model->forward(sr, orr);
        const hm::ReplayStats s1 = rep.model->replay_stats();
        EXPECT_EQ(s1.recorded + s1.replayed, s0.recorded + s0.replayed + 1) << "the batch must go through the kept recording";
        if (i > 0 && i < n_main && batch_of(i - 1) != batch) {
            EXPECT_EQ(s1.recorded, s0.recorded + 1) << "a changed batch key must re-record, not replay";
        }
        if (i >= n_main) alt_replayed += s1.replayed - s0.replayed;
        ASSERT_EQ(orr.seqs.size(), batch.size());
        for (std::size_t bi = 0; bi < batch.size(); ++bi) {
            const Member& m = batch[bi];
            SCOPED_TRACE("sequence " + std::to_string(m.seq) + " at batch position " + std::to_string(bi));
            ASSERT_EQ(orr.seqs[bi].argmax.size(), op.seqs.at(bi).argmax.size()) << "argmax rows";
            for (std::size_t j = 0; j < m.rows; ++j) {
                const auto& a = op.seqs[bi].argmax[j];
                const auto& b = orr.seqs[bi].argmax[j];
                EXPECT_EQ(b.index, a.index) << "row " << j << " argmax token (fed " << toks[bi][j] << ")";
                EXPECT_EQ(std::bit_cast<std::uint32_t>(b.value), std::bit_cast<std::uint32_t>(a.value))
                    << "row " << j << " argmax logit bits, replay_decode " << b.value << " vs plain " << a.value;
            }
            EXPECT_EQ(orr.seqs[bi].hidden.size(), op.seqs[bi].hidden.size()) << "hidden rows";
            EXPECT_TRUE(orr.seqs[bi].hidden == op.seqs[bi].hidden) << "the hidden rows differ from the plain model's";
        }
        EXPECT_EQ(orr.cost.kv_bytes, op.cost.kv_bytes) << "StepResult::cost.kv_bytes";
        EXPECT_EQ(orr.cost.activation_bytes, op.cost.activation_bytes) << "StepResult::cost.activation_bytes";
        EXPECT_EQ(orr.cost.total(), op.cost.total()) << "StepResult::cost.total()";
        EXPECT_EQ(orr.cost.weight_passes, op.cost.weight_passes) << "StepResult::cost.weight_passes";
        // The Speculator's commit per verify sequence: keep 1..R rows (cycling per sequence), continue from the last
        // kept row's argmax; a plain decode row keeps its one row.
        for (std::size_t bi = 0; bi < batch.size(); ++bi) {
            const Member& m = batch[bi];
            const std::size_t kept = m.slots > 0 ? 1 + (i + m.seq) % m.rows : m.rows;
            for (SequenceState* q : {qp[m.seq].get(), qr[m.seq].get()}) {
                q->kv.truncate(q->kv.length() - m.rows + kept);
                if (m.slots > 0) q->gdn.commit_rows_kept(m.rows, kept);
            }
            next[m.seq] = op.seqs[bi].argmax[kept - 1].index;
        }
    }
    const hm::ReplayStats st = rep.model->replay_stats();
    const std::uint64_t rec = st.recorded - before.recorded, played = st.replayed - before.replayed;
    EXPECT_EQ(rec + played, n_steps) << "every batched decode step goes through the kept recording";
    // Per 24 steps 5 change the key and 5 step back (a key change records twice: its first recording allocates the
    // buffers whose size changed, zero-filled, so it is not replayable); the tables grow every ~8 steps.
    EXPECT_GE(played, n_steps / 6) << "the repeated batch should replay between changes; recorded " << rec;
    // 16 alternating ticks: each slot records twice at first, then a table growth now and then re-records one.
    EXPECT_GE(alt_replayed, n_alt / 2) << "alternating lone and batched ticks must replay their own recordings";
    EXPECT_TRUE(st.kept) << "the last batch's recording must be kept";
    // The kept lone recording is sequence 2's, the kept batch [1, 0].
    rep.model->drop_replays(&qr[2]->kv);
    EXPECT_TRUE(rep.model->replay_stats().kept) << "drop_replays(the lone sequence) must keep the batch's recording";
    rep.model->drop_replays(&qr[0]->kv);
    EXPECT_FALSE(rep.model->replay_stats().kept) << "drop_replays(the batch's second member) must free the batch's recording";
    for (std::size_t i = 0; i < n_seq; ++i) {
        SCOPED_TRACE("sequence " + std::to_string(i));
        EXPECT_EQ(qr[i]->length(), qp[i]->length());
        EXPECT_EQ(qr[i]->gdn.live(), qp[i]->gdn.live()) << "GDN ring live slot";
        EXPECT_TRUE(dump_kv(qr[i]->kv) == dump_kv(qp[i]->kv)) << "trunk KV rows differ from the plain model's";
        EXPECT_TRUE(qr[i]->gdn.snapshot().data == qp[i]->gdn.snapshot().data) << "GDN recurrent/conv state differs";
    }
}

// next.md step 4 slice 3d-ii-b at the forward level: per-depth MTP draft steps (one sequence, host hidden, the
// Argmax of one row) through the replaying model's kept MTP recording, against the plain model. Tokens and hidden
// rows change every step (a replay must re-read both), the MTP KV is rolled back now and then (the length word
// changes), the block table grows every 16 rows, and each key field changes alone once per cycle: the row count of
// the longer steps (2 -> 3), the logit row and first_position - length; one-row and longer steps (the depth-1 catch-up) keep separate slots, so a 2- or 3-row
// step never evicts the one-row recording; want_hidden is not in the key (the last draft depth of a tick wants no
// hidden, the ones before do), so a step without it replays the recording of one with it and must hand out no
// hidden; a Full-logits step runs the plain path and leaves the kept recordings alone. Every step's argmax token and logit bits, hidden rows and
// StepResult::cost must equal the plain model's, the MTP KV rows must match at the end, and the repeated one-row
// draft replays.
TEST_F(VulkanSpec, ReplayedMtpDraftsAreBitwiseThePlainMtpForward) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    ASSERT_TRUE(plain.model->has_mtp()) << "the tiny model needs its MTP block for this test";
    auto qp = plain.seq(), qr = rep.seq();
    struct Drop {  // the kept recordings bind qr: drop them before qr goes, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    const std::size_t E = plain.model->n_embd();
    const auto vocab = static_cast<std::size_t>(plain.model->n_vocab());
    struct Shape {
        std::size_t rows = 1, logit_row = 0;
        bool hidden = true, full = false;
        std::int32_t off = 1;  // first_position - MTP KV length (the Speculator's + 1)
        [[nodiscard]] bool same_key(const Shape& o) const { return rows == o.rows && logit_row == o.logit_row && off == o.off; }
        [[nodiscard]] std::size_t slot() const { return rows == 1 ? 0 : 1; }
    };
    const auto shape_of = [](std::size_t i) {
        // Each key change comes after steps that leave its slot's recording replayable (a fresh re-record is not
        // replayable yet, see below), so a key check that missed it would replay the wrong recording.
        switch (i % 20) {
            case 0: return Shape{.rows = 3, .logit_row = 2};  // depth-1 catch-up + draft
            case 4:
            case 5:
            case 6: return Shape{.rows = 2, .logit_row = 1};
            case 7:
            case 8:
            case 9: return Shape{.rows = 3, .logit_row = 1};  // only the row count changes
            case 10: return Shape{.rows = 3, .logit_row = 0};  // only the logit row changes
            case 12: return Shape{.full = true};  // not a kept shape: the plain path
            case 14: return Shape{.off = 0};      // only first_position - length changes
            case 18:
            case 19: return Shape{.hidden = false};  // same key as the one-row drafts: replays, hands out no hidden
            default: return Shape{};
        }
    };
    halo::kv_cache::SequenceKv& kp = *qp->mtp_kv;
    halo::kv_cache::SequenceKv& kr = *qr->mtp_kv;
    const hm::ReplayStats before = rep.model->replay_stats();
    constexpr std::size_t n_steps = 60;
    std::size_t kept_steps = 0;
    std::array<std::optional<Shape>, 2> last_kept;  // per slot
    std::size_t hidden_off_replays = 0;
    for (std::size_t i = 0; i < n_steps; ++i) {
        const Shape sh = shape_of(i);
        SCOPED_TRACE("MTP step " + std::to_string(i) + " (rows " + std::to_string(sh.rows) + ", logit row " +
                     std::to_string(sh.logit_row) + (sh.hidden ? ", hidden" : "") + (sh.full ? ", full" : "") +
                     ", off " + std::to_string(sh.off) + ") at MTP length " + std::to_string(kp.length()));
        Toks toks(sh.rows);
        for (std::size_t j = 0; j < sh.rows; ++j) toks[j] = static_cast<std::int32_t>((i * 37 + j * 11 + 3) % vocab);
        std::vector<float> hid(sh.rows * E);
        for (std::size_t x = 0; x < hid.size(); ++x) hid[x] = std::sin(0.37F * static_cast<float>(x) + 1.3F * static_cast<float>(i));
        const std::array<std::size_t, 1> lrow{sh.logit_row};
        hm::MtpStep m;
        m.tokens = toks;
        m.hidden = hid;
        m.logit_rows = lrow;
        m.logits = sh.full ? hm::LogitsMode::Full : hm::LogitsMode::Argmax;
        m.want_hidden = sh.hidden;
        m.first_position = static_cast<std::int32_t>(kp.length()) + sh.off;
        hm::StepResult op, orr;
        m.kv = &kp;
        plain.model->mtp_forward(std::vector{m}, op);
        m.kv = &kr;
        const hm::ReplayStats r0 = rep.model->replay_stats();
        rep.model->mtp_forward(std::vector{m}, orr);
        const hm::ReplayStats r1 = rep.model->replay_stats();
        if (sh.full) {
            EXPECT_EQ(r1.mtp_recorded + r1.mtp_replayed, r0.mtp_recorded + r0.mtp_replayed)
                << "a Full-logits step must take the plain path";
        } else {
            ++kept_steps;
            EXPECT_EQ(r1.mtp_recorded + r1.mtp_replayed, r0.mtp_recorded + r0.mtp_replayed + 1)
                << "a kept-shape step must go through the kept recording";
            const std::optional<Shape>& lk = last_kept[sh.slot()];
            if (lk && !lk->same_key(sh)) {
                EXPECT_EQ(r1.mtp_recorded, r0.mtp_recorded + 1) << "a new key must re-record its slot, not replay";
            }
            if (!sh.hidden && r1.mtp_replayed == r0.mtp_replayed + 1) ++hidden_off_replays;
            last_kept[sh.slot()] = sh;
        }
        ASSERT_EQ(orr.seqs.at(0).argmax.size(), op.seqs.at(0).argmax.size()) << "argmax rows";
        const auto& a = op.seqs[0].argmax.at(0);
        const auto& b = orr.seqs[0].argmax.at(0);
        EXPECT_EQ(b.index, a.index) << "argmax token (fed " << str(toks) << ")";
        EXPECT_EQ(std::bit_cast<std::uint32_t>(b.value), std::bit_cast<std::uint32_t>(a.value))
            << "argmax logit bits, replay_decode " << b.value << " vs plain " << a.value;
        EXPECT_EQ(orr.seqs[0].hidden.size(), op.seqs[0].hidden.size()) << "hidden rows";
        EXPECT_TRUE(orr.seqs[0].hidden == op.seqs[0].hidden) << "the hidden rows differ from the plain model's";
        EXPECT_TRUE(orr.seqs[0].logits == op.seqs[0].logits) << "Full logits differ";
        EXPECT_EQ(orr.cost.kv_bytes, op.cost.kv_bytes) << "StepResult::cost.kv_bytes";
        EXPECT_EQ(orr.cost.activation_bytes, op.cost.activation_bytes) << "StepResult::cost.activation_bytes";
        EXPECT_EQ(orr.cost.total(), op.cost.total()) << "StepResult::cost.total()";
        ASSERT_EQ(kr.length(), kp.length()) << "MTP KV length";
        // A rejected draft: the Speculator rolls the MTP KV back (every third step drops the last row).
        if (i % 3 == 2) {
            kp.truncate(kp.length() - 1);
            kr.truncate(kr.length() - 1);
        }
    }
    const hm::ReplayStats st = rep.model->replay_stats();
    const std::uint64_t rec = st.mtp_recorded - before.mtp_recorded, played = st.mtp_replayed - before.mtp_replayed;
    EXPECT_EQ(rec + played, kept_steps) << "every kept-shape MTP step goes through the kept recording";
    // A key change records twice at worst: the first re-record allocates the buffers whose size changed (fresh
    // buffers are zero-filled, so that recording is not replayable) and the next step records into them. Steps 3, 6,
    // 9, 13 and 17..19 of each 20 replay even then, unless the table grew: at least n_steps / 10.
    EXPECT_GE(played, n_steps / 10) << "the repeated one-row draft should replay between changes; recorded " << rec;
    EXPECT_TRUE(st.mtp_kept) << "the last kept-shape step leaves its recording kept";
    EXPECT_GT(hidden_off_replays, 0u) << "a step without want_hidden should replay the one-row recording";
    EXPECT_EQ(st.recorded + st.replayed, before.recorded + before.replayed) << "no trunk forward ran";
    EXPECT_TRUE(dump_kv(kr) == dump_kv(kp)) << "MTP KV rows differ from the plain model's";
    // The two slots: a depth-1 catch-up of several rows between one-row drafts must not evict the one-row
    // recording. Each step is rolled back right away, so the MTP KV keeps its length and block table; at length 70
    // (5 blocks, 80 rows) even the 2-row step grows nothing (a growth widens the RoPE replay range, whose table the
    // backend shares, and that would end the other slot's replayability).
    {
        ASSERT_GE(kr.length(), 70u) << "the steps above should leave at least 70 MTP rows";
        kr.truncate(70);
        const std::array<std::size_t, 1> row0{0}, row1{1};
        const auto draft = [&](std::size_t rows, std::int32_t tok) {
            const Toks t(rows, tok);
            std::vector<float> h(rows * E, 0.01F * static_cast<float>(tok));
            hm::MtpStep m;
            m.tokens = t;
            m.hidden = h;
            m.kv = &kr;
            m.first_position = static_cast<std::int32_t>(kr.length()) + 1;
            m.logit_rows = rows == 1 ? std::span<const std::size_t>(row0) : std::span<const std::size_t>(row1);
            hm::StepResult o;
            rep.model->mtp_forward(std::vector{m}, o);
            kr.truncate(kr.length() - rows);
        };
        draft(1, 5);
        draft(1, 6);  // the one-row recording is replayable from here on (its buffers exist)
        draft(2, 7);
        const halo::kv_cache::BlockId* blocks = kr.blocks().data();
        const std::size_t n_blocks = kr.blocks().size();
        const std::uint64_t played0 = rep.model->replay_stats().mtp_replayed;
        draft(1, 8);
        if (kr.blocks().data() == blocks && kr.blocks().size() == n_blocks) {
            EXPECT_EQ(rep.model->replay_stats().mtp_replayed, played0 + 1)
                << "a one-row draft after a 2-row catch-up must replay the one-row slot's recording";
        }
    }
    rep.model->drop_replays(&qr->kv);
    EXPECT_TRUE(rep.model->replay_stats().mtp_kept) << "dropping the trunk KV's recordings keeps the MTP one";
    rep.model->drop_replays(&kr);
    EXPECT_FALSE(rep.model->replay_stats().mtp_kept) << "drop_replays(MTP KV) frees both kept MTP recordings";
    // drop_mtp_replays() frees them whichever KV they bind (the engine calls it at every retire).
    {
        const Toks t{1};
        std::vector<float> h(E, 0.25F);
        const std::array<std::size_t, 1> row0{0};
        hm::MtpStep m;
        m.tokens = t;
        m.hidden = h;
        m.kv = &kr;
        m.first_position = static_cast<std::int32_t>(kr.length()) + 1;
        m.logit_rows = row0;
        hm::StepResult o;
        rep.model->mtp_forward(std::vector{m}, o);
        EXPECT_TRUE(rep.model->replay_stats().mtp_kept) << "a one-row draft keeps its recording again";
        rep.model->drop_mtp_replays();
        EXPECT_FALSE(rep.model->replay_stats().mtp_kept) << "drop_mtp_replays() frees every kept MTP recording";
    }
}

// next.md step 4 slice 3g-ii at the forward level: the per-depth Speculator's batched MTP drafts (several sequences
// in one mtp_forward, each with host hidden rows in and the Argmax of one row) keep one recording for the whole batch
// (slot 3) and replay it while the same sequences come in the same order with the same keys. Each key field changes
// alone after a replayable step (the batch order, one sequence's row count, its logit row, its first_position -
// length, the batch size both ways); want_hidden is not in the key (always downloaded), so a member without it
// replays and gets no hidden; a Full-logits member or a device hidden out takes the plain path. Tokens and hidden rows
// change every step, the MTP KVs are rolled back by turns and their tables grow every 16 rows. Every member's argmax
// token and logit bits, hidden rows, StepResult::cost and the final MTP KV rows must equal the plain model's. Then a
// tick's three kinds of drafts cycle (a depth-1 batch with a catch-up of several rows, a one-row batch of the deeper
// depths, a lone draft) and each replays its own recording: they keep separate slots (code-review finding: one shared
// batch slot made a tick's depths evict each other every tick). drop_replays() of the batches' second member frees
// both batch recordings.
TEST_F(VulkanSpec, ReplayedBatchedMtpDraftsAreBitwiseThePlainMtpForward) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    ASSERT_TRUE(plain.model->has_mtp()) << "the tiny model needs its MTP block for this test";
    constexpr std::size_t n_seq = 3;
    std::array<std::unique_ptr<SequenceState>, n_seq> qp, qr;
    for (std::size_t i = 0; i < n_seq; ++i) {
        qp[i] = plain.seq();
        qr[i] = rep.seq();
    }
    struct Drop {  // the kept recordings bind qr: drop them before they go, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    const std::size_t E = plain.model->n_embd();
    const auto vocab = static_cast<std::size_t>(plain.model->n_vocab());
    struct Member {
        std::size_t seq = 0, rows = 1, logit_row = 0;
        std::int32_t off = 1;  // first_position - MTP KV length (the Speculator's + 1)
        bool hidden = true, full = false, dev_out = false;
        // The kept recording's key (want_hidden is not in it).
        [[nodiscard]] bool same_key(const Member& o) const {
            return seq == o.seq && rows == o.rows && logit_row == o.logit_row && off == o.off;
        }
    };
    const auto same_batch_key = [](const std::vector<Member>& x, const std::vector<Member>& y) {
        if (x.size() != y.size()) return false;
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (!x[i].same_key(y[i])) return false;
        }
        return true;
    };
    const auto kept_shape = [](const std::vector<Member>& b) {
        return b.size() > 1 && std::none_of(b.begin(), b.end(), [](const Member& m) { return m.full || m.dev_out; });
    };
    // Mostly [0: one-row draft with hidden, 1: one-row draft without]; per 24 steps each key field changes alone
    // after steps that leave the recording replayable (a fresh re-record is not replayable yet: its new buffers are
    // zero-filled), so a key check that missed it would replay the wrong recording.
    constexpr std::size_t n_main = 72;
    const Member a{.seq = 0}, b{.seq = 1, .hidden = false};
    const auto batch_of = [&](std::size_t i) -> std::vector<Member> {
        if (i >= n_main) {  // a tick's depths: a depth-1 catch-up batch, a one-row batch, then a lone draft
            switch (i % 3) {
                case 0: return {a, {.seq = 1, .rows = 2, .logit_row = 1}};
                case 1: return {a, b};
                default: return {{.seq = 2}};
            }
        }
        switch (i % 24) {
            case 4: return {b, a};  // the order alone
            case 7:
            case 8:
            case 9: return {a, {.seq = 1, .rows = 2, .logit_row = 1}};  // sequence 1's row count (a catch-up)
            case 10: return {a, {.seq = 1, .rows = 2, .logit_row = 0}};  // its logit row alone
            case 13: return {{.seq = 0, .off = 0}, b};                   // sequence 0's first_position - length alone
            case 15: return {{.seq = 0, .hidden = false}, b};            // want_hidden alone: replays, hands out none
            case 16: return {a, {.seq = 1, .full = true}};               // a Full-logits member: the plain path
            case 17: return {a, {.seq = 1, .dev_out = true}};            // a device hidden out: the plain path
            case 19:
            case 20:
            case 21: return {a, b, {.seq = 2}};  // a third member for 3 steps (replays)
            default: return {a, b};
        }
    };
    const hm::ReplayStats before = rep.model->replay_stats();
    constexpr std::size_t n_alt = 18, n_steps = n_main + n_alt;
    std::size_t kept_steps = 0, hidden_off_replays = 0;
    std::array<std::uint64_t, 3> alt_replayed{};  // per draft kind of the alternating ticks (i % 3)
    // Per batch slot: every member one row (the deeper depths) / some member's catch-up of several rows (depth 1).
    std::array<std::optional<std::vector<Member>>, 2> last_kept;
    const auto slot_of = [](const std::vector<Member>& b) {
        return std::all_of(b.begin(), b.end(), [](const Member& m) { return m.rows == 1; }) ? 0 : 1;
    };
    for (std::size_t i = 0; i < n_steps; ++i) {
        const std::vector<Member> batch = batch_of(i);
        std::string what = "MTP batch step " + std::to_string(i) + ":";
        for (const Member& m : batch) {
            what += " [seq " + std::to_string(m.seq) + " rows " + std::to_string(m.rows) + " logit row " +
                    std::to_string(m.logit_row) + " off " + std::to_string(m.off) + (m.hidden ? " hidden" : "") +
                    (m.full ? " full" : "") + (m.dev_out ? " dev-out" : "") + " at MTP length " +
                    std::to_string(qp[m.seq]->mtp_kv->length()) + "]";
        }
        SCOPED_TRACE(what);
        std::vector<Toks> toks(batch.size());
        std::vector<std::vector<float>> hid(batch.size());
        std::vector<std::array<std::size_t, 1>> lrow(batch.size());
        std::vector<hm::MtpStep> sp(batch.size()), sr(batch.size());
        for (std::size_t bi = 0; bi < batch.size(); ++bi) {
            const Member& m = batch[bi];
            for (std::size_t j = 0; j < m.rows; ++j) {
                toks[bi].push_back(static_cast<std::int32_t>((i * 37 + j * 11 + m.seq * 5 + 3) % vocab));
            }
            hid[bi].resize(m.rows * E);
            for (std::size_t x = 0; x < hid[bi].size(); ++x) {
                hid[bi][x] = std::sin(0.37F * static_cast<float>(x) + 1.3F * static_cast<float>(i) + 0.7F * static_cast<float>(m.seq));
            }
            lrow[bi] = {m.logit_row};
            for (auto* v : {&sp, &sr}) {
                hm::MtpStep& s = (*v)[bi];
                s.tokens = toks[bi];
                s.hidden = hid[bi];
                s.logit_rows = lrow[bi];
                s.logits = m.full ? hm::LogitsMode::Full : hm::LogitsMode::Argmax;
                s.want_hidden = m.hidden;
                s.want_hidden_device = m.dev_out;
            }
            sp[bi].kv = &*qp[m.seq]->mtp_kv;
            sr[bi].kv = &*qr[m.seq]->mtp_kv;
            sp[bi].first_position = static_cast<std::int32_t>(sp[bi].kv->length()) + m.off;
            sr[bi].first_position = static_cast<std::int32_t>(sr[bi].kv->length()) + m.off;
        }
        hm::StepResult op, orr;
        plain.model->mtp_forward(sp, op);
        const hm::ReplayStats s0 = rep.model->replay_stats();
        rep.model->mtp_forward(sr, orr);
        const hm::ReplayStats s1 = rep.model->replay_stats();
        if (batch.size() > 1 && !kept_shape(batch)) {
            EXPECT_EQ(s1.mtp_recorded + s1.mtp_replayed, s0.mtp_recorded + s0.mtp_replayed)
                << "a batch with a Full-logits member or a device hidden out must take the plain path";
        } else {
            ++kept_steps;
            EXPECT_EQ(s1.mtp_recorded + s1.mtp_replayed, s0.mtp_recorded + s0.mtp_replayed + 1)
                << "a kept-shape step must go through a kept recording";
        }
        if (i < n_main && kept_shape(batch)) {
            const std::optional<std::vector<Member>>& lk = last_kept[slot_of(batch)];
            if (lk && !same_batch_key(*lk, batch)) {
                EXPECT_EQ(s1.mtp_recorded, s0.mtp_recorded + 1) << "a changed batch key must re-record, not replay";
            }
            if (!batch[0].hidden && s1.mtp_replayed == s0.mtp_replayed + 1) ++hidden_off_replays;
            last_kept[slot_of(batch)] = batch;
        }
        if (i >= n_main) alt_replayed[i % 3] += s1.mtp_replayed - s0.mtp_replayed;
        ASSERT_EQ(orr.seqs.size(), batch.size());
        for (std::size_t bi = 0; bi < batch.size(); ++bi) {
            SCOPED_TRACE("sequence " + std::to_string(batch[bi].seq) + " at batch position " + std::to_string(bi));
            ASSERT_EQ(orr.seqs[bi].argmax.size(), op.seqs.at(bi).argmax.size()) << "argmax rows";
            const auto& x = op.seqs[bi].argmax.at(0);
            const auto& y = orr.seqs[bi].argmax.at(0);
            EXPECT_EQ(y.index, x.index) << "argmax token (fed " << str(toks[bi]) << ")";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(y.value), std::bit_cast<std::uint32_t>(x.value))
                << "argmax logit bits, replay_decode " << y.value << " vs plain " << x.value;
            EXPECT_EQ(orr.seqs[bi].hidden.size(), op.seqs[bi].hidden.size()) << "hidden rows";
            EXPECT_TRUE(orr.seqs[bi].hidden == op.seqs[bi].hidden) << "the hidden rows differ from the plain model's";
            EXPECT_TRUE(orr.seqs[bi].logits == op.seqs[bi].logits) << "Full logits differ";
            EXPECT_EQ(orr.seqs[bi].hidden_device != nullptr, op.seqs[bi].hidden_device != nullptr) << "device hidden out";
        }
        EXPECT_EQ(orr.cost.kv_bytes, op.cost.kv_bytes) << "StepResult::cost.kv_bytes";
        EXPECT_EQ(orr.cost.activation_bytes, op.cost.activation_bytes) << "StepResult::cost.activation_bytes";
        EXPECT_EQ(orr.cost.total(), op.cost.total()) << "StepResult::cost.total()";
        EXPECT_EQ(orr.cost.weight_passes, op.cost.weight_passes) << "StepResult::cost.weight_passes";
        // A rejected draft: the Speculator rolls a member's MTP KV back (by turns, so the lengths drift apart).
        for (std::size_t bi = 0; bi < batch.size(); ++bi) {
            const Member& m = batch[bi];
            ASSERT_EQ(qr[m.seq]->mtp_kv->length(), qp[m.seq]->mtp_kv->length()) << "MTP KV length";
            if ((i + m.seq) % 3 == 2) {
                for (SequenceState* q : {qp[m.seq].get(), qr[m.seq].get()}) q->mtp_kv->truncate(q->mtp_kv->length() - 1);
            }
        }
    }
    const hm::ReplayStats st = rep.model->replay_stats();
    const std::uint64_t rec = st.mtp_recorded - before.mtp_recorded, played = st.mtp_replayed - before.mtp_replayed;
    EXPECT_EQ(rec + played, kept_steps) << "every kept-shape MTP step goes through a kept recording";
    // Per 24 steps 6 change the key and 4 step back, each recording twice at worst; the tables grow every ~16 steps.
    EXPECT_GE(played, n_steps / 6) << "the repeated batch should replay between changes; recorded " << rec;
    EXPECT_GT(hidden_off_replays, 0u) << "a batch whose first member wants no hidden should replay the recording";
    // 18 ticks cycling a depth-1 catch-up batch, a one-row batch and a lone draft (6 each): each slot records twice
    // at first, then a table growth now and then re-records one; each kind must replay its own recording.
    const std::array<const char*, 3> kinds{"the depth-1 catch-up batch", "the one-row batch", "the lone draft"};
    for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_GE(alt_replayed[k], 2u) << kinds[k] << " must replay between the other two kinds of a tick's drafts";
    }
    EXPECT_EQ(st.recorded + st.replayed, before.recorded + before.replayed) << "no trunk forward ran";
    for (std::size_t i = 0; i < n_seq; ++i) {
        SCOPED_TRACE("sequence " + std::to_string(i));
        EXPECT_EQ(qr[i]->mtp_kv->length(), qp[i]->mtp_kv->length());
        EXPECT_TRUE(dump_kv(*qr[i]->mtp_kv) == dump_kv(*qp[i]->mtp_kv)) << "MTP KV rows differ from the plain model's";
    }
    // The kept lone recording is sequence 2's, the kept batches [0, 1] (one row each) and [0, 1 with a catch-up].
    EXPECT_TRUE(st.mtp_kept);
    rep.model->drop_replays(&*qr[2]->mtp_kv);
    EXPECT_TRUE(rep.model->replay_stats().mtp_kept) << "drop_replays(the lone sequence's MTP KV) must keep the batch's recording";
    rep.model->drop_replays(&*qr[1]->mtp_kv);
    EXPECT_FALSE(rep.model->replay_stats().mtp_kept)
        << "drop_replays(the batches' second member) must free both batch recordings";
}

// next.md step 4 slice 3f at the forward level: HALO_MTP_DEVICE_HIDDEN draft ticks (depth 1: host hidden rows in,
// the last row kept on the device; depths 2..k: the previous depth's device hidden in, one row) through the replaying
// model's kept MTP recordings, against the plain model (fresh device buffers). Tokens and hidden rows change every
// tick, the MTP KV is rolled back, the block table grows, and the key changes now and then (a 2-row depth-1 catch-up
// in slot 1, k = 2 so the last depth comes earlier). Every draft's argmax token and logit bits, the host hidden rows,
// every handed-out device hidden (downloaded) and StepResult::cost must equal the plain model's; every step goes
// through a kept recording, the device-hidden depths replay, and a device depth gets the buffer it passed back
// (written in place). A buffer the caller still holds is never overwritten by a host-hidden kept step (the model
// takes a new one), and a device hidden that is not the model's own buffer goes through its own kept recording
// (slot 5, slice 3h; ReplayedForeignDeviceRowsAreKeyedOnTheirLiveBuffer below pins its key).
namespace {
std::vector<float> read_dev(hb::Backend& be, const hb::Buffer& b, std::size_t n) {
    std::vector<float> v(n);
    const auto st = be.create_stream();
    be.download(*st, hb::TensorRef::of(b), std::as_writable_bytes(std::span(v)));
    st->submit();
    st->wait();
    return v;
}
std::shared_ptr<hb::Buffer> dev_of(hb::Backend& be, std::span<const float> h) {
    std::shared_ptr<hb::Buffer> b(be.allocate(h.size() * sizeof(float), hb::Tier::Vram));
    const auto st = be.create_stream();
    be.upload(*st, hb::TensorRef::of(*b), std::as_bytes(h));
    st->submit();
    st->wait();
    return b;
}
}  // namespace

TEST_F(VulkanSpec, ReplayedDeviceHiddenMtpDraftsAreBitwiseThePlainMtpForward) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    ASSERT_TRUE(plain.model->has_mtp()) << "the tiny model needs its MTP block for this test";
    auto qp = plain.seq(), qr = rep.seq();
    struct Drop {  // the kept recordings bind qr: drop them before qr goes, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    const std::size_t E = plain.model->n_embd();
    const auto vocab = static_cast<std::size_t>(plain.model->n_vocab());
    if (!qp->mtp_kv || !qr->mtp_kv) GTEST_FAIL() << "the sequences need an MTP KV";
    halo::kv_cache::SequenceKv& kp = *qp->mtp_kv;
    halo::kv_cache::SequenceKv& kr = *qr->mtp_kv;
    const std::array<std::size_t, 1> row0{0}, row1{1};
    const hm::ReplayStats before = rep.model->replay_stats();
    constexpr std::size_t n_ticks = 24;
    std::size_t steps = 0, dev_steps = 0, dev_replays = 0;
    std::shared_ptr<hb::Buffer> held;  // a handed-out buffer the test keeps past the tick (see tick 10)
    std::vector<float> held_bits;
    for (std::size_t t = 0; t < n_ticks; ++t) {
        const std::size_t rows = t % 4 == 3 ? 2 : 1;  // a kept draft makes a 2-row catch-up (slot 1)
        const std::size_t k = t % 7 == 5 ? 2 : 3;
        std::shared_ptr<const hb::Buffer> in_p, in_r;  // each model's device hidden for the next depth
        std::int32_t tok = 0;
        for (std::size_t d = 1; d <= k; ++d) {
            SCOPED_TRACE("tick " + std::to_string(t) + " depth " + std::to_string(d) + " of " + std::to_string(k) +
                         " (depth-1 rows " + std::to_string(rows) + ") at MTP length " + std::to_string(kp.length()));
            Toks toks;
            std::vector<float> hid;
            hm::MtpStep m;
            if (d == 1) {
                toks.resize(rows);
                for (std::size_t j = 0; j < rows; ++j) toks[j] = static_cast<std::int32_t>((t * 37 + j * 11 + 3) % vocab);
                hid.resize(rows * E);
                for (std::size_t x = 0; x < hid.size(); ++x) hid[x] = std::sin(0.37F * static_cast<float>(x) + 1.3F * static_cast<float>(t));
                m.hidden = hid;
                m.logit_rows = rows == 1 ? std::span<const std::size_t>(row0) : std::span<const std::size_t>(row1);
            } else {
                toks.assign(1, tok);
                m.logit_rows = row0;
            }
            m.tokens = toks;
            m.first_position = static_cast<std::int32_t>(kp.length()) + 1;
            m.want_hidden = (t + d) % 3 == 0;  // the host download is independent of the device hidden
            m.want_hidden_device = d < k;
            hm::StepResult op, orr;
            m.kv = &kp;
            m.hidden_device = in_p;
            plain.model->mtp_forward(std::vector{m}, op);
            m.kv = &kr;
            m.hidden_device = in_r;
            if (t == 11 && d == 1) {
                ASSERT_TRUE(held);
                held_bits = read_dev(*rep.be, *held, E);  // what tick 10's last depth left in it
            }
            const hm::ReplayStats r0 = rep.model->replay_stats();
            rep.model->mtp_forward(std::vector{m}, orr);
            const hm::ReplayStats r1 = rep.model->replay_stats();
            ++steps;
            EXPECT_EQ(r1.mtp_recorded + r1.mtp_replayed, r0.mtp_recorded + r0.mtp_replayed + 1)
                << "every draft depth of one sequence must go through a kept MTP recording";
            if (d >= 2) {
                ++dev_steps;
                if (r1.mtp_replayed == r0.mtp_replayed + 1) ++dev_replays;
            }
            const auto& a = op.seqs.at(0).argmax.at(0);
            const auto& b = orr.seqs.at(0).argmax.at(0);
            ASSERT_EQ(b.index, a.index) << "draft token (fed " << str(toks) << ")";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(b.value), std::bit_cast<std::uint32_t>(a.value))
                << "argmax logit bits, replay_decode " << b.value << " vs plain " << a.value;
            EXPECT_TRUE(orr.seqs[0].hidden == op.seqs[0].hidden) << "host hidden rows differ (want_hidden " << m.want_hidden << ")";
            EXPECT_EQ(orr.cost.kv_bytes, op.cost.kv_bytes) << "StepResult::cost.kv_bytes";
            EXPECT_EQ(orr.cost.activation_bytes, op.cost.activation_bytes) << "StepResult::cost.activation_bytes";
            EXPECT_EQ(orr.cost.total(), op.cost.total()) << "StepResult::cost.total()";
            ASSERT_EQ(orr.seqs[0].hidden_device != nullptr, m.want_hidden_device) << "a device hidden only when asked";
            ASSERT_EQ(op.seqs[0].hidden_device != nullptr, m.want_hidden_device);
            if (m.want_hidden_device) {
                EXPECT_TRUE(read_dev(*rep.be, *orr.seqs[0].hidden_device, E) == read_dev(*plain.be, *op.seqs[0].hidden_device, E))
                    << "the handed-out device hidden differs from the plain model's";
                if (d >= 2) {
                    EXPECT_EQ(orr.seqs[0].hidden_device.get(), in_r.get())
                        << "a kept device depth writes the next hidden into the buffer it read";
                }
            }
            if (t == 10 && d == 1) held = orr.seqs[0].hidden_device;  // kept past the tick (depths 2..k write it in place)
            if (t == 11 && d == 1) {
                EXPECT_NE(orr.seqs[0].hidden_device.get(), held.get())
                    << "a host-hidden kept step must not hand out (and overwrite) a buffer the caller still holds";
                EXPECT_TRUE(read_dev(*rep.be, *held, E) == held_bits) << "the held device hidden was overwritten";
                held.reset();
            }
            in_p = std::move(op.seqs[0].hidden_device);
            in_r = std::move(orr.seqs[0].hidden_device);
            tok = a.index;
            ASSERT_EQ(kr.length(), kp.length()) << "MTP KV length";
        }
        // Rejected drafts: roll the MTP KV back by up to k - 1 rows.
        const std::size_t back = t % 3 < k ? t % 3 : k - 1;
        kp.truncate(kp.length() - back);
        kr.truncate(kr.length() - back);
    }
    const hm::ReplayStats st = rep.model->replay_stats();
    EXPECT_EQ(st.mtp_recorded + st.mtp_replayed - before.mtp_recorded - before.mtp_replayed, steps)
        << "every step goes through the kept recordings";
    EXPECT_GE(dev_replays * 2, dev_steps) << "most device-hidden depths should replay: " << dev_replays << " of " << dev_steps;
    EXPECT_TRUE(dump_kv(kr) == dump_kv(kp)) << "MTP KV rows differ from the plain model's";
    // A device hidden that is not the model's own buffer (here one the caller uploaded) goes through slot 5 (recorded:
    // its key holds that buffer) and hands out the model's own fixed buffer, never the one it read.
    {
        std::vector<float> h(E);
        for (std::size_t x = 0; x < E; ++x) h[x] = std::cos(0.11F * static_cast<float>(x));
        const Toks t1{7};
        hm::MtpStep m;
        m.tokens = t1;
        m.logit_rows = row0;
        m.first_position = static_cast<std::int32_t>(kp.length()) + 1;
        m.want_hidden_device = true;
        hm::StepResult op, orr;
        m.kv = &kp;
        m.hidden_device = dev_of(*plain.be, h);
        plain.model->mtp_forward(std::vector{m}, op);
        m.kv = &kr;
        m.hidden_device = dev_of(*rep.be, h);
        const hm::ReplayStats r0 = rep.model->replay_stats();
        rep.model->mtp_forward(std::vector{m}, orr);
        const hm::ReplayStats r1 = rep.model->replay_stats();
        EXPECT_EQ(r1.mtp_recorded, r0.mtp_recorded + 1) << "a foreign device hidden is recorded into its own kept slot";
        EXPECT_EQ(r1.mtp_replayed, r0.mtp_replayed) << "a foreign device hidden must not replay another slot's recording";
        EXPECT_EQ(orr.seqs.at(0).argmax.at(0).index, op.seqs.at(0).argmax.at(0).index) << "foreign device hidden: draft";
        EXPECT_NE(orr.seqs[0].hidden_device.get(), m.hidden_device.get()) << "the step must not hand out the buffer it read";
        EXPECT_TRUE(read_dev(*rep.be, *orr.seqs[0].hidden_device, E) == read_dev(*plain.be, *op.seqs[0].hidden_device, E))
            << "foreign device hidden: the handed-out hidden";
    }
}

// next.md step 4 slice 3h at the forward level: a lone MTP step reading a device hidden other than the model's own
// fixed buffer (SpecConfig::trunk_device_hidden's catch-up reads the kept trunk recording's rows, which that recording
// rewrites in place) keeps its own recording (slot 5), keyed on that buffer. Against the plain model fed the same rows
// from the host: the same live buffer with new contents and the same shape replays (and reads the new contents: draft
// and logit bits equal the plain model's), a change of row count re-records, another buffer re-records instead of
// replaying the old one's rows (its contents differ, so a wrong replay shows in the draft bits), and so does a buffer
// read after the recorded one was freed. The MTP KV is rolled back after every step, so only the buffer and the row
// count change the key (this file's allocator puts the next same-size buffer at a freed one's address, see below).
TEST_F(VulkanSpec, ReplayedForeignDeviceRowsAreKeyedOnTheirLiveBuffer) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    ASSERT_TRUE(plain.model->has_mtp()) << "the tiny model needs its MTP block for this test";
    auto qp = plain.seq(), qr = rep.seq();
    struct Drop {  // the kept recordings bind qr: drop them before qr goes, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    if (!qp->mtp_kv || !qr->mtp_kv) GTEST_FAIL() << "the sequences need an MTP KV";
    halo::kv_cache::SequenceKv& kp = *qp->mtp_kv;
    halo::kv_cache::SequenceKv& kr = *qr->mtp_kv;
    const std::size_t E = plain.model->n_embd();
    const auto vocab = static_cast<std::size_t>(plain.model->n_vocab());
    constexpr std::size_t kRows = 3;  // every buffer holds 3 rows; a one-row step reads the first
    const auto rows_for = [&](std::size_t t) {
        std::vector<float> h(kRows * E);
        for (std::size_t x = 0; x < h.size(); ++x) h[x] = std::sin(0.29F * static_cast<float>(x) + 0.71F * static_cast<float>(t));
        return h;
    };
    const auto rewrite = [&](hb::Buffer& b, std::span<const float> h) {
        const auto st = rep.be->create_stream();
        rep.be->upload(*st, hb::TensorRef::of(b), std::as_bytes(h));
        st->submit();
        st->wait();
    };
    std::shared_ptr<hb::Buffer> a = dev_of(*rep.be, rows_for(0)), b;
    // One step over `buf` (contents rows_for(t)) with n rows on both models; returns the replay counter deltas.
    const auto step = [&](const std::shared_ptr<hb::Buffer>& buf, std::size_t n, std::size_t t, const char* what) {
        SCOPED_TRACE(std::string(what) + ", step " + std::to_string(t) + " (" + std::to_string(n) + " rows)");
        const std::vector<float> h = rows_for(t);
        rewrite(*buf, h);
        Toks toks(n);
        for (std::size_t j = 0; j < n; ++j) toks[j] = static_cast<std::int32_t>((t * 41 + j * 7 + 5) % vocab);
        const std::array<std::size_t, 1> last{n - 1};
        hm::MtpStep m;
        m.tokens = toks;
        m.logit_rows = last;
        m.first_position = 1;
        hm::StepResult op, orr;
        m.kv = &kp;
        m.hidden = std::span<const float>(h).first(n * E);
        plain.model->mtp_forward(std::vector{m}, op);
        m.kv = &kr;
        m.hidden = {};
        m.hidden_device = buf;
        const hm::ReplayStats r0 = rep.model->replay_stats();
        rep.model->mtp_forward(std::vector{m}, orr);
        const hm::ReplayStats r1 = rep.model->replay_stats();
        EXPECT_EQ(orr.seqs.at(0).argmax.at(0).index, op.seqs.at(0).argmax.at(0).index) << "draft token";
        EXPECT_EQ(std::bit_cast<std::uint32_t>(orr.seqs[0].argmax[0].value), std::bit_cast<std::uint32_t>(op.seqs[0].argmax[0].value))
            << "draft logit bits: the replay must read the buffer's current rows";
        EXPECT_EQ(orr.cost.total(), op.cost.total()) << "StepResult::cost";
        EXPECT_TRUE(dump_kv(kr) == dump_kv(kp)) << "MTP KV rows differ from the plain model's";
        kp.truncate(0);
        kr.truncate(0);
        return std::pair{r1.mtp_recorded - r0.mtp_recorded, r1.mtp_replayed - r0.mtp_replayed};
    };
    using RR = std::pair<std::uint64_t, std::uint64_t>;  // {recorded, replayed}
    const RR rec{1, 0}, play{0, 1};
    // A recording that grew the step's arena zero-filled the new memory, which no replay may repeat: the next step of
    // that shape records once more (into the same buffers) before it can replay. Either way it goes through slot 5.
    const auto warm = [](RR r) { return r.first + r.second; };
    EXPECT_EQ(step(a, 1, 1, "first read of buffer a"), rec);
    EXPECT_EQ(warm(step(a, 1, 2, "a again, arena warm-up")), 1u);
    EXPECT_EQ(step(a, 1, 3, "a again, new contents"), play) << "the same live buffer and shape must replay";
    EXPECT_EQ(step(a, 1, 4, "a again, new contents"), play);
    EXPECT_EQ(step(a, kRows, 5, "a, 3 rows"), rec) << "a new row count re-records";
    EXPECT_EQ(warm(step(a, kRows, 6, "a, 3 rows, arena warm-up")), 1u);
    EXPECT_EQ(step(a, kRows, 7, "a, 3 rows again"), play);
    b = dev_of(*rep.be, rows_for(0));
    EXPECT_EQ(step(b, kRows, 8, "another buffer b"), rec) << "another buffer must re-record, not replay a's rows";
    EXPECT_EQ(step(b, kRows, 9, "b again"), play);
    EXPECT_EQ(step(a, kRows, 10, "back to a"), rec) << "the recording now reads b";
    b.reset();  // the recording reads a; free b, then the key buffer a itself
    const hb::Buffer* const a_was = a.get();
    a.reset();
    // Same size right after the free: the allocator usually hands c out at a's address (a raw-pointer key would then
    // replay a stale recording); the weak key refuses it either way.
    const std::shared_ptr<hb::Buffer> c = dev_of(*rep.be, rows_for(0));
    SCOPED_TRACE(c.get() == a_was ? "c reuses a's address" : "c is at a new address (reuse not forced)");
    EXPECT_EQ(step(c, kRows, 11, "buffer c after a was freed"), rec) << "a buffer read after the recorded one was freed re-records";
    EXPECT_EQ(step(c, kRows, 12, "c again"), play);
    // An older fixed MTP buffer that a recording still bakes in (the model replaced it while the caller held it) takes
    // the plain path: it must not evict slot 5's recording of c. x = the model's fixed buffer after a host 2-row step
    // (slot 1) and a depth-2 step reading it (slot 2 bakes x); the caller holds x, so the next host step gets a new y.
    {
        const auto mtp = [&](std::span<const std::int32_t> toks, std::span<const float> hid, std::shared_ptr<const hb::Buffer> in,
                             bool want_dev) {
            const std::array<std::size_t, 1> last{toks.size() - 1};
            hm::MtpStep m;
            m.tokens = toks;
            m.hidden = hid;
            m.hidden_device = std::move(in);
            m.logit_rows = last;
            m.first_position = 1;
            m.kv = &kr;
            m.want_hidden_device = want_dev;
            hm::StepResult o;
            rep.model->mtp_forward(std::vector{m}, o);
            kr.truncate(0);
            return o.seqs.at(0).hidden_device;
        };
        const std::vector<float> h2 = rows_for(20);
        const Toks t2{11, 12}, t1{13};
        const std::shared_ptr<hb::Buffer> x = mtp(t2, std::span<const float>(h2).first(2 * E), nullptr, true);
        ASSERT_NE(x, nullptr);
        ASSERT_EQ(mtp(t1, {}, x, true), x) << "a depth-2 step reading the model's own buffer writes it in place (slot 2)";
        const std::shared_ptr<hb::Buffer> y = mtp(t2, std::span<const float>(h2).first(2 * E), nullptr, true);
        ASSERT_NE(y, x) << "the model must replace a fixed buffer the caller still holds";
        const hm::ReplayStats r0 = rep.model->replay_stats();
        mtp(t1, {}, x, false);
        const hm::ReplayStats r1 = rep.model->replay_stats();
        EXPECT_EQ(r1.mtp_recorded + r1.mtp_replayed, r0.mtp_recorded + r0.mtp_replayed)
            << "an old fixed buffer a recording still bakes in must take the plain path";
        EXPECT_EQ(step(c, kRows, 13, "c after the old fixed buffer"), play) << "slot 5's recording of c must survive";
    }
}

// next.md step 4, the trunk's hidden on the device for the MTP (model side): a trunk step with
// SeqStep::want_hidden_device keeps every row's output-normed hidden in a device Buffer (rows x n_embd), and an
// MtpStep::hidden_device of several rows reads them from there. A prompt (9 rows), one-row decode steps and 3-row
// verify-shaped steps on a replay_decode model fed through the device rows must equal the plain model fed through
// the host rows bit for bit: the downloaded device rows equal the host hidden rows, every trunk and MTP argmax
// token and logit bits, the trunk KV and the MTP KV. The one-row decode steps go through the kept recordings (ReplayDecodeKeepsTheTrunkDeviceHiddenRows... below pins their buffers); every MTP step reading the
// trunk's device rows (one or several) goes through the kept slot-5 recording (slice 3h); a too-small buffer is refused.
TEST_F(VulkanSpec, TrunkDeviceHiddenRowsFeedTheMtpBitwiseLikeTheHostRows) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel host(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel dev(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    ASSERT_TRUE(host.model->has_mtp()) << "the tiny model needs its MTP block for this test";
    auto qh = host.seq(), qd = dev.seq();
    struct Drop {  // in case anything was kept: drop it before qd goes
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*dev.model};
    if (!qh->mtp_kv || !qd->mtp_kv) GTEST_FAIL() << "the sequences need an MTP KV";
    const std::size_t E = host.model->n_embd();
    const auto vocab = static_cast<std::size_t>(host.model->n_vocab());
    const hm::ReplayStats before = dev.model->replay_stats();
    std::int32_t next = 0;
    // One trunk step of `toks` then one MTP step over the same rows on both models.
    const auto tick = [&](const Toks& toks, bool prefill, bool also_host_rows) {
        const std::size_t n = toks.size();
        SCOPED_TRACE(std::to_string(n) + "-row step at length " + std::to_string(qh->kv.length()) + (prefill ? " (prompt)" : ""));
        std::vector<std::size_t> rows(prefill ? 1 : n);
        for (std::size_t j = 0; j < rows.size(); ++j) rows[j] = prefill ? n - 1 : j;
        hm::SeqStep s;
        s.tokens = toks;
        s.logit_rows = rows;
        s.logits = hm::LogitsMode::Argmax;
        s.prefill = prefill;
        hm::StepResult th, td;
        s.kv = &qh->kv;
        s.gdn = &qh->gdn;
        s.want_hidden = true;
        host.model->forward(std::vector{s}, th);
        s.kv = &qd->kv;
        s.gdn = &qd->gdn;
        s.want_hidden = also_host_rows;
        s.want_hidden_device = true;
        dev.model->forward(std::vector{s}, td);
        ASSERT_EQ(td.seqs.at(0).argmax.size(), th.seqs.at(0).argmax.size());
        for (std::size_t j = 0; j < rows.size(); ++j) {
            EXPECT_EQ(td.seqs[0].argmax[j].index, th.seqs[0].argmax[j].index) << "trunk argmax of logit row " << rows[j];
            EXPECT_EQ(std::bit_cast<std::uint32_t>(td.seqs[0].argmax[j].value), std::bit_cast<std::uint32_t>(th.seqs[0].argmax[j].value))
                << "trunk logit bits of row " << rows[j];
        }
        EXPECT_EQ(th.seqs[0].hidden_device, nullptr) << "no device hidden unless asked";
        ASSERT_NE(td.seqs[0].hidden_device, nullptr) << "want_hidden_device must hand out a device buffer";
        ASSERT_GE(td.seqs[0].hidden_device->bytes(), n * E * sizeof(float)) << "the device buffer holds every row";
        EXPECT_TRUE(read_dev(*dev.be, *td.seqs[0].hidden_device, n * E) == th.seqs[0].hidden)
            << "the device hidden rows differ from the host hidden rows";
        if (also_host_rows) {
            EXPECT_TRUE(td.seqs[0].hidden == th.seqs[0].hidden) << "want_hidden next to want_hidden_device";
        } else {
            EXPECT_TRUE(td.seqs[0].hidden.empty()) << "no host rows unless want_hidden";
        }
        next = th.seqs[0].argmax.back().index;
        // The MTP over the same rows: row i embeds the token after row i and reads row i's hidden.
        Toks mt(toks.begin() + 1, toks.end());
        mt.push_back(next);
        const std::array<std::size_t, 1> last{n - 1};
        hm::MtpStep m;
        m.tokens = mt;
        m.logit_rows = last;
        m.first_position = static_cast<std::int32_t>(qh->mtp_kv->length()) + 1;
        m.want_hidden = true;
        hm::StepResult mh, md;
        m.kv = &*qh->mtp_kv;
        m.hidden = th.seqs[0].hidden;
        host.model->mtp_forward(std::vector{m}, mh);
        m.kv = &*qd->mtp_kv;
        m.hidden = {};
        m.hidden_device = td.seqs[0].hidden_device;
        dev.model->mtp_forward(std::vector{m}, md);
        EXPECT_EQ(md.seqs.at(0).argmax.at(0).index, mh.seqs.at(0).argmax.at(0).index) << "MTP draft (fed " << str(mt) << ")";
        EXPECT_EQ(std::bit_cast<std::uint32_t>(md.seqs[0].argmax[0].value), std::bit_cast<std::uint32_t>(mh.seqs[0].argmax[0].value))
            << "MTP draft logit bits";
        EXPECT_TRUE(md.seqs[0].hidden == mh.seqs[0].hidden) << "MTP hidden rows";
        EXPECT_EQ(md.cost.total(), mh.cost.total()) << "MTP StepResult::cost";
    };
    Toks prompt(9);
    for (std::size_t j = 0; j < prompt.size(); ++j) prompt[j] = static_cast<std::int32_t>((j * 131 + 17) % vocab);
    tick(prompt, true, false);
    for (std::size_t t = 0; t < 6 && !HasFatalFailure(); ++t) {
        if (t % 3 == 2) {
            tick(Toks{next, static_cast<std::int32_t>((t * 7 + 5) % vocab), static_cast<std::int32_t>((t * 13 + 2) % vocab)}, false,
                 t == 5);
        } else {
            tick(Toks{next}, false, t == 1);
        }
    }
    const hm::ReplayStats after = dev.model->replay_stats();
    EXPECT_EQ(after.recorded + after.replayed, before.recorded + before.replayed + 4)
        << "the 4 one-row decode steps keeping a device hidden go through the kept recordings (the prompt and the 3-row steps, "
           "which take the chunked GDN form, do not)";
    EXPECT_EQ(after.mtp_recorded + after.mtp_replayed, before.mtp_recorded + before.mtp_replayed + 7)
        << "each of the 7 MTP steps reading the trunk's device rows goes through the kept slot-5 recording";
    EXPECT_TRUE(dump_kv(qd->kv) == dump_kv(qh->kv)) << "trunk KV rows differ";
    EXPECT_TRUE(dump_kv(*qd->mtp_kv) == dump_kv(*qh->mtp_kv)) << "MTP KV rows differ";
    // A device buffer shorter than the step's rows is refused before anything runs.
    {
        std::vector<float> h(E, 0.5F);
        const Toks two{3, 4};
        const std::array<std::size_t, 1> r1{1};
        hm::MtpStep m;
        m.tokens = two;
        m.logit_rows = r1;
        m.first_position = static_cast<std::int32_t>(qd->mtp_kv->length()) + 1;
        m.kv = &*qd->mtp_kv;
        m.hidden_device = dev_of(*dev.be, h);
        const std::size_t len = qd->mtp_kv->length(), blocks = qd->mtp_kv->blocks().size();
        hm::StepResult o;
        EXPECT_THROW(dev.model->mtp_forward(std::vector{m}, o), halo::Error) << "one row of hidden for a 2-row MTP step";
        EXPECT_EQ(qd->mtp_kv->length(), len) << "a refused step leaves the MTP KV length alone";
        EXPECT_EQ(qd->mtp_kv->blocks().size(), blocks) << "a refused step reserves no MTP KV blocks";
    }
    // A batch: two sequences in one trunk forward (3 and 2 rows), each keeping its own rows on the device, then one
    // MTP batch reading each sequence's buffer into its own rows; against the same batch over the host rows.
    {
        auto ha = host.seq(), hb2 = host.seq(), da = dev.seq(), db = dev.seq();
        if (!ha->mtp_kv || !hb2->mtp_kv || !da->mtp_kv || !db->mtp_kv) GTEST_FAIL() << "the batch sequences need an MTP KV";
        const Toks ta{5, 9, 14}, tb{21, 2};
        const std::array<std::size_t, 1> la{2}, lb{1};
        const auto trunk = [&](SequenceState& q, const Toks& t, std::span<const std::size_t> r, bool device) {
            hm::SeqStep s;
            s.tokens = t;
            s.kv = &q.kv;
            s.gdn = &q.gdn;
            s.logit_rows = r;
            s.want_hidden = !device;
            s.want_hidden_device = device;
            return s;
        };
        hm::StepResult th, td;
        host.model->forward(std::vector{trunk(*ha, ta, la, false), trunk(*hb2, tb, lb, false)}, th);
        dev.model->forward(std::vector{trunk(*da, ta, la, true), trunk(*db, tb, lb, true)}, td);
        ASSERT_EQ(td.seqs.size(), 2U);
        for (std::size_t i = 0; i < 2; ++i) {
            ASSERT_NE(td.seqs[i].hidden_device, nullptr) << "batch sequence " << i << ": device hidden";
            EXPECT_TRUE(read_dev(*dev.be, *td.seqs[i].hidden_device, th.seqs[i].hidden.size()) == th.seqs[i].hidden)
                << "batch sequence " << i << ": its own device rows must equal its host rows";
        }
        const Toks ma{9, 14, th.seqs[0].argmax.at(0).index}, mb{2, th.seqs[1].argmax.at(0).index};
        const auto mtp = [&](SequenceState& q, const Toks& t, std::span<const std::size_t> r, const hm::StepResult& tr, std::size_t i,
                             bool device) {
            hm::MtpStep m;
            m.tokens = t;
            m.kv = &*q.mtp_kv;
            m.first_position = 1;
            m.logit_rows = r;
            m.want_hidden = true;
            if (device) {
                m.hidden_device = tr.seqs[i].hidden_device;
            } else {
                m.hidden = tr.seqs[i].hidden;
            }
            return m;
        };
        hm::StepResult mh, md;
        host.model->mtp_forward(std::vector{mtp(*ha, ma, la, th, 0, false), mtp(*hb2, mb, lb, th, 1, false)}, mh);
        dev.model->mtp_forward(std::vector{mtp(*da, ma, la, td, 0, true), mtp(*db, mb, lb, td, 1, true)}, md);
        for (std::size_t i = 0; i < 2; ++i) {
            EXPECT_EQ(md.seqs.at(i).argmax.at(0).index, mh.seqs.at(i).argmax.at(0).index) << "batch sequence " << i << ": MTP draft";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(md.seqs[i].argmax[0].value), std::bit_cast<std::uint32_t>(mh.seqs[i].argmax[0].value))
                << "batch sequence " << i << ": MTP draft logit bits";
            EXPECT_TRUE(md.seqs[i].hidden == mh.seqs[i].hidden) << "batch sequence " << i << ": MTP hidden rows";
        }
        EXPECT_TRUE(dump_kv(*da->mtp_kv) == dump_kv(*ha->mtp_kv)) << "batch sequence 0: MTP KV rows";
        EXPECT_TRUE(dump_kv(*db->mtp_kv) == dump_kv(*hb2->mtp_kv)) << "batch sequence 1: MTP KV rows";
    }
}

// next.md step 4, the Speculator's device-hidden prerequisite: under replay_decode a kept trunk step with
// SeqStep::want_hidden_device copies its rows into a fixed device buffer of the recording per sequence (part of the
// key), so a decode / verify step that keeps its hidden on the device replays instead of re-recording every tick. On a
// replay_decode model against the plain model fed through host rows: one-row decode steps, 3-row verify-shaped steps
// and a 2-sequence batch must hand out device rows equal to the host rows, argmax tokens and logit bits equal, the
// same buffer again once the caller dropped it, and most repeated steps replay. A caller still holding the buffer
// gets a fresh one (the step records) and its held rows are never overwritten; a step without want_hidden_device
// gets none; the trunk KVs end equal.
TEST_F(VulkanSpec, ReplayDecodeKeepsTheTrunkDeviceHiddenRowsInAFixedBufferPerSequence) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel host(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel dev(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    auto qh = host.seq(), qd = dev.seq(), hb = host.seq(), db = dev.seq();
    struct Drop {  // the kept recordings bind qd / db: drop them before those go
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*dev.model};
    const std::size_t E = host.model->n_embd();
    const auto vocab = static_cast<std::size_t>(host.model->n_vocab());
    // One trunk step per (host, dev) sequence pair, the same tokens: host rows on the plain model, device rows (when
    // `device`) on the replaying one. Returns the dev result; checks every row and the device rows against the host's.
    struct Pair {
        SequenceState* h;
        SequenceState* d;
        Toks toks;
    };
    const auto step = [&](std::vector<Pair> ps, bool device, const char* what) {
        std::vector<std::vector<std::size_t>> rows(ps.size());
        std::vector<hm::SeqStep> sh(ps.size()), sd(ps.size());
        for (std::size_t i = 0; i < ps.size(); ++i) {
            rows[i].resize(ps[i].toks.size());
            for (std::size_t j = 0; j < rows[i].size(); ++j) rows[i][j] = j;
            for (hm::SeqStep* s : {&sh[i], &sd[i]}) {
                s->tokens = ps[i].toks;
                s->logit_rows = rows[i];
                s->logits = hm::LogitsMode::Argmax;
                s->gdn_path = hm::GdnPath::Recurrent;
                s->n_state_slots = ps[i].toks.size() == 3 ? 3 : 0;  // a k = 2 verify keeps its rollback slots
            }
            sh[i].kv = &ps[i].h->kv;
            sh[i].gdn = &ps[i].h->gdn;
            sh[i].want_hidden = true;
            sd[i].kv = &ps[i].d->kv;
            sd[i].gdn = &ps[i].d->gdn;
            sd[i].want_hidden_device = device;
        }
        hm::StepResult th, td;
        host.model->forward(sh, th);
        dev.model->forward(sd, td);
        for (std::size_t i = 0; i < ps.size(); ++i) {
            if (sh[i].n_state_slots == 0) continue;
            ps[i].h->gdn.commit_rows_kept(3, 3);  // every verify row accepted
            ps[i].d->gdn.commit_rows_kept(3, 3);
        }
        for (std::size_t i = 0; i < ps.size(); ++i) {
            SCOPED_TRACE(std::string(what) + ", sequence " + std::to_string(i) + " fed " + str(ps[i].toks));
            for (std::size_t j = 0; j < rows[i].size(); ++j) {
                EXPECT_EQ(td.seqs.at(i).argmax.at(j).index, th.seqs.at(i).argmax.at(j).index) << "trunk argmax of row " << j;
                EXPECT_EQ(std::bit_cast<std::uint32_t>(td.seqs[i].argmax[j].value), std::bit_cast<std::uint32_t>(th.seqs[i].argmax[j].value))
                    << "trunk logit bits of row " << j;
            }
            EXPECT_TRUE(td.seqs[i].hidden.empty()) << "no host rows unless want_hidden";
            if (device) {
                if (td.seqs[i].hidden_device == nullptr) {
                    ADD_FAILURE() << "want_hidden_device must hand out a device buffer";
                    continue;
                }
                EXPECT_EQ(td.seqs[i].hidden_device->bytes(), th.seqs[i].hidden.size() * sizeof(float))
                    << "the buffer holds exactly this sequence's rows";
                EXPECT_TRUE(read_dev(*dev.be, *td.seqs[i].hidden_device, th.seqs[i].hidden.size()) == th.seqs[i].hidden)
                    << "the device hidden rows differ from the host hidden rows";
            } else {
                EXPECT_EQ(td.seqs[i].hidden_device, nullptr) << "no device hidden unless asked";
            }
        }
        if (ps.size() == 2 && device && td.seqs[0].hidden_device && td.seqs[1].hidden_device) {
            EXPECT_NE(td.seqs[0].hidden_device.get(), td.seqs[1].hidden_device.get()) << what << ": each sequence has its own buffer";
        }
        for (std::size_t i = 0; i < ps.size(); ++i) ps[i].toks = {th.seqs[i].argmax.back().index};
        return std::pair{std::move(td), std::move(th)};
    };
    const auto counts = [&] {
        const hm::ReplayStats r = dev.model->replay_stats();
        return std::pair{r.recorded, r.replayed};
    };
    Toks prompt(7);
    for (std::size_t j = 0; j < prompt.size(); ++j) prompt[j] = static_cast<std::int32_t>((j * 97 + 11) % vocab);
    std::int32_t next = step({{qh.get(), qd.get(), prompt}}, false, "prompt").second.seqs.at(0).argmax.back().index;

    // One-row decode steps, the buffer dropped after each: the same buffer comes back, and the steps replay.
    {
        const auto [rec0, rep0] = counts();
        const hb::Buffer* last = nullptr;
        std::size_t same = 0;
        constexpr std::size_t kSteps = 10;
        for (std::size_t t = 0; t < kSteps && !HasFatalFailure(); ++t) {
            auto [td, th] = step({{qh.get(), qd.get(), Toks{next}}}, true, ("decode step " + std::to_string(t)).c_str());
            next = th.seqs.at(0).argmax.back().index;
            if (td.seqs.at(0).hidden_device.get() == last) ++same;
            last = td.seqs[0].hidden_device.get();
        }
        const auto [rec1, rep1] = counts();
        EXPECT_EQ(rec1 + rep1 - rec0 - rep0, kSteps) << "every decode step goes through the kept recording";
        EXPECT_GE(rep1 - rep0, kSteps / 2) << "most repeated decode steps keeping a device hidden replay: " << rep1 - rep0 << " of " << kSteps;
        EXPECT_GE(same * 2, kSteps) << "a dropped buffer is handed out again: " << same << " of " << kSteps;
    }
    // want_hidden_device is part of the key: after replayable recordings with it (the loop above), a step without it
    // records (and gets no buffer); after replayable recordings without it, a step with it records and gets one.
    bool prev = true;  // the loop above kept device rows
    for (const bool device : {false, false, false, true}) {
        const auto [rec0, rep0] = counts();
        auto [td, th] = step({{qh.get(), qd.get(), Toks{next}}}, device, device ? "device step after plain ones" : "step without device rows");
        next = th.seqs.at(0).argmax.back().index;
        const auto [rec1, rep1] = counts();
        if (device != prev) EXPECT_EQ(rec1, rec0 + 1) << "a want_hidden_device change must re-record, not replay";
        prev = device;
    }
    // A caller still holding the buffer: the next step gets a fresh one and records; the held rows stay intact.
    {
        auto [td0, th0] = step({{qh.get(), qd.get(), Toks{next}}}, true, "step whose buffer is held");
        next = th0.seqs.at(0).argmax.back().index;
        const std::shared_ptr<hb::Buffer> held = td0.seqs.at(0).hidden_device;
        ASSERT_NE(held, nullptr);
        td0 = {};
        const auto [rec0, rep0] = counts();
        auto [td1, th1] = step({{qh.get(), qd.get(), Toks{next}}}, true, "step after a held buffer");
        next = th1.seqs.at(0).argmax.back().index;
        const auto [rec1, rep1] = counts();
        EXPECT_NE(td1.seqs.at(0).hidden_device.get(), held.get()) << "a kept step must not hand out (and overwrite) a buffer the caller holds";
        EXPECT_EQ(rep1, rep0) << "a held buffer must not be written by a replay";
        EXPECT_EQ(rec1, rec0 + 1) << "the step records into a fresh buffer";
        EXPECT_TRUE(read_dev(*dev.be, *held, E) == th0.seqs[0].hidden) << "the held device hidden was overwritten";
    }
    // 3-row verify-shaped steps, repeated: each replays once the shape repeats.
    {
        const auto [rec0, rep0] = counts();
        constexpr std::size_t kSteps = 6;
        for (std::size_t t = 0; t < kSteps && !HasFatalFailure(); ++t) {
            const Toks v{next, static_cast<std::int32_t>((t * 7 + 5) % vocab), static_cast<std::int32_t>((t * 13 + 2) % vocab)};
            next = step({{qh.get(), qd.get(), v}}, true, ("verify step " + std::to_string(t)).c_str()).second.seqs.at(0).argmax.back().index;
        }
        const auto [rec1, rep1] = counts();
        EXPECT_GE(rep1 - rep0, kSteps / 2) << "most repeated 3-row steps keeping a device hidden replay: " << rep1 - rep0 << " of " << kSteps;
    }
    EXPECT_TRUE(dump_kv(qd->kv) == dump_kv(qh->kv)) << "lone sequence: trunk KV rows differ";
    // A batch of two sequences: each its own buffer, the batch replays.
    {
        std::vector<Pair> ps{{qh.get(), qd.get(), Toks{next}}, {hb.get(), db.get(), Toks{3, 8}}};
        const auto [rec0, rep0] = counts();
        constexpr std::size_t kSteps = 6;
        for (std::size_t t = 0; t < kSteps && !HasFatalFailure(); ++t) {
            auto [td, th] = step(ps, true, ("batch step " + std::to_string(t)).c_str());
            for (std::size_t i = 0; i < ps.size(); ++i) ps[i].toks = {th.seqs.at(i).argmax.back().index};
        }
        const auto [rec1, rep1] = counts();
        EXPECT_EQ(rec1 + rep1 - rec0 - rep0, kSteps) << "every batch step goes through the kept recording";
        EXPECT_GE(rep1 - rep0, kSteps / 2) << "most repeated batch steps keeping device hidden rows replay: " << rep1 - rep0 << " of " << kSteps;
    }
    EXPECT_TRUE(dump_kv(qd->kv) == dump_kv(qh->kv)) << "batch sequence 0: trunk KV rows differ";
    EXPECT_TRUE(dump_kv(db->kv) == dump_kv(hb->kv)) << "batch sequence 1: trunk KV rows differ";
}

// next.md step 4, the trunk hidden on the device, Speculator side (SpecConfig::trunk_device_hidden): a decode verify
// that drafted keeps its rows' trunk hidden on the device, and the next tick's MTP depth-1 catch-up reads its first
// n_keep rows from there (MtpStep::hidden_device) instead of uploading the queue + last_hidden. Lockstep against the
// host-row Speculator: every tick's drafts and tokens, then the trunk KV, GDN state, carried hidden and MTP KV must be
// bit for bit equal. Forced drafts that equal plain greedy are all accepted, so the catch-up reads up to k + 1 device
// rows (a wrong row offset changes the MTP KV rows); real drafts on the tiny model are rejected (one row). The
// Speculator must count exactly the rows the previous verify left whenever the next tick drafts.
TEST_F(VulkanSpec, TrunkDeviceHiddenFeedsTheNextCatchUpBitwiseLikeTheHostRows) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    ASSERT_FALSE(vk.model->replay_decode());
    const auto make = [&](bool device_hidden, std::optional<bool> trunk) {
        SpecConfig c;
        c.max_draft = 3;
        c.gate.mode = GateMode::Always;
        c.device_hidden = device_hidden;
        c.chain = false;
        c.trunk_device_hidden = trunk;
        return Speculator(*vk.model, c);
    };
    // nullopt follows device_hidden on a model that does not replay decode steps; chained drafting never uses it.
    EXPECT_EQ(make(true, std::nullopt).config().trunk_device_hidden, std::optional<bool>(true)) << "nullopt + device_hidden, no replay_decode";
    EXPECT_EQ(make(false, std::nullopt).config().trunk_device_hidden, std::optional<bool>(false)) << "nullopt without device_hidden";
    constexpr std::size_t n_tokens = 24;
    for (const char* p : {"p0", "p1", "p2"}) {
        const Toks pr = prompt(p);
        // A prompt within mtp_flush_rows keeps its rows on the device for the first catch-up; a longer one is
        // flushed right after the prefill (from its device rows: no buffer remains; p0 has 150 rows, p1 4).
        const std::size_t pre_rows = pr.size() <= SpecConfig{}.mtp_flush_rows ? pr.size() : 0;
        auto off = vk.spec(GateMode::Off, false, false);
        auto so = vk.seq();
        const Toks plain = generate(off, *so, pr, n_tokens + 4, 0).tokens;
        ASSERT_EQ(plain.size(), n_tokens + 4);
        for (const bool forced : {false, true}) {
            for (const bool dh : {false, true}) {
                for (const std::size_t k : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
                    SCOPED_TRACE(std::string(p) + (forced ? " forced" : " real") + (dh ? " +device_hidden" : "") +
                                 " k=" + std::to_string(k));
                    auto host = make(false, false);
                    auto dev = make(dh, true);
                    ASSERT_EQ(dev.config().trunk_device_hidden, std::optional<bool>(true));
                    auto qa = vk.seq();
                    auto qb = vk.seq();
                    StepRequest pre;
                    pre.prefill = pr;
                    pre.seq = qa.get();
                    Toks ta = step1(host, pre).out.at(0).tokens;
                    pre.seq = qb.get();
                    ASSERT_EQ(step1(dev, pre).out.at(0).tokens, ta) << "prefill token";
                    ASSERT_EQ(qb->hidden_device != nullptr, pre_rows > 0) << "device rows after a " << pr.size() << "-row prefill";
                    if (pre_rows > 0) {
                        EXPECT_EQ(qb->hidden_device_rows, pre_rows) << "prefill device rows = the prompt's rows";
                        EXPECT_EQ(qb->hidden_device_rows, qb->mtp_queue_size() + 1) << "prefill device rows = queue + last_hidden";
                    }
                    EXPECT_FALSE(qa->hidden_device) << "explicit false keeps no device rows after the prefill";
                    std::uint64_t expect_rows = 0;
                    std::size_t prev_rows = pre_rows;  // device rows the previous tick left (0: none)
                    std::size_t ticks = 0;
                    while (ta.size() < n_tokens) {
                        StepRequest r;
                        r.token = ta.back();
                        r.max_draft = k;
                        r.max_emit = n_tokens - ta.size();
                        const std::size_t pos = ta.size() - 1;  // r.token = plain[pos]; draft j = plain[pos + j]
                        const std::size_t nf = forced ? std::min(k, r.max_emit - 1) : 0;
                        if (nf > 0) r.forced_drafts = std::span(plain).subspan(pos + 1, nf);
                        r.seq = qa.get();
                        const Tick a = step1(host, r);
                        r.seq = qb.get();
                        const std::uint64_t rows0 = dev.metrics().trunk_device_rows;
                        const Tick b = step1(dev, r);
                        SCOPED_TRACE("tick " + std::to_string(ticks) + " at length " + std::to_string(qa->length()));
                        ASSERT_FALSE(a.out.at(0).tokens.empty()) << "the host speculator emitted no token";
                        EXPECT_EQ(b.out.at(0).drafts, a.out[0].drafts) << "drafts, device rows vs host rows";
                        ASSERT_EQ(b.out[0].tokens, a.out[0].tokens)
                            << "emitted tokens, device rows " << str(b.out[0].tokens) << " vs host rows " << str(a.out[0].tokens);
                        const bool drafted = b.seqs.at(0).mtp_flushed;
                        if (drafted) expect_rows += prev_rows;
                        EXPECT_EQ(dev.metrics().trunk_device_rows - rows0, drafted ? prev_rows : 0)
                            << "depth-1 rows read from the previous verify's device hidden";
                        prev_rows = b.seqs[0].k > 0 && b.seqs[0].mtp_flushed && !b.seqs[0].alt_win ? b.out[0].n_keep : 0;
                        EXPECT_EQ(qb->hidden_device != nullptr, prev_rows > 0) << "device rows kept for the next tick";
                        if (prev_rows > 0) {
                            EXPECT_EQ(qb->hidden_device_rows, prev_rows) << "kept rows = the committed rows";
                            EXPECT_EQ(qb->hidden_device_rows, qb->mtp_queue_size() + 1) << "kept rows = queue + last_hidden";
                        }
                        ta.insert(ta.end(), a.out[0].tokens.begin(), a.out[0].tokens.end());
                        ++ticks;
                    }
                    EXPECT_EQ(Toks(ta.begin(), ta.end()), Toks(plain.begin(), plain.begin() + static_cast<std::ptrdiff_t>(ta.size())))
                        << "MTP greedy must equal plain greedy";
                    EXPECT_EQ(dev.metrics().trunk_device_rows, expect_rows) << "device rows read over the run";
                    EXPECT_GE(dev.metrics().trunk_device_rows, pre_rows + ticks - 1)
                        << "the first tick reads a short prompt's device rows, every later one the previous verify's";
                    if (forced) EXPECT_GT(dev.metrics().trunk_device_rows, ticks) << "accepted drafts make several-row catch-ups";
                    EXPECT_EQ(host.metrics().trunk_device_rows, 0u) << "explicit false keeps the host rows";
                    expect_same_state(dev, *qb, host, *qa, "device-row catch-up vs host rows");
                    // flush_mtp moved every queued row into the MTP KV: only a one-row buffer (= last_hidden, the
                    // queue was empty and not flushed) may stay; a longer one would cover rows that are gone.
                    if (qb->hidden_device) EXPECT_EQ(qb->hidden_device_rows, 1u) << "device rows kept past flush_mtp";
                }
            }
        }
    }
}

// A prefill keeps its rows on the device only when they are exactly the next catch-up's and that catch-up can draft:
// a whole prompt in one greedy step (nothing queued before it) whose queue stays below mtp_flush_rows. A chunk that
// leaves the prompt unfinished keeps none (the next chunk queues its last_hidden first), nor does the chunk after it,
// nor a non-greedy prefill. A prompt at the flush threshold keeps them too, for step()'s flush right after the tick
// (TrunkDeviceHiddenFlushesALongFirstPrefillChunkFromTheDeviceRows); here the prefill runs via draft_verify + commit,
// so nothing flushes and the first catch-up reads all of them. Lockstep against the host-row Speculator: the decode
// that follows must equal it bit for bit, and the first decode tick reads exactly the kept rows.
TEST_F(VulkanSpec, TrunkDeviceHiddenKeepsAPrefillOnlyWhenItsRowsAreTheNextBlock) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    const auto make = [&](bool trunk, std::size_t flush) {
        SpecConfig c;
        c.max_draft = 2;
        c.gate.mode = GateMode::Always;
        c.device_hidden = false;
        c.chain = false;
        c.trunk_device_hidden = trunk;
        c.mtp_flush_rows = flush;
        return Speculator(*vk.model, c);
    };
    const Toks pr = prompt("p1");
    ASSERT_GE(pr.size(), 4u) << "p1 must split into two chunks of at least 2 rows";
    const std::size_t n = pr.size();
    const std::size_t half = n / 2;
    struct Case {
        const char* name;
        std::size_t flush;
        std::size_t split;  // rows of the first chunk; n = one chunk
        std::size_t kept;   // device rows expected after the last chunk (0 = none)
        std::size_t first;  // device rows expected after the first chunk
        bool greedy = true;
    };
    const Case cases[] = {
        {"one chunk below the flush threshold", 64, n, n, n},
        {"one chunk, queue one row below the threshold", n, n, n, n},
        {"one chunk, queue at the threshold (kept for the flush)", n - 1, n, n, n},
        {"two chunks", 64, half, 0, 0},
        {"one chunk, non-greedy", 64, n, 0, 0, false},
    };
    constexpr std::size_t n_tokens = 12;
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        auto host = make(false, c.flush);
        auto dev = make(true, c.flush);
        auto qa = vk.seq();
        auto qb = vk.seq();
        const auto prefill = [&c](Speculator& sp, SequenceState& q, std::span<const std::int32_t> chunk, bool last) {
            StepRequest r;
            r.seq = &q;
            r.greedy = c.greedy;
            r.prefill = chunk;
            r.want_output = last;
            Tick t;
            sp.draft_verify(std::span(&r, 1), t);
            sp.commit(std::span(&r, 1), t);
            return t;
        };
        const std::span<const std::int32_t> all(pr);
        Tick ta = prefill(host, *qa, all.first(c.split), c.split == n);
        Tick tb = prefill(dev, *qb, all.first(c.split), c.split == n);
        EXPECT_EQ(qb->hidden_device != nullptr, c.first > 0) << "device rows after the first chunk";
        if (qb->hidden_device) {
            EXPECT_EQ(qb->hidden_device_rows, c.first) << "first chunk's device rows";
            EXPECT_EQ(qb->hidden_device_rows, qb->mtp_queue_size() + 1) << "first chunk's rows = queue + last_hidden";
        }
        if (c.split < n) {
            ta = prefill(host, *qa, all.subspan(c.split), true);
            tb = prefill(dev, *qb, all.subspan(c.split), true);
        }
        EXPECT_FALSE(qa->hidden_device) << "the host-row speculator keeps no device rows";
        EXPECT_EQ(qb->hidden_device != nullptr, c.kept > 0) << "device rows after the prompt";
        if (qb->hidden_device) EXPECT_EQ(qb->hidden_device_rows, c.kept) << "prompt device rows";
        Toks toks = ta.out.at(0).tokens;
        ASSERT_EQ(tb.out.at(0).tokens, toks) << "prefill token";
        if (!c.greedy) {  // a non-greedy prefill returns the last row's logits: continue greedily from their argmax
            const std::vector<float>& la = ta.out[0].logits;
            ASSERT_FALSE(la.empty()) << "non-greedy prefill logits";
            ASSERT_TRUE(tb.out[0].logits == la) << "non-greedy prefill logits, device rows vs host rows";
            toks = {static_cast<std::int32_t>(std::max_element(la.begin(), la.end()) - la.begin())};
        }
        std::size_t ticks = 0;
        while (toks.size() < n_tokens) {
            StepRequest r;
            r.token = toks.back();
            r.max_draft = 2;
            r.max_emit = n_tokens - toks.size();
            r.seq = qa.get();
            const Tick a = step1(host, r);
            r.seq = qb.get();
            const std::uint64_t rows0 = dev.metrics().trunk_device_rows;
            const Tick b = step1(dev, r);
            SCOPED_TRACE("tick " + std::to_string(ticks));
            ASSERT_FALSE(a.out.at(0).tokens.empty()) << "the host speculator emitted no token";
            EXPECT_EQ(b.out.at(0).drafts, a.out[0].drafts) << "drafts, device rows vs host rows";
            ASSERT_EQ(b.out[0].tokens, a.out[0].tokens)
                << "emitted tokens, device rows " << str(b.out[0].tokens) << " vs host rows " << str(a.out[0].tokens);
            if (ticks == 0) {
                EXPECT_EQ(dev.metrics().trunk_device_rows - rows0, c.kept) << "the first catch-up reads the prompt's device rows";
            }
            toks.insert(toks.end(), a.out[0].tokens.begin(), a.out[0].tokens.end());
            ++ticks;
        }
        EXPECT_EQ(host.metrics().trunk_device_rows, 0u) << "explicit false keeps the host rows";
        expect_same_state(dev, *qb, host, *qa, "prefill device rows vs host rows");
    }
}

// A sequence's first prefill chunk with more rows than mtp_flush_rows keeps its trunk hidden on the device, and the
// flush right after the tick (step()) moves its queue (rows 0..n-2) into the MTP KV from there instead of uploading
// it, greedy or not, last chunk or not. A later chunk's queue starts with the previous chunk's last_hidden, so it is
// flushed from the host rows. Lockstep against the host-row Speculator: the MTP KV after the prefill, the decode that
// follows and the final state bit for bit; the buffer never outlives the flush. A buffer whose bookkeeping no longer
// matches the sequence (rows, length or MTP KV length off) is not read: flush_mtp falls back to the host rows.
TEST_F(VulkanSpec, TrunkDeviceHiddenFlushesALongFirstPrefillChunkFromTheDeviceRows) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    const auto make = [&](bool trunk, std::size_t flush) {
        SpecConfig c;
        c.max_draft = 2;
        c.gate.mode = GateMode::Always;
        c.device_hidden = false;
        c.chain = false;
        c.trunk_device_hidden = trunk;
        c.mtp_flush_rows = flush;
        return Speculator(*vk.model, c);
    };
    const Toks pr = prompt("p0");
    ASSERT_GE(pr.size(), 120u) << "p0 must be long enough for a 100-row first chunk";
    const std::size_t n = pr.size();
    struct Case {
        const char* name;
        std::size_t flush;
        std::size_t split;       // rows of the first chunk; n = one chunk
        std::size_t flushed;     // rows flush_mtp read from the device over the prefill (0 = none)
        std::size_t kept;        // device rows left after the prefill (a short whole prompt's, for the first catch-up)
        bool greedy = true;
    };
    const Case cases[] = {
        {"one chunk over the flush threshold", 64, n, n - 1, 0},
        {"one chunk, queue at the threshold", n - 1, n, n - 1, 0},
        {"one chunk, queue one row below the threshold (no flush)", n, n, 0, n},
        {"one chunk over the threshold, non-greedy", 64, n, n - 1, 0, false},
        {"first chunk over the threshold, second below", 64, 100, 99, 0},
        {"both chunks over the threshold (the second from the host rows)", 32, 100, 99, 0},
        {"first chunk at exactly the threshold's rows (queue one below: none)", 100, 100, 0, 0},
        {"one chunk over the VRAM cap (kDeviceFlushChunks x threshold): host rows", n / kDeviceFlushChunks, n, 0, 0},
        {"first chunk exactly at the VRAM cap", n / kDeviceFlushChunks, kDeviceFlushChunks * (n / kDeviceFlushChunks),
         kDeviceFlushChunks * (n / kDeviceFlushChunks) - 1, 0},
    };
    constexpr std::size_t n_tokens = 12;
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        auto host = make(false, c.flush);
        auto dev = make(true, c.flush);
        auto qa = vk.seq();
        auto qb = vk.seq();
        const auto prefill = [&c](Speculator& sp, SequenceState& q, std::span<const std::int32_t> chunk, bool last) {
            StepRequest r;
            r.seq = &q;
            r.greedy = c.greedy;
            r.prefill = chunk;
            r.want_output = last;
            return step1(sp, r);
        };
        const std::span<const std::int32_t> all(pr);
        Tick ta = prefill(host, *qa, all.first(c.split), c.split == n);
        Tick tb = prefill(dev, *qb, all.first(c.split), c.split == n);
        if (c.split < n) {
            EXPECT_EQ(dev.metrics().trunk_device_flush_rows, c.flushed) << "rows the first chunk's flush read from the device";
            EXPECT_FALSE(qb->hidden_device) << "device rows left after the first chunk";
            ta = prefill(host, *qa, all.subspan(c.split), true);
            tb = prefill(dev, *qb, all.subspan(c.split), true);
        }
        EXPECT_EQ(dev.metrics().trunk_device_flush_rows, c.flushed) << "rows flush_mtp read from the device";
        EXPECT_EQ(dev.metrics().mtp_flush_rows, host.metrics().mtp_flush_rows) << "rows flushed, device vs host";
        EXPECT_EQ(host.metrics().trunk_device_flush_rows, 0u) << "explicit false flushes from the host rows";
        EXPECT_EQ(qb->hidden_device != nullptr, c.kept > 0) << "device rows after the prompt";
        if (qb->hidden_device) EXPECT_EQ(qb->hidden_device_rows, c.kept) << "short prompt device rows";
        ASSERT_TRUE(qa->mtp_kv && qb->mtp_kv) << "both sequences keep their MTP KV";
        EXPECT_EQ(qb->mtp_kv->length(), qa->mtp_kv->length()) << "MTP KV length after the prefill";
        EXPECT_EQ(qb->mtp_queue_size(), qa->mtp_queue_size()) << "MTP queue after the prefill";
        EXPECT_TRUE(dump_kv(*qb->mtp_kv) == dump_kv(*qa->mtp_kv)) << "MTP KV rows after the prefill, device vs host flush";
        Toks toks = ta.out.at(0).tokens;
        ASSERT_EQ(tb.out.at(0).tokens, toks) << "prefill token";
        if (!c.greedy) {  // a non-greedy prefill returns the last row's logits: continue greedily from their argmax
            const std::vector<float>& la = ta.out[0].logits;
            ASSERT_FALSE(la.empty()) << "non-greedy prefill logits";
            ASSERT_TRUE(tb.out[0].logits == la) << "non-greedy prefill logits, device rows vs host rows";
            toks = {static_cast<std::int32_t>(std::max_element(la.begin(), la.end()) - la.begin())};
        }
        while (toks.size() < n_tokens) {
            StepRequest r;
            r.token = toks.back();
            r.max_draft = 2;
            r.max_emit = n_tokens - toks.size();
            r.seq = qa.get();
            const Tick a = step1(host, r);
            r.seq = qb.get();
            const Tick b = step1(dev, r);
            ASSERT_FALSE(a.out.at(0).tokens.empty()) << "the host speculator emitted no token";
            EXPECT_EQ(b.out.at(0).drafts, a.out[0].drafts) << "drafts, device-flushed prompt vs host";
            ASSERT_EQ(b.out[0].tokens, a.out[0].tokens)
                << "emitted tokens, device-flushed prompt " << str(b.out[0].tokens) << " vs host " << str(a.out[0].tokens);
            toks.insert(toks.end(), a.out[0].tokens.begin(), a.out[0].tokens.end());
        }
        expect_same_state(dev, *qb, host, *qa, "prompt flushed from the device rows vs host rows");
    }

    // flush_mtp called directly on a long prompt's kept rows (draft_verify + commit: no flush yet): it reads them
    // only while all three bookkeeping fields match, and drops the buffer either way.
    enum class Stale { None, Rows, Length, MtpLength };
    for (const Stale stale : {Stale::None, Stale::Rows, Stale::Length, Stale::MtpLength}) {
        SCOPED_TRACE("direct flush, stale field " + std::to_string(static_cast<int>(stale)));
        auto host = make(false, 64);
        auto dev = make(true, 64);
        auto qa = vk.seq();
        auto qb = vk.seq();
        for (auto [sp, q] : {std::pair{&host, qa.get()}, std::pair{&dev, qb.get()}}) {
            StepRequest r;
            r.seq = q;
            r.prefill = pr;
            Tick t;
            sp->draft_verify(std::span(&r, 1), t);
            sp->commit(std::span(&r, 1), t);
        }
        ASSERT_TRUE(qb->hidden_device) << "a long first chunk keeps its rows for the flush";
        ASSERT_EQ(qb->hidden_device_rows, n) << "kept rows = the chunk's rows";
        ASSERT_EQ(qb->hidden_device_rows, qb->mtp_queue_size() + 1) << "kept rows = queue + last_hidden";
        EXPECT_FALSE(qa->hidden_device) << "the host-row speculator keeps no device rows";
        if (stale == Stale::Rows) qb->hidden_device_rows += 1;
        if (stale == Stale::Length) qb->hidden_device_len -= 1;
        if (stale == Stale::MtpLength) qb->hidden_device_mtp_len += 1;
        SequenceState* pa[] = {qa.get()};
        SequenceState* pb[] = {qb.get()};
        host.flush_mtp(pa);
        dev.flush_mtp(pb);
        EXPECT_EQ(dev.metrics().trunk_device_flush_rows, stale == Stale::None ? n - 1 : 0)
            << "rows read from the device (a stale buffer must not be read)";
        EXPECT_FALSE(qb->hidden_device) << "flush_mtp drops the buffer, read or not";
        EXPECT_EQ(qb->mtp_queue_size(), 0u) << "queue flushed";
        ASSERT_TRUE(qa->mtp_kv && qb->mtp_kv) << "both sequences keep their MTP KV";
        EXPECT_TRUE(dump_kv(*qb->mtp_kv) == dump_kv(*qa->mtp_kv)) << "MTP KV rows, direct flush vs host";
    }

    // A decode verify's kept rows are read the same way when the engine flushes a retiring sequence (cache_retired):
    // a short prompt, then one tick whose forced drafts (= plain greedy) are all accepted leaves 3 kept rows, queue 2.
    {
        SCOPED_TRACE("direct flush of a decode verify's kept rows");
        const Toks p1 = prompt("p1");
        auto off = vk.spec(GateMode::Off, false, false);
        auto so = vk.seq();
        const Toks plain = generate(off, *so, p1, 4, 0).tokens;
        ASSERT_EQ(plain.size(), 4u);
        auto host = make(false, 64);
        auto dev = make(true, 64);
        auto qa = vk.seq();
        auto qb = vk.seq();
        for (auto [sp, q] : {std::pair{&host, qa.get()}, std::pair{&dev, qb.get()}}) {
            StepRequest pre;
            pre.seq = q;
            pre.prefill = p1;
            ASSERT_EQ(step1(*sp, pre).out.at(0).tokens, Toks{plain[0]}) << "prefill token";
            StepRequest r;
            r.seq = q;
            r.token = plain[0];
            r.max_draft = 2;
            r.max_emit = 3;
            r.forced_drafts = std::span(plain).subspan(1, 2);
            ASSERT_EQ(step1(*sp, r).out.at(0).tokens, Toks(plain.begin() + 1, plain.end())) << "all forced drafts accepted";
        }
        ASSERT_TRUE(qb->hidden_device) << "the verify kept its rows";
        ASSERT_EQ(qb->hidden_device_rows, 3u) << "kept rows = the committed rows";
        ASSERT_EQ(qb->mtp_queue_size(), 2u) << "queue = kept rows - 1";
        const std::uint64_t flushed0 = dev.metrics().trunk_device_flush_rows;
        SequenceState* pa[] = {qa.get()};
        SequenceState* pb[] = {qb.get()};
        host.flush_mtp(pa);
        dev.flush_mtp(pb);
        EXPECT_EQ(dev.metrics().trunk_device_flush_rows - flushed0, 2u) << "the queue read from the verify's device rows";
        EXPECT_FALSE(qb->hidden_device) << "flush_mtp drops the buffer";
        ASSERT_TRUE(qa->mtp_kv && qb->mtp_kv) << "both sequences keep their MTP KV";
        EXPECT_TRUE(dump_kv(*qb->mtp_kv) == dump_kv(*qa->mtp_kv)) << "MTP KV rows, decode rows flushed from the device vs host";
    }
}

// The same under replay_decode: the catch-up reads the device rows through its own kept MTP recording (slot 5, slice
// 3h; keyed weakly on the trunk's buffer) and drops them before the verify, so the kept trunk recording still replays
// most verify steps (a buffer the Speculator, or the MTP recording, still held would make every one re-record), and
// at k = 1 (the catch-up is the tick's only MTP step) most catch-ups replay too. nullopt follows device_hidden there.
TEST_F(VulkanSpec, TrunkDeviceHiddenUnderReplayDecodeStillReplaysTheVerify) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    const auto make = [](const VkModel& m, std::optional<bool> trunk) {
        SpecConfig c;
        c.max_draft = 3;
        c.gate.mode = GateMode::Always;
        c.device_hidden = true;
        c.chain = false;
        c.trunk_device_hidden = trunk;
        return Speculator(*m.model, c);
    };
    EXPECT_EQ(make(rep, std::nullopt).config().trunk_device_hidden, std::optional<bool>(true))
        << "nullopt under replay_decode follows device_hidden";
    constexpr std::size_t n_tokens = 40;
    for (const char* p : {"p0", "p1"}) {
        for (const std::size_t k : {std::size_t{1}, std::size_t{3}}) {
            SCOPED_TRACE(std::string(p) + " k=" + std::to_string(k));
            auto sa = make(plain, false);
            auto sb = make(rep, std::nullopt);
            auto qa = plain.seq();
            auto qb = rep.seq();
            struct Drop {  // the kept recordings bind qb: drop them before qb goes, even on an early return
                const hm::Qwen35& m;
                ~Drop() { m.drop_replays(); }
            } const drop{*rep.model};
            const hm::ReplayStats before = rep.model->replay_stats();
            const Toks pr = prompt(p);
            StepRequest pre;
            pre.prefill = pr;
            pre.seq = qa.get();
            Toks ta = step1(sa, pre).out.at(0).tokens;
            pre.seq = qb.get();
            ASSERT_EQ(step1(sb, pre).out.at(0).tokens, ta) << "prefill token";
            std::size_t ticks = 0;
            while (ta.size() < n_tokens) {
                StepRequest r;
                r.token = ta.back();
                r.max_draft = k;
                r.max_emit = n_tokens - ta.size();
                r.seq = qa.get();
                const Tick a = step1(sa, r);
                r.seq = qb.get();
                const Tick b = step1(sb, r);
                SCOPED_TRACE("tick " + std::to_string(ticks));
                ASSERT_FALSE(a.out.at(0).tokens.empty()) << "the plain speculator emitted no token";
                EXPECT_EQ(b.out.at(0).drafts, a.out[0].drafts) << "drafts, replay + device rows vs plain host rows";
                ASSERT_EQ(b.out[0].tokens, a.out[0].tokens) << "emitted tokens";
                ta.insert(ta.end(), a.out[0].tokens.begin(), a.out[0].tokens.end());
                ++ticks;
            }
            const hm::ReplayStats st = rep.model->replay_stats();
            const std::uint64_t rec = st.recorded - before.recorded, played = st.replayed - before.replayed;
            EXPECT_EQ(rec + played, ticks) << "every verify goes through the kept recording";
            EXPECT_GE(played * 2, ticks) << "most verify steps should replay with the device rows dropped in time: " << played
                                          << " of " << ticks << " (recorded " << rec << ")";
            EXPECT_GE(sb.metrics().trunk_device_rows, ticks - 1) << "every tick after the first reads device rows";
            const std::uint64_t mrec = st.mtp_recorded - before.mtp_recorded, mplayed = st.mtp_replayed - before.mtp_replayed;
            EXPECT_EQ(mrec + mplayed, sb.metrics().drafted)
                << "every draft depth goes through a kept MTP recording (recorded " << mrec << ", replayed " << mplayed << ")";
            if (k == 1) {
                EXPECT_GE(mplayed * 2, ticks) << "most device-row catch-ups should replay: " << mplayed << " of " << ticks
                                              << " (recorded " << mrec << ")";
            }
            expect_same_state(sb, *qb, sa, *qa, "replay + device rows vs plain host rows");
        }
    }
}

// Under replay_decode the trunk keeps device rows only in a tick of one sequence: two sequences decoding together
// keep host rows, so each tick's batched depth-1 drafts (k = 1: the tick's only MTP step) replay through the batch
// recording instead of taking the plain path for their device rows. The first batched tick after the lone prefills
// may still read the prompts' device rows (once); after it no tick reads any. Tokens, drafts and every state equal a
// host-row Speculator running the same batches on the plain model.
TEST_F(VulkanSpec, TrunkDeviceHiddenUnderReplayDecodeKeepsHostRowsInBatchedTicks) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    const auto make = [](const VkModel& m, std::optional<bool> trunk) {
        SpecConfig c;
        c.max_draft = 1;
        c.gate.mode = GateMode::Always;
        c.device_hidden = true;
        c.chain = false;
        c.trunk_device_hidden = trunk;
        return Speculator(*m.model, c);
    };
    auto sa = make(plain, false);
    auto sb = make(rep, std::nullopt);
    ASSERT_EQ(sb.config().trunk_device_hidden, std::optional<bool>(true)) << "nullopt follows device_hidden";
    constexpr std::size_t n_seq = 2, n_tokens = 30;
    std::vector<std::unique_ptr<SequenceState>> qa, qb;
    struct Drop {  // the kept recordings bind qb: drop them before qb goes, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    std::vector<Toks> got(n_seq);
    const char* const names[n_seq] = {"p1", "p2"};
    for (std::size_t i = 0; i < n_seq; ++i) {
        qa.push_back(plain.seq());
        qb.push_back(rep.seq());
        const Toks pr = prompt(names[i]);
        StepRequest pre;
        pre.prefill = pr;
        pre.seq = qa[i].get();
        got[i] = step1(sa, pre).out.at(0).tokens;
        pre.seq = qb[i].get();
        ASSERT_EQ(step1(sb, pre).out.at(0).tokens, got[i]) << "prefill token of " << names[i];
    }
    const hm::ReplayStats before = rep.model->replay_stats();
    std::uint64_t dev_rows_after_first = 0;
    std::size_t ticks = 0;
    while (got[0].size() < n_tokens && got[1].size() < n_tokens) {
        std::vector<StepRequest> ra(n_seq), rb(n_seq);
        for (std::size_t i = 0; i < n_seq; ++i) {
            ra[i].token = got[i].back();
            ra[i].max_draft = 1;
            ra[i].max_emit = n_tokens - got[i].size();
            ra[i].seq = qa[i].get();
            rb[i] = ra[i];
            rb[i].seq = qb[i].get();
        }
        Tick a, b;
        sa.step(ra, a);
        sb.step(rb, b);
        SCOPED_TRACE("batched tick " + std::to_string(ticks));
        for (std::size_t i = 0; i < n_seq; ++i) {
            ASSERT_FALSE(a.out.at(i).tokens.empty()) << "seq " << i << ": the plain speculator emitted no token";
            EXPECT_EQ(b.out.at(i).drafts, a.out[i].drafts) << "seq " << i << ": drafts";
            ASSERT_EQ(b.out[i].tokens, a.out[i].tokens) << "seq " << i << ": emitted tokens";
            got[i].insert(got[i].end(), a.out[i].tokens.begin(), a.out[i].tokens.end());
        }
        if (ticks++ == 0) dev_rows_after_first = sb.metrics().trunk_device_rows;
    }
    ASSERT_GE(ticks, 4u) << "too few batched ticks to judge";
    EXPECT_EQ(sb.metrics().trunk_device_rows, dev_rows_after_first)
        << "no batched verify may keep device rows under replay_decode (the next catch-up would read them)";
    const hm::ReplayStats st = rep.model->replay_stats();
    const std::uint64_t mplayed = st.mtp_replayed - before.mtp_replayed, mrec = st.mtp_recorded - before.mtp_recorded;
    EXPECT_GE(mplayed * 2, ticks) << "most batched depth-1 drafts should replay: " << mplayed << " of " << ticks
                                  << " (recorded " << mrec << ")";
    for (std::size_t i = 0; i < n_seq; ++i) {
        expect_same_state(sb, *qb[i], sa, *qa[i], std::string("batched replay vs plain host rows, ") + names[i]);
    }
}

// next.md step 4 slice 3e-ii at the forward level: fused draft + verify ticks (mtp_draft_chain_verify of one
// sequence, host hidden) through the replaying model's kept chain recording, against the plain model's fused tick.
// The tokens, hidden rows and lengths change every tick (a replay must re-read every word), the trunk and MTP KVs are
// rolled back as the Speculator would, the block tables grow every 16 rows, and each key field changes alone once per
// cycle: k (3 -> 2), the depth-1 row count (a kept draft makes a 2-row catch-up), the verify's want_hidden and
// first_position - MTP KV length. Every draft, every verify row (the tiny model rejects the drafts, so the
// Speculator test below never reads rows 1..k), the hidden rows, both StepResult costs and the final trunk KV, GDN
// state and MTP KV must equal the plain model's, and the repeated shape replays.
TEST_F(VulkanSpec, ReplayedFusedTicksAreBitwiseThePlainFusedTickOnEveryRow) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    ASSERT_TRUE(plain.model->has_mtp()) << "the tiny model needs its MTP block for this test";
    auto qp = plain.seq(), qr = rep.seq();
    struct Drop {  // the kept recordings bind qr: drop them before qr goes, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    const std::size_t E = plain.model->n_embd();
    const auto vocab = static_cast<std::size_t>(plain.model->n_vocab());
    struct Shape {
        std::size_t k = 3;
        bool hidden = true;
        std::int32_t off = 1;  // first_position - MTP KV length (the Speculator's + 1)
    };
    // A key change re-records into fresh buffers, which the next tick records over again before anything replays,
    // so each field changes after at least two ticks of the same key (a replayable recording): a key check that missed
    // it would replay. Per 24 ticks: off on tick 1, k on 6-7, want_hidden on 12, the 2-row depth 1 on 18.
    const auto shape_of = [](std::size_t i) {
        switch (i % 24) {
            case 1: return Shape{.off = 2};
            case 6:
            case 7: return Shape{.k = 2};
            case 12: return Shape{.hidden = false};
            default: return Shape{};
        }
    };
    // The verify keeps one row (every draft rejected) except on tick 17 of each 24, which keeps two, so tick 18's
    // depth 1 catches up 2 rows.
    const auto kept_of = [](std::size_t i) { return i % 24 == 17 ? std::size_t{2} : std::size_t{1}; };
    const Toks pr = prompt("p0");
    std::int32_t next = 0;
    {
        const std::array<std::size_t, 1> last{pr.size() - 1};
        hm::SeqStep s;
        s.tokens = pr;
        s.logit_rows = last;
        s.prefill = true;
        hm::StepResult op, orr;
        s.kv = &qp->kv;
        s.gdn = &qp->gdn;
        plain.model->forward(std::vector{s}, op);
        s.kv = &qr->kv;
        s.gdn = &qr->gdn;
        rep.model->forward(std::vector{s}, orr);
        next = op.seqs.at(0).argmax.at(0).index;
        ASSERT_EQ(orr.seqs.at(0).argmax.at(0).index, next) << "prefill argmax";
        // The MTP KV one row behind the trunk (the first tick's depth 1 is x alone, at MTP position L).
        const Toks mt(pr.size() - 1, 7);
        const std::vector<float> mh(mt.size() * E, 0.125F);
        hm::MtpStep m;
        m.tokens = mt;
        m.hidden = mh;
        m.logits = hm::LogitsMode::None;
        m.first_position = 1;
        hm::StepResult mo;
        m.kv = &*qp->mtp_kv;
        plain.model->mtp_forward(std::vector{m}, mo);
        m.kv = &*qr->mtp_kv;
        rep.model->mtp_forward(std::vector{m}, mo);
    }
    const hm::ReplayStats before = rep.model->replay_stats();
    constexpr std::size_t n_ticks = 48;
    std::size_t n = 1;  // this tick's depth-1 rows: the previous tick's kept rows
    std::optional<std::tuple<std::size_t, std::size_t, bool, std::int32_t>> last_key;
    for (std::size_t i = 0; i < n_ticks; ++i) {
        const Shape sh = shape_of(i);
        const std::size_t T = qp->kv.length();
        SCOPED_TRACE("fused tick " + std::to_string(i) + " (k " + std::to_string(sh.k) + ", depth-1 rows " + std::to_string(n) +
                     (sh.hidden ? ", hidden" : "") + ", off " + std::to_string(sh.off) + ") at length " + std::to_string(T));
        // The MTP KV ends n + off - 1 rows short of the trunk: depth 1's last row (x) sits at MTP position T.
        const std::size_t mlen = T - n - static_cast<std::size_t>(sh.off - 1);
        ASSERT_LE(mlen, qp->mtp_kv->length()) << "the MTP KV must only roll back";
        qp->mtp_kv->truncate(mlen);
        qr->mtp_kv->truncate(mlen);
        Toks mt(n);
        for (std::size_t j = 0; j + 1 < n; ++j) mt[j] = static_cast<std::int32_t>((i * 31 + j * 17 + 5) % vocab);
        mt[n - 1] = next;
        std::vector<float> mh(n * E);
        for (std::size_t x = 0; x < mh.size(); ++x) mh[x] = std::sin(0.29F * static_cast<float>(x) + 0.7F * static_cast<float>(i));
        hm::MtpStep m;
        m.tokens = mt;
        m.hidden = mh;
        m.first_position = static_cast<std::int32_t>(T - n + 1);
        Toks vt(sh.k + 1, 0);  // rows 1..k embed the chain's device ids
        vt[0] = next;
        std::vector<std::size_t> rows(sh.k + 1);
        for (std::size_t j = 0; j < rows.size(); ++j) rows[j] = j;
        hm::SeqStep v;
        v.tokens = vt;
        v.logit_rows = rows;
        v.want_hidden = sh.hidden;
        v.n_state_slots = sh.k + 1;
        v.gdn_path = hm::GdnPath::Recurrent;
        const std::array<std::size_t, 1> ks{sh.k};
        const std::array<std::ptrdiff_t, 1> link{0};
        hm::StepResult dp, vp, dr, vr;
        m.kv = &*qp->mtp_kv;
        v.kv = &qp->kv;
        v.gdn = &qp->gdn;
        plain.model->mtp_draft_chain_verify(std::vector{m}, ks, dp, std::vector{v}, link, vp);
        m.kv = &*qr->mtp_kv;
        v.kv = &qr->kv;
        v.gdn = &qr->gdn;
        const hm::ReplayStats r0 = rep.model->replay_stats();
        rep.model->mtp_draft_chain_verify(std::vector{m}, ks, dr, std::vector{v}, link, vr);
        const hm::ReplayStats r1 = rep.model->replay_stats();
        EXPECT_EQ(r1.chain_recorded + r1.chain_replayed, r0.chain_recorded + r0.chain_replayed + 1)
            << "a kept-shape fused tick must go through the kept chain recording";
        EXPECT_EQ(r1.recorded + r1.replayed + r1.mtp_recorded + r1.mtp_replayed,
                  r0.recorded + r0.replayed + r0.mtp_recorded + r0.mtp_replayed)
            << "a fused tick must not touch the decode / MTP draft recordings";
        const auto key = std::make_tuple(sh.k, n, sh.hidden, sh.off);
        if (last_key && *last_key != key) {
            EXPECT_EQ(r1.chain_recorded, r0.chain_recorded + 1) << "a new key must re-record the chain, not replay";
        }
        last_key = key;
        ASSERT_EQ(dr.seqs.at(0).argmax.size(), sh.k) << "drafts";
        ASSERT_EQ(dp.seqs.at(0).argmax.size(), sh.k) << "plain drafts";
        for (std::size_t d = 0; d < sh.k; ++d) {
            const auto& a = dp.seqs[0].argmax[d];
            const auto& b = dr.seqs[0].argmax[d];
            EXPECT_EQ(b.index, a.index) << "depth " << d + 1 << " draft id";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(b.value), std::bit_cast<std::uint32_t>(a.value))
                << "depth " << d + 1 << " draft logit bits, replay_decode " << b.value << " vs plain " << a.value;
        }
        ASSERT_EQ(vr.seqs.at(0).argmax.size(), sh.k + 1) << "verify rows";
        for (std::size_t j = 0; j <= sh.k; ++j) {
            const auto& a = vp.seqs.at(0).argmax.at(j);
            const auto& b = vr.seqs[0].argmax[j];
            EXPECT_EQ(b.index, a.index) << "verify row " << j << " argmax token";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(b.value), std::bit_cast<std::uint32_t>(a.value))
                << "verify row " << j << " argmax logit bits, replay_decode " << b.value << " vs plain " << a.value;
        }
        EXPECT_EQ(vr.seqs[0].hidden.size(), vp.seqs[0].hidden.size()) << "verify hidden rows";
        EXPECT_TRUE(vr.seqs[0].hidden == vp.seqs[0].hidden) << "the verify hidden rows differ from the plain model's";
        halo::test::expect_same_cost(dr.cost, dp.cost, "draft cost");
        halo::test::expect_same_cost(vr.cost, vp.cost, "verify cost");
        ASSERT_EQ(qr->mtp_kv->length(), qp->mtp_kv->length()) << "MTP KV length after the chain";
        ASSERT_EQ(qr->kv.length(), qp->kv.length()) << "trunk KV length after the verify";
        // The Speculator's commit: keep 1 or 2 rows, continue from the last kept row's argmax.
        const std::size_t kept = kept_of(i);
        for (SequenceState* q : {qp.get(), qr.get()}) {
            q->kv.truncate(q->kv.length() - (sh.k + 1) + kept);
            q->gdn.commit_rows_kept(sh.k + 1, kept);
        }
        next = vp.seqs[0].argmax[kept - 1].index;
        n = kept;
    }
    const hm::ReplayStats st = rep.model->replay_stats();
    const std::uint64_t rec = st.chain_recorded - before.chain_recorded, played = st.chain_replayed - before.chain_replayed;
    EXPECT_EQ(rec + played, n_ticks) << "every fused tick goes through the kept chain recording";
    // Per 24 ticks 8 change a key field (each change and its return), each followed by a tick that is not replayable
    // yet, and the tables grow every ~16 rows: at least an eighth replay.
    EXPECT_GE(played, n_ticks / 8) << "the repeated k = 3 tick should replay between changes; recorded " << rec;
    EXPECT_TRUE(st.chain_kept) << "the last fused tick leaves its recording kept";
    EXPECT_EQ(qr->gdn.live(), qp->gdn.live()) << "GDN ring live slot";
    EXPECT_TRUE(dump_kv(qr->kv) == dump_kv(qp->kv)) << "trunk KV rows differ from the plain model's";
    EXPECT_TRUE(qr->gdn.snapshot().data == qp->gdn.snapshot().data) << "GDN recurrent/conv state differs";
    EXPECT_TRUE(dump_kv(*qr->mtp_kv) == dump_kv(*qp->mtp_kv)) << "MTP KV rows differ from the plain model's";
    // A verify that keeps its rows on the device (SeqStep::want_hidden_device) takes the plain fused path: the kept
    // chain recording has no fixed device buffer for them. Repeated, so a chain recording would replay: every tick
    // must still hand out device rows equal to the plain model's host rows and leave every kept counter alone.
    for (std::size_t i = 0; i < 3 && !HasFatalFailure(); ++i) {
        SCOPED_TRACE("device-hidden verify fused tick " + std::to_string(i));
        constexpr std::size_t k = 2;
        const std::size_t T = qp->kv.length();
        qp->mtp_kv->truncate(T - n);
        qr->mtp_kv->truncate(T - n);
        Toks mt(n);
        for (std::size_t j = 0; j + 1 < n; ++j) mt[j] = static_cast<std::int32_t>((i * 29 + j * 11 + 3) % vocab);
        mt[n - 1] = next;
        const std::vector<float> mh(n * E, 0.25F + 0.125F * static_cast<float>(i));
        hm::MtpStep m;
        m.tokens = mt;
        m.hidden = mh;
        m.first_position = static_cast<std::int32_t>(T - n + 1);
        Toks vt(k + 1, 0);
        vt[0] = next;
        const std::array<std::size_t, k + 1> rows{0, 1, 2};
        hm::SeqStep v;
        v.tokens = vt;
        v.logit_rows = rows;
        v.n_state_slots = k + 1;
        v.gdn_path = hm::GdnPath::Recurrent;
        const std::array<std::size_t, 1> ks{k};
        const std::array<std::ptrdiff_t, 1> link{0};
        hm::StepResult dp, vp, dr, vr;
        m.kv = &*qp->mtp_kv;
        v.kv = &qp->kv;
        v.gdn = &qp->gdn;
        v.want_hidden = true;
        plain.model->mtp_draft_chain_verify(std::vector{m}, ks, dp, std::vector{v}, link, vp);
        m.kv = &*qr->mtp_kv;
        v.kv = &qr->kv;
        v.gdn = &qr->gdn;
        v.want_hidden = false;
        v.want_hidden_device = true;
        const hm::ReplayStats r0 = rep.model->replay_stats();
        rep.model->mtp_draft_chain_verify(std::vector{m}, ks, dr, std::vector{v}, link, vr);
        const hm::ReplayStats r1 = rep.model->replay_stats();
        EXPECT_EQ(r1.chain_recorded + r1.chain_replayed + r1.recorded + r1.replayed,
                  r0.chain_recorded + r0.chain_replayed + r0.recorded + r0.replayed)
            << "a fused tick whose verify keeps a device hidden must take the plain path";
        for (std::size_t j = 0; j <= k; ++j) {
            EXPECT_EQ(vr.seqs.at(0).argmax.at(j).index, vp.seqs.at(0).argmax.at(j).index) << "verify row " << j << " argmax token";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(vr.seqs[0].argmax[j].value), std::bit_cast<std::uint32_t>(vp.seqs[0].argmax[j].value))
                << "verify row " << j << " argmax logit bits";
        }
        ASSERT_NE(vr.seqs[0].hidden_device, nullptr) << "the verify's device rows must be handed out";
        EXPECT_TRUE(read_dev(*rep.be, *vr.seqs[0].hidden_device, vp.seqs[0].hidden.size()) == vp.seqs[0].hidden)
            << "the verify's device rows differ from the plain model's host rows";
        for (SequenceState* q : {qp.get(), qr.get()}) {
            q->kv.truncate(q->kv.length() - k);
            q->gdn.commit_rows_kept(k + 1, 1);
        }
        next = vp.seqs[0].argmax[0].index;
        n = 1;
    }
    // The chain recording binds both KVs: dropping either frees it, and drop_mtp_replays() frees it too.
    rep.model->drop_replays(&qr->kv);
    EXPECT_FALSE(rep.model->replay_stats().chain_kept) << "drop_replays(trunk KV) frees the kept chain recording";
    {
        // A k = 1 fused tick at the sequence's current length (MTP KV one row behind), committed as the Speculator
        // would (the verify keeps row 0 only), so the next one starts from consistent trunk KV / GDN / MTP state.
        const std::vector<float> mh(E, 0.5F);
        const std::array<std::size_t, 2> rows{0, 1};
        const std::array<std::size_t, 1> ks{1};
        const std::array<std::ptrdiff_t, 1> link{0};
        const auto tick = [&] {
            const std::size_t T = qr->kv.length();
            qr->mtp_kv->truncate(T - 1);
            const Toks mt{next}, vt{next, 0};
            hm::MtpStep m;
            m.tokens = mt;
            m.hidden = mh;
            m.kv = &*qr->mtp_kv;
            m.first_position = static_cast<std::int32_t>(T);
            hm::SeqStep v;
            v.tokens = vt;
            v.logit_rows = rows;
            v.n_state_slots = 2;
            v.gdn_path = hm::GdnPath::Recurrent;
            v.kv = &qr->kv;
            v.gdn = &qr->gdn;
            hm::StepResult d, o;
            rep.model->mtp_draft_chain_verify(std::vector{m}, ks, d, std::vector{v}, link, o);
            qr->kv.truncate(T + 1);
            qr->gdn.commit_rows_kept(2, 1);
            next = o.seqs.at(0).argmax.at(0).index;
        };
        tick();
        EXPECT_TRUE(rep.model->replay_stats().chain_kept) << "a k = 1 fused tick keeps its recording again";
        rep.model->drop_replays(&*qr->mtp_kv);
        EXPECT_FALSE(rep.model->replay_stats().chain_kept) << "drop_replays(MTP KV) frees the kept chain recording";
        tick();
        EXPECT_TRUE(rep.model->replay_stats().chain_kept) << "a k = 1 fused tick keeps its recording again";
        rep.model->drop_mtp_replays();
        EXPECT_FALSE(rep.model->replay_stats().chain_kept) << "drop_mtp_replays() frees the kept chain recording";
    }
}

// next.md step 4 slice 3g-iii at the forward level: fused draft + verify ticks of a batch of several sequences
// (mtp_draft_chain_verify, chain step i linked to verify step i, host hidden) through the replaying model's kept batch
// chain recording, against the plain model's fused tick. Tokens, hidden rows and lengths change every tick, the trunk
// and MTP KVs roll back as the Speculator would, the block tables grow every 16 rows, and after at least two ticks of
// the same key (a replayable recording) one key field of one member changes alone: its first_position - MTP KV
// length, a member swapped for another sequence, its k, the order, its want_hidden, a third member joining (and,
// once its batch is replayable, leaving) and its depth-1 row count. Every draft, every verify row, the hidden rows, both costs and every
// sequence's final trunk KV, GDN state and MTP KV must equal the plain model's, and a repeated batch replays. Then lone
// ticks of sequence 2 alternate with batches of [1, 0] (each re-records the one kept recording, still bit for bit), a
// tick whose chain steps come in the other order (chain_of {1, 0}) takes the plain path, and drop_replays frees the
// recording only for a KV one of its members binds.
TEST_F(VulkanSpec, ReplayedBatchedFusedTicksAreBitwiseThePlainFusedTickOnEveryRow) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    ASSERT_TRUE(plain.model->has_mtp()) << "the tiny model needs its MTP block for this test";
    constexpr std::size_t n_seq = 3;
    std::array<std::unique_ptr<SequenceState>, n_seq> qp, qr;
    for (std::size_t i = 0; i < n_seq; ++i) {
        qp[i] = plain.seq();
        qr[i] = rep.seq();
    }
    struct Drop {  // the kept recordings bind qr: drop them before they go, even on an early return
        const hm::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{*rep.model};
    const std::size_t E = plain.model->n_embd();
    const auto vocab = static_cast<std::size_t>(plain.model->n_vocab());
    std::array<std::int32_t, n_seq> next{};
    std::array<std::size_t, n_seq> n_rows{1, 1, 1};  // each sequence's next depth-1 rows: its previous tick's kept rows
    {
        Toks p2 = prompt("p1");
        std::reverse(p2.begin(), p2.end());
        const std::array<Toks, n_seq> prompts{prompt("p0"), prompt("p1"), p2};
        for (std::size_t q = 0; q < n_seq; ++q) {
            const std::array<std::size_t, 1> last{prompts[q].size() - 1};
            hm::SeqStep s;
            s.tokens = prompts[q];
            s.logit_rows = last;
            s.prefill = true;
            hm::StepResult op, orr;
            s.kv = &qp[q]->kv;
            s.gdn = &qp[q]->gdn;
            plain.model->forward(std::vector{s}, op);
            s.kv = &qr[q]->kv;
            s.gdn = &qr[q]->gdn;
            rep.model->forward(std::vector{s}, orr);
            next[q] = op.seqs.at(0).argmax.at(0).index;
            ASSERT_EQ(orr.seqs.at(0).argmax.at(0).index, next[q]) << "prefill argmax of sequence " << q;
            // The MTP KV one row behind the trunk (the first tick's depth 1 is x alone, at MTP position L).
            const Toks mt(prompts[q].size() - 1, 7);
            const std::vector<float> mh(mt.size() * E, 0.125F);
            hm::MtpStep m;
            m.tokens = mt;
            m.hidden = mh;
            m.logits = hm::LogitsMode::None;
            m.first_position = 1;
            hm::StepResult mo;
            m.kv = &*qp[q]->mtp_kv;
            plain.model->mtp_forward(std::vector{m}, mo);
            m.kv = &*qr[q]->mtp_kv;
            rep.model->mtp_forward(std::vector{m}, mo);
        }
    }
    struct Member {
        std::size_t seq = 0, k = 1;
        bool hidden = false;
        std::int32_t off = 1;  // first_position - MTP KV length (the Speculator's + 1)
    };
    constexpr std::size_t cycle = 27;
    constexpr std::size_t n_main = 2 * cycle;
    const auto batch_of = [](std::size_t i) -> std::vector<Member> {
        const Member a{.seq = 0, .k = 3, .hidden = true}, b{.seq = 1, .k = 2}, c{.seq = 2, .k = 1, .hidden = true};
        if (i >= n_main) return i % 2 == 0 ? std::vector<Member>{c} : std::vector<Member>{b, a};
        switch (i % cycle) {
            case 2: return {a, {.seq = 1, .k = 2, .off = 2}};    // sequence 1's first_position - length alone
            case 5: return {a, c};                               // sequence 2 in sequence 1's place
            case 8:
            case 9: return {{.seq = 0, .k = 2, .hidden = true}, b};  // sequence 0's k alone
            case 12: return {b, a};                              // the order alone
            case 15: return {a, {.seq = 1, .k = 2, .hidden = true}};  // sequence 1's want_hidden alone
            case 18:
            case 19:
            case 20: return {a, b, c};  // a third member joins for 3 ticks (replays), then leaves
            default: return {a, b};     // tick 24's sequence 0 catches up 2 rows (tick 23 keeps 2)
        }
    };
    // Sequence 1's verify always keeps two rows, so its depth 1 catches up 2 rows on every tick after its first and
    // the batches that replay mix members of different depth-1 row counts. The others keep one row (every draft
    // rejected), except sequence 0 on tick 23 of each cycle, which keeps two, so its tick-24 depth 1 changes alone.
    const auto kept_of = [](std::size_t i, std::size_t q) {
        return q == 1 || (i < n_main && i % cycle == 23 && q == 0) ? std::size_t{2} : std::size_t{1};
    };
    const hm::ReplayStats before = rep.model->replay_stats();
    constexpr std::size_t n_alt = 16;
    constexpr std::size_t n_ticks = n_main + n_alt + 1;  // the last tick links its chain steps in reverse order
    using Key = std::vector<std::tuple<std::size_t, std::size_t, std::size_t, bool, std::int32_t>>;
    std::optional<Key> last_main_key;
    for (std::size_t i = 0; i < n_ticks; ++i) {
        const bool permuted = i == n_ticks - 1;
        const std::vector<Member> batch = permuted ? batch_of(0) : batch_of(i);
        const std::size_t B = batch.size();
        std::string what = "fused tick " + std::to_string(i) + (permuted ? " (chain steps reversed)" : "") + " batch [";
        Key key;
        for (const Member& mb : batch) {
            what += "seq " + std::to_string(mb.seq) + " (k " + std::to_string(mb.k) + ", rows " + std::to_string(n_rows[mb.seq]) +
                    (mb.hidden ? ", hidden" : "") + ", off " + std::to_string(mb.off) + ") ";
            key.emplace_back(mb.seq, mb.k, n_rows[mb.seq], mb.hidden, mb.off);
        }
        SCOPED_TRACE(what + "]");
        // Per member: its MTP and verify step (the host vectors live in these arrays for the whole tick).
        std::vector<Toks> mts(B), vts(B);
        std::vector<std::vector<float>> mhs(B);
        std::vector<std::vector<std::size_t>> vrows(B);
        std::vector<hm::MtpStep> mp(B), mr(B);
        std::vector<hm::SeqStep> vpl(B), vre(B);
        std::vector<std::size_t> ks(B);
        std::vector<std::ptrdiff_t> link(B);
        for (std::size_t j = 0; j < B; ++j) {
            const Member& mb = batch[j];
            const std::size_t q = mb.seq, n = n_rows[q], T = qp[q]->kv.length();
            // The MTP KV ends n + off - 1 rows short of the trunk: depth 1's last row (x) sits at MTP position T.
            const std::size_t mlen = T - n - static_cast<std::size_t>(mb.off - 1);
            ASSERT_LE(mlen, qp[q]->mtp_kv->length()) << "the MTP KV of sequence " << q << " must only roll back";
            qp[q]->mtp_kv->truncate(mlen);
            qr[q]->mtp_kv->truncate(mlen);
            mts[j].resize(n);
            for (std::size_t r = 0; r + 1 < n; ++r) mts[j][r] = static_cast<std::int32_t>((i * 31 + r * 17 + q * 7 + 5) % vocab);
            mts[j][n - 1] = next[q];
            mhs[j].resize(n * E);
            for (std::size_t x = 0; x < mhs[j].size(); ++x) {
                mhs[j][x] = std::sin(0.29F * static_cast<float>(x) + 0.7F * static_cast<float>(i) + 1.3F * static_cast<float>(q));
            }
            vts[j].assign(mb.k + 1, 0);  // rows 1..k embed the chain's device ids
            vts[j][0] = next[q];
            vrows[j].resize(mb.k + 1);
            for (std::size_t r = 0; r <= mb.k; ++r) vrows[j][r] = r;
            hm::MtpStep m;
            m.tokens = mts[j];
            m.hidden = mhs[j];
            m.first_position = static_cast<std::int32_t>(T - n + 1);
            hm::SeqStep v;
            v.tokens = vts[j];
            v.logit_rows = vrows[j];
            v.want_hidden = mb.hidden;
            v.n_state_slots = mb.k + 1;
            v.gdn_path = hm::GdnPath::Recurrent;
            mp[j] = m;
            mr[j] = m;
            vpl[j] = v;
            vre[j] = v;
            mp[j].kv = &*qp[q]->mtp_kv;
            mr[j].kv = &*qr[q]->mtp_kv;
            vpl[j].kv = &qp[q]->kv;
            vpl[j].gdn = &qp[q]->gdn;
            vre[j].kv = &qr[q]->kv;
            vre[j].gdn = &qr[q]->gdn;
            ks[j] = mb.k;
            link[j] = static_cast<std::ptrdiff_t>(j);
        }
        // Chain step c belongs to member chain_member(c): reversed on the permuted tick, linked back with chain_of.
        const auto chain_member = [&](std::size_t c) { return permuted ? B - 1 - c : c; };
        if (permuted) {
            std::reverse(mp.begin(), mp.end());
            std::reverse(mr.begin(), mr.end());
            std::reverse(ks.begin(), ks.end());
            for (std::size_t j = 0; j < B; ++j) link[j] = static_cast<std::ptrdiff_t>(B - 1 - j);
        }
        hm::StepResult dp, vp, dr, vr;
        plain.model->mtp_draft_chain_verify(mp, ks, dp, vpl, link, vp);
        const hm::ReplayStats r0 = rep.model->replay_stats();
        rep.model->mtp_draft_chain_verify(mr, ks, dr, vre, link, vr);
        const hm::ReplayStats r1 = rep.model->replay_stats();
        if (permuted) {
            EXPECT_EQ(r1.chain_recorded + r1.chain_replayed, r0.chain_recorded + r0.chain_replayed)
                << "a fused tick whose chain_of is not the identity must take the plain path";
        } else {
            EXPECT_EQ(r1.chain_recorded + r1.chain_replayed, r0.chain_recorded + r0.chain_replayed + 1)
                << "a kept-shape fused tick must go through the kept chain recording";
        }
        EXPECT_EQ(r1.recorded + r1.replayed + r1.mtp_recorded + r1.mtp_replayed,
                  r0.recorded + r0.replayed + r0.mtp_recorded + r0.mtp_replayed)
            << "a fused tick must not touch the decode / MTP draft recordings";
        if (i < n_main) {
            if (last_main_key && *last_main_key != key) {
                EXPECT_EQ(r1.chain_recorded, r0.chain_recorded + 1) << "a new batch key must re-record the chain, not replay";
            }
            last_main_key = key;
        }
        ASSERT_EQ(dr.seqs.size(), B) << "draft results";
        ASSERT_EQ(vr.seqs.size(), B) << "verify results";
        for (std::size_t c = 0; c < B; ++c) {  // drafts, per chain step
            const std::size_t j = chain_member(c), k = batch[j].k;
            const std::string who = "chain step " + std::to_string(c) + " (sequence " + std::to_string(batch[j].seq) + ") ";
            ASSERT_EQ(dr.seqs[c].argmax.size(), k) << who << "drafts";
            ASSERT_EQ(dp.seqs.at(c).argmax.size(), k) << who << "plain drafts";
            for (std::size_t d = 0; d < k; ++d) {
                const auto& a = dp.seqs[c].argmax[d];
                const auto& b = dr.seqs[c].argmax[d];
                EXPECT_EQ(b.index, a.index) << who << "depth " << d + 1 << " draft id";
                EXPECT_EQ(std::bit_cast<std::uint32_t>(b.value), std::bit_cast<std::uint32_t>(a.value))
                    << who << "depth " << d + 1 << " draft logit bits, replay_decode " << b.value << " vs plain " << a.value;
            }
        }
        for (std::size_t j = 0; j < B; ++j) {  // verify rows, per member
            const std::size_t k = batch[j].k;
            const std::string who = "member " + std::to_string(j) + " (sequence " + std::to_string(batch[j].seq) + ") ";
            ASSERT_EQ(vr.seqs[j].argmax.size(), k + 1) << who << "verify rows";
            for (std::size_t r = 0; r <= k; ++r) {
                const auto& a = vp.seqs.at(j).argmax.at(r);
                const auto& b = vr.seqs[j].argmax[r];
                EXPECT_EQ(b.index, a.index) << who << "verify row " << r << " argmax token";
                EXPECT_EQ(std::bit_cast<std::uint32_t>(b.value), std::bit_cast<std::uint32_t>(a.value))
                    << who << "verify row " << r << " argmax logit bits, replay_decode " << b.value << " vs plain " << a.value;
            }
            EXPECT_EQ(vr.seqs[j].hidden.size(), vp.seqs[j].hidden.size()) << who << "verify hidden rows";
            EXPECT_TRUE(vr.seqs[j].hidden == vp.seqs[j].hidden) << who << "verify hidden rows differ from the plain model's";
        }
        halo::test::expect_same_cost(dr.cost, dp.cost, "draft cost");
        halo::test::expect_same_cost(vr.cost, vp.cost, "verify cost");
        // The Speculator's commit: keep 1 or 2 rows, continue from the last kept row's argmax.
        for (std::size_t j = 0; j < B; ++j) {
            const std::size_t q = batch[j].seq, k = batch[j].k, kept = kept_of(i, q);
            ASSERT_EQ(qr[q]->mtp_kv->length(), qp[q]->mtp_kv->length()) << "sequence " << q << " MTP KV length after the chain";
            ASSERT_EQ(qr[q]->kv.length(), qp[q]->kv.length()) << "sequence " << q << " trunk KV length after the verify";
            for (SequenceState* s : {qp[q].get(), qr[q].get()}) {
                s->kv.truncate(s->kv.length() - (k + 1) + kept);
                s->gdn.commit_rows_kept(k + 1, kept);
            }
            next[q] = vp.seqs[j].argmax[kept - 1].index;
            n_rows[q] = kept;
        }
    }
    const hm::ReplayStats st = rep.model->replay_stats();
    const std::uint64_t rec = st.chain_recorded - before.chain_recorded, played = st.chain_replayed - before.chain_replayed;
    EXPECT_EQ(rec + played, n_ticks - 1) << "every kept-shape fused tick goes through the kept chain recording";
    // Per 27 ticks 14 change the batch key (ticks 2, 3, 5, 6, 8, 10, 12, 13, 15, 16, 18, 21, 24, 25: each change and
    // its return), each followed by a tick that is not replayable yet, and the tables grow every ~16 rows: at least an
    // eighth of the main ticks replay.
    EXPECT_GE(played, n_main / 8) << "the repeated batch should replay between changes; recorded " << rec;
    for (std::size_t q = 0; q < n_seq; ++q) {
        SCOPED_TRACE("sequence " + std::to_string(q));
        EXPECT_EQ(qr[q]->gdn.live(), qp[q]->gdn.live()) << "GDN ring live slot";
        EXPECT_TRUE(dump_kv(qr[q]->kv) == dump_kv(qp[q]->kv)) << "trunk KV rows differ from the plain model's";
        EXPECT_TRUE(qr[q]->gdn.snapshot().data == qp[q]->gdn.snapshot().data) << "GDN recurrent/conv state differs";
        EXPECT_TRUE(dump_kv(*qr[q]->mtp_kv) == dump_kv(*qp[q]->mtp_kv)) << "MTP KV rows differ from the plain model's";
    }
    // The kept recording is the last batch [1, 0] (the permuted tick took the plain path): sequence 2's trunk KV is
    // not one of its members', so dropping it keeps the recording; its second member's MTP KV frees it.
    ASSERT_TRUE(rep.model->replay_stats().chain_kept);
    rep.model->drop_replays(&qr[2]->kv);
    EXPECT_TRUE(rep.model->replay_stats().chain_kept) << "drop_replays(sequence 2, not a member) must keep the batch's recording";
    rep.model->drop_replays(&*qr[0]->mtp_kv);
    EXPECT_FALSE(rep.model->replay_stats().chain_kept) << "drop_replays(MTP KV of the batch's second member) frees the recording";
}

// next.md step 4 slice 3e-ii through the Speculator: HALO_MTP_CHAIN ticks (host hidden, k = 1 and 3) on the replaying
// model must emit the plain model's drafts and tokens with the same per-tick cost and end in the same state; every
// fused tick goes through the kept chain recording and most of them replay.
TEST_F(VulkanSpec, ReplayedFusedTicksAreBitwiseThePlainChainSpeculator) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0});
    const VkModel rep(ctx, *nm_,
                      hm::Qwen35Options{
                          .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .replay_form = true, .replay_decode = true});
    constexpr std::size_t n_tokens = 48;
    for (const char* p : {"p0", "p1"}) {
        for (const std::size_t k : {std::size_t{1}, std::size_t{3}}) {
            SCOPED_TRACE(std::string(p) + " chain k=" + std::to_string(k));
            auto sa = plain.spec(GateMode::Always, /*device_hidden=*/false, /*chain=*/true);
            auto sb = rep.spec(GateMode::Always, /*device_hidden=*/false, /*chain=*/true);
            auto qa = plain.seq();
            auto qb = rep.seq();
            struct Drop {  // the kept recordings bind qb: drop them before qb goes, even on an early return
                const hm::Qwen35& m;
                ~Drop() { m.drop_replays(); }
            } const drop{*rep.model};
            const hm::ReplayStats before = rep.model->replay_stats();
            const std::uint64_t fused0 = sb.metrics().fused_ticks;
            const Toks pr = prompt(p);
            StepRequest pre;
            pre.prefill = pr;
            pre.seq = qa.get();
            Toks ta = step1(sa, pre).out.at(0).tokens;
            pre.seq = qb.get();
            ASSERT_EQ(step1(sb, pre).out.at(0).tokens, ta) << "prefill token";
            std::size_t ticks = 0;
            while (ta.size() < n_tokens) {
                StepRequest r;
                r.token = ta.back();
                r.max_draft = k;
                r.max_emit = n_tokens - ta.size();
                r.seq = qa.get();
                const Tick a = step1(sa, r);
                r.seq = qb.get();
                const Tick b = step1(sb, r);
                SCOPED_TRACE("tick " + std::to_string(ticks) + " at length " + std::to_string(qa->length()));
                ASSERT_FALSE(a.out.at(0).tokens.empty()) << "the plain speculator emitted no token";
                EXPECT_EQ(b.out.at(0).drafts, a.out[0].drafts) << "drafts, replay_decode vs plain";
                ASSERT_EQ(b.out[0].tokens, a.out[0].tokens)
                    << "emitted tokens, replay_decode " << str(b.out[0].tokens) << " vs plain " << str(a.out[0].tokens);
                const hm::StepCost& ca = sa.metrics().last_cost;
                const hm::StepCost& cb = sb.metrics().last_cost;
                EXPECT_EQ(cb.kv_bytes, ca.kv_bytes) << "tick StepCost::kv_bytes";
                EXPECT_EQ(cb.activation_bytes, ca.activation_bytes) << "tick StepCost::activation_bytes";
                EXPECT_EQ(cb.total(), ca.total()) << "tick StepCost::total()";
                ta.insert(ta.end(), a.out[0].tokens.begin(), a.out[0].tokens.end());
                ++ticks;
            }
            const hm::ReplayStats st = rep.model->replay_stats();
            const std::uint64_t fused = sb.metrics().fused_ticks - fused0;
            const std::uint64_t rec = st.chain_recorded - before.chain_recorded, played = st.chain_replayed - before.chain_replayed;
            ASSERT_GT(fused, 0u) << "the chain Speculator ran no fused tick";
            EXPECT_EQ(rec + played, fused) << "every fused tick goes through the kept chain recording";
            EXPECT_GE(played * 2, fused) << "most fused ticks should replay: " << played << " of " << fused << " (recorded " << rec << ")";
            expect_same_state(sb, *qb, sa, *qa, "replayed fused ticks vs plain");
        }
    }
    EXPECT_EQ(plain.model->replay_stats().chain_recorded + plain.model->replay_stats().chain_replayed, 0u);
}

// next.md step 6: each fused projection form (and all three) must give the same tokens, drafts and
// sequence state as the separate gemvs, with MTP off (R == 1 decode ticks) and k = 3 (R = 4 verify
// forwards); the prompt prefill runs R > 1 in both.
TEST_F(VulkanSpec, FusedProjectionsAreBitwiseTheSeparateGemvs) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = ""});
    const hm::FusedProjections none = plain.model->fused_projections();
    ASSERT_FALSE(none.ffn || none.ba || none.qkv || none.ba_gates || none.ffn_swiglu)
        << "fuse_gemv = \"\" must override HALO_FUSE_GEMV and load no fused form";
    // ffn on Vulkan also moves SwiGLU into the fused gate|up gemv's epilogue (GemvArgs::swiglu) for decode and
    // verify forwards, unless HALO_SUBGROUP_REDUCE (no _sg form of the epilogue) turned the limit off: the runs
    // below then check that epilogue against gemv + swiglu too (the prompt prefill keeps gemv + swiglu).
    const bool swiglu = plain.be->limits().max_gemv_swiglu_bytes != 0;
    struct Fuse {
        const char* spec;
        hm::FusedProjections expect;
    };
    // ba on Vulkan with F32 (tiny) beta|alpha weights also moves the GDN gates into the gemv's epilogue
    // (GemvArgs::gates): the separate-gemv run below then checks that epilogue against gemv + gdn_gates too.
    const Fuse fusions[] = {{"ffn", {.ffn = true}}, {"ba", {.ba = true, .ba_gates = true}}, {"qkv", {.qkv = true}},
                            {"all", {.ffn = true, .ba = true, .qkv = true, .ba_gates = true}}};
    for (const Fuse& fu : fusions) {
        SCOPED_TRACE(std::string("fuse_gemv=") + fu.spec);
        const VkModel fused(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = fu.spec});
        const hm::FusedProjections got = fused.model->fused_projections();
        ASSERT_EQ(got.ffn, fu.expect.ffn) << fu.spec << ": fused gate|up loaded";
        ASSERT_EQ(got.ba, fu.expect.ba) << fu.spec << ": fused beta|alpha loaded (tiny model needs GDN layers)";
        ASSERT_EQ(got.qkv, fu.expect.qkv) << fu.spec << ": fused q|k|v loaded (tiny model needs attention layers)";
        ASSERT_EQ(got.ba_gates, fu.expect.ba_gates) << fu.spec << ": GDN gates in the fused beta|alpha gemv's epilogue";
        ASSERT_EQ(got.ffn_swiglu, fu.expect.ffn && swiglu) << fu.spec << ": SwiGLU in the fused gate|up gemv's epilogue";
        for (const char* p : {"p0", "p1", "p2"}) {
            SCOPED_TRACE(p);
            const Toks pr = prompt(p);
            for (const std::size_t k : {std::size_t{0}, std::size_t{3}}) {
                SCOPED_TRACE("k=" + std::to_string(k));
                const GateMode mode = k == 0 ? GateMode::Off : GateMode::Always;
                auto sa = plain.spec(mode, false, false);
                auto sb = fused.spec(mode, false, false);
                auto qa = plain.seq();
                auto qb = fused.seq();
                const SpecRun a = generate(sa, *qa, pr, k_tokens, k);
                const SpecRun b = generate(sb, *qb, pr, k_tokens, k);
                ASSERT_EQ(a.tokens.size(), k_tokens);
                EXPECT_EQ(b.tokens, a.tokens) << fu.spec << " greedy " << str(b.tokens) << " != separate gemvs " << str(a.tokens);
                const auto d = first_draft_diff(b.drafts, a.drafts);
                EXPECT_EQ(d, -1) << fu.spec << ": drafts of tick " << d << " differ from the separate gemvs: got "
                                 << (d >= 0 && std::size_t(d) < b.drafts.size() ? str(b.drafts[d]) : "<none>") << ", separate "
                                 << (d >= 0 && std::size_t(d) < a.drafts.size() ? str(a.drafts[d]) : "<none>");
                expect_same_state(sb, *qb, sa, *qa, std::string("fused ") + fu.spec + " vs separate");
            }
        }
    }
}

// The SwiGLU epilogue cannot split W into row slabs: a fused gate|up weight larger than one binding (a device
// with a small maxStorageBufferRange; here OpsOptions::max_binding_bytes) must keep gemv (as slabs) + swiglu, not
// throw at the first decode forward, and stay bitwise the separate gemvs.
TEST_F(VulkanSpec, FusedGateUpOverTheBindingLimitKeepsGemvThenSwiglu) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel plain(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = ""});
    const auto& hp = plain.model->hparams();
    const std::uint64_t gu_bytes = std::uint64_t{2} * hp.n_ff * hp.n_embd * 4;  // tiny-f32: F32 gate|up rows
    hb::VulkanBackendOptions small;
    small.ops.max_binding_bytes = gu_bytes;  // the epilogue's limit is this minus the offset alignment
    small.ops.subgroup_reduce = false;
    const VkModel fused(ctx, *nm_, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "ffn"}, small);
    ASSERT_GT(fused.be->limits().max_gemv_swiglu_bytes, 0u) << "tree reduction: the epilogue exists";
    ASSERT_LT(fused.be->limits().max_gemv_swiglu_bytes, gu_bytes) << "the fused gate|up must not fit the epilogue";
    const hm::FusedProjections got = fused.model->fused_projections();
    ASSERT_TRUE(got.ffn) << "fused gate|up loaded";
    ASSERT_FALSE(got.ffn_swiglu) << "a gate|up over the epilogue's binding limit must keep gemv + swiglu";
    const Toks pr = prompt("p1");
    for (const std::size_t k : {std::size_t{0}, std::size_t{3}}) {
        SCOPED_TRACE("k=" + std::to_string(k));
        const GateMode mode = k == 0 ? GateMode::Off : GateMode::Always;
        auto sa = plain.spec(mode, false, false);
        auto sb = fused.spec(mode, false, false);
        auto qa = plain.seq();
        auto qb = fused.seq();
        const SpecRun a = generate(sa, *qa, pr, k_tokens, k);
        const SpecRun b = generate(sb, *qb, pr, k_tokens, k);
        EXPECT_EQ(b.tokens, a.tokens) << "slabbed fused gate|up greedy " << str(b.tokens) << " != separate " << str(a.tokens);
        expect_same_state(sb, *qb, sa, *qa, "slabbed fused gate|up vs separate");
    }
}

// ---- next.md step 5: tree verification (SpecConfig::tree, HALO_MTP_TREE) on the device -------

// Greedy generation with trees on (real MTP drafts plus their runner-up leaves) equals plain greedy
// decoding, token for token and state for state, for k = 1..3, with the host or device hidden. On
// this random tiny model the chain is almost always rejected at d1, so most ticks also test whether
// the runner-up d1' is the trunk's argmax: either way the leaf row went through attention_tree.comp.
TEST_F(VulkanSpec, TreeGreedyEqualsPlainGreedy) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    ASSERT_TRUE(vk.model->has_mtp()) << "tiny-f32.gguf has no MTP head";
    ASSERT_EQ(vk.kv_pool->layout().type, hb::KvType::F32) << "attention_tree.comp is fp32-only: tree_ok refuses other KV";
    for (const char* p : {"p0", "p1", "p2"}) {
        SCOPED_TRACE(p);
        const Toks pr = prompt(p);
        auto off = vk.spec(GateMode::Off, false, false);
        auto so = vk.seq();
        const SpecRun plain = generate(off, *so, pr, k_tokens, 0);
        ASSERT_EQ(plain.tokens.size(), k_tokens);
        for (const bool dh : {false, true}) {
            for (std::size_t k = 1; k <= 3; ++k) {
                SCOPED_TRACE(std::string(dh ? "device_hidden" : "host hidden") + " k=" + std::to_string(k));
                auto on = vk.spec_tree(k, dh);
                ASSERT_TRUE(on.config().tree);
                ASSERT_FALSE(*on.config().chain) << "explicit chain = false must override HALO_MTP_CHAIN";
                auto s = vk.seq(k + 2);
                const SpecRun got = generate(on, *s, pr, k_tokens, k);
                EXPECT_EQ(got.tokens, plain.tokens) << "tree greedy " << str(got.tokens) << " != plain " << str(plain.tokens);
                EXPECT_GT(on.metrics().tree_steps, 0u) << "no tick verified a tree on Vulkan (tree_ok refused?)";
                expect_same_state(on, *s, off, *so, "tree vs plain");
                std::printf("[%s %s k=%zu] ticks %zu, tree steps %llu, leaf kept %llu, accepted %llu\n", p,
                            dh ? "dh" : "host", k, got.drafts.size(), static_cast<unsigned long long>(on.metrics().tree_steps),
                            static_cast<unsigned long long>(on.metrics().tree_leaf_kept),
                            static_cast<unsigned long long>(on.metrics().accepted));
            }
        }
    }
    // A ring with no room for the leaf state (k + 1 slots) silently verifies a plain chain, still identical.
    const Toks pr = prompt("p1");
    auto off = vk.spec(GateMode::Off, false, false);
    auto so = vk.seq();
    const SpecRun plain = generate(off, *so, pr, k_tokens, 0);
    auto on = vk.spec_tree(2, false);
    auto s = vk.seq(3);
    EXPECT_EQ(generate(on, *s, pr, k_tokens, 2).tokens, plain.tokens) << "k + 1 slots: plain-chain fallback";
    EXPECT_EQ(on.metrics().tree_steps, 0u) << "a tree was verified without a GDN slot for its leaf";
}

// The runner-up branch on the device: force d1 wrong and d1' == the trunk's true next token. verify
// must accept the leaf and emit [t0, argmax(leaf row)] -- the leaf row's logits come from
// attention_tree.comp seeing [history, x, d1'] only -- and commit must leave the sequence
// bit-identical to plain decoding [x, d1'] (KV row moved from L+k+1 to L+1, GDN state = the leaf's
// ring slot, hidden of the leaf row). Keeping only x (n_keep = 1) is decode-1.
TEST_F(VulkanSpec, TreeRunnerUpBranchIsKeptAndEqualsPlainDecode) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    const std::size_t V = vk.model->n_vocab();
    for (const char* p : {"p0", "p1"}) {  // p0: 150 tokens, the history crosses KV blocks
        SCOPED_TRACE(p);
        const Toks pr = prompt(p);
        auto off = vk.spec(GateMode::Off, false, false);
        auto gs = vk.seq();
        const Toks g = generate(off, *gs, pr, 12, 0).tokens;
        for (const std::size_t kK : {std::size_t{1}, std::size_t{3}}) {
            for (const std::size_t keep : {std::size_t{2}, std::size_t{1}}) {
                SCOPED_TRACE("k=" + std::to_string(kK) + " keep=" + std::to_string(keep));
                const std::size_t m = 3;  // pending token g[m], history = prompt + g[0..m)
                auto sp = vk.spec_tree(kK, false);
                auto s = vk.seq(kK + 2);
                prefill(sp, *s, pr);
                (void)feed_plain(sp, *s, std::span(g).first(m));
                StepRequest q;
                q.seq = s.get();
                q.token = g[m];
                q.max_draft = kK;
                const std::span<const StepRequest> reqs(&q, 1);
                Tick t;
                sp.draft(reqs, t);
                ASSERT_TRUE(t.seqs.at(0).tree) << "the tree was not armed on Vulkan";
                ASSERT_EQ(t.out.at(0).drafts.size(), kK);
                const std::int32_t truth = g[m + 1];
                t.out[0].drafts[0] = static_cast<std::int32_t>((static_cast<std::size_t>(truth) + 1) % V);  // d1 wrong
                t.seqs[0].alt = truth;                                                                     // d1' right
                sp.verify(reqs, t);
                ASSERT_TRUE(t.seqs[0].alt_win) << "verify did not take the runner-up d1' == " << truth;
                EXPECT_EQ(t.out[0].accepted, 1u);
                EXPECT_EQ(t.out[0].n_keep, 2u);
                EXPECT_EQ(t.out[0].tokens, (Toks{g[m + 1], g[m + 2]}))
                    << "leaf row argmax (attention_tree.comp) != plain decode's next token";
                const std::array<std::size_t, 1> nk = {keep};
                sp.commit(reqs, t, keep == 2 ? std::span<const std::size_t>() : std::span<const std::size_t>(nk));
                EXPECT_EQ(s->length(), pr.size() + m + keep);
                EXPECT_EQ(sp.metrics().tree_leaf_kept, keep == 2 ? 1u : 0u);
                auto ref = vk.seq();
                auto off2 = vk.spec(GateMode::Off, false, false);
                prefill(off2, *ref, pr);
                (void)feed_plain(off2, *ref, std::span(g).first(m + keep));  // x, and d1' == g[m+1] when kept
                expect_same_state(sp, *s, off2, *ref, "kept leaf vs plain decode");
                // The next tick continues correctly from the committed state.
                StepRequest q2;
                q2.seq = s.get();
                q2.token = keep == 2 ? g[m + 2] : g[m + 1];
                q2.max_draft = kK;
                const Tick t2 = step1(sp, q2);
                EXPECT_EQ(t2.out.at(0).tokens.at(0), keep == 2 ? g[m + 3] : g[m + 2]) << "tick after the commit";
            }
        }
    }
}

// The runner-up is never kept when it would be wrong: d1 right (the chain wins, all k + 1 tokens
// kept), or d1 and d1' both wrong (one token, plain decode).
TEST_F(VulkanSpec, TreeChainWinsOrBothWrongEqualsPlainDecode) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    const std::size_t V = vk.model->n_vocab();
    constexpr std::size_t kK = 2;
    const Toks pr = prompt("p1");
    auto off = vk.spec(GateMode::Off, false, false);
    auto gs = vk.seq();
    const Toks g = generate(off, *gs, pr, k_tokens, 0).tokens;
    const std::size_t m = 4;
    for (const bool chain_right : {true, false}) {
        SCOPED_TRACE(chain_right ? "chain right" : "both wrong");
        auto sp = vk.spec_tree(kK, false);
        auto s = vk.seq(kK + 2);
        prefill(sp, *s, pr);
        (void)feed_plain(sp, *s, std::span(g).first(m));
        StepRequest q;
        q.seq = s.get();
        q.token = g[m];
        q.max_draft = kK;
        const std::span<const StepRequest> reqs(&q, 1);
        Tick t;
        sp.draft(reqs, t);
        ASSERT_TRUE(t.seqs.at(0).tree);
        Toks d(g.begin() + static_cast<std::ptrdiff_t>(m + 1), g.begin() + static_cast<std::ptrdiff_t>(m + 1 + kK));
        if (!chain_right) d[0] = static_cast<std::int32_t>((static_cast<std::size_t>(d[0]) + 1) % V);
        t.out.at(0).drafts = d;
        t.seqs[0].alt = static_cast<std::int32_t>((static_cast<std::size_t>(g[m + 1]) + 2) % V);  // wrong, distinct from a forged d1
        sp.verify(reqs, t);
        EXPECT_FALSE(t.seqs[0].alt_win) << "a wrong runner-up was kept";
        sp.commit(reqs, t);
        const std::size_t kept = chain_right ? kK + 1 : 1;
        EXPECT_EQ(t.out[0].tokens, Toks(g.begin() + static_cast<std::ptrdiff_t>(m + 1), g.begin() + static_cast<std::ptrdiff_t>(m + 1 + kept)));
        auto ref = vk.seq();
        auto off2 = vk.spec(GateMode::Off, false, false);
        prefill(off2, *ref, pr);
        (void)feed_plain(off2, *ref, std::span(g).first(m + kept));
        expect_same_state(sp, *s, off2, *ref, chain_right ? "chain win vs plain" : "both wrong vs plain");
    }
}

// next.md step 4 (one submit and one fence per tick): how many fence waits one greedy speculative tick
// costs on the device, per draft path, so the "drafts + verify in one submission" cut has a pinned
// baseline to move. Each tick runs depth-1 MTP over the accepted rows, the deeper drafts, and the trunk
// verify forward; every Qwen35 forward / MTP step / draft chain submits once and waits on one fence.
// Pass condition: every profiled steady-state tick (after a warm-up tick that attaches the MTP KV pool)
// has exactly `waits` "# wait" lines and no "# transfer" line (no staged per-step upload), for k = 1..3
// on the per-depth host path (k MTP steps + 1 verify) and with chained drafts: ONE wait, the draft chain and
// the verify recorded into one stream (Speculator::draft_verify -> Qwen35::mtp_draft_chain_verify).
TEST_F(VulkanSpec, SpeculativeTickFenceWaitsPerDraftPath) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    ASSERT_TRUE(vk.model->has_mtp()) << "tiny-f32.gguf has no MTP head";
    ASSERT_TRUE(vk.be->limits().lm_head_ids) << "the Vulkan backend must support device token ids, or chain silently falls back";
    const Toks pr = prompt("p0");
    constexpr std::size_t k_profiled = 3;
    for (const Flags& f : {k_host, k_variants[0], k_variants[1], k_variants[2]}) {
        for (std::size_t k = 1; k <= 3; ++k) {
            SCOPED_TRACE(std::string(f.name) + " k=" + std::to_string(k));
            auto sp = vk.spec(GateMode::Always, f.device_hidden, f.chain);
            auto s = vk.seq();
            StepRequest pre;
            pre.seq = s.get();
            pre.prefill = pr;
            Toks toks = step1(sp, pre).out.at(0).tokens;
            ASSERT_FALSE(toks.empty()) << "prefill emitted no token";
            const auto tick = [&] {
                StepRequest r;
                r.seq = s.get();
                r.token = toks.back();
                r.max_draft = k;
                r.max_emit = k + 1;
                const Tick t = step1(sp, r);
                if (t.out.at(0).drafts.size() != k) {
                    ADD_FAILURE() << "tick drafted " << t.out[0].drafts.size() << " tokens, wanted " << k;
                }
                toks.insert(toks.end(), t.out.at(0).tokens.begin(), t.out.at(0).tokens.end());
            };
            tick();  // warm-up, not profiled: the first MTP step attaches the MTP KV pool (its own submit + wait)
            for (std::size_t i = 0; i < k_profiled; ++i) {
                const Profile p = op_timings_profile(std::to_string(k) + "_" + std::to_string(i), tick);
                const std::size_t want = f.chain ? 1 : k + 1;
                EXPECT_EQ(p.marks, std::vector<std::string>(want, "# wait"))
                    << f.name << " k=" << k << " steady tick " << i << ": expected " << want << " fence waits ("
                    << (f.chain ? "draft chain + verify in one submit" : "k MTP steps + 1 verify") << ") and no '# transfer' line, got "
                    << p.marks.size() << " markers (" << p.transfers() << " transfers); " << p.shown;
            }
        }
    }
}

// next.md step 4, the chain's last fence: Qwen35::mtp_draft_chain_verify records the draft chain and the
// trunk verify into one stream (the verify rows embed the chain's device ids), so a speculative tick
// waits on ONE fence, where mtp_draft_chain + forward wait on two. On the device it must still equal the
// two calls bit for bit: drafts, verify targets, hidden rows, costs, trunk KV, GDN state and MTP KV.
// Sequences: k = 3, k = 1 and an unlinked plain row, so host rows sit on both sides of device rows.
TEST_F(VulkanSpec, DraftChainVerifyIsOneFenceAndBitwiseChainThenForward) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    ASSERT_TRUE(vk.model->has_mtp()) << "tiny-f32.gguf has no MTP head";
    ASSERT_TRUE(vk.be->limits().lm_head_ids) << "the Vulkan backend must support device token ids";
    auto sp = vk.spec(GateMode::Always, false, false);
    const Toks p0 = prompt("p0"), p1 = prompt("p1");
    struct Side {
        std::vector<std::unique_ptr<SequenceState>> s;
        std::vector<halo::test::ChainVerifySeq> in;
    };
    const auto make = [&] {
        Side side;
        const std::array<std::pair<const Toks*, std::size_t>, 3> plan{{{&p0, 3}, {&p1, 1}, {&p0, 0}}};
        for (const auto& [p, k] : plan) {
            side.s.push_back(vk.seq());
            StepRequest pre;
            pre.seq = side.s.back().get();
            pre.prefill = *p;
            const Toks first = step1(sp, pre).out.at(0).tokens;
            SequenceState* one[] = {side.s.back().get()};
            sp.flush_mtp(one);  // also attaches the MTP pool: the profiled tick below is steady
            side.in.push_back({side.s.back().get(), first.at(0), k});
        }
        return side;
    };
    Side fused = make(), ref = make();
    halo::test::ChainVerifyTick tf, tr;
    const Profile pf = op_timings_profile("fused", [&] { tf = halo::test::run_chain_verify_tick(*vk.model, fused.in, true); });
    const Profile pr = op_timings_profile("two_calls", [&] { tr = halo::test::run_chain_verify_tick(*vk.model, ref.in, false); });
    EXPECT_EQ(pf.marks, std::vector<std::string>(1, "# wait"))
        << "mtp_draft_chain_verify: expected one fence wait for the chain + verify and no '# transfer' line, got "
        << pf.marks.size() << " markers (" << pf.transfers() << " transfers); " << pf.shown;
    EXPECT_EQ(pr.marks, std::vector<std::string>(2, "# wait"))
        << "mtp_draft_chain + forward: expected two fence waits, got " << pr.marks.size() << " markers; " << pr.shown;
    halo::test::expect_same_tick(tf, tr, "vulkan");
    for (std::size_t i = 0; i < fused.in.size(); ++i) {
        halo::test::expect_same_seq_state(*fused.s[i], *ref.s[i], dump_kv,
                                          "vulkan sequence " + std::to_string(i) + " k=" + std::to_string(fused.in[i].k));
    }
}

// next.md step 4, per-dispatch cost of the fused tick: the chain keeps every depth's device draft ids in ONE
// buffer, depth after depth (each depth's participants in sequence order), and both consumers gather runs of
// adjacent ids with one GET_ROWS: depth d >= 2 embeds all participants that were consecutive at depth d-1 at
// once, and the verify embeds each run of a sequence's ids that sit side by side in that buffer at once (a
// lone drafting sequence's d1..dk). Before, every device id was its own GET_ROWS (on the 27B each is one
// dispatch per embedding slab). Pass condition, in GET_ROWS dispatches of one fused tick, with a = MTP
// embedding dispatches per call and b = trunk embedding dispatches per call (each measured on its own):
//   - one sequence with k drafts: k*a (one per depth) + 2*b (verify: host x row, then d1..dk);
//   - k = [2, 2]: 2a + 6b (their verify ids interleave by depth, so each id stays its own GET_ROWS);
//   - k = [2, 3]: 3a + 6b (sequence 1's d2 and d3 sit in different depth regions but side by side: one call);
//   - k = [3, 1, 3]: 4a + 10b (depth 2 is two runs, prev = [0, 2]; depth 3 one run).
// And every batched sequence drafts and verifies exactly what it does alone, with distinct depth-1 winners
// across the batch so that reading another sequence's id would change the result.
TEST_F(VulkanSpec, ChainedDraftIdsAreGatheredOneGetRowsPerAdjacentRun) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel vk(ctx, *nm_, /*reuse=*/false);
    ASSERT_TRUE(vk.model->has_mtp()) << "tiny-f32.gguf has no MTP head";
    ASSERT_TRUE(vk.be->limits().lm_head_ids) << "the Vulkan backend must support device token ids";
    auto sp = vk.spec(GateMode::Always, false, false);
    // A sequence ready to draft (MTP queue flushed and its pool attached, so the profiled tick is steady).
    const auto ready = [&](const Toks& p, std::size_t k, std::vector<std::unique_ptr<SequenceState>>& keep) {
        keep.push_back(vk.seq());
        StepRequest pre;
        pre.seq = keep.back().get();
        pre.prefill = p;
        const Toks first = step1(sp, pre).out.at(0).tokens;
        SequenceState* one[] = {keep.back().get()};
        sp.flush_mtp(one);
        return halo::test::ChainVerifySeq{keep.back().get(), first.at(0), k};
    };
    const auto get_rows_dispatches = [](const Profile& p) {
        return static_cast<std::size_t>(
            std::count_if(p.lines.begin(), p.lines.end(), [](const std::string& l) { return l.starts_with("get_rows"); }));
    };
    const Toks prompts[] = {prompt("p0"), prompt("p1"), prompt("p2")};
    std::vector<std::unique_ptr<SequenceState>> keep;

    // b: a plain trunk forward over one host run embeds with exactly one GET_ROWS call.
    std::size_t b = 0;
    {
        auto s = vk.seq();
        const std::vector<std::size_t> last{prompts[0].size() - 1};
        hm::SeqStep st;
        st.tokens = prompts[0];
        st.kv = &s->kv;
        st.gdn = &s->gdn;
        st.logit_rows = last;
        hm::StepResult r;
        const Profile p = op_timings_profile("trunk", [&] { vk.model->forward(std::span(&st, 1), r); });
        b = get_rows_dispatches(p);
        ASSERT_GT(b, 0u) << "plain trunk forward: expected one GET_ROWS call, got 0 dispatches; " << p.shown;
    }
    // a: a k = 1 fused tick is depth 1 (a) + verify host x and d1 (2b), whether or not ids are joined.
    std::size_t a = 0;
    for (std::size_t k = 1; k <= 3; ++k) {
        const std::vector<halo::test::ChainVerifySeq> in{ready(prompts[0], k, keep)};
        const Profile p = op_timings_profile("one_k" + std::to_string(k), [&] { (void)halo::test::run_chain_verify_tick(*vk.model, in, true); });
        const std::size_t n = get_rows_dispatches(p);
        if (k == 1) {
            ASSERT_GT(n, 2 * b) << "k = 1 fused tick: expected a + 2b dispatches with b = " << b << ", got " << n << "; " << p.shown;
            a = n - 2 * b;
            continue;
        }
        EXPECT_EQ(n, k * a + 2 * b) << "one sequence, k = " << k << ": expected " << k << " depth GET_ROWS of " << a
                                    << " dispatch(es) + 2 verify calls (host x, one for d1..d" << k << ") of " << b
                                    << ", got " << n << " dispatches; " << p.shown;
    }

    struct Batch {
        std::vector<std::size_t> ks;
        std::size_t depth_calls, verify_calls;
    };
    // Verify: per drafting sequence one host call (its x, after the previous sequence's rows) and one call for its
    // d1..dk, read from the chain's sequence-major copies (LmHeadArgs::ids_scatter); depth-major ids alone
    // interleave the sequences, one call per id (6, 6 and 10 here).
    for (const Batch& c : {Batch{{2, 2}, 2, 4}, Batch{{2, 3}, 3, 4}, Batch{{3, 1, 3}, 4, 6}}) {
        std::string what = "k = [";
        for (std::size_t i = 0; i < c.ks.size(); ++i) what += (i ? ", " : "") + std::to_string(c.ks[i]);
        what += ']';
        std::vector<std::unique_ptr<SequenceState>> batch_keep, alone_keep;
        std::vector<halo::test::ChainVerifySeq> batch;
        batch.reserve(c.ks.size());
        for (std::size_t i = 0; i < c.ks.size(); ++i) batch.push_back(ready(prompts[i], c.ks[i], batch_keep));
        halo::test::ChainVerifyTick tb;
        const Profile pb = op_timings_profile("batch" + std::to_string(c.ks.size()) + "_" + std::to_string(c.depth_calls),
                                              [&] { tb = halo::test::run_chain_verify_tick(*vk.model, batch, true); });
        EXPECT_EQ(get_rows_dispatches(pb), c.depth_calls * a + c.verify_calls * b)
            << what << ": expected " << c.depth_calls << " depth GET_ROWS of " << a << " dispatch(es) + " << c.verify_calls
            << " verify calls of " << b << "; " << pb.shown;
        ASSERT_EQ(tb.draft.seqs.size(), c.ks.size()) << what;
        std::vector<std::int32_t> d1;
        for (std::size_t i = 0; i < c.ks.size(); ++i) {
            const std::vector<halo::test::ChainVerifySeq> one{ready(prompts[i], c.ks[i], alone_keep)};
            const halo::test::ChainVerifyTick ta = halo::test::run_chain_verify_tick(*vk.model, one, true);
            const auto& got = tb.draft.seqs[i].argmax;
            const auto& want = ta.draft.seqs.at(0).argmax;
            ASSERT_EQ(got.size(), want.size()) << what << " sequence " << i << ": draft count in the batch vs alone";
            ASSERT_FALSE(want.empty()) << what << " sequence " << i << ": drafted nothing alone";
            d1.push_back(want[0].index);
            for (std::size_t d = 0; d < want.size(); ++d) {
                EXPECT_EQ(got[d].index, want[d].index)
                    << what << " sequence " << i << " depth " << d + 1 << ": draft id in the batch differs from the same "
                    << "sequence drafting alone (depth gather read another sequence's or depth's id?)";
            }
            ASSERT_EQ(tb.verify.seqs.at(i).argmax.size(), ta.verify.seqs.at(0).argmax.size()) << what << " sequence " << i;
            for (std::size_t r = 0; r < ta.verify.seqs[0].argmax.size(); ++r) {
                EXPECT_EQ(tb.verify.seqs[i].argmax[r].index, ta.verify.seqs[0].argmax[r].index)
                    << what << " sequence " << i << " verify row " << r << ": target differs in the batch vs alone (row "
                    << "embedded from the wrong device id?)";
            }
        }
        // Without distinct depth-1 winners a gather that swaps or duplicates sequences' ids stays green.
        for (std::size_t i = 0; i < d1.size(); ++i) {
            for (std::size_t m = i + 1; m < d1.size(); ++m) {
                EXPECT_NE(d1[i], d1[m]) << what << ": sequences " << i << " and " << m << " draft the same depth-1 id " << d1[i]
                                        << " alone, so this case cannot tell their ids apart (pick other prompts)";
            }
        }
    }
}

// ---- next.md step 2: reduced MTP draft vocabulary (Qwen35Options::mtp_draft_vocab) on the device ----

namespace {

hm::Qwen35Options draft_vocab_options(std::size_t n, std::size_t valid_vocab = 0) {
    return hm::Qwen35Options{.valid_vocab = valid_vocab, .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = n};
}

/// Index of the first maximum of row[0, n) (the LM head's tie rule: lowest index wins).
std::int32_t prefix_argmax(std::span<const float> row, std::size_t n) {
    return static_cast<std::int32_t>(std::max_element(row.begin(), row.begin() + static_cast<std::ptrdiff_t>(n)) - row.begin());
}

}  // namespace

// One MTP step over prompt p1's teacher-forced rows (the trunk hidden of the full-vocab model, fed to
// every model so the head inputs are identical): with draft vocab N, an Argmax row's winner and its
// value are the full head's logits row restricted to [0, min(N, valid_vocab)); a Full step on the
// reduced model is the full head, logits bit for bit.
TEST_F(VulkanSpec, ReducedDraftVocabArgmaxIsTheFullHeadsPrefixArgmax) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel full(ctx, *nm_, draft_vocab_options(0));
    ASSERT_TRUE(full.model->has_mtp()) << "tiny-f32.gguf has no MTP head";
    const std::size_t V = full.model->n_vocab();
    const std::size_t E = full.model->n_embd();
    ASSERT_GE(V, 16u) << "tiny vocab too small for prefix cases";
    EXPECT_EQ(full.model->mtp_draft_vocab(), V) << "mtp_draft_vocab = 0 must override HALO_MTP_DRAFT_VOCAB and mean the full head";
    EXPECT_EQ(VkModel(ctx, *nm_, draft_vocab_options(V + 5)).model->mtp_draft_vocab(), V) << "N > n_vocab clamps to the full head";

    // The shared head input: trunk hidden rows of p1, then the MTP step tokens[1..] on hidden[0..n-1).
    const Toks pr = prompt("p1");
    ASSERT_GE(pr.size(), 3u);
    std::vector<float> hidden;
    {
        auto s = full.seq();
        const std::vector<std::size_t> last{pr.size() - 1};
        hm::SeqStep st;
        st.tokens = pr;
        st.kv = &s->kv;
        st.gdn = &s->gdn;
        st.logit_rows = last;
        st.want_hidden = true;
        hm::StepResult r;
        full.model->forward(std::span(&st, 1), r);
        hidden = r.seqs.at(0).hidden;
        ASSERT_EQ(hidden.size(), pr.size() * E);
    }
    const std::size_t n = pr.size() - 1;
    const Toks toks(pr.begin() + 1, pr.end());
    const std::span<const float> h(hidden.data(), n * E);
    std::vector<std::size_t> rows(n);
    for (std::size_t i = 0; i < n; ++i) rows[i] = i;
    const auto mtp = [&](const VkModel& m, hm::LogitsMode mode) {
        auto s = m.seq();
        hm::MtpStep st{.tokens = toks, .hidden = h, .kv = &*s->mtp_kv, .first_position = 1, .logit_rows = rows, .logits = mode};
        hm::StepResult r;
        m.model->mtp_forward(std::span(&st, 1), r);
        return r.seqs.at(0);
    };
    const hm::SeqOutput ref = mtp(full, hm::LogitsMode::Full);
    ASSERT_EQ(ref.logits.size(), n * V);
    const hm::SeqOutput ref_argmax = mtp(full, hm::LogitsMode::Argmax);

    struct Case {
        std::size_t draft, valid;
    };
    const Case cases[] = {{1, 0}, {7, 0}, {V / 3, 0}, {V - 1, 0}, {V / 3, V / 2}, {2 * V / 3, V / 2}};
    for (const Case& c : cases) {
        const std::size_t want_n = c.valid ? std::min(c.draft, c.valid) : c.draft;
        SCOPED_TRACE("draft_vocab=" + std::to_string(c.draft) + " valid_vocab=" + std::to_string(c.valid));
        const VkModel red(ctx, *nm_, draft_vocab_options(c.draft, c.valid));
        ASSERT_EQ(red.model->mtp_draft_vocab(), c.draft) << "Qwen35Options::mtp_draft_vocab was not applied";
        const hm::SeqOutput got = mtp(red, hm::LogitsMode::Argmax);
        ASSERT_EQ(got.argmax.size(), n);
        std::size_t outside = 0;  // rows whose full-head winner lies outside the prefix
        for (std::size_t i = 0; i < n; ++i) {
            const std::span<const float> row(ref.logits.data() + i * V, V);
            const std::int32_t want = prefix_argmax(row, want_n);
            EXPECT_EQ(got.argmax[i].index, want) << "row " << i << " (token " << toks[i] << "): reduced-head draft " << got.argmax[i].index
                                                 << " != argmax of the full logits over [0, " << want_n << ") = " << want;
            if (got.argmax[i].index == want) {
                EXPECT_EQ(got.argmax[i].value, row[static_cast<std::size_t>(want)])
                    << "row " << i << ": winning logit differs from the full head's logit " << want;
            }
            if (static_cast<std::size_t>(ref_argmax.argmax[i].index) >= want_n) ++outside;
        }
        if (want_n <= V / 3) EXPECT_GT(outside, 0u) << "no row's full-head winner lies outside the prefix: the case tests nothing";
        // Full logits ignore the draft vocabulary: the whole head, bit for bit the full model's.
        const hm::SeqOutput all = mtp(red, hm::LogitsMode::Full);
        EXPECT_TRUE(all.logits == ref.logits) << "a Full step on the reduced model must score every token row";
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t lim = c.valid ? c.valid : V;
            EXPECT_EQ(all.argmax[i].index, prefix_argmax(std::span<const float>(ref.logits.data() + i * V, V), lim)) << "Full row " << i;
        }
    }
}

// Speculative decoding with a reduced draft head: every draft lies in the prefix, the chained drafts
// (mtp_draft_chain's own head) equal the per-depth path's, and greedy output and sequence state equal
// plain decoding, since the trunk head verifies every draft.
TEST_F(VulkanSpec, ReducedDraftVocabKeepsGreedyAndChainEqualsHostPath) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel full(ctx, *nm_, draft_vocab_options(0));
    const std::size_t V = full.model->n_vocab();
    const std::size_t N = std::max<std::size_t>(1, V / 8);
    const VkModel red(ctx, *nm_, draft_vocab_options(N));
    ASSERT_EQ(red.model->mtp_draft_vocab(), N);
    std::size_t changed = 0;  // drafts of the full head that the prefix cannot produce
    for (const char* p : {"p0", "p1", "p2"}) {
        SCOPED_TRACE(p);
        const Toks pr = prompt(p);
        auto off = full.spec(GateMode::Off, false, false);
        auto so = full.seq();
        const SpecRun plain = generate(off, *so, pr, k_tokens, 0);
        ASSERT_EQ(plain.tokens.size(), k_tokens);
        for (std::size_t k = 1; k <= 3; ++k) {
            SCOPED_TRACE("k=" + std::to_string(k));
            auto fh = full.spec(GateMode::Always, false, false);
            auto sf = full.seq();
            for (const Toks& d : generate(fh, *sf, pr, k_tokens, k).drafts)
                changed += static_cast<std::size_t>(std::count_if(d.begin(), d.end(), [&](std::int32_t t) { return std::size_t(t) >= N; }));
            auto host = red.spec(GateMode::Always, false, false);
            auto sh = red.seq();
            const SpecRun ref = generate(host, *sh, pr, k_tokens, k);
            EXPECT_EQ(ref.tokens, plain.tokens) << "reduced-head MTP greedy " << str(ref.tokens) << " != plain " << str(plain.tokens);
            EXPECT_GT(host.metrics().drafted, 0u) << "MTP drafting never ran";
            for (std::size_t t = 0; t < ref.drafts.size(); ++t)
                for (const std::int32_t d : ref.drafts[t])
                    EXPECT_TRUE(d >= 0 && std::size_t(d) < N) << "tick " << t << " drafted " << d << ", outside the first " << N << " rows";
            expect_same_state(host, *sh, off, *so, "reduced head host path vs plain");
            for (const Flags& f : k_variants) {
                SCOPED_TRACE(f.name);
                auto sp = red.spec(GateMode::Always, f.device_hidden, f.chain);
                auto s = red.seq();
                const SpecRun got = generate(sp, *s, pr, k_tokens, k);
                EXPECT_EQ(got.tokens, plain.tokens) << f.name << " greedy " << str(got.tokens) << " != plain " << str(plain.tokens);
                const auto d = first_draft_diff(got.drafts, ref.drafts);
                EXPECT_EQ(d, -1) << f.name << ": drafts of tick " << d << " differ from the reduced-head host path: got "
                                 << (d >= 0 && std::size_t(d) < got.drafts.size() ? str(got.drafts[d]) : "<none>") << ", host "
                                 << (d >= 0 && std::size_t(d) < ref.drafts.size() ? str(ref.drafts[d]) : "<none>");
                expect_same_state(sp, *s, off, *so, std::string("reduced head ") + f.name + " vs plain");
            }
        }
    }
    EXPECT_GT(changed, 0u) << "the full head never drafted outside the first " << N << " rows: the prefix restriction went untested";
    std::printf("[draft vocab %zu of %zu] full-head drafts outside the prefix: %zu\n", N, V, changed);
}

// ---- next.md step 2 (FR-Spec): a draft head gathered from listed token ids (Qwen35Options::mtp_draft_ids) ----

namespace {

hm::Qwen35Options draft_ids_options(std::vector<std::int32_t> ids, std::size_t valid_vocab = 0) {
    return hm::Qwen35Options{
        .valid_vocab = valid_vocab, .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .mtp_draft_ids = std::move(ids)};
}

/// A stand-in frequency list: n distinct ids spread over the whole vocabulary in a seeded, unsorted order
/// (so it is neither a prefix nor ascending), always holding V - 1 and 0.
std::vector<std::int32_t> scattered_ids(std::size_t V, std::size_t n) {
    std::vector<std::int32_t> all(V);
    for (std::size_t i = 0; i < V; ++i) all[i] = static_cast<std::int32_t>(i);
    // A fixed seed on purpose: the test needs the same scattered list every run (deterministic suite).
    // NOLINTNEXTLINE(bugprone-random-generator-seed)
    std::mt19937 rng(20261204);
    std::shuffle(all.begin(), all.end(), rng);
    std::vector<std::int32_t> ids{static_cast<std::int32_t>(V - 1)};
    for (const std::int32_t t : all) {
        if (ids.size() + 1 >= n) break;
        if (t != 0 && t != static_cast<std::int32_t>(V - 1)) ids.push_back(t);
    }
    ids.push_back(0);
    return ids;
}

/// The id of `ids` with the largest logit in `row`; ties go to the earlier listed id (the head's row order).
std::int32_t listed_argmax(std::span<const float> row, std::span<const std::int32_t> ids) {
    std::int32_t best = ids[0];
    for (const std::int32_t t : ids)
        if (row[static_cast<std::size_t>(t)] > row[static_cast<std::size_t>(best)]) best = t;
    return best;
}

}  // namespace

// One MTP step over prompt p1's teacher-forced rows: with a gathered draft head, an Argmax row's winner is
// the listed id with the largest full-head logit (same value bit for bit: the gathered rows are the full
// head's bytes), a Full step still scores the whole head, and bad lists are refused at load.
TEST_F(VulkanSpec, GatheredDraftIdsArgmaxIsTheFullHeadsArgmaxOverTheList) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel full(ctx, *nm_, draft_vocab_options(0));
    ASSERT_TRUE(full.model->has_mtp()) << "tiny-f32.gguf has no MTP head";
    const std::size_t V = full.model->n_vocab();
    const std::size_t E = full.model->n_embd();
    EXPECT_TRUE(full.model->mtp_draft_ids().empty()) << "no list given, yet the model reports draft ids";

    const Toks pr = prompt("p1");
    ASSERT_GE(pr.size(), 3u);
    std::vector<float> hidden;
    {
        auto s = full.seq();
        const std::vector<std::size_t> last{pr.size() - 1};
        hm::SeqStep st;
        st.tokens = pr;
        st.kv = &s->kv;
        st.gdn = &s->gdn;
        st.logit_rows = last;
        st.want_hidden = true;
        hm::StepResult r;
        full.model->forward(std::span(&st, 1), r);
        hidden = r.seqs.at(0).hidden;
        ASSERT_EQ(hidden.size(), pr.size() * E);
    }
    const std::size_t n = pr.size() - 1;
    const Toks toks(pr.begin() + 1, pr.end());
    const std::span<const float> h(hidden.data(), n * E);
    std::vector<std::size_t> rows(n);
    for (std::size_t i = 0; i < n; ++i) rows[i] = i;
    const auto mtp = [&](const VkModel& m, hm::LogitsMode mode) {
        auto s = m.seq();
        hm::MtpStep st{.tokens = toks, .hidden = h, .kv = &*s->mtp_kv, .first_position = 1, .logit_rows = rows, .logits = mode};
        hm::StepResult r;
        m.model->mtp_forward(std::span(&st, 1), r);
        return r.seqs.at(0);
    };
    const hm::SeqOutput ref = mtp(full, hm::LogitsMode::Full);
    ASSERT_EQ(ref.logits.size(), n * V);

    std::vector<std::vector<std::int32_t>> lists{scattered_ids(V, V / 8), scattered_ids(V, 7), {static_cast<std::int32_t>(V / 2)}};
    // A list holding every row's full-head winner, last: the gathered head must find it wherever it is listed.
    std::vector<std::int32_t> winners = scattered_ids(V, 5);
    for (std::size_t i = 0; i < n; ++i) {
        const auto row = std::span<const float>(ref.logits.data() + i * V, V);
        const auto t = static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
        if (std::find(winners.begin(), winners.end(), t) == winners.end()) winners.push_back(t);
    }
    lists.push_back(winners);
    for (std::size_t li = 0; li < lists.size(); ++li) {
        const std::vector<std::int32_t>& ids = lists[li];
        const bool holds_winners = li + 1 == lists.size();
        SCOPED_TRACE("list of " + std::to_string(ids.size()) + " ids, first " + std::to_string(ids[0]));
        const VkModel g(ctx, *nm_, draft_ids_options(ids));
        ASSERT_EQ(g.model->mtp_draft_vocab(), ids.size()) << "mtp_draft_vocab must report the list's length";
        const std::span<const std::int32_t> got_ids = g.model->mtp_draft_ids();
        ASSERT_TRUE(std::equal(got_ids.begin(), got_ids.end(), ids.begin(), ids.end())) << "mtp_draft_ids must be the list, in order";
        const hm::SeqOutput got = mtp(g, hm::LogitsMode::Argmax);
        ASSERT_EQ(got.argmax.size(), n);
        std::size_t moved = 0;  // rows whose full-head winner is not listed
        for (std::size_t i = 0; i < n; ++i) {
            const std::span<const float> row(ref.logits.data() + i * V, V);
            const std::int32_t want = listed_argmax(row, ids);
            EXPECT_EQ(got.argmax[i].index, want) << "row " << i << " (token " << toks[i] << "): gathered-head draft " << got.argmax[i].index
                                                 << " != the listed id with the largest full-head logit " << want;
            if (got.argmax[i].index == want) {
                EXPECT_EQ(std::bit_cast<std::uint32_t>(got.argmax[i].value), std::bit_cast<std::uint32_t>(row[static_cast<std::size_t>(want)]))
                    << "row " << i << ": winning logit differs from the full head's logit of " << want;
            }
            const auto top = static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
            if (std::find(ids.begin(), ids.end(), top) == ids.end()) ++moved;
        }
        if (holds_winners) {
            EXPECT_EQ(moved, 0u) << "the winners list must hold every row's full-head winner";
        } else {
            EXPECT_GT(moved, 0u) << "every row's full-head winner is listed: the restriction is untested";
        }
        const hm::SeqOutput all = mtp(g, hm::LogitsMode::Full);
        EXPECT_TRUE(all.logits == ref.logits) << "a Full step on the gathered-head model must score every token row";
    }
    // Bad lists are refused at load, naming the id.
    const auto V32 = static_cast<std::int32_t>(V);
    EXPECT_THROW(VkModel(ctx, *nm_, draft_ids_options({3, 9, 3})), halo::Error) << "a listed-twice id must be refused";
    EXPECT_THROW(VkModel(ctx, *nm_, draft_ids_options({1, V32})), halo::Error) << "id n_vocab must be refused";
    EXPECT_THROW(VkModel(ctx, *nm_, draft_ids_options({-1})), halo::Error) << "a negative id must be refused";
    EXPECT_THROW(VkModel(ctx, *nm_, draft_ids_options({1, V32 / 2}, V / 2)), halo::Error) << "an id at valid_vocab must be refused";
    EXPECT_EQ(VkModel(ctx, *nm_, draft_ids_options({})).model->mtp_draft_vocab(), V) << "an empty list = no list (the full head)";
}

// HALO_MTP_DRAFT_IDS (used when Qwen35Options::mtp_draft_ids is nullopt): a file of whitespace-separated ids, in
// order; a malformed or empty file is refused at load.
TEST_F(VulkanSpec, GatheredDraftIdsLoadFromTheEnvFile) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    for (const char* var : {"HALO_MTP_DRAFT_IDS", "HALO_MTP_DRAFT_VOCAB"})
        if (std::getenv(var) != nullptr) GTEST_SKIP() << var << " is set by the caller";
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("halo-draft-ids-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            ::unsetenv("HALO_MTP_DRAFT_IDS");
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{dir};
    const auto write = [&](const char* name, const char* text) {
        const std::filesystem::path f = dir / name;
        std::FILE* fp = std::fopen(f.c_str(), "w");
        EXPECT_NE(fp, nullptr) << "cannot write " << f;
        if (fp != nullptr) {
            std::fputs(text, fp);
            std::fclose(fp);
        }
        return f.string();
    };
    // Neither mtp_draft_ids nor mtp_draft_vocab set: the env decides.
    const hm::Qwen35Options from_env{.reuse_streams = false, .fuse_gemv = ""};
    ASSERT_FALSE(from_env.mtp_draft_ids.has_value() || from_env.mtp_draft_vocab.has_value());
    ::setenv("HALO_MTP_DRAFT_IDS", write("ok.txt", "  5\n2\t9 \n").c_str(), 1);
    const VkModel g(ctx, *nm_, from_env);
    const std::span<const std::int32_t> ids = g.model->mtp_draft_ids();
    EXPECT_EQ(std::vector<std::int32_t>(ids.begin(), ids.end()), (std::vector<std::int32_t>{5, 2, 9}))
        << "the env file's ids, in file order";
    for (const auto& [name, text] : {std::pair{"word.txt", "5 x 9"}, std::pair{"empty.txt", " \n"}, std::pair{"neg.txt", "4 -2"}}) {
        ::setenv("HALO_MTP_DRAFT_IDS", write(name, text).c_str(), 1);
        EXPECT_THROW(VkModel(ctx, *nm_, from_env), halo::Error) << name << " ('" << text << "') must be refused";
    }
    // An explicit mtp_draft_vocab (here 0, the full head) settles the head: the env list is ignored.
    ::setenv("HALO_MTP_DRAFT_IDS", write("ok2.txt", "5 2 9").c_str(), 1);
    const VkModel pinned(ctx, *nm_, draft_vocab_options(0));
    EXPECT_TRUE(pinned.model->mtp_draft_ids().empty()) << "mtp_draft_vocab = 0 must override HALO_MTP_DRAFT_IDS";
    EXPECT_EQ(pinned.model->mtp_draft_vocab(), pinned.model->n_vocab());
    EXPECT_EQ(g.model->mtp_head_bytes(), g.model->mtp_draft_head_bytes()) << "a draft reads only the gathered rows";
    EXPECT_EQ(g.model->mtp_draft_head_bytes(), pinned.model->mtp_head_bytes() / pinned.model->n_vocab() * 3)
        << "3 gathered rows of the full head's row size";
    EXPECT_EQ(pinned.model->mtp_draft_head_bytes(), 0u);
    ::setenv("HALO_MTP_DRAFT_IDS", (dir / "missing.txt").c_str(), 1);
    EXPECT_THROW(VkModel(ctx, *nm_, from_env), halo::Error) << "a missing file must be refused";
}

// Speculative decoding with a gathered draft head: every draft is a listed id; the chained drafts, whose
// device-side ids go through LmHeadArgs::id_map into the next depth's embedding and the fused verify, equal
// the per-depth path's (host-mapped ids); greedy output and state equal plain decoding.
TEST_F(VulkanSpec, GatheredDraftIdsKeepGreedyAndChainEqualsHostPath) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const VkModel full(ctx, *nm_, draft_vocab_options(0));
    const std::size_t V = full.model->n_vocab();
    const std::vector<std::int32_t> ids = scattered_ids(V, std::max<std::size_t>(2, V / 8));
    const VkModel g(ctx, *nm_, draft_ids_options(ids));
    ASSERT_EQ(g.model->mtp_draft_vocab(), ids.size());
    std::size_t moved = 0;  // drafts of the full head that the list cannot produce
    const auto listed = [&](std::int32_t t) { return std::find(ids.begin(), ids.end(), t) != ids.end(); };
    for (const char* p : {"p0", "p1", "p2"}) {
        SCOPED_TRACE(p);
        const Toks pr = prompt(p);
        auto off = full.spec(GateMode::Off, false, false);
        auto so = full.seq();
        const SpecRun plain = generate(off, *so, pr, k_tokens, 0);
        ASSERT_EQ(plain.tokens.size(), k_tokens);
        for (std::size_t k = 1; k <= 3; ++k) {
            SCOPED_TRACE("k=" + std::to_string(k));
            auto fh = full.spec(GateMode::Always, false, false);
            auto sf = full.seq();
            for (const Toks& d : generate(fh, *sf, pr, k_tokens, k).drafts)
                moved += static_cast<std::size_t>(std::count_if(d.begin(), d.end(), [&](std::int32_t t) { return !listed(t); }));
            auto host = g.spec(GateMode::Always, false, false);
            auto sh = g.seq();
            const SpecRun ref = generate(host, *sh, pr, k_tokens, k);
            EXPECT_EQ(ref.tokens, plain.tokens) << "gathered-head MTP greedy " << str(ref.tokens) << " != plain " << str(plain.tokens);
            EXPECT_GT(host.metrics().drafted, 0u) << "MTP drafting never ran";
            for (std::size_t t = 0; t < ref.drafts.size(); ++t)
                for (const std::int32_t d : ref.drafts[t]) EXPECT_TRUE(listed(d)) << "tick " << t << " drafted " << d << ", which is not listed";
            expect_same_state(host, *sh, off, *so, "gathered head host path vs plain");
            for (const Flags& f : k_variants) {
                SCOPED_TRACE(f.name);
                auto sp = g.spec(GateMode::Always, f.device_hidden, f.chain);
                auto s = g.seq();
                const SpecRun got = generate(sp, *s, pr, k_tokens, k);
                EXPECT_EQ(got.tokens, plain.tokens) << f.name << " greedy " << str(got.tokens) << " != plain " << str(plain.tokens);
                const auto d = first_draft_diff(got.drafts, ref.drafts);
                EXPECT_EQ(d, -1) << f.name << ": drafts of tick " << d << " differ from the gathered-head host path: got "
                                 << (d >= 0 && std::size_t(d) < got.drafts.size() ? str(got.drafts[d]) : "<none>") << ", host "
                                 << (d >= 0 && std::size_t(d) < ref.drafts.size() ? str(ref.drafts[d]) : "<none>");
                expect_same_state(sp, *s, off, *so, std::string("gathered head ") + f.name + " vs plain");
            }
        }
    }
    EXPECT_GT(moved, 0u) << "the full head never drafted an unlisted id: the gathered head went untested";
    std::printf("[draft ids %zu of %zu] full-head drafts not listed: %zu\n", ids.size(), V, moved);
}

// ---- next.md step 8: repacked weights (Qwen35Options::repack, HALO_REPACK) through the model -------

// The kernel gate (VkHead.GemvRepacked*) holds Ops::gemv_repacked bitwise to the raw-layout tree gemv;
// this is the model-level half: qwen35 loading its Q5_K / Q6_K / IQ4_XS gemv weights repacked must
// emit the same greedy tokens and MTP drafts (k = 0 and 3) and leave the same trunk KV / GDN / hidden /
// MTP KV, bit for bit, as the raw layout. The f32 tiny model never repacks, so this runs on the
// quantized tiny models the Vulkan backend can load whole: tiny-q6_k (Q6_K gemvs) and tiny-iq4_xs
// (IQ4_XS gemvs). tiny-q4_k_m / tiny-q5_k_m carry Q5_0 / Q5_1 tensors, which it has no matvec for, so
// Q5_K repack stays covered by the kernel gate only. The raw side must take the same reduction as the _rp shaders (tree, no
// cooperative-matrix GEMM), so the test skips when HALO_SUBGROUP_REDUCE or HALO_COOPMAT change that.
TEST(VulkanRepack, QuantizedTinyModelsAreBitwiseTheRawLayout) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    if (const char* e = std::getenv("HALO_SUBGROUP_REDUCE"); e != nullptr && *e != '\0' && std::string(e) != "0")
        GTEST_SKIP() << "HALO_SUBGROUP_REDUCE is set: raw gemvs use subgroupAdd, the _rp shaders the tree";
    if (ctx->coopmat_enabled()) GTEST_SKIP() << "HALO_COOPMAT is on: raw SWAR-type prefill takes the fp16 GEMM, repacked never does";
    const auto golden = halo::test::Golden::load();
    if (!golden) GTEST_SKIP() << "golden data missing under " << halo::test::tiny_dir();
    std::size_t files = 0;
    for (const char* file : {"tiny-q6_k.gguf", "tiny-iq4_xs.gguf"}) {
        SCOPED_TRACE(file);
        const auto path = halo::test::tiny_dir() / file;
        if (!std::filesystem::exists(path)) {
            ADD_FAILURE() << "tiny model missing: " << path << " (the golden dir is present)";
            continue;
        }
        const auto nm = halo::model::NormalizedModel::load(path);
        const auto options = [](bool repack) {
            return hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .repack = repack};
        };
        const VkModel raw(ctx, nm, options(false));
        const VkModel rp(ctx, nm, options(true));
        ASSERT_EQ(raw.model->repacked_mats(), 0u) << file << ": repack = false must override HALO_REPACK";
        ASSERT_GT(rp.model->repacked_mats(), 0u) << file << ": repack = true loaded no Q5_K / Q6_K / IQ4_XS gemv weight repacked";
        {
            hm::Qwen35 cpu(nm, nullptr, options(true));
            EXPECT_EQ(cpu.repacked_mats(), 0u) << file << ": the CPU backend has no repacked gemv and must load raw";
        }
        ++files;
        const std::size_t ks[] = {0, rp.model->has_mtp() ? std::size_t{3} : std::size_t{0}};
        for (const char* p : {"p0", "p1", "p2"}) {
            SCOPED_TRACE(p);
            const Toks pr = golden->i32(std::string(p) + ".tokens");
            for (const std::size_t k : ks) {
                SCOPED_TRACE("k=" + std::to_string(k));
                const GateMode mode = k == 0 ? GateMode::Off : GateMode::Always;
                auto sa = raw.spec(mode, false, false);
                auto sb = rp.spec(mode, false, false);
                auto qa = raw.seq();
                auto qb = rp.seq();
                const SpecRun a = generate(sa, *qa, pr, k_tokens, k);
                const SpecRun b = generate(sb, *qb, pr, k_tokens, k);
                ASSERT_EQ(a.tokens.size(), k_tokens);
                EXPECT_EQ(b.tokens, a.tokens) << file << " repacked greedy " << str(b.tokens) << " != raw layout " << str(a.tokens);
                const auto d = first_draft_diff(b.drafts, a.drafts);
                EXPECT_EQ(d, -1) << file << ": drafts of tick " << d << " differ from the raw layout: got "
                                 << (d >= 0 && std::size_t(d) < b.drafts.size() ? str(b.drafts[d]) : "<none>") << ", raw "
                                 << (d >= 0 && std::size_t(d) < a.drafts.size() ? str(a.drafts[d]) : "<none>");
                expect_same_state(sb, *qb, sa, *qa, std::string(file) + " repacked vs raw");
            }
        }
        std::printf("[repack %s] %zu Mats repacked, mtp %s\n", file, rp.model->repacked_mats(), rp.model->has_mtp() ? "yes" : "no");
    }
    EXPECT_EQ(files, 2u) << "not every quantized tiny model was checked";
}

// ---- next.md step 10: the fused FFN input norm (Qwen35Options::fuse_norm, HALO_FUSE_NORM) through the model ----

namespace {

// Greedy tokens and MTP drafts (k = 0, and k = 3 per-depth and as the fused draft chain, prompts p0-p2), trunk KV /
// GDN / hidden / MTP KV of `fused` bit for bit those of `plain` (the same tiny model with the separate norms).
void expect_fused_norm_bitwise(const VkModel& plain, const VkModel& fused, const halo::test::Golden& golden,
                               const char* file) {
    const std::size_t ks[] = {0, fused.model->has_mtp() ? std::size_t{3} : std::size_t{0}};
    for (const char* p : {"p0", "p1", "p2"}) {
        SCOPED_TRACE(p);
        const Toks pr = golden.i32(std::string(p) + ".tokens");
        for (const std::size_t k : ks) {
            for (const bool chain : {false, true}) {
                if (chain && k == 0) continue;
                SCOPED_TRACE("k=" + std::to_string(k) + (chain ? " chain" : ""));
                const GateMode mode = k == 0 ? GateMode::Off : GateMode::Always;
                auto sa = plain.spec(mode, false, chain);
                auto sb = fused.spec(mode, false, chain);
                auto qa = plain.seq();
                auto qb = fused.seq();
                const SpecRun a = generate(sa, *qa, pr, k_tokens, k);
                const SpecRun b = generate(sb, *qb, pr, k_tokens, k);
                ASSERT_EQ(a.tokens.size(), k_tokens);
                EXPECT_EQ(b.tokens, a.tokens) << file << " fused-norm greedy " << str(b.tokens) << " != separate norm " << str(a.tokens);
                const auto d = first_draft_diff(b.drafts, a.drafts);
                EXPECT_EQ(d, -1) << file << ": drafts of tick " << d << " differ from the separate norm: got "
                                 << (d >= 0 && std::size_t(d) < b.drafts.size() ? str(b.drafts[d]) : "<none>") << ", separate "
                                 << (d >= 0 && std::size_t(d) < a.drafts.size() ? str(a.drafts[d]) : "<none>");
                expect_same_state(sb, *qb, sa, *qa, std::string(file) + " fused norm vs separate norm");
            }
        }
    }
}

}  // namespace

// The kernel gate (VkHead.GemvFusedNorm*) holds the fused-norm gemv bitwise to rms_norm + the unfused gemv; this is
// the model-level half. With fuse_norm on, every one-row forward (plain decode, each per-depth MTP draft) skips the
// post-attention rms_norm and lets the FFN gate / up gemvs normalize x themselves, and likewise the mixer's input norm
// (the previous layer's last add + norm becomes a plain add; the attention q / k / v or GDN qkv / gate / beta / alpha
// gemvs apply attn_norm), and so do the R > 1 forwards that are not prompt steps (the MTP verify; see
// MultiRowForwardsFuseTheNormButPromptStepsKeepIt), while prompt steps keep the separate norms. So the pass condition is: greedy tokens and MTP drafts (k = 0 and 3,
// prompts p0-p2), trunk KV / GDN / hidden / MTP KV bit for bit the unfused model's. If the fused decode rounded
// differently from the verify, MTP greedy would drift from plain greedy here. Runs on the quantized tiny models
// whose gate / up are SWAR types the fused shaders cover (tiny-q6_k: Q6_K, tiny-iq4_xs: IQ4_XS), with the tree
// reduction pinned (subgroup_reduce off), the only configuration where the backend allows the fusion
// (VulkanBackend.FusedNormIsOfferedOnlyWhereItIsBitwiseTheSeparateGemv). Row-fused (fuse_gemv ffn) or repacked
// gate / up Mats, and the CPU backend, must not fuse.
TEST(VulkanFuseNorm, QuantizedTinyModelsAreBitwiseTheSeparateNorm) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const auto golden = halo::test::Golden::load();
    if (!golden) GTEST_SKIP() << "golden data missing under " << halo::test::tiny_dir();
    const hb::VulkanBackendOptions tree{.ops = {.subgroup_reduce = false}};
    std::size_t files = 0;
    for (const char* file : {"tiny-q6_k.gguf", "tiny-iq4_xs.gguf"}) {
        SCOPED_TRACE(file);
        const auto path = halo::test::tiny_dir() / file;
        if (!std::filesystem::exists(path)) {
            ADD_FAILURE() << "tiny model missing: " << path << " (the golden dir is present)";
            continue;
        }
        const auto nm = halo::model::NormalizedModel::load(path);
        const auto options = [](bool fuse, bool repack = false) {
            return hm::Qwen35Options{
                .reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .repack = repack, .fuse_norm = fuse};
        };
        const VkModel plain(ctx, nm, options(false), tree);
        const VkModel fused(ctx, nm, options(true), tree);
        ASSERT_EQ(plain.model->norm_fused_layers(), 0u) << file << ": fuse_norm = false must override HALO_FUSE_NORM";
        ASSERT_EQ(plain.model->mixer_norm_fused_layers(), 0u) << file << ": fuse_norm = false must override HALO_FUSE_NORM";
        const std::size_t n_layers = nm.layers().size() + (fused.model->has_mtp() ? 1u : 0u);
        ASSERT_EQ(fused.model->norm_fused_layers(), n_layers)
            << file << ": fuse_norm = true should fuse the FFN norm of every layer (trunk + MTP block)";
        ASSERT_EQ(fused.model->mixer_norm_fused_layers(), n_layers)
            << file << ": fuse_norm = true should fuse the mixer input norm of every layer (Q6_K / IQ4_XS / Q8_0 / F32 inputs)";
        {
            hm::Qwen35 cpu(nm, nullptr, options(true));
            EXPECT_EQ(cpu.norm_fused_layers(), 0u) << file << ": the CPU backend has no fused-norm gemv and must not fuse";
            EXPECT_EQ(cpu.mixer_norm_fused_layers(), 0u) << file << ": the CPU backend has no fused-norm gemv and must not fuse";
            const VkModel fused_gemv(ctx, nm, hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "ffn", .fuse_norm = true}, tree);
            EXPECT_EQ(fused_gemv.model->norm_fused_layers(), 0u) << file << ": a row-fused gate|up Mat cannot take the norm";
            const VkModel repacked(ctx, nm, options(true, /*repack=*/true), tree);
            EXPECT_EQ(repacked.model->norm_fused_layers(), 0u)
                << file << ": repacked gate / up Mats have no fused-norm shader and must keep the separate norm";
            EXPECT_EQ(repacked.model->mixer_norm_fused_layers(), 0u)
                << file << ": every mixer has a repacked input Mat, which has no fused-norm shader and must keep the separate norm";
        }
        ++files;
        expect_fused_norm_bitwise(plain, fused, *golden, file);
        std::printf("[fuse-norm %s] %zu FFN / %zu mixer norms fused, mtp %s\n", file, fused.model->norm_fused_layers(),
                    fused.model->mixer_norm_fused_layers(), fused.model->has_mtp() ? "yes" : "no");
    }
    EXPECT_EQ(files, 2u) << "not every quantized tiny model was checked";
}

// The F32 / Q8_0 fused-norm gemvs (matvec_{f32,q8_0}_normed) through the model: on tiny-f32 and tiny-q8_0 every FFN
// and every mixer input Mat is one of those types, so with fuse_norm on every one-row forward runs no input or
// post-attention rms_norm except the output / MTP head norms. Same pass condition as above. With HALO_FUSE_GEMV=1 the
// attention q|k|v and the GDN beta|alpha are row-fused Mats (and beta|alpha carries the gates epilogue, which cannot
// take a norm), so no mixer may fuse there.
TEST(VulkanFuseNorm, F32AndQ8TinyModelsFuseFfnAndMixerNormsBitwise) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const auto golden = halo::test::Golden::load();
    if (!golden) GTEST_SKIP() << "golden data missing under " << halo::test::tiny_dir();
    const hb::VulkanBackendOptions tree{.ops = {.subgroup_reduce = false}};
    std::size_t files = 0;
    for (const char* file : {"tiny-q8_0.gguf", "tiny-f32.gguf"}) {
        SCOPED_TRACE(file);
        const auto path = halo::test::tiny_dir() / file;
        if (!std::filesystem::exists(path)) {
            ADD_FAILURE() << "tiny model missing: " << path << " (the golden dir is present)";
            continue;
        }
        const auto nm = halo::model::NormalizedModel::load(path);
        const auto options = [](bool fuse, const char* fuse_gemv = "") {
            return hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = fuse_gemv, .mtp_draft_vocab = 0, .fuse_norm = fuse};
        };
        const VkModel plain(ctx, nm, options(false), tree);
        const VkModel fused(ctx, nm, options(true), tree);
        const std::size_t n_layers = nm.layers().size() + (fused.model->has_mtp() ? 1u : 0u);
        ASSERT_EQ(fused.model->norm_fused_layers(), n_layers) << file << ": every F32 / Q8_0 FFN should take the fused norm";
        ASSERT_EQ(fused.model->mixer_norm_fused_layers(), n_layers)
            << file << ": every F32 / Q8_0 mixer should take the fused input norm";
        {
            const VkModel fused_gemv(ctx, nm, options(true, "1"), tree);
            ASSERT_TRUE(fused_gemv.model->fused_projections().ba && fused_gemv.model->fused_projections().qkv)
                << file << ": HALO_FUSE_GEMV=1 should row-fuse beta|alpha and q|k|v";
            EXPECT_EQ(fused_gemv.model->mixer_norm_fused_layers(), 0u)
                << file << ": row-fused q|k|v / beta|alpha Mats cannot take the mixer norm";
        }
        ++files;
        expect_fused_norm_bitwise(plain, fused, *golden, file);
        std::printf("[fuse-norm %s] %zu FFN / %zu mixer norms fused, mtp %s\n", file, fused.model->norm_fused_layers(),
                    fused.model->mixer_norm_fused_layers(), fused.model->has_mtp() ? "yes" : "no");
    }
    EXPECT_EQ(files, 2u) << "not every F32 / Q8_0 tiny model was checked";
}

// A model where only some layers fuse the mixer norm: with HALO_FUSE_GEMV=qkv the attention layers (3 and 7 of
// tiny-q6_k, and the MTP block) read a row-fused q|k|v Mat, which keeps the separate norm, while the GDN layers fuse.
// So layer i's last add must write the next layer's xn exactly when layer i + 1 does not fuse (GDN 2 -> attention 3),
// and a fused layer follows an unfused one (attention 3 -> GDN 4). Same pass condition, against the same qkv-fused
// model with fuse_norm off.
TEST(VulkanFuseNorm, PartlyFusedMixerNormsAreBitwiseTheSeparateNorm) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const auto golden = halo::test::Golden::load();
    if (!golden) GTEST_SKIP() << "golden data missing under " << halo::test::tiny_dir();
    const hb::VulkanBackendOptions tree{.ops = {.subgroup_reduce = false}};
    const char* file = "tiny-q6_k.gguf";
    const auto path = halo::test::tiny_dir() / file;
    ASSERT_TRUE(std::filesystem::exists(path)) << "tiny model missing: " << path << " (the golden dir is present)";
    const auto nm = halo::model::NormalizedModel::load(path);
    const auto options = [](bool fuse) {
        return hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "qkv", .mtp_draft_vocab = 0, .fuse_norm = fuse};
    };
    const VkModel plain(ctx, nm, options(false), tree);
    const VkModel fused(ctx, nm, options(true), tree);
    ASSERT_TRUE(fused.model->fused_projections().qkv) << file << ": HALO_FUSE_GEMV=qkv should row-fuse q|k|v";
    std::size_t n_gdn = 0;
    for (const auto& l : nm.layers()) n_gdn += l.kind == halo::model::LayerKind::GatedDeltaNet ? 1 : 0;
    ASSERT_GT(n_gdn, 0u);
    ASSERT_LT(n_gdn, nm.layers().size()) << file << ": needs attention and GDN layers to mix fused and unfused mixers";
    ASSERT_EQ(fused.model->mixer_norm_fused_layers(), n_gdn)
        << file << ": exactly the GDN mixers should fuse (the q|k|v-fused attention layers and MTP block keep the norm)";
    expect_fused_norm_bitwise(plain, fused, *golden, file);
    std::printf("[fuse-norm %s qkv-fused] %zu FFN / %zu mixer norms fused\n", file, fused.model->norm_fused_layers(),
                fused.model->mixer_norm_fused_layers());
}

// The R > 1 forwards (next.md step 10, batched slice): with fuse_norm on, a multi-row forward that is not a prompt
// step (an MTP verify, several sequences decoded in one batch, a multi-row mtp_forward) fuses its norms like a decode
// row, on the batched _normed gemvs (VkHead.GemvFusedNormBatched*), while a prompt step (SeqStep::prefill, which may
// take the coopmat GEMM, a form without the norm prologue), and a forward batching a prompt step with decode rows, keep
// the separate norms. Pass condition on tiny-q8_0 (F32 / Q8_0 mains), tiny-q6_k and tiny-iq4_xs (SWAR mains), each with
// every FFN and mixer input Mat fusable (trunk and MTP block):
//   - the prompt steps, and a 1-row decode batched with a 3-row prompt chunk, dispatch no _normed gemv;
//   - a batch of two sequences (3 + 2 rows, not prefill) dispatches _normed gemvs and exactly one add_rms_norm (the
//     output norm), and a 3-row mtp_forward exactly one (the MTP head norm): every other norm went into a gemv;
//   - every forward's argmax and hidden rows are bit for bit the same model's with fuse_norm off.
TEST(VulkanFuseNorm, MultiRowForwardsFuseTheNormButPromptStepsKeepIt) {
    HALO_VK_CONTEXT_OR_SKIP(ctx);
    const auto golden = halo::test::Golden::load();
    if (!golden) GTEST_SKIP() << "golden data missing under " << halo::test::tiny_dir();
    const hb::VulkanBackendOptions tree{.ops = {.subgroup_reduce = false}};
    const auto options = [](bool fuse) {
        return hm::Qwen35Options{.reuse_streams = false, .fuse_gemv = "", .mtp_draft_vocab = 0, .fuse_norm = fuse};
    };
    const auto count = [](const Profile& p, std::string_view what, bool suffix) {
        return static_cast<std::size_t>(std::count_if(p.lines.begin(), p.lines.end(), [&](const std::string& l) {
            const std::string_view name = std::string_view(l).substr(0, l.find(' '));
            return suffix ? name.ends_with(what) : name == what;
        }));
    };
    const auto step = [](SequenceState& q, std::span<const std::int32_t> toks, std::span<const std::size_t> rows, bool prefill) {
        hm::SeqStep s;
        s.tokens = toks;
        s.kv = &q.kv;
        s.gdn = &q.gdn;
        s.logit_rows = rows;
        s.prefill = prefill;
        s.want_hidden = !prefill;
        return s;
    };
    const auto same = [](const hm::StepResult& got, const hm::StepResult& want, const std::string& what) {
        ASSERT_EQ(got.seqs.size(), want.seqs.size()) << what;
        for (std::size_t i = 0; i < want.seqs.size(); ++i) {
            const auto& g = got.seqs[i];
            const auto& w = want.seqs[i];
            ASSERT_EQ(g.argmax.size(), w.argmax.size()) << what << ", sequence " << i << ": logit rows";
            for (std::size_t r = 0; r < w.argmax.size(); ++r) {
                EXPECT_EQ(g.argmax[r].index, w.argmax[r].index) << what << ", sequence " << i << " row " << r << ": argmax token";
                EXPECT_EQ(std::bit_cast<std::uint32_t>(g.argmax[r].value), std::bit_cast<std::uint32_t>(w.argmax[r].value))
                    << what << ", sequence " << i << " row " << r << ": argmax logit bits, fused " << g.argmax[r].value
                    << " vs separate norm " << w.argmax[r].value;
            }
            ASSERT_EQ(g.hidden.size(), w.hidden.size()) << what << ", sequence " << i << ": hidden rows";
            const auto d = std::mismatch(g.hidden.begin(), g.hidden.end(), w.hidden.begin(),
                                         [](float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); });
            EXPECT_TRUE(d.first == g.hidden.end())
                << what << ", sequence " << i << ": hidden differs from the separate norm at float "
                << (d.first - g.hidden.begin()) << ": " << (d.first != g.hidden.end() ? *d.first : 0.0f) << " vs "
                << (d.second != w.hidden.end() ? *d.second : 0.0f);
        }
    };
    std::size_t files = 0;
    for (const char* file : {"tiny-q8_0.gguf", "tiny-q6_k.gguf", "tiny-iq4_xs.gguf"}) {
        SCOPED_TRACE(file);
        const auto path = halo::test::tiny_dir() / file;
        if (!std::filesystem::exists(path)) {
            ADD_FAILURE() << "tiny model missing: " << path << " (the golden dir is present)";
            continue;
        }
        const auto nm = halo::model::NormalizedModel::load(path);
        const VkModel plain(ctx, nm, options(false), tree);
        const VkModel fused(ctx, nm, options(true), tree);
        ASSERT_TRUE(fused.model->has_mtp()) << file << " has no MTP head";
        const std::size_t n_layers = nm.layers().size() + 1;
        ASSERT_EQ(fused.model->mixer_norm_fused_layers(), n_layers) << file << ": every mixer should take the fused norm";
        ASSERT_EQ(fused.model->norm_fused_layers(), n_layers) << file << ": every FFN should take the fused norm";
        ++files;
        auto pa = plain.seq(), pb = plain.seq(), fa = fused.seq(), fb = fused.seq();
        ASSERT_TRUE(pa->mtp_kv && fa->mtp_kv) << "the sequences need an MTP KV";
        const Toks p0 = golden->i32("p0.tokens"), p1 = golden->i32("p1.tokens");
        // Prompt steps: the separate norms.
        for (const auto& [q, r, toks] : {std::tuple{pa.get(), fa.get(), &p0}, std::tuple{pb.get(), fb.get(), &p1}}) {
            const std::array<std::size_t, 1> last{toks->size() - 1};
            hm::StepResult op, of;
            plain.model->forward(std::vector{step(*q, *toks, last, true)}, op);
            const Profile p = op_timings_profile("prefill_" + std::to_string(toks->size()),
                                                 [&] { fused.model->forward(std::vector{step(*r, *toks, last, true)}, of); });
            EXPECT_EQ(count(p, "_normed", true), 0u) << "a prompt step (SeqStep::prefill) must keep the separate norms; " << p.shown;
            ASSERT_NO_FATAL_FAILURE(same(of, op, "prompt step of " + std::to_string(toks->size()) + " rows"));
        }
        // A batch of two sequences, 3 + 2 rows, every row a logit row (a verify-shaped forward).
        const Toks ta{5, 9, 14}, tb{21, 2};
        const std::array<std::size_t, 3> ra{0, 1, 2};
        const std::array<std::size_t, 2> rb{0, 1};
        hm::StepResult op, of;
        plain.model->forward(std::vector{step(*pa, ta, ra, false), step(*pb, tb, rb, false)}, op);
        const Profile pt = op_timings_profile("batch", [&] {
            fused.model->forward(std::vector{step(*fa, ta, ra, false), step(*fb, tb, rb, false)}, of);
        });
        EXPECT_GT(count(pt, "_normed", true), 0u) << "a 5-row trunk forward (not a prompt step) ran no fused-norm gemv; " << pt.shown;
        EXPECT_EQ(count(pt, "add_rms_norm", false), 1u)
            << "a 5-row trunk forward should run only the output norm's add_rms_norm (every layer's post and next norm fused); "
            << pt.shown;
        ASSERT_NO_FATAL_FAILURE(same(of, op, "5-row batch"));
        // A 3-row MTP forward over sequence a's batch rows.
        const auto mtp = [&](SequenceState& q, const hm::StepResult& tr) {
            hm::MtpStep m;
            m.tokens = ta;
            m.hidden = tr.seqs.at(0).hidden;
            m.kv = &*q.mtp_kv;
            m.first_position = static_cast<std::int32_t>(q.mtp_kv->length()) + 1;
            m.logit_rows = ra;
            m.want_hidden = true;
            return m;
        };
        hm::StepResult mp, mf;
        plain.model->mtp_forward(std::vector{mtp(*pa, op)}, mp);
        const Profile pm = op_timings_profile("mtp", [&] { fused.model->mtp_forward(std::vector{mtp(*fa, of)}, mf); });
        EXPECT_GT(count(pm, "_normed", true), 0u) << "a 3-row mtp_forward ran no fused-norm gemv; " << pm.shown;
        EXPECT_EQ(count(pm, "add_rms_norm", false), 1u)
            << "a 3-row mtp_forward should run only the head norm's add_rms_norm (the block's input and post norms fused); "
            << pm.shown;
        ASSERT_NO_FATAL_FAILURE(same(mf, mp, "3-row mtp_forward"));
        // A 1-row decode of sequence a batched with a 3-row prompt chunk of sequence b: prompt rows, so separate norms.
        const Toks tc{op.seqs.at(0).argmax.at(2).index}, td{7, 30, 11};
        const std::array<std::size_t, 1> rc{0}, rd{2};
        hm::StepResult xp, xf;
        plain.model->forward(std::vector{step(*pa, tc, rc, false), step(*pb, td, rd, true)}, xp);
        const Profile px = op_timings_profile("mixed", [&] {
            fused.model->forward(std::vector{step(*fa, tc, rc, false), step(*fb, td, rd, true)}, xf);
        });
        EXPECT_EQ(count(px, "_normed", true), 0u)
            << "a forward batching a 1-row decode with a 3-row prompt chunk must keep the separate norms; " << px.shown;
        ASSERT_NO_FATAL_FAILURE(same(xf, xp, "1-row decode + 3-row prompt chunk"));
    }
    EXPECT_EQ(files, 3u) << "not every tiny model was checked";
}

// HALO_COOPMAT through the speculator: the GEMM gate counts a forward's rows across all its sequences, so a
// batched decode / verify tick (here 3 sequences x (1 + 3 drafts) = 12 rows) used to run the trunk gemvs and
// the LM head as the fp16 GEMM, and each sequence's greedy tokens and state depended on its batch neighbours.
// Only prompt steps (SeqStep::prefill, which the speculator sets for prefill requests) may take it now.
// Pass condition, on a coopmat context and tiny-q6_k (Q6_K gemvs the GEMM covers):
//   - 3 sequences decoded speculatively (k = 3) in one batch emit the same tokens, and leave trunk KV, GDN
//     state, carried hidden and MTP KV bit for bit equal to each sequence decoded plainly alone;
//   - a 20-token prefill through the speculator still takes the GEMM: its trunk KV differs from the same
//     prefill on a context without cooperative matrices (so the gate did not just switch the GEMM off).
TEST(VulkanSpecCoopmat, BatchedSpeculativeTicksAreBitwisePlainDecodeAndPrefillStillTakesTheGemm) {
    halo::vulkan::ContextOptions o_on, o_off;
    o_on.coopmat = true;
    o_off.coopmat = false;
    HALO_VK_CONTEXT_OR_SKIP(on, o_on);
    if (!on->coopmat_enabled()) GTEST_SKIP() << "device '" << on->info().name << "' lacks cooperative matrices";
    const auto path = halo::test::tiny_dir() / "tiny-q6_k.gguf";
    if (!std::filesystem::exists(path)) GTEST_SKIP() << "tiny model missing: " << path;
    const auto nm = halo::model::NormalizedModel::load(path);
    const VkModel batched(on, nm, /*reuse=*/false), alone(on, nm, /*reuse=*/false);
    ASSERT_TRUE(batched.model->has_mtp()) << "tiny-q6_k.gguf has no MTP head";
    constexpr std::size_t n_seq = 3, k = 3, n_tokens = 10, prompt_len = 20;
    std::vector<Toks> prompts(n_seq);
    for (std::size_t i = 0; i < n_seq; ++i) {
        std::uint32_t x = 977u * static_cast<std::uint32_t>(i + 1);
        for (std::size_t j = 0; j < prompt_len; ++j) {
            x = x * 1664525u + 1013904223u;
            prompts[i].push_back(static_cast<std::int32_t>((x >> 8) % batched.model->n_vocab()));
        }
    }

    auto sp = batched.spec(GateMode::Always, false, false);
    std::vector<std::unique_ptr<SequenceState>> seqs;
    std::vector<Toks> got(n_seq);
    std::vector<float> kv_after_prefill;
    for (std::size_t i = 0; i < n_seq; ++i) {
        seqs.push_back(batched.seq());
        StepRequest pre;
        pre.seq = seqs[i].get();
        pre.prefill = prompts[i];
        got[i] = step1(sp, pre).out.at(0).tokens;
        if (i == 0) kv_after_prefill = dump_kv(seqs[0]->kv);
    }
    std::size_t ticks = 0;
    while (true) {
        std::vector<StepRequest> reqs;
        std::vector<std::size_t> who;
        for (std::size_t i = 0; i < n_seq; ++i) {
            if (got[i].size() >= n_tokens) continue;
            StepRequest r;
            r.seq = seqs[i].get();
            r.token = got[i].back();
            r.max_draft = k;
            r.max_emit = n_tokens - got[i].size();
            reqs.push_back(r);
            who.push_back(i);
        }
        if (reqs.empty()) break;
        ASSERT_LT(ticks++, 4 * n_tokens) << "batched speculative decoding made no progress";
        Tick t;
        sp.step(reqs, t);
        for (std::size_t j = 0; j < who.size(); ++j) {
            ASSERT_FALSE(t.out.at(j).tokens.empty()) << "seq " << who[j] << " emitted no token in tick " << ticks;
            got[who[j]].insert(got[who[j]].end(), t.out[j].tokens.begin(), t.out[j].tokens.end());
        }
    }
    EXPECT_GT(sp.metrics().drafted, 0u) << "MTP drafting never ran, so no verify tick was batched";

    auto off = alone.spec(GateMode::Off, false, false);
    for (std::size_t i = 0; i < n_seq; ++i) {
        SCOPED_TRACE("seq " + std::to_string(i));
        auto s = alone.seq();
        const SpecRun plain = generate(off, *s, prompts[i], n_tokens, 0);
        EXPECT_EQ(got[i], plain.tokens) << "batched speculative greedy " << str(got[i]) << " != plain alone " << str(plain.tokens);
        expect_same_state(sp, *seqs[i], off, *s, "batched speculative vs plain alone (HALO_COOPMAT on)");
    }

    HALO_VK_CONTEXT_OR_SKIP(no_cm, o_off);
    const VkModel fp32(no_cm, nm, /*reuse=*/false);
    auto sp32 = fp32.spec(GateMode::Off, false, false);
    auto s32 = fp32.seq();
    prefill(sp32, *s32, prompts[0]);
    EXPECT_FALSE(dump_kv(s32->kv) == kv_after_prefill)
        << "the speculator's 20-token prefill on the coopmat context is bit for bit the fp32 matvec prefill: "
           "prefill requests no longer reach the GEMM (SeqStep::prefill not set?)";
}
