// Milestone 2: MTP speculative decoding on the tiny qwen35 model (D-005, D-012, FR-009).
//
// On this random tiny model the real MTP almost never agrees with the trunk (golden
// mtp_argmax vs trunk argmax: 0 of 149 rows for p0, 0 of 3 for p1), so real drafting only
// exercises rejection. Acceptance of every depth is driven by *oracle* drafts (forced_drafts
// = the true greedy continuation with one wrong token at a chosen depth).
//
// Equality is always bitwise: tokens, trunk KV rows, GDN recurrent + conv state, the
// carried hidden, and the MTP KV after flushing the catch-up queue of both sides.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "../bitwise.h"
#include "../models/tiny_golden.h"
#include "chain_verify_case.h"
#include "halo/backends/cpu/ops.h"
#include "halo/core/error.h"
#include "halo/speculative/speculative.h"

using halo::speculative::GateConfig;
using halo::speculative::GateMode;
using halo::speculative::ProfitGate;
using halo::speculative::SpecConfig;
using halo::speculative::Speculator;
using halo::speculative::StepRequest;
using halo::speculative::Tick;
using halo::state::SequenceState;
using halo::test::Golden;
using halo::test::TinyModel;

namespace {

using Toks = std::vector<std::int32_t>;

class Spec : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        golden_ = Golden::load();
        tiny_ = TinyModel::load("tiny-f32.gguf", 1024);
    }
    static void TearDownTestSuite() { tiny_.reset(); }
    void SetUp() override {
        if (!golden_) GTEST_SKIP() << "golden data missing under " << halo::test::tiny_dir();
        if (!tiny_) GTEST_SKIP() << "tiny-f32.gguf missing under " << halo::test::tiny_dir();
    }

    static const halo::models::Qwen35& model() { return *tiny_->model; }
    static std::unique_ptr<SequenceState> seq(std::size_t slots = 4, halo::kv_cache::KvPool* trunk = nullptr) {
        return std::make_unique<SequenceState>(trunk ? *trunk : *tiny_->kv_pool, tiny_->mtp_pool.get(), model().gdn_shape(), slots);
    }
    static Speculator spec(GateMode mode = GateMode::Always, std::size_t max_draft = 3) {
        SpecConfig c;
        c.max_draft = max_draft;
        c.gate.mode = mode;
        return Speculator(model(), c);
    }
    /// Tree verification on (SpecConfig::tree); the sequence needs max_draft + 2 GDN slots for the leaf.
    static Speculator spec_tree(std::size_t max_draft) {
        SpecConfig c;
        c.max_draft = max_draft;
        c.gate.mode = GateMode::Always;
        c.tree = true;
        return Speculator(model(), c);
    }
    /// The suite's golden data; SetUp() skips every test when it is missing, so this only throws
    /// if a helper runs outside a test body.
    static const Golden& golden() {
        if (!golden_) throw std::logic_error("golden data not loaded (Spec::SetUpTestSuite)");
        return *golden_;
    }
    static Toks prompt(const char* p) { return golden().i32(std::string(p) + ".tokens"); }

    static inline std::optional<Golden> golden_;
    static inline std::unique_ptr<TinyModel> tiny_;
};

/// One-request tick.
Tick step1(Speculator& sp, const StepRequest& r) {
    Tick t;
    sp.step(std::span(&r, 1), t);
    return t;
}

Toks prefill(Speculator& sp, SequenceState& s, std::span<const std::int32_t> p) {
    StepRequest r;
    r.seq = &s;
    r.prefill = p;
    return step1(sp, r).out[0].tokens;
}

/// Greedy generation of n tokens (the first from the prefill), k drafts per step.
Toks generate(Speculator& sp, SequenceState& s, std::span<const std::int32_t> p, std::size_t n, std::size_t k) {
    Toks out = prefill(sp, s, p);
    while (out.size() < n) {
        StepRequest r;
        r.seq = &s;
        r.token = out.back();
        r.max_draft = k;
        r.max_emit = n - out.size();
        const Tick t = step1(sp, r);
        EXPECT_FALSE(t.out[0].tokens.empty());
        out.insert(out.end(), t.out[0].tokens.begin(), t.out[0].tokens.end());
    }
    return out;
}

/// Plain decode of `toks` one at a time (reference history), returns the argmaxes.
Toks feed_plain(Speculator& sp, SequenceState& s, std::span<const std::int32_t> toks) {
    Toks out;
    for (const std::int32_t t : toks) {
        StepRequest r;
        r.seq = &s;
        r.token = t;
        out.push_back(step1(sp, r).out[0].tokens.at(0));
    }
    return out;
}

std::vector<float> dump_kv(const halo::kv_cache::SequenceKv& kv) {
    std::vector<float> out;
    const auto& l = kv.pool().layout();
    std::vector<const float*> t;
    for (std::size_t layer = 0; layer < l.n_layers; ++layer) {
        for (const bool k : {true, false}) {
            const auto v = k ? kv.keys(layer, kv.length(), t) : kv.values(layer, kv.length(), t);
            for (std::size_t r = 0; r < kv.length(); ++r) out.insert(out.end(), v.row_ptr(r), v.row_ptr(r) + l.kv_dim);
        }
    }
    return out;
}

/// The sequence's MTP KV rows. Throws (the test fails with this message) instead of dereferencing an
/// empty optional when the sequence has none (no MTP pool, or MTP dropped after a failed flush).
halo::kv_cache::SequenceKv& mtp_kv_of(SequenceState& s) {
    if (!s.mtp_kv) throw std::logic_error("sequence has no MTP KV (no MTP pool, or MTP was dropped)");
    return *s.mtp_kv;
}

/// Bitwise equality of two sequences' complete state (flushes both MTP queues first). Bit patterns, not
/// float ==, so a NaN row (a poisoned sequence's MTP KV) equals itself and a failure names the first float.
void expect_same_state(Speculator& sp, SequenceState& a, SequenceState& b) {
    SequenceState* both[] = {&a, &b};
    sp.flush_mtp(both);
    EXPECT_EQ(a.length(), b.length());
    EXPECT_TRUE(halo::test::bitwise(dump_kv(a.kv), dump_kv(b.kv), "trunk KV rows"));
    EXPECT_TRUE(halo::test::bitwise(a.gdn.snapshot().data, b.gdn.snapshot().data, "GDN recurrent/conv state"));
    EXPECT_TRUE(halo::test::bitwise(a.last_hidden, b.last_hidden, "carried trunk hidden (pending_h)"));
    ASSERT_TRUE(a.mtp_kv && b.mtp_kv) << "both sequences must keep their MTP KV";
    EXPECT_EQ(mtp_kv_of(a).length(), mtp_kv_of(b).length());
    EXPECT_EQ(mtp_kv_of(a).length() + 1, a.length()) << "MTP KV must hold positions 1..L-1 after a flush";
    EXPECT_TRUE(halo::test::bitwise(dump_kv(mtp_kv_of(a)), dump_kv(mtp_kv_of(b)), "MTP KV rows"));
}

/// Oracle drafts: the true continuation g[m+1 .. m+k] with a wrong token at depth `wrong`
/// (wrong == k: all correct).
Toks oracle(const Toks& g, std::size_t m, std::size_t k, std::size_t wrong, std::size_t n_vocab) {
    Toks d(g.begin() + static_cast<std::ptrdiff_t>(m + 1), g.begin() + static_cast<std::ptrdiff_t>(m + 1 + k));
    if (wrong < k) d[wrong] = static_cast<std::int32_t>((static_cast<std::size_t>(d[wrong]) + 1) % n_vocab);
    return d;
}

/// The D-005 draft chain as direct mtp_forward calls, one depth at a time: depth 1 embeds the
/// pending token x with the carried trunk hidden h_{L-1} at position L; depth i >= 2 embeds
/// draft i-1 with the MTP's own post-shared_head_norm hidden of depth i-1 at position L+i-1.
/// The MTP KV must already hold the catch-up rows (positions < L). Shared by the Speculator
/// equivalence test and the llama.cpp cross-check, so both check the same convention.
Toks direct_chain(const halo::models::Qwen35& m, halo::kv_cache::SequenceKv& mtp_kv, std::int32_t x,
                  std::vector<float> h, std::size_t L, std::size_t k) {
    Toks out;
    std::int32_t tok = x;
    for (std::size_t i = 0; i < k; ++i) {
        halo::models::MtpStep s;
        s.tokens = std::span(&tok, 1);
        s.hidden = h;
        s.kv = &mtp_kv;
        s.first_position = static_cast<std::int32_t>(L + i);
        const std::size_t row0 = 0;
        s.logit_rows = std::span(&row0, 1);
        s.want_hidden = true;
        halo::models::StepResult r;
        m.mtp_forward(std::span(&s, 1), r);
        out.push_back(r.seqs[0].argmax.at(0).index);
        tok = out.back();
        h = std::move(r.seqs[0].hidden);
    }
    return out;
}

}  // namespace

// ---- the key invariant: greedy MTP ON == MTP OFF ----------------------------------------

// One instance per prompt keeps each ctest well under the default timeout under ASan
// (the three prompts in one test took ~610 s there).
class SpecPrompt : public Spec, public ::testing::WithParamInterface<const char*> {};

TEST_P(SpecPrompt, GreedyWithRealMtpDraftsEqualsPlainGreedyAndGolden) {
    constexpr std::size_t kN = 16;
    {
        const char* p = GetParam();
        SCOPED_TRACE(p);
        const Toks pr = prompt(p);
        auto off = spec(GateMode::Off);
        auto so = seq();
        const Toks plain = generate(off, *so, pr, kN, 3);
        EXPECT_EQ(off.metrics().spec_steps, 0u);
        const Toks gold = golden().i32(std::string(p) + ".decode_tokens");
        EXPECT_TRUE(std::equal(gold.begin(), gold.begin() + static_cast<std::ptrdiff_t>(std::min(gold.size(), kN)), plain.begin()))
            << "plain greedy must reproduce the transformers greedy decode";
        for (std::size_t k = 1; k <= 3; ++k) {
            SCOPED_TRACE(k);
            auto on = spec(GateMode::Always);
            auto s = seq();
            EXPECT_EQ(generate(on, *s, pr, kN, k), plain);
            const auto& mt = on.metrics();
            if (pr.size() > 0) EXPECT_GT(mt.spec_steps, 0u) << "MTP drafting never ran";
            std::printf("[%s k=%zu] spec steps %llu, drafted %llu, accepted %llu\n", p, k,
                        static_cast<unsigned long long>(mt.spec_steps), static_cast<unsigned long long>(mt.drafted),
                        static_cast<unsigned long long>(mt.accepted));
            expect_same_state(on, *s, *so);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Prompts, SpecPrompt, ::testing::Values("p0", "p1", "p2"));

TEST_F(Spec, OracleDraftsAcceptEveryDepthAndStayIdenticalToPlain) {
    constexpr std::size_t kK = 3, kN = 24;
    const Toks pr = prompt("p1");
    auto off = spec(GateMode::Off);
    auto ref = seq();
    const Toks g = generate(off, *ref, pr, kN + kK + 1, 0);
    auto sp = spec(GateMode::Always);
    auto s = seq();
    Toks out = prefill(sp, *s, pr);
    std::vector<std::size_t> seen(kK + 1, 0);
    for (std::size_t step = 0; out.size() < kN; ++step) {
        const std::size_t wrong = step % (kK + 1);
        const Toks d = oracle(g, out.size() - 1, kK, wrong, model().n_vocab());
        StepRequest r;
        r.seq = s.get();
        r.token = out.back();
        r.forced_drafts = d;
        const Tick t = step1(sp, r);
        EXPECT_EQ(t.out[0].accepted, wrong) << "step " << step;
        EXPECT_EQ(t.out[0].tokens.size(), wrong + 1);
        ++seen[t.out[0].accepted];
        out.insert(out.end(), t.out[0].tokens.begin(), t.out[0].tokens.end());
    }
    EXPECT_TRUE(std::equal(out.begin(), out.end(), g.begin())) << "emitted tokens must be the plain greedy sequence";
    for (std::size_t a = 0; a <= kK; ++a) EXPECT_GT(seen[a], 0u) << "acceptance " << a << " never exercised";
    // Reference state: plain decode of exactly the tokens the spec path fed.
    auto plain = seq();
    auto off2 = spec(GateMode::Off);
    (void)prefill(off2, *plain, pr);
    (void)feed_plain(off2, *plain, std::span(out).first(out.size() - 1));
    expect_same_state(sp, *s, *plain);
}

// ---- tree verification (SpecConfig::tree, opt-in HALO_MTP_TREE) ---------------------------

// Greedy generation with trees on (real MTP drafts + runner-up leaves) equals plain greedy decoding, token for
// token and state for state. The ring needs k + 2 slots for the leaf (k + 1 without a tree).
TEST_F(Spec, TreeGreedyEqualsPlainGreedy) {
    constexpr std::size_t kN = 16;
    const Toks pr = prompt("p1");
    auto off = spec(GateMode::Off);
    auto so = seq();
    const Toks plain = generate(off, *so, pr, kN, 0);
    for (std::size_t k = 1; k <= 3; ++k) {
        SCOPED_TRACE(k);
        auto on = spec_tree(k);
        auto s = seq(k + 2);
        EXPECT_EQ(generate(on, *s, pr, kN, k), plain);
        EXPECT_GT(on.metrics().tree_steps, 0u) << "no step verified a tree";
        expect_same_state(on, *s, *so);
    }
    // Too small a ring: silently a plain chain (no tree step), still identical.
    auto on = spec_tree(2);
    auto s = seq(3);  // max_slots 3 = k + 1: no room for the leaf state
    EXPECT_EQ(generate(on, *s, pr, kN, 2), plain);
    EXPECT_EQ(on.metrics().tree_steps, 0u);
}

// The runner-up branch: force d1 wrong and d1' == the trunk's true next token. verify must accept the leaf, emit
// [t0, argmax(leaf row)], and commit must leave the sequence bit-identical to plain decoding [x, d1'] (KV row moved
// from L+k+1 to L+1, GDN state = the leaf's ring slot, hidden of the leaf row). Committing only x (cancellation,
// n_keep = 1) is decode-1.
TEST_F(Spec, TreeRunnerUpBranchIsKeptAndEqualsPlainDecode) {
    constexpr std::size_t kK = 2;
    const Toks pr = prompt("p0");  // 150 tokens: history crosses KV blocks
    auto off = spec(GateMode::Off);
    auto gs = seq();
    const Toks g = generate(off, *gs, pr, 12, 0);
    const std::size_t m = 3;  // pending token g[m], history = prompt + g[0..m)
    for (const std::size_t keep : {std::size_t{2}, std::size_t{1}}) {
        SCOPED_TRACE(keep);
        auto sp = spec_tree(kK);
        auto s = seq(kK + 2);
        (void)prefill(sp, *s, pr);
        (void)feed_plain(sp, *s, std::span(g).first(m));
        StepRequest q;
        q.seq = s.get();
        q.token = g[m];
        q.max_draft = kK;
        const std::span<const StepRequest> reqs(&q, 1);
        Tick t;
        sp.draft(reqs, t);
        ASSERT_TRUE(t.seqs[0].tree) << "the tree was not armed";
        ASSERT_EQ(t.out[0].drafts.size(), kK);
        const std::int32_t truth = g[m + 1];
        t.out[0].drafts[0] = static_cast<std::int32_t>((static_cast<std::size_t>(truth) + 1) % model().n_vocab());  // d1 wrong
        t.seqs[0].alt = truth;                                                                                    // d1' right
        sp.verify(reqs, t);
        ASSERT_TRUE(t.seqs[0].alt_win);
        EXPECT_EQ(t.out[0].accepted, 1u);
        EXPECT_EQ(t.out[0].n_keep, 2u);
        EXPECT_EQ(t.out[0].tokens, (Toks{g[m + 1], g[m + 2]}));
        const std::array<std::size_t, 1> nk = {keep};
        sp.commit(reqs, t, keep == 2 ? std::span<const std::size_t>() : std::span<const std::size_t>(nk));
        EXPECT_EQ(s->length(), pr.size() + m + keep);
        EXPECT_EQ(sp.metrics().tree_leaf_kept, keep == 2 ? 1u : 0u);
        auto ref = seq();
        auto off2 = spec(GateMode::Off);
        (void)prefill(off2, *ref, pr);
        (void)feed_plain(off2, *ref, std::span(g).first(m + keep));  // x, and d1' == g[m+1] when kept
        expect_same_state(sp, *s, *ref);
        // The next tick continues correctly from the committed state.
        StepRequest q2;
        q2.seq = s.get();
        q2.token = keep == 2 ? g[m + 2] : g[m + 1];
        q2.max_draft = kK;
        const Tick t2 = step1(sp, q2);
        EXPECT_EQ(t2.out[0].tokens.at(0), keep == 2 ? g[m + 3] : g[m + 2]);
    }
}

// The alternative is never kept when it would be wrong: d1 right (chain wins), or both wrong (plain 1 token).
TEST_F(Spec, TreeChainWinsOrBothWrongEqualsPlainDecode) {
    constexpr std::size_t kK = 2;
    const Toks pr = prompt("p1");
    auto off = spec(GateMode::Off);
    auto gs = seq();
    const Toks g = generate(off, *gs, pr, 16, 0);
    const std::size_t m = 4;
    for (const bool chain_right : {true, false}) {
        SCOPED_TRACE(chain_right);
        auto sp = spec_tree(kK);
        auto s = seq(kK + 2);
        (void)prefill(sp, *s, pr);
        (void)feed_plain(sp, *s, std::span(g).first(m));
        StepRequest q;
        q.seq = s.get();
        q.token = g[m];
        q.max_draft = kK;
        const std::span<const StepRequest> reqs(&q, 1);
        Tick t;
        sp.draft(reqs, t);
        ASSERT_TRUE(t.seqs[0].tree);
        const std::size_t V = model().n_vocab();
        const Toks d = oracle(g, m, kK, chain_right ? kK : 0, V);  // all correct / d1 wrong
        t.out[0].drafts = d;
        t.seqs[0].alt = static_cast<std::int32_t>((static_cast<std::size_t>(g[m + 1]) + 2) % V);  // wrong runner-up, distinct from the forged d1
        sp.verify(reqs, t);
        EXPECT_FALSE(t.seqs[0].alt_win);
        sp.commit(reqs, t);
        const std::size_t kept = chain_right ? kK + 1 : 1;
        EXPECT_EQ(t.out[0].tokens.size(), kept);
        auto ref = seq();
        auto off2 = spec(GateMode::Off);
        (void)prefill(off2, *ref, pr);
        (void)feed_plain(off2, *ref, std::span(g).first(m + kept));
        expect_same_state(sp, *s, *ref);
    }
}

// ---- D-012: verify + rollback to r == decode r ------------------------------------------

TEST_F(Spec, VerifyThenRollbackToRIsDecodeR) {
    constexpr std::size_t kK = 3;
    const Toks pr = prompt("p0");  // 150 tokens: history crosses KV blocks and GDN chunks
    auto off = spec(GateMode::Off);
    auto gs = seq();
    const Toks g = generate(off, *gs, pr, 12, 0);
    const std::size_t m = 3;  // pending token g[m], history = prompt + g[0..m)
    for (std::size_t r = 1; r <= kK + 1; ++r) {
        SCOPED_TRACE(r);
        auto sp = spec(GateMode::Always);
        auto s = seq();
        (void)prefill(sp, *s, pr);
        (void)feed_plain(sp, *s, std::span(g).first(m));
        const Toks d = oracle(g, m, kK, kK, model().n_vocab());  // all correct
        StepRequest q;
        q.seq = s.get();
        q.token = g[m];
        q.forced_drafts = d;
        Tick t;
        sp.draft(std::span(&q, 1), t);
        sp.verify(std::span(&q, 1), t);
        ASSERT_EQ(t.out[0].accepted, kK);
        ASSERT_EQ(t.out[0].n_keep, kK + 1);
        const std::size_t bad[] = {kK + 2};
        EXPECT_THROW(sp.commit(std::span(&q, 1), t, bad), halo::Error) << "cannot keep more than was accepted";
        const std::size_t zero[] = {0};
        EXPECT_THROW(sp.commit(std::span(&q, 1), t, zero), halo::Error);
        const std::size_t keep[] = {r};
        sp.commit(std::span(&q, 1), t, keep);
        EXPECT_EQ(t.out[0].tokens, Toks(g.begin() + static_cast<std::ptrdiff_t>(m + 1), g.begin() + static_cast<std::ptrdiff_t>(m + 1 + r)));
        auto ref = seq();
        (void)prefill(off, *ref, pr);
        (void)feed_plain(off, *ref, std::span(g).first(m + r));
        expect_same_state(sp, *s, *ref);
        // Both continue identically.
        StepRequest c1;
        c1.seq = s.get();
        c1.token = g[m + r];
        c1.max_draft = 2;
        StepRequest c2 = c1;
        c2.seq = ref.get();
        EXPECT_EQ(step1(sp, c1).out[0].tokens.at(0), g[m + r + 1]);
        EXPECT_EQ(step1(off, c2).out[0].tokens.at(0), g[m + r + 1]);
    }
}

TEST_F(Spec, MaxEmitAndStopTokensCapAcceptanceConsistently) {
    constexpr std::size_t kK = 3;
    const Toks pr = prompt("p1");
    auto off = spec(GateMode::Off);
    auto gs = seq();
    const Toks g = generate(off, *gs, pr, 10, 0);
    for (const bool use_stop : {false, true}) {
        SCOPED_TRACE(use_stop);
        auto sp = spec(GateMode::Always);
        auto s = seq();
        (void)prefill(sp, *s, pr);
        const Toks d = oracle(g, 0, kK, kK, model().n_vocab());
        StepRequest q;
        q.seq = s.get();
        q.token = g[0];
        q.forced_drafts = d;
        const std::int32_t stop[] = {g[2]};
        if (use_stop) q.stop_tokens = stop; else q.max_emit = 2;
        const Tick t = step1(sp, q);
        EXPECT_EQ(t.out[0].accepted, kK) << "acceptance is measured before the caps";
        EXPECT_EQ(t.out[0].tokens, (Toks{g[1], g[2]}));
        auto ref = seq();
        (void)prefill(off, *ref, pr);
        (void)feed_plain(off, *ref, std::span(g).first(2));
        expect_same_state(sp, *s, *ref);
    }
}

// ---- RR-006: cancellation / failure at every phase ----------------------------------------

TEST_F(Spec, AbortAfterRealDraftRestoresTheExactPreTickState) {
    const Toks pr = prompt("p0");
    auto sp = spec(GateMode::Always);
    auto s = seq(), twin = seq();
    const Toks first = prefill(sp, *s, pr);
    (void)prefill(sp, *twin, pr);
    StepRequest q;
    q.seq = s.get();
    q.token = first[0];
    q.max_draft = 3;
    Tick t;
    const std::size_t queued = s->mtp_queue_size();
    sp.draft(std::span(&q, 1), t);
    ASSERT_EQ(t.out[0].drafts.size(), 3u) << "real MTP chain of depth 3";
    EXPECT_EQ(mtp_kv_of(*s).length(), pr.size() + 2) << "catch-up + x row + 2 chain rows";
    sp.abort_draft(std::span(&q, 1), t);
    EXPECT_EQ(s->mtp_queue_size(), queued) << "the catch-up queue is only consumed at commit";
    EXPECT_THROW(sp.verify(std::span(&q, 1), t), halo::Error) << "verify after abort";
    // Untouched twin: equal (flush both, then compare everything).
    expect_same_state(sp, *s, *twin);
    // And the aborted sequence still decodes like its twin.
    StepRequest a = q, b = q;
    b.seq = twin.get();
    EXPECT_EQ(step1(sp, a).out[0].tokens, step1(sp, b).out[0].tokens);
}

TEST_F(Spec, CancelRightAfterVerifyIsCommitOneAndContinuesLikePlain) {
    const Toks pr = prompt("p2");
    auto off = spec(GateMode::Off);
    auto gs = seq();
    const Toks g = generate(off, *gs, pr, 8, 0);
    auto sp = spec(GateMode::Always);
    auto s = seq();
    (void)prefill(sp, *s, pr);
    (void)feed_plain(sp, *s, std::span(g).first(2));
    StepRequest q;
    q.seq = s.get();
    q.token = g[2];
    q.max_draft = 2;
    Tick t;
    sp.draft(std::span(&q, 1), t);
    sp.verify(std::span(&q, 1), t);
    const std::size_t one[] = {1};
    sp.commit(std::span(&q, 1), t, one);  // the client cancelled before any token was shown
    EXPECT_EQ(t.out[0].tokens, Toks{g[3]});
    auto ref = seq();
    (void)prefill(off, *ref, pr);
    (void)feed_plain(off, *ref, std::span(g).first(3));
    expect_same_state(sp, *s, *ref);
    // Resume after cancellation: the continuation is still the plain greedy one.
    Toks cont{g[3]};
    while (cont.size() < 5) {
        StepRequest r;
        r.seq = s.get();
        r.token = cont.back();
        r.max_draft = 2;
        const Tick tt = step1(sp, r);
        cont.insert(cont.end(), tt.out[0].tokens.begin(), tt.out[0].tokens.end());
    }
    EXPECT_TRUE(std::equal(cont.begin(), cont.begin() + 5, g.begin() + 3));
}

TEST_F(Spec, KvExhaustionDuringVerifyLeavesEverySequenceAtItsPreTickState) {
    const Toks pr = prompt("p0");  // 150 rows; 10 blocks of 16 = 160 rows
    halo::kv_cache::KvPool small(model().kv_layout(), 10);
    auto sp = spec(GateMode::Always);
    auto off = spec(GateMode::Off);
    auto s = seq(4, &small);
    auto gs = seq();
    const Toks g = generate(off, *gs, pr, 16, 0);
    (void)prefill(sp, *s, pr);
    (void)feed_plain(sp, *s, std::span(g).first(8));  // length 158
    auto twin = seq();
    (void)prefill(off, *twin, pr);
    (void)feed_plain(off, *twin, std::span(g).first(8));
    const Toks d = oracle(g, 8, 3, 3, model().n_vocab());  // 4 rows -> 162 > 160
    StepRequest q;
    q.seq = s.get();
    q.token = g[8];
    q.forced_drafts = d;
    Tick t;
    try {
        sp.step(std::span(&q, 1), t);
        ADD_FAILURE() << "expected MEMORY_ERROR";
    } catch (const halo::Error& e) {
        EXPECT_EQ(e.code(), halo::ErrorCode::Memory) << e.what();
    }
    expect_same_state(sp, *s, *twin);
    // A plain step still fits (159 <= 160) and is correct.
    StepRequest p;
    p.seq = s.get();
    p.token = g[8];
    EXPECT_EQ(step1(sp, p).out[0].tokens, Toks{g[9]});
}

// ---- the draft chain (D-005 amendment) ---------------------------------------------------

// The Speculator's chain == direct_chain(), bit for bit; DraftChainMatchesLlamaCpp checks
// direct_chain() itself against llama.cpp.
TEST_F(Spec, DraftChainEqualsDirectMtpCallsFedTheirOwnHidden) {
    const Toks pr = prompt("p0");
    auto sp = spec(GateMode::Always);
    auto s = seq(), twin = seq();
    const Toks first = prefill(sp, *s, pr);
    (void)prefill(sp, *twin, pr);
    StepRequest q;
    q.seq = s.get();
    q.token = first[0];
    q.max_draft = 3;
    Tick t;
    sp.draft(std::span(&q, 1), t);
    // Direct: flush the twin's queue, then (x, h_{L-1}) at L, then (d_i, mtp_hidden_i).
    SequenceState* tw[] = {twin.get()};
    sp.flush_mtp(tw);
    const std::size_t L = twin->length();
    ASSERT_EQ(mtp_kv_of(*twin).length(), L - 1);
    const Toks direct = direct_chain(model(), mtp_kv_of(*twin), first[0], twin->last_hidden, L, 3);
    EXPECT_EQ(t.out[0].drafts, direct);
    EXPECT_EQ(dump_kv(mtp_kv_of(*s)), dump_kv(mtp_kv_of(*twin))) << "chain rows written at the same MTP positions";
    sp.abort_draft(std::span(&q, 1), t);
}

// next.md step 4: Qwen35::mtp_draft_chain_verify records the draft chain and the trunk verify into one
// stream, the verify's draft rows embedding the chain's device ids. It must equal mtp_draft_chain followed
// by forward() with the drafts as host tokens, bit for bit: drafts, verify targets, hidden rows, costs, and
// the trunk KV, GDN state and MTP KV it leaves. Three sequences cover k = 3, k = 1 and an unlinked
// plain row (host rows on both sides of the device-sourced ones).
TEST_F(Spec, DraftChainVerifyInOneStreamEqualsChainThenForward) {
    auto sp = spec(GateMode::Always);
    const Toks p0 = prompt("p0"), p1 = prompt("p1");
    struct Side {
        std::vector<std::unique_ptr<SequenceState>> s;
        std::vector<halo::test::ChainVerifySeq> in;
    };
    const auto make = [&] {
        Side side;
        const std::array<std::pair<const Toks*, std::size_t>, 3> plan{{{&p0, 3}, {&p1, 1}, {&p0, 0}}};
        for (const auto& [p, k] : plan) {
            side.s.push_back(seq());
            const Toks first = prefill(sp, *side.s.back(), *p);
            SequenceState* one[] = {side.s.back().get()};
            sp.flush_mtp(one);
            side.in.push_back({side.s.back().get(), first.at(0), k});
        }
        return side;
    };
    Side fused = make(), ref = make();
    const auto tf = halo::test::run_chain_verify_tick(model(), fused.in, /*fused=*/true);
    const auto tr = halo::test::run_chain_verify_tick(model(), ref.in, /*fused=*/false);
    halo::test::expect_same_tick(tf, tr, "cpu");
    for (std::size_t i = 0; i < fused.in.size(); ++i) {
        halo::test::expect_same_seq_state(*fused.s[i], *ref.s[i], dump_kv,
                                          "cpu sequence " + std::to_string(i) + " k=" + std::to_string(fused.in[i].k));
    }
}

// next.md step 4 slice 3e: under Qwen35Options::replay_form the fused tick records the chain half in the replay forms
// too (each depth's MTP KV length in its own word, one RoPE range for every depth; the verify half already was). The
// same three-sequence tick (k = 3, k = 1, and a k = 0 row that only joins the verify) must equal the plain model's fused
// tick bit for bit: drafts, verify targets, hidden rows, costs, trunk KV, GDN state and MTP KV.
TEST_F(Spec, ReplayFormDraftChainVerifyEqualsThePlainModel) {
    halo::models::Qwen35Options opts;
    opts.replay_form = true;
    const halo::models::Qwen35 rf(*tiny_->nm, tiny_->pool.get(), opts);
    ASSERT_TRUE(rf.replay_form()) << "Qwen35Options::replay_form = true was not applied";
    halo::kv_cache::KvPool rkv(rf.kv_layout(), 1024), rmtp(rf.mtp_kv_layout(), 1024);
    SpecConfig c;
    c.max_draft = 3;
    c.gate.mode = GateMode::Always;
    Speculator sr(rf, c);
    auto sp = spec(GateMode::Always);
    const Toks p0 = prompt("p0"), p1 = prompt("p1");
    struct Side {
        std::vector<std::unique_ptr<SequenceState>> s;
        std::vector<halo::test::ChainVerifySeq> in;
    };
    const auto make = [&](Speculator& spec_of, const halo::models::Qwen35& m, halo::kv_cache::KvPool& kv,
                          halo::kv_cache::KvPool* mtp) {
        Side side;
        const std::array<std::pair<const Toks*, std::size_t>, 3> plan{{{&p0, 3}, {&p1, 1}, {&p0, 0}}};
        for (const auto& [p, k] : plan) {
            side.s.push_back(std::make_unique<SequenceState>(kv, mtp, m.gdn_shape(), 4));
            const Toks first = prefill(spec_of, *side.s.back(), *p);
            SequenceState* one[] = {side.s.back().get()};
            spec_of.flush_mtp(one);
            side.in.push_back({side.s.back().get(), first.at(0), k});
        }
        return side;
    };
    Side rep = make(sr, rf, rkv, &rmtp), pl = make(sp, model(), *tiny_->kv_pool, tiny_->mtp_pool.get());
    const auto tf = halo::test::run_chain_verify_tick(rf, rep.in, /*fused=*/true);
    const auto tp = halo::test::run_chain_verify_tick(model(), pl.in, /*fused=*/true);
    halo::test::expect_same_tick(tf, tp, "replay form vs plain model");
    for (std::size_t i = 0; i < rep.in.size(); ++i) {
        halo::test::expect_same_seq_state(*rep.s[i], *pl.s[i], dump_kv,
                                          "replay-form sequence " + std::to_string(i) + " k=" + std::to_string(rep.in[i].k));
    }
}

// next.md step 4 slices 3e-ii / 3g-iii on the CPU (streams never replay there): a one-sequence fused tick and a
// two-sequence one under Qwen35Options::replay_decode record into the kept chain recordings and equal the plain model's
// fused tick bit for bit (drafts, verify rows, hidden, costs, trunk KV, GDN state, MTP KV); a batch with a sequence
// that drafts nothing (an unlinked verify step, more verify than chain steps) is not a kept shape and takes the plain
// path; drop_mtp_replays() frees the recording.
TEST_F(Spec, ReplayDecodeKeepsTheFusedTickOfOneOrSeveralSequencesAndMatchesThePlainModel) {
    halo::models::Qwen35Options opts;
    opts.replay_form = true;
    opts.replay_decode = true;
    const halo::models::Qwen35 rf(*tiny_->nm, tiny_->pool.get(), opts);
    halo::kv_cache::KvPool rkv(rf.kv_layout(), 1024), rmtp(rf.mtp_kv_layout(), 1024);
    SpecConfig c;
    c.max_draft = 3;
    c.gate.mode = GateMode::Always;
    Speculator sr(rf, c);
    auto sp = spec(GateMode::Always);
    struct Side {
        std::vector<std::unique_ptr<SequenceState>> s;
        std::vector<halo::test::ChainVerifySeq> in;
    };
    const auto make = [&](Speculator& spec_of, const halo::models::Qwen35& m, halo::kv_cache::KvPool& kv,
                          halo::kv_cache::KvPool* mtp, std::span<const std::pair<const char*, std::size_t>> plan) {
        Side side;
        for (const auto& [p, k] : plan) {
            side.s.push_back(std::make_unique<SequenceState>(kv, mtp, m.gdn_shape(), 4));
            const Toks first = prefill(spec_of, *side.s.back(), prompt(p));
            SequenceState* one[] = {side.s.back().get()};
            spec_of.flush_mtp(one);
            side.in.push_back({side.s.back().get(), first.at(0), k});
        }
        return side;
    };
    struct Drop {  // the kept recording binds the replaying side's KVs: drop it before they go
        const halo::models::Qwen35& m;
        ~Drop() { m.drop_replays(); }
    } const drop{rf};
    {
        const std::array<std::pair<const char*, std::size_t>, 1> plan{{{"p0", 3}}};
        Side rep = make(sr, rf, rkv, &rmtp, plan), pl = make(sp, model(), *tiny_->kv_pool, tiny_->mtp_pool.get(), plan);
        const halo::models::ReplayStats r0 = rf.replay_stats();
        const auto tf = halo::test::run_chain_verify_tick(rf, rep.in, /*fused=*/true);
        const auto tp = halo::test::run_chain_verify_tick(model(), pl.in, /*fused=*/true);
        const halo::models::ReplayStats r1 = rf.replay_stats();
        EXPECT_EQ(r1.chain_recorded, r0.chain_recorded + 1) << "a one-sequence fused tick records into the kept chain recording";
        EXPECT_EQ(r1.chain_replayed, 0u) << "CPU streams never replay";
        EXPECT_TRUE(r1.chain_kept) << "the fused tick leaves its recording kept";
        EXPECT_EQ(r1.recorded + r1.mtp_recorded, r0.recorded + r0.mtp_recorded) << "the decode / MTP draft recordings stay unused";
        halo::test::expect_same_tick(tf, tp, "kept fused tick vs plain model");
        halo::test::expect_same_seq_state(*rep.s[0], *pl.s[0], dump_kv, "kept fused tick sequence");
        rf.drop_mtp_replays();
        EXPECT_FALSE(rf.replay_stats().chain_kept) << "drop_mtp_replays() frees the kept chain recording";
    }
    {
        const std::array<std::pair<const char*, std::size_t>, 2> plan{{{"p0", 2}, {"p1", 1}}};
        Side rep = make(sr, rf, rkv, &rmtp, plan), pl = make(sp, model(), *tiny_->kv_pool, tiny_->mtp_pool.get(), plan);
        const halo::models::ReplayStats r0 = rf.replay_stats();
        const auto tf = halo::test::run_chain_verify_tick(rf, rep.in, /*fused=*/true);
        const auto tp = halo::test::run_chain_verify_tick(model(), pl.in, /*fused=*/true);
        const halo::models::ReplayStats r1 = rf.replay_stats();
        EXPECT_EQ(r1.chain_recorded, r0.chain_recorded + 1) << "a two-sequence fused tick records into the kept batch recording";
        EXPECT_TRUE(r1.chain_kept) << "the batched fused tick leaves its recording kept";
        EXPECT_EQ(r1.recorded + r1.mtp_recorded, r0.recorded + r0.mtp_recorded) << "the decode / MTP draft recordings stay unused";
        halo::test::expect_same_tick(tf, tp, "two-sequence fused tick vs plain model");
        for (std::size_t i = 0; i < plan.size(); ++i) {
            halo::test::expect_same_seq_state(*rep.s[i], *pl.s[i], dump_kv, "batched fused tick sequence " + std::to_string(i));
        }
        rf.drop_mtp_replays();
        EXPECT_FALSE(rf.replay_stats().chain_kept) << "drop_mtp_replays() frees the kept batch chain recording";
    }
    {
        // The middle sequence drafts nothing: its verify step has no chain link, so the tick is not a kept shape.
        const std::array<std::pair<const char*, std::size_t>, 3> plan{{{"p0", 2}, {"p1", 0}, {"p2", 1}}};
        Side rep = make(sr, rf, rkv, &rmtp, plan), pl = make(sp, model(), *tiny_->kv_pool, tiny_->mtp_pool.get(), plan);
        const halo::models::ReplayStats r0 = rf.replay_stats();
        const auto tf = halo::test::run_chain_verify_tick(rf, rep.in, /*fused=*/true);
        const auto tp = halo::test::run_chain_verify_tick(model(), pl.in, /*fused=*/true);
        EXPECT_EQ(rf.replay_stats().chain_recorded, r0.chain_recorded) << "a fused tick with an unlinked verify step takes the plain path";
        halo::test::expect_same_tick(tf, tp, "fused tick with an unlinked verify step vs plain model");
    }
}

// A rejected mtp_draft_chain_verify changes nothing: a linked verify step whose row count is not 1 + k is
// Error(Api) before any MTP KV row, trunk KV row or GDN step is touched.
TEST_F(Spec, DraftChainVerifyRejectsAMislinkedStepBeforeTouchingState) {
    auto sp = spec(GateMode::Always);
    auto s = seq();
    const Toks first = prefill(sp, *s, prompt("p0"));
    SequenceState* one[] = {s.get()};
    sp.flush_mtp(one);
    const std::size_t L = s->length(), mtp_len = mtp_kv_of(*s).length();
    const std::vector<float> kv0 = dump_kv(s->kv), mtp0 = dump_kv(mtp_kv_of(*s));
    const auto gdn0 = s->gdn.snapshot().data;
    halo::models::MtpStep m;
    m.tokens = std::span(&first.at(0), 1);
    m.hidden = s->last_hidden;
    m.kv = &mtp_kv_of(*s);
    m.first_position = static_cast<std::int32_t>(L);
    const std::size_t k = 2;
    const Toks fed = {first.at(0), 0};  // 2 rows for k = 2: one short
    const std::size_t rows[] = {0, 1};
    halo::models::SeqStep v;
    v.tokens = fed;
    v.kv = &s->kv;
    v.gdn = &s->gdn;
    v.logit_rows = rows;
    v.n_state_slots = k + 1;
    v.gdn_path = halo::models::GdnPath::Recurrent;
    const std::ptrdiff_t link = 0;
    halo::models::StepResult dr, vr;
    try {
        model().mtp_draft_chain_verify(std::span(&m, 1), std::span(&k, 1), dr, std::span(&v, 1), std::span(&link, 1), vr);
        ADD_FAILURE() << "a linked verify step of 2 rows for k = 2 drafts was accepted";
    } catch (const halo::Error& e) {
        EXPECT_EQ(e.code(), halo::ErrorCode::Api) << e.what();
        EXPECT_NE(std::string(e.what()).find("1 + k tokens"), std::string::npos) << e.what();
    }
    EXPECT_EQ(s->length(), L) << "trunk KV length";
    EXPECT_EQ(mtp_kv_of(*s).length(), mtp_len) << "MTP KV length";
    EXPECT_TRUE(dump_kv(s->kv) == kv0) << "trunk KV rows changed";
    EXPECT_TRUE(dump_kv(mtp_kv_of(*s)) == mtp0) << "MTP KV rows changed";
    EXPECT_TRUE(s->gdn.snapshot().data == gdn0) << "GDN state changed";
    // Crossed links between two sequences (each chain linked to the OTHER sequence's verify, same k) are
    // rejected too: the chain's x row sits at the wrong trunk position.
    {
        auto o = seq();
        const Toks of = prefill(sp, *o, prompt("p1"));
        SequenceState* other[] = {o.get()};
        sp.flush_mtp(other);
        ASSERT_NE(o->length(), L) << "the crossed-link case needs two sequences of different lengths";
        halo::models::MtpStep mo = m;
        mo.tokens = std::span(&of.at(0), 1);
        mo.hidden = o->last_hidden;
        mo.kv = &mtp_kv_of(*o);
        mo.first_position = static_cast<std::int32_t>(o->length());
        const halo::models::MtpStep chains[] = {m, mo};
        const std::size_t ks[] = {1, 1};
        const Toks fs = {first.at(0), 0}, fo = {of.at(0), 0};
        halo::models::SeqStep vs = v, vo = v;
        vs.tokens = fs;
        vs.n_state_slots = 2;
        vo.tokens = fo;
        vo.kv = &o->kv;
        vo.gdn = &o->gdn;
        vo.n_state_slots = 2;
        const halo::models::SeqStep verifies[] = {vs, vo};
        const std::ptrdiff_t crossed[] = {1, 0};
        const std::size_t olen = o->length(), omtp = mtp_kv_of(*o).length();
        try {
            model().mtp_draft_chain_verify(chains, ks, dr, verifies, crossed, vr);
            ADD_FAILURE() << "crossed chain links between two sequences were accepted";
        } catch (const halo::Error& e) {
            EXPECT_EQ(e.code(), halo::ErrorCode::Api) << e.what();
            EXPECT_NE(std::string(e.what()).find("not the same sequence"), std::string::npos) << e.what();
        }
        EXPECT_EQ(o->length(), olen) << "crossed links: other sequence's trunk KV length";
        EXPECT_EQ(mtp_kv_of(*o).length(), omtp) << "crossed links: other sequence's MTP KV length";
        EXPECT_EQ(mtp_kv_of(*s).length(), mtp_len) << "crossed links: MTP KV length";
    }
    // The sequence still decodes: a plain step after the rejected call is accepted.
    StepRequest q;
    q.seq = s.get();
    q.token = first.at(0);
    Tick t;
    EXPECT_NO_THROW(sp.step(std::span(&q, 1), t)) << "the rejected call left the sequence unusable";
}

// next.md step 4: with chained drafts, Speculator::step() runs the draft chain and the trunk verify as ONE
// Qwen35::mtp_draft_chain_verify call (draft_verify). A batched tick must equal the separate draft() +
// verify() + commit() phases bit for bit, tick after tick: drafts, verify targets, emitted tokens, weight
// passes, trunk KV, GDN state and MTP KV. The batch mixes a k = 3 and a k = 1 drafting sequence, a
// forced-draft sequence (chain flush only, host draft rows) and a plain one (k = 0), and the fused side's
// greedy output must also be plain greedy decoding (the per-depth host path).
TEST_F(Spec, ChainedTickFusesDraftAndVerifyAndEqualsTheSeparatePhases) {
    SpecConfig c;
    c.max_draft = 3;
    c.gate.mode = GateMode::Always;
    c.chain = true;
    ASSERT_TRUE(model().backend().limits().lm_head_ids) << "the CPU backend must support device token ids";
    Speculator fused(model(), c), phases(model(), c);
    auto host = spec(GateMode::Off);
    const Toks p0 = prompt("p0"), p1 = prompt("p1");
    constexpr std::array<std::size_t, 4> max_draft{3, 1, 2, 0};
    const std::array<const Toks*, 4> prompts{&p0, &p1, &p1, &p0};
    std::array<std::unique_ptr<SequenceState>, 4> a, b, plain;
    std::array<Toks, 4> out, ref;
    for (std::size_t i = 0; i < 4; ++i) {
        a[i] = seq();
        b[i] = seq();
        plain[i] = seq();
        out[i] = prefill(fused, *a[i], *prompts[i]);
        ASSERT_EQ(prefill(phases, *b[i], *prompts[i]), out[i]) << "sequence " << i << ": prefill differs";
        ref[i] = prefill(host, *plain[i], *prompts[i]);
    }
    for (std::size_t tick = 0; tick < 4; ++tick) {
        std::array<Toks, 4> forced;
        forced[2] = {out[2].back(), out[2].front()};  // forced drafts: verified as host rows, chain only flushes
        std::array<StepRequest, 4> ra, rb;
        for (std::size_t i = 0; i < 4; ++i) {
            for (auto [r, s] : {std::pair{&ra[i], a[i].get()}, std::pair{&rb[i], b[i].get()}}) {
                r->seq = s;
                r->token = out[i].back();
                r->max_draft = max_draft[i];
                r->max_emit = 4;
                r->forced_drafts = forced[i];
            }
        }
        Tick ta, tb;
        fused.step(ra, ta);
        const auto wa = fused.metrics().last_weight_passes, trunk_a = fused.metrics().last_trunk_passes;
        phases.draft(rb, tb);
        phases.verify(rb, tb);
        phases.commit(rb, tb);
        EXPECT_EQ(wa, phases.metrics().last_weight_passes) << "tick " << tick << ": weight passes";
        EXPECT_EQ(trunk_a, phases.metrics().last_trunk_passes) << "tick " << tick << ": trunk passes";
        for (std::size_t i = 0; i < 4; ++i) {
            const std::string what = "tick " + std::to_string(tick) + " sequence " + std::to_string(i);
            EXPECT_EQ(ta.out[i].drafts, tb.out[i].drafts) << what << ": drafts";
            // The fed rows are what commit() queues for MTP catch-up; the tiny model rarely accepts a draft,
            // so compare them directly instead of relying on an accepted row to expose a stale host id.
            EXPECT_EQ(ta.seqs[i].fed, tb.seqs[i].fed) << what << ": verify rows fed (x + drafts)";
            EXPECT_EQ(ta.out[i].drafts.size(), i == 2 ? 2 : max_draft[i]) << what << ": draft count";
            EXPECT_EQ(ta.out[i].targets, tb.out[i].targets) << what << ": verify targets";
            EXPECT_EQ(ta.out[i].tokens, tb.out[i].tokens) << what << ": emitted tokens";
            EXPECT_EQ(ta.out[i].accepted, tb.out[i].accepted) << what << ": accepted drafts";
            ASSERT_FALSE(ta.out[i].tokens.empty()) << what << ": nothing emitted";
            out[i].insert(out[i].end(), ta.out[i].tokens.begin(), ta.out[i].tokens.end());
        }
    }
    // Prefill ticks have nothing to chain (plain draft() + verify()); every decode tick drafts from the MTP.
    EXPECT_EQ(fused.metrics().fused_ticks, 4u) << "step() must run each chained decode tick as one fused call";
    EXPECT_EQ(phases.metrics().fused_ticks, 0u) << "the separate phases never fuse";
    for (std::size_t i = 0; i < 4; ++i) {
        SCOPED_TRACE("sequence " + std::to_string(i));
        expect_same_state(fused, *a[i], *b[i]);
        const Toks greedy = feed_plain(host, *plain[i], std::span(out[i]).subspan(ref[i].size() - 1, out[i].size() - ref[i].size()));
        Toks want = ref[i];
        want.insert(want.end(), greedy.begin(), greedy.end());
        EXPECT_EQ(out[i], want) << "chained speculative output must be plain greedy decoding";
    }
}

// A NaN-poisoned draft depth in a fused tick (draft_verify): the verify has already run every row when the
// poison is seen, so the tick must keep going without the drafts at and past the poisoned depth. They are
// not continuations of anything (the device chain fed id 0 past it). A NaN in the carried trunk hidden
// poisons the depth-1 MTP row, so every depth of that chain is poisoned. For that sequence: no draft is
// offered or counted, the verify rows fed for MTP catch-up are x plus the placeholder 0 the fused call
// embedded (never a -1 id), the trunk's own target is emitted (plain greedy decoding), and the next tick
// still works. A healthy sequence in the same batch drafts as usual.
TEST_F(Spec, FusedTickWithAPoisonedDraftDepthEmitsTheTrunkTokenAndDropsTheDrafts) {
    SpecConfig c;
    c.max_draft = 3;
    c.gate.mode = GateMode::Always;
    c.chain = true;
    Speculator fused(model(), c);
    auto host = spec(GateMode::Off);
    const Toks p0 = prompt("p0"), p1 = prompt("p1");
    auto bad = seq(), good = seq(), bad_plain = seq(), good_plain = seq();
    Toks out_bad = prefill(fused, *bad, p0), out_good = prefill(fused, *good, p1);
    const Toks ref_bad = prefill(host, *bad_plain, p0), ref_good = prefill(host, *good_plain, p1);
    ASSERT_EQ(out_bad, ref_bad) << "prefill differs (poisoned sequence, before the poison)";
    ASSERT_EQ(out_good, ref_good) << "prefill differs (healthy sequence)";
    ASSERT_FALSE(bad->last_hidden.empty()) << "the MTP model must carry a trunk hidden after the prefill";
    bad->last_hidden.at(0) = std::numeric_limits<float>::quiet_NaN();  // only the MTP reads it
    for (std::size_t tick = 0; tick < 2; ++tick) {
        const std::string what = "tick " + std::to_string(tick);
        std::array<StepRequest, 2> r;
        r[0].seq = bad.get();
        r[0].token = out_bad.back();
        r[0].max_draft = 3;
        r[0].max_emit = 4;
        r[1].seq = good.get();
        r[1].token = out_good.back();
        r[1].max_draft = 2;
        r[1].max_emit = 4;
        const auto ticks0 = fused.metrics().fused_ticks, drafted0 = fused.metrics().drafted;
        Tick t;
        ASSERT_NO_THROW(fused.step(r, t)) << what << ": a poisoned draft depth must not fail the fused tick";
        EXPECT_EQ(fused.metrics().fused_ticks, ticks0 + 1) << what << ": the tick must take the fused path";
        EXPECT_TRUE(t.out[0].drafts.empty()) << what << ": poisoned sequence offered drafts " << ::testing::PrintToString(t.out[0].drafts);
        EXPECT_EQ(t.seqs[0].k, 3u) << what << ": the verify ran x + 3 draft rows, s.k must stay that row count";
        EXPECT_EQ(t.seqs[0].fed, (Toks{out_bad.back(), 0, 0, 0})) << what << ": rows fed past the poison must be the embedded placeholder";
        EXPECT_EQ(t.out[0].accepted, 0u) << what << ": nothing to accept";
        EXPECT_EQ(t.out[1].drafts.size(), 2u) << what << ": the healthy sequence must still draft k = 2";
        EXPECT_EQ(fused.metrics().drafted - drafted0, t.out[1].drafts.size()) << what << ": only drafts that exist are counted";
        ASSERT_EQ(t.out[0].tokens.size(), 1u) << what << ": poisoned sequence emits exactly the trunk's target";
        out_bad.push_back(t.out[0].tokens.front());
        out_good.insert(out_good.end(), t.out[1].tokens.begin(), t.out[1].tokens.end());
    }
    const Toks greedy_bad = feed_plain(host, *bad_plain, std::span(out_bad).subspan(ref_bad.size() - 1, out_bad.size() - ref_bad.size()));
    EXPECT_EQ(Toks(out_bad.begin() + static_cast<std::ptrdiff_t>(ref_bad.size()), out_bad.end()), greedy_bad)
        << "poisoned sequence: emitted tokens must be plain greedy decoding";
    const Toks greedy_good = feed_plain(host, *good_plain, std::span(out_good).subspan(ref_good.size() - 1, out_good.size() - ref_good.size()));
    EXPECT_EQ(Toks(out_good.begin() + static_cast<std::ptrdiff_t>(ref_good.size()), out_good.end()), greedy_good)
        << "healthy sequence: emitted tokens must be plain greedy decoding";
}

// The separate draft() + verify() + commit() phases with chained drafts (Qwen35::mtp_draft_chain) treat a
// NaN-poisoned draft depth like the per-depth path and the fused tick do: the sequence offers no draft and
// verifies only x, instead of the chain throwing Error(Api) and failing the whole batch (the slice-118
// phase/fused divergence). Same poison seam as above (a NaN in the carried trunk hidden, which only the MTP
// reads, poisons depth 1 and so every depth). Per tick the chained phases must equal the per-depth phases:
// drafts, verified row count, fed rows, emitted tokens, drafts counted; and afterwards the full sequence
// state. A healthy batch-mate still drafts, and both sequences emit plain greedy decoding.
TEST_F(Spec, PhasedChainedDraftWithAPoisonedDepthOffersNoDraftsLikeThePerDepthPath) {
    SpecConfig c;
    c.max_draft = 3;
    c.gate.mode = GateMode::Always;
    c.chain = true;
    Speculator chained(model(), c);
    c.chain = false;
    Speculator per_depth(model(), c);
    auto host = spec(GateMode::Off);
    const Toks p0 = prompt("p0"), p1 = prompt("p1");
    // [0]: chained phases, [1]: per-depth phases.
    std::array<std::unique_ptr<SequenceState>, 2> bad{seq(), seq()}, good{seq(), seq()};
    auto bad_plain = seq(), good_plain = seq();
    std::array<Toks, 2> out_bad{prefill(chained, *bad[0], p0), prefill(per_depth, *bad[1], p0)};
    std::array<Toks, 2> out_good{prefill(chained, *good[0], p1), prefill(per_depth, *good[1], p1)};
    const Toks ref_bad = prefill(host, *bad_plain, p0), ref_good = prefill(host, *good_plain, p1);
    for (std::size_t side = 0; side < 2; ++side) {
        ASSERT_EQ(out_bad[side], ref_bad) << "side " << side << ": prefill differs (poisoned sequence, before the poison)";
        ASSERT_EQ(out_good[side], ref_good) << "side " << side << ": prefill differs (healthy sequence)";
        ASSERT_FALSE(bad[side]->last_hidden.empty()) << "the MTP model must carry a trunk hidden after the prefill";
        bad[side]->last_hidden.at(0) = std::numeric_limits<float>::quiet_NaN();  // only the MTP reads it
    }
    const std::array<Speculator*, 2> sp{&chained, &per_depth};
    for (std::size_t tick = 0; tick < 2; ++tick) {
        std::array<Tick, 2> t;
        std::array<std::size_t, 2> drafted{};
        for (std::size_t side = 0; side < 2; ++side) {
            const std::string what = "tick " + std::to_string(tick) + (side == 0 ? " chained" : " per-depth");
            std::array<StepRequest, 2> r;
            r[0].seq = bad[side].get();
            r[0].token = out_bad[side].back();
            r[0].max_draft = 3;
            r[0].max_emit = 4;
            r[1].seq = good[side].get();
            r[1].token = out_good[side].back();
            r[1].max_draft = 2;
            r[1].max_emit = 4;
            const auto drafted0 = sp[side]->metrics().drafted;
            ASSERT_NO_THROW(sp[side]->draft(r, t[side])) << what << ": a poisoned draft depth must not fail the draft phase";
            ASSERT_NO_THROW(sp[side]->verify(r, t[side])) << what;
            ASSERT_NO_THROW(sp[side]->commit(r, t[side])) << what;
            drafted[side] = sp[side]->metrics().drafted - drafted0;
            EXPECT_TRUE(t[side].out[0].drafts.empty())
                << what << ": poisoned sequence offered drafts " << ::testing::PrintToString(t[side].out[0].drafts);
            EXPECT_EQ(t[side].seqs[0].k, 0u) << what << ": nothing to verify past x";
            EXPECT_EQ(t[side].seqs[0].fed, Toks{out_bad[side].back()}) << what << ": only x is fed";
            EXPECT_EQ(t[side].out[1].drafts.size(), 2u) << what << ": the healthy sequence must still draft k = 2";
            ASSERT_EQ(t[side].out[0].tokens.size(), 1u) << what << ": poisoned sequence emits exactly the trunk's target";
            out_bad[side].push_back(t[side].out[0].tokens.front());
            out_good[side].insert(out_good[side].end(), t[side].out[1].tokens.begin(), t[side].out[1].tokens.end());
        }
        const std::string what = "tick " + std::to_string(tick) + " chained vs per-depth";
        EXPECT_EQ(chained.metrics().fused_ticks, 0u) << what << ": the separate phases never fuse";
        for (std::size_t i = 0; i < 2; ++i) {
            EXPECT_EQ(t[0].out[i].drafts, t[1].out[i].drafts) << what << " sequence " << i << ": drafts";
            EXPECT_EQ(t[0].seqs[i].fed, t[1].seqs[i].fed) << what << " sequence " << i << ": fed rows";
            EXPECT_EQ(t[0].out[i].tokens, t[1].out[i].tokens) << what << " sequence " << i << ": emitted tokens";
        }
        EXPECT_EQ(drafted[0], drafted[1]) << what << ": drafts counted";
    }
    {
        SCOPED_TRACE("poisoned sequence: chained vs per-depth state");
        expect_same_state(chained, *bad[0], *bad[1]);
    }
    {
        SCOPED_TRACE("healthy sequence: chained vs per-depth state");
        expect_same_state(chained, *good[0], *good[1]);
    }
    const Toks greedy_bad =
        feed_plain(host, *bad_plain, std::span(out_bad[0]).subspan(ref_bad.size() - 1, out_bad[0].size() - ref_bad.size()));
    EXPECT_EQ(Toks(out_bad[0].begin() + static_cast<std::ptrdiff_t>(ref_bad.size()), out_bad[0].end()), greedy_bad)
        << "poisoned sequence: emitted tokens must be plain greedy decoding";
    const Toks greedy_good =
        feed_plain(host, *good_plain, std::span(out_good[0]).subspan(ref_good.size() - 1, out_good[0].size() - ref_good.size()));
    EXPECT_EQ(Toks(out_good[0].begin() + static_cast<std::ptrdiff_t>(ref_good.size()), out_good[0].end()), greedy_good)
        << "healthy sequence: emitted tokens must be plain greedy decoding";
}

// Review R-5(b): the draft chain against llama.cpp, the only executable MTP reference (D-005).
// llamacpp_draft_chain.json holds llama-server's (bd4f514db, --spec-type draft-mtp, 3 drafts,
// greedy, one fresh server per prompt) top-3 draft candidates of every draft call and depth on
// the golden prompts, captured by capture_llamacpp_drafts.py next to it.
//
// For every recorded draft call this rebuilds llama.cpp's MTP state with direct model calls and
// runs direct_chain() — the same helper DraftChainEqualsDirectMtpCallsFedTheirOwnHidden proves
// the Speculator bit-identical to. Every draft must equal llama.cpp's top candidate wherever
// llama.cpp's top-1 lead is clear. Feeding the trunk hidden at depth >= 2 (the defect R-5(b)
// names) fails 27 of 27 compared rows at depths 2 and 3.
//
// One difference from HALO's production MTP state is reproduced here on purpose: llama.cpp's
// catch-up also writes an MTP row at position 0, pairing the first prompt token with its
// carried-over hidden, which a fresh slot zero-initialises (common/speculative.cpp
// draft_mtp::process, pending_h; it is not reset between requests on the same slot). HALO's
// pairing (h_p, x_{p+1}) starts at position 1 and has no such row. Without it the drafts
// differ from llama.cpp on some clear-lead rows (tiny model: 3 / 9 / 14 of 27 at depth 1/2/3);
// with it they match on all of them. Whether production should mimic the row is an open
// D-005 question (WS-G M6 report), not something this test decides.
TEST_F(Spec, DraftChainMatchesLlamaCpp) {
    // llama.cpp's probabilities come from its top-k=10 draft sampler and are printed with
    // 3 decimals; below this lead the two fp32 implementations may legitimately disagree.
    constexpr double kMinLead = 0.05;
    constexpr std::size_t kDepth = 3;
    const std::filesystem::path data = std::filesystem::path(HALO_SOURCE_DIR) / "tests/unit/speculative/llamacpp_draft_chain.json";
    std::ifstream f(data);
    ASSERT_TRUE(f) << data << " is committed test data; it must exist";
    const nlohmann::json j = nlohmann::json::parse(f);
    ASSERT_EQ(j.at("model").get<std::string>(), "tiny-f32.gguf");
    ASSERT_EQ(j.at("n_draft").get<std::size_t>(), kDepth);
    const std::size_t E = model().n_embd();

    std::array<std::size_t, kDepth> compared{}, skipped{};
    for (const auto& [name, rec] : j.at("prompts").items()) {
        SCOPED_TRACE(name);
        const Toks pr = prompt(name.c_str());
        ASSERT_EQ(rec.at("prompt_len").get<std::size_t>(), pr.size());
        ASSERT_EQ(rec.at("server_prompt_tokens").get<std::size_t>(), pr.size()) << "llama.cpp must not add a BOS";
        const Toks gen = rec.at("tokens").get<Toks>();
        // The recorded run is the same model: llama.cpp's greedy decode is the golden one.
        EXPECT_EQ(gen, golden().i32(name + ".decode_tokens"));
        const auto& calls = rec.at("draft_calls");
        const auto accepted = rec.at("accepted").get<std::vector<std::size_t>>();
        ASSERT_FALSE(calls.empty());
        ASSERT_EQ(accepted.size(), calls.size());

        std::size_t emitted = 1;  // the prefill's token
        for (std::size_t c = 0; c < calls.size(); ++c) {
            SCOPED_TRACE(testing::Message() << "draft call " << c << " after " << emitted << " tokens");
            ASSERT_LE(emitted, gen.size());
            const auto& call = calls[c];
            ASSERT_GE(call.size(), 1u);
            ASSERT_LE(call.size(), kDepth);
            // llama.cpp's state at this call: rows prompt + gen[0, emitted-1) in the target,
            // pending token x = gen[emitted-1].
            Toks ctx = pr;
            ctx.insert(ctx.end(), gen.begin(), gen.begin() + static_cast<std::ptrdiff_t>(emitted - 1));
            const std::size_t L = ctx.size();
            auto s = seq(kDepth + 1);
            halo::models::SeqStep st;
            st.tokens = ctx;
            st.kv = &s->kv;
            st.gdn = &s->gdn;
            st.logits = halo::models::LogitsMode::None;
            st.want_hidden = true;
            halo::models::StepResult tr;
            model().forward(std::span(&st, 1), tr);
            const std::vector<float>& h = tr.seqs[0].hidden;  // L x E, final output-normed
            // MTP catch-up: llama.cpp's position-0 row (x_0, zero hidden), then the D-005
            // pairs (x_i, h_{i-1}) at positions 1..L-1.
            std::vector<float> hid(E, 0.0f);
            hid.insert(hid.end(), h.begin(), h.end() - static_cast<std::ptrdiff_t>(E));
            halo::models::MtpStep cu;
            cu.tokens = ctx;
            cu.hidden = hid;
            cu.kv = &mtp_kv_of(*s);
            cu.first_position = 0;
            cu.logits = halo::models::LogitsMode::None;
            halo::models::StepResult cr;
            model().mtp_forward(std::span(&cu, 1), cr);
            const Toks d = direct_chain(model(), mtp_kv_of(*s), gen[emitted - 1],
                                        std::vector<float>(h.end() - static_cast<std::ptrdiff_t>(E), h.end()), L, call.size());
            for (std::size_t i = 0; i < call.size(); ++i) {
                const auto& cand = call[i];
                ASSERT_GE(cand.size(), 2u);
                const std::int32_t top = cand[0][0].get<std::int32_t>();
                const double lead = cand[0][1].get<double>() - cand[1][1].get<double>();
                if (lead < kMinLead) {
                    ++skipped[i];
                    continue;
                }
                ++compared[i];
                EXPECT_EQ(d[i], top) << "depth " << i + 1 << " (llama.cpp p = " << cand[0][1] << ", lead " << lead << ")";
            }
            // Drafts llama.cpp's target accepted are the next tokens; the following call
            // starts after them and the target's own token.
            emitted += accepted[c] + 1;
        }
    }
    std::printf("[llama.cpp draft chain] compared per depth: %zu / %zu / %zu, skipped (lead < %.2f): %zu / %zu / %zu\n",
                compared[0], compared[1], compared[2], kMinLead, skipped[0], skipped[1], skipped[2]);
    // Not vacuous: depths 2 and 3 are the point of this test.
    EXPECT_GE(compared[0], 20u);
    EXPECT_GE(compared[1], 20u);
    EXPECT_GE(compared[2], 20u);
}

// ---- MTP pairing anchored to the golden-validated convention ----------------------------------
// Every other MTP-state check compares the speculator with itself (spec path vs plain path
// share the pairing code). This one compares against direct model calls with exactly the
// pairing MtpEndToEndOnOwnHidden validated against the golden in M1: MTP row i =
// MTP(embed(tokens[i+1]), final_hidden[i]) at position i+1.

TEST_F(Spec, ChunkedPrefillMtpCatchUpEqualsDirectGoldenPairing) {
    const Toks pr = prompt("p0");
    ASSERT_EQ(pr.size(), 150u);
    auto sp = spec(GateMode::Always);
    auto s = seq();
    StepRequest c1;
    c1.seq = s.get();
    c1.prefill = std::span(pr).first(64);
    c1.want_output = false;
    (void)step1(sp, c1);
    StepRequest c2;
    c2.seq = s.get();
    c2.prefill = std::span(pr).subspan(64);  // exercises the (fed[0], last_hidden) pair at len0 > 0
    const Toks first = step1(sp, c2).out[0].tokens;
    SequenceState* one[] = {s.get()};
    sp.flush_mtp(one);
    ASSERT_EQ(mtp_kv_of(*s).length(), 149u);
    // Direct reference: one-shot trunk forward (chunk boundaries 0/64/128 as above) + one
    // direct mtp_forward over the golden pairing.
    auto ref = seq();
    halo::models::SeqStep t;
    t.tokens = pr;
    t.kv = &ref->kv;
    t.gdn = &ref->gdn;
    t.logits = halo::models::LogitsMode::None;
    t.want_hidden = true;
    halo::models::StepResult tr;
    model().forward(std::span(&t, 1), tr);
    const std::size_t E = model().n_embd();
    const std::vector<float>& h = tr.seqs[0].hidden;
    EXPECT_TRUE(s->last_hidden == std::vector<float>(h.end() - static_cast<std::ptrdiff_t>(E), h.end())) << "pending_h = h_149";
    halo::models::MtpStep m;
    m.tokens = std::span(pr).subspan(1);
    m.hidden = std::span(h).first(149 * E);
    m.kv = &mtp_kv_of(*ref);
    m.first_position = 1;
    m.logits = halo::models::LogitsMode::None;
    halo::models::StepResult mr;
    model().mtp_forward(std::span(&m, 1), mr);
    EXPECT_TRUE(dump_kv(mtp_kv_of(*s)) == dump_kv(mtp_kv_of(*ref))) << "MTP catch-up rows differ from the golden pairing";
    // First draft = direct MTP((x, h_149)) at position 150.
    const Toks gold = golden().i32("p0.decode_tokens");
    ASSERT_EQ(first, Toks{gold[0]});
    StepRequest q;
    q.seq = s.get();
    q.token = first[0];
    q.max_draft = 1;
    Tick tk;
    sp.draft(std::span(&q, 1), tk);
    halo::models::MtpStep d;
    d.tokens = std::span(&first[0], 1);
    d.hidden = std::span(h).subspan(149 * E, E);
    d.kv = &mtp_kv_of(*ref);
    d.first_position = 150;
    const std::size_t row0 = 0;
    d.logit_rows = std::span(&row0, 1);
    halo::models::StepResult dr;
    model().mtp_forward(std::span(&d, 1), dr);
    ASSERT_EQ(tk.out[0].drafts.size(), 1u);
    EXPECT_EQ(tk.out[0].drafts[0], dr.seqs[0].argmax[0].index);
    sp.abort_draft(std::span(&q, 1), tk);
}

// ---- review N-1: a failed MTP flush must not let the queue grow ------------------------------

TEST_F(Spec, FailedMtpFlushDropsMtpInsteadOfGrowingTheQueue) {
    halo::kv_cache::KvPool small_mtp(model().mtp_kv_layout(), 2);  // 32 MTP rows: p0's 149 pairs cannot flush
    auto s = std::make_unique<SequenceState>(*tiny_->kv_pool, &small_mtp, model().gdn_shape(), 4);
    auto sp = spec(GateMode::Off);  // nothing drafts, so only the flush consumes the queue
    Toks out = prefill(sp, *s, prompt("p0"));
    EXPECT_FALSE(s->mtp_kv.has_value()) << "MTP must be dropped after the failed flush";
    EXPECT_EQ(s->mtp_queue_size(), 0u);
    EXPECT_EQ(sp.metrics().mtp_dropped, 1u);
    EXPECT_EQ(small_mtp.used_blocks(), 0u);
    while (out.size() < 6) {  // decoding continues, greedy output unaffected
        StepRequest r;
        r.seq = s.get();
        r.token = out.back();
        r.max_draft = 2;
        const Tick t = step1(sp, r);
        out.insert(out.end(), t.out[0].tokens.begin(), t.out[0].tokens.end());
        EXPECT_EQ(s->mtp_queue_size(), 0u) << "no queue growth without MTP";
    }
    auto off = spec(GateMode::Off);
    auto ref = seq();
    EXPECT_EQ(out, generate(off, *ref, prompt("p0"), 6, 0));
}

// ---- batch-shaped tick -----------------------------------------------------------------------

TEST_F(Spec, BatchedTickEqualsEachSequenceAlone) {
    const Toks p0 = prompt("p0"), p1 = prompt("p1"), p2 = prompt("p2");
    auto off = spec(GateMode::Off);
    auto gs = seq();
    const Toks g1 = generate(off, *gs, p1, 20, 0);
    // A: real MTP k=2; B: oracle k=2; C: plain; D: non-greedy (caller "samples" argmax of logits).
    const std::size_t V = model().n_vocab();
    auto run = [&](bool batched, std::vector<std::unique_ptr<SequenceState>>& st, std::vector<Toks>& toks, std::uint32_t& passes) {
        auto sp = spec(GateMode::Always);
        st.clear();
        for (int i = 0; i < 4; ++i) st.push_back(seq());
        toks.assign(4, {});
        const Toks* prompts[] = {&p0, &p1, &p2, &p1};
        auto tick = [&](std::vector<StepRequest>& reqs) {
            std::vector<Tick> ts;
            if (batched) {
                ts.resize(1);
                sp.step(reqs, ts[0]);
                passes = sp.metrics().last_weight_passes;
            } else {
                for (auto& r : reqs) ts.push_back(step1(sp, r));
            }
            for (std::size_t i = 0; i < 4; ++i) {
                const auto& o = batched ? ts[0].out[i] : ts[i].out[0];
                if (i == 3) {
                    EXPECT_TRUE(o.tokens.empty());
                    EXPECT_EQ(o.logits.size(), V);
                    toks[i].push_back(halo::cpu::top_k(o.logits, 1)[0].index);
                } else {
                    toks[i].insert(toks[i].end(), o.tokens.begin(), o.tokens.end());
                }
            }
        };
        std::vector<StepRequest> reqs(4);
        for (std::size_t i = 0; i < 4; ++i) {
            reqs[i].seq = st[i].get();
            reqs[i].prefill = *prompts[i];
            reqs[i].greedy = i != 3;
        }
        tick(reqs);
        std::vector<Toks> drafts(4);
        for (int stepn = 0; stepn < 5; ++stepn) {
            for (std::size_t i = 0; i < 4; ++i) {
                reqs[i] = {};
                reqs[i].seq = st[i].get();
                reqs[i].token = toks[i].back();
                reqs[i].greedy = i != 3;
                reqs[i].max_draft = i == 0 ? 2 : 0;
            }
            drafts[1] = oracle(g1, toks[1].size() - 1, 2, static_cast<std::size_t>(stepn) % 3, V);
            reqs[1].forced_drafts = drafts[1];
            tick(reqs);
        }
    };
    std::vector<std::unique_ptr<SequenceState>> sb, sa;
    std::vector<Toks> tb, ta;
    std::uint32_t passes = 0, unused = 0;
    run(true, sb, tb, passes);
    run(false, sa, ta, unused);
    for (std::size_t i = 0; i < 4; ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(tb[i], ta[i]);
        auto sp = spec(GateMode::Always);
        expect_same_state(sp, *sb[i], *sa[i]);
    }
    EXPECT_TRUE(std::equal(tb[1].begin(), tb[1].end(), g1.begin())) << "oracle sequence == plain greedy";
    // One trunk pass + one MTP pass per draft depth for the whole batch (depth 1 serves A's
    // draft and B's catch-up; depth 2 only A).
    EXPECT_EQ(passes, 3u);
}

// ---- profit gate (FR-009) ------------------------------------------------------------------

// A NaN-poisoned MTP row is argmax -1: the draft chain ends before it, so a poisoned id never
// reaches a deeper MTP depth or the trunk verify (whose token check would fail the whole tick,
// i.e. every concurrent sequence, through the engine's fail_all).
TEST(UsableDraftsUnit, ChainEndsAtTheFirstPoisonedDraft) {
    using halo::speculative::usable_drafts;
    EXPECT_EQ(usable_drafts({}), 0u);
    const std::int32_t clean[] = {5, 0, 7};
    EXPECT_EQ(usable_drafts(clean), 3u);
    const std::int32_t first[] = {-1, 4, 9};
    EXPECT_EQ(usable_drafts(first), 0u) << "a poisoned first draft means no draft at all";
    const std::int32_t middle[] = {3, -1, 9};
    EXPECT_EQ(usable_drafts(middle), 1u);
    const std::int32_t last[] = {3, 8, -7};
    EXPECT_EQ(usable_drafts(last), 2u);
}

TEST(ProfitGateUnit, DisablesBelowThresholdReprobesAndReenables) {
    GateConfig c;
    c.mode = GateMode::Auto;
    c.window = 4;
    c.probe_interval = 10;
    ProfitGate g(c, 100);
    EXPECT_TRUE(g.allow());
    for (int i = 0; i < 3; ++i) g.record_spec(1, 150);
    EXPECT_TRUE(g.allow()) << "no decision before a full window";
    g.record_spec(1, 150);  // 4 tokens / 600 bytes * 100 = 0.667x
    EXPECT_FALSE(g.allow());
    EXPECT_DOUBLE_EQ(g.last_speedup(), 4.0 * 100 / 600);
    EXPECT_EQ(g.disables(), 1u);
    for (int i = 0; i < 9; ++i) g.record_plain();
    EXPECT_FALSE(g.allow());
    g.record_plain();
    EXPECT_TRUE(g.allow()) << "re-probe after probe_interval plain steps";
    EXPECT_EQ(g.probes(), 1u);
    for (int i = 0; i < 4; ++i) g.record_spec(3, 150);  // 2.0x
    EXPECT_TRUE(g.allow());
    EXPECT_DOUBLE_EQ(g.last_speedup(), 2.0);
    // exactly the threshold stays on: 21 tokens * 100 / 2000 bytes = 1.05
    for (int i = 0; i < 3; ++i) g.record_spec(5, 500);
    g.record_spec(6, 500);
    EXPECT_DOUBLE_EQ(g.last_speedup(), 1.05);
    EXPECT_TRUE(g.allow());
    c.mode = GateMode::Always;
    ProfitGate a(c, 100);
    for (int i = 0; i < 8; ++i) a.record_spec(1, 1000);
    EXPECT_TRUE(a.allow());
    c.mode = GateMode::Off;
    EXPECT_FALSE(ProfitGate(c, 100).allow());
}

TEST_F(Spec, AutoGateDisablesMtpOnTheTinyModelFromMeasuredAcceptance) {
    // Tiny model: the 248,320 x 256 F32 LM head (254 MB) dwarfs the trunk, so every draft
    // costs ~one head pass; with the measured ~0 acceptance speculation cannot pay.
    SpecConfig c;
    c.max_draft = 2;
    c.gate.mode = GateMode::Auto;
    c.gate.window = 4;
    c.gate.probe_interval = 6;
    Speculator sp(model(), c);
    auto s = seq();
    Toks out = prefill(sp, *s, prompt("p1"));
    std::vector<std::size_t> k_seen;
    for (int i = 0; i < 14; ++i) {
        StepRequest r;
        r.seq = s.get();
        r.token = out.back();
        r.max_draft = 2;
        const Tick t = step1(sp, r);
        k_seen.push_back(t.out[0].drafts.size());
        out.insert(out.end(), t.out[0].tokens.begin(), t.out[0].tokens.end());
    }
    const auto& cm = sp.cost_model();
    EXPECT_GT(cm.mtp_head, cm.trunk) << "premise: head-dominated tiny model";
    EXPECT_EQ(sp.gate().disables(), 2u) << "off after the first window, on for a probe, off again";
    EXPECT_EQ(sp.gate().probes(), 1u);
    EXPECT_LT(sp.gate().last_speedup(), 1.05);
    const double expect = static_cast<double>(4 + sp.metrics().accepted) * static_cast<double>(cm.plain_step()) /
                          (4.0 * static_cast<double>(cm.spec_step(2)));
    std::printf("tiny gate: last speedup %.4f (accepted %llu of %llu drafts)\n", sp.gate().last_speedup(),
                static_cast<unsigned long long>(sp.metrics().accepted), static_cast<unsigned long long>(sp.metrics().drafted));
    if (sp.metrics().accepted == 0) EXPECT_DOUBLE_EQ(sp.gate().last_speedup(), expect);
    const std::vector<std::size_t> want = {2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2};
    EXPECT_EQ(k_seen, want);
    // Output is unaffected by the gate.
    auto off = spec(GateMode::Off);
    auto ref = seq();
    EXPECT_EQ(out, generate(off, *ref, prompt("p1"), out.size(), 0));
    // The queue built while the gate was off was consumed by the probe's depth-1 calls: the
    // resulting state equals the plain run's (history = every emitted token but the last).
    auto plain = seq();
    (void)prefill(off, *plain, prompt("p1"));
    (void)feed_plain(off, *plain, std::span(out).first(out.size() - 1));
    expect_same_state(sp, *s, *plain);
}

// ---- cost model: a verify + rollback step costs no extra weight pass (D-012 / D-014) -----------

TEST_F(Spec, VerifyCostsOneWeightPassAndRollbackCostsOnlySlotTraffic) {
    const Toks pr = prompt("p1");
    auto a = seq(), b = seq();
    auto sp = spec(GateMode::Always);
    const Toks f = prefill(sp, *a, pr);
    (void)prefill(sp, *b, pr);
    const std::int32_t row[] = {f[0]};
    const std::int32_t rows4[] = {f[0], 1, 2, 3};
    halo::models::SeqStep d, v;
    const std::size_t r0 = 0;
    const std::size_t all[] = {0, 1, 2, 3};
    d.tokens = row;
    d.kv = &a->kv;
    d.gdn = &a->gdn;
    d.logit_rows = std::span(&r0, 1);
    v.tokens = rows4;
    v.kv = &b->kv;
    v.gdn = &b->gdn;
    v.logit_rows = all;
    v.n_state_slots = 4;
    halo::models::StepResult rd, rv;
    model().forward(std::span(&d, 1), rd);
    model().forward(std::span(&v, 1), rv);
    EXPECT_EQ(rd.cost.weight_passes, 1u);
    EXPECT_EQ(rv.cost.weight_passes, 1u) << "4 verify rows share one weight pass";
    EXPECT_EQ(rv.cost.weight_bytes, rd.cost.weight_bytes) << "verify reads exactly the decode step's weights";
    const auto& sh = model().gdn_shape();
    const std::uint64_t state = sh.total_bytes();
    // Slot traffic: K = 4 slots written (slot 0 duplicates the live state; see report).
    EXPECT_EQ(rv.cost.state_bytes - rd.cost.state_bytes, 4 * state);
    // Rollback itself is free: under the state ring (ADR-001 §5.3) the commit advances one
    // integer (live = base + 1 + (T - m) mod P), no copy, no device work.
    EXPECT_EQ(b->gdn.commit_bytes(4, 2), 0u);
    EXPECT_EQ(b->gdn.commit_bytes(4, 4), 0u);
    // The speculator's tick with k drafts = 1 trunk pass + k MTP passes.
    auto s = seq();
    const Toks f2 = prefill(sp, *s, pr);
    StepRequest q;
    q.seq = s.get();
    q.token = f2[0];
    q.max_draft = 3;
    (void)step1(sp, q);
    EXPECT_EQ(sp.metrics().last_weight_passes, 4u);
    std::printf("tiny: trunk %llu B, head %llu B, mtp block %llu B, state %llu B/seq\n",
                static_cast<unsigned long long>(sp.cost_model().trunk), static_cast<unsigned long long>(sp.cost_model().head),
                static_cast<unsigned long long>(sp.cost_model().mtp_block), static_cast<unsigned long long>(state));
}

TEST_F(Spec, RequestValidation) {
    auto sp = spec(GateMode::Always);
    auto s = seq(2);  // 2 slots -> at most 1 draft
    const Toks f = prefill(sp, *s, prompt("p1"));
    const std::int32_t d2[] = {1, 2};
    StepRequest q;
    q.seq = s.get();
    q.token = f[0];
    q.forced_drafts = d2;
    Tick t;
    EXPECT_THROW(sp.step(std::span(&q, 1), t), halo::Error) << "more drafts than slots";
    q.forced_drafts = {};
    q.max_emit = 0;
    EXPECT_THROW(sp.step(std::span(&q, 1), t), halo::Error);
    q.max_emit = 4;
    q.max_draft = 5;  // capped to slots - 1
    t = step1(sp, q);
    EXPECT_EQ(t.out[0].drafts.size(), 1u);
    StepRequest bad;
    Tick t2;
    EXPECT_THROW(sp.step(std::span(&bad, 1), t2), halo::Error) << "no sequence";
    Tick t3;
    EXPECT_THROW(sp.commit(std::span(&q, 1), t3), halo::Error) << "commit before verify";
    // A sequence whose MTP bookkeeping was corrupted is rejected, not silently used.
    s->mtp_queue_tokens.push_back(1);
    q.token = t.out[0].tokens.back();
    Tick t4;
    EXPECT_THROW(sp.step(std::span(&q, 1), t4), halo::Error);
}
