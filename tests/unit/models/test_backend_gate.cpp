// WS-BI-1 migration gate (ADR-001 §6.2): models::Qwen35 composed over the CPU backend must be
// bit-identical to the pre-backend forward (legacy_qwen35.cpp, a verbatim copy compiled the
// same way) on every tiny-model file.
//
// Two sides, each with its own KV pools, sequences and GDN states, are driven through the same
// operation sequence. After every call the test compares, bit for bit (never with ==):
//   - every result: argmax index and value bits, full logits rows, hidden rows, per-layer
//     inputs (capture_layer_inputs), the resolved GDN paths;
//   - the WHOLE storage of both KV pools (filled with the same sentinel first, so a write to
//     a wrong row or a read of an unwritten row shows up), every block table and length;
//   - every GDN layer's live recurrent and conv state, the whole ring slab (every physical
//     slot) and the ring bookkeeping (live, pending rows/slots);
//   - the D-011 cost: every StepCost field exactly; activation_bytes is the legacy value minus
//     exactly the removed [Q | gate] de-interleave copy (16 * rows * n_head * head_dim bytes
//     per attention layer call).
// The operation sequence varies the dimensions the invariants are stated over: a prefill
// crossing GDN chunk and KV block boundaries, S = 1 and ragged S = 3 batches that mix chunked
// prefill, decode and slot-writing verify in one call, verify K = 1..4 followed by
// commit_rows_kept for every m, a copy-on-write shared prefix, MTP catch-up plus a 2-deep draft
// chain, and the Full, Argmax and None logits modes. Parameters: every tiny-*.gguf present,
// GDN chunk 64 and 8, a thread pool and a null pool, the pool constructor and the
// Qwen35(model, Backend&) constructor.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "../bitwise.h"
#include "halo/backend/backend.h"
#include "halo/core/error.h"
#include "halo/model/gguf.h"
#include "halo/model/model.h"
#include "legacy_qwen35.h"
#include "tiny_golden.h"

using halo::kv_cache::KvPool;
using halo::models::ForwardOptions;
using halo::models::GdnPath;
using halo::models::LogitsMode;
using halo::models::MtpStep;
using halo::models::Qwen35;
using halo::models::Qwen35Options;
using halo::models::SeqStep;
using halo::models::StepResult;
using halo::models::legacy::LegacyQwen35;
using halo::test::TestSeq;
namespace hb = halo::backend;

namespace {

constexpr std::size_t kSlots = 4;   // verify K <= 4
constexpr std::size_t kBlocks = 96;
constexpr std::size_t kSeqs = 5;
constexpr float kSentinel = -7.25f;

// Bit-for-bit, new path (a) vs legacy (b); the failure names the first differing float (tests/unit/bitwise.h).
::testing::AssertionResult same_bits(std::span<const float> a, std::span<const float> b, const std::string& what) {
    return halo::test::bitwise(a, b, what + " (new vs legacy)");
}

std::span<const float> pool_storage(const KvPool& p) {
    return {p.k_rows(0, 0), p.total_blocks() * p.layout().block_floats()};
}

using ForwardFn = std::function<void(std::span<const SeqStep>, StepResult&, const ForwardOptions&)>;
using MtpFn = std::function<void(std::span<const MtpStep>, StepResult&)>;

/// One side of the gate: a model's entry points plus its own pools and sequences.
struct Side {
    ForwardFn forward;
    MtpFn mtp_forward;
    std::unique_ptr<KvPool> kv_pool, mtp_pool;
    std::vector<std::unique_ptr<TestSeq>> seqs;
    std::map<std::string, StepResult> saved;

    Side(ForwardFn f, MtpFn m, const halo::kv_cache::KvLayout& kvl, const halo::kv_cache::KvLayout& mtpl,
         const halo::state::GdnShape& shape)
        : forward(std::move(f)), mtp_forward(std::move(m)), kv_pool(std::make_unique<KvPool>(kvl, kBlocks)),
          mtp_pool(std::make_unique<KvPool>(mtpl, kBlocks)) {
        for (KvPool* p : {kv_pool.get(), mtp_pool.get()}) {
            std::fill_n(p->k_rows(0, 0), p->total_blocks() * p->layout().block_floats(), kSentinel);
        }
        for (std::size_t i = 0; i < kSeqs; ++i) seqs.push_back(std::make_unique<TestSeq>(*kv_pool, *mtp_pool, shape, kSlots));
    }
    TestSeq& seq(std::size_t i) { return *seqs.at(i); }
};

/// Drives both sides in lockstep and compares after every call.
class Gate {
public:
    Gate(const Qwen35& nw, const LegacyQwen35& lg)
        : n_([&nw](auto s, auto& r, const auto& o) { nw.forward(s, r, o); }, [&nw](auto s, auto& r) { nw.mtp_forward(s, r); },
             nw.kv_layout(), nw.mtp_kv_layout(), nw.gdn_shape()),
          l_([&lg](auto s, auto& r, const auto& o) { lg.forward(s, r, o); }, [&lg](auto s, auto& r) { lg.mtp_forward(s, r); },
             lg.kv_layout(), lg.mtp_kv_layout(), lg.gdn_shape()),
          qd_(static_cast<std::uint64_t>(nw.hparams().n_head) * nw.hparams().key_length),
          n_attn_(nw.hparams().n_attn_layers), E_(nw.n_embd()) {}

    /// make(Side&) -> std::vector<SeqStep> over that side's sequences.
    template <class Make>
    void forward(const std::string& what, Make&& make, const ForwardOptions& opts = {}, const std::string& save = {}) {
        SCOPED_TRACE(what);
        const std::vector<SeqStep> sn = make(n_);
        const std::vector<SeqStep> sl = make(l_);
        StepResult rn, rl;
        n_.forward(sn, rn, opts);
        l_.forward(sl, rl, opts);
        std::uint64_t rows = 0;
        for (const SeqStep& s : sn) rows += s.tokens.size();
        compare_results(rn, rl, 16 * rows * qd_ * n_attn_);
        compare_state();
        if (!save.empty()) {
            n_.saved[save] = std::move(rn);
            l_.saved[save] = std::move(rl);
        }
    }

    template <class Make>
    void mtp(const std::string& what, Make&& make, const std::string& save = {}) {
        SCOPED_TRACE(what);
        const std::vector<MtpStep> sn = make(n_);
        const std::vector<MtpStep> sl = make(l_);
        StepResult rn, rl;
        n_.mtp_forward(sn, rn);
        l_.mtp_forward(sl, rl);
        std::uint64_t rows = 0;
        for (const MtpStep& s : sn) rows += s.tokens.size();
        compare_results(rn, rl, 16 * rows * qd_);
        compare_state();
        if (!save.empty()) {
            n_.saved[save] = std::move(rn);
            l_.saved[save] = std::move(rl);
        }
    }

    /// The same host-side state operation on both sides (truncate, commit, share), then compare.
    template <class Op>
    void both(const std::string& what, Op&& op) {
        SCOPED_TRACE(what);
        op(n_);
        op(l_);
        compare_state();
    }

    [[nodiscard]] std::size_t n_embd() const noexcept { return E_; }
    [[nodiscard]] Side& new_side() noexcept { return n_; }

private:
    static void compare_results(const StepResult& n, const StepResult& l, std::uint64_t act_delta) {
        ASSERT_EQ(n.seqs.size(), l.seqs.size());
        for (std::size_t i = 0; i < n.seqs.size(); ++i) {
            const auto& a = n.seqs[i];
            const auto& b = l.seqs[i];
            ASSERT_EQ(a.argmax.size(), b.argmax.size()) << "seq " << i;
            for (std::size_t j = 0; j < a.argmax.size(); ++j) {
                EXPECT_EQ(a.argmax[j].index, b.argmax[j].index) << "seq " << i << " logit row " << j;
                EXPECT_EQ(std::bit_cast<std::uint32_t>(a.argmax[j].value), std::bit_cast<std::uint32_t>(b.argmax[j].value))
                    << "seq " << i << " logit row " << j;
            }
            EXPECT_TRUE(same_bits(a.logits, b.logits, "logits of seq " + std::to_string(i)));
            EXPECT_TRUE(same_bits(a.hidden, b.hidden, "hidden of seq " + std::to_string(i)));
        }
        EXPECT_EQ(n.gdn_paths, l.gdn_paths);
        ASSERT_EQ(n.layer_inputs.size(), l.layer_inputs.size());
        for (std::size_t li = 0; li < n.layer_inputs.size(); ++li) {
            EXPECT_TRUE(same_bits(n.layer_inputs[li], l.layer_inputs[li], "layer input " + std::to_string(li)));
        }
        EXPECT_EQ(n.cost.weight_bytes, l.cost.weight_bytes);
        EXPECT_EQ(n.cost.weight_passes, l.cost.weight_passes);
        EXPECT_EQ(n.cost.embedding_bytes, l.cost.embedding_bytes);
        EXPECT_EQ(n.cost.state_bytes, l.cost.state_bytes);
        EXPECT_EQ(n.cost.kv_bytes, l.cost.kv_bytes);
        EXPECT_EQ(l.cost.activation_bytes - n.cost.activation_bytes, act_delta)
            << "activation bytes must drop by exactly the removed de-interleave copy (new " << n.cost.activation_bytes
            << ", legacy " << l.cost.activation_bytes << ")";
    }

    void compare_state() {
        EXPECT_TRUE(same_bits(pool_storage(*n_.kv_pool), pool_storage(*l_.kv_pool), "trunk KV pool storage"));
        EXPECT_TRUE(same_bits(pool_storage(*n_.mtp_pool), pool_storage(*l_.mtp_pool), "MTP KV pool storage"));
        for (std::size_t i = 0; i < kSeqs; ++i) {
            TestSeq& a = n_.seq(i);
            TestSeq& b = l_.seq(i);
            const std::string s = "seq " + std::to_string(i);
            EXPECT_EQ(a.kv.length(), b.kv.length()) << s;
            EXPECT_TRUE(std::ranges::equal(a.kv.blocks(), b.kv.blocks())) << s << " block table";
            EXPECT_EQ(a.mtp_kv.length(), b.mtp_kv.length()) << s;
            EXPECT_TRUE(std::ranges::equal(a.mtp_kv.blocks(), b.mtp_kv.blocks())) << s << " MTP block table";
            EXPECT_EQ(a.gdn.slot_rows(), b.gdn.slot_rows()) << s;
            EXPECT_EQ(a.gdn.slots_valid(), b.gdn.slots_valid()) << s;
            EXPECT_EQ(a.gdn.live(), b.gdn.live()) << s << " ring live";
            // The whole ring slab (ADR-001 §5.3): live state + every physical slot, bitwise.
            EXPECT_TRUE(same_bits(a.gdn.slab(), b.gdn.slab(), s + " GDN ring slab"));
            for (std::size_t layer = 0; layer < a.gdn.shape().n_layers; ++layer) {
                const std::string sl = s + " GDN layer " + std::to_string(layer);
                EXPECT_TRUE(same_bits(a.gdn.recurrent(layer), b.gdn.recurrent(layer), sl + " live recurrent"));
                const auto ca = a.gdn.conv(layer);
                const auto cb = b.gdn.conv(layer);
                EXPECT_TRUE(same_bits({ca.data(), ca.rows() * ca.cols()}, {cb.data(), cb.rows() * cb.cols()}, sl + " live conv"));
            }
        }
    }

    Side n_, l_;
    std::uint64_t qd_, n_attn_;
    std::size_t E_;
};

/// Deterministic token ids in [0, n_vocab).
class Tokens {
public:
    explicit Tokens(std::size_t n_vocab) : n_vocab_(n_vocab) {}
    std::vector<std::int32_t> next(std::size_t n) {
        std::vector<std::int32_t> v(n);
        for (auto& t : v) {
            state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
            t = static_cast<std::int32_t>((state_ >> 33) % n_vocab_);
        }
        return v;
    }

private:
    std::size_t n_vocab_;
    std::uint64_t state_ = 0x243F6A8885A308D3ULL;
};

SeqStep seq_step(TestSeq& q, std::span<const std::int32_t> tokens, std::span<const std::size_t> rows, LogitsMode mode,
                 bool hidden = false, std::size_t slots = 0, GdnPath path = GdnPath::Auto) {
    SeqStep s;
    s.tokens = tokens;
    s.kv = &q.kv;
    s.gdn = &q.gdn;
    s.logit_rows = rows;
    s.logits = mode;
    s.want_hidden = hidden;
    s.n_state_slots = slots;
    s.gdn_path = path;
    return s;
}

#define GATE_STEP(x)                                              \
    do {                                                          \
        x;                                                        \
        if (::testing::Test::HasFailure()) return;                \
    } while (false)

/// The §6.2 operation sequence.
void run_scenario(Gate& g, std::size_t n_vocab, bool has_mtp) {
    Tokens gen(n_vocab);
    const std::size_t E = g.n_embd();

    // 1. S = 1 prefill of 70 rows: crosses the GDN chunk (64, or 8 for the small-chunk
    //    parameter) and four KV blocks of 16; per-layer inputs captured.
    const auto p0 = gen.next(70);
    const std::vector<std::size_t> r0{0, 37, 69};
    GATE_STEP(g.forward(
        "prefill S=1, 70 rows, Full", [&](Side& s) { return std::vector{seq_step(s.seq(0), p0, r0, LogitsMode::Full, true)}; },
        {true}, "p0"));

    // 2. Decode, Argmax.
    const auto d0 = gen.next(1);
    const std::vector<std::size_t> row0{0};
    GATE_STEP(g.forward("decode S=1, Argmax",
                        [&](Side& s) { return std::vector{seq_step(s.seq(0), d0, row0, LogitsMode::Argmax)}; }));

    // 3. Ragged S = 3: decode (Full) + chunked prefill of 19 rows (Argmax, 2 rows out of order)
    //    + one-row prefill (None, hidden); per-layer inputs captured.
    const auto d1 = gen.next(1);
    const auto p1 = gen.next(19);
    const auto p2 = gen.next(1);
    const std::vector<std::size_t> r1{18, 3};
    const std::vector<std::size_t> none{};
    GATE_STEP(g.forward(
        "ragged S=3: decode + prefill 19 + prefill 1",
        [&](Side& s) {
            return std::vector{seq_step(s.seq(0), d1, row0, LogitsMode::Full), seq_step(s.seq(1), p1, r1, LogitsMode::Argmax, true),
                               seq_step(s.seq(2), p2, none, LogitsMode::None, true)};
        },
        {true}, "ragged"));

    // 4. Explicit GDN paths: recurrent multi-row without slots, chunked, and Auto.
    const auto a1 = gen.next(3);
    const auto a2 = gen.next(5);
    const auto a3 = gen.next(9);
    const std::vector<std::size_t> ra1{2};
    const std::vector<std::size_t> ra2{4, 0};
    GATE_STEP(g.forward("explicit paths: Recurrent 3 + Chunked 5 + Auto 9", [&](Side& s) {
        return std::vector{seq_step(s.seq(1), a1, ra1, LogitsMode::Full, false, 0, GdnPath::Recurrent),
                           seq_step(s.seq(2), a2, ra2, LogitsMode::Argmax, false, 0, GdnPath::Chunked),
                           seq_step(s.seq(3), a3, none, LogitsMode::None)};
    }));

    // 5. Verify K = 1..4 with slots, then commit_rows_kept for every m; in the same call a
    //    one-row decode and a 6-row chunked prefill of other sequences.
    for (std::size_t K = 1; K <= kSlots; ++K) {
        for (std::size_t m = 1; m <= K; ++m) {
            const std::string tag = "verify K=" + std::to_string(K) + " m=" + std::to_string(m);
            const auto v = gen.next(K);
            const auto dd = gen.next(1);
            const auto pp = gen.next(6);
            std::vector<std::size_t> all(K);
            std::iota(all.begin(), all.end(), 0);
            const std::vector<std::size_t> rp{5};
            const std::size_t len0 = g.new_side().seq(0).kv.length();
            GATE_STEP(g.forward(tag, [&](Side& s) {
                return std::vector{seq_step(s.seq(0), v, all, LogitsMode::Full, true, K),
                                   seq_step(s.seq(1), dd, row0, LogitsMode::Argmax),
                                   seq_step(s.seq(2), pp, rp, LogitsMode::Argmax)};
            }));
            GATE_STEP(g.both(tag + " commit", [&](Side& s) {
                s.seq(0).kv.truncate(len0 + m);
                s.seq(0).gdn.commit_rows_kept(K, m);
            }));
        }
    }

    // 6. Copy-on-write shared prefix: seq 4 shares seq 0's KV up to 5 rows before its end (a
    //    partially filled block), then both write into the shared block in one call.
    GATE_STEP(g.both("share prefix", [&](Side& s) {
        s.seq(4).kv.share_prefix(s.seq(0).kv, s.seq(0).kv.length() - 5);
        s.seq(4).gdn.copy_from(s.seq(0).gdn);
    }));
    const auto c4 = gen.next(4);
    const auto c0 = gen.next(1);
    const std::vector<std::size_t> rc4{3, 1};
    GATE_STEP(g.forward("COW: shared-prefix sequence + its source in one call", [&](Side& s) {
        return std::vector{seq_step(s.seq(4), c4, rc4, LogitsMode::Full), seq_step(s.seq(0), c0, row0, LogitsMode::Argmax)};
    }));

    if (!has_mtp) return;
    // 7. MTP catch-up (S = 2) on the trunk hidden rows, then a 2-deep draft chain.
    const std::span<const std::int32_t> m0_tokens = std::span(p0).subspan(1);
    const std::span<const std::int32_t> m1_tokens = std::span(p1).subspan(1);
    const std::vector<std::size_t> rm0{0, 68};
    const std::vector<std::size_t> rm1{17};
    GATE_STEP(g.mtp(
        "MTP catch-up S=2",
        [&](Side& s) {
            MtpStep a;
            a.tokens = m0_tokens;
            a.hidden = std::span<const float>(s.saved.at("p0").seqs[0].hidden).first(m0_tokens.size() * E);
            a.kv = &s.seq(0).mtp_kv;
            a.first_position = 1;
            a.logit_rows = rm0;
            a.logits = LogitsMode::Full;
            a.want_hidden = true;
            MtpStep b;
            b.tokens = m1_tokens;
            b.hidden = std::span<const float>(s.saved.at("ragged").seqs[1].hidden).first(m1_tokens.size() * E);
            b.kv = &s.seq(1).mtp_kv;
            b.first_position = 1;
            b.logit_rows = rm1;
            b.logits = LogitsMode::Argmax;
            return std::vector{a, b};
        },
        "m0"));
    std::int32_t pos = 1 + static_cast<std::int32_t>(m0_tokens.size());
    const char* prev = "m0";
    const char* depth_tags[] = {"m1", "m2"};
    for (std::size_t depth = 0; depth < 2; ++depth) {
        std::map<const Side*, std::int32_t> tok;  // each side drafts from its own argmax
        GATE_STEP(g.mtp(
            "MTP draft depth " + std::to_string(depth + 1),
            [&](Side& s) {
                const auto& o = s.saved.at(prev).seqs[0];
                tok[&s] = o.argmax.back().index;
                MtpStep a;
                a.tokens = std::span(&tok[&s], 1);
                a.hidden = std::span<const float>(o.hidden).last(E);
                a.kv = &s.seq(0).mtp_kv;
                a.first_position = pos;
                a.logit_rows = depth == 0 ? std::span<const std::size_t>(row0) : std::span<const std::size_t>(none);
                a.logits = depth == 0 ? LogitsMode::Argmax : LogitsMode::None;
                a.want_hidden = true;
                return std::vector{a};
            },
            depth_tags[depth]));
        prev = depth_tags[depth];
        ++pos;
    }
}

// ---------------------------------------------------------------------------------------

enum class Ctor : std::uint8_t { Pool, Backend };

struct GateParam {
    const char* file;
    std::size_t chunk;
    bool threads;
    Ctor ctor;
};

std::string param_name(const ::testing::TestParamInfo<GateParam>& info) {
    const GateParam& p = info.param;
    std::string f = p.file;
    f = f.substr(5, f.size() - 10);  // tiny-XXX.gguf -> XXX
    return f + "_chunk" + std::to_string(p.chunk) + (p.threads ? "_pool" : "_nopool") +
           (p.ctor == Ctor::Pool ? "_poolctor" : "_backendctor");
}

class BackendGate : public ::testing::TestWithParam<GateParam> {};

TEST_P(BackendGate, ForwardOverCpuBackendIsBitIdenticalToLegacy) {
    const GateParam& p = GetParam();
    const auto path = halo::test::tiny_dir() / p.file;
    if (!std::filesystem::exists(path)) GTEST_SKIP() << path << " missing";
    const auto nm = halo::model::NormalizedModel::load(path);
    std::unique_ptr<halo::cpu::ThreadPool> pool;
    if (p.threads) pool = std::make_unique<halo::cpu::ThreadPool>(halo::cpu::ThreadPool::default_threads());
    const Qwen35Options opts{p.chunk};
    std::unique_ptr<hb::Backend> be;
    std::unique_ptr<Qwen35> nw;
    if (p.ctor == Ctor::Backend) {
        be = hb::make_cpu_backend(pool.get());
        nw = std::make_unique<Qwen35>(nm, *be, opts);
        ASSERT_EQ(&nw->backend(), be.get());
    } else {
        nw = std::make_unique<Qwen35>(nm, pool.get(), opts);
    }
    EXPECT_EQ(nw->backend().kind(), hb::Kind::Cpu);
    const LegacyQwen35 lg(nm, pool.get(), opts);
    ASSERT_EQ(nw->has_mtp(), lg.has_mtp());
    if (std::string_view(p.file) == "tiny-f32.gguf") ASSERT_TRUE(nw->has_mtp()) << "the MTP part of the scenario must run";
    EXPECT_EQ(nw->trunk_weight_bytes(), lg.trunk_weight_bytes());
    EXPECT_EQ(nw->lm_head_bytes(), lg.lm_head_bytes());
    EXPECT_EQ(nw->mtp_block_bytes(), lg.mtp_block_bytes());
    EXPECT_EQ(nw->mtp_head_bytes(), lg.mtp_head_bytes());
    EXPECT_EQ(nw->embedding_row_bytes(), lg.embedding_row_bytes());
    Gate g(*nw, lg);
    run_scenario(g, nw->n_vocab(), nw->has_mtp());
}

// Every tiny file with the default chunk; the other dimensions on f32 and one K-quant.
INSTANTIATE_TEST_SUITE_P(
    TinyFiles, BackendGate,
    ::testing::Values(GateParam{"tiny-f32.gguf", 64, true, Ctor::Pool}, GateParam{"tiny-q8_0.gguf", 64, true, Ctor::Pool},
                      GateParam{"tiny-q4_k_m.gguf", 64, true, Ctor::Pool}, GateParam{"tiny-q6_k.gguf", 64, true, Ctor::Pool},
                      GateParam{"tiny-iq4_xs.gguf", 64, true, Ctor::Pool}, GateParam{"tiny-q3_k_m.gguf", 64, true, Ctor::Pool},
                      GateParam{"tiny-q5_k_m.gguf", 64, true, Ctor::Pool}, GateParam{"tiny-q4_0.gguf", 64, true, Ctor::Pool},
                      GateParam{"tiny-f32.gguf", 8, false, Ctor::Backend}, GateParam{"tiny-f32.gguf", 64, true, Ctor::Backend},
                      GateParam{"tiny-q4_k_m.gguf", 8, true, Ctor::Backend}),
    param_name);

// ---------------------------------------------------------------------------------------
// Backend Limits (ADR-001 §5.2): checked at construction.
// ---------------------------------------------------------------------------------------

/// The CPU backend with other Limits (every call forwards to it); records the host spans of its
/// read-only weight imports (import_host_readonly; a forward's import_step_readonly inputs are
/// forwarded unrecorded).
class LimitedBackend : public hb::Backend {
public:
    LimitedBackend(hb::Backend& inner, hb::Limits limits) : in_(inner), lim_(limits) {}
    [[nodiscard]] hb::Kind kind() const noexcept override { return in_.kind(); }
    [[nodiscard]] std::string describe() const override { return "limited " + in_.describe(); }
    [[nodiscard]] hb::Limits limits() const noexcept override { return lim_; }
    std::unique_ptr<hb::Buffer> allocate(std::uint64_t b, hb::Tier t) override { return in_.allocate(b, t); }
    std::unique_ptr<hb::Buffer> import_host(std::span<std::byte> b) override { return in_.import_host(b); }
    std::unique_ptr<hb::Buffer> import_host_readonly(std::span<const std::byte> b) override {
        readonly_imports.push_back(b);
        return in_.import_host_readonly(b);
    }
    std::unique_ptr<hb::Buffer> import_step_readonly(std::span<const std::byte> b) override {
        return in_.import_step_readonly(b);
    }
    void refresh_step_input(const hb::Buffer& b) override { in_.refresh_step_input(b); }
    std::unique_ptr<hb::Stream> create_stream() override { return in_.create_stream(); }
    void upload(hb::Stream& s, hb::TensorRef d, std::span<const std::byte> b) override { in_.upload(s, d, b); }
    void download(hb::Stream& s, hb::TensorRef d, std::span<std::byte> b) override { in_.download(s, d, b); }
    [[nodiscard]] std::span<const hb::VariantInfo> variants(hb::OpId op, std::string_view f) const override {
        return in_.variants(op, f);
    }
    void get_rows(hb::Stream& s, const hb::GetRowsArgs& a) override { in_.get_rows(s, a); }
    void rms_norm(hb::Stream& s, const hb::RmsNormArgs& a) override { in_.rms_norm(s, a); }
    void add_rms_norm(hb::Stream& s, const hb::AddRmsNormArgs& a) override { in_.add_rms_norm(s, a); }
    void gemv(hb::Stream& s, const hb::GemvArgs& a) override { in_.gemv(s, a); }
    void gdn_gates(hb::Stream& s, const hb::GdnGateArgs& a) override { in_.gdn_gates(s, a); }
    void conv1d_silu(hb::Stream& s, const hb::Conv1dArgs& a) override { in_.conv1d_silu(s, a); }
    void gated_delta_rule(hb::Stream& s, const hb::GdnArgs& a) override { in_.gated_delta_rule(s, a); }
    void gated_rms_norm(hb::Stream& s, const hb::GatedNormArgs& a) override { in_.gated_rms_norm(s, a); }
    void partial_rope(hb::Stream& s, const hb::RopeArgs& a) override { in_.partial_rope(s, a); }
    void kv_write(hb::Stream& s, const hb::KvWriteArgs& a) override { in_.kv_write(s, a); }
    void attention(hb::Stream& s, const hb::AttentionArgs& a) override { in_.attention(s, a); }
    void swiglu(hb::Stream& s, const hb::EltwiseArgs& a) override { in_.swiglu(s, a); }
    void mul_sigmoid(hb::Stream& s, const hb::EltwiseArgs& a) override { in_.mul_sigmoid(s, a); }
    void add(hb::Stream& s, const hb::EltwiseArgs& a) override { in_.add(s, a); }
    void lm_head(hb::Stream& s, const hb::LmHeadArgs& a) override { in_.lm_head(s, a); }
    void argmax(hb::Stream& s, const hb::ArgmaxArgs& a) override { in_.argmax(s, a); }
    void top_k(hb::Stream& s, const hb::TopKArgs& a) override { in_.top_k(s, a); }
    void copy(hb::Stream& s, const hb::CopyArgs& a) override { in_.copy(s, a); }

    std::vector<std::span<const std::byte>> readonly_imports;

private:
    hb::Backend& in_;
    hb::Limits lim_;
};

class BackendLimits : public ::testing::Test {
protected:
    void SetUp() override {
        const auto path = halo::test::tiny_dir() / "tiny-f32.gguf";
        if (!std::filesystem::exists(path)) GTEST_SKIP() << path << " missing";
        nm_ = std::make_unique<halo::model::NormalizedModel>(halo::model::NormalizedModel::load(path));
        cpu_ = hb::make_cpu_backend(nullptr);
        full_ = cpu_->limits();
    }
    /// The error code of constructing Qwen35 over the CPU backend with `lim` (nullopt: none).
    std::optional<halo::ErrorCode> construct(const hb::Limits& lim, std::size_t chunk = 64) const {
        LimitedBackend be(*cpu_, lim);
        try {
            const Qwen35 m(*nm_, be, Qwen35Options{chunk});
        } catch (const halo::Error& e) {
            return e.code();
        }
        return std::nullopt;
    }
    std::unique_ptr<halo::model::NormalizedModel> nm_;
    std::unique_ptr<hb::Backend> cpu_;
    hb::Limits full_{};
};

// The tiny model: d_k 32, head dim 64, conv kernel 4, rope dims 16 (make_tiny_model.py).
TEST_F(BackendLimits, EveryLimitIsCheckedAtConstruction) {
    EXPECT_EQ(construct(full_), std::nullopt);
    const auto& hp = nm_->hparams();
    struct Case {
        const char* what;
        std::uint32_t hb::Limits::*field;
        std::uint64_t model_value;  // the model's dimension (the chunk: the option, 64)
    };
    const Case cases[] = {
        {"max_gdn_dk", &hb::Limits::max_gdn_dk, hp.gdn_head_k_dim},
        {"max_head_dim", &hb::Limits::max_head_dim, hp.key_length},
        {"max_conv_k", &hb::Limits::max_conv_k, hp.ssm_conv_kernel},
        {"max_rope_dims", &hb::Limits::max_rope_dims, hp.rope_dim},
        {"max_gdn_chunk", &hb::Limits::max_gdn_chunk, 64},
    };
    for (const Case& c : cases) {
        ASSERT_GT(c.model_value, 1u) << c.what;
        hb::Limits below = full_;
        below.*c.field = static_cast<std::uint32_t>(c.model_value - 1);
        EXPECT_EQ(construct(below), halo::ErrorCode::Unsupported) << c.what;
        hb::Limits at = full_;
        at.*c.field = static_cast<std::uint32_t>(c.model_value);
        EXPECT_EQ(construct(at), std::nullopt) << c.what << " at the limit";
    }
    // A backend without the chunked form does not care about the chunk length.
    hb::Limits nochunk = full_;
    nochunk.gdn_chunked = false;
    nochunk.max_gdn_chunk = 0;
    EXPECT_EQ(construct(nochunk), std::nullopt);
}

// next.md step 2 option A. A pack without its own nextn embedding / shared head (the 27B UD pack,
// and the tiny models) resolves the MTP's to the trunk's token_embd / output. Each table must be
// imported once and shared: a second import was a second device copy on Vulkan (0.67 + 0.97 GiB
// on the 27B) that the memory plan does not count.
TEST_F(BackendLimits, MtpSharesTheTrunkTablesWhenTheyAreTheSameTensor) {
    const halo::model::MtpWeights* mw = nm_->mtp();
    ASSERT_NE(mw, nullptr) << "tiny-f32.gguf should carry an MTP block";
    ASSERT_EQ(mw->lm_head_origin, halo::model::MtpTensorOrigin::Trunk) << "tiny-f32 MTP head should be the trunk output";
    ASSERT_EQ(mw->embedding_origin, halo::model::MtpTensorOrigin::Trunk) << "tiny-f32 MTP embedding should be token_embd";
    LimitedBackend be(*cpu_, full_);
    const Qwen35 m(*nm_, be);
    ASSERT_TRUE(m.has_mtp());
    const auto imports_of = [&](std::span<const std::byte> t) {
        return std::count_if(be.readonly_imports.begin(), be.readonly_imports.end(),
                             [&](std::span<const std::byte> s) { return s.data() == t.data() && s.size() == t.size(); });
    };
    EXPECT_EQ(imports_of(nm_->output().data()), 1)
        << "output (" << nm_->output().n_bytes() << " B): imported once for the trunk LM head and the MTP head";
    EXPECT_EQ(imports_of(nm_->token_embd().data()), 1)
        << "token_embd (" << nm_->token_embd().n_bytes() << " B): imported once for the trunk and the MTP embedding";
    // Sharing changes no accounting: a draft still reads the whole head.
    EXPECT_EQ(m.mtp_head_bytes(), m.lm_head_bytes()) << "the MTP head is the trunk's";
}

// next.md step 2 option A, the copy case. A separate MTP file (python/tools/split_mtp_gguf.py)
// carries its own token_embd / output, byte for byte the trunk's; with use_mtp_file_head they
// are the MTP's tables (MtpTensorOrigin::MtpFile): other tensors, the same bytes. Each must
// still be imported once. A copy that differs in one byte is a real separate table and keeps
// its own import.
TEST_F(BackendLimits, MtpSharesTheTrunkTablesWhenASeparateCopyHasTheSameBytes) {
    const auto dir = halo::test::tiny_dir() / "split";
    const auto trunk_path = dir / "tiny-f32-trunk.gguf", mtp_path = dir / "tiny-f32-mtp.gguf";
    if (!std::filesystem::exists(trunk_path) || !std::filesystem::exists(mtp_path)) {
        GTEST_SKIP() << dir << " missing (python/tools/split_mtp_gguf.py)";
    }
    // `flip`: the output.weight byte to invert in the MTP file's image (nullopt: a byte-identical copy).
    const auto load = [&](std::optional<std::uint64_t> flip) {
        auto nm = halo::model::NormalizedModel::load(trunk_path);
        auto mtp = halo::model::GgufFile::open(mtp_path);
        std::vector<std::byte> img(mtp.file_size());
        {
            std::ifstream in(mtp_path, std::ios::binary);
            in.read(reinterpret_cast<char*>(img.data()), static_cast<std::streamsize>(img.size()));
            EXPECT_TRUE(in.good()) << "read " << mtp_path;
        }
        if (flip) {
            const halo::model::GgufTensorInfo* t = mtp.find_tensor("output.weight");
            EXPECT_NE(t, nullptr) << mtp_path << " should carry its own output.weight";
            if (t != nullptr) img.at(mtp.data_offset() + t->offset + *flip) ^= std::byte{0x01};
        }
        nm.attach_mtp(halo::model::GgufFile::parse(std::move(img), halo::model::GgufMode::Full, mtp_path.string()), true);
        return nm;
    };
    const auto imports_of = [](const LimitedBackend& be, std::span<const std::byte> t) {
        return std::count_if(be.readonly_imports.begin(), be.readonly_imports.end(),
                             [&](std::span<const std::byte> s) { return s.data() == t.data() && s.size() == t.size(); });
    };
    const auto same_bytes = [](std::span<const std::byte> a, std::span<const std::byte> b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
    };

    {
        const auto nm = load(std::nullopt);
        const halo::model::MtpWeights* mw = nm.mtp();
        ASSERT_NE(mw, nullptr) << "trunk + " << mtp_path << " should have an MTP";
        ASSERT_EQ(mw->lm_head_origin, halo::model::MtpTensorOrigin::MtpFile) << "use_mtp_file_head picks the file's output";
        ASSERT_EQ(mw->embedding_origin, halo::model::MtpTensorOrigin::MtpFile) << "use_mtp_file_head picks the file's token_embd";
        ASSERT_NE(mw->lm_head.data().data(), nm.output().data().data()) << "the MTP head must be a separate tensor here";
        ASSERT_NE(mw->embedding.data().data(), nm.token_embd().data().data()) << "the MTP embedding must be a separate tensor";
        ASSERT_TRUE(same_bytes(mw->lm_head.data(), nm.output().data())) << "split_mtp_gguf.py copies output byte for byte";
        ASSERT_TRUE(same_bytes(mw->embedding.data(), nm.token_embd().data())) << "split_mtp_gguf.py copies token_embd";
        LimitedBackend be(*cpu_, full_);
        const Qwen35 m(nm, be);
        ASSERT_TRUE(m.has_mtp());
        EXPECT_EQ(imports_of(be, nm.output().data()), 1) << "trunk output: imported once";
        EXPECT_EQ(imports_of(be, mw->lm_head.data()), 0)
            << "the MTP file's output (" << mw->lm_head.n_bytes() << " B, same bytes): shares the trunk head's import";
        EXPECT_EQ(imports_of(be, nm.token_embd().data()), 1) << "trunk token_embd: imported once";
        EXPECT_EQ(imports_of(be, mw->embedding.data()), 0)
            << "the MTP file's token_embd (" << mw->embedding.n_bytes() << " B, same bytes): shares the trunk's import";
        EXPECT_EQ(m.mtp_head_bytes(), m.lm_head_bytes()) << "a draft still reads the whole head";
    }
    // The last byte: a compare that skipped the tail (or only checked size/type/shape) would share it.
    const std::uint64_t last = nm_->output().n_bytes() - 1;
    {
        const auto nm = load(last);
        const halo::model::MtpWeights* mw = nm.mtp();
        ASSERT_NE(mw, nullptr);
        ASSERT_FALSE(same_bytes(mw->lm_head.data(), nm.output().data())) << "byte " << last << " of the copy was flipped";
        LimitedBackend be(*cpu_, full_);
        const Qwen35 m(nm, be);
        EXPECT_EQ(imports_of(be, nm.output().data()), 1) << "trunk output: imported once";
        EXPECT_EQ(imports_of(be, mw->lm_head.data()), 1) << "an MTP head differing in byte " << last << " keeps its own import";
        EXPECT_EQ(imports_of(be, mw->embedding.data()), 0) << "the unchanged embedding copy is still shared";
    }
}

// Contract change (documented in qwen35.h): a chunk above the CPU backend's 1024 now fails at
// construction instead of at the first chunked forward.
TEST_F(BackendLimits, ChunkAboveCpuLimitFailsAtConstruction) {
    EXPECT_THROW(
        {
            try {
                const Qwen35 m(*nm_, static_cast<halo::cpu::ThreadPool*>(nullptr), Qwen35Options{1025});
            } catch (const halo::Error& e) {
                EXPECT_EQ(e.code(), halo::ErrorCode::Unsupported);
                throw;
            }
        },
        halo::Error);
    EXPECT_NO_THROW({ const Qwen35 m(*nm_, static_cast<halo::cpu::ThreadPool*>(nullptr), Qwen35Options{1024}); });
    EXPECT_EQ(construct(full_, 4097), halo::ErrorCode::Config);
}

// Without a chunked form, Auto prefill runs the recurrent form (bit-identical to the legacy
// forward forced to Recurrent) and an explicit Chunked request is Error(Unsupported) before
// any state changes.
TEST_F(BackendLimits, BackendWithoutChunkedFormRunsRecurrent) {
    hb::Limits nochunk = full_;
    nochunk.gdn_chunked = false;
    LimitedBackend be(*cpu_, nochunk);
    const Qwen35 nw(*nm_, be);
    const LegacyQwen35 lg(*nm_, nullptr);
    KvPool pn(nw.kv_layout(), 8), pl(lg.kv_layout(), 8), mn(nw.mtp_kv_layout(), 1), ml(lg.mtp_kv_layout(), 1);
    TestSeq qn(pn, mn, nw.gdn_shape(), 1), ql(pl, ml, lg.gdn_shape(), 1);
    Tokens gen(nw.n_vocab());
    const auto t = gen.next(12);
    const std::vector<std::size_t> rows{11};
    StepResult rn, rl;
    nw.forward(std::vector{seq_step(qn, t, rows, LogitsMode::Full)}, rn);
    lg.forward(std::vector{seq_step(ql, t, rows, LogitsMode::Full, false, 0, GdnPath::Recurrent)}, rl);
    ASSERT_EQ(rn.gdn_paths, std::vector<GdnPath>{GdnPath::Recurrent});
    EXPECT_TRUE(same_bits(rn.seqs[0].logits, rl.seqs[0].logits, "logits"));
    for (std::size_t layer = 0; layer < qn.gdn.shape().n_layers; ++layer) {
        EXPECT_TRUE(same_bits(qn.gdn.recurrent(layer), ql.gdn.recurrent(layer), "recurrent " + std::to_string(layer)));
    }

    const std::vector<float> before(qn.gdn.recurrent(0).begin(), qn.gdn.recurrent(0).end());
    try {
        nw.forward(std::vector{seq_step(qn, t, rows, LogitsMode::Argmax, false, 0, GdnPath::Chunked)}, rn);
        ADD_FAILURE() << "explicit Chunked on a backend without it must throw";
    } catch (const halo::Error& e) {
        EXPECT_EQ(e.code(), halo::ErrorCode::Unsupported);
    }
    EXPECT_EQ(qn.kv.length(), 12u);
    EXPECT_TRUE(same_bits(qn.gdn.recurrent(0), before, "state after the rejected call"));
}

// ---------------------------------------------------------------------------------------
// Qwen35Options::replay_form (next.md step 4 slice 3): the same scenario, recorded in the replay forms.
// ---------------------------------------------------------------------------------------

/// The CPU backend, counting each op recorded in its replay form (and in its plain form), optionally
/// reporting another backend kind.
class ReplaySpy final : public LimitedBackend {
public:
    ReplaySpy(hb::Backend& inner, std::optional<hb::Kind> kind = std::nullopt)
        : LimitedBackend(inner, inner.limits()), kind_(kind) {}
    [[nodiscard]] hb::Kind kind() const noexcept override { return kind_.value_or(LimitedBackend::kind()); }
    void partial_rope(hb::Stream& s, const hb::RopeArgs& a) override {
        ++(a.replay_positions > 0 ? rope.replay : rope.plain);
        rope_range = a.replay_positions;
        LimitedBackend::partial_rope(s, a);
    }
    void kv_write(hb::Stream& s, const hb::KvWriteArgs& a) override {
        ++(a.start_row.empty() ? kv.plain : kv.replay);
        LimitedBackend::kv_write(s, a);
    }
    void attention(hb::Stream& s, const hb::AttentionArgs& a) override {
        ++(a.q_offset_word.empty() ? att.plain : att.replay);
        LimitedBackend::attention(s, a);
    }
    void conv1d_silu(hb::Stream& s, const hb::Conv1dArgs& a) override {
        ++(a.ring && !a.ring->live_word.empty() ? conv.replay : conv.plain);
        LimitedBackend::conv1d_silu(s, a);
    }
    void gated_delta_rule(hb::Stream& s, const hb::GdnArgs& a) override {
        ++(a.ring && !a.ring->live_word.empty() ? (a.form == hb::GdnForm::Chunked ? gdn_chunked_replay : gdn.replay) : gdn.plain);
        LimitedBackend::gated_delta_rule(s, a);
    }
    struct Count {
        std::size_t plain = 0, replay = 0;
    };
    Count rope, kv, att, conv, gdn;
    std::size_t gdn_chunked_replay = 0;
    std::uint32_t rope_range = 0;  // the last RoPE call's replay_positions

private:
    std::optional<hb::Kind> kind_;
};

class BackendGateReplay : public ::testing::TestWithParam<GateParam> {};

// With replay_form on, every trunk forward of the gate scenario (prefill, decode, ragged batches, chunked and
// recurrent GDN, verify with rollback slots, a copy-on-write shared block) stays bit for bit the legacy model,
// and the spy shows the trunk ops really took the replay forms: RoPE, KV write and attention always (no tree
// rows here; the MTP block keeps the plain form), the GDN ring and conv except on chunked steps.
TEST_P(BackendGateReplay, ReplayFormForwardIsBitIdenticalToLegacy) {
    const GateParam& p = GetParam();
    const auto path = halo::test::tiny_dir() / p.file;
    if (!std::filesystem::exists(path)) GTEST_SKIP() << path << " missing";
    const auto nm = halo::model::NormalizedModel::load(path);
    std::unique_ptr<halo::cpu::ThreadPool> pool;
    if (p.threads) pool = std::make_unique<halo::cpu::ThreadPool>(halo::cpu::ThreadPool::default_threads());
    const auto cpu = hb::make_cpu_backend(pool.get());
    ReplaySpy spy(*cpu);
    Qwen35Options opts{p.chunk};
    opts.replay_form = true;
    const Qwen35 nw(nm, spy, opts);
    ASSERT_TRUE(nw.replay_form()) << "Qwen35Options::replay_form = true was not applied";
    const LegacyQwen35 lg(nm, pool.get(), Qwen35Options{p.chunk});
    Gate g(nw, lg);
    run_scenario(g, nw.n_vocab(), nw.has_mtp());
    if (::testing::Test::HasFailure()) return;

    EXPECT_GT(spy.kv.replay, 0u) << "no KV write took the replay form (start_row)";
    EXPECT_GT(spy.att.replay, 0u) << "no attention took the replay form (q_offset_word)";
    EXPECT_GT(spy.rope.replay, 0u) << "no RoPE took the replay form (replay_positions)";
    EXPECT_GT(spy.gdn.replay, 0u) << "no recurrent GDN took the ring replay form (live_word)";
    EXPECT_GT(spy.conv.replay, 0u) << "no conv took the ring replay form (live_word)";
    EXPECT_EQ(spy.gdn_chunked_replay, 0u) << "the chunked GDN has no replay form";
    EXPECT_GT(spy.gdn.plain, 0u) << "the scenario's chunked steps must keep the plain ring";
    // Since slice 3d-ii mtp_forward records the MTP block in the replay forms too (run_scenario's three MTP calls:
    // a catch-up of 2 sequences, then two 1-sequence drafts), so no plain KV write, attention or RoPE is left.
    EXPECT_EQ(spy.rope.plain, 0u) << "every RoPE call, the MTP block's included, must take the replay form";
    EXPECT_EQ(spy.kv.plain, 0u) << "every KV write, the MTP block's included, must take the replay form";
    EXPECT_EQ(spy.att.plain, 0u) << "every attention call, the MTP block's included, must take the replay form";

    // Without the option nothing takes a replay form.
    ReplaySpy plain_spy(*cpu);
    const Qwen35 pl(nm, plain_spy, Qwen35Options{p.chunk});
    ASSERT_FALSE(pl.replay_form());
    Gate g2(pl, lg);
    run_scenario(g2, pl.n_vocab(), pl.has_mtp());
    EXPECT_EQ(plain_spy.kv.replay + plain_spy.att.replay + plain_spy.rope.replay + plain_spy.gdn.replay + plain_spy.conv.replay, 0u)
        << "replay_form off must record only plain forms";
}

INSTANTIATE_TEST_SUITE_P(TinyFiles, BackendGateReplay,
                         ::testing::Values(GateParam{"tiny-f32.gguf", 64, true, Ctor::Backend},
                                           GateParam{"tiny-f32.gguf", 8, false, Ctor::Backend},
                                           GateParam{"tiny-q4_k_m.gguf", 8, true, Ctor::Backend}),
                         param_name);

// The replay forms exist on the CPU and Vulkan backends only (HIP refuses them): any other backend kind is
// refused when the model is built, not at the first forward.
TEST_F(BackendLimits, ReplayFormNeedsTheCpuOrVulkanBackend) {
    Qwen35Options opts;
    opts.replay_form = true;
    for (const hb::Kind k : {hb::Kind::Hip, hb::Kind::HipEmulation}) {
        SCOPED_TRACE(std::string(hb::to_string(k)));
        ReplaySpy be(*cpu_, k);
        try {
            const Qwen35 m(*nm_, be, opts);
            ADD_FAILURE() << "replay_form over a " << hb::to_string(k) << " backend must throw Error(Unsupported)";
        } catch (const halo::Error& e) {
            EXPECT_EQ(e.code(), halo::ErrorCode::Unsupported) << e.what();
        }
        EXPECT_NO_THROW({ const Qwen35 m(*nm_, be, Qwen35Options{}); }) << "without replay_form any backend kind is fine";
    }
    ReplaySpy cpu_be(*cpu_);
    EXPECT_NO_THROW({ const Qwen35 m(*nm_, cpu_be, opts); });
}

// RoPE keeps its plain form when the capacity's indexed cos/sin table would pass the backend's
// Limits::max_rope_replay_table_bytes (a replayable call past Vulkan's 64 MiB cap is Error(Unsupported)); the KV
// write, attention and GDN ring still take their replay forms, and the result is still bit for bit the plain model.
TEST_F(BackendLimits, ReplayFormKeepsThePlainRopePastTheIndexedTableCap) {
    const std::size_t rot = nm_->hparams().rope_dim;
    struct Case {
        const char* name;
        std::uint64_t table_rows;  // the cap, in table rows (0 = no cap)
        bool rope_replay;
    };
    // A 12-token prefill reserves one 16-row block: capacity 16 positions.
    for (const Case c : {Case{"no cap", 0, true}, Case{"cap = capacity", 16, true}, Case{"cap one row short", 15, false}}) {
        SCOPED_TRACE(c.name);
        hb::Limits lim = full_;
        lim.max_rope_replay_table_bytes = c.table_rows * rot * 4;
        ReplaySpy spy(*cpu_);
        LimitedBackend capped(spy, lim);
        Qwen35Options opts;
        opts.replay_form = true;
        const Qwen35 nw(*nm_, capped, opts);
        const Qwen35 pl(*nm_, *cpu_);
        KvPool pn(nw.kv_layout(), 8), pp(pl.kv_layout(), 8), mn(nw.mtp_kv_layout(), 1), mp(pl.mtp_kv_layout(), 1);
        ASSERT_EQ(pn.layout().block_tokens, 16u) << "the capacities above assume 16-row blocks";
        TestSeq qn(pn, mn, nw.gdn_shape(), 1), qp(pp, mp, pl.gdn_shape(), 1);
        Tokens gen(nw.n_vocab());
        const auto t = gen.next(12);
        const std::vector<std::size_t> rows{11};
        StepResult rn, rp;
        nw.forward(std::vector{seq_step(qn, t, rows, LogitsMode::Full, false, 0, GdnPath::Recurrent)}, rn);
        pl.forward(std::vector{seq_step(qp, t, rows, LogitsMode::Full, false, 0, GdnPath::Recurrent)}, rp);
        EXPECT_EQ(spy.rope.replay > 0, c.rope_replay) << "RoPE replay calls " << spy.rope.replay << ", plain " << spy.rope.plain;
        EXPECT_EQ(spy.rope.plain > 0, !c.rope_replay) << "RoPE replay calls " << spy.rope.replay << ", plain " << spy.rope.plain;
        EXPECT_GT(spy.kv.replay, 0u) << "the KV write keeps its replay form whatever the RoPE cap";
        EXPECT_GT(spy.att.replay, 0u) << "attention keeps its replay form whatever the RoPE cap";
        EXPECT_GT(spy.gdn.replay, 0u) << "the GDN ring keeps its replay form whatever the RoPE cap";
        EXPECT_TRUE(halo::test::bitwise(rn.seqs[0].logits, rp.seqs[0].logits, "logits (replay form vs plain model)"));
        for (std::size_t layer = 0; layer < qn.gdn.shape().n_layers; ++layer) {
            EXPECT_TRUE(halo::test::bitwise(qn.gdn.recurrent(layer), qp.gdn.recurrent(layer), "recurrent " + std::to_string(layer)));
        }
    }
}

// next.md step 4 slice 3d-ii: mtp_forward under replay_form reads each sequence's MTP KV length from its own word
// (an MTP row's position is not its KV row: the Speculator drafts at MTP length + 1), and its RoPE range holds every
// position a replay under the same block table can see (capacity + position - length): a 15-row catch-up recorded at
// length 0 / position 1 already covers a later draft at position 16 = the capacity. Argmax, hidden rows and the MTP KV
// rows stay bit for bit the plain model's: that catch-up (one 16-row block), the draft at position 16, a draft that
// grows the table, and a 2-sequence batch of different lengths.
TEST_F(BackendLimits, ReplayFormMtpForwardReadsItsOwnLengthWordAndMatchesThePlainModel) {
    ReplaySpy spy(*cpu_);
    Qwen35Options opts;
    opts.replay_form = true;
    const Qwen35 nw(*nm_, spy, opts);
    const Qwen35 pl(*nm_, *cpu_);
    if (!nw.has_mtp()) GTEST_SKIP() << "the tiny model has no MTP block";
    KvPool pn(nw.kv_layout(), 8), pp(pl.kv_layout(), 8), mn(nw.mtp_kv_layout(), 8), mp(pl.mtp_kv_layout(), 8);
    ASSERT_EQ(mn.layout().block_tokens, 16u) << "the positions below assume 16-row MTP blocks";
    TestSeq an(pn, mn, nw.gdn_shape(), 1), ap(pp, mp, pl.gdn_shape(), 1);
    TestSeq bn(pn, mn, nw.gdn_shape(), 1), bp(pp, mp, pl.gdn_shape(), 1);
    const std::size_t E = nw.n_embd();
    Tokens gen(nw.n_vocab());
    std::uint32_t h_seed = 1;
    const auto hidden = [&](std::size_t rows) {
        std::vector<float> h(rows * E);
        for (float& v : h) {
            h_seed = h_seed * 1664525U + 1013904223U;
            v = static_cast<float>(h_seed >> 8) / static_cast<float>(1U << 24) - 0.5f;
        }
        return h;
    };
    struct Row {
        TestSeq* n;
        TestSeq* p;
        std::vector<std::int32_t> toks;
        std::vector<float> h;
        std::int32_t first_position;
    };
    std::size_t n_call = 0;
    const auto run = [&](std::vector<Row> rows) {
        SCOPED_TRACE("MTP call " + std::to_string(n_call++));
        std::vector<std::vector<std::size_t>> lrows(rows.size());
        std::vector<MtpStep> sn, sp;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            lrows[i] = {rows[i].toks.size() - 1};
            for (const bool replay : {true, false}) {
                MtpStep m;
                m.tokens = rows[i].toks;
                m.hidden = rows[i].h;
                m.kv = replay ? &rows[i].n->mtp_kv : &rows[i].p->mtp_kv;
                m.first_position = rows[i].first_position;
                m.logit_rows = lrows[i];
                m.logits = LogitsMode::Argmax;
                m.want_hidden = true;
                (replay ? sn : sp).push_back(m);
            }
        }
        StepResult rn, rp;
        nw.mtp_forward(sn, rn);
        pl.mtp_forward(sp, rp);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            SCOPED_TRACE("sequence " + std::to_string(i) + ", first position " + std::to_string(rows[i].first_position));
            ASSERT_EQ(rn.seqs[i].argmax.size(), 1u);
            EXPECT_EQ(rn.seqs[i].argmax[0].index, rp.seqs[i].argmax[0].index) << "draft token (replay form vs plain model)";
            EXPECT_TRUE(halo::test::bitwise(std::vector<float>{rn.seqs[i].argmax[0].value}, std::vector<float>{rp.seqs[i].argmax[0].value},
                                            "draft logit"));
            EXPECT_TRUE(halo::test::bitwise(rn.seqs[i].hidden, rp.seqs[i].hidden, "MTP hidden rows"));
            EXPECT_EQ(rows[i].n->mtp_kv.length(), rows[i].p->mtp_kv.length()) << "MTP KV length";
        }
        EXPECT_TRUE(halo::test::bitwise(pool_storage(mn), pool_storage(mp), "MTP KV pool"));
    };
    run({Row{&an, &ap, gen.next(15), hidden(15), 1}});
    ASSERT_EQ(an.mtp_kv.blocks().size(), 1u) << "the 15-row catch-up must fit one block (capacity 16)";
    EXPECT_EQ(spy.rope_range, 17u) << "capacity 16 + (position 1 - length 0): a replay at length 15 ropes position 16";
    run({Row{&an, &ap, gen.next(1), hidden(1), 16}});  // MTP length 15, position 16 = the capacity
    EXPECT_EQ(spy.rope_range, 17u) << "capacity 16 + (position 16 - length 15)";
    run({Row{&an, &ap, gen.next(1), hidden(1), 17}});  // length 16: the table grows to 32 rows
    EXPECT_EQ(spy.rope_range, 33u) << "capacity 32 + (position 17 - length 16)";
    run({Row{&bn, &bp, gen.next(5), hidden(5), 1}, Row{&an, &ap, gen.next(1), hidden(1), 18}});
    EXPECT_EQ(spy.rope_range, 33u) << "the batch's largest capacity + offset (32 + 1; the other sequence: 16 + 1)";
    EXPECT_EQ(spy.rope.plain + spy.kv.plain + spy.att.plain, 0u)
        << "plain forms left: RoPE " << spy.rope.plain << ", KV " << spy.kv.plain << ", attention " << spy.att.plain;
    EXPECT_EQ(spy.kv.replay, 5u) << "one replay-form KV write per sequence per call";
    EXPECT_EQ(spy.att.replay, 5u) << "one replay-form attention per sequence per call";
    EXPECT_EQ(spy.rope.replay, 8u) << "two replay-form RoPE calls (q, k) per call";

    // Past Limits::max_rope_replay_table_bytes the MTP RoPE keeps its plain form (a replayable call there is
    // Vulkan's Error(Unsupported)) while the KV write and attention keep theirs: a 17-row cap holds the catch-up's
    // and the position-16 draft's range (16 + 1) but not the range of a draft that grew the table (32 + 1). Still bit
    // for bit the plain model.
    SCOPED_TRACE("RoPE table capped at 17 rows");
    hb::Limits lim = full_;
    lim.max_rope_replay_table_bytes = std::uint64_t{17} * nm_->hparams().rope_dim * 4;
    ReplaySpy cspy(*cpu_);
    LimitedBackend capped(cspy, lim);
    const Qwen35 cw(*nm_, capped, opts);
    KvPool cn(cw.mtp_kv_layout(), 8), cp(pl.mtp_kv_layout(), 8);
    TestSeq qc(pn, cn, cw.gdn_shape(), 1), qcp(pp, cp, pl.gdn_shape(), 1);
    const auto toks = gen.next(15);
    const auto h = hidden(15);
    const auto draft = gen.next(1), draft2 = gen.next(1);
    const auto hd = hidden(1), hd2 = hidden(1);
    std::size_t rope_replay = 0, rope_plain = 0;
    for (const auto& [t, hh, first] : {std::tuple{std::span<const std::int32_t>(toks), std::span<const float>(h), 1},
                                       std::tuple{std::span<const std::int32_t>(draft), std::span<const float>(hd), 16},
                                       std::tuple{std::span<const std::int32_t>(draft2), std::span<const float>(hd2), 17}}) {
        const std::vector<std::size_t> last{t.size() - 1};
        MtpStep m;
        m.tokens = t;
        m.hidden = hh;
        m.first_position = first;
        m.logit_rows = last;
        m.logits = LogitsMode::Argmax;
        m.want_hidden = true;
        MtpStep mp2 = m;
        m.kv = &qc.mtp_kv;
        mp2.kv = &qcp.mtp_kv;
        StepResult rn, rp;
        cw.mtp_forward(std::vector{m}, rn);
        pl.mtp_forward(std::vector{mp2}, rp);
        EXPECT_EQ(rn.seqs[0].argmax.at(0).index, rp.seqs[0].argmax.at(0).index) << "capped: draft token at position " << first;
        EXPECT_TRUE(halo::test::bitwise(rn.seqs[0].hidden, rp.seqs[0].hidden, "capped: MTP hidden rows"));
        EXPECT_EQ(cspy.rope.replay - rope_replay, first < 17 ? 2u : 0u) << "replay-form RoPE calls at position " << first;
        EXPECT_EQ(cspy.rope.plain - rope_plain, first < 17 ? 0u : 2u) << "plain RoPE calls at position " << first;
        rope_replay = cspy.rope.replay;
        rope_plain = cspy.rope.plain;
    }
    EXPECT_EQ(cspy.kv.replay, 3u) << "the KV write keeps its replay form whatever the RoPE cap";
    EXPECT_EQ(cspy.att.replay, 3u) << "attention keeps its replay form whatever the RoPE cap";
    EXPECT_TRUE(halo::test::bitwise(pool_storage(cn), pool_storage(cp), "capped: MTP KV pool"));
}

// next.md step 4 slice 3e: the draft chain (mtp_draft_chain, the chain half of mtp_draft_chain_verify) under
// replay_form reads each depth's start row / history length from a word holding the sequence's MTP KV length at that
// depth (len0, then len0 + n + d - 2), and one RoPE range (largest capacity + max(position - length, 0)) serves every depth.
// Drafts (index and logit bits), MTP KV lengths and pool rows stay bit for bit the plain model's: a 2-sequence chain
// of different depths (15-row catch-up with k = 3 over two blocks, 5 rows with k = 2), then a 1-row chain of the
// first; past the RoPE table cap only RoPE goes plain.
TEST_F(BackendLimits, ReplayFormDraftChainReadsPerDepthLengthWordsAndMatchesThePlainModel) {
    const std::size_t E = nm_->hparams().n_embd;
    std::uint32_t h_seed = 7;
    const auto hidden = [&](std::size_t rows) {
        std::vector<float> h(rows * E);
        for (float& v : h) {
            h_seed = h_seed * 1664525U + 1013904223U;
            v = static_cast<float>(h_seed >> 8) / static_cast<float>(1U << 24) - 0.5f;
        }
        return h;
    };
    for (const std::uint64_t cap_rows : {std::uint64_t{0}, std::uint64_t{17}}) {
        SCOPED_TRACE(cap_rows == 0 ? "no RoPE table cap" : "RoPE table capped at 17 rows");
        hb::Limits lim = full_;
        lim.max_rope_replay_table_bytes = cap_rows * nm_->hparams().rope_dim * 4;
        ReplaySpy spy(*cpu_);
        LimitedBackend capped(spy, lim);
        Qwen35Options opts;
        opts.replay_form = true;
        const Qwen35 nw(*nm_, capped, opts);
        const Qwen35 pl(*nm_, *cpu_);
        if (!nw.has_mtp()) GTEST_SKIP() << "the tiny model has no MTP block";
        KvPool pn(nw.kv_layout(), 8), pp(pl.kv_layout(), 8), mn(nw.mtp_kv_layout(), 8), mp(pl.mtp_kv_layout(), 8);
        ASSERT_EQ(mn.layout().block_tokens, 16u) << "the capacities below assume 16-row MTP blocks";
        TestSeq an(pn, mn, nw.gdn_shape(), 1), ap(pp, mp, pl.gdn_shape(), 1);
        TestSeq bn(pn, mn, nw.gdn_shape(), 1), bp(pp, mp, pl.gdn_shape(), 1);
        Tokens gen(nw.n_vocab());
        struct Row {
            TestSeq* n;
            TestSeq* p;
            std::vector<std::int32_t> toks;
            std::vector<float> h;
            std::int32_t first_position;
            std::size_t k;
        };
        std::size_t n_call = 0;
        const auto chain = [&](const std::vector<Row>& rows) {
            SCOPED_TRACE("chain " + std::to_string(n_call++));
            std::vector<MtpStep> sn, sp;
            std::vector<std::size_t> ks;
            for (const Row& r : rows) {
                for (const bool replay : {true, false}) {
                    MtpStep m;
                    m.tokens = r.toks;
                    m.hidden = r.h;
                    m.kv = replay ? &r.n->mtp_kv : &r.p->mtp_kv;
                    m.first_position = r.first_position;
                    (replay ? sn : sp).push_back(m);
                }
                ks.push_back(r.k);
            }
            StepResult rn, rp;
            nw.mtp_draft_chain(sn, ks, rn);
            pl.mtp_draft_chain(sp, ks, rp);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                SCOPED_TRACE("sequence " + std::to_string(i) + ", k = " + std::to_string(rows[i].k));
                ASSERT_EQ(rn.seqs[i].argmax.size(), rows[i].k) << "one draft per depth";
                ASSERT_EQ(rp.seqs[i].argmax.size(), rows[i].k) << "one draft per depth (plain model)";
                for (std::size_t d = 0; d < rows[i].k; ++d) {
                    EXPECT_EQ(rn.seqs[i].argmax[d].index, rp.seqs[i].argmax[d].index) << "depth " << d + 1 << " draft token";
                    EXPECT_TRUE(halo::test::bitwise(std::vector<float>{rn.seqs[i].argmax[d].value},
                                                    std::vector<float>{rp.seqs[i].argmax[d].value},
                                                    "depth " + std::to_string(d + 1) + " draft logit"));
                }
                EXPECT_EQ(rows[i].n->mtp_kv.length(), rows[i].p->mtp_kv.length()) << "MTP KV length";
            }
            EXPECT_TRUE(halo::test::bitwise(pool_storage(mn), pool_storage(mp), "MTP KV pool"));
        };
        // a: 15 rows + 2 deeper drafts = 17 rows (capacity 32, offset 1); b: 5 + 1 = 6 rows (capacity 16, offset 1).
        // Depths: 1 (a, b), 2 (a, b), 3 (a): five KV writes / attention calls, two RoPE calls per depth.
        chain({Row{&an, &ap, gen.next(15), hidden(15), 1, 3}, Row{&bn, &bp, gen.next(5), hidden(5), 1, 2}});
        ASSERT_EQ(an.mtp_kv.length(), 17u) << "15 teacher-forced rows + depths 2 and 3";
        ASSERT_EQ(bn.mtp_kv.length(), 6u) << "5 teacher-forced rows + depth 2";
        EXPECT_EQ(spy.kv.replay, 5u) << "one replay-form KV write per participant per depth";
        EXPECT_EQ(spy.att.replay, 5u) << "one replay-form attention per participant per depth";
        if (cap_rows == 0) {
            EXPECT_EQ(spy.rope.replay, 6u) << "two replay-form RoPE calls (q, k) per depth";
            EXPECT_EQ(spy.rope_range, 33u) << "the batch's largest capacity 32 + (position 1 - length 0)";
        } else {
            EXPECT_EQ(spy.rope.plain, 6u) << "range 33 is past the 17-row cap: plain RoPE at every depth";
        }
        // a again, one row at the Speculator's position (MTP length 17 + 1), k = 2: 18 rows, capacity 32.
        chain({Row{&an, &ap, gen.next(1), hidden(1), 18, 2}});
        EXPECT_EQ(spy.kv.replay, 7u) << "two more replay-form KV writes (depths 1, 2)";
        EXPECT_EQ(spy.att.replay, 7u) << "two more replay-form attention calls";
        if (cap_rows == 0) EXPECT_EQ(spy.rope_range, 33u) << "capacity 32 + (position 18 - length 17)";
        EXPECT_EQ(spy.kv.plain + spy.att.plain, 0u) << "plain KV writes " << spy.kv.plain << ", attention " << spy.att.plain;
        EXPECT_EQ(cap_rows == 0 ? spy.rope.plain : spy.rope.replay, 0u)
            << "RoPE forms: replay " << spy.rope.replay << ", plain " << spy.rope.plain;
    }
}

// next.md step 4 slice 3b: a kept decode recording replays by rewriting the words the replay forms read, so
// replay_decode without replay_form is refused when the model is built.
TEST_F(BackendLimits, ReplayDecodeNeedsTheReplayForm) {
    Qwen35Options opts;
    opts.replay_decode = true;
    try {
        const Qwen35 m(*nm_, *cpu_, opts);
        ADD_FAILURE() << "replay_decode without replay_form must throw Error(Api)";
    } catch (const halo::Error& e) {
        EXPECT_EQ(e.code(), halo::ErrorCode::Api) << e.what();
    }
    opts.replay_form = true;
    const Qwen35 m(*nm_, *cpu_, opts);
    EXPECT_TRUE(m.replay_decode()) << "replay_form + replay_decode was not applied";
    EXPECT_FALSE(Qwen35(*nm_, *cpu_, Qwen35Options{}).replay_decode()) << "replay_decode must default to off";
}

// CPU streams never replay: with replay_decode every plain decode step records into the kept stream again
// (recycled buffers, fixed words), and tokens, argmax values, StepResult::cost and the GDN state stay bit for bit
// the plain model's, across block-table growth and an interleaved want_hidden decode step (its hidden row too).
TEST_F(BackendLimits, ReplayDecodeOnTheCpuRecordsEveryStepAndMatchesThePlainModel) {
    Qwen35Options opts;
    opts.replay_form = true;
    opts.replay_decode = true;
    const Qwen35 nw(*nm_, *cpu_, opts);
    const Qwen35 pl(*nm_, *cpu_);
    KvPool pn(nw.kv_layout(), 8), pp(pl.kv_layout(), 8), mn(nw.mtp_kv_layout(), 1), mp(pl.mtp_kv_layout(), 1);
    std::size_t decode_steps = 0;
    {
        TestSeq qn(pn, mn, nw.gdn_shape(), 3), qp(pp, mp, pl.gdn_shape(), 3);
        struct Drop {  // the kept recording binds qn: drop it before qn goes, even on an early return
            const Qwen35& m;
            ~Drop() { m.drop_replays(); }
        } const drop{nw};
        Tokens gen(nw.n_vocab());
        const auto prompt = gen.next(5);
        const std::vector<std::size_t> last{4}, row0{0};
        StepResult rn, rp;
        nw.forward(std::vector{seq_step(qn, prompt, last, LogitsMode::Argmax)}, rn);
        pl.forward(std::vector{seq_step(qp, prompt, last, LogitsMode::Argmax)}, rp);
        std::int32_t tok = rp.seqs.at(0).argmax.at(0).index;
        for (std::size_t i = 0; i < 24; ++i) {  // 5 + 24 rows: the block table grows from 1 to 2 blocks
            SCOPED_TRACE("decode step " + std::to_string(i) + " at length " + std::to_string(qp.kv.length()));
            const std::array<std::int32_t, 1> t{tok};
            // Step 12 wants the hidden too: since slice 3d-i that is a kept shape as well, so it records into the
            // kept stream like every other step here (CPU streams always record; the Vulkan test
            // VulkanSpec.ReplayedDecodeStepsAreBitwiseThePlainForward checks it re-records instead of replaying).
            const bool hidden = i == 12;
            nw.forward(std::vector{seq_step(qn, t, row0, LogitsMode::Argmax, hidden)}, rn);
            pl.forward(std::vector{seq_step(qp, t, row0, LogitsMode::Argmax, hidden)}, rp);
            ++decode_steps;
            if (hidden) {
                EXPECT_TRUE(halo::test::bitwise(rn.seqs.at(0).hidden, rp.seqs.at(0).hidden, "want_hidden decode row"));
            }
            const auto& a = rn.seqs.at(0).argmax.at(0);
            const auto& b = rp.seqs.at(0).argmax.at(0);
            ASSERT_EQ(a.index, b.index) << "argmax token, replay_decode vs plain";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(a.value), std::bit_cast<std::uint32_t>(b.value))
                << "argmax logit bits, replay_decode " << a.value << " vs plain " << b.value;
            EXPECT_EQ(rn.cost.total(), rp.cost.total()) << "StepResult::cost";
            EXPECT_EQ(rn.cost.kv_bytes, rp.cost.kv_bytes) << "StepResult::cost.kv_bytes";
            EXPECT_EQ(rn.cost.activation_bytes, rp.cost.activation_bytes) << "StepResult::cost.activation_bytes";
            EXPECT_EQ(rn.cost.weight_passes, rp.cost.weight_passes) << "StepResult::cost.weight_passes";
            tok = b.index;
        }
        EXPECT_EQ(qn.kv.length(), qp.kv.length());
        EXPECT_EQ(qn.gdn.live(), qp.gdn.live()) << "GDN ring live slot";
        for (std::size_t layer = 0; layer < qn.gdn.shape().n_layers; ++layer) {
            EXPECT_TRUE(halo::test::bitwise(qn.gdn.recurrent(layer), qp.gdn.recurrent(layer), "recurrent " + std::to_string(layer)));
        }
    }
    const halo::models::ReplayStats st = nw.replay_stats();
    EXPECT_EQ(st.replayed, 0u) << "the CPU backend's streams never replay";
    EXPECT_EQ(st.recorded, decode_steps) << "every plain decode step records into the kept stream on the CPU";
    EXPECT_EQ(pl.replay_stats().recorded, 0u) << "replay_decode off keeps nothing";
}

// next.md step 4 slice 3d-ii-b on the CPU: per-depth MTP draft steps (one sequence, host hidden, one Argmax row) go
// through the kept MTP recording, which on the CPU records every step (its streams never replay) and must match the
// plain model bit for bit: a 3-row catch-up, one-row drafts at MTP length + 1 that grow the block table, rollbacks,
// and a Full-logits step that takes the plain path. The hidden rows reach the device through a step import there.
TEST_F(BackendLimits, ReplayDecodeOnTheCpuRecordsEveryMtpStepAndMatchesThePlainModel) {
    Qwen35Options opts;
    opts.replay_form = true;
    opts.replay_decode = true;
    const Qwen35 nw(*nm_, *cpu_, opts);
    const Qwen35 pl(*nm_, *cpu_);
    if (!nw.has_mtp()) GTEST_SKIP() << "the tiny model has no MTP block";
    KvPool pn(nw.kv_layout(), 1), pp(pl.kv_layout(), 1), mn(nw.mtp_kv_layout(), 4), mp(pl.mtp_kv_layout(), 4);
    const std::size_t E = nw.n_embd();
    std::size_t kept_steps = 0;
    {
        TestSeq qn(pn, mn, nw.gdn_shape(), 1), qp(pp, mp, pl.gdn_shape(), 1);
        struct Drop {  // the kept recording binds qn's MTP KV: drop it before qn goes, even on an early return
            const Qwen35& m;
            ~Drop() { m.drop_replays(); }
        } const drop{nw};
        Tokens gen(nw.n_vocab());
        for (std::size_t i = 0; i < 30; ++i) {  // ~20 MTP rows: the table grows from 1 to 2 blocks
            const std::size_t rows = i == 0 ? 3 : 1;
            const bool full = i == 9;
            SCOPED_TRACE("MTP step " + std::to_string(i) + " at MTP length " + std::to_string(qp.mtp_kv.length()));
            const auto toks = gen.next(rows);
            std::vector<float> h(rows * E);
            for (std::size_t x = 0; x < h.size(); ++x) h[x] = std::sin(0.11f * static_cast<float>(x) + static_cast<float>(i));
            const std::vector<std::size_t> lrow{rows - 1};
            StepResult rn, rp;
            for (const bool replay : {true, false}) {
                MtpStep m;
                m.tokens = toks;
                m.hidden = h;
                m.kv = replay ? &qn.mtp_kv : &qp.mtp_kv;
                m.first_position = static_cast<std::int32_t>(m.kv->length() + 1);
                m.logit_rows = lrow;
                m.logits = full ? LogitsMode::Full : LogitsMode::Argmax;
                m.want_hidden = i % 4 != 3;
                (replay ? nw : pl).mtp_forward(std::vector{m}, replay ? rn : rp);
            }
            kept_steps += full ? 0 : 1;
            const auto& a = rn.seqs.at(0).argmax.at(0);
            const auto& b = rp.seqs.at(0).argmax.at(0);
            ASSERT_EQ(a.index, b.index) << "MTP argmax token, replay_decode vs plain";
            EXPECT_EQ(std::bit_cast<std::uint32_t>(a.value), std::bit_cast<std::uint32_t>(b.value))
                << "MTP argmax logit bits, replay_decode " << a.value << " vs plain " << b.value;
            EXPECT_TRUE(halo::test::bitwise(rn.seqs[0].hidden, rp.seqs[0].hidden, "MTP want_hidden rows"));
            EXPECT_EQ(rn.cost.total(), rp.cost.total()) << "StepResult::cost";
            EXPECT_EQ(rn.cost.kv_bytes, rp.cost.kv_bytes) << "StepResult::cost.kv_bytes";
            EXPECT_EQ(rn.cost.activation_bytes, rp.cost.activation_bytes) << "StepResult::cost.activation_bytes";
            ASSERT_EQ(qn.mtp_kv.length(), qp.mtp_kv.length()) << "MTP KV length";
            if (i % 3 == 2) {  // a rejected draft: roll the MTP KV back one row
                qn.mtp_kv.truncate(qn.mtp_kv.length() - 1);
                qp.mtp_kv.truncate(qp.mtp_kv.length() - 1);
            }
        }
        EXPECT_GT(qn.mtp_kv.blocks().size(), 1u) << "the steps above should grow the MTP block table";
        EXPECT_TRUE(halo::test::bitwise(mn.read_all(), mp.read_all(), "MTP KV pool image"));
    }
    const halo::models::ReplayStats st = nw.replay_stats();
    EXPECT_EQ(st.mtp_replayed, 0u) << "the CPU backend's streams never replay";
    EXPECT_EQ(st.mtp_recorded, kept_steps) << "every kept-shape MTP step records into the kept MTP stream on the CPU";
    EXPECT_FALSE(st.mtp_kept) << "drop_replays() frees the kept MTP recording";
    EXPECT_EQ(st.recorded, 0u) << "no trunk forward ran";
    EXPECT_EQ(pl.replay_stats().mtp_recorded, 0u) << "replay_decode off keeps nothing";
}

}  // namespace
