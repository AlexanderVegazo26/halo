// ADR-001 §6.3 "forward over X == forward over CPU" for X = Vulkan (lavapipe, WS-F2 V5): the one
// models::Qwen35 forward composed over the Vulkan backend against the same forward over the CPU
// backend, on every tiny-*.gguf whose tensor types the Vulkan backend implements. Verified on
// lavapipe only (DECISIONS D-001).
//
// Two sides, each with its own KV pools (filled with a sentinel), sequences and GDN states, run
// the same operation sequence (the §6.2 fixture's dimensions): a 70-token prefill crossing the
// GDN chunk (64) and KV block (16) boundaries; decode; a ragged S = 3 batch mixing prefill and
// decode; a K = 3 verify with state slots followed by commit_rows_kept(3, 2) and truncate; a
// decode after the rollback; an MTP step. Logits modes Full, Argmax and None. GDN path: first
// Recurrent on both sides (GdnPath::Recurrent), then Chunked (GdnPath::Auto, which both
// backends resolve to Chunked for slot-free multi-row steps; asserted).
//
// Pass condition (ADR §6.3 mode (b)), fixed BEFORE the first measurement:
//   - every compared fp32 tensor: relative L2 error ||vk - cpu||_2 / ||cpu||_2 <= tau = 1e-4.
//     Compared after every call: per-layer inputs (capture_layer_inputs), hidden rows, full
//     logits rows, the whole KV pool storage of both pools (sentinel positions must match
//     exactly, i.e. both sides wrote the same rows), and every GDN layer's live recurrent and
//     conv state plus the whole ring slab (every physical slot, ADR-001 §5.3).
//     Derivation: the Vulkan kernels are within ~1e2 u (u = 2^-24, ~6e-6 relative) of the CPU
//     op per op (a-priori bounds, tests/unit/vulkan; observed 1e-3..1e-1 of those bounds). A
//     forward of the tiny model is ~9 layers x ~15 ops; rounding differences propagate through
//     norms (scale-invariant) and non-expansive mixers, so they add as a random walk:
//     sqrt(135) x 6e-6 ~ 7e-5 -> tau = 1e-4. (The worst-case linear sum, ~8e-4, would be too
//     loose to see a small systematic error; the check is a model, and a 1e-4 miss is a
//     finding to investigate, never a tolerance to widen.)
//   - argmax: the same token for every requested row, unless the CPU's top-2 logit margin is
//     within 1e-3 x max|logit| (a near-tie; only decidable for Full rows) — near-ties are
//     printed. Argmax-mode rows must always match.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "backend/vulkan_adapter.h"
#include "halo/backend/backend.h"
#include "halo/backends/vulkan/context.h"
#include "halo/core/error.h"
#include "halo/models/qwen35.h"
#include "models/tiny_golden.h"
#include "vulkan/vk_test_util.h"

namespace hb = halo::backend;
namespace hm = halo::models;
using halo::kv_cache::KvPool;
using halo::test::bitwise;
using halo::test::TestSeq;
using halo::vulkan::test::op_timings_profile;
using halo::vulkan::test::Profile;

namespace {

constexpr double k_tau = 1e-4;
constexpr float k_sentinel = -7.25f;
constexpr std::size_t k_blocks = 64;
constexpr std::size_t k_slots = 4;

/// Weight types the Vulkan backend implements (vulkan::matvec_row_bytes).
/// constexpr: a std::set here was built during static init, where a throw can't be caught.
constexpr std::array k_vk_types{halo::DType::F32,    halo::DType::Q8_0, halo::DType::Q4_K,
                                halo::DType::Q5_K,   halo::DType::Q6_K, halo::DType::IQ4_XS,
                                halo::DType::IQ4_NL, halo::DType::Q3_K, halo::DType::IQ3_S};

/// The first matrix / embedding type the Vulkan backend does not implement, or empty.
std::string unsupported_type(const halo::model::NormalizedModel& m) {
    std::vector<const halo::model::WeightRef*> w{&m.token_embd(), &m.output()};
    auto layer = [&](const halo::model::LayerWeights& l) {
        for (const auto* r : {&l.ffn_gate, &l.ffn_up, &l.ffn_down}) w.push_back(r);
        if (l.kind == halo::model::LayerKind::FullAttention) {
            for (const auto* r : {&l.attn.q, &l.attn.k, &l.attn.v, &l.attn.output}) w.push_back(r);
        } else {
            for (const auto* r : {&l.gdn.qkv, &l.gdn.gate, &l.gdn.beta, &l.gdn.alpha, &l.gdn.out}) w.push_back(r);
        }
    };
    for (const auto& l : m.layers()) layer(l);
    if (const auto* mtp = m.mtp()) {
        layer(mtp->block);
        for (const auto* r : {&mtp->eh_proj, &mtp->embedding, &mtp->lm_head}) w.push_back(r);
    }
    for (const auto* r : w) {
        if (r->present() && !std::ranges::contains(k_vk_types, r->type())) return std::string(halo::traits(r->type()).name) + " (" + std::string(r->name()) + ")";
    }
    return {};
}

double rel_l2(std::span<const float> vk, std::span<const float> cpu) {
    double e = 0, n = 0;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        const double d = double(vk[i]) - double(cpu[i]);
        e += d * d;
        n += double(cpu[i]) * double(cpu[i]);
    }
    if (!std::isfinite(e)) return 1e300;
    return n == 0 ? (e == 0 ? 0 : 1e300) : std::sqrt(e / n);
}

/// One side: a backend, the model over it, pools and sequences.
struct Side {
    std::unique_ptr<hb::Backend> be;
    std::unique_ptr<hm::Qwen35> model;
    std::unique_ptr<KvPool> kv_pool, mtp_pool;
    std::vector<std::unique_ptr<TestSeq>> seqs;

    /// kv: the element format of both KV pools (the engine gives the trunk and MTP pools the same one). F16 / Q8
    /// pools are device-resident with no host image, so they get no sentinel fill and cannot be read back.
    Side(std::unique_ptr<hb::Backend> b, const halo::model::NormalizedModel& nm, hb::KvType kv = hb::KvType::F32)
        : be(std::move(b)) {
        model = std::make_unique<hm::Qwen35>(nm, *be);
        auto kl = model->kv_layout(), ml = model->mtp_kv_layout();
        kl.type = ml.type = kv;
        kv_pool = std::make_unique<KvPool>(kl, k_blocks);
        mtp_pool = std::make_unique<KvPool>(ml, k_blocks);
        if (kv == hb::KvType::F32) {
            for (KvPool* p : {kv_pool.get(), mtp_pool.get()}) {
                std::fill_n(p->k_rows(0, 0), p->total_blocks() * p->layout().block_floats(), k_sentinel);
            }
        }
        for (std::size_t i = 0; i < 3; ++i) seqs.push_back(std::make_unique<TestSeq>(*kv_pool, *mtp_pool, model->gdn_shape(), k_slots));
    }
};

/// Worst relative L2 over the whole run (printed at the end).
struct Worst {
    double v = 0;
    std::string where;
    void add(double r, const std::string& w) {
        if (r > v) {
            v = r;
            where = w;
        }
    }
};

class Diff {
public:
    /// tau: the relative L2 bound (k_tau for the fp32 forward); near-ties are margins within 10 tau x max|logit|.
    Diff(Side& vk, Side& cpu, hm::GdnPath path, double tau = k_tau) : vk_(vk), cpu_(cpu), path_(path), tau_(tau) {}

    /// make(Side&) -> steps over that side's sequences; runs both and compares everything.
    template <class Make>
    std::vector<hm::GdnPath> forward(const std::string& what, Make&& make, bool capture = false) {
        SCOPED_TRACE(what);
        std::vector<hm::SeqStep> sv = make(vk_), sc = make(cpu_);
        for (auto* s : {&sv, &sc})
            for (auto& st : *s)
                if (st.gdn_path == hm::GdnPath::Auto && path_ == hm::GdnPath::Recurrent) st.gdn_path = hm::GdnPath::Recurrent;
        hm::StepResult rv, rc;
        const hm::ForwardOptions opts{.capture_layer_inputs = capture};
        vk_.model->forward(sv, rv, opts);
        cpu_.model->forward(sc, rc, opts);
        EXPECT_EQ(rv.gdn_paths, rc.gdn_paths) << what;
        compare_results(what, rv, rc, sc);
        compare_state(what);
        return rc.gdn_paths;
    }

    void mtp(const std::string& what, const std::vector<std::int32_t>& tokens, const std::vector<float>& hidden_vk,
             const std::vector<float>& hidden_cpu, std::size_t seq, std::int32_t first_pos) {
        SCOPED_TRACE(what);
        const std::vector<std::size_t> rows{0};
        auto step = [&](Side& s, const std::vector<float>& h) {
            return std::vector<hm::MtpStep>{hm::MtpStep{tokens, h, &s.seqs[seq]->mtp_kv, first_pos, rows, hm::LogitsMode::Full, true}};
        };
        const auto sv = step(vk_, hidden_vk), sc = step(cpu_, hidden_cpu);
        hm::StepResult rv, rc;
        vk_.model->mtp_forward(sv, rv);
        cpu_.model->mtp_forward(sc, rc);
        std::vector<hm::SeqStep> fake(1);
        fake[0].logit_rows = rows;
        fake[0].logits = hm::LogitsMode::Full;
        compare_results(what, rv, rc, fake);
        if (pools_readable()) check("mtp pool", rel_l2_masked(pool_image(*vk_.mtp_pool), pool_image(*cpu_.mtp_pool)));
    }

    /// The same host-side state operation on both sides.
    void both(const std::function<void(Side&)>& f) {
        f(vk_);
        f(cpu_);
    }

    [[nodiscard]] const Worst& worst() const { return worst_; }
    std::size_t near_ties = 0;

private:
    static std::vector<float> pool_image(const KvPool& p) { return p.read_all(); }  // downloads on the Vulkan side
    /// fp16 / q8 pools have no read-back (KvPool::read_all throws): their effect is checked through the outputs.
    [[nodiscard]] bool pools_readable() const { return vk_.kv_pool->layout().type == hb::KvType::F32; }

    /// Sentinel positions must match exactly; relative L2 over the written ones.
    double rel_l2_masked(std::span<const float> vk, std::span<const float> cpu) {
        std::vector<float> a, b;
        std::size_t mismatched = 0;
        for (std::size_t i = 0; i < cpu.size(); ++i) {
            const bool sc = std::bit_cast<std::uint32_t>(cpu[i]) == std::bit_cast<std::uint32_t>(k_sentinel);
            const bool sv = std::bit_cast<std::uint32_t>(vk[i]) == std::bit_cast<std::uint32_t>(k_sentinel);
            if (sc != sv) ++mismatched;
            if (!sc) {
                a.push_back(vk[i]);
                b.push_back(cpu[i]);
            }
        }
        EXPECT_EQ(mismatched, 0u) << "KV rows written on one side only";
        return rel_l2(a, b);
    }

    void check(const std::string& what, double r) {
        worst_.add(r, what);
        EXPECT_LE(r, tau_) << what << ": relative L2 " << r << " (tau " << tau_ << ")";
    }

    void compare_results(const std::string& what, const hm::StepResult& rv, const hm::StepResult& rc,
                         const std::vector<hm::SeqStep>& steps) {
        ASSERT_EQ(rv.seqs.size(), rc.seqs.size());
        ASSERT_EQ(rv.layer_inputs.size(), rc.layer_inputs.size());
        for (std::size_t l = 0; l < rc.layer_inputs.size(); ++l) {
            check(what + " layer " + std::to_string(l) + " input", rel_l2(rv.layer_inputs[l], rc.layer_inputs[l]));
        }
        for (std::size_t s = 0; s < rc.seqs.size(); ++s) {
            const hm::SeqOutput& v = rv.seqs[s];
            const hm::SeqOutput& c = rc.seqs[s];
            ASSERT_EQ(v.hidden.size(), c.hidden.size());
            if (!c.hidden.empty()) check(what + " seq " + std::to_string(s) + " hidden", rel_l2(v.hidden, c.hidden));
            ASSERT_EQ(v.logits.size(), c.logits.size());
            ASSERT_EQ(v.argmax.size(), c.argmax.size());
            const std::size_t nvoc = vk_.model->n_vocab();
            for (std::size_t j = 0; j < c.argmax.size(); ++j) {
                const std::string row = what + " seq " + std::to_string(s) + " row " + std::to_string(j);
                if (!c.logits.empty()) {
                    const std::span<const float> lc(c.logits.data() + j * nvoc, nvoc), lv(v.logits.data() + j * nvoc, nvoc);
                    check(row + " logits", rel_l2(lv, lc));
                }
                if (v.argmax[j].index == c.argmax[j].index) continue;
                bool near_tie = false;
                if (!c.logits.empty()) {
                    std::vector<float> l(c.logits.begin() + static_cast<std::ptrdiff_t>(j * nvoc),
                                         c.logits.begin() + static_cast<std::ptrdiff_t>((j + 1) * nvoc));
                    std::partial_sort(l.begin(), l.begin() + 2, l.end(), std::greater<>());
                    double mx = 0;
                    for (float x : l) mx = std::max(mx, std::abs(double(x)));
                    near_tie = double(l[0]) - double(l[1]) <= 10 * tau_ * mx;
                }
                if (near_tie) {
                    ++near_ties;
                    std::cout << "[vk-forward] near-tie " << row << ": vk " << v.argmax[j].index << " cpu " << c.argmax[j].index << "\n";
                } else {
                    ADD_FAILURE() << row << ": vk token " << v.argmax[j].index << " != cpu token " << c.argmax[j].index
                                  << (steps[s].logits == hm::LogitsMode::Full ? "" : " (argmax-only row)");
                }
            }
        }
    }

    void compare_state(const std::string& what) {
        if (pools_readable()) check(what + " trunk KV pool", rel_l2_masked(pool_image(*vk_.kv_pool), pool_image(*cpu_.kv_pool)));
        const auto shape = vk_.model->gdn_shape();
        for (std::size_t si = 0; si < vk_.seqs.size(); ++si) {
            auto& gv = vk_.seqs[si]->gdn;
            auto& gc = cpu_.seqs[si]->gdn;
            EXPECT_EQ(vk_.seqs[si]->kv.length(), cpu_.seqs[si]->kv.length());
            EXPECT_EQ(gv.live(), gc.live()) << what << " seq " << si << " ring live";
            // The Vulkan slab is device-resident: refresh its host mirror, then compare the
            // whole ring (live state + every physical slot, ADR-001 §5.3).
            gv.pull();
            const std::size_t p = gv.ring_size();
            for (std::size_t l = 0; l < shape.n_layers; ++l) {
                const std::string pr = what + " seq " + std::to_string(si) + " gdn layer " + std::to_string(l);
                check(pr + " recurrent", rel_l2(gv.recurrent(l), gc.recurrent(l)));
                const auto cv = gv.conv(l), cc = gc.conv(l);
                check(pr + " conv", rel_l2(std::span<const float>(cv.data(), cv.rows() * cv.cols()),
                                           std::span<const float>(cc.data(), cc.rows() * cc.cols())));
                check(pr + " recurrent ring", rel_l2(gv.slab().subspan(l * p * shape.recurrent_floats(),
                                                                       p * shape.recurrent_floats()),
                                                       gc.slab().subspan(l * p * shape.recurrent_floats(),
                                                                         p * shape.recurrent_floats())));
                const std::size_t cb = shape.n_layers * p * shape.recurrent_floats() + l * p * shape.conv_floats();
                check(pr + " conv ring", rel_l2(gv.slab().subspan(cb, p * shape.conv_floats()),
                                                gc.slab().subspan(cb, p * shape.conv_floats())));
            }
        }
    }

    Side& vk_;
    Side& cpu_;
    hm::GdnPath path_;
    double tau_;
    Worst worst_;
};

std::vector<std::int32_t> tokens(std::size_t n, std::size_t vocab, std::uint32_t seed) {
    std::vector<std::int32_t> t(n);
    std::uint32_t x = seed * 2654435761u + 12345u;
    for (auto& v : t) {
        x = x * 1664525u + 1013904223u;
        v = static_cast<std::int32_t>((x >> 8) % vocab);
    }
    return t;
}

struct Case {
    std::string file;
    hm::GdnPath path;
};

void PrintTo(const Case& c, std::ostream* os) { *os << c.file << (c.path == hm::GdnPath::Recurrent ? " recurrent" : " chunked"); }

class VulkanForward : public ::testing::TestWithParam<Case> {};

struct KvCase {
    std::string file;
    hm::GdnPath path;
    hb::KvType kv;
};

void PrintTo(const KvCase& c, std::ostream* os) {
    *os << c.file << (c.path == hm::GdnPath::Recurrent ? " recurrent " : " chunked ") << hb::to_string(c.kv);
}

class VulkanKvQuantForward : public ::testing::TestWithParam<KvCase> {};
class VulkanCoopmatForward : public ::testing::TestWithParam<Case> {};

/// A Vulkan context with the cooperative-matrix prefill GEMM explicitly on or off (never the env), and push
/// descriptors as `push_descriptors` says (nullopt: HALO_VK_PUSH_DESCRIPTORS).
std::shared_ptr<halo::vulkan::Context> vk_context(bool coopmat, std::optional<bool> push_descriptors = std::nullopt) {
    halo::vulkan::ContextOptions o;
    o.coopmat = coopmat;
    o.push_descriptors = push_descriptors;
    return halo::vulkan::Context::create(o);
}

/// The ADR §6.3 operation sequence on both sides, every result and state compared within `tau`.
void run_scenario(Side& vk, Side& cpu, const Case& c, double tau, const char* label) {
    const std::size_t V = vk.model->n_vocab();
    Diff d(vk, cpu, c.path, tau);
    const bool chunked = c.path != hm::GdnPath::Recurrent;

    // 1. Prefill 70 rows on seq 0 (GDN chunk 64 + partial, KV blocks of 16 + partial).
    const auto t0 = tokens(70, V, 1);
    const std::vector<std::size_t> last{69};
    const auto paths = d.forward("prefill 70", [&](Side& s) {
        std::vector<hm::SeqStep> st{hm::SeqStep{t0, {}, &s.seqs[0]->kv, &s.seqs[0]->gdn, last, hm::LogitsMode::Full, true, 0,
                                                hm::GdnPath::Auto}};
        st[0].prefill = true;  // prompt rows: the only forward HALO_COOPMAT's GEMM may serve
        return st;
    }, /*capture=*/true);
    ASSERT_EQ(paths.size(), 1u);
    EXPECT_EQ(paths[0], chunked ? hm::GdnPath::Chunked : hm::GdnPath::Recurrent) << "the prefill ran the intended GDN form";

    // 2. Decode 3 tokens.
    for (int i = 0; i < 3; ++i) {
        const auto t = tokens(1, V, 10 + i);
        const std::vector<std::size_t> r0{0};
        d.forward("decode " + std::to_string(i), [&](Side& s) {
            return std::vector<hm::SeqStep>{hm::SeqStep{t, {}, &s.seqs[0]->kv, &s.seqs[0]->gdn, r0, hm::LogitsMode::Argmax, false, 0,
                                                        hm::GdnPath::Auto}};
        });
    }

    // 3. Ragged S = 3: prefill 20 (no logits), decode 1 (Full), prefill 5 (Argmax rows 0, 4).
    const auto ta = tokens(20, V, 20), tb = tokens(1, V, 21), tc = tokens(5, V, 22);
    const std::vector<std::size_t> none{}, r0{0}, r04{0, 4};
    d.forward("ragged S=3", [&](Side& s) {
        return std::vector<hm::SeqStep>{
            hm::SeqStep{ta, {}, &s.seqs[1]->kv, &s.seqs[1]->gdn, none, hm::LogitsMode::None, false, 0, hm::GdnPath::Auto},
            hm::SeqStep{tb, {}, &s.seqs[0]->kv, &s.seqs[0]->gdn, r0, hm::LogitsMode::Full, false, 0, hm::GdnPath::Auto},
            hm::SeqStep{tc, {}, &s.seqs[2]->kv, &s.seqs[2]->gdn, r04, hm::LogitsMode::Argmax, false, 0, hm::GdnPath::Auto}};
    });

    // 4. Verify K = 3 with slots (the recurrent path on both), keep 2 rows.
    const auto tv = tokens(3, V, 30);
    const std::vector<std::size_t> all3{0, 1, 2};
    std::size_t len0 = 0;
    d.both([&](Side& s) { len0 = s.seqs[0]->kv.length(); });
    d.forward("verify K=3", [&](Side& s) {
        return std::vector<hm::SeqStep>{hm::SeqStep{tv, {}, &s.seqs[0]->kv, &s.seqs[0]->gdn, all3, hm::LogitsMode::Full, false, 3,
                                                    hm::GdnPath::Auto}};
    });
    d.both([&](Side& s) {
        s.seqs[0]->kv.truncate(len0 + 2);
        s.seqs[0]->gdn.commit_rows_kept(3, 2);
    });

    // 5. Decode after the rollback (hidden kept for the MTP step).
    const auto td = tokens(1, V, 40);
    std::vector<float> hv_, hc_;
    {
        const std::vector<std::size_t> rr{0};
        hm::StepResult rv, rc;
        std::vector<hm::SeqStep> sv{hm::SeqStep{td, {}, &vk.seqs[0]->kv, &vk.seqs[0]->gdn, rr, hm::LogitsMode::Full, true, 0,
                                                chunked ? hm::GdnPath::Auto : hm::GdnPath::Recurrent}};
        std::vector<hm::SeqStep> sc{hm::SeqStep{td, {}, &cpu.seqs[0]->kv, &cpu.seqs[0]->gdn, rr, hm::LogitsMode::Full, true, 0,
                                                chunked ? hm::GdnPath::Auto : hm::GdnPath::Recurrent}};
        vk.model->forward(sv, rv);
        cpu.model->forward(sc, rc);
        ASSERT_EQ(rv.seqs[0].argmax.size(), 1u);
        if (rv.seqs[0].argmax[0].index != rc.seqs[0].argmax[0].index) {
            std::vector<float> l = rc.seqs[0].logits;
            std::partial_sort(l.begin(), l.begin() + 2, l.end(), std::greater<>());
            double mx = 0;
            for (float x : l) mx = std::max(mx, std::abs(double(x)));
            EXPECT_LE(double(l[0]) - double(l[1]), 10 * tau * mx)
                << "decode after rollback: vk token " << rv.seqs[0].argmax[0].index << " != cpu token " << rc.seqs[0].argmax[0].index
                << " and the cpu top-2 margin is not a near-tie";
            ++d.near_ties;
        }
        EXPECT_LE(rel_l2(rv.seqs[0].hidden, rc.seqs[0].hidden), tau) << "decode after rollback hidden";
        EXPECT_LE(rel_l2(rv.seqs[0].logits, rc.seqs[0].logits), tau) << "decode after rollback logits";
        hv_ = rv.seqs[0].hidden;
        hc_ = rc.seqs[0].hidden;
    }

    // 6. MTP step on seq 0 (the separate MTP KV pool).
    if (vk.model->has_mtp()) {
        const auto tm = tokens(1, V, 50);
        d.mtp("mtp", tm, hv_, hc_, 0, static_cast<std::int32_t>(vk.seqs[0]->kv.length()));
    }

    std::cout << "[" << label << "] " << c.file << (chunked ? " chunked" : " recurrent") << ": worst relative L2 = " << d.worst().v
              << " (" << d.worst().where << "), near-ties " << d.near_ties << ", tau = " << tau << "\n";
}

/// Loads c.file, or skips (missing, or a weight type the Vulkan backend lacks).
std::optional<halo::model::NormalizedModel> load_case(const Case& c) {
    const auto p = halo::test::tiny_dir() / c.file;
    if (!std::filesystem::exists(p)) {
        std::cout << "tiny model missing: " << p << "\n";
        return std::nullopt;
    }
    auto nm = halo::model::NormalizedModel::load(p);
    if (const std::string t = unsupported_type(nm); !t.empty()) {
        std::cout << c.file << ": weight type " << t << " is not implemented by the Vulkan backend\n";
        return std::nullopt;
    }
    return nm;
}

/// The scenario's 70-row prefill alone on seq 0 (hidden + full logits of the last row).
hm::StepResult prefill70(Side& s, hm::GdnPath path) {
    const auto t0 = tokens(70, s.model->n_vocab(), 1);
    const std::vector<std::size_t> last{69};
    std::vector<hm::SeqStep> st{hm::SeqStep{t0, {}, &s.seqs[0]->kv, &s.seqs[0]->gdn, last, hm::LogitsMode::Full, true, 0, path}};
    st[0].prefill = true;
    hm::StepResult r;
    s.model->forward(st, r);
    return r;
}

/// A trunk layer gemv weight of a type the matmul_cm_* GEMM covers (the SWAR-main types Q4_K / Q5_K / Q6_K /
/// IQ4_XS / IQ4_NL / Q3_K / IQ3_S, Ops::gemv_impl).
bool has_coopmat_gemv(const halo::model::NormalizedModel& m) {
    const auto kq = [](const halo::model::WeightRef* r) {
        const halo::DType t = r->type();
        return r->present() && (t == halo::DType::Q4_K || t == halo::DType::Q5_K || t == halo::DType::Q6_K ||
                                t == halo::DType::IQ4_XS || t == halo::DType::IQ4_NL || t == halo::DType::Q3_K ||
                                t == halo::DType::IQ3_S);
    };
    for (const auto& l : m.layers()) {
        for (const auto* r : {&l.ffn_gate, &l.ffn_up, &l.ffn_down})
            if (kq(r)) return true;
        if (l.kind == halo::model::LayerKind::FullAttention) {
            for (const auto* r : {&l.attn.q, &l.attn.k, &l.attn.v, &l.attn.output})
                if (kq(r)) return true;
        } else {
            for (const auto* r : {&l.gdn.qkv, &l.gdn.gate, &l.gdn.beta, &l.gdn.alpha, &l.gdn.out})
                if (kq(r)) return true;
        }
    }
    return false;
}

}  // namespace

// next.md step 7 at model level: the VkHead.Coopmat* kernel gate holds matmul_cm_* to the fp16-product bound,
// but no test had run a model forward with the GEMM on (HALO_COOPMAT=1 failed MatchesCpuBackend's fp32
// tau = 1e-4: 1e-3..3.5e-3 on tiny-q6_k). Pass condition, from the fp16 rounding model (not fitted to those numbers):
//   - every compared tensor within tau_cm = 1e-2 relative L2 of the CPU forward. Derivation: the GEMM rounds
//     x and the dequantized W to fp16 (RNE, u_h = 2^-11 ~ 4.9e-4), so each product is off by <= 2 u_h and a
//     gemv output by ~sqrt(2) u_h ~ 7e-4 relative L2 for rows without heavy cancellation; a prefill of the
//     tiny model runs ~9 layers x ~6 K-quant gemvs, adding as a random walk through scale-invariant norms:
//     sqrt(54) x 7e-4 ~ 5e-3 -> tau_cm = 1e-2 (2x). Decode / verify rows (any forward with a step that is not
//     SeqStep::prefill) keep the fp32 matvec, but read the KV and GDN state the prefill left, so they are held
//     to the same bound.
//   - argmax equal unless the CPU top-2 margin is within 10 tau_cm x max|logit| (near-ties are printed).
//   - the GEMM ran: the coopmat prefill is not bit for bit the fp32-matvec prefill on the same device.
// tiny-q6_k (66 Q6_K + 6 Q8_0 tensors) and tiny-iq4_xs (IQ4_XS / IQ4_NL plus one Q5_K layer weight, as llama.cpp
// mixes it; since 2026-12-03 the GEMM covers all three, so every K-quant / IQ gemv of it runs as the GEMM);
// tiny-q4_k_m / tiny-q5_k_m carry Q5_0 / Q5_1 tensors the Vulkan backend cannot load.
TEST_P(VulkanCoopmatForward, StaysWithinTheFp16BoundOfTheCpuForward) {
    if (auto why = halo::vulkan::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    const auto on = vk_context(true);
    if (!on->coopmat_enabled()) GTEST_SKIP() << "device '" << on->info().name << "' lacks cooperative matrices";
    const Case& c = GetParam();
    const auto nm = load_case(c);
    if (!nm) GTEST_SKIP() << c.file << " missing or not loadable over Vulkan (see output)";
    ASSERT_TRUE(has_coopmat_gemv(*nm)) << c.file << " has no Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL / Q3_K / IQ3_S layer weight: the GEMM would never run";
    constexpr double k_tau_cm = 1e-2;
    {
        Side vk(hb::make_vulkan_backend(on), *nm);
        Side cpu(hb::make_cpu_backend(nullptr), *nm);
        run_scenario(vk, cpu, c, k_tau_cm, "vk-coopmat-forward");
    }
    // The GEMM really ran: same device, coopmat off, same prefill -> different bits.
    Side cm(hb::make_vulkan_backend(on), *nm);
    Side mv(hb::make_vulkan_backend(vk_context(false)), *nm);
    const hm::StepResult a = prefill70(cm, c.path), b = prefill70(mv, c.path);
    ASSERT_EQ(a.seqs.size(), 1u);
    ASSERT_EQ(b.seqs.size(), 1u);
    EXPECT_FALSE(a.seqs[0].hidden == b.seqs[0].hidden && a.seqs[0].logits == b.seqs[0].logits)
        << c.file << ": the coopmat prefill is bit for bit the fp32 matvec prefill, so matmul_cm_* never ran";
    std::cout << "[vk-coopmat-forward] " << c.file << " coopmat vs fp32 matvec prefill logits relative L2 = "
              << rel_l2(a.seqs[0].logits, b.seqs[0].logits) << "\n";
}

// The other half of the gate: a model with no gemv of a GEMM type (tiny-q8_0: F32 / Q8_0 only) never takes the GEMM, so coopmat on
// must leave its prefill (hidden, logits, trunk KV) bit for bit the fp32 matvec prefill.
TEST(VulkanCoopmatGate, ModelsWithoutCoopmatTypeGemvsAreBitwiseUnchanged) {
    if (auto why = halo::vulkan::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    const auto on = vk_context(true);
    if (!on->coopmat_enabled()) GTEST_SKIP() << "device '" << on->info().name << "' lacks cooperative matrices";
    const Case c{"tiny-q8_0.gguf", hm::GdnPath::Auto};
    const auto nm = load_case(c);
    if (!nm) GTEST_SKIP() << c.file << " missing or not loadable over Vulkan (see output)";
    ASSERT_FALSE(has_coopmat_gemv(*nm)) << c.file << " now has Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL / Q3_K / IQ3_S layer weights: pick a model without them";
    Side cm(hb::make_vulkan_backend(on), *nm);
    Side mv(hb::make_vulkan_backend(vk_context(false)), *nm);
    const hm::StepResult a = prefill70(cm, c.path), b = prefill70(mv, c.path);
    ASSERT_EQ(a.seqs.size(), 1u);
    ASSERT_EQ(b.seqs.size(), 1u);
    EXPECT_TRUE(bitwise(a.seqs[0].hidden, b.seqs[0].hidden, c.file + ": coopmat on changed the prefill hidden"));
    EXPECT_TRUE(bitwise(a.seqs[0].logits, b.seqs[0].logits, c.file + ": coopmat on changed the prefill logits"));
    EXPECT_TRUE(bitwise(cm.kv_pool->read_all(), mv.kv_pool->read_all(), c.file + ": coopmat on changed the trunk KV"));
}

// next.md step 4 (per-dispatch CPU cost) at model level: ContextOptions::push_descriptors only changes how a
// dispatch's buffers are bound (vkCmdPushDescriptorSetKHR instead of a pool-allocated set), so the scenario's
// 70-row prefill (every kernel qwen35 records for it, on both GDN paths) must leave hidden, full logits and the
// trunk KV bit for bit equal to the descriptor-set path's on the same device (VkStream.PushDescriptors* gates
// the stream itself).
TEST(VulkanPushDescriptors, PrefillIsBitwiseTheDescriptorSetPrefill) {
    if (auto why = halo::vulkan::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    const auto on = vk_context(false, true);
    if (!on->push_descriptors_enabled()) GTEST_SKIP() << "device '" << on->info().name << "' lacks VK_KHR_push_descriptor";
    const auto off = vk_context(false, false);
    const Case model{"tiny-q6_k.gguf", hm::GdnPath::Auto};
    const auto nm = load_case(model);
    if (!nm) GTEST_SKIP() << model.file << " missing or not loadable over Vulkan (see output)";
    for (const hm::GdnPath path : {hm::GdnPath::Recurrent, hm::GdnPath::Chunked}) {
        const Case c{model.file, path};
        SCOPED_TRACE(path == hm::GdnPath::Recurrent ? "recurrent GDN" : "chunked GDN");
        Side pd(hb::make_vulkan_backend(on), *nm);
        Side ds(hb::make_vulkan_backend(off), *nm);
        const hm::StepResult a = prefill70(pd, c.path), b = prefill70(ds, c.path);
        ASSERT_EQ(a.seqs.size(), 1u);
        ASSERT_EQ(b.seqs.size(), 1u);
        const auto hidden = bitwise(a.seqs[0].hidden, b.seqs[0].hidden), logits = bitwise(a.seqs[0].logits, b.seqs[0].logits);
        EXPECT_TRUE(hidden) << c.file << ": push descriptors changed the prefill hidden (rel L2 "
                            << rel_l2(a.seqs[0].hidden, b.seqs[0].hidden) << "): push vs set " << hidden.message();
        EXPECT_TRUE(logits) << c.file << ": push descriptors changed the prefill logits (rel L2 "
                            << rel_l2(a.seqs[0].logits, b.seqs[0].logits) << "): push vs set " << logits.message();
        EXPECT_TRUE(bitwise(pd.kv_pool->read_all(), ds.kv_pool->read_all(), c.file + ": push descriptors changed the trunk KV (push vs set)"));
        if (!hidden || !logits) {
            // Q-0086: which side went wrong? Both GPU paths should sit within k_tau of the CPU forward; the one
            // that does not is the broken run (a flake rerun can not tell, it usually passes).
            Side cpu(hb::make_cpu_backend(nullptr), *nm);
            const hm::StepResult r = prefill70(cpu, c.path);
            ADD_FAILURE() << c.file << ": vs the CPU prefill (tau " << k_tau << "): push hidden rel L2 "
                          << rel_l2(a.seqs[0].hidden, r.seqs[0].hidden) << ", logits " << rel_l2(a.seqs[0].logits, r.seqs[0].logits)
                          << "; set hidden " << rel_l2(b.seqs[0].hidden, r.seqs[0].hidden) << ", logits "
                          << rel_l2(b.seqs[0].logits, r.seqs[0].logits);
        }
    }
}

// next.md step 4 (one submit and one fence wait per forward): the LM head used to download a request's full
// logits rows only after waiting for the argmax words, so every forward or MTP step with a LogitsMode::Full row
// (every sampled, temperature > 0, token) paid a second submit and fence wait. Pass condition: a decode step and
// an MTP step that each want Full logits complete with exactly one "# wait" in their HALO_VK_OP_TIMINGS profile,
// and the delivered row is the one the argmax read: its first maximum has the argmax's index and bit-identical
// value (so the rows arrived at that one wait, not zeros or a stale buffer).
TEST(VulkanForwardFences, FullLogitsRideTheArgmaxFenceWait) {
    if (auto why = halo::vulkan::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    const Case model{"tiny-f32.gguf", hm::GdnPath::Auto};
    const auto nm = load_case(model);
    if (!nm) GTEST_SKIP() << model.file << " missing or not loadable over Vulkan (see output)";
    Side vk(hb::make_vulkan_backend(vk_context(false)), *nm);
    const std::size_t V = vk.model->n_vocab();
    ASSERT_EQ(prefill70(vk, hm::GdnPath::Auto).seqs.size(), 1u);  // not profiled: a 70-row prefill may split

    const auto expect_row_matches_argmax = [&](const hm::StepResult& r, const char* what) {
        ASSERT_EQ(r.seqs.size(), 1u) << what;
        const hm::SeqOutput& o = r.seqs[0];
        ASSERT_EQ(o.argmax.size(), 1u) << what;
        ASSERT_EQ(o.logits.size(), V) << what << ": one Full row of n_vocab logits";
        const auto first_max = std::max_element(o.logits.begin(), o.logits.end());
        const auto idx = static_cast<std::int32_t>(first_max - o.logits.begin());
        EXPECT_EQ(o.argmax[0].index, idx) << what << ": argmax index vs the first maximum of the delivered logits row";
        EXPECT_EQ(std::bit_cast<std::uint32_t>(o.argmax[0].value), std::bit_cast<std::uint32_t>(*first_max))
            << what << ": argmax value " << o.argmax[0].value << " vs the delivered row's maximum " << *first_max;
    };

    const auto t = tokens(1, V, 10);
    const std::vector<std::size_t> r0{0};
    hm::StepResult dec;
    const Profile pd = op_timings_profile("decode", [&] {
        std::vector<hm::SeqStep> st{hm::SeqStep{t, {}, &vk.seqs[0]->kv, &vk.seqs[0]->gdn, r0, hm::LogitsMode::Full, true, 0,
                                                hm::GdnPath::Auto}};
        vk.model->forward(st, dec);
    });
    expect_row_matches_argmax(dec, "decode");
    EXPECT_EQ(pd.marks, std::vector<std::string>{"# wait"})
        << model.file << ": a one-row decode wanting Full logits should submit once and wait on one fence (argmax words "
        << "and logits row in the same submission); " << pd.shown;

    if (!vk.model->has_mtp()) GTEST_SKIP() << model.file << " has no MTP block: MTP half not run";
    ASSERT_EQ(dec.seqs[0].hidden.size(), vk.model->n_embd()) << "decode hidden row for the MTP step";
    // Not profiled: the MTP pool attaches to the backend at its first use and uploads this test's sentinel
    // fill (KvPool::attach: one submit + wait of its own that a production pool, never host-written, skips).
    const auto tw = tokens(1, V, 49), tm = tokens(1, V, 50);
    const auto pos = static_cast<std::int32_t>(vk.seqs[0]->kv.length());
    hm::StepResult warm, mtp;
    {
        std::vector<hm::MtpStep> st{hm::MtpStep{tw, dec.seqs[0].hidden, &vk.seqs[0]->mtp_kv, pos, r0, hm::LogitsMode::Argmax}};
        vk.model->mtp_forward(st, warm);
    }
    const Profile pm = op_timings_profile("mtp", [&] {
        std::vector<hm::MtpStep> st{
            hm::MtpStep{tm, dec.seqs[0].hidden, &vk.seqs[0]->mtp_kv, pos + 1, r0, hm::LogitsMode::Full, true}};
        vk.model->mtp_forward(st, mtp);
    });
    expect_row_matches_argmax(mtp, "mtp");
    EXPECT_EQ(pm.marks, std::vector<std::string>{"# wait"})
        << model.file << ": an MTP step wanting Full logits should submit once and wait on one fence; " << pm.shown;
}

// The GEMM is gated on the batch size (n_vec > 8), but a forward's gemvs carry the rows of every step in it:
// three sequences verifying 3 rows each (R = 9), or one verify of mtp_max_draft 8 (9 rows), crossed that
// gate, so with HALO_COOPMAT=1 a verify row's hidden / logits depended on what else shared the forward and
// were not the rows plain decoding computes (the speculative greedy == plain greedy contract). Now only a
// forward whose every step is SeqStep::prefill may take the GEMM. Pass condition: the R = 9 batched verify
// gives every sequence's hidden rows, full logits and argmax bit for bit equal to the same verify run alone
// (R = 3, never the GEMM), on a coopmat context and a model whose gemvs the GEMM covers.
TEST(VulkanCoopmatGate, VerifyRowsOfABatchedForwardAreBitwiseTheSameVerifyAlone) {
    if (auto why = halo::vulkan::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    const auto on = vk_context(true);
    if (!on->coopmat_enabled()) GTEST_SKIP() << "device '" << on->info().name << "' lacks cooperative matrices";
    const Case c{"tiny-q6_k.gguf", hm::GdnPath::Auto};
    const auto nm = load_case(c);
    if (!nm) GTEST_SKIP() << c.file << " missing or not loadable over Vulkan (see output)";
    ASSERT_TRUE(has_coopmat_gemv(*nm)) << c.file << " has no Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL / Q3_K / IQ3_S layer weight: the GEMM could never run";
    constexpr std::size_t n_seq = 3, k_rows = 3;  // 9 rows > the 8-vector gate; k_rows state slots <= k_slots
    static_assert(n_seq * k_rows > 8 && k_rows <= k_slots);
    Side batched(hb::make_vulkan_backend(on), *nm);
    Side alone(hb::make_vulkan_backend(on), *nm);
    const std::size_t V = batched.model->n_vocab();
    std::vector<std::vector<std::int32_t>> prompt(n_seq), verify(n_seq);
    for (std::size_t i = 0; i < n_seq; ++i) {
        prompt[i] = tokens(12 + i, V, static_cast<std::uint32_t>(60 + i));
        verify[i] = tokens(k_rows, V, static_cast<std::uint32_t>(70 + i));
    }
    const std::vector<std::size_t> none{}, rows{0, 1, 2};
    // Identical prompts on both sides, one sequence per forward (the same numerics on both).
    for (Side* s : {&batched, &alone}) {
        for (std::size_t i = 0; i < n_seq; ++i) {
            std::vector<hm::SeqStep> st{hm::SeqStep{prompt[i], {}, &s->seqs[i]->kv, &s->seqs[i]->gdn, none, hm::LogitsMode::None,
                                                    false, 0, hm::GdnPath::Auto}};
            st[0].prefill = true;
            hm::StepResult r;
            s->model->forward(st, r);
        }
    }
    const auto verify_step = [&](Side& s, std::size_t i) {
        return hm::SeqStep{verify[i], {}, &s.seqs[i]->kv, &s.seqs[i]->gdn, rows, hm::LogitsMode::Full, true, k_rows,
                           hm::GdnPath::Recurrent};
    };
    std::vector<hm::SeqStep> all;
    all.reserve(n_seq);
    for (std::size_t i = 0; i < n_seq; ++i) all.push_back(verify_step(batched, i));
    hm::StepResult rb;
    batched.model->forward(all, rb);
    ASSERT_EQ(rb.seqs.size(), n_seq);
    for (std::size_t i = 0; i < n_seq; ++i) {
        SCOPED_TRACE("seq " + std::to_string(i));
        std::vector<hm::SeqStep> one{verify_step(alone, i)};
        hm::StepResult ra;
        alone.model->forward(one, ra);
        ASSERT_EQ(ra.seqs.size(), 1u);
        const hm::SeqOutput& b = rb.seqs[i];
        const hm::SeqOutput& a = ra.seqs[0];
        ASSERT_EQ(b.hidden.size(), a.hidden.size());
        ASSERT_EQ(b.logits.size(), a.logits.size());
        ASSERT_EQ(b.argmax.size(), a.argmax.size());
        EXPECT_TRUE(bitwise(b.hidden, a.hidden,
                            c.file + " seq " + std::to_string(i) + ": the " + std::to_string(n_seq * k_rows) +
                                "-row batched verify's hidden rows differ from the same verify alone (relative L2 " +
                                std::to_string(rel_l2(b.hidden, a.hidden)) + "; a decode / verify forward took the coopmat GEMM?)"));
        EXPECT_TRUE(bitwise(b.logits, a.logits,
                            c.file + " seq " + std::to_string(i) + ": batched verify logits differ from the verify alone (relative L2 " +
                                std::to_string(rel_l2(b.logits, a.logits)) + ")"));
        for (std::size_t j = 0; j < a.argmax.size(); ++j) {
            EXPECT_EQ(b.argmax[j].index, a.argmax[j].index) << c.file << " seq " << i << " row " << j << ": batched verify token";
        }
    }
}

// next.md step 9 at model level: VkKv.* holds kv_write_f16 / kv_write_q8 and attention_f16 / attention_q8 to
// their op contracts, but no test had run a model forward over an fp16 or q8 KV pool (HALO_KV_FP16=1 /
// HALO_KV_TYPE=q8). Both pools (trunk and MTP) take the format, as in the engine; the CPU side keeps fp32.
// Pass condition, from the storage rounding model (fixed before the first measurement, not fitted):
//   - every compared tensor within tau_kv of the CPU forward. Derivation: the tiny model reads stored K and V in
//     2 attention layers (3 and 7) plus the MTP block, i.e. up to 6 rounded K / V tensors per step, adding as a random walk
//     (the attention output is a convex mix of V rows and lands in a residual, so this over-estimates):
//       f16: RNE to half, |rel err| <= u_h = 2^-11, rms ~ u_h / sqrt(3) ~ 2.8e-4 per stored row;
//            sqrt(6) x 2.8e-4 ~ 6.9e-4 -> 2x -> tau_f16 = 2e-3 (rounded up);
//       q8:  per-32 group scale max|x| / 127, rounding error uniform within half a step: rms (max|x| / 127) / sqrt(12),
//            ~ 2.5 x rms|x| / 440 ~ 5.7e-3 per stored row (max / rms ~ 2.5 for 32 values);
//            sqrt(6) x 5.7e-3 ~ 1.4e-2 -> 2x -> tau_q8 = 3e-2 (rounded up).
//     KV pools are not compared (device-resident fp16 / q8 has no read-back); GDN rings, hidden rows and logits are.
//   - argmax equal unless the CPU top-2 margin is within 10 tau_kv x max|logit| (near-ties are printed).
//   - the format was used: the prefill is not bit for bit the fp32-KV Vulkan prefill on the same device.
// The context pins the cooperative-matrix GEMM off so HALO_COOPMAT cannot add its fp16 prefill error.
TEST_P(VulkanKvQuantForward, StaysWithinTheKvRoundingBoundOfTheCpuForward) {
    if (auto why = halo::vulkan::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    const auto ctx = vk_context(false);
    const KvCase& k = GetParam();
    const Case c{k.file, k.path};
    const auto nm = load_case(c);
    if (!nm) GTEST_SKIP() << c.file << " missing or not loadable over Vulkan (see output)";
    const double tau = k.kv == hb::KvType::F16 ? 2e-3 : 3e-2;
    const std::string label = std::string("vk-kv-") + std::string(hb::to_string(k.kv)) + "-forward";
    {
        Side vk(hb::make_vulkan_backend(ctx), *nm, k.kv);
        Side cpu(hb::make_cpu_backend(nullptr), *nm);
        run_scenario(vk, cpu, c, tau, label.c_str());
    }
    // The pool format really took effect: same device, fp32 KV, same prefill -> different bits.
    Side q(hb::make_vulkan_backend(ctx), *nm, k.kv);
    Side f(hb::make_vulkan_backend(ctx), *nm);
    const hm::StepResult a = prefill70(q, c.path), b = prefill70(f, c.path);
    ASSERT_EQ(a.seqs.size(), 1u);
    ASSERT_EQ(b.seqs.size(), 1u);
    EXPECT_FALSE(a.seqs[0].hidden == b.seqs[0].hidden && a.seqs[0].logits == b.seqs[0].logits)
        << c.file << ": the " << hb::to_string(k.kv) << "-KV prefill is bit for bit the fp32-KV prefill, so the pool format was ignored";
    std::cout << "[" << label << "] " << c.file << " vs fp32-KV prefill logits relative L2 = " << rel_l2(a.seqs[0].logits, b.seqs[0].logits)
              << "\n";
}

// The fp32 forward: the context pins the cooperative-matrix GEMM off, so HALO_COOPMAT in the environment
// cannot swap in the fp16 prefill this tau = 1e-4 bound was not derived for (VulkanCoopmatForward is its gate).
TEST_P(VulkanForward, MatchesCpuBackend) {
    if (auto why = halo::vulkan::test::no_device_reason()) GTEST_SKIP() << "Vulkan unavailable: " << *why;
    const auto ctx = vk_context(false);
    const Case& c = GetParam();
    const auto nm = load_case(c);
    if (!nm) GTEST_SKIP() << c.file << " missing or not loadable over Vulkan (see output)";
    Side vk(hb::make_vulkan_backend(ctx), *nm);
    Side cpu(hb::make_cpu_backend(nullptr), *nm);
    run_scenario(vk, cpu, c, k_tau, "vk-forward");
}

INSTANTIATE_TEST_SUITE_P(Tiny, VulkanCoopmatForward,
                         ::testing::Values(Case{"tiny-q6_k.gguf", hm::GdnPath::Recurrent}, Case{"tiny-q6_k.gguf", hm::GdnPath::Auto},
                                           Case{"tiny-iq4_xs.gguf", hm::GdnPath::Auto}),
                         [](const auto& info) {
                             std::string n = info.param.file.substr(5, info.param.file.size() - 10);
                             return n + (info.param.path == hm::GdnPath::Recurrent ? "_recurrent" : "_chunked");
                         });

INSTANTIATE_TEST_SUITE_P(Tiny, VulkanForward,
                         ::testing::Values(Case{"tiny-f32.gguf", hm::GdnPath::Recurrent}, Case{"tiny-f32.gguf", hm::GdnPath::Auto},
                                           Case{"tiny-q8_0.gguf", hm::GdnPath::Recurrent}, Case{"tiny-q8_0.gguf", hm::GdnPath::Auto},
                                           Case{"tiny-q6_k.gguf", hm::GdnPath::Recurrent}, Case{"tiny-q6_k.gguf", hm::GdnPath::Auto},
                                           Case{"tiny-iq4_xs.gguf", hm::GdnPath::Recurrent},
                                           Case{"tiny-iq4_xs.gguf", hm::GdnPath::Auto},
                                           Case{"tiny-q4_k_m.gguf", hm::GdnPath::Auto}, Case{"tiny-q3_k_m.gguf", hm::GdnPath::Auto}),
                         [](const auto& info) {
                             std::string n = info.param.file.substr(5, info.param.file.size() - 10);
                             std::replace(n.begin(), n.end(), '.', '_');
                             return n + (info.param.path == hm::GdnPath::Recurrent ? "_recurrent" : "_chunked");
                         });

INSTANTIATE_TEST_SUITE_P(Tiny, VulkanKvQuantForward,
                         ::testing::Values(KvCase{"tiny-f32.gguf", hm::GdnPath::Recurrent, hb::KvType::F16},
                                           KvCase{"tiny-f32.gguf", hm::GdnPath::Auto, hb::KvType::F16},
                                           KvCase{"tiny-f32.gguf", hm::GdnPath::Recurrent, hb::KvType::Q8},
                                           KvCase{"tiny-f32.gguf", hm::GdnPath::Auto, hb::KvType::Q8},
                                           KvCase{"tiny-q6_k.gguf", hm::GdnPath::Auto, hb::KvType::F16},
                                           KvCase{"tiny-q6_k.gguf", hm::GdnPath::Auto, hb::KvType::Q8}),
                         [](const auto& info) {
                             std::string n = info.param.file.substr(5, info.param.file.size() - 10);
                             return n + (info.param.path == hm::GdnPath::Recurrent ? "_recurrent_" : "_chunked_") +
                                    std::string(hb::to_string(info.param.kv));
                         });
