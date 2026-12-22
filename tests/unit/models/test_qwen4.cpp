// Qwen4 ("qwen4exp") CPU reference vs llama.cpp on the tiny model of make_tiny_qwen4.py, plus
// the properties the GPU path will rely on: split invariance, rollback, and storage variants.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "../tensor/ref_data.h"
#include "halo/core/error.h"
#include "halo/model/qwen4.h"
#include "halo/models/qwen35.h"
#include "halo/models/qwen4.h"
#include "halo/tokenizer/tokenizer.h"

namespace {

using halo::model::Qwen4Model;
using halo::models::Qwen4;
using halo::models::Qwen4Output;
using halo::models::Qwen4Sequence;
namespace fs = std::filesystem;
using Tokens = std::vector<std::int32_t>;

fs::path dir() { return halo::test::ref_dir() / "tiny_qwen4"; }

struct GoldenPrompt {
    Tokens tokens;
    std::vector<float> logits, hidden, mtp_logits, mtp_hidden;
};

struct Golden {
    std::vector<GoldenPrompt> prompts;
    nlohmann::json json;
    std::size_t vocab = 0, width = 0;
};

Golden load_golden() {
    Golden g;
    auto json = halo::test::read_json(dir() / "golden.json");
    if (!json) throw std::runtime_error("golden.json is missing next to the tiny model");
    g.json = std::move(*json);
    g.vocab = g.json["n_vocab"];
    g.width = g.json["width"];
    const auto bytes = halo::test::read_bytes(dir() / "golden.bin");
    std::size_t at = 0;
    const auto take = [&](std::size_t n) {
        std::vector<float> v(n);
        if (at + n * 4 > bytes.size()) throw std::runtime_error("golden.bin is truncated");
        std::memcpy(v.data(), bytes.data() + at, n * 4);
        at += n * 4;
        return v;
    };
    for (const auto& p : g.json["prompts"]) {
        GoldenPrompt gp;
        gp.tokens = p.get<Tokens>();
        const std::size_t n = gp.tokens.size();
        gp.logits = take(n * g.vocab);
        gp.hidden = take(n * g.width);
        gp.mtp_logits = take((n - 1) * g.vocab);
        gp.mtp_hidden = take((n - 1) * g.width);
        g.prompts.push_back(std::move(gp));
    }
    EXPECT_EQ(at, bytes.size());
    return g;
}

/// Largest |a - b| of any row, relative to that row's largest |b|.
double row_error(std::span<const float> a, std::span<const float> b, std::size_t cols) {
    EXPECT_EQ(a.size(), b.size());
    double worst = 0.0;
    for (std::size_t r = 0; r * cols < std::min(a.size(), b.size()); ++r) {
        double diff = 0.0;
        double top = 0.0;
        for (std::size_t c = r * cols; c < (r + 1) * cols; ++c) {
            diff = std::max(diff, std::abs(static_cast<double>(a[c]) - static_cast<double>(b[c])));
            top = std::max(top, std::abs(static_cast<double>(b[c])));
        }
        worst = std::isfinite(diff) ? std::max(worst, diff / top) : HUGE_VAL;
    }
    return worst;
}

class Qwen4Tiny : public testing::Test {
protected:
    void SetUp() override {
        if (!fs::exists(dir() / "golden.json")) GTEST_SKIP() << "no tiny Qwen4 model under " << dir();
    }
};

// Both sides evaluate the same fp32 graph with different summation orders. 9 blocks with
// reductions of up to hc * n_embd = 256 terms and a recurrence over 90 tokens stay far below
// this; a wrong gate, norm, expert or cell moves whole rows by O(1).
constexpr double kTol = 1e-4;

TEST_F(Qwen4Tiny, TrunkAndMtpMatchLlamaCpp) {
    const Golden g = load_golden();
    const Qwen4Model model = Qwen4Model::load(dir() / "tiny.gguf");
    halo::cpu::ThreadPool pool(4);
    const Qwen4 net(model, &pool);
    for (std::size_t i = 0; i < g.prompts.size(); ++i) {
        SCOPED_TRACE(i);
        const GoldenPrompt& p = g.prompts[i];
        Qwen4Sequence seq = net.make_sequence();
        const Qwen4Output trunk = net.forward(seq, p.tokens, true);
        const double e_hidden = row_error(trunk.hidden, p.hidden, g.width);
        const double e_logits = row_error(trunk.logits, p.logits, g.vocab);
        // The golden hidden state goes in, so trunk differences do not add to the MTP check.
        const std::size_t n = p.tokens.size() - 1;
        const Qwen4Output mtp = net.mtp_forward(seq, std::span(p.tokens).subspan(1),
                                                std::span(p.hidden).first(n * g.width), 1, true);
        const double e_mtp_hidden = row_error(mtp.hidden, p.mtp_hidden, g.width);
        const double e_mtp_logits = row_error(mtp.logits, p.mtp_logits, g.vocab);
        std::printf("prompt %zu: hidden %.2e logits %.2e mtp hidden %.2e mtp logits %.2e\n", i, e_hidden, e_logits,
                    e_mtp_hidden, e_mtp_logits);
        EXPECT_LT(e_hidden, kTol);
        EXPECT_LT(e_logits, kTol);
        EXPECT_LT(e_mtp_hidden, kTol);
        EXPECT_LT(e_mtp_logits, kTol);
    }
}

TEST_F(Qwen4Tiny, SplittingAPromptIsBitIdentical) {
    const Tokens tokens = load_golden().prompts[0].tokens;
    const Qwen4Model model = Qwen4Model::load(dir() / "tiny.gguf");
    halo::cpu::ThreadPool pool(3);
    const Qwen4 whole_net(model, &pool);
    const Qwen4 net(model);
    Qwen4Sequence a = whole_net.make_sequence();
    const Qwen4Output whole = whole_net.forward(a, tokens, true);
    Qwen4Sequence b = net.make_sequence();
    std::vector<float> logits;
    std::vector<float> hidden;
    for (std::size_t at = 0, step = 1; at < tokens.size(); at += step, step = step % 7 + 1) {
        const auto out = net.forward(b, std::span(tokens).subspan(at, std::min(step, tokens.size() - at)), true);
        logits.insert(logits.end(), out.logits.begin(), out.logits.end());
        hidden.insert(hidden.end(), out.hidden.begin(), out.hidden.end());
    }
    EXPECT_EQ(logits, whole.logits);
    EXPECT_EQ(hidden, whole.hidden);
    EXPECT_EQ(b.length, tokens.size());

    Qwen4Sequence c = net.make_sequence();
    const Qwen4Output last = net.forward(c, tokens);
    EXPECT_TRUE(std::equal(last.logits.begin(), last.logits.end(), whole.logits.end() - static_cast<std::ptrdiff_t>(last.logits.size())));
}

TEST_F(Qwen4Tiny, SnapshotRollsBackDraftsAndErrorsLeaveTheSequence) {
    const Tokens tokens = load_golden().prompts[0].tokens;
    const Qwen4Model model = Qwen4Model::load(dir() / "tiny.gguf");
    const Qwen4 net(model);
    Qwen4Sequence seq = net.make_sequence();
    (void)net.forward(seq, std::span(tokens).first(30));
    const Qwen4Sequence snapshot = seq;
    const Tokens rejected{1, 2, 3, 4, 5};
    (void)net.forward(seq, rejected);
    seq = snapshot;
    const Tokens bad{5, 1 << 20};
    EXPECT_THROW((void)net.forward(seq, bad), halo::Error);
    EXPECT_THROW((void)net.forward(seq, Tokens{}), halo::Error);
    const auto resumed = net.forward(seq, std::span(tokens).subspan(30));
    Qwen4Sequence fresh = net.make_sequence();
    EXPECT_EQ(resumed.logits, net.forward(fresh, tokens).logits);
}

TEST_F(Qwen4Tiny, SeparateAndSplitFilesGiveTheSameResult) {
    const Tokens tokens = load_golden().prompts[1].tokens;
    std::vector<float> expect;
    for (const char* name : {"tiny.gguf", "tiny-separate.gguf", "tiny-split-00001-of-00002.gguf"}) {
        SCOPED_TRACE(name);
        const Qwen4Model model = Qwen4Model::load(dir() / name);
        const Qwen4 net(model);
        Qwen4Sequence seq = net.make_sequence();
        const auto out = net.forward(seq, tokens);
        if (expect.empty()) expect = out.logits;
        EXPECT_EQ(out.logits, expect);
    }
    EXPECT_THROW((void)Qwen4Model::load(dir() / "tiny-split-00002-of-00002.gguf"), halo::Error);
}

TEST_F(Qwen4Tiny, TokenizerMatchesLlamaCpp) {
    const auto json = halo::test::read_json(dir() / "golden.json");
    if (!json) GTEST_FAIL() << "golden.json is missing next to the tiny model";
    const Qwen4Model model = Qwen4Model::load(dir() / "tiny.gguf", halo::model::GgufMode::HeaderOnly);
    const auto tok = halo::tokenizer::Tokenizer::from_spec(halo::models::vocab_spec(model.tokenizer()));
    for (const auto& c : (*json)["text"]) {
        EXPECT_EQ(tok.encode(c["text"].get<std::string>(), true), c["ids"].get<Tokens>()) << c["text"];
    }
}

TEST(Qwen4Ple, RowsFollowTheHashDefinition) {
    halo::model::Qwen4PleHParams p;
    p.ngram = 3;
    p.heads_per_ngram = 1;
    p.n_heads = 2;
    p.eos = 9;
    p.multipliers = {(1ull << 40) + 1, (1ull << 41) + 3, 5};
    p.head_offsets = {0, 1000};
    p.head_sizes = {997, 991};
    const auto rows = [&](std::uint64_t t, std::uint64_t t1, std::uint64_t t2) {
        const std::uint64_t two = t * p.multipliers[0] ^ t1 * p.multipliers[1];
        return Tokens{static_cast<std::int32_t>(two % 997), static_cast<std::int32_t>((two ^ t2 * 5) % 991 + 1000)};
    };
    EXPECT_EQ(halo::models::ple_rows(p, 7, Tokens{3, 4}), rows(7, 4, 3));
    EXPECT_EQ(halo::models::ple_rows(p, 7, Tokens{}), rows(7, 9, 9));
    EXPECT_EQ(halo::models::ple_rows(p, 7, Tokens{4}), rows(7, 4, 9));
    EXPECT_EQ(halo::models::ple_rows(p, 7, Tokens{3, 9}), rows(7, 9, 9));  // EOS hides what precedes it
    EXPECT_EQ(halo::models::ple_rows(p, 9, Tokens{3, 4}), rows(9, 4, 3));  // but not the token's own context
}

}  // namespace
