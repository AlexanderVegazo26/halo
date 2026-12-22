// Qwen4Model loading: a synthetic header-only file and single-fault variants of it, plus the
// published unsloth headers when they are present under HALO_REF_DIR.

#include <gtest/gtest.h>

#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "../tensor/ref_data.h"
#include "gguf_builder.h"
#include "halo/core/error.h"
#include "halo/model/gguf_shards.h"
#include "halo/model/qwen4.h"

namespace {

using halo::DType;
using halo::ErrorCode;
using halo::model::GgufFile;
using halo::model::GgufMode;
using halo::model::LayerKind;
using halo::model::Qwen4Model;
using namespace halo::test;  // NOLINT(google-build-using-namespace)

Bytes v_arr_u64(const std::vector<std::uint64_t>& a) {
    Bytes b;
    b.put<std::uint32_t>(9).put<std::uint32_t>(10).put<std::uint64_t>(a.size());
    for (auto v : a) b.put(v);
    return b;
}

// Two trunk layers (GDN with PLE, attention) and an MTP block; n_embd 8, 2 streams.
GgufSpec spec() {
    GgufSpec s;
    const auto k = [](const char* n) { return std::string("qwen4exp.") + n; };
    s.kv("general.architecture", v_str("qwen4exp"));
    for (const auto& [name, v] : std::vector<std::pair<const char*, std::uint32_t>>{
             {"block_count", 3}, {"nextn_predict_layers", 1}, {"context_length", 128}, {"embedding_length", 8},
             {"attention.head_count", 2}, {"attention.head_count_kv", 1}, {"attention.key_length", 4},
             {"attention.value_length", 4}, {"attention.indexer.head_count", 2}, {"attention.indexer.key_length", 4},
             {"attention.indexer.top_k", 8}, {"rope.dimension_count", 2}, {"full_attention_interval", 2},
             {"ssm.conv_kernel", 4}, {"ssm.state_size", 4}, {"ssm.group_count", 1}, {"ssm.time_step_rank", 2},
             {"ssm.inner_size", 8}, {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 3}, {"expert_count", 4},
             {"expert_used_count", 2}, {"expert_feed_forward_length", 6}, {"expert_shared_feed_forward_length", 5},
             {"ple.ngram_size", 3}, {"ple.heads_per_ngram", 1}, {"ple.conv_kernel", 4}, {"ple.eos_token_id", 1},
             {"embedding_length_per_layer_input", 4}}) {
        s.kv(k(name), v_u32(v));
    }
    s.kv(k("attention.layer_norm_rms_epsilon"), v_f32(1e-6f));
    s.kv(k("rope.freq_base"), v_f32(1e7f));
    s.kv(k("attention.compress_ratios"), v_arr_i32({0, 4, 4}));
    s.kv(k("ple.layers"), v_arr_i32({0}));
    s.kv(k("ple.layer_multipliers"), v_arr_u64({(1ull << 44) + 1, 3, 5}));
    s.kv(k("ple.head_offsets"), v_arr_u64({0, 10}));
    s.kv(k("ple.head_vocab_sizes"), v_arr_u64({10, 7}));
    s.tensor("token_embd.weight", {8, 16}).tensor("output.weight", {8, 16});
    s.tensor("per_layer_token_embd.weight", {4, 20});
    const auto head = [&](const std::string& p) {
        s.tensor(p + "norm.weight", {16}).tensor(p + "down.weight", {16, 3}).tensor(p + "up.weight", {3, 16});
    };
    head("output_hc_");
    for (int il = 0; il < 3; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char* w : {"hc_attn_", "hc_ffn_"}) {
            s.tensor(p + w + "norm.weight", {16}).tensor(p + w + "up.weight", {3, 16});
            s.tensor(p + w + "down_inject.weight", {16, 5});
        }
        if (il == 0) {
            s.tensor(p + "attn_qkv_gate.weight", {8, 24}).tensor(p + "ssm_beta_alpha.weight", {8, 4});
            s.tensor(p + "ssm_conv1d.weight", {4, 16}).tensor(p + "ssm_dt.bias", {2}).tensor(p + "ssm_a", {2});
            s.tensor(p + "ssm_norm.weight", {4}).tensor(p + "ssm_out.weight", {8, 8});
            s.tensor(p + "ple_key.weight", {8, 16}).tensor(p + "ple_value.weight", {8, 8}).tensor(p + "ple_conv1d.weight", {4, 16});
            for (const char* n : {"key", "query", "conv"}) s.tensor(p + "ple_norm_" + n + ".weight", {16});
        } else {
            s.tensor(p + "attn_q.weight", {8, 16}).tensor(p + "attn_k.weight", {8, 4}).tensor(p + "attn_v.weight", {8, 4});
            s.tensor(p + "attn_output.weight", {8, 8}).tensor(p + "attn_q_norm.weight", {4}).tensor(p + "attn_k_norm.weight", {4});
            s.tensor(p + "indexer.q_proj.weight", {8, 8}).tensor(p + "indexer.k_proj.weight", {8, 4});
            s.tensor(p + "indexer.q_norm.weight", {4}).tensor(p + "indexer.k_norm.weight", {4});
        }
        s.tensor(p + "ffn_gate_inp.weight", {8, 4}).tensor(p + "ffn_gate_inp_shexp.weight", {8});
        s.tensor(p + "ffn_gate_exps.weight", {8, 6, 4}).tensor(p + "ffn_up_exps.weight", {8, 6, 4});
        s.tensor(p + "ffn_down_exps.weight", {6, 8, 4}).tensor(p + "ffn_gate_shexp.weight", {8, 5});
        s.tensor(p + "ffn_up_shexp.weight", {8, 5}).tensor(p + "ffn_down_shexp.weight", {5, 8});
    }
    s.tensor("blk.2.nextn.eh_proj.weight", {16, 8}).tensor("blk.2.nextn.enorm.weight", {8}).tensor("blk.2.nextn.hnorm.weight", {16});
    head("blk.2.nextn.hc_head_");
    return s;
}

Qwen4Model load(const GgufSpec& s) {
    std::vector<GgufFile> shards;
    shards.push_back(GgufFile::parse(s.build(false), GgufMode::HeaderOnly));
    return Qwen4Model::from_shards(std::move(shards));
}

TEST(Qwen4Load, ReadsHyperparametersAndBindsEveryTensor) {
    const Qwen4Model m = load(spec());
    const auto& h = m.hparams();
    EXPECT_EQ(h.n_layer, 2u);
    EXPECT_EQ(h.layer_kind, (std::vector{LayerKind::GatedDeltaNet, LayerKind::FullAttention, LayerKind::FullAttention}));
    EXPECT_EQ(h.hc_dim, 16u);
    EXPECT_EQ(h.qsa_block, 4u);
    EXPECT_EQ(h.gdn_conv_channels, 16u);
    if (!h.ple) GTEST_FAIL() << "the tiny header should carry the qwen4exp.ple keys";
    EXPECT_EQ(h.ple->multipliers[0], (1ull << 44) + 1);  // above 2^32: must not be narrowed
    EXPECT_TRUE(m.layers()[0].ple.has_value());
    EXPECT_FALSE(m.layers()[1].ple.has_value());
    ASSERT_NE(m.mtp(), nullptr);
    EXPECT_EQ(m.mtp()->eh_proj.ne(0), 16);
}

TEST(Qwen4Load, RejectsEverySingleFault) {
    struct Case {
        const char* name;
        ErrorCode code;
        std::function<void(GgufSpec&)> edit;
    };
    const auto set = [](const char* key, const Bytes& v) {
        return [key = std::string("qwen4exp.") + key, v](GgufSpec& s) { s.kv(key, v); };
    };
    const std::vector<Case> cases{
        {"other architecture", ErrorCode::Unsupported, [](GgufSpec& s) { s.kv("general.architecture", v_str("qwen35")); }},
        {"missing key", ErrorCode::Model, [](GgufSpec& s) { s.drop_kv("qwen4exp.expert_count"); }},
        {"one stream", ErrorCode::Model, set("hyper_connection.count", v_u32(1))},
        {"more experts used than exist", ErrorCode::Model, set("expert_used_count", v_u32(5))},
        {"budget not a multiple of the block", ErrorCode::Model, set("attention.indexer.top_k", v_u32(9))},
        {"block of one", ErrorCode::Model, set("attention.compress_ratios", v_arr_i32({0, 1, 1}))},
        {"mixed blocks", ErrorCode::Unsupported, set("attention.compress_ratios", v_arr_i32({0, 4, 2}))},
        {"short ratios", ErrorCode::Model, set("attention.compress_ratios", v_arr_i32({0, 4}))},
        {"PLE on an attention layer", ErrorCode::Model, set("ple.layers", v_arr_i32({1}))},
        {"PLE layer out of range", ErrorCode::Model, set("ple.layers", v_arr_i32({7}))},
        {"overlapping PLE heads", ErrorCode::Model, set("ple.head_offsets", v_arr_u64({0, 9}))},
        {"empty PLE head", ErrorCode::Model, set("ple.head_vocab_sizes", v_arr_u64({10, 0}))},
        {"PLE row past int32", ErrorCode::Model, set("ple.head_offsets", v_arr_u64({0, 1ull << 31}))},
        {"short multipliers", ErrorCode::Model, set("ple.layer_multipliers", v_arr_u64({1, 2}))},
        {"PLE table too small", ErrorCode::Model, [](GgufSpec& s) { s.find("per_layer_token_embd.weight")->ne[1] = 16; }},
        {"inner size", ErrorCode::Model, set("ssm.inner_size", v_u32(12))},
        {"missing tensor", ErrorCode::Model, [](GgufSpec& s) { s.drop_tensor("blk.1.indexer.k_proj.weight"); }},
        {"expert shape", ErrorCode::Model, [](GgufSpec& s) { s.find("blk.0.ffn_up_exps.weight")->ne[2] = 3; }},
        {"unknown tensor", ErrorCode::Unsupported, [](GgufSpec& s) { s.tensor("blk.0.ffn_gate_up_exps.weight", {8, 12, 4}); }},
        {"vision tensor", ErrorCode::Unsupported, [](GgufSpec& s) { s.tensor("v.patch_embd.weight", {4}); }},
        {"MTP only", ErrorCode::Unsupported, [](GgufSpec& s) { s.drop_tensor("blk.0.hc_attn_norm.weight"); }},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        GgufSpec s = spec();
        c.edit(s);
        try {
            (void)load(s);
            ADD_FAILURE() << "accepted";
        } catch (const halo::Error& e) {
            EXPECT_EQ(e.code(), c.code) << e.what();
        }
    }
}

// Range-downloaded headers of unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL, original file names.
TEST(Qwen4Load, PublishedHeaders) {
    const auto path = ref_dir() / "qwen4-headers" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (!std::filesystem::exists(path)) GTEST_SKIP() << path << " not found";
    const Qwen4Model m = Qwen4Model::load(path, GgufMode::HeaderOnly);
    const auto& h = m.hparams();
    EXPECT_EQ(m.shards().size(), 2u);
    EXPECT_EQ(h.n_layer, 40u);
    EXPECT_EQ(h.n_embd, 2048u);
    EXPECT_EQ(h.n_vocab, 248320);
    EXPECT_EQ(h.n_expert, 256u);
    EXPECT_EQ(h.hc_dim, 8192u);
    if (!h.ple) GTEST_FAIL() << "the real header should carry the qwen4exp.ple keys";
    EXPECT_EQ(h.ple->layer, 1u);
    EXPECT_EQ(h.ple->n_heads, 16u);
    EXPECT_EQ(&m.ple_table().file(), &m.shards()[1]);
    EXPECT_NE(m.mtp(), nullptr);
    EXPECT_EQ(m.tokenizer().pre, "qwen4");
}

}  // namespace
