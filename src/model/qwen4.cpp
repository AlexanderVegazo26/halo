#include "halo/model/qwen4.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <set>
#include <string>

#include "halo/core/error.h"
#include "halo/core/log.h"
#include "halo/model/gguf_shards.h"
#include "model/binding.h"

namespace halo::model {
namespace {

using namespace binding;  // NOLINT(google-build-using-namespace): private helpers of this module

constexpr std::string_view kArch = "qwen4exp";
constexpr std::uint32_t kMaxPleHeads = 64;
constexpr std::uint32_t kMaxPleNgram = 8;

// A required array of non-negative integers with at least `n_min` entries, at full 64-bit width
// (the PLE multipliers do not fit 32 bits).
std::vector<std::uint64_t> req_u64_array(const KeyReader& r, std::string_view key, std::size_t n_min) {
    const GgufFile& f = r.file();
    const GgufArray* a = f.get_array(r.key(key));
    if (a == nullptr) throw_error(ErrorCode::Model, "{}: missing required key {}", f.source(), r.key(key));
    if (!is_int_or_bool(a->elem_type) || a->elem_type == GgufType::Bool || a->size() < n_min) {
        throw_error(ErrorCode::Model, "{}: {} must be an integer array of at least {} entries", f.source(), r.key(key),
                    n_min);
    }
    std::vector<std::uint64_t> out(a->size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (!a->uints.empty()) {
            out[i] = a->uints[i];
        } else {
            if (a->ints[i] < 0) throw_error(ErrorCode::Model, "{}: {}[{}] is negative", f.source(), r.key(key), i);
            out[i] = static_cast<std::uint64_t>(a->ints[i]);
        }
    }
    return out;
}

// A per-block value stored as an array of block_count entries or as one scalar.
std::vector<std::uint64_t> per_block(const KeyReader& r, std::string_view key, std::uint32_t block_count) {
    const GgufFile& f = r.file();
    const GgufValue* v = f.find(r.key(key));
    if (v == nullptr) throw_error(ErrorCode::Model, "{}: missing required key {}", f.source(), r.key(key));
    if (v->type != GgufType::Array) return std::vector<std::uint64_t>(block_count, r.req_u32(key));
    auto a = req_u64_array(r, key, block_count);
    if (a.size() != block_count) {
        throw_error(ErrorCode::Model, "{}: {} has length {}, expected block_count {}", f.source(), r.key(key), a.size(),
                    block_count);
    }
    return a;
}

void read_layer_kinds(const KeyReader& r, Qwen4HParams& h) {
    const GgufFile& f = r.file();
    const std::uint32_t interval = r.opt_u32("full_attention_interval", 4, false);
    check_dim(f, "full_attention_interval", interval, 1, kMaxBlocks);
    const GgufArray* rl = f.get_array(r.key("attention.recurrent_layers"));
    if (rl != nullptr && (!is_int_or_bool(rl->elem_type) || rl->size() != h.block_count)) {
        throw_error(ErrorCode::Model, "{}: {} must be a bool/int array of block_count {} entries", f.source(),
                    r.key("attention.recurrent_layers"), h.block_count);
    }
    h.layer_kind.resize(h.block_count);
    for (std::uint32_t i = 0; i < h.block_count; ++i) {
        const bool recurrent = rl != nullptr ? array_int(*rl, i) != 0 : i < h.n_layer && (i + 1) % interval != 0;
        if (recurrent && i >= h.n_layer) {
            throw_error(ErrorCode::Model, "{}: MTP block {} is marked recurrent; MTP blocks are full attention",
                        f.source(), i);
        }
        h.layer_kind[i] = recurrent ? LayerKind::GatedDeltaNet : LayerKind::FullAttention;
    }
}

void read_qsa(const KeyReader& r, Qwen4HParams& h) {
    const GgufFile& f = r.file();
    h.qsa_heads = r.req_u32("attention.indexer.head_count");
    h.qsa_head_dim = r.req_u32("attention.indexer.key_length");
    h.qsa_budget = r.req_u32("attention.indexer.top_k");
    check_dim(f, "attention.indexer.head_count", h.qsa_heads, 1, 1u << 10);
    check_dim(f, "attention.indexer.key_length", h.qsa_head_dim, h.rope_dim, 1u << 16);
    check_dim(f, "attention.indexer.top_k", h.qsa_budget);
    const auto ratios = per_block(r, "attention.compress_ratios", h.block_count);
    for (std::uint32_t i = 0; i < h.block_count; ++i) {
        if (h.layer_kind[i] == LayerKind::GatedDeltaNet) continue;
        check_dim(f, std::format("attention.compress_ratios[{}]", i), ratios[i], 2, h.qsa_budget);
        if (h.qsa_block != 0 && ratios[i] != h.qsa_block) {
            throw_error(ErrorCode::Unsupported, "{}: attention layers use different compress ratios ({} and {})",
                        f.source(), h.qsa_block, ratios[i]);
        }
        h.qsa_block = static_cast<std::uint32_t>(ratios[i]);
    }
    if (h.qsa_block == 0) throw_error(ErrorCode::Model, "{}: the model has no attention layer", f.source());
    if (h.qsa_budget % h.qsa_block != 0) {
        throw_error(ErrorCode::Model, "{}: attention.indexer.top_k {} is not a multiple of the compress ratio {}",
                    f.source(), h.qsa_budget, h.qsa_block);
    }
}

std::optional<Qwen4PleHParams> read_ple(const KeyReader& r, const Qwen4HParams& h) {
    const GgufFile& f = r.file();
    if (f.find(r.key("ple.layers")) == nullptr) return std::nullopt;
    const auto layers = req_u64_array(r, "ple.layers", 0);
    if (layers.empty()) return std::nullopt;
    if (layers.size() != 1) {
        throw_error(ErrorCode::Unsupported, "{}: {} PLE layers; only one is supported", f.source(), layers.size());
    }
    if (layers[0] >= h.n_layer || h.layer_kind[layers[0]] != LayerKind::GatedDeltaNet) {
        throw_error(ErrorCode::Model, "{}: PLE layer {} is not a recurrent trunk layer", f.source(), layers[0]);
    }
    Qwen4PleHParams p;
    p.layer = static_cast<std::uint32_t>(layers[0]);
    p.ngram = r.req_u32("ple.ngram_size");
    p.heads_per_ngram = r.req_u32("ple.heads_per_ngram");
    p.conv_kernel = r.req_u32("ple.conv_kernel");
    p.eos = r.req_u32("ple.eos_token_id");
    p.image_token = f.get_u32(r.key("ple.image_token_id"));
    p.row_dim = r.req_u32("embedding_length_per_layer_input");
    check_dim(f, "ple.ngram_size", p.ngram, 2, kMaxPleNgram);
    check_dim(f, "ple.heads_per_ngram", p.heads_per_ngram, 1, kMaxPleHeads);
    check_dim(f, "ple.conv_kernel", p.conv_kernel, 1, 64);
    check_dim(f, "embedding_length_per_layer_input", p.row_dim);
    p.n_heads = (p.ngram - 1) * p.heads_per_ngram;
    check_dim(f, "PLE head count", p.n_heads, 1, kMaxPleHeads);
    if (std::uint64_t{p.n_heads} * p.row_dim != h.n_embd) {
        throw_error(ErrorCode::Model, "{}: {} PLE heads of {} do not make embedding_length {}", f.source(), p.n_heads,
                    p.row_dim, h.n_embd);
    }
    p.multipliers = req_u64_array(r, "ple.layer_multipliers", p.ngram);
    const auto offsets = req_u64_array(r, "ple.head_offsets", p.n_heads);
    const auto sizes = req_u64_array(r, "ple.head_vocab_sizes", p.n_heads);
    constexpr std::uint64_t kMaxRow = std::numeric_limits<std::int32_t>::max();
    for (std::uint32_t i = 0; i < p.n_heads; ++i) {
        if (sizes[i] == 0 || sizes[i] > kMaxRow || offsets[i] > kMaxRow - sizes[i]) {
            throw_error(ErrorCode::Model, "{}: PLE head {} covers an invalid row range", f.source(), i);
        }
        // Overlapping heads mean corrupt metadata, e.g. integers rounded through a float type.
        for (std::uint32_t j = 0; j < i; ++j) {
            if (offsets[i] < offsets[j] + sizes[j] && offsets[j] < offsets[i] + sizes[i]) {
                throw_error(ErrorCode::Model, "{}: PLE heads {} and {} have overlapping row ranges", f.source(), j, i);
            }
        }
        p.head_offsets.push_back(static_cast<std::uint32_t>(offsets[i]));
        p.head_sizes.push_back(static_cast<std::uint32_t>(sizes[i]));
    }
    return p;
}

Qwen4HParams read_hparams(const GgufFile& f, std::vector<std::string>& warnings) {
    const KeyReader r(f, kArch, warnings);
    Qwen4HParams h;
    h.context_length = r.req_u32("context_length");
    h.n_embd = r.req_u32("embedding_length");
    h.block_count = r.req_u32("block_count");
    h.nextn_predict_layers = r.opt_u32("nextn_predict_layers", 0, false);
    check_dim(f, "context_length", h.context_length, 1, 1u << 31);
    check_dim(f, "embedding_length", h.n_embd);
    check_dim(f, "block_count", h.block_count, 1, kMaxBlocks);
    check_dim(f, "nextn_predict_layers", h.nextn_predict_layers, 0, 1);
    if (h.nextn_predict_layers >= h.block_count) {
        throw_error(ErrorCode::Model, "{}: no trunk layers (block_count {}, nextn_predict_layers {})", f.source(),
                    h.block_count, h.nextn_predict_layers);
    }
    h.n_layer = h.block_count - h.nextn_predict_layers;
    h.rms_eps = r.req_f32("attention.layer_norm_rms_epsilon");
    if (!(std::isfinite(h.rms_eps) && h.rms_eps > 0.0f && h.rms_eps < 1.0f)) {
        throw_error(ErrorCode::Model, "{}: invalid layer_norm_rms_epsilon {}", f.source(), h.rms_eps);
    }

    h.n_head = r.req_u32("attention.head_count");
    check_dim(f, "attention.head_count", h.n_head, 1, 1u << 16);
    h.n_head_kv = r.opt_u32("attention.head_count_kv", h.n_head, true);
    check_dim(f, "attention.head_count_kv", h.n_head_kv, 1, h.n_head);
    h.head_dim = r.opt_u32("attention.key_length", h.n_embd / h.n_head, true);
    check_dim(f, "attention.key_length", h.head_dim, 1, 1u << 16);
    if (h.n_head % h.n_head_kv != 0) {
        throw_error(ErrorCode::Model, "{}: head_count {} is not a multiple of head_count_kv {}", f.source(), h.n_head,
                    h.n_head_kv);
    }
    if (r.opt_u32("attention.value_length", h.head_dim, false) != h.head_dim) {
        throw_error(ErrorCode::Unsupported, "{}: attention.value_length differs from key_length {}", f.source(),
                    h.head_dim);
    }
    h.rope_dim = r.opt_u32("rope.dimension_count", h.head_dim, true);
    h.rope_freq_base = r.opt_f32("rope.freq_base", 10000.0f);
    if (h.rope_dim == 0 || h.rope_dim > h.head_dim || h.rope_dim % 2 != 0) {
        throw_error(ErrorCode::Model, "{}: rope.dimension_count {} must be even and in [2, {}]", f.source(), h.rope_dim,
                    h.head_dim);
    }
    if (!(std::isfinite(h.rope_freq_base) && h.rope_freq_base > 0.0f)) {
        throw_error(ErrorCode::Model, "{}: invalid rope.freq_base {}", f.source(), h.rope_freq_base);
    }
    read_layer_kinds(r, h);
    read_qsa(r, h);

    h.gdn_conv_kernel = r.req_u32("ssm.conv_kernel");
    h.gdn_head_dim = r.req_u32("ssm.state_size");
    h.gdn_k_heads = r.req_u32("ssm.group_count");
    h.gdn_v_heads = r.req_u32("ssm.time_step_rank");
    check_dim(f, "ssm.conv_kernel", h.gdn_conv_kernel, 2, 64);
    check_dim(f, "ssm.state_size", h.gdn_head_dim, 1, 1u << 16);
    check_dim(f, "ssm.group_count", h.gdn_k_heads, 1, 1u << 16);
    check_dim(f, "ssm.time_step_rank", h.gdn_v_heads, 1, 1u << 16);
    h.gdn_key_dim = mul32(f, "gdn key dim", h.gdn_k_heads, h.gdn_head_dim);
    h.gdn_value_dim = mul32(f, "gdn value dim", h.gdn_v_heads, h.gdn_head_dim);
    h.gdn_conv_channels = 2 * h.gdn_key_dim + h.gdn_value_dim;
    if (h.gdn_v_heads % h.gdn_k_heads != 0 || r.req_u32("ssm.inner_size") != h.gdn_value_dim) {
        throw_error(ErrorCode::Model, "{}: inconsistent ssm.* keys ({} key heads, {} value heads of {}, inner_size {})",
                    f.source(), h.gdn_k_heads, h.gdn_v_heads, h.gdn_head_dim, r.req_u32("ssm.inner_size"));
    }

    h.hc = r.req_u32("hyper_connection.count");
    h.hc_rank = r.req_u32("hyper_connection.low_rank");
    check_dim(f, "hyper_connection.count", h.hc, 2, 64);
    check_dim(f, "hyper_connection.low_rank", h.hc_rank);
    h.hc_dim = mul32(f, "hyper-connection width", h.hc, h.n_embd);

    h.n_expert = r.req_u32("expert_count");
    h.n_expert_used = r.req_u32("expert_used_count");
    h.n_ff_exp = r.req_u32("expert_feed_forward_length");
    h.n_ff_shexp = r.req_u32("expert_shared_feed_forward_length");
    check_dim(f, "expert_count", h.n_expert, 1, 1u << 16);
    check_dim(f, "expert_used_count", h.n_expert_used, 1, h.n_expert);
    check_dim(f, "expert_feed_forward_length", h.n_ff_exp);
    check_dim(f, "expert_shared_feed_forward_length", h.n_ff_shexp);
    const auto scale = f.get_float(r.key("expert_weights_scale"));
    if (scale && *scale != 0.0) h.expert_weights_scale = static_cast<float>(*scale);  // 0 means "not scaled"

    h.ple = read_ple(r, h);
    return h;
}

// ---- tensors --------------------------------------------------------------------------------

PairedWeight bind_pair(TensorBinder& b, const std::string& merged, const std::string& a, const std::string& c,
                       std::int64_t in, std::int64_t n_a, std::int64_t n_b) {
    PairedWeight p;
    p.merged = b.bind(merged, {in, n_a + n_b}, Policy::Matrix, false);
    if (!p.merged.present()) {
        p.a = b.bind(a, {in, n_a}, Policy::Matrix, true);
        p.b = b.bind(c, {in, n_b}, Policy::Matrix, true);
    }
    return p;
}

HcWeights bind_hc(TensorBinder& b, const Qwen4HParams& h, std::uint32_t il, std::string_view which) {
    const auto name = [&](std::string_view s) { return blk(il, std::format("hc_{}_{}.weight", which, s)); };
    HcWeights w;
    w.norm = b.bind(name("norm"), {h.hc_dim}, Policy::Vector, true);
    w.up = b.bind(name("up"), {h.hc_rank, h.hc_dim}, Policy::Matrix, true);
    w.down_inject = bind_pair(b, name("down_inject"), name("down"), name("inject"), h.hc_dim, h.hc_rank, h.hc);
    return w;
}

HcHeadWeights bind_hc_head(TensorBinder& b, const Qwen4HParams& h, const std::string& prefix) {
    return {.norm = b.bind(prefix + "norm.weight", {h.hc_dim}, Policy::Vector, true),
            .down = b.bind(prefix + "down.weight", {h.hc_dim, h.hc_rank}, Policy::Matrix, true),
            .up = b.bind(prefix + "up.weight", {h.hc_rank, h.hc_dim}, Policy::Matrix, true)};
}

Qwen4LayerWeights bind_layer(TensorBinder& b, const Qwen4HParams& h, std::uint32_t il) {
    const std::int64_t E = h.n_embd;
    const auto vec = [&](std::string_view s, std::int64_t n) { return b.bind(blk(il, s), {n}, Policy::Vector, true); };
    const auto mat = [&](std::string_view s, std::int64_t in, std::int64_t out) {
        return b.bind(blk(il, s), {in, out}, Policy::Matrix, true);
    };
    const auto experts = [&](std::string_view s, std::int64_t in, std::int64_t out) {
        return b.bind(blk(il, s), {in, out, h.n_expert}, Policy::Matrix, true);
    };
    Qwen4LayerWeights L;
    L.index = il;
    L.kind = h.layer_kind[il];
    L.hc_mixer = bind_hc(b, h, il, "attn");
    L.hc_ffn = bind_hc(b, h, il, "ffn");
    if (L.kind == LayerKind::FullAttention) {
        const std::int64_t q = std::int64_t{h.n_head} * h.head_dim;
        const std::int64_t kv = std::int64_t{h.n_head_kv} * h.head_dim;
        L.attn.attn = {.q = mat("attn_q.weight", E, 2 * q),
                       .k = mat("attn_k.weight", E, kv),
                       .v = mat("attn_v.weight", E, kv),
                       .output = mat("attn_output.weight", q, E),
                       .q_norm = vec("attn_q_norm.weight", h.head_dim),
                       .k_norm = vec("attn_k_norm.weight", h.head_dim)};
        L.attn.index_q = mat("indexer.q_proj.weight", E, std::int64_t{h.qsa_heads} * h.qsa_head_dim);
        L.attn.index_k = mat("indexer.k_proj.weight", E, h.qsa_head_dim);
        L.attn.index_q_norm = vec("indexer.q_norm.weight", h.qsa_head_dim);
        L.attn.index_k_norm = vec("indexer.k_norm.weight", h.qsa_head_dim);
    } else {
        L.gdn.qkv_gate = bind_pair(b, blk(il, "attn_qkv_gate.weight"), blk(il, "attn_qkv.weight"),
                                   blk(il, "attn_gate.weight"), E, h.gdn_conv_channels, h.gdn_value_dim);
        L.gdn.beta_alpha = bind_pair(b, blk(il, "ssm_beta_alpha.weight"), blk(il, "ssm_beta.weight"),
                                     blk(il, "ssm_alpha.weight"), E, h.gdn_v_heads, h.gdn_v_heads);
        L.gdn.conv1d = b.bind(blk(il, "ssm_conv1d.weight"), {h.gdn_conv_kernel, h.gdn_conv_channels}, Policy::Vector, true);
        L.gdn.dt_bias = vec("ssm_dt.bias", h.gdn_v_heads);
        L.gdn.a = vec("ssm_a", h.gdn_v_heads);
        L.gdn.norm = vec("ssm_norm.weight", h.gdn_head_dim);
        L.gdn.out = mat("ssm_out.weight", h.gdn_value_dim, E);
    }
    L.moe = {.router = mat("ffn_gate_inp.weight", E, h.n_expert),
             .gate = experts("ffn_gate_exps.weight", E, h.n_ff_exp),
             .up = experts("ffn_up_exps.weight", E, h.n_ff_exp),
             .down = experts("ffn_down_exps.weight", h.n_ff_exp, E),
             .sh_router = vec("ffn_gate_inp_shexp.weight", E),
             .sh_gate = mat("ffn_gate_shexp.weight", E, h.n_ff_shexp),
             .sh_up = mat("ffn_up_shexp.weight", E, h.n_ff_shexp),
             .sh_down = mat("ffn_down_shexp.weight", h.n_ff_shexp, E)};
    if (h.ple && h.ple->layer == il) {
        L.ple = PleWeights{.key = mat("ple_key.weight", E, h.hc_dim),
                           .value = mat("ple_value.weight", E, E),
                           .norm_key = vec("ple_norm_key.weight", h.hc_dim),
                           .norm_query = vec("ple_norm_query.weight", h.hc_dim),
                           .norm_conv = vec("ple_norm_conv.weight", h.hc_dim),
                           .conv1d = b.bind(blk(il, "ple_conv1d.weight"), {h.ple->conv_kernel, h.hc_dim}, Policy::Vector, true)};
    }
    return L;
}

const GgufTensorInfo* find_in(std::span<const GgufFile> shards, std::string_view name) {
    for (const GgufFile& f : shards) {
        if (const GgufTensorInfo* t = f.find_tensor(name)) return t;
    }
    return nullptr;
}

}  // namespace

bool Qwen4Model::matches(const GgufFile& f) {
    const std::string* arch = f.get_string("general.architecture");
    return arch != nullptr && *arch == kArch;
}

Qwen4Model Qwen4Model::load(const std::filesystem::path& path, GgufMode mode) {
    return from_shards(open_shards(path, mode));
}

Qwen4Model Qwen4Model::from_shards(std::vector<GgufFile> shards) {
    HALO_CHECK(!shards.empty(), ErrorCode::Api, "Qwen4Model: no GGUF file");
    Qwen4Model m;
    m.shards_ = std::move(shards);
    const GgufFile& f = m.shards_.front();
    if (!matches(f)) throw_error(ErrorCode::Unsupported, "{}: not a '{}' model", f.source(), kArch);
    for (const GgufFile& s : m.shards_) {
        for (const GgufTensorInfo& t : s.tensors()) {
            if (is_vision_tensor(t.name)) {
                throw_error(ErrorCode::Unsupported, "{}: vision tower tensor '{}' found; vision input is not supported",
                            s.source(), t.name);
            }
        }
    }
    m.hp_ = read_hparams(f, m.warnings_);
    Qwen4HParams& h = m.hp_;

    const GgufTensorInfo* te = find_in(m.shards_, "token_embd.weight");
    if (te == nullptr) throw_error(ErrorCode::Model, "{}: missing tensor 'token_embd.weight'", f.source());
    if (te->ne[1] < 1 || te->ne[1] > (1 << 24)) {
        throw_error(ErrorCode::Model, "{}: token_embd.weight vocabulary size {} out of range", f.source(), te->ne[1]);
    }
    h.n_vocab = te->ne[1];
    if (h.nextn_predict_layers > 0 && find_in(m.shards_, "blk.0.hc_attn_norm.weight") == nullptr) {
        throw_error(ErrorCode::Unsupported, "{}: this is an MTP-only GGUF; load a file that includes the trunk layers",
                    f.source());
    }

    std::vector<const GgufFile*> files;
    files.reserve(m.shards_.size());
    for (const GgufFile& s : m.shards_) files.push_back(&s);
    std::set<std::string> consumed;
    TensorBinder b(files, consumed);
    m.token_embd_ = b.bind("token_embd.weight", {h.n_embd, h.n_vocab}, Policy::Matrix, true);
    m.output_ = b.bind("output.weight", {h.n_embd, h.n_vocab}, Policy::Matrix, false);
    if (!m.output_.present()) {
        m.output_ = m.token_embd_;
        m.warnings_.emplace_back("output.weight absent; LM head tied to token_embd.weight");
    }
    m.head_ = bind_hc_head(b, h, "output_hc_");
    if (h.ple) {
        std::uint64_t need = 0;
        for (std::uint32_t i = 0; i < h.ple->n_heads; ++i) {
            need = std::max(need, std::uint64_t{h.ple->head_offsets[i]} + h.ple->head_sizes[i]);
        }
        const GgufTensorInfo* t = find_in(m.shards_, "per_layer_token_embd.weight");
        // The converter pads the table, so its row count comes from the tensor.
        const std::int64_t rows = t != nullptr ? t->ne[1] : static_cast<std::int64_t>(need);
        if (rows < static_cast<std::int64_t>(need) || rows > std::numeric_limits<std::int32_t>::max()) {
            throw_error(ErrorCode::Model, "{}: per_layer_token_embd.weight has {} rows; the PLE heads need {}", f.source(),
                        rows, need);
        }
        m.ple_table_ = b.bind("per_layer_token_embd.weight", {h.ple->row_dim, rows}, Policy::Matrix, true);
        const WeightRef scale = b.bind("per_layer_token_embd.scale", {1}, Policy::Vector, false);
        if (scale.present() && f.has_tensor_data()) {
            if (scale.type() != DType::F32) {
                throw_error(ErrorCode::Model, "{}: per_layer_token_embd.scale must be F32", f.source());
            }
            std::memcpy(&m.ple_table_scale_, scale.data().data(), sizeof(float));
        }
    }
    m.layers_.reserve(h.n_layer);
    for (std::uint32_t il = 0; il < h.n_layer; ++il) m.layers_.push_back(bind_layer(b, h, il));
    if (h.nextn_predict_layers > 0) {
        const std::uint32_t il = h.n_layer;
        Qwen4MtpWeights mtp;
        mtp.block = bind_layer(b, h, il);
        mtp.eh_proj = b.bind(blk(il, "nextn.eh_proj.weight"), {2 * std::int64_t{h.n_embd}, h.n_embd}, Policy::Matrix, true);
        mtp.enorm = b.bind(blk(il, "nextn.enorm.weight"), {h.n_embd}, Policy::Vector, true);
        mtp.hnorm = b.bind(blk(il, "nextn.hnorm.weight"), {h.hc_dim}, Policy::Vector, true);
        mtp.head = bind_hc_head(b, h, blk(il, "nextn.hc_head_"));
        m.mtp_ = mtp;
    }
    for (const GgufFile& s : m.shards_) {
        for (const GgufTensorInfo& t : s.tensors()) {
            if (consumed.contains(t.name)) continue;
            // Rejected, not ignored: converters merge tensors that share an input, so an unknown
            // name most likely is a layout variant that this loader would compute wrongly.
            throw_error(ErrorCode::Unsupported, "{}: unrecognized tensor '{}'", s.source(), t.name);
        }
    }
    check_tokenizer(f, m.warnings_, h.n_vocab);
    HALO_DEBUG("model", "loaded {}: {} shard(s), {} trunk layers, MTP {}", f.source(), m.shards_.size(), h.n_layer,
               m.mtp_ ? "embedded" : "none");
    return m;
}

}  // namespace halo::model
