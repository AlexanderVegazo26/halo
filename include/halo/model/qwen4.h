#pragma once
// Qwen4Model: a validated, typed view of a Qwen4 MoE GGUF ("qwen4exp" architecture, e.g.
// Qwen4-35B-A3B; DECISIONS.md D-018). Same contract as NormalizedModel (model.h): every expected
// tensor is checked for presence, dtype and shape, and any mismatch throws MODEL_ERROR naming it.
//
// What differs from qwen35: hyper-connections (HC) replace every layer norm, the feed-forward is
// a sparse mixture of experts, attention layers carry a QSA indexer, and one layer mixes in n-gram
// hash embeddings (PLE) read from a table of well over 100 million rows. That table is only ever
// read row by row, so it stays in the mmapped file and is never loaded as a whole.
//
// Lifetime: every WeightRef points into GGUF files owned by the model and stays valid for the
// model's lifetime, including after a move. Const methods are safe to call concurrently.

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "halo/model/gguf.h"
#include "halo/model/model.h"

namespace halo::model {

/// PLE n-gram hash embeddings (`qwen4exp.ple.*`).
struct Qwen4PleHParams {
    std::uint32_t layer = 0;            // the one layer that reads the table (a GDN layer)
    std::uint32_t ngram = 0;            // longest n-gram (3: bigram and trigram heads)
    std::uint32_t heads_per_ngram = 0;
    std::uint32_t n_heads = 0;          // (ngram - 1) * heads_per_ngram
    std::uint32_t row_dim = 0;          // embedding_length_per_layer_input; n_heads * row_dim = n_embd
    std::uint32_t conv_kernel = 0;      // depthwise causal conv, dilated by `ngram`
    std::uint32_t eos = 0;              // resets the n-gram window
    std::optional<std::uint32_t> image_token;  // hashed in place of image positions
    std::vector<std::uint64_t> multipliers;    // size ngram; exceed 2^32, must stay 64-bit
    std::vector<std::uint32_t> head_offsets;   // size n_heads: first table row of each head
    std::vector<std::uint32_t> head_sizes;     // size n_heads: rows of each head
};

struct Qwen4HParams {
    std::uint32_t context_length = 0;
    std::uint32_t n_embd = 0;
    std::uint32_t block_count = 0;           // trunk + MTP
    std::uint32_t nextn_predict_layers = 0;  // 0 or 1
    std::uint32_t n_layer = 0;               // trunk
    std::int64_t n_vocab = 0;
    std::vector<LayerKind> layer_kind;       // size block_count
    float rms_eps = 0.0f;

    // full attention
    std::uint32_t n_head = 0;
    std::uint32_t n_head_kv = 0;
    std::uint32_t head_dim = 0;              // key_length == value_length
    std::uint32_t rope_dim = 0;
    float rope_freq_base = 0.0f;
    // QSA: attend to the best `qsa_budget` cells, picked in blocks of `qsa_block`, plus the tail
    std::uint32_t qsa_heads = 0;
    std::uint32_t qsa_head_dim = 0;
    std::uint32_t qsa_budget = 0;            // attention.indexer.top_k
    std::uint32_t qsa_block = 0;             // attention.compress_ratios

    // Gated DeltaNet
    std::uint32_t gdn_conv_kernel = 0;
    std::uint32_t gdn_head_dim = 0;
    std::uint32_t gdn_k_heads = 0;
    std::uint32_t gdn_v_heads = 0;
    std::uint32_t gdn_key_dim = 0;
    std::uint32_t gdn_value_dim = 0;
    std::uint32_t gdn_conv_channels = 0;     // 2 * key_dim + value_dim

    // hyper-connections
    std::uint32_t hc = 0;                    // parallel residual streams
    std::uint32_t hc_rank = 0;
    std::uint32_t hc_dim = 0;                // hc * n_embd: width of the residual and of the MTP state

    // mixture of experts
    std::uint32_t n_expert = 0;
    std::uint32_t n_expert_used = 0;
    std::uint32_t n_ff_exp = 0;
    std::uint32_t n_ff_shexp = 0;
    float expert_weights_scale = 1.0f;

    std::optional<Qwen4PleHParams> ple;
};

/// Two projections of one input. Converters store them either as one matrix {in, a + b} (the
/// rows of `a`, then of `b`) or as two; exactly one form is present.
struct PairedWeight {
    WeightRef merged;
    WeightRef a, b;
};

struct HcWeights {
    WeightRef norm;            // {hc_dim}: one gamma per stream element, already 1 + w
    PairedWeight down_inject;  // down {hc_dim, hc_rank} | inject {hc_dim, hc}
    WeightRef up;              // {hc_rank, hc_dim}
};

/// The mixer in front of an LM head; it has no injection because nothing is added back.
struct HcHeadWeights {
    WeightRef norm, down, up;
};

struct Qwen4AttentionWeights {
    AttentionWeights attn;          // same tensors as qwen35
    WeightRef index_q, index_k;     // {n_embd, qsa_heads * qsa_head_dim}, {n_embd, qsa_head_dim}
    WeightRef index_q_norm, index_k_norm;
};

struct Qwen4GdnWeights {
    PairedWeight qkv_gate;    // qkv {n_embd, conv_channels} | output gate {n_embd, value_dim}
    PairedWeight beta_alpha;  // beta {n_embd, v_heads} | alpha {n_embd, v_heads}
    WeightRef conv1d, dt_bias, a, norm, out;
};

struct MoeWeights {
    WeightRef router;                      // {n_embd, n_expert}
    WeightRef gate, up, down;              // {in, out, n_expert}
    WeightRef sh_router;                   // {n_embd}
    WeightRef sh_gate, sh_up, sh_down;
};

struct PleWeights {
    WeightRef key, value;                    // {n_embd, hc_dim}, {n_embd, n_embd}
    WeightRef norm_key, norm_query, norm_conv;  // {hc_dim}
    WeightRef conv1d;                        // {conv_kernel, hc_dim}
};

struct Qwen4LayerWeights {
    std::uint32_t index = 0;
    LayerKind kind = LayerKind::GatedDeltaNet;
    HcWeights hc_mixer, hc_ffn;
    Qwen4AttentionWeights attn;  // iff FullAttention
    Qwen4GdnWeights gdn;         // iff GatedDeltaNet
    MoeWeights moe;
    std::optional<PleWeights> ple;
};

struct Qwen4MtpWeights {
    Qwen4LayerWeights block;
    WeightRef eh_proj;  // {2 * n_embd, n_embd}, applied to every stream
    WeightRef enorm;    // {n_embd}
    WeightRef hnorm;    // {hc_dim}: one RMS over the whole wide state
    HcHeadWeights head;
};

class Qwen4Model {
public:
    /// True if the header names the architecture this loader reads.
    [[nodiscard]] static bool matches(const GgufFile& f);

    /// Opens a qwen4exp GGUF; for a split model, `path` is the first shard.
    static Qwen4Model load(const std::filesystem::path& path, GgufMode mode = GgufMode::Full);
    /// The shards in order; the first holds the metadata.
    static Qwen4Model from_shards(std::vector<GgufFile> shards);

    [[nodiscard]] const Qwen4HParams& hparams() const noexcept { return hp_; }
    [[nodiscard]] std::span<const GgufFile> shards() const noexcept { return shards_; }
    [[nodiscard]] std::span<const Qwen4LayerWeights> layers() const noexcept { return layers_; }
    [[nodiscard]] const WeightRef& token_embd() const noexcept { return token_embd_; }
    [[nodiscard]] const WeightRef& output() const noexcept { return output_; }
    [[nodiscard]] const HcHeadWeights& head() const noexcept { return head_; }
    /// The PLE table {row_dim, rows}; empty when the model has no PLE layer.
    [[nodiscard]] const WeightRef& ple_table() const noexcept { return ple_table_; }
    /// Factor on every table row (FP8 tables keep their checkpoint scale); 1 when absent.
    [[nodiscard]] float ple_table_scale() const noexcept { return ple_table_scale_; }
    [[nodiscard]] const Qwen4MtpWeights* mtp() const noexcept { return mtp_ ? &*mtp_ : nullptr; }

    [[nodiscard]] TokenizerMetadata tokenizer() const { return tokenizer_metadata(shards_.front()); }
    [[nodiscard]] const std::vector<std::string>& warnings() const noexcept { return warnings_; }

private:
    Qwen4Model() = default;

    std::vector<GgufFile> shards_;  // never resized after binding: WeightRefs point into it
    Qwen4HParams hp_;
    std::vector<Qwen4LayerWeights> layers_;
    WeightRef token_embd_, output_, ple_table_;
    float ple_table_scale_ = 1.0f;
    HcHeadWeights head_;
    std::optional<Qwen4MtpWeights> mtp_;
    std::vector<std::string> warnings_;
};

}  // namespace halo::model
