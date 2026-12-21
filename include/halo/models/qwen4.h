#pragma once
// Qwen4 ("qwen4exp") CPU reference forward (DECISIONS.md D-018): trunk and MTP block, one
// sequence per call, float32. It defines the numerics that the GPU path must reproduce and is
// checked against llama.cpp on a tiny model (python/tools/make_tiny_qwen4.py). It is not a
// serving path: weights are dequantized on every use.
//
// A Qwen4 is immutable after construction and shares its ThreadPool, which serializes; forward()
// may be called from several threads with different sequences. The model must outlive it.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "halo/backends/cpu/thread_pool.h"
#include "halo/model/qwen4.h"

namespace halo::models {

/// The table rows (one per PLE head) that a token reads. `previous` holds the preceding tokens
/// of the sequence, oldest first; missing ones count as EOS, and an EOS hides everything before it.
[[nodiscard]] std::vector<std::int32_t> ple_rows(const model::Qwen4PleHParams& p, std::int32_t token,
                                                 std::span<const std::int32_t> previous);

/// K/V and indexer state of one attention layer.
struct Qwen4AttentionState {
    std::vector<float> k, v;        // [cells, n_head_kv * head_dim], rotated keys
    std::vector<float> index_raw;   // [cells in the open block, qsa_head_dim], fewer than qsa_block rows
    std::vector<float> index_pool;  // [complete blocks, qsa_head_dim], normalized and rotated
    std::int32_t open_block_pos = 0;  // position of the open block's first cell
};

struct Qwen4GdnState {
    std::vector<float> conv;   // [conv_kernel - 1, conv_channels]
    std::vector<float> state;  // [v_heads, head_dim, head_dim]
};

/// All state of one sequence. A copy is an independent snapshot, which is how the reference path
/// rolls back rejected drafts.
struct Qwen4Sequence {
    std::size_t length = 0;             // trunk tokens
    std::vector<Qwen4AttentionState> attention;  // by trunk layer; empty for GDN layers
    std::vector<Qwen4GdnState> gdn;              // by trunk layer; empty for attention layers
    std::vector<float> ple_conv;        // [(conv_kernel - 1) * ngram, hc_dim]
    std::vector<std::int32_t> recent;   // the last ngram - 1 tokens
    std::size_t mtp_length = 0;         // cells of the MTP block
    Qwen4AttentionState mtp;
};

struct Qwen4Output {
    std::vector<float> logits;  // [rows, n_vocab]: every input row, or only the last one
    std::vector<float> hidden;  // [T, hc_dim]: the residual that the MTP block reads
};

class Qwen4 {
public:
    /// `pool` may be null (single-threaded). Results do not depend on it.
    explicit Qwen4(const model::Qwen4Model& model, cpu::ThreadPool* pool = nullptr);
    ~Qwen4();
    Qwen4(const Qwen4&) = delete;
    Qwen4& operator=(const Qwen4&) = delete;

    [[nodiscard]] Qwen4Sequence make_sequence() const;

    /// Appends `tokens` to the sequence. On an exception the sequence is unchanged. Splitting a
    /// prompt into several calls gives bit-identical results.
    Qwen4Output forward(Qwen4Sequence& seq, std::span<const std::int32_t> tokens, bool all_logits = false) const;

    /// One MTP step over T rows: row i pairs tokens[i], the token at position first_pos + i, with
    /// the wide hidden state [hc_dim] of the position before it. `logits` predict the token after
    /// tokens[i]; `hidden` feeds the next draft. Error(Config) if the model has no MTP block.
    Qwen4Output mtp_forward(Qwen4Sequence& seq, std::span<const std::int32_t> tokens, std::span<const float> hidden,
                            std::int32_t first_pos, bool all_logits = false) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace halo::models
