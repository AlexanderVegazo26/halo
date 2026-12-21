#pragma once
// CPU reference operators that only Qwen4 ("qwen4exp") needs (DECISIONS.md D-018). They extend
// the operator set of ops.h, which stays frozen (D-017), under the same conventions: float32,
// RowsView, Error(Kernel) on a shape mismatch, and results that are bit-identical for any pool
// size and for any split of a sequence into calls. GPU kernels are accepted only after
// differential tests against these functions.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "halo/backends/cpu/ops.h"
#include "halo/backends/cpu/thread_pool.h"
#include "halo/backends/cpu/views.h"

namespace halo::cpu {

/// GROUPED_RMS_NORM. Each row holds `groups` vectors of D elements; every one is normalized by
/// its own RMS and scaled by its own part of w. x, out: [T, groups * D]; w: [groups * D].
/// out may alias x.
void grouped_rms_norm(ConstRows x, std::size_t groups, std::span<const float> w, float eps, Rows out,
                      ThreadPool* pool = nullptr);

/// HC_MIX: gated mean over the residual streams,
///   out[t][i] = (1/S) sum_s xn[t][s][i] * sigmoid(gate[t][s][i]).
/// xn, gate: [T, S * E]; out: [T, E], disjoint from both.
void hc_mix(ConstRows xn, ConstRows gate, std::size_t streams, Rows out, ThreadPool* pool = nullptr);

/// HC_COMBINE: res[t][s] += block[t] * 2 * sigmoid(inject[t][s]).
/// res: [T, S * E] in/out; block: [T, E]; inject: [T, S]. An inject of 0 is a plain residual add.
void hc_combine(Rows res, ConstRows block, ConstRows inject, ThreadPool* pool = nullptr);

/// QSA_SELECT: the history cells one query attends, ascending.
///   q:       [heads * D] normalized and rotated indexer query
///   pooled:  [B, D] one pooled key per complete block of `block` consecutive cells
///   row:     history index of the query; it sees blocks whose last cell is <= row
///   top:     number of blocks to keep
/// A block scores sum_h max(0, q_h . key) / sqrt(D). The result is every cell of the `top` best
/// visible blocks plus the cells after the last visible block, up to and including `row`. Equal
/// scores keep the lower block, which llama.cpp leaves unspecified; blocks that no head matches
/// all score 0, so ties are common once a history exceeds the budget.
[[nodiscard]] std::vector<std::uint32_t> qsa_select(std::span<const float> q, ConstRows pooled, std::size_t heads,
                                                    std::size_t block, std::size_t top, std::size_t row);

/// ATTENTION_CELLS: attention_gqa for one query over the listed history cells only.
/// q, out: [n_head * head_dim]; k, v: [S, n_kv_head * head_dim]. With cells = 0 .. row this is
/// what attention_gqa computes for that row.
void attention_gqa_cells(const AttentionDims& dims, std::span<const float> q, const PagedRows& k, const PagedRows& v,
                         std::span<const std::uint32_t> cells, float scale, std::span<float> out);

struct ExpertWeight {
    std::uint32_t expert = 0;
    float weight = 0.0f;
};

/// MOE_ROUTE: softmax over all router logits, the `k` most probable experts (ties: lower index),
/// their probabilities renormalized to sum to 1 and multiplied by `scale`. Ascending by expert.
[[nodiscard]] std::vector<ExpertWeight> moe_route(std::span<const float> logits, std::size_t k, float scale = 1.0f);

/// CONV1D_DILATED: causal depthwise convolution without activation,
///   out[t][c] = sum_j weight[c][j] * xin[t - (K-1-j) * dilation][c],
/// where xin continues `history`: the previous (K-1) * dilation inputs, oldest first, zeros for
/// a fresh sequence; on return it holds the latest ones. x, out: [T, C], disjoint; weight: [C, K].
void causal_conv1d_dilated(ConstRows x, ConstRows weight, std::size_t dilation, Rows history, Rows out,
                           ThreadPool* pool = nullptr);

/// PLE_GATE: out[t][s] = value[t] * sigmoid(sgn(d) * sqrt(max(|d|, 1e-6))) with
/// d = (key[t][s] . query[t][s]) / sqrt(E). key, query, out: [T, S * E]; value: [T, E].
void ple_gate(ConstRows key, ConstRows query, ConstRows value, Rows out, ThreadPool* pool = nullptr);

}  // namespace halo::cpu
