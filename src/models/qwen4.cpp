#include "halo/models/qwen4.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

#include "halo/backends/cpu/ops.h"
#include "halo/backends/cpu/qwen4_ops.h"
#include "halo/core/error.h"
#include "halo/models/qwen35.h"
#include "halo/tensor/quant.h"

namespace halo::models {
namespace {

using cpu::ConstRows;
using cpu::Rows;
using cpu::WeightMatrix;
using model::LayerKind;
using model::Qwen4HParams;
using model::WeightRef;

/// Dense row-major [rows, cols] scratch tensor.
struct Tensor {
    std::size_t rows, cols;
    std::vector<float> data;

    Tensor(std::size_t r, std::size_t c) : rows(r), cols(c), data(r * c) {}
    [[nodiscard]] Rows all() { return {data.data(), rows, cols, cols}; }
    [[nodiscard]] ConstRows all() const { return {data.data(), rows, cols, cols}; }
    /// Columns [first, first + n) of every row.
    [[nodiscard]] Rows part(std::size_t first, std::size_t n) { return {data.data() + first, rows, n, cols}; }
    [[nodiscard]] ConstRows part(std::size_t first, std::size_t n) const { return {data.data() + first, rows, n, cols}; }
    /// The same elements as rows of `n`, e.g. one row per head.
    [[nodiscard]] Rows split(std::size_t n) { return {data.data(), rows * cols / n, n, n}; }
    [[nodiscard]] ConstRows split(std::size_t n) const { return {data.data(), rows * cols / n, n, n}; }
};

/// Matrix `index` of a {in, out, count} tensor.
WeightMatrix expert_matrix(const WeightRef& w, std::size_t index) {
    const auto& info = w.info();
    const auto cols = static_cast<std::size_t>(info.ne[0]);
    const auto rows = static_cast<std::size_t>(info.ne[1]);
    const std::size_t rb = tensor::row_bytes(info.type, info.ne[0]);
    HALO_CHECK(index < static_cast<std::size_t>(info.ne[2]) && w.data().size() / rb >= (index + 1) * rows, ErrorCode::Model,
               "tensor {}: no expert {}", info.name, index);
    const std::byte* base = w.data().data() + index * rows * rb;
    return WeightMatrix::dequantized(rows, cols, [type = info.type, base, rb, cols](std::size_t first, std::size_t n, std::span<float> out) {
        tensor::dequantize_row(type, base + first * rb, out.data(), static_cast<std::int64_t>(n * cols));
    });
}

struct Pair {
    std::vector<WeightMatrix> parts;  // {merged} or {a, b}

    explicit Pair(const model::PairedWeight& w) {
        if (w.merged.present()) {
            parts.push_back(weight_matrix(w.merged));
        } else {
            parts.push_back(weight_matrix(w.a));
            parts.push_back(weight_matrix(w.b));
        }
    }
    [[nodiscard]] Tensor apply(ConstRows x, cpu::ThreadPool* pool) const {
        std::size_t cols = 0;
        for (const auto& p : parts) cols += p.rows();
        Tensor y(x.rows(), cols);
        std::size_t at = 0;
        for (const auto& p : parts) {
            cpu::matmul(x, p, y.part(at, p.rows()), pool);
            at += p.rows();
        }
        return y;
    }
};

struct Hc {
    std::vector<float> norm;
    Pair down_inject;
    WeightMatrix up;
    explicit Hc(const model::HcWeights& w) : norm(weight_vector(w.norm)), down_inject(w.down_inject), up(weight_matrix(w.up)) {}
};

struct HcHead {
    std::vector<float> norm;
    WeightMatrix down, up;
    explicit HcHead(const model::HcHeadWeights& w) : norm(weight_vector(w.norm)), down(weight_matrix(w.down)), up(weight_matrix(w.up)) {}
};

struct Attention {
    WeightMatrix q, k, v, out, index_q, index_k;
    std::vector<float> q_norm, k_norm, index_q_norm, index_k_norm;
    explicit Attention(const model::Qwen4AttentionWeights& w)
        : q(weight_matrix(w.attn.q)), k(weight_matrix(w.attn.k)), v(weight_matrix(w.attn.v)), out(weight_matrix(w.attn.output)),
          index_q(weight_matrix(w.index_q)), index_k(weight_matrix(w.index_k)), q_norm(weight_vector(w.attn.q_norm)),
          k_norm(weight_vector(w.attn.k_norm)), index_q_norm(weight_vector(w.index_q_norm)),
          index_k_norm(weight_vector(w.index_k_norm)) {}
};

struct Gdn {
    Pair qkv_gate, beta_alpha;
    std::vector<float> conv, dt_bias, a, norm;
    WeightMatrix out;
    explicit Gdn(const model::Qwen4GdnWeights& w)
        : qkv_gate(w.qkv_gate), beta_alpha(w.beta_alpha), conv(weight_vector(w.conv1d)), dt_bias(weight_vector(w.dt_bias)),
          a(weight_vector(w.a)), norm(weight_vector(w.norm)), out(weight_matrix(w.out)) {}
};

struct Expert {
    WeightMatrix gate, up, down;
};

struct Moe {
    WeightMatrix router;
    std::vector<Expert> experts;
    std::vector<float> sh_router;
    Expert shared;
    Moe(const model::MoeWeights& w, std::size_t n_expert)
        : router(weight_matrix(w.router)), sh_router(weight_vector(w.sh_router)),
          shared{weight_matrix(w.sh_gate), weight_matrix(w.sh_up), weight_matrix(w.sh_down)} {
        experts.reserve(n_expert);
        for (std::size_t e = 0; e < n_expert; ++e) {
            experts.emplace_back(expert_matrix(w.gate, e), expert_matrix(w.up, e), expert_matrix(w.down, e));
        }
    }
};

struct Ple {
    WeightMatrix key, value;
    std::vector<float> norm_key, norm_query, norm_conv, conv;
    explicit Ple(const model::PleWeights& w)
        : key(weight_matrix(w.key)), value(weight_matrix(w.value)), norm_key(weight_vector(w.norm_key)),
          norm_query(weight_vector(w.norm_query)), norm_conv(weight_vector(w.norm_conv)), conv(weight_vector(w.conv1d)) {}
};

struct Layer {
    Hc hc_mixer, hc_ffn;
    std::optional<Attention> attn;
    std::optional<Gdn> gdn;
    Moe moe;
    std::optional<Ple> ple;
    Layer(const model::Qwen4LayerWeights& w, std::size_t n_expert)
        : hc_mixer(w.hc_mixer), hc_ffn(w.hc_ffn), moe(w.moe, n_expert) {
        if (w.kind == LayerKind::FullAttention) {
            attn.emplace(w.attn);
        } else {
            gdn.emplace(w.gdn);
        }
        if (w.ple) ple.emplace(*w.ple);
    }
};

struct Mtp {
    Layer block;
    WeightMatrix eh_proj;
    std::vector<float> enorm, hnorm;
    HcHead head;
    Mtp(const model::Qwen4MtpWeights& w, std::size_t n_expert)
        : block(w.block, n_expert), eh_proj(weight_matrix(w.eh_proj)), enorm(weight_vector(w.enorm)),
          hnorm(weight_vector(w.hnorm)), head(w.head) {}
};

void scale_in_place(Rows x, float s) {
    for (std::size_t r = 0; r < x.rows(); ++r) {
        for (float& v : x.row(r)) v *= s;
    }
}

void append(std::vector<float>& to, ConstRows rows) {
    for (std::size_t r = 0; r < rows.rows(); ++r) to.insert(to.end(), rows.row(r).begin(), rows.row(r).end());
}

}  // namespace

std::vector<std::int32_t> ple_rows(const model::Qwen4PleHParams& p, std::int32_t token,
                                   std::span<const std::int32_t> previous) {
    HALO_CHECK(token >= 0, ErrorCode::Api, "ple_rows: negative token id {}", token);
    std::vector<std::int32_t> rows;
    rows.reserve(p.n_heads);
    // The token's own EOS does not cut its context; one before it does.
    std::uint64_t mixed = static_cast<std::uint64_t>(token) * p.multipliers[0];
    bool cut = false;
    for (std::uint32_t back = 1; back < p.ngram; ++back) {
        cut = cut || back > previous.size() || previous[previous.size() - back] < 0 ||
              static_cast<std::uint32_t>(previous[previous.size() - back]) == p.eos;
        const std::uint64_t t = cut ? p.eos : static_cast<std::uint64_t>(previous[previous.size() - back]);
        mixed ^= t * p.multipliers[back];  // now the hash of the (back + 1)-gram
        for (std::uint32_t g = 0; g < p.heads_per_ngram; ++g) {
            const std::size_t head = rows.size();
            rows.push_back(static_cast<std::int32_t>(mixed % p.head_sizes[head] + p.head_offsets[head]));
        }
    }
    return rows;
}

struct Qwen4::Impl {
    const model::Qwen4Model& m;
    const Qwen4HParams& h;
    cpu::ThreadPool* pool;
    std::vector<Layer> layers;
    HcHead head;
    WeightMatrix lm_head;
    std::optional<Mtp> mtp;

    Impl(const model::Qwen4Model& model, cpu::ThreadPool* p)
        : m(model), h(model.hparams()), pool(p), head(model.head()), lm_head(weight_matrix(model.output())) {
        layers.reserve(h.n_layer);
        for (const auto& w : model.layers()) layers.emplace_back(w, h.n_expert);
        if (model.mtp() != nullptr) mtp.emplace(*model.mtp(), h.n_expert);
    }

    [[nodiscard]] Tensor matmul(ConstRows x, const WeightMatrix& w) const {
        Tensor y(x.rows(), w.rows());
        cpu::matmul(x, w, y.all(), pool);
        return y;
    }

    // ---- hyper-connections ------------------------------------------------------------------

    /// lo: down * xn / hc. Returns the mixed stream [T, n_embd].
    [[nodiscard]] Tensor hc_gate(const Tensor& xn, Rows lo, const WeightMatrix& up) const {
        cpu::silu(lo, lo, pool);
        const Tensor gate = matmul(lo, up);
        Tensor mixed(xn.rows, h.n_embd);
        cpu::hc_mix(xn.all(), gate.all(), h.hc, mixed.all(), pool);
        return mixed;
    }

    [[nodiscard]] Tensor hc_norm(const Tensor& res, std::span<const float> w) const {
        Tensor xn(res.rows, h.hc_dim);
        cpu::grouped_rms_norm(res.all(), h.hc, w, h.rms_eps, xn.all(), pool);
        return xn;
    }

    /// One residual block: mix the streams, run `body` on the mix, scatter its output back.
    template <class Body>
    void hc_block(const Hc& w, Tensor& res, Body&& body) const {
        const Tensor xn = hc_norm(res, w.norm);
        Tensor lo_inject = w.down_inject.apply(xn.all(), pool);
        scale_in_place(lo_inject.all(), 1.0f / static_cast<float>(h.hc));
        const Tensor mixed = hc_gate(xn, lo_inject.part(0, h.hc_rank), w.up);
        const Tensor out = body(mixed);
        cpu::hc_combine(res.all(), out.all(), std::as_const(lo_inject).part(h.hc_rank, h.hc), pool);
    }

    [[nodiscard]] Tensor hc_head(const HcHead& w, const Tensor& res) const {
        const Tensor xn = hc_norm(res, w.norm);
        Tensor lo = matmul(xn.all(), w.down);
        scale_in_place(lo.all(), 1.0f / static_cast<float>(h.hc));
        return hc_gate(xn, lo.all(), w.up);
    }

    // ---- token mixers -----------------------------------------------------------------------

    void rope(Rows x, std::size_t heads, std::size_t dim, std::span<const std::int32_t> pos) const {
        cpu::partial_rope_neox(x, heads, dim, pos, h.rope_dim, h.rope_freq_base, pool);
    }

    /// Appends the raw indexer keys and pools every block they complete: mean, norm, then the
    /// rotation of the block's first cell.
    void pool_index_keys(const Attention& w, Qwen4AttentionState& st, ConstRows raw, std::span<const std::int32_t> pos) const {
        const std::size_t d = h.qsa_head_dim;
        for (std::size_t t = 0; t < raw.rows(); ++t) {
            if (st.index_raw.empty()) st.open_block_pos = pos[t];
            append(st.index_raw, ConstRows(raw.row_ptr(t), 1, d, d));
            if (st.index_raw.size() < h.qsa_block * d) continue;
            std::vector<float> mean(d, 0.0f);
            for (std::size_t i = 0; i < st.index_raw.size(); ++i) mean[i % d] += st.index_raw[i];
            for (float& x : mean) x *= 1.0f / static_cast<float>(h.qsa_block);
            const Rows row(std::span<float>{mean});
            cpu::rms_norm(row, w.index_k_norm, h.rms_eps, row);
            cpu::partial_rope_neox(row, 1, d, std::span(&st.open_block_pos, 1), h.rope_dim, h.rope_freq_base);
            st.index_pool.insert(st.index_pool.end(), mean.begin(), mean.end());
            st.index_raw.clear();
        }
    }

    [[nodiscard]] Tensor attention(const Attention& w, Qwen4AttentionState& st, const Tensor& x,
                                   std::span<const std::int32_t> pos) const {
        const std::size_t T = x.rows;
        const std::size_t d = h.head_dim;
        const std::size_t kv_dim = std::size_t{h.n_head_kv} * d;
        const std::size_t first = st.k.size() / kv_dim;

        const Tensor q_gate = matmul(x.all(), w.q);  // per head: d query elements, then d gate elements
        Tensor q(T, std::size_t{h.n_head} * d);
        Tensor gate(T, q.cols);
        for (std::size_t i = 0; i < T * h.n_head; ++i) {
            const float* src = q_gate.data.data() + 2 * i * d;
            std::copy_n(src, d, q.data.data() + i * d);
            std::copy_n(src + d, d, gate.data.data() + i * d);
        }
        cpu::rms_norm(q.split(d), w.q_norm, h.rms_eps, q.split(d), pool);
        rope(q.all(), h.n_head, d, pos);
        Tensor k = matmul(x.all(), w.k);
        cpu::rms_norm(k.split(d), w.k_norm, h.rms_eps, k.split(d), pool);
        rope(k.all(), h.n_head_kv, d, pos);
        append(st.k, k.all());
        append(st.v, matmul(x.all(), w.v).all());

        const std::size_t dq = h.qsa_head_dim;
        pool_index_keys(w, st, matmul(x.all(), w.index_k).all(), pos);
        Tensor iq = matmul(x.all(), w.index_q);
        cpu::rms_norm(iq.split(dq), w.index_q_norm, h.rms_eps, iq.split(dq), pool);
        rope(iq.all(), h.qsa_heads, dq, pos);

        const std::size_t cells = first + T;
        const auto keys = cpu::PagedRows::contiguous(st.k.data(), cells, kv_dim, kv_dim);
        const auto values = cpu::PagedRows::contiguous(st.v.data(), cells, kv_dim, kv_dim);
        const ConstRows pooled(st.index_pool.data(), st.index_pool.size() / dq, dq, dq);
        Tensor out(T, q.cols);
        cpu::parallel_for(pool, T, [&](std::size_t t0, std::size_t t1) {
            for (std::size_t t = t0; t < t1; ++t) {
                const auto sel = cpu::qsa_select(std::as_const(iq).all().row(t), pooled, h.qsa_heads, h.qsa_block,
                                                 h.qsa_budget / h.qsa_block, first + t);
                cpu::attention_gqa_cells({h.n_head, h.n_head_kv, d}, std::as_const(q).all().row(t), keys, values, sel,
                                         1.0f / std::sqrt(static_cast<float>(d)), out.all().row(t));
            }
        });
        cpu::mul_sigmoid(out.all(), gate.all(), out.all(), pool);
        return matmul(out.all(), w.out);
    }

    [[nodiscard]] Tensor gated_delta_net(const Gdn& w, Qwen4GdnState& st, const Tensor& x) const {
        const std::size_t T = x.rows;
        const std::size_t C = h.gdn_conv_channels;
        const std::size_t kd = h.gdn_key_dim;
        const std::size_t vd = h.gdn_value_dim;
        const std::size_t nv = h.gdn_v_heads;
        Tensor qkv_gate = w.qkv_gate.apply(x.all(), pool);
        const Rows qkv = qkv_gate.part(0, C);
        cpu::causal_conv1d_silu(qkv, ConstRows(w.conv.data(), C, h.gdn_conv_kernel, h.gdn_conv_kernel),
                                Rows(st.conv.data(), h.gdn_conv_kernel - 1, C, C), qkv, pool);

        Tensor beta_alpha = w.beta_alpha.apply(x.all(), pool);
        const Rows beta = beta_alpha.part(0, nv);
        const Rows decay = beta_alpha.part(nv, nv);
        cpu::sigmoid(beta, beta, pool);
        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t j = 0; j < nv; ++j) decay(t, j) += w.dt_bias[j];
        }
        cpu::softplus(decay, decay, pool);
        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t j = 0; j < nv; ++j) decay(t, j) *= w.a[j];
        }

        const cpu::GdnDims dims{.n_k_heads = h.gdn_k_heads, .n_v_heads = nv, .d_k = h.gdn_head_dim, .d_v = h.gdn_head_dim};
        const cpu::GdnInputs in{.q = qkv_gate.part(0, kd), .k = qkv_gate.part(kd, kd), .v = qkv_gate.part(2 * kd, vd),
                                .g = decay, .beta = beta};
        Tensor out(T, vd);
        cpu::gated_delta_rule_recurrent(
            dims, in, std::span<float>(st.state), out.all(),
            cpu::GdnQkParams{.qk_l2norm = true, .q_scale = 1.0f / std::sqrt(static_cast<float>(h.gdn_head_dim))}, pool);
        cpu::rms_norm(out.split(h.gdn_head_dim), w.norm, h.rms_eps, out.split(h.gdn_head_dim), pool);
        cpu::mul_sigmoid(out.all(), qkv_gate.part(C, vd), out.all(), pool);  // qwen35 uses SiLU here
        return matmul(out.all(), w.out);
    }

    // ---- mixture of experts -----------------------------------------------------------------

    [[nodiscard]] Tensor expert(const Expert& w, ConstRows x) const {
        Tensor gate = matmul(x, w.gate);
        cpu::swiglu(gate.all(), matmul(x, w.up).all(), gate.all(), pool);
        return matmul(gate.all(), w.down);
    }

    [[nodiscard]] Tensor moe(const Moe& w, const Tensor& x) const {
        const Tensor logits = matmul(x.all(), w.router);
        struct Use {
            std::size_t row;
            float weight;
        };
        std::vector<std::vector<Use>> uses(h.n_expert);
        for (std::size_t t = 0; t < x.rows; ++t) {
            for (const auto& [e, weight] : cpu::moe_route(logits.all().row(t), h.n_expert_used, h.expert_weights_scale)) {
                uses[e].push_back({t, weight});
            }
        }
        Tensor out(x.rows, h.n_embd);
        // Each row sums its experts in ascending order, so the batch does not change the result.
        for (std::size_t e = 0; e < uses.size(); ++e) {
            if (uses[e].empty()) continue;
            Tensor in(uses[e].size(), h.n_embd);
            for (std::size_t i = 0; i < in.rows; ++i) std::ranges::copy(x.all().row(uses[e][i].row), in.all().row(i).begin());
            const Tensor y = expert(w.experts[e], in.all());
            for (std::size_t i = 0; i < in.rows; ++i) {
                const auto [row, weight] = uses[e][i];
                for (std::size_t c = 0; c < out.cols; ++c) out.all()(row, c) += y.all()(i, c) * weight;
            }
        }
        const Tensor shared = expert(w.shared, x.all());
        const Tensor gate = matmul(x.all(), WeightMatrix::dense(ConstRows(std::span<const float>(w.sh_router))));
        for (std::size_t t = 0; t < x.rows; ++t) {
            const float g = 1.0f / (1.0f + std::exp(-gate.data[t]));
            for (std::size_t c = 0; c < out.cols; ++c) out.all()(t, c) += shared.all()(t, c) * g;
        }
        return out;
    }

    // ---- PLE --------------------------------------------------------------------------------

    /// The PLE hyperparameters; the loader binds a layer's PLE weights only when the header has them.
    [[nodiscard]] const model::Qwen4PleHParams& ple_hparams() const {
        HALO_CHECK(h.ple.has_value(), ErrorCode::Model, "a layer has PLE weights but the header has no qwen4exp.ple keys");
        return *h.ple;
    }

    [[nodiscard]] Tensor ple_embedding(std::span<const std::int32_t> recent, std::span<const std::int32_t> tokens) const {
        const auto& p = ple_hparams();
        std::vector<std::int32_t> history(recent.begin(), recent.end());
        history.insert(history.end(), tokens.begin(), tokens.end());
        Tensor emb(tokens.size(), h.n_embd);
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            const auto rows = ple_rows(p, tokens[t], std::span(history).first(recent.size() + t));
            for (std::size_t i = 0; i < rows.size(); ++i) {
                embedding_row(m.ple_table(), rows[i], emb.all().row(t).subspan(i * p.row_dim, p.row_dim));
            }
        }
        if (m.ple_table_scale() != 1.0f) scale_in_place(emb.all(), m.ple_table_scale());
        return emb;
    }

    void ple(const Ple& w, std::vector<float>& history, const Tensor& emb, Tensor& res) const {
        Tensor key = matmul(emb.all(), w.key);
        cpu::grouped_rms_norm(key.all(), h.hc, w.norm_key, h.rms_eps, key.all(), pool);
        Tensor query(res.rows, h.hc_dim);
        cpu::grouped_rms_norm(res.all(), h.hc, w.norm_query, h.rms_eps, query.all(), pool);
        Tensor gated(res.rows, h.hc_dim);
        cpu::ple_gate(key.all(), query.all(), matmul(emb.all(), w.value).all(), gated.all(), pool);
        Tensor normed(res.rows, h.hc_dim);
        cpu::grouped_rms_norm(gated.all(), h.hc, w.norm_conv, h.rms_eps, normed.all(), pool);
        Tensor conv(res.rows, h.hc_dim);
        const auto& p = ple_hparams();
        const std::size_t taps = p.conv_kernel;
        cpu::causal_conv1d_dilated(normed.all(), ConstRows(w.conv.data(), h.hc_dim, taps, taps), p.ngram,
                                   Rows(history.data(), (taps - 1) * p.ngram, h.hc_dim, h.hc_dim), conv.all(), pool);
        cpu::silu(conv.all(), conv.all(), pool);
        cpu::add(gated.all(), conv.all(), gated.all(), pool);
        cpu::add(res.all(), gated.all(), res.all(), pool);
    }

    // ---- drivers ----------------------------------------------------------------------------

    [[nodiscard]] Tensor embed(std::span<const std::int32_t> tokens) const {
        Tensor e(tokens.size(), h.n_embd);
        for (std::size_t t = 0; t < tokens.size(); ++t) embedding_row(m.token_embd(), tokens[t], e.all().row(t));
        return e;
    }

    [[nodiscard]] static std::vector<std::int32_t> positions(std::size_t first, std::size_t n) {
        constexpr std::size_t kMax = std::numeric_limits<std::int32_t>::max();
        HALO_CHECK(n > 0 && first <= kMax && n <= kMax - first, ErrorCode::Api, "qwen4: {} tokens at position {}", n, first);
        std::vector<std::int32_t> pos(n);
        for (std::size_t i = 0; i < n; ++i) pos[i] = static_cast<std::int32_t>(first + i);
        return pos;
    }

    [[nodiscard]] Qwen4Output finish(const HcHead& w, Tensor res, bool all_logits) const {
        Qwen4Output out;
        if (all_logits || res.rows == 1) {
            out.logits = matmul(hc_head(w, res).all(), lm_head).data;
        } else {
            Tensor last(1, res.cols);
            std::ranges::copy(res.all().row(res.rows - 1), last.data.begin());
            out.logits = matmul(hc_head(w, last).all(), lm_head).data;
        }
        out.hidden = std::move(res.data);
        return out;
    }
};

Qwen4::Qwen4(const model::Qwen4Model& model, cpu::ThreadPool* pool) : impl_(std::make_unique<Impl>(model, pool)) {}
Qwen4::~Qwen4() = default;

Qwen4Sequence Qwen4::make_sequence() const {
    const Qwen4HParams& h = impl_->h;
    Qwen4Sequence s;
    s.attention.resize(h.n_layer);
    s.gdn.resize(h.n_layer);
    for (std::uint32_t il = 0; il < h.n_layer; ++il) {
        if (h.layer_kind[il] != LayerKind::GatedDeltaNet) continue;
        s.gdn[il].conv.assign(std::size_t{h.gdn_conv_kernel - 1} * h.gdn_conv_channels, 0.0f);
        s.gdn[il].state.assign(std::size_t{h.gdn_value_dim} * h.gdn_head_dim, 0.0f);
    }
    if (h.ple) s.ple_conv.assign(std::size_t{h.ple->conv_kernel - 1} * h.ple->ngram * h.hc_dim, 0.0f);
    return s;
}

Qwen4Output Qwen4::forward(Qwen4Sequence& seq, std::span<const std::int32_t> tokens, bool all_logits) const {
    const Impl& m = *impl_;
    const auto pos = Impl::positions(seq.length, tokens.size());
    Qwen4Sequence next = seq;  // committed only when every layer has succeeded
    const Tensor emb = m.embed(tokens);
    Tensor res(tokens.size(), m.h.hc_dim);
    for (std::size_t s = 0; s < m.h.hc; ++s) {
        for (std::size_t t = 0; t < emb.rows; ++t) std::ranges::copy(emb.all().row(t), res.part(s * emb.cols, emb.cols).row(t).begin());
    }
    for (std::size_t il = 0; il < m.layers.size(); ++il) {
        const Layer& L = m.layers[il];
        if (L.ple) m.ple(*L.ple, next.ple_conv, m.ple_embedding(seq.recent, tokens), res);
        m.hc_block(L.hc_mixer, res, [&](const Tensor& x) {
            return L.attn ? m.attention(*L.attn, next.attention[il], x, pos) : m.gated_delta_net(*L.gdn, next.gdn[il], x);
        });
        m.hc_block(L.hc_ffn, res, [&](const Tensor& x) { return m.moe(L.moe, x); });
    }
    Qwen4Output out = m.finish(m.head, std::move(res), all_logits);
    next.length += tokens.size();
    if (const auto& ple = m.h.ple) {
        const std::size_t keep = ple->ngram - 1;
        next.recent.insert(next.recent.end(), tokens.begin(), tokens.end());
        if (next.recent.size() > keep) next.recent.erase(next.recent.begin(), next.recent.end() - static_cast<std::ptrdiff_t>(keep));
    }
    seq = std::move(next);
    return out;
}

Qwen4Output Qwen4::mtp_forward(Qwen4Sequence& seq, std::span<const std::int32_t> tokens, std::span<const float> hidden,
                               std::int32_t first_pos, bool all_logits) const {
    const Impl& m = *impl_;
    HALO_CHECK(m.mtp.has_value(), ErrorCode::Config, "the model has no MTP block");
    HALO_CHECK(first_pos >= 0 && hidden.size() == tokens.size() * m.h.hc_dim, ErrorCode::Api,
               "mtp_forward: {} tokens at position {} with {} hidden elements (width {})", tokens.size(), first_pos,
               hidden.size(), m.h.hc_dim);
    const auto pos = Impl::positions(static_cast<std::size_t>(first_pos), tokens.size());
    const Mtp& w = *m.mtp;
    const std::size_t E = m.h.n_embd;
    const std::size_t S = m.h.hc;
    Tensor e = m.embed(tokens);
    cpu::rms_norm(e.all(), w.enorm, m.h.rms_eps, e.all(), m.pool);
    Tensor hn(tokens.size(), m.h.hc_dim);
    cpu::rms_norm(ConstRows(hidden, tokens.size(), m.h.hc_dim), w.hnorm, m.h.rms_eps, hn.all(), m.pool);
    Tensor eh(tokens.size() * S, 2 * E);  // [embedding | stream s of the state], one row per stream
    for (std::size_t i = 0; i < eh.rows; ++i) {
        std::ranges::copy(e.all().row(i / S), eh.part(0, E).row(i).begin());
        std::ranges::copy(hn.split(E).row(i), eh.part(E, E).row(i).begin());
    }
    Tensor res(tokens.size(), m.h.hc_dim);
    cpu::matmul(eh.all(), w.eh_proj, res.split(E), m.pool);

    Qwen4AttentionState next = seq.mtp;
    m.hc_block(w.block.hc_mixer, res, [&](const Tensor& x) { return m.attention(*w.block.attn, next, x, pos); });
    m.hc_block(w.block.hc_ffn, res, [&](const Tensor& x) { return m.moe(w.block.moe, x); });
    Qwen4Output out = m.finish(w.head, std::move(res), all_logits);
    seq.mtp = std::move(next);
    seq.mtp_length += tokens.size();
    return out;
}

}  // namespace halo::models
