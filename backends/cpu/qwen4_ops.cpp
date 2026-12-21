// Qwen4-only reference operators: hyper-connections, QSA cell selection, MoE routing, PLE.

#include "halo/backends/cpu/qwen4_ops.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "kernel_common.h"

namespace halo::cpu {
namespace {

void check_streams(ConstRows x, std::size_t streams, const char* op) {
    HALO_CHECK(streams > 0 && x.cols() > 0 && x.cols() % streams == 0, ErrorCode::Kernel,
               "{}: {} columns do not split into {} streams", op, x.cols(), streams);
}

}  // namespace

void grouped_rms_norm(ConstRows x, std::size_t groups, std::span<const float> w, float eps, Rows out,
                      ThreadPool* pool) {
    check_streams(x, groups, "grouped_rms_norm");
    HALO_CHECK(w.size() == x.cols(), ErrorCode::Kernel, "grouped_rms_norm: {} weights for {} columns", w.size(), x.cols());
    detail::check_same_shape(x, out, "grouped_rms_norm", "out");
    detail::check_alias_exact_or_disjoint(x, out, "grouped_rms_norm", "x");
    const std::size_t d = x.cols() / groups;
    for (std::size_t g = 0; g < groups && x.rows() > 0; ++g) {
        rms_norm(ConstRows(x.data() + g * d, x.rows(), d, x.stride()), w.subspan(g * d, d), eps,
                 Rows(out.data() + g * d, out.rows(), d, out.stride()), pool);
    }
}

void hc_mix(ConstRows xn, ConstRows gate, std::size_t streams, Rows out, ThreadPool* pool) {
    check_streams(xn, streams, "hc_mix");
    detail::check_same_shape(xn, gate, "hc_mix", "gate");
    const std::size_t e = xn.cols() / streams;
    HALO_CHECK(out.rows() == xn.rows() && out.cols() == e, ErrorCode::Kernel, "hc_mix: out is {}x{}, expected {}x{}",
               out.rows(), out.cols(), xn.rows(), e);
    detail::check_disjoint(xn, out, "hc_mix", "xn");
    detail::check_disjoint(gate, out, "hc_mix", "gate");
    const float inv = 1.0f / static_cast<float>(streams);
    parallel_for(pool, xn.rows(), [&](std::size_t t0, std::size_t t1) {
        for (std::size_t t = t0; t < t1; ++t) {
            float* o = out.row_ptr(t);
            std::fill_n(o, e, 0.0f);
            for (std::size_t s = 0; s < streams; ++s) {
                const float* x = xn.row_ptr(t) + s * e;
                const float* g = gate.row_ptr(t) + s * e;
                for (std::size_t i = 0; i < e; ++i) o[i] += x[i] * detail::sigmoid(g[i]);
            }
            for (std::size_t i = 0; i < e; ++i) o[i] *= inv;
        }
    });
}

void hc_combine(Rows res, ConstRows block, ConstRows inject, ThreadPool* pool) {
    const std::size_t streams = inject.cols();
    check_streams(res, streams, "hc_combine");
    const std::size_t e = res.cols() / streams;
    HALO_CHECK(block.rows() == res.rows() && inject.rows() == res.rows() && block.cols() == e, ErrorCode::Kernel,
               "hc_combine: residual {}x{}, block {}x{}, inject {}x{}", res.rows(), res.cols(), block.rows(),
               block.cols(), inject.rows(), inject.cols());
    detail::check_disjoint(block, res, "hc_combine", "block");
    detail::check_disjoint(inject, res, "hc_combine", "inject");
    parallel_for(pool, res.rows(), [&](std::size_t t0, std::size_t t1) {
        for (std::size_t t = t0; t < t1; ++t) {
            const float* b = block.row_ptr(t);
            for (std::size_t s = 0; s < streams; ++s) {
                const float w = 2.0f * detail::sigmoid(inject(t, s));
                float* r = res.row_ptr(t) + s * e;
                for (std::size_t i = 0; i < e; ++i) r[i] += b[i] * w;
            }
        }
    });
}

std::vector<std::uint32_t> qsa_select(std::span<const float> q, ConstRows pooled, std::size_t heads, std::size_t block,
                                      std::size_t top, std::size_t row) {
    HALO_CHECK(heads > 0 && block > 0 && top > 0 && q.size() == heads * pooled.cols(), ErrorCode::Kernel,
               "qsa_select: {} query elements for {} heads of {} (block {}, top {})", q.size(), heads, pooled.cols(),
               block, top);
    const std::size_t visible = (row + 1) / block;
    HALO_CHECK(visible <= pooled.rows(), ErrorCode::Kernel, "qsa_select: row {} needs {} pooled keys, have {}", row,
               visible, pooled.rows());
    std::vector<std::uint32_t> picks(visible);
    std::iota(picks.begin(), picks.end(), 0u);
    if (visible > top) {  // otherwise every visible block is kept and scores do not matter
        const std::size_t d = pooled.cols();
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));
        std::vector<float> score(visible, 0.0f);
        for (std::size_t b = 0; b < visible; ++b) {
            for (std::size_t h = 0; h < heads; ++h) {
                score[b] += std::max(0.0f, detail::dot(q.data() + h * d, pooled.row_ptr(b), d)) * scale;
            }
            HALO_CHECK(!std::isnan(score[b]), ErrorCode::Kernel, "qsa_select: NaN score for block {}", b);
        }
        std::nth_element(picks.begin(), picks.begin() + static_cast<std::ptrdiff_t>(top), picks.end(),
                         [&](std::uint32_t a, std::uint32_t b) { return score[a] != score[b] ? score[a] > score[b] : a < b; });
        picks.resize(top);
        std::ranges::sort(picks);
    }
    std::vector<std::uint32_t> cells;
    cells.reserve(picks.size() * block + block);
    for (const std::uint32_t b : picks) {
        for (std::size_t i = 0; i < block; ++i) cells.push_back(static_cast<std::uint32_t>(b * block + i));
    }
    for (std::size_t c = visible * block; c <= row; ++c) cells.push_back(static_cast<std::uint32_t>(c));
    return cells;
}

void attention_gqa_cells(const AttentionDims& dims, std::span<const float> q, const PagedRows& k, const PagedRows& v,
                         std::span<const std::uint32_t> cells, float scale, std::span<float> out) {
    const std::size_t d = dims.head_dim;
    HALO_CHECK(dims.n_head > 0 && dims.n_kv_head > 0 && d > 0 && dims.n_head % dims.n_kv_head == 0 &&
                   q.size() == dims.n_head * d && out.size() == q.size() && k.cols() == dims.n_kv_head * d &&
                   v.cols() == k.cols() && !cells.empty(),
               ErrorCode::Kernel, "attention_gqa_cells: inconsistent shapes");
    const std::size_t history = std::min(k.rows(), v.rows());
    HALO_CHECK(std::ranges::all_of(cells, [&](std::uint32_t c) { return c < history; }), ErrorCode::Kernel,
               "attention_gqa_cells: a cell is outside the history of {}", history);
    std::vector<float> p(cells.size());
    for (std::size_t h = 0; h < dims.n_head; ++h) {
        const std::size_t kv_off = h / (dims.n_head / dims.n_kv_head) * d;
        float top = -HUGE_VALF;
        for (std::size_t i = 0; i < cells.size(); ++i) {
            p[i] = detail::dot(q.data() + h * d, k.row_ptr(cells[i]) + kv_off, d) * scale;
            top = std::max(top, p[i]);
        }
        float sum = 0.0f;
        for (float& x : p) {
            x = std::exp(x - top);
            sum += x;
        }
        float* o = out.data() + h * d;
        std::fill_n(o, d, 0.0f);
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const float w = p[i] / sum;
            const float* vi = v.row_ptr(cells[i]) + kv_off;
            for (std::size_t j = 0; j < d; ++j) o[j] += w * vi[j];
        }
    }
}

std::vector<ExpertWeight> moe_route(std::span<const float> logits, std::size_t k, float scale) {
    std::vector<float> p(logits.size());
    softmax_rows(ConstRows(logits), Rows(std::span<float>(p)));
    const std::vector<TopKEntry> top = top_k(p, k);  // rejects NaN and k > size
    float sum = 0.0f;
    for (const TopKEntry& e : top) sum += e.value;
    std::vector<ExpertWeight> out;
    out.reserve(k);
    for (const TopKEntry& e : top) out.push_back({static_cast<std::uint32_t>(e.index), e.value / sum * scale});
    std::ranges::sort(out, {}, &ExpertWeight::expert);
    return out;
}

void causal_conv1d_dilated(ConstRows x, ConstRows weight, std::size_t dilation, Rows history, Rows out,
                           ThreadPool* pool) {
    const std::size_t taps = weight.cols();
    HALO_CHECK(taps > 0 && dilation > 0 && weight.rows() == x.cols() && history.cols() == x.cols() &&
                   history.rows() == (taps - 1) * dilation,
               ErrorCode::Kernel, "causal_conv1d_dilated: x {}x{}, weight {}x{}, history {}x{}, dilation {}", x.rows(),
               x.cols(), weight.rows(), taps, history.rows(), history.cols(), dilation);
    detail::check_same_shape(x, out, "causal_conv1d_dilated", "out");
    detail::check_disjoint(x, out, "causal_conv1d_dilated", "x");
    detail::check_disjoint(history, out, "causal_conv1d_dilated", "history");
    const std::size_t h = history.rows();
    // Row r of the history followed by x.
    const auto in = [&](std::size_t r) -> const float* { return r < h ? history.row_ptr(r) : x.row_ptr(r - h); };
    parallel_for(pool, x.rows(), [&](std::size_t t0, std::size_t t1) {
        for (std::size_t t = t0; t < t1; ++t) {
            float* o = out.row_ptr(t);
            std::fill_n(o, x.cols(), 0.0f);
            for (std::size_t j = 0; j < taps; ++j) {
                const float* xr = in(t + j * dilation);
                for (std::size_t c = 0; c < x.cols(); ++c) o[c] += weight(c, j) * xr[c];
            }
        }
    });
    // Row r takes row r + T, which has not been overwritten yet.
    for (std::size_t r = 0; r < h; ++r) std::copy_n(in(r + x.rows()), x.cols(), history.row_ptr(r));
}

void ple_gate(ConstRows key, ConstRows query, ConstRows value, Rows out, ThreadPool* pool) {
    const std::size_t e = value.cols();
    HALO_CHECK(e > 0 && key.cols() % e == 0 && value.rows() == key.rows(), ErrorCode::Kernel,
               "ple_gate: key {}x{}, value {}x{}", key.rows(), key.cols(), value.rows(), e);
    detail::check_same_shape(key, query, "ple_gate", "query");
    detail::check_same_shape(key, out, "ple_gate", "out");
    detail::check_disjoint(value, out, "ple_gate", "value");
    detail::check_disjoint(key, out, "ple_gate", "key");
    detail::check_disjoint(query, out, "ple_gate", "query");
    const float scale = 1.0f / std::sqrt(static_cast<float>(e));
    parallel_for(pool, key.rows(), [&](std::size_t t0, std::size_t t1) {
        for (std::size_t t = t0; t < t1; ++t) {
            for (std::size_t off = 0; off < key.cols(); off += e) {
                const float d = detail::dot(key.row_ptr(t) + off, query.row_ptr(t) + off, e) * scale;
                const float mag = std::sqrt(std::max(std::abs(d), 1e-6f));
                const float g = detail::sigmoid(d > 0.0f ? mag : (d < 0.0f ? -mag : 0.0f));
                for (std::size_t i = 0; i < e; ++i) out(t, off + i) = value(t, i) * g;
            }
        }
    });
}

}  // namespace halo::cpu
