// Qwen3.8 ("qwen35") forward (D-004) and MTP block (D-005), composed over the backend
// interface (ADR-001 §4): every op is a Backend call on TensorRefs, so this is the one model
// definition for every backend. On the CPU backend each call is the halo::cpu function the
// pre-backend forward called directly, on the same values (tested bitwise, WS-BI-1 gate).
//
// Differences from the pre-backend forward, none of which changes a value:
//  - every op writes a distinct output (ADR §5.2 neutral aliasing rule), except the residual
//    accumulate x += y (ADD / ADD+RMS_NORM) and in-place RoPE;
//  - the [Q | gate] de-interleave copy is gone: the per-head q RMSNorm reads Q with a head
//    stride of 2 * head_dim and writes a dense q, and MUL_SIGMOID reads the gate halves with
//    the same stride (review S-2);
//  - ADD + RMS_NORM pairs run as the fused interface op (= cpu::add then cpu::rms_norm).
// The cost model (D-011) counts the same traffic as before, minus the removed copy.

#include "halo/models/qwen35.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include "halo/backend/backend.h"
#include "halo/backends/cpu/traffic.h"
#include "halo/core/error.h"
#include "halo/core/log.h"
#include "halo/tensor/quant.h"
#include "halo/tensor/repack.h"

namespace halo::models {

using backend::Backend;
using backend::Buffer;
using backend::TensorRef;
using model::LayerKind;
using model::WeightRef;

namespace {

constexpr std::uint64_t kF32 = 4;

std::uint32_t u32(std::size_t v) {
    HALO_CHECK(v <= std::numeric_limits<std::uint32_t>::max(), ErrorCode::Unsupported, "qwen35: size {} exceeds 32 bits", v);
    return static_cast<std::uint32_t>(v);
}

/// A weight matrix imported (read-only) into the backend: rows x cols of `type`.
struct Mat {
    DType type = DType::F32;
    std::unique_ptr<Buffer> buf;
    std::uint32_t rows = 0, cols = 0;
    std::uint64_t bytes = 0;  // stored bytes (cost model)
    // HALO_REPACK=1: the buffer holds tensor::gemv_repack rows (Vulkan gemv only), `stride` bytes
    // apart, and every gemv over this Mat must pass KernelChoice{variant} (= backend::kGemvRepacked).
    // Default 0/0 = the raw GGUF layout, dense.
    std::uint32_t variant = 0;
    std::uint64_t stride = 0;
    [[nodiscard]] TensorRef ref() const {
        const TensorRef t = TensorRef::of(*buf);
        return stride != 0 ? t.with_stride(stride) : t;
    }
    [[nodiscard]] bool present() const noexcept { return buf != nullptr; }
};

/// A small fp32 vector (norm weights, dt_bias, ssm_a, conv taps), dequantized once.
struct Vec {
    std::unique_ptr<Buffer> buf;
    std::size_t n = 0;
    [[nodiscard]] TensorRef ref() const { return TensorRef::of(*buf); }
};

// HALO_FUSE_GEMV (Vulkan only, default off): projections that read the same input and share a
// quant type are stored row-concatenated in ONE device Buffer (`qkv` / `ba` / `gu`), and the
// separate Mats (q,k,v / beta,alpha / gate,up) are then left empty. Every W row is computed by
// its own workgroup with a fixed reduction order, so a fused gemv's rows are bitwise identical
// to the separate gemvs'. Only the fused Mat is resident (the originals are never imported).
struct AttnW {
    Mat q, k, v, o;
    Vec q_norm, k_norm;
    Mat qkv;  // q | k | v rows (2*nh*hd, nkv*hd, nkv*hd) when fused
};

struct GdnW {
    Mat qkv, gate, beta, alpha, out;
    Vec conv;  // [C, K]
    Vec dt_bias, a, norm;
    Mat ba;  // beta | alpha rows (n_v each) when fused
};

struct FfnW {
    Mat gate, up, down;
    Mat gu;  // gate | up rows (n_ff each) when fused
};

struct LayerW {
    LayerKind kind = LayerKind::GatedDeltaNet;
    std::size_t kind_index = 0;  // index among GDN layers (state) or attention layers (KV)
    Vec attn_norm, post_norm;
    std::optional<AttnW> attn;
    std::optional<GdnW> gdn;
    FfnW ffn;  // every layer has one (load_layer always sets it)
    std::uint64_t bytes = 0;  // stored bytes of every weight of the layer
};

/// A token-row table (embedding / LM head) imported read-only. Shared: the MTP head and
/// embedding reuse the trunk's buffer when they are the same tensor (Impl::share_table).
struct Table {
    WeightRef ref;
    std::shared_ptr<Buffer> buf;
};

struct MtpW {
    LayerW block;
    Mat eh_proj;
    Vec enorm, hnorm, head_norm;
    Table embedding;
    Table lm_head;
    std::uint64_t bytes = 0;  // block + eh_proj + norms (not embedding / head)
};

/// next.md step 2 (FR-Spec): the MTP head's rows of chosen token ids (Qwen35Options::mtp_draft_ids),
/// gathered at load into a table of their own. Draft row r is token ids[r]; `map_buf` holds the same ids
/// for the device (LmHeadArgs::id_map), so a draft chain's device-side ids are token ids too.
struct DraftHead {
    std::vector<std::int32_t> ids;
    std::vector<std::byte> rows;      // the gathered row bytes (imported read-only: must outlive buf)
    std::vector<std::uint32_t> map;   // ids as uint32 (imported read-only: must outlive map_buf)
    DType type{};
    std::shared_ptr<Buffer> buf, map_buf;
    std::uint64_t bytes = 0;          // rows.size(): what one draft head pass reads
};

/// Rows of one sequence inside the concatenated batch.
struct SeqRows {
    std::size_t r0 = 0;
    std::size_t n = 0;
    kv_cache::SequenceKv* kv = nullptr;
    std::int32_t pos0 = 0;
    TensorRef table{};  // the block table (uint32); the pool image comes from KvPool::layer_image()
    // Tree verification (SeqStep::tree_parents): n int32 parents, imported per forward; empty = linear rows.
    TensorRef tree_parent{};
    // Qwen35Options::replay_form, linear rows only: one int32 word holding the start row / history length (this
    // sequence's first position) and the rows its block table covers; empty / 0 = the plain form.
    TensorRef row_word{};
    std::uint32_t replay_rows = 0;
};

std::uint64_t vec_bytes(const WeightRef& w) { return w.present() ? w.n_bytes() : 0; }

}  // namespace

StepCost& StepCost::operator+=(const StepCost& o) noexcept {
    weight_bytes += o.weight_bytes;
    weight_passes += o.weight_passes;
    embedding_bytes += o.embedding_bytes;
    activation_bytes += o.activation_bytes;
    state_bytes += o.state_bytes;
    kv_bytes += o.kv_bytes;
    return *this;
}

struct Qwen35::Impl {
    std::unique_ptr<Backend> owned;  // the internal CPU backend of the pool constructors
    Backend* be = nullptr;
    backend::Limits limits{};
    const model::Qwen35HParams* hp = nullptr;
    std::size_t E = 0, n_vocab = 0;
    float eps = 0.0f;
    // attention
    std::size_t nh = 0, nkv = 0, hd = 0, rot = 0;
    float theta = 0.0f;
    // GDN
    std::size_t n_k = 0, n_v = 0, d_k = 0, d_v = 0;
    std::size_t conv_k = 0, conv_c = 0, key_dim = 0, value_dim = 0;
    std::size_t gdn_chunk = 64;
    std::size_t valid_vocab = 0;  // M2: 0 = no clamp

    std::vector<LayerW> layers;
    Vec output_norm;
    Table embd;
    Table lm_head;
    std::uint64_t head_bytes = 0;
    std::uint64_t trunk_bytes = 0;
    std::optional<MtpW> mtp;
    /// Rows of the MTP head scored per draft (HALO_MTP_DRAFT_VOCAB; 0 = full vocab, default; try 32768 -- a first-N-ids
    /// prefix is a stand-in for a token-frequency list and is unmeasured).
    std::size_t draft_vocab = 0;
    /// The gathered draft head (Qwen35Options::mtp_draft_ids / HALO_MTP_DRAFT_IDS); replaces draft_vocab.
    std::optional<DraftHead> draft_head;

    // ---- stream reuse (HALO_STREAM_REUSE=1; default off) -----------------------------------------
    // A backend Stream owns a command pool, fence and descriptor pools; creating one per forward is
    // pure host cost. With reuse on, a Step takes a pooled stream and gives it back after a fully
    // successful call. The pool is declared after `owned` so it is destroyed before the backend.
    // Only the engine worker thread drives a model, the mutex is defensive.
    static constexpr std::size_t kMaxPooledStreams = 4;
    bool reuse_streams = false;
    bool replay_form = false;  ///< Qwen35Options::replay_form
// Qwen35Options::fuse_norm, else HALO_FUSE_NORM=1 (default off, read once in the constructor; only where
// Limits::max_fused_norm_cols > 0):
// the post-attention add + rms_norm feeding the FFN gate/up gemvs becomes a plain add, and those
// gemvs (one-row forwards, and multi-row ones without prompt rows: see norm_fused_rows; unfused non-repacked F32/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS Mats) compute rms_norm(x) * post_norm
// themselves in their prologue (GemvArgs::norm_w). The same for the mixer's input norm (attn_norm): where every
// input gemv of a layer's attention (q, k, v) or GDN (qkv, gate, beta, alpha) qualifies, the previous layer's last
// add + rms_norm (or layer 0's / the MTP block's rms_norm) is skipped or becomes a plain add. Each gemv recomputes the row RMS with the
// separate kernel's tree; the result is bit for bit rms_norm + the unfused gemv (GPU-verified,
// VkHead.GemvFusedNorm*), which the backend guarantees only with the tree reduction at
// reduce_workgroup 256 and up to Limits::max_fused_norm_cols, and for n_vec > 1 bit for bit rms_norm + the batched
// gemv (VkHead.GemvFusedNormBatched*), so R == 1 decode and the R > 1 verify / MTP / batched decode forwards stay
// bitwise each other. A multi-row forward with prompt rows (Step::prompt_rows) keeps the separate norms.
bool fuse_norm = false;
std::size_t n_norm_fused = 0;        // layers whose FFN takes it (Qwen35::norm_fused_layers)
std::size_t n_mixer_norm_fused = 0;  // layers whose mixer takes it (Qwen35::mixer_norm_fused_layers)
    mutable std::mutex stream_mu;
    mutable std::vector<std::unique_ptr<backend::Stream>> stream_pool;

    // ---- kept decode recording (Qwen35Options::replay_decode; default off) ---------------------------
    // Declared after stream_pool: its Step gives its stream back to the pool when destroyed.
    struct DecodeReplay;  // defined after TrunkRec
    bool replay_decode = false;
    mutable std::mutex replay_mu;  // forward() only try_locks it: a busy cache means the plain path
    // Slot 0 keeps a lone sequence's step, slot 1 a batch's (slice 3g-i), so ticks that alternate between a lone
    // sequence and a batch (requests joining and retiring) don't evict each other's recording.
    // shared_ptr: deletable while DecodeReplay is incomplete.
    mutable std::array<std::shared_ptr<DecodeReplay>, 2> decode_replay;
    // replay_stats() reads these without replay_mu, so a stats reader (e.g. a /metrics scrape) never waits for a
    // decode step nor makes forward()'s try_lock fall back to the plain path.
    mutable std::atomic<std::uint64_t> replay_recorded{0};
    mutable std::atomic<std::uint64_t> replay_replayed{0};
    mutable std::atomic<bool> replay_kept{false};
    // The kept MTP draft recordings (slice 3d-ii-b), beside the trunk's, since draft and verify forwards alternate
    // every tick: slot 0 keeps one-row host-hidden drafts (depth >= 2, or a depth-1 step with an empty catch-up
    // queue), slot 1 the depth-1 catch-up + draft of several rows, slot 2 one-row drafts whose hidden comes from the
    // device (HALO_MTP_DEVICE_HIDDEN depths >= 2, slice 3f), slots 3 and 4 a batch of several sequences' host-hidden
    // drafts (slice 3g-ii: every member one row / some member's catch-up of several), and slot 5 the depth-1 catch-up
    // of one sequence that reads a device hidden other than mtp_dev_hidden (SpecConfig::trunk_device_hidden: the trunk
    // verify's rows, one or several), so the depths of one tick don't evict each other. Their own mutex, so a trunk forward on another
    // thread never makes them fall back.
    struct MtpReplay;  // defined after MtpRec
    mutable std::mutex mtp_replay_mu;  // mtp_forward() only try_locks it: a busy cache means the plain path
    mutable std::array<std::shared_ptr<MtpReplay>, 6> mtp_replay;
    // Slice 3f: the one fixed device buffer (n_embd floats) every kept MTP recording copies its last hidden row into,
    // and slot 2 reads its hidden from, so a device-hidden draft depth needs no fresh buffer per step (a recording
    // bakes its address in). Handed out as SeqOutput::hidden_device; replaced by a fresh one (re-recording the
    // slots) when a host-hidden kept step would overwrite it while a caller still holds it. Under mtp_replay_mu.
    mutable std::shared_ptr<Buffer> mtp_dev_hidden;
    mutable std::atomic<std::uint64_t> mtp_replay_recorded{0};
    mutable std::atomic<std::uint64_t> mtp_replay_replayed{0};
    mutable std::atomic<bool> mtp_replay_kept{false};
    // The kept fused draft + verify tick (slice 3e-ii, mtp_draft_chain_verify; one sequence or a batch, slice 3g-iii).
    // One slot: the engine drops it at every retire (drop_mtp_replays), so a lone and a batched tick only meet across
    // a join, and a second slot would only hold the other one's buffers. It binds the MTP KV too, so it lives under
    // mtp_replay_mu: drop_mtp_replays() frees it with the MTP draft recordings.
    struct ChainReplay;  // defined after ChainRec
    mutable std::shared_ptr<ChainReplay> chain_replay;
    mutable std::atomic<std::uint64_t> chain_replay_recorded{0};
    mutable std::atomic<std::uint64_t> chain_replay_replayed{0};
    mutable std::atomic<bool> chain_replay_kept{false};

    std::unique_ptr<backend::Stream> acquire_stream() const {
        if (reuse_streams) {
            const std::lock_guard<std::mutex> lk(stream_mu);
            if (!stream_pool.empty()) {
                std::unique_ptr<backend::Stream> s = std::move(stream_pool.back());
                stream_pool.pop_back();
                return s;
            }
        }
        return be->create_stream();
    }
    /// `s` must be idle (aborted or waited). Dropped (destroyed) if reuse is off or the pool is full.
    void release_stream(std::unique_ptr<backend::Stream> s) const noexcept {
        if (!reuse_streams || !s) return;
        try {
            const std::lock_guard<std::mutex> lk(stream_mu);
            if (stream_pool.size() < kMaxPooledStreams) stream_pool.push_back(std::move(s));
        } catch (const std::exception& e) {  // lock or allocation failure: drop it, a new one is made on demand
            HALO_DEBUG("qwen35", "stream not pooled: {}", e.what());
        } catch (...) {
            HALO_DEBUG("qwen35", "stream not pooled: unknown exception");
        }
    }

    // ---- fused projections (HALO_FUSE_GEMV; default off; Vulkan backend only) ---------------------
    // HALO_FUSE_GEMV=1|all enables every fusion; otherwise a comma list of: ffn (gate+up, then a
    // strided SwiGLU), ba (GDN beta+alpha, then a strided gdn_gates), qkv (attention q+k+v; one
    // dispatch at R == 1, row-slices of the same buffer otherwise).
    bool fuse_ffn = false, fuse_ba = false, fuse_qkv = false;
    // Which forms the loaded model actually contains (decides the scratch make_acts allocates).
    bool has_plain_ffn = false, has_fused_ffn = false, has_plain_ba = false, has_fused_ba = false, has_fused_qkv = false;
    bool has_unfit_swiglu_ffn = false;  // a fused gate|up Mat too large for the SwiGLU epilogue (keeps gemv + swiglu)
    // GDN layers whose gates run in the fused beta|alpha gemv's epilogue / as a separate gdn_gates dispatch.
    bool has_gated_ba = false, has_separate_gates = false;

    void parse_fuse_env(const char* e) {
        if (e == nullptr || *e == '\0') return;
        const std::string v(e);
        if (v == "0") return;
        const bool all = v == "1" || v == "all";
        const auto has = [&](const char* tok) {
            for (std::size_t pos = 0; pos <= v.size();) {
                std::size_t end = v.find(',', pos);
                if (end == std::string::npos) end = v.size();
                if (v.compare(pos, end - pos, tok) == 0) return true;
                pos = end + 1;
            }
            return false;
        };
        fuse_ffn = all || has("ffn");
        fuse_ba = all || has("ba");
        fuse_qkv = all || has("qkv");
    }

    /// Row-concatenation of `parts` (equal type and cols; `rows[i]` rows each) as one device Buffer,
    /// or nullopt when the backend or the parts do not qualify (the caller then loads them
    /// separately). Uploaded chunk-wise through the backend; no host copy is retained, so the
    /// "imported memory must outlive its Buffer" rule does not apply.
    std::optional<Mat> try_make_fused(const std::vector<WeightRef>& parts, const std::vector<std::size_t>& rows,
                                      std::size_t cols) const {
        if (be->kind() != backend::Kind::Vulkan || parts.empty() || parts.size() != rows.size()) return std::nullopt;
        Mat r;
        r.type = parts[0].type();
        r.cols = u32(cols);
        std::size_t total_rows = 0;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (!parts[i].present() || parts[i].type() != r.type) return std::nullopt;
            const cpu::WeightMatrix m = weight_matrix(parts[i]);  // validates type, shape, size, alignment
            HALO_CHECK(m.rows() == rows[i] && m.cols() == cols, ErrorCode::Model, "tensor {}: {}x{}, expected {}x{}",
                       parts[i].name(), m.rows(), m.cols(), rows[i], cols);
            // Concatenation is only byte-exact for dense rows; keep every part word-sized so chunk
            // and part offsets stay 4-byte aligned.
            if (parts[i].n_bytes() % 4 != 0 || parts[i].n_bytes() != rows[i] * tensor::row_bytes(r.type, static_cast<std::int64_t>(cols)))
                return std::nullopt;
            r.bytes += parts[i].n_bytes();
            total_rows += rows[i];
        }
        r.rows = u32(total_rows);
        r.buf = be->allocate(r.bytes, backend::Tier::Vram);
        const auto s = be->create_stream();
        constexpr std::uint64_t kChunk = 16ull << 20;
        std::uint64_t off = 0;
        for (const WeightRef& w : parts) {
            const std::span<const std::byte> data = w.data();
            for (std::uint64_t pos = 0; pos < data.size(); pos += kChunk) {
                const std::uint64_t n = std::min<std::uint64_t>(kChunk, data.size() - pos);
                be->upload(*s, r.ref().shifted(off + pos), data.subspan(pos, n));
                s->submit();
                s->wait();
            }
            off += data.size();
        }
        return r;
    }

    void note_forms(const LayerW& l) {
        (l.ffn.gu.present() ? has_fused_ffn : has_plain_ffn) = true;
        if (l.ffn.gu.present() && !swiglu_fits(l.ffn.gu)) has_unfit_swiglu_ffn = true;
        if (l.gdn) {
            (l.gdn->ba.present() ? has_fused_ba : has_plain_ba) = true;
            (gates_in_gemv(*l.gdn) ? has_gated_ba : has_separate_gates) = true;
        }
        if (l.attn && l.attn->qkv.present()) has_fused_qkv = true;
    }

    // ---- loading -----------------------------------------------------------------------

    Mat make_mat(const WeightRef& w, std::size_t expect_rows, std::size_t expect_cols) const {
        HALO_CHECK(w.present(), ErrorCode::Model, "missing weight matrix");
        const cpu::WeightMatrix m = weight_matrix(w);  // validates type, shape, size, alignment
        HALO_CHECK(m.rows() == expect_rows && m.cols() == expect_cols, ErrorCode::Model, "tensor {}: {}x{}, expected {}x{}",
                   w.name(), m.rows(), m.cols(), expect_rows, expect_cols);
        Mat r;
        r.type = w.type();
        r.rows = u32(m.rows());
        r.cols = u32(m.cols());
        r.bytes = w.n_bytes();
        if (!try_repack(r, w)) r.buf = be->import_host_readonly(w.data());
        return r;
    }

    // Qwen35Options::repack, else HALO_REPACK=1 (default off; set in the constructor before the
    // layers load): only Mats consumed by gemv reach try_repack (make_mat; embedding / LM-head tables
    // and the fused-projection buffers keep the raw GGUF layout). Vulkan backend and Q5_K / Q6_K /
    // IQ4_XS only; anything else returns false and the caller imports the raw bytes.
    bool repack = false;
    mutable std::size_t n_repacked = 0;  // Mats loaded repacked (Qwen35::repacked_mats)

    /// Uploads `w` in the tensor::gemv_repack layout into r.buf and sets r.variant / r.stride.
    /// r.rows, r.cols and r.type must be set. No host copy is retained (allocate + upload).
    bool try_repack(Mat& r, const WeightRef& w) const {
        if (!repack || be->kind() != backend::Kind::Vulkan || !tensor::gemv_repack_supported(r.type) ||
            r.cols % 256 != 0)
            return false;
        const std::size_t row_bytes = tensor::row_bytes(r.type, static_cast<std::int64_t>(r.cols));
        if (w.n_bytes() != std::size_t{r.rows} * row_bytes) return false;  // not dense rows
        const std::size_t stride = tensor::gemv_repack_row_stride(r.type, r.cols);
        std::vector<std::byte> packed(std::size_t{r.rows} * stride);
        tensor::gemv_repack(r.type, w.data(), r.rows, r.cols, packed);
        r.buf = be->allocate(packed.size(), backend::Tier::Vram);
        const auto s = be->create_stream();
        constexpr std::uint64_t kChunk = 16ull << 20;
        for (std::uint64_t pos = 0; pos < packed.size(); pos += kChunk) {
            const std::uint64_t n = std::min<std::uint64_t>(kChunk, packed.size() - pos);
            be->upload(*s, TensorRef::of(*r.buf).shifted(pos), std::span<const std::byte>(packed).subspan(pos, n));
            s->submit();
            s->wait();
        }
        r.variant = backend::kGemvRepacked;
        r.stride = stride;
        ++n_repacked;
        return true;
    }

    Vec upload_vec(const std::vector<float>& v) const {
        Vec r;
        r.n = v.size();
        r.buf = be->allocate(v.size() * sizeof(float), backend::Tier::Vram);
        const auto s = be->create_stream();
        be->upload(*s, r.ref(), std::as_bytes(std::span(v)));
        s->submit();
        s->wait();
        return r;
    }

    Vec make_vec(const WeightRef& w, std::size_t expect) const {
        HALO_CHECK(w.present(), ErrorCode::Model, "missing weight vector");
        const std::vector<float> v = weight_vector(w);
        HALO_CHECK(v.size() == expect, ErrorCode::Model, "tensor {}: {} elements, expected {}", w.name(), v.size(), expect);
        return upload_vec(v);
    }

    Table make_table(const WeightRef& w) const { return Table{w, be->import_host_readonly(w.data())}; }

    /// `w`'s table, sharing `trunk`'s buffer when `w` holds the same bytes in the same layout
    /// (next.md step 2 A). A pack without its own nextn embedding / shared head resolves the
    /// MTP's to the trunk's token_embd / output (MtpTensorOrigin::Trunk, e.g. the 27B UD pack: the
    /// same tensor); a separate MTP file's token_embd / output copies (MtpTensorOrigin::MtpFile)
    /// and a nextn head written as a copy of the trunk's are separate but byte-identical tensors.
    /// Importing either again cost a second device copy (0.67 + 0.97 GiB on the 27B) that the
    /// memory plan does not count. The byte compare stops at the first difference, so a real
    /// separate head costs one early-exit scan at load.
    Table share_table(const WeightRef& w, const Table& trunk) const {
        const std::span<const std::byte> a = w.data(), b = trunk.ref.data();
        const bool same_layout = a.size() == b.size() && w.type() == trunk.ref.type() && w.ne(0) == trunk.ref.ne(0) &&
                                 w.ne(1) == trunk.ref.ne(1);
        if (same_layout && (a.data() == b.data() || std::memcmp(a.data(), b.data(), a.size()) == 0)) {
            return Table{w, trunk.buf};
        }
        return make_table(w);
    }

    AttnW load_attn(const model::AttentionWeights& w) const {
        if (fuse_qkv) {
            if (std::optional<Mat> f = try_make_fused({w.q, w.k, w.v}, {2 * nh * hd, nkv * hd, nkv * hd}, E)) {
                return AttnW{{}, {}, {}, make_mat(w.output, E, nh * hd), make_vec(w.q_norm, hd), make_vec(w.k_norm, hd), std::move(*f)};
            }
        }
        return AttnW{make_mat(w.q, 2 * nh * hd, E), make_mat(w.k, nkv * hd, E), make_mat(w.v, nkv * hd, E),
                     make_mat(w.output, E, nh * hd), make_vec(w.q_norm, hd), make_vec(w.k_norm, hd), {}};
    }

    LayerW load_layer(const model::LayerWeights& w, std::size_t kind_index) const {
        LayerW l;
        l.kind = w.kind;
        l.kind_index = kind_index;
        l.attn_norm = make_vec(w.attn_norm, E);
        l.post_norm = make_vec(w.post_attention_norm, E);
        l.bytes = vec_bytes(w.attn_norm) + vec_bytes(w.post_attention_norm);
        if (w.kind == LayerKind::FullAttention) {
            l.attn = load_attn(w.attn);
            const auto& a = w.attn;
            l.bytes += a.q.n_bytes() + a.k.n_bytes() + a.v.n_bytes() + a.output.n_bytes() + a.q_norm.n_bytes() +
                       a.k_norm.n_bytes();
        } else {
            const auto& g = w.gdn;
            std::optional<Mat> ba;
            if (fuse_ba) ba = try_make_fused({g.beta, g.alpha}, {n_v, n_v}, E);
            GdnW gw{make_mat(g.qkv, conv_c, E),
                    make_mat(g.gate, value_dim, E),
                    ba ? Mat{} : make_mat(g.beta, n_v, E),
                    ba ? Mat{} : make_mat(g.alpha, n_v, E),
                    make_mat(g.out, E, value_dim),
                    make_vec(g.conv1d, conv_c * conv_k),
                    make_vec(g.dt_bias, n_v),
                    make_vec(g.a, n_v),
                    make_vec(g.norm, d_v),
                    ba ? std::move(*ba) : Mat{}};
            HALO_CHECK(g.conv1d.ne(0) == static_cast<std::int64_t>(conv_k), ErrorCode::Model, "tensor {}: kernel {}, expected {}",
                       g.conv1d.name(), g.conv1d.ne(0), conv_k);
            for (const float v : weight_vector(g.a)) {
                HALO_CHECK(v <= 0.0f, ErrorCode::Model, "tensor {}: ssm_a must be -exp(A_log) <= 0, found {}", g.a.name(), v);
            }
            l.gdn = std::move(gw);
            l.bytes += g.qkv.n_bytes() + g.gate.n_bytes() + g.beta.n_bytes() + g.alpha.n_bytes() + g.out.n_bytes() +
                       g.conv1d.n_bytes() + g.dt_bias.n_bytes() + g.a.n_bytes() + g.norm.n_bytes();
        }
        std::optional<Mat> gu;
        if (fuse_ffn) gu = try_make_fused({w.ffn_gate, w.ffn_up}, {hp->n_ff, hp->n_ff}, E);
        l.ffn = FfnW{gu ? Mat{} : make_mat(w.ffn_gate, hp->n_ff, E), gu ? Mat{} : make_mat(w.ffn_up, hp->n_ff, E),
                     make_mat(w.ffn_down, E, hp->n_ff), gu ? std::move(*gu) : Mat{}};
        l.bytes += w.ffn_gate.n_bytes() + w.ffn_up.n_bytes() + w.ffn_down.n_bytes();
        return l;
    }

    // ---- one call's scratch: stream + step arena ------------------------------------------

    struct Step {
        const Impl& I;
        std::unique_ptr<backend::Stream> s;
        std::vector<std::unique_ptr<Buffer>> arena;  // lives until the call returns (after wait)
        std::vector<std::unique_ptr<Buffer>> imports;  // step imports of host memory (import_ro), as long as arena
        /// Qwen35Options::replay_decode re-recording: the previous recording's arena, handed out again by
        /// alloc_bytes() in allocation order while sizes and tiers match (a recording that reuses its buffers
        /// zero-fills none of them, which the backend requires of a replayable recording).
        std::vector<std::unique_ptr<Buffer>> spare;
        std::size_t spare_next = 0;
        /// Qwen35Options::replay_decode: head() downloads the argmax words here (fixed host memory a replay writes
        /// again) instead of a local vector.
        std::vector<std::byte>* head_words = nullptr;
        /// Qwen35Options::replay_decode: record_forward downloads the want_hidden rows here (fixed host memory a
        /// replay writes again; batch row r at r * E) instead of into the call's SeqOutput::hidden; mtp_forward
        /// (one-sequence steps only) its hidden rows.
        std::vector<float>* hidden_rows = nullptr;
        /// Qwen35Options::replay_decode kept trunk recording: record_forward copies a want_hidden_device step's rows
        /// into entry si (a fixed device buffer a replay writes again), reusing it when its size fits and nobody but
        /// this vector holds it, else putting a fresh one there, instead of a fresh buffer per call. Sized to the
        /// steps by the caller; null: a fresh buffer per want_hidden_device step (the plain path).
        std::vector<std::shared_ptr<Buffer>>* hidden_devs = nullptr;
        StepCost& cost;
        /// The last sync() completed (fence waited without throwing). Only then may the stream be
        /// pooled: after a failed submit/wait (e.g. device lost) it is destroyed instead.
        bool clean = false;
        /// Trunk gemvs may take the HALO_COOPMAT GEMM (GemvArgs::allow_gemm): set by forward() only
        /// when every step is a prefill, so decode / verify rows stay bitwise their n_vec = 1 gemv.
        bool allow_gemm = false;
        /// Some step of the forward is a prompt step (SeqStep::prefill): a multi-row forward then keeps its norms
        /// separate (norm_fused_rows). Set by record_forward on every recording; MTP recordings (no prompt steps)
        /// clear it, and so does recycle().
        bool prompt_rows = false;

        Step(const Impl& impl, StepCost& c) : I(impl), s(impl.acquire_stream()), cost(c) {}
        Step(const Step&) = delete;
        Step& operator=(const Step&) = delete;
        ~Step() {
            if (!s) return;
            s->abort();  // drops any unsubmitted recording; the stream is idle afterwards
            if (clean) I.release_stream(std::move(s));
        }

        TensorRef alloc(std::size_t floats) { return alloc_bytes(floats * kF32, backend::Tier::Vram); }
        TensorRef alloc_bytes(std::uint64_t bytes, backend::Tier tier) {
            if (spare_next < spare.size() && spare[spare_next] && spare[spare_next]->bytes() == bytes &&
                spare[spare_next]->tier() == tier) {
                arena.push_back(std::move(spare[spare_next++]));
            } else {
                spare_next = spare.size();  // the order diverged: allocate the rest fresh
                arena.push_back(I.be->allocate(bytes, tier));
            }
            return TensorRef::of(*arena.back());
        }
        TensorRef import_ro(std::span<const std::byte> v) {
            imports.push_back(I.be->import_step_readonly(v));
            return TensorRef::of(*imports.back());
        }
        /// After a kept recording: frees the spare buffers it did not take back (the order or a size diverged), so
        /// a re-record never keeps the old arena alive beside the new one until the next recycle().
        void drop_spare() noexcept {
            spare.clear();
            spare_next = 0;
        }
        /// Before recording again into this (idle) Step: the arena becomes the spare list, imports go.
        void recycle() {
            spare = std::move(arena);
            arena.clear();
            spare_next = 0;
            imports.clear();
            allow_gemm = false;
            prompt_rows = false;
        }
        void sync() {
            clean = false;
            s->submit();
            s->wait();
            clean = true;
        }
        void download(TensorRef src, std::span<float> dst) { I.be->download(*s, src, std::as_writable_bytes(dst)); }
    };

    /// Row r0 of a dense [*, cols] fp32 tensor.
    static TensorRef rows_at(TensorRef t, std::size_t r0, std::size_t cols) { return t.shifted(r0 * cols * kF32); }

    // ---- blocks ------------------------------------------------------------------------

    /// `norm` != nullptr: x is the RAW row and the gemv applies rms_norm(x) * norm itself (see fuse_norm).
    /// `gates` != nullptr: w is that GDN layer's fused beta|alpha and the gemv applies its gates (gates_in_gemv).
    void gemv(Step& st, TensorRef x, std::size_t R, const Mat& w, TensorRef y, const Vec* norm = nullptr,
              const GdnW* gates = nullptr) const {
        backend::GemvArgs g{w.type, w.ref(), x, y, w.rows, w.cols, u32(R), {w.variant}};
        g.allow_gemm = st.allow_gemm;
        if (norm != nullptr) {
            g.norm_w = norm->ref();
            g.norm_eps = eps;
        }
        if (gates != nullptr) g.gates = {gates->dt_bias.ref(), gates->a.ref(), u32(n_v)};
        be->gemv(*st.s, g);
        st.cost.weight_bytes += w.bytes;
        st.cost.activation_bytes += cpu::traffic_matmul(R, w.cols, w.rows, 0).total();
    }

    void rms_norm(Step& st, TensorRef x, std::size_t rows, std::size_t cols, const Vec& w, TensorRef out) const {
        be->rms_norm(*st.s, backend::RmsNormArgs{x, w.ref(), out, u32(rows), u32(cols), eps, {}});
        st.cost.activation_bytes += cpu::traffic_rms_norm(rows, cols).total();
    }

    /// x += y; out = rms_norm(x) * w (the fused ADD + RMS_NORM).
    void add_rms_norm(Step& st, TensorRef x, TensorRef y, std::size_t R, const Vec& w, TensorRef out) const {
        be->add_rms_norm(*st.s, backend::AddRmsNormArgs{x, y, x, w.ref(), out, u32(R), u32(E), eps, {}});
        st.cost.activation_bytes += cpu::traffic_binary(R * E).total() + cpu::traffic_rms_norm(R, E).total();
    }

    /// Does this GDN layer's fused beta|alpha gemv apply the gates itself (GemvArgs::gates)? Bitwise the
    /// separate gdn_gates, so it is used whenever the backend has it for the weight type.
    [[nodiscard]] bool gates_in_gemv(const GdnW& w) const {
        return limits.gemv_gdn_gates && w.ba.present() && w.ba.variant == 0 &&
               (w.ba.type == DType::F32 || w.ba.type == DType::Q8_0);
    }

    /// Can `w` run the fused-norm gemv (see fuse_norm)? Not for repacked or row-fused Mats.
    [[nodiscard]] bool norm_fusable(const Mat& w) const {
        return w.present() && w.variant == 0 && w.stride == 0 &&
               (w.type == DType::F32 || w.type == DType::Q8_0 || w.type == DType::Q4_K || w.type == DType::Q5_K ||
                w.type == DType::Q6_K || w.type == DType::IQ4_XS) &&
               w.cols <= limits.max_fused_norm_cols;
    }

    /// May a forward over these rows fuse its norms into the gemvs (fuse_norm)? One row always; several rows unless the
    /// forward holds prompt rows (Step::prompt_rows): a prompt-only forward may take the coopmat GEMM, which has no norm
    /// prologue, and a prompt chunk batched with decode rows would run the batched _normed gemvs (one RMS tree per
    /// vector in every workgroup) over hundreds of rows. Decode batches, MTP verifies and every mtp_forward fuse.
    [[nodiscard]] static bool norm_fused_rows(const Step& st, std::size_t R) { return R == 1 || !st.prompt_rows; }

    /// Does this layer's FFN take the fused-norm gate / up gemvs (fuse_norm on, both Mats fusable)?
    [[nodiscard]] bool ffn_norm_fused(const LayerW& l) const {
        return fuse_norm && l.ffn.gate.present() && !l.ffn.gu.present() && norm_fusable(l.ffn.gate) &&
               norm_fusable(l.ffn.up);
    }

    /// Does this layer's mixer take its input norm (attn_norm) in the gemv prologue (fuse_norm on, every input
    /// gemv an unfused fusable Mat)? Row-fused q|k|v or beta|alpha Mats (HALO_FUSE_GEMV) keep the separate norm, so the
    /// GDN gates epilogue (gates_in_gemv, fused beta|alpha only) never meets a fused norm.
    [[nodiscard]] bool mixer_norm_fused(const LayerW& l) const {
        if (!fuse_norm) return false;
        if (l.attn) {
            const AttnW& w = *l.attn;
            return !w.qkv.present() && norm_fusable(w.q) && norm_fusable(w.k) && norm_fusable(w.v);
        }
        if (l.gdn) {
            const GdnW& w = *l.gdn;
            return !w.ba.present() && norm_fusable(w.qkv) && norm_fusable(w.gate) && norm_fusable(w.beta) &&
                   norm_fusable(w.alpha);
        }
        return false;
    }

    /// Scratch activations of one call, sized for R rows and reused by every layer (stream
    /// order makes the reuse safe on any backend).
    struct Acts {
        TensorRef x, xn, y;
        // Set (by decoder_layer) when xn was NOT computed: the FFN gemvs read x and apply this norm.
        const Vec* fnorm = nullptr;
        // Set (by the forward, mixer_norm_fused where norm_fused_rows) when the layer's input xn was NOT computed: the mixer's input
        // gemvs read x and apply this norm (the layer's attn_norm).
        const Vec* mnorm = nullptr;
        /// The mixer's input row and the norm its gemvs apply (nullptr: xn is already normed).
        [[nodiscard]] TensorRef mixer_in() const { return mnorm != nullptr ? x : xn; }
        // attention
        TensorRef qg, q, k, kn, v, att, gated;
        // GDN
        TensorRef qkv, conv, z, beta, alpha, g, bs, o, on;
        // FFN
        TensorRef fg, fu, fs;
        // HALO_FUSE_GEMV outputs (empty unless the model has fused layers): [R, 2 ff] gate|up,
        // [R, 2 n_v] beta|alpha, and (R == 1 only) [2 qd + 2 kvd] q|gate, k, v.
        TensorRef gu, ba, qkvf;
    };

    Acts make_acts(Step& st, std::size_t R, bool with_gdn) const {
        Acts a;
        const std::size_t qd = nh * hd, kvd = nkv * hd, ff = hp->n_ff;
        a.x = st.alloc(R * E);
        a.xn = st.alloc(R * E);
        a.y = st.alloc(R * E);
        a.qg = st.alloc(R * 2 * qd);
        a.q = st.alloc(R * qd);
        a.k = st.alloc(R * kvd);
        a.kn = st.alloc(R * kvd);
        a.v = st.alloc(R * kvd);
        a.att = st.alloc(R * qd);
        a.gated = st.alloc(R * qd);
        if (with_gdn) {
            a.qkv = st.alloc(R * conv_c);
            a.conv = st.alloc(R * conv_c);
            a.z = st.alloc(R * value_dim);
            if (has_plain_ba) {
                a.beta = st.alloc(R * n_v);
                a.alpha = st.alloc(R * n_v);
            }
            if (has_fused_ba) a.ba = st.alloc(R * 2 * n_v);
            if (has_separate_gates) {
                a.g = st.alloc(R * n_v);
                a.bs = st.alloc(R * n_v);
            }
            a.o = st.alloc(R * value_dim);
            a.on = st.alloc(R * value_dim);
        }
        if (has_plain_ffn) {
            a.fg = st.alloc(R * ff);
            a.fu = st.alloc(R * ff);
        }
        // The [R, 2 ff] gate|up output exists only where a fused gemv runs without the SwiGLU epilogue.
        if (has_fused_ffn && (has_unfit_swiglu_ffn || st.allow_gemm)) a.gu = st.alloc(R * 2 * ff);
        a.fs = st.alloc(R * ff);
        if (has_fused_qkv && R == 1) a.qkvf = st.alloc(2 * qd + 2 * kvd);
        return a;
    }

    /// y = W[row0, row0 + nrows) x for a row range of a (row-concatenated) Mat: the range is a
    /// byte window of the same Buffer, every row is computed exactly as in the whole-matrix gemv.
    void gemv_rows(Step& st, TensorRef x, std::size_t R, const Mat& w, std::size_t row0, std::size_t nrows, TensorRef y) const {
        const std::uint64_t rb = tensor::row_bytes(w.type, static_cast<std::int64_t>(w.cols));
        const std::uint64_t ws = w.stride != 0 ? w.stride : rb;  // repacked rows are `stride` apart
        TensorRef wr = w.ref().shifted(row0 * ws);
        wr.bytes = nrows == 0 ? 0 : (nrows - 1) * ws + rb;
        backend::GemvArgs g{w.type, wr, x, y, u32(nrows), w.cols, u32(R), {w.variant}};
        g.allow_gemm = st.allow_gemm;
        be->gemv(*st.s, g);
        st.cost.weight_bytes += nrows * rb;
        st.cost.activation_bytes += cpu::traffic_matmul(R, w.cols, nrows, 0).total();
    }

    /// The part of one sequence's attention cost that depends on its history length `len` (n rows); a replayed
    /// decode step swaps the recorded length's share for the new one's (Qwen35Options::replay_decode).
    void attention_len_cost(StepCost& cost, std::size_t n, std::size_t len) const {
        const cpu::OpTraffic t = cpu::traffic_attention(cpu::AttentionDims{nh, nkv, hd}, n, len);
        const std::uint64_t kv = 2ULL * 4 * (len + n) * (nkv * hd);
        cost.kv_bytes += kv;
        cost.activation_bytes += t.total() - kv;
    }

    /// Full-attention mixer (D-004): y[R, E] from normed input xn[R, E] (or, a.mnorm set, raw x[R, E] that the q / k / v
    /// gemvs normalize themselves; xn is then stale and must not be read: use a.mixer_in()). Writes the K/V
    /// rows of every sequence into its KV cache at rows [kv.length(), + n) of kv_layer.
    /// `replay_positions` > 0: RoPE in its replay form (RopeArgs::replay_positions).
    void attention(Step& st, const Acts& a, const AttnW& w, std::size_t kv_layer, std::size_t R, std::span<const SeqRows> seqs,
                   TensorRef pos, std::uint32_t replay_positions) const {
        StepCost& cost = st.cost;
        const std::size_t qd = nh * hd;
        const std::size_t kvd = nkv * hd;
        // qg = [Q | gate] rows, k, v: three gemvs, or (HALO_FUSE_GEMV=qkv) one fused matrix. With one
        // token the fused output row is dense per slice (q|gate, k, v back to back), so a single
        // dispatch serves all three; for R > 1 the fused row has a token stride the per-head norms
        // and the KV write cannot express, so the three row ranges of the fused matrix are used.
        TensorRef qg = a.qg, k = a.k, v = a.v;
        if (w.qkv.present() && R == 1) {
            gemv(st, a.xn, R, w.qkv, a.qkvf);  // row-fused: never mixer_norm_fused
            qg = a.qkvf;
            k = a.qkvf.shifted(2 * qd * kF32);
            v = a.qkvf.shifted((2 * qd + kvd) * kF32);
        } else if (w.qkv.present()) {
            gemv_rows(st, a.xn, R, w.qkv, 0, 2 * qd, qg);
            gemv_rows(st, a.xn, R, w.qkv, 2 * qd, kvd, k);
            gemv_rows(st, a.xn, R, w.qkv, 2 * qd + kvd, kvd, v);
        } else {
            gemv(st, a.mixer_in(), R, w.q, qg, a.mnorm);
            gemv(st, a.mixer_in(), R, w.k, k, a.mnorm);
            gemv(st, a.mixer_in(), R, w.v, v, a.mnorm);
        }
        // Per-head q norm straight out of the interleaved [Q_h | gate_h] rows (head stride
        // 2 * hd) into a dense q: row r of [R * nh, hd] is token r / nh, head r % nh.
        rms_norm(st, qg.with_stride(2 * hd * kF32), R * nh, hd, w.q_norm, a.q);
        rms_norm(st, k, R * nkv, hd, w.k_norm, a.kn);
        be->partial_rope(*st.s, backend::RopeArgs{a.q, pos, u32(R), u32(nh), u32(hd), u32(rot), theta, 0, {}, replay_positions});
        be->partial_rope(*st.s, backend::RopeArgs{a.kn, pos, u32(R), u32(nkv), u32(hd), u32(rot), theta, 0, {}, replay_positions});
        cost.activation_bytes += cpu::traffic_partial_rope(R, nh, rot).total() + cpu::traffic_partial_rope(R, nkv, rot).total();

        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (const SeqRows& s : seqs) {
            const std::size_t len = s.kv->length();
            const kv_cache::KvLayout& l = s.kv->pool().layout();
            const auto n_pool_blocks = u32(s.kv->pool().total_blocks());
            const auto n_table = u32(s.kv->blocks().size());
            // The buffer holding this layer and the (n_layers, layer) pair to address it with:
            // the whole pool image for a Single pool, the layer's own segment (1, 0) for a PerLayer one.
            const kv_cache::KvPool::LayerImage img = s.kv->pool().layer_image(kv_layer);
            // Replay form (s.row_word): the start row and the history length are read from the word (start /
            // q_offset 0), bit for bit the plain form at the word's value.
            const bool word = !s.row_word.empty();
            be->kv_write(*st.s, backend::KvWriteArgs{img.ref, s.table, rows_at(a.kn, s.r0, kvd), rows_at(v, s.r0, kvd),
                                                     n_pool_blocks, img.n_layers, img.layer, u32(l.block_tokens), u32(kvd),
                                                     n_table, word ? 0U : u32(len), u32(s.n), {}, {}, l.type, s.row_word,
                                                     word ? s.replay_rows : 0U});
            cost.kv_bytes += 2ULL * 4 * s.n * kvd;
            backend::AttentionArgs at{};
            at.q = rows_at(a.q, s.r0, qd);
            at.kv_pool = img.ref;
            at.block_table = s.table;
            at.out = rows_at(a.att, s.r0, qd);
            at.n_pool_blocks = n_pool_blocks;
            at.n_layers = img.n_layers;
            at.layer = img.layer;
            at.block_tokens = u32(l.block_tokens);
            at.n_block_table = n_table;
            at.n_head = u32(nh);
            at.n_kv_head = u32(nkv);
            at.head_dim = u32(hd);
            at.n_tokens = u32(s.n);
            at.q_offset = word ? 0U : u32(len);
            at.q_offset_word = s.row_word;
            at.replay_rows = word ? s.replay_rows : 0U;
            at.scale = scale;
            at.kv_type = l.type;
            at.tree_parent = s.tree_parent;
            be->attention(*st.s, at);
            attention_len_cost(cost, s.n, len);
        }
        // out = att * sigmoid(gate): the gate halves read in place with the head stride.
        be->mul_sigmoid(*st.s, backend::EltwiseArgs{a.att, qg.shifted(hd * kF32).with_stride(2 * hd * kF32), a.gated,
                                                    u32(R * nh), u32(hd), {}});
        cost.activation_bytes += cpu::traffic_binary(R * qd).total();
        gemv(st, a.gated, R, w.o, a.y);
    }

    struct GdnSeq {
        state::GdnState* gdn = nullptr;
        std::size_t n_slots = 0;
        bool chunked = false;
        bool tree = false;  ///< SeqStep::tree_parents (chain + root leaf): the last row is a separate 1-row chain
        /// Qwen35Options::replay_form, recurrent non-tree chains only: one int32 word holding the ring's live
        /// slot (StateRing::live_word); empty = the plain ring.
        TensorRef live_word{};
    };

    /// Gated DeltaNet mixer (D-004 items 1-7).
    void gdn(Step& st, const Acts& a, const GdnW& w, std::size_t gdn_layer, std::size_t R, std::span<const SeqRows> seqs,
             std::span<const GdnSeq> gseqs) const {
        StepCost& cost = st.cost;
        const std::size_t nv = n_v;
        const std::size_t dv = d_v;
        gemv(st, a.mixer_in(), R, w.qkv, a.qkv, a.mnorm);
        gemv(st, a.mixer_in(), R, w.gate, a.z, a.mnorm);
        // beta / alpha: two small latency-bound gemvs, or (HALO_FUSE_GEMV=ba) one over the beta|alpha
        // rows; the fused [R, 2 n_v] output is read as two strided [R, n_v] views.
        // beta = sigmoid(beta); g = ssm_a * softplus(alpha + dt_bias), ssm_a = -exp(A_log) (GGUF): a separate
        // gdn_gates into a.bs / a.g, or (gates_in_gemv) the fused gemv's epilogue, whose [R, 2 n_v] output then
        // holds beta_out | g per row. g_rows / bs_rows are [R, gb_cols]-strided; the GDN reads n_v of each row.
        TensorRef bs_rows = a.bs, g_rows = a.g;
        std::size_t gb_cols = nv;
        if (gates_in_gemv(w)) {
            gemv(st, a.xn, R, w.ba, a.ba, nullptr, &w);  // row-fused: never mixer_norm_fused
            gb_cols = 2 * nv;
            bs_rows = a.ba;
            g_rows = a.ba.shifted(nv * kF32);
        } else {
            TensorRef beta = a.beta, alpha = a.alpha;
            if (w.ba.present()) {
                gemv(st, a.xn, R, w.ba, a.ba);  // row-fused: never mixer_norm_fused
                beta = a.ba.with_stride(2 * nv * kF32);
                alpha = a.ba.shifted(nv * kF32).with_stride(2 * nv * kF32);
            } else {
                gemv(st, a.mixer_in(), R, w.beta, beta, a.mnorm);
                gemv(st, a.mixer_in(), R, w.alpha, alpha, a.mnorm);
            }
            be->gdn_gates(*st.s, backend::GdnGateArgs{alpha, beta, w.dt_bias.ref(), w.a.ref(), a.g, a.bs, u32(R), u32(nv), {}});
            cost.activation_bytes += 4 * cpu::traffic_unary(R * nv).total();
        }
        const auto gate_rows = [gb_cols, nv](TensorRef t, std::size_t row0) {
            const TensorRef r = rows_at(t, row0, gb_cols);
            return gb_cols == nv ? r : r.with_stride(gb_cols * kF32);
        };

        const cpu::GdnDims dims{n_k, n_v, d_k, d_v, cpu::GdnHeadMapping::Tiled};
        const std::uint64_t cstride = conv_c * kF32;
        for (std::size_t si = 0; si < seqs.size(); ++si) {
            const SeqRows& s = seqs[si];
            const GdnSeq& g = gseqs[si];
            state::GdnState& gdn_st = *g.gdn;
            // One recurrent chain of `nrows` rows starting at batch row `row0`, reading ring state
            // ring.live. ADR-001 §5.3: the conv and recurrent state are one device-resident ring slab
            // per sequence; the kernels read slab[live] and write the final state plus the
            // rollback slots to other physical slots (no host import/export per forward).
            const auto chain = [&](std::size_t row0, std::size_t nrows, std::size_t nslots, const backend::StateRing& ring) {
                const TensorRef xs = rows_at(a.conv, row0, conv_c);
                // A kernel-1 conv has no state, so no ring replay form (Error(Kernel)): it keeps the plain ring.
                const backend::StateRing conv_ring =
                    ring.live_word.empty() || conv_k >= 2 ? ring : backend::StateRing{ring.p, gdn_st.live(), {}};
                be->conv1d_silu(*st.s, backend::Conv1dArgs{rows_at(a.qkv, row0, conv_c), w.conv.ref(),
                                                           gdn_st.conv_ref(gdn_layer), xs, {},
                                                           u32(nrows), u32(conv_c), u32(conv_k), u32(nslots), conv_ring, {}});
                const cpu::OpTraffic tc = cpu::traffic_causal_conv1d(nrows, conv_c, conv_k, nslots);
                const std::uint64_t conv_state_bytes = 4ULL * (conv_k - 1) * conv_c;
                const std::uint64_t conv_slot_bytes = std::min(nrows, nslots) * conv_state_bytes;
                cost.state_bytes += 2 * conv_state_bytes + conv_slot_bytes;
                cost.activation_bytes += tc.total() - 2 * conv_state_bytes - conv_slot_bytes;

                backend::GdnArgs ga{};
                ga.form = g.chunked ? backend::GdnForm::Chunked : backend::GdnForm::Recurrent;
                ga.q = xs.with_stride(cstride);
                ga.k = xs.shifted(key_dim * kF32).with_stride(cstride);
                ga.v = xs.shifted(2 * key_dim * kF32).with_stride(cstride);
                ga.g = gate_rows(g_rows, row0);
                ga.beta = gate_rows(bs_rows, row0);
                ga.state = gdn_st.recurrent_ref(gdn_layer);
                ga.out = rows_at(a.o, row0, value_dim);
                ga.n_k = u32(n_k);
                ga.n_v = u32(n_v);
                ga.d_k = u32(d_k);
                ga.d_v = u32(d_v);
                ga.n_tokens = u32(nrows);
                ga.n_slots = u32(nslots);
                ga.mapping = backend::GdnHeadMapping::Tiled;  // D-004 item 5: GGUF tiled V-head order
                // D-016: raw q/k after conv+SiLU; the kernel L2-normalizes q and k per head and
                // scales q by 1/sqrt(d_k) because we say so here.
                ga.qk_l2norm = true;
                ga.q_scale = 1.0f / std::sqrt(static_cast<float>(d_k));
                ga.chunk_size = u32(gdn_chunk);
                ga.ring = ring;
                be->gated_delta_rule(*st.s, ga);
                const cpu::OpTraffic tg = cpu::traffic_gated_delta_rule(dims, nrows, nslots);
                const std::uint64_t stb = 4ULL * nv * d_k * dv;
                const std::uint64_t slots = std::min(nrows, nslots) * stb;
                cost.state_bytes += 2 * stb + slots;
                cost.activation_bytes += tg.total() - 2 * stb - slots;
            };
            const std::uint32_t ring_p = u32(gdn_st.ring_size());
            if (!g.tree) {
                // Replay form: the live slot is read from the word (ring.live 0), bit for bit the plain ring.
                chain(s.r0, s.n, g.n_slots,
                      g.live_word.empty() ? backend::StateRing{ring_p, gdn_st.live(), {}} : backend::StateRing{ring_p, 0, g.live_word});
                continue;
            }
            // Tree step (SeqStep::tree_parents, chain + one root leaf): rows [x, d1..dk] are the chain of
            // T = s.n - 1 rows with T rollback slots; the leaf d1' (last row, parent = x) is then a
            // ONE-row chain that starts from the state after x. That state is rollback slot T-1 of the
            // chain call, physical slot (live + 1 + (T-1)) = (live + T) mod P, in both the recurrent and
            // the conv ring; the leaf reads it as its "live" and writes its own final state to
            // (live + T + 1) mod P, which forward() verified is free (P >= T + 2). The conv/GDN ops are
            // per-row identical to a plain decode of [x, d1'], so the leaf is bit-identical to it.
            const std::size_t T = s.n - 1;
            chain(s.r0, T, g.n_slots, backend::StateRing{ring_p, gdn_st.live()});
            chain(s.r0 + T, 1, 0, backend::StateRing{ring_p, static_cast<std::uint32_t>((gdn_st.live() + T) % ring_p)});
        }
        be->gated_rms_norm(*st.s, backend::GatedNormArgs{a.o, a.z, w.norm.ref(), a.on, u32(R * nv), u32(dv), eps, {}});
        cost.activation_bytes += cpu::traffic_gated_rms_norm(R * nv, dv).total();
        gemv(st, a.on, R, w.out, a.y);
    }

    /// Does this forward's fused gate|up gemv apply SwiGLU itself (GemvArgs::swiglu)? Bitwise gemv + swiglu, so
    /// it is used whenever the backend has it, except in a forward that allows the coopmat GEMM (the epilogue
    /// never takes it, so the prefill would change numerics with HALO_COOPMAT).
    [[nodiscard]] bool swiglu_in_gemv(const Step& st, const Mat& gu) const { return swiglu_fits(gu) && !st.allow_gemm; }

    /// Can the backend run this fused gate|up Mat with the SwiGLU epilogue at all (type-independent; the epilogue
    /// cannot split W into row slabs, so a W over Limits::max_gemv_swiglu_bytes keeps gemv + swiglu)?
    [[nodiscard]] bool swiglu_fits(const Mat& gu) const {
        return gu.present() && gu.variant == 0 && gu.bytes <= limits.max_gemv_swiglu_bytes;
    }

    void ffn(Step& st, const Acts& a, const FfnW& w, std::size_t R) const {
        // gate / up: two gemvs + SwiGLU, or (HALO_FUSE_GEMV=ffn) one gemv over the gate|up rows and
        // a SwiGLU reading the two halves of the [R, 2 ff] output with a row stride of 2 ff, or (that gemv with
        // the SwiGLU epilogue, swiglu_in_gemv) one gemv writing silu(gate) * up straight into a.fs.
        if (swiglu_in_gemv(st, w.gu)) {
            backend::GemvArgs g{w.gu.type, w.gu.ref(), a.xn, a.fs, w.gu.rows, w.gu.cols, u32(R), {w.gu.variant}};
            g.swiglu = true;
            be->gemv(*st.s, g);
            // Cost model: the same weight read and math as gemv + swiglu (kept equal so a step's cost does not
            // depend on which form ran).
            st.cost.weight_bytes += w.gu.bytes;
            st.cost.activation_bytes += cpu::traffic_matmul(R, w.gu.cols, w.gu.rows, 0).total() +
                                        cpu::traffic_binary(R * hp->n_ff).total();
            gemv(st, a.fs, R, w.down, a.y);
            return;
        }
        TensorRef fg = a.fg, fu = a.fu;
        if (w.gu.present()) {
            const std::uint64_t ff = hp->n_ff;
            gemv(st, a.xn, R, w.gu, a.gu);
            fg = a.gu.with_stride(2 * ff * kF32);
            fu = a.gu.shifted(ff * kF32).with_stride(2 * ff * kF32);
        } else {
            gemv(st, a.fnorm != nullptr ? a.x : a.xn, R, w.gate, fg, a.fnorm);
            gemv(st, a.fnorm != nullptr ? a.x : a.xn, R, w.up, fu, a.fnorm);
        }
        be->swiglu(*st.s, backend::EltwiseArgs{fg, fu, a.fs, u32(R), u32(hp->n_ff), {}});
        st.cost.activation_bytes += cpu::traffic_binary(R * hp->n_ff).total();
        gemv(st, a.fs, R, w.down, a.y);
    }

    /// One decoder layer on a.x whose input norm a.xn = rms_norm(x) * attn_norm is already
    /// computed (or, a.mnorm set, left to the mixer's input gemvs): x += mixer(xn); xn = post_norm(x); x += ffn(xn); then the next norm
    /// (the following layer's attn_norm or the output norm) fused with the last add into
    /// `next_out`. `next_mixer_fused` (the next layer's mixer applies next_norm itself, mixer_norm_fused): the last
    /// add is a plain x += y and next_out is not written.
    template <class Mixer>
    void decoder_layer(Step& st, const Acts& a, const LayerW& l, std::size_t R, Mixer&& mixer, const Vec& next_norm,
                       TensorRef next_out, bool next_mixer_fused = false) const {
        mixer();
        if (norm_fused_rows(st, R) && ffn_norm_fused(l)) {
            // x += y only; the FFN gate/up gemvs normalize x in their prologue (no xn write / norm dispatch).
            be->add(*st.s, backend::EltwiseArgs{a.x, a.y, a.x, u32(R), u32(E), {}});
            st.cost.activation_bytes += cpu::traffic_binary(R * E).total();
            Acts f = a;
            f.fnorm = &l.post_norm;
            ffn(st, f, l.ffn, R);
        } else {
            add_rms_norm(st, a.x, a.y, R, l.post_norm, a.xn);
            ffn(st, a, l.ffn, R);
        }
        if (next_mixer_fused) {
            be->add(*st.s, backend::EltwiseArgs{a.x, a.y, a.x, u32(R), u32(E), {}});
            st.cost.activation_bytes += cpu::traffic_binary(R * E).total();
        } else {
            add_rms_norm(st, a.x, a.y, R, next_norm, next_out);
        }
    }

    struct HeadReq {
        std::size_t row = 0;  // row in the hidden matrix
        SeqOutput* out = nullptr;
        std::size_t slot = 0;  // index into out->argmax / out->logits
        bool full = false;
    };

    /// LM head over the requested rows: one pass over the head matrix (the LM_HEAD op);
    /// ties resolve to the lowest index. H1: a NaN logit poisons only its own row -- the
    /// engine sees it as argmax.index == -1 (backend::decode_argmax's poisoned sentinel) and
    /// must fail only that request, not every sequence in the tick.
    ///
    /// `vocab_rows` < n_vocab scores only the first `vocab_rows` token rows of the head (a
    /// contiguous prefix of the row-major matrix, so no copy): the FR-Spec-style reduced
    /// draft head. Only valid when no request wants full logits.
    ///
    /// `draft` (no request may want full logits): score the gathered draft head instead and report its
    /// winning rows as their token ids.
    void head(Step& st, const Table& head_w, std::uint64_t bytes, TensorRef h, std::span<const HeadReq> reqs,
              std::size_t vocab_rows = 0, const DraftHead* draft = nullptr) const {
        if (reqs.empty()) return;
        if (vocab_rows == 0 || vocab_rows > n_vocab) vocab_rows = n_vocab;
        if (draft != nullptr) vocab_rows = draft->ids.size();
        const std::size_t n = reqs.size();
        const TensorRef xs = st.alloc(n * E);
        for (std::size_t i = 0; i < n; ++i) {
            be->copy(*st.s, backend::CopyArgs{rows_at(h, reqs[i].row, E), rows_at(xs, i, E), E * kF32, {}});
        }
        const bool any_full = std::any_of(reqs.begin(), reqs.end(), [](const HeadReq& r) { return r.full; });
        HALO_CHECK(draft == nullptr || !any_full, ErrorCode::Api, "qwen35: full logits from the gathered draft head");
        const TensorRef logits = any_full ? st.alloc(n * n_vocab) : TensorRef{};
        const TensorRef res = st.alloc_bytes(n * backend::kArgmaxResultBytes, backend::Tier::Host);
        const DType wtype = draft != nullptr ? draft->type : head_w.ref.type();
        const Buffer& wbuf = draft != nullptr ? *draft->buf : *head_w.buf;
        backend::GemvArgs hg{wtype, TensorRef::of(wbuf), xs, logits, u32(vocab_rows), u32(E), u32(n), {}};
        hg.allow_gemm = st.allow_gemm;
        // A draft head holds only valid ids (checked at load): no clamp.
        be->lm_head(*st.s, backend::LmHeadArgs{hg,
                                               res,
                                               u32(draft != nullptr ? 0 : std::min<std::size_t>(valid_vocab, vocab_rows)),
                                               {},
                                               {}});
        std::vector<std::byte> local_words;
        std::vector<std::byte>& words = st.head_words != nullptr ? *st.head_words : local_words;
        words.assign(n * backend::kArgmaxResultBytes, std::byte{0});
        be->download(*st.s, res, std::span(words));
        // Full logits rows ride the same submission as the argmax words (next.md step 4: one
        // submit and one fence wait per forward; a second sync here cost every sampled,
        // temperature > 0, request an extra fence wait per token).
        for (std::size_t i = 0; i < n; ++i) {
            if (reqs[i].full) {
                be->download(*st.s, rows_at(logits, i, n_vocab),
                             std::as_writable_bytes(std::span(&reqs[i].out->logits[reqs[i].slot * n_vocab], n_vocab)));
            }
        }
        st.sync();
        const std::vector<backend::ArgmaxResult> best = backend::decode_argmax(words);
        for (std::size_t i = 0; i < n; ++i) {
            const std::int32_t row = best[i].index;
            const std::int32_t id = (draft != nullptr && row >= 0) ? draft->ids[static_cast<std::size_t>(row)] : row;
            reqs[i].out->argmax[reqs[i].slot] = cpu::TopKEntry{id, best[i].value};
        }
        st.cost.weight_bytes += draft != nullptr ? draft->bytes : vocab_rows == n_vocab ? bytes : bytes / n_vocab * vocab_rows;
        st.cost.activation_bytes += cpu::traffic_matmul(n, E, vocab_rows, 0).total();
    }

    /// The KV pool storage image is the pool's State-arena buffer (ADR-001 §5.2, WS-BI-2
    /// stage 2: device-resident on GPU backends, attached once per pool); the host-owned
    /// block table is uploaded per step.
    void import_kv(Step& st, SeqRows& s) const {
        kv_cache::KvPool& pool = s.kv->pool();
        if (!pool.attached()) pool.attach(*be);  // tests build pools by hand; the engine attaches up front
        s.table = st.import_ro(std::as_bytes(s.kv->blocks()));
    }
};

namespace {

/// HALO_MTP_DRAFT_IDS: a text file of whitespace-separated token ids (most frequent first).
std::vector<std::int32_t> read_draft_ids(const char* path) {
    std::ifstream in(path);
    HALO_CHECK(in.good(), ErrorCode::Model, "qwen35: HALO_MTP_DRAFT_IDS: cannot open {}", path);
    std::vector<std::int32_t> ids;
    std::string tok;
    while (in >> tok) {
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(tok.c_str(), &end, 10);
        HALO_CHECK(end != tok.c_str() && *end == '\0' && errno == 0 && v >= 0 && v <= std::numeric_limits<std::int32_t>::max(),
                   ErrorCode::Model, "qwen35: HALO_MTP_DRAFT_IDS: {} holds '{}', not a token id", path, tok);
        ids.push_back(static_cast<std::int32_t>(v));
    }
    HALO_CHECK(!in.bad() && in.eof(), ErrorCode::Model, "qwen35: HALO_MTP_DRAFT_IDS: reading {} failed after {} ids", path,
               ids.size());
    HALO_CHECK(!ids.empty(), ErrorCode::Model, "qwen35: HALO_MTP_DRAFT_IDS: {} holds no token ids", path);
    return ids;
}

/// next.md step 2 (FR-Spec): copy the MTP head's rows of `ids` (row-major, one stored row per token) into a
/// draft head of their own, in list order. Every id must be below the valid vocabulary and appear once.
DraftHead gather_draft_head(const Qwen35::Impl& I, const WeightRef& head, std::vector<std::int32_t> ids) {
    const std::size_t limit = I.valid_vocab > 0 ? std::min(I.valid_vocab, I.n_vocab) : I.n_vocab;
    std::vector<char> seen(limit, 0);
    for (std::size_t r = 0; r < ids.size(); ++r) {
        const std::int32_t id = ids[r];
        HALO_CHECK(id >= 0 && static_cast<std::size_t>(id) < limit, ErrorCode::Model,
                   "qwen35: MTP draft id {} (entry {}) is outside the {}-token vocabulary", id, r, limit);
        HALO_CHECK(seen[static_cast<std::size_t>(id)] == 0, ErrorCode::Model, "qwen35: MTP draft id {} is listed twice (entry {})",
                   id, r);
        seen[static_cast<std::size_t>(id)] = 1;
    }
    const std::span<const std::byte> src = head.data();
    HALO_CHECK(src.size() % I.n_vocab == 0, ErrorCode::Model, "qwen35: MTP head of {} bytes has no whole rows of {} tokens",
               src.size(), I.n_vocab);
    const std::size_t rb = src.size() / I.n_vocab;
    DraftHead d;
    d.type = head.type();
    d.rows.resize(ids.size() * rb);
    d.map.resize(ids.size());
    for (std::size_t r = 0; r < ids.size(); ++r) {
        std::memcpy(d.rows.data() + r * rb, src.data() + static_cast<std::size_t>(ids[r]) * rb, rb);
        d.map[r] = static_cast<std::uint32_t>(ids[r]);
    }
    d.bytes = d.rows.size();
    d.ids = std::move(ids);
    d.buf = I.be->import_host_readonly(d.rows);
    d.map_buf = I.be->import_host_readonly(std::as_bytes(std::span(d.map)));
    return d;
}

}  // namespace

// ---------------------------------------------------------------------------------------

Qwen35::Qwen35(const model::NormalizedModel& m, cpu::ThreadPool* pool) : Qwen35(m, pool, Qwen35Options{}) {}

Qwen35::Qwen35(const model::NormalizedModel& m, cpu::ThreadPool* pool, const Qwen35Options& options)
    : Qwen35(m, backend::make_cpu_backend(pool), options) {}

Qwen35::Qwen35(const model::NormalizedModel& m, backend::Backend& be, const Qwen35Options& options)
    : Qwen35(m, std::unique_ptr<backend::Backend>{}, options, &be) {}

Qwen35::Qwen35(const model::NormalizedModel& m, std::unique_ptr<backend::Backend> owned, const Qwen35Options& options,
               backend::Backend* borrowed)
    : model_(&m), impl_(std::make_unique<Impl>()) {
    HALO_CHECK(options.gdn_chunk >= 1 && options.gdn_chunk <= 4096, ErrorCode::Config, "qwen35: GDN chunk {} outside [1, 4096]",
               options.gdn_chunk);
    Impl& I = *impl_;
    I.owned = std::move(owned);
    I.be = borrowed != nullptr ? borrowed : I.owned.get();
    I.limits = I.be->limits();
    I.gdn_chunk = options.gdn_chunk;
    if (options.reuse_streams) {
        I.reuse_streams = *options.reuse_streams;
    } else if (const char* e = std::getenv("HALO_STREAM_REUSE")) {
        I.reuse_streams = *e != '\0' && std::string_view(e) != "0";
    }
    // Only where the fused gemv is bitwise the separate norm + gemv (Limits::max_fused_norm_cols): otherwise an
    // R == 1 decode would round differently from a verify forward that does not fuse and MTP could change greedy output.
    if (options.fuse_norm) {
        I.fuse_norm = *options.fuse_norm;
    } else if (const char* e = std::getenv("HALO_FUSE_NORM")) {
        I.fuse_norm = *e != '\0' && std::string_view(e) != "0";
    }
    I.fuse_norm = I.fuse_norm && I.limits.max_fused_norm_cols > 0;
    // Before the layers load: both pick the weight layout.
    if (options.repack) {
        I.repack = *options.repack;
    } else if (const char* e = std::getenv("HALO_REPACK")) {
        I.repack = *e != '\0' && std::string_view(e) != "0";
    }
    I.replay_form = options.replay_form;
    HALO_CHECK(!I.replay_form || I.be->kind() == backend::Kind::Cpu || I.be->kind() == backend::Kind::Vulkan,
               ErrorCode::Unsupported, "qwen35: replay_form needs the CPU or Vulkan backend, not {}",
               backend::to_string(I.be->kind()));
    I.replay_decode = options.replay_decode;
    HALO_CHECK(!I.replay_decode || I.replay_form, ErrorCode::Api,
               "qwen35: replay_decode needs replay_form (a replay rewrites the step words the replay forms read)");
    I.parse_fuse_env(options.fuse_gemv ? options.fuse_gemv->c_str() : std::getenv("HALO_FUSE_GEMV"));
    const auto& hp = m.hparams();
    I.hp = &hp;
    I.E = hp.n_embd;
    I.n_vocab = static_cast<std::size_t>(hp.n_vocab);
    HALO_CHECK(options.valid_vocab <= I.n_vocab, ErrorCode::Config, "qwen35: valid_vocab {} exceeds the head's {} rows",
               options.valid_vocab, I.n_vocab);
    I.valid_vocab = options.valid_vocab;
    I.eps = hp.rms_eps;
    HALO_CHECK(hp.key_length == hp.value_length, ErrorCode::Unsupported, "qwen35: key_length {} != value_length {}",
               hp.key_length, hp.value_length);
    HALO_CHECK(hp.rope_dim % 2 == 0 && hp.rope_dim <= hp.key_length, ErrorCode::Model, "qwen35: rope dim {} for head dim {}",
               hp.rope_dim, hp.key_length);
    I.nh = hp.n_head;
    I.nkv = hp.n_head_kv;
    I.hd = hp.key_length;
    I.rot = hp.rope_dim;
    I.theta = hp.rope_freq_base;
    I.n_k = hp.gdn_n_k_heads;
    I.n_v = hp.gdn_n_v_heads;
    I.d_k = hp.gdn_head_k_dim;
    I.d_v = hp.gdn_head_v_dim;
    I.conv_k = hp.ssm_conv_kernel;
    I.conv_c = hp.gdn_conv_channels;
    I.key_dim = hp.gdn_key_dim;
    I.value_dim = hp.gdn_value_dim;
    HALO_CHECK(I.conv_k >= 1 && I.conv_c == 2 * I.key_dim + I.value_dim, ErrorCode::Model,
               "qwen35: conv channels {} != 2 * {} + {}", I.conv_c, I.key_dim, I.value_dim);
    // Backend operand limits (ADR §5.2): fail at construction, not at op N.
    const backend::Limits& lim = I.limits;
    const std::string be_name(backend::to_string(I.be->kind()));
    HALO_CHECK(I.d_k <= lim.max_gdn_dk, ErrorCode::Unsupported, "qwen35: GDN d_k {} exceeds the {} backend's limit {}", I.d_k,
               be_name, lim.max_gdn_dk);
    HALO_CHECK(I.hd <= lim.max_head_dim, ErrorCode::Unsupported, "qwen35: head dim {} exceeds the {} backend's limit {}", I.hd,
               be_name, lim.max_head_dim);
    HALO_CHECK(I.conv_k <= lim.max_conv_k, ErrorCode::Unsupported, "qwen35: conv kernel {} exceeds the {} backend's limit {}",
               I.conv_k, be_name, lim.max_conv_k);
    HALO_CHECK(I.rot <= lim.max_rope_dims, ErrorCode::Unsupported, "qwen35: rope dims {} exceed the {} backend's limit {}", I.rot,
               be_name, lim.max_rope_dims);
    HALO_CHECK(!lim.gdn_chunked || I.gdn_chunk <= lim.max_gdn_chunk, ErrorCode::Unsupported,
               "qwen35: GDN chunk {} exceeds the {} backend's limit {}", I.gdn_chunk, be_name, lim.max_gdn_chunk);

    std::size_t n_gdn = 0, n_attn = 0;
    for (const auto& lw : m.layers()) {
        const std::size_t idx = lw.kind == LayerKind::FullAttention ? n_attn++ : n_gdn++;
        I.layers.push_back(I.load_layer(lw, idx));
        I.note_forms(I.layers.back());
        if (I.ffn_norm_fused(I.layers.back())) ++I.n_norm_fused;
        if (I.mixer_norm_fused(I.layers.back())) ++I.n_mixer_norm_fused;
        I.trunk_bytes += I.layers.back().bytes;
    }
    I.output_norm = I.make_vec(m.output_norm(), I.E);
    I.trunk_bytes += m.output_norm().n_bytes();
    I.embd = I.make_table(m.token_embd());
    I.head_bytes = m.output().n_bytes();
    const WeightRef head_ref = m.output();
    HALO_CHECK(head_ref.ne(0) == static_cast<std::int64_t>(I.E) && head_ref.ne(1) == hp.n_vocab, ErrorCode::Model,
               "qwen35: LM head is {}x{}", head_ref.ne(0), head_ref.ne(1));
    (void)weight_matrix(head_ref);  // validates type/shape once
    I.lm_head = I.make_table(head_ref);

    if (const model::MtpWeights* mw = m.mtp()) {
        MtpW t{I.load_layer(mw->block, 0), I.make_mat(mw->eh_proj, I.E, 2 * I.E), I.make_vec(mw->enorm, I.E),
               I.make_vec(mw->hnorm, I.E), I.make_vec(mw->head_norm, I.E), Table{}, Table{}, 0};
        HALO_CHECK(t.block.kind == LayerKind::FullAttention, ErrorCode::Model, "qwen35: MTP block is not full attention");
        HALO_CHECK(mw->embedding.ne(0) == static_cast<std::int64_t>(I.E) && mw->lm_head.ne(0) == static_cast<std::int64_t>(I.E) &&
                       mw->lm_head.ne(1) == hp.n_vocab,
                   ErrorCode::Model, "qwen35: MTP embedding/head shape mismatch");
        (void)weight_matrix(mw->lm_head);
        t.embedding = I.share_table(mw->embedding, I.embd);
        t.lm_head = I.share_table(mw->lm_head, I.lm_head);
        t.bytes = t.block.bytes + mw->eh_proj.n_bytes() + mw->enorm.n_bytes() + mw->hnorm.n_bytes() +
                  (mw->head_norm_origin == model::MtpTensorOrigin::NextnBlock ? mw->head_norm.n_bytes() : 0);
        if (options.mtp_draft_vocab) {
            I.draft_vocab = *options.mtp_draft_vocab;
        } else if (const char* e = std::getenv("HALO_MTP_DRAFT_VOCAB")) {
            I.draft_vocab = std::strtoull(e, nullptr, 10);
        }
        if (I.draft_vocab > I.n_vocab) I.draft_vocab = 0;  // >= the head = the full head
        std::vector<std::int32_t> draft_ids;
        if (options.mtp_draft_ids) {
            draft_ids = *options.mtp_draft_ids;
        } else if (const char* e = std::getenv("HALO_MTP_DRAFT_IDS");
                   !options.mtp_draft_vocab && e != nullptr && *e != '\0') {
            // An explicit mtp_draft_vocab (e.g. 0 = the full head) settles the draft head: the env list
            // applies only when neither option is set.
            draft_ids = read_draft_ids(e);
        }
        if (!draft_ids.empty()) {
            I.draft_head = gather_draft_head(I, t.lm_head.ref, std::move(draft_ids));
            I.draft_vocab = 0;  // the list replaces the prefix
        }
        if (I.ffn_norm_fused(t.block)) ++I.n_norm_fused;
        if (I.mixer_norm_fused(t.block)) ++I.n_mixer_norm_fused;
        I.mtp = std::move(t);
        I.note_forms(I.mtp->block);
    }
}

const model::Qwen35HParams& Qwen35::hparams() const noexcept { return *impl_->hp; }
bool Qwen35::has_mtp() const noexcept { return impl_->mtp.has_value(); }
bool Qwen35::reuse_streams() const noexcept { return impl_->reuse_streams; }
bool Qwen35::replay_form() const noexcept { return impl_->replay_form; }
bool Qwen35::replay_decode() const noexcept { return impl_->replay_decode; }
FusedProjections Qwen35::fused_projections() const noexcept {
    return {.ffn = impl_->has_fused_ffn,
            .ba = impl_->has_fused_ba,
            .qkv = impl_->has_fused_qkv,
            .ba_gates = impl_->has_gated_ba && !impl_->has_separate_gates,
            .ffn_swiglu = impl_->has_fused_ffn && !impl_->has_plain_ffn && !impl_->has_unfit_swiglu_ffn};
}
std::size_t Qwen35::repacked_mats() const noexcept { return impl_->n_repacked; }
std::size_t Qwen35::norm_fused_layers() const noexcept { return impl_->n_norm_fused; }
std::size_t Qwen35::mixer_norm_fused_layers() const noexcept { return impl_->n_mixer_norm_fused; }
std::size_t Qwen35::mtp_draft_vocab() const noexcept {
    if (!impl_->mtp) return 0;
    if (impl_->draft_head) return impl_->draft_head->ids.size();
    return impl_->draft_vocab == 0 ? impl_->n_vocab : impl_->draft_vocab;
}
std::span<const std::int32_t> Qwen35::mtp_draft_ids() const noexcept {
    if (!impl_->draft_head) return {};
    return impl_->draft_head->ids;
}
std::size_t Qwen35::n_vocab() const noexcept { return impl_->n_vocab; }
std::size_t Qwen35::n_embd() const noexcept { return impl_->E; }
std::size_t Qwen35::gdn_chunk() const noexcept { return impl_->gdn_chunk; }
backend::Backend& Qwen35::backend() const noexcept { return *impl_->be; }
std::uint64_t Qwen35::trunk_weight_bytes() const noexcept { return impl_->trunk_bytes; }
std::uint64_t Qwen35::lm_head_bytes() const noexcept { return impl_->head_bytes; }
std::uint64_t Qwen35::mtp_block_bytes() const noexcept { return impl_->mtp ? impl_->mtp->bytes : 0; }
std::uint64_t Qwen35::mtp_head_bytes() const noexcept {
    if (!impl_->mtp) return 0;
    if (impl_->draft_head) return impl_->draft_head->bytes;  // a draft reads only the gathered rows
    const std::uint64_t full = impl_->mtp->lm_head.ref.n_bytes();
    const std::size_t rows = impl_->draft_vocab;  // 0 = the full head
    return rows == 0 ? full : full / impl_->n_vocab * rows;
}
std::uint64_t Qwen35::mtp_draft_head_bytes() const noexcept { return impl_->draft_head ? impl_->draft_head->bytes : 0; }
std::uint64_t Qwen35::embedding_row_bytes() const noexcept {
    return tensor::row_bytes(impl_->embd.ref.type(), static_cast<std::int64_t>(impl_->E));
}

kv_cache::KvLayout Qwen35::kv_layout(std::size_t block_tokens) const {
    return {impl_->hp->n_attn_layers, impl_->nkv * impl_->hd, block_tokens};
}

kv_cache::KvLayout Qwen35::mtp_kv_layout(std::size_t block_tokens) const {
    return {1, impl_->nkv * impl_->hd, block_tokens};
}

state::GdnShape Qwen35::gdn_shape() const {
    const Impl& I = *impl_;
    return {I.hp->n_gdn_layers, I.n_v, I.d_k, I.d_v, I.conv_k, I.conv_c};
}

namespace {

void check_kv(const kv_cache::SequenceKv* kv, const kv_cache::KvLayout& want, const char* what, std::size_t seq) {
    HALO_CHECK(kv != nullptr, ErrorCode::Api, "{} step {}: no KV cache", what, seq);
    const auto& l = kv->pool().layout();
    HALO_CHECK(l.n_layers == want.n_layers && l.kv_dim == want.kv_dim, ErrorCode::Api,
               "{} step {}: KV pool has {} layers x {} floats, model needs {} x {}", what, seq, l.n_layers, l.kv_dim,
               want.n_layers, want.kv_dim);
}

void check_rows(std::span<const std::size_t> rows, std::size_t n, const char* what, std::size_t seq) {
    for (const std::size_t r : rows) {
        HALO_CHECK(r < n, ErrorCode::Api, "{} step {}: logit row {} of {} rows", what, seq, r, n);
    }
}

void check_tokens(std::span<const std::int32_t> tokens, std::size_t n_vocab, const char* what, std::size_t seq) {
    HALO_CHECK(!tokens.empty(), ErrorCode::Api, "{} step {}: no tokens", what, seq);
    for (const std::int32_t t : tokens) {
        HALO_CHECK(t >= 0 && static_cast<std::size_t>(t) < n_vocab, ErrorCode::Api, "{} step {}: token id {} outside [0, {})",
                   what, seq, t, n_vocab);
    }
}

// O(n log n) duplicate-pointer check, replacing the O(n^2) pairwise scan every batch step used to
// do: a pair of steps is invalid if they share the *same* state pointer, so sorting once and
// scanning for adjacent equal entries finds any violation without comparing every pair.
template <typename T>
void check_all_distinct(std::span<T* const> ptrs, const char* what, const char* field) {
    std::vector<std::pair<T*, std::size_t>> by_ptr(ptrs.size());
    for (std::size_t i = 0; i < ptrs.size(); ++i) by_ptr[i] = {ptrs[i], i};
    std::sort(by_ptr.begin(), by_ptr.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (std::size_t i = 1; i < by_ptr.size(); ++i) {
        HALO_CHECK(by_ptr[i].first != by_ptr[i - 1].first, ErrorCode::Api, "{}: steps {} and {} share a sequence's {}", what,
                   by_ptr[i - 1].second, by_ptr[i].second, field);
    }
}

}  // namespace

namespace {

using Impl = Qwen35::Impl;

/// A validated trunk step (forward, mtp_draft_chain_verify). The host vectors are read by recorded ops at
/// submit time: keep it alive until the sync returns.
struct TrunkRec {
    std::vector<SeqRows> seqs;
    std::vector<Impl::GdnSeq> gseqs;
    std::size_t R = 0;
    std::vector<std::int32_t> ids, pos;
    std::vector<std::vector<std::int32_t>> tree_par;  // per-step copies of tree_parents (imported)
    std::vector<std::int32_t> live;                   // Qwen35Options::replay_form: per-step GDN ring live slots (imported)
    std::uint32_t replay_positions = 0;               // the RoPE replay range record_forward chose (0 = plain RoPE)
};

/// Every check of a trunk step, before any state is touched.
void validate_forward(const Impl& I, const state::GdnShape& shape, const kv_cache::KvLayout& want_kv,
                      std::span<const SeqStep> steps, TrunkRec& tr, const char* what) {
    std::vector<SeqRows>& seqs = tr.seqs;
    std::vector<Impl::GdnSeq>& gseqs = tr.gseqs;
    seqs.assign(steps.size(), {});
    gseqs.assign(steps.size(), {});
    std::vector<kv_cache::SequenceKv*> kv_ptrs(steps.size());
    std::vector<state::GdnState*> gdn_ptrs(steps.size());
    std::size_t R = 0;
    for (std::size_t si = 0; si < steps.size(); ++si) {
        const SeqStep& s = steps[si];
        check_tokens(s.tokens, I.n_vocab, what, si);
        check_kv(s.kv, want_kv, what, si);
        HALO_CHECK(s.gdn != nullptr, ErrorCode::Api, "{} step {}: no GDN state", what, si);
        const auto& gs = s.gdn->shape();
        HALO_CHECK(gs.n_layers == shape.n_layers && gs.recurrent_floats() == shape.recurrent_floats() &&
                       gs.conv_floats() == shape.conv_floats(),
                   ErrorCode::Api, "{} step {}: GDN state shape does not match the model", what, si);
        HALO_CHECK(s.n_state_slots <= s.gdn->max_slots(), ErrorCode::Api, "{} step {}: {} state slots, state has {}", what, si,
                   s.n_state_slots, s.gdn->max_slots());
        kv_ptrs[si] = s.kv;
        gdn_ptrs[si] = s.gdn;
        const std::size_t len = s.kv->length();
        HALO_CHECK(len + s.tokens.size() <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()), ErrorCode::Api,
                   "{} step {}: position overflow", what, si);
        if (!s.positions.empty()) {
            HALO_CHECK(s.positions.size() == s.tokens.size(), ErrorCode::Api, "{} step {}: {} positions for {} tokens", what, si,
                       s.positions.size(), s.tokens.size());
            for (std::size_t i = 0; i < s.positions.size(); ++i) {
                HALO_CHECK(s.positions[i] == static_cast<std::int32_t>(len + i), ErrorCode::Unsupported,
                           "{} step {}: position {} at row {} (text-only 1-D RoPE needs {})", what, si, s.positions[i], i,
                           len + i);
            }
        }
        check_rows(s.logit_rows, s.tokens.size(), what, si);
        HALO_CHECK(s.gdn_path != GdnPath::Chunked || I.limits.gdn_chunked, ErrorCode::Unsupported,
                   "{} step {}: the {} backend has no chunked GDN form", what, si, backend::to_string(I.be->kind()));
        seqs[si] = {R, s.tokens.size(), s.kv, static_cast<std::int32_t>(len), {}};
        const bool tree = !s.tree_parents.empty();
        if (tree) {
            // The one supported tree: chain [x, d1..dk] + a root-leaf d1' (see SeqStep::tree_parents). Only that
            // shape is implementable without touching the GDN kernels: the leaf reads the ring slot holding the
            // state after x (chain rollback slot k, needing all k+1 slots) and writes one more ring state.
            const std::size_t T = s.tokens.size() - 1;  // chain rows
            HALO_CHECK(s.tree_parents.size() == s.tokens.size() && cpu::is_chain_plus_root_leaf(s.tree_parents), ErrorCode::Api,
                       "{} step {}: tree_parents must be [-1, 0, 1 .. k-1, 0] (a chain plus one root leaf), {} rows", what, si,
                       s.tokens.size());
            HALO_CHECK(s.positions.empty(), ErrorCode::Api, "{} step {}: a tree step cannot carry explicit positions", what, si);
            HALO_CHECK(s.gdn_path != GdnPath::Chunked && s.n_state_slots == T && s.gdn->fits_tree_leaf(T), ErrorCode::Api,
                       "{} step {}: a tree step needs the recurrent GDN path, exactly {} state slots and a ring of at "
                       "least {} states (state has {} slots)",
                       what, si, T, T + 2, s.gdn->max_slots());
            HALO_CHECK(s.kv->pool().layout().type == backend::KvType::F32, ErrorCode::Unsupported,
                       "{} step {}: tree verification needs an fp32 KV cache", what, si);
        }
        const bool chunked = !tree && (s.gdn_path == GdnPath::Chunked ||
                             (s.gdn_path == GdnPath::Auto && I.limits.gdn_chunked && s.tokens.size() > 1 && s.n_state_slots == 0));
        gseqs[si] = {s.gdn, s.n_state_slots, chunked, tree};
        R += s.tokens.size();
    }
    check_all_distinct<kv_cache::SequenceKv>(kv_ptrs, what, "KV cache");
    check_all_distinct<state::GdnState>(gdn_ptrs, what, "GDN state");
    tr.R = R;
}

/// A call's result before it records anything: one empty output per step, no cost, no extras.
void reset_result(StepResult& out, std::size_t n_steps) {
    out.seqs.assign(n_steps, {});
    out.cost = {};
    out.layer_inputs.clear();
    out.gdn_paths.clear();
}

/// Begins a validated trunk step: GDN begin_step, `out` reset, KV rows reserved (lengths unchanged).
void begin_forward(const Impl& I, std::span<const SeqStep> steps, const TrunkRec& tr, StepResult& out) {
    // ADR-001 §5.3: attach the ring slab to this backend on first use, then record the
    // step's base (live) — an uncommitted verify on this sequence is Error(Api) here. Done
    // after the distinctness check so a duplicated state is never begun twice.
    for (const SeqStep& s : steps) {
        if (!s.gdn->attached()) s.gdn->attach(*I.be);
        // A tree step's GDN state advances over its T = rows - 1 chain rows only (the leaf's state waits in the ring).
        s.gdn->begin_step(s.tree_parents.empty() ? s.tokens.size() : s.tokens.size() - 1, s.n_state_slots);
    }
    reset_result(out, steps.size());
    for (const auto& g : tr.gseqs) out.gdn_paths.push_back(g.chunked ? GdnPath::Chunked : GdnPath::Recurrent);
    for (const SeqStep& s : steps) s.kv->reserve(s.tokens.size());  // Error(Memory); lengths unchanged
}

/// Records the trunk and the head of a begun step into `st`. The head's sync (if any row wants logits)
/// submits everything recorded into `st` so far. `draft_ids` is empty, or holds per step the device
/// int32 ids that rows 1.. of that step embed instead of their host tokens (empty = all host rows).
void record_forward(const Impl& I, Impl::Step& st, std::span<const SeqStep> steps, TrunkRec& tr, StepResult& out,
                    const ForwardOptions& opts, std::span<const std::vector<TensorRef>> draft_ids, std::uint64_t embd_row_bytes) {
    std::vector<SeqRows>& seqs = tr.seqs;
    const std::size_t R = tr.R;
    StepCost& cost = st.cost;
    const std::size_t E = I.E;
    st.allow_gemm = std::all_of(steps.begin(), steps.end(), [](const SeqStep& s) { return s.prefill; });
    st.prompt_rows = std::any_of(steps.begin(), steps.end(), [](const SeqStep& s) { return s.prefill; });
    std::vector<std::int32_t>& ids = tr.ids;
    std::vector<std::int32_t>& pos = tr.pos;
    ids.assign(R, 0);
    pos.assign(R, 0);
    tr.tree_par.assign(steps.size(), {});
    for (std::size_t si = 0; si < steps.size(); ++si) {
        std::copy(steps[si].tokens.begin(), steps[si].tokens.end(), &ids[seqs[si].r0]);
        for (std::size_t i = 0; i < seqs[si].n; ++i) pos[seqs[si].r0 + i] = seqs[si].pos0 + static_cast<std::int32_t>(i);
        if (!steps[si].tree_parents.empty()) {
            // RoPE position of a tree row = L + its depth (the leaf sits next to d1, not after dk).
            tr.tree_par[si].assign(steps[si].tree_parents.begin(), steps[si].tree_parents.end());
            for (std::size_t i = 0; i < seqs[si].n; ++i) {
                pos[seqs[si].r0 + i] = seqs[si].pos0 + static_cast<std::int32_t>(cpu::tree_depth(tr.tree_par[si], i));
            }
        }
    }
    const TensorRef rids = st.import_ro(std::as_bytes(std::span(ids)));
    const TensorRef rpos = st.import_ro(std::as_bytes(std::span(pos)));
    for (SeqRows& s : seqs) I.import_kv(st, s);
    for (std::size_t si = 0; si < steps.size(); ++si) {
        if (!tr.tree_par[si].empty()) seqs[si].tree_parent = st.import_ro(std::as_bytes(std::span(tr.tree_par[si])));
    }
    // Qwen35Options::replay_form: the per-step scalars become step-import words read on the device. A linear
    // sequence's first position word is its start row and history length (pos[r0] = KV length); its table covers
    // n_table * block_tokens rows. RoPE may then see any position below the batch's largest such capacity.
    std::uint32_t replay_positions = 0;
    if (I.replay_form) {
        const auto word_at = [](TensorRef t, std::size_t i) {
            return TensorRef{t.buffer, t.offset + i * sizeof(std::int32_t), sizeof(std::int32_t), 0};
        };
        tr.live.assign(steps.size(), 0);
        for (std::size_t si = 0; si < steps.size(); ++si) tr.live[si] = static_cast<std::int32_t>(steps[si].gdn->live());
        const TensorRef rlive = st.import_ro(std::as_bytes(std::span(tr.live)));
        std::uint64_t max_cap = 0;
        for (std::size_t si = 0; si < steps.size(); ++si) {
            SeqRows& s = seqs[si];
            const std::uint64_t cap = std::uint64_t{s.kv->blocks().size()} * s.kv->pool().layout().block_tokens;
            max_cap = std::max(max_cap, cap);
            if (!tr.tree_par[si].empty()) continue;  // tree attention has no replay form; its GDN leaf ring neither
            if (!tr.gseqs[si].chunked) tr.gseqs[si].live_word = word_at(rlive, si);
            if (cap > std::numeric_limits<std::uint32_t>::max()) continue;  // no uint32 replay_rows: plain KV / attention
            s.row_word = word_at(rpos, s.r0);
            s.replay_rows = static_cast<std::uint32_t>(cap);
        }
        // RoPE: plain past the backend's indexed-table cap (Limits::max_rope_replay_table_bytes), which a replayable
        // call may not exceed (Vulkan: Error(Unsupported)); the plain form there is the per-step staged table.
        const std::uint64_t table_cap = I.limits.max_rope_replay_table_bytes;
        if (max_cap <= std::numeric_limits<std::uint32_t>::max() &&
            (table_cap == 0 || max_cap * std::uint64_t{I.rot} * 4 <= table_cap)) {
            replay_positions = static_cast<std::uint32_t>(max_cap);
        }
    }
    tr.replay_positions = replay_positions;
    const bool any_gdn = std::any_of(I.layers.begin(), I.layers.end(), [](const LayerW& l) { return l.gdn.has_value(); });
    const Impl::Acts a = I.make_acts(st, R, any_gdn);
    const TensorRef hbuf = st.alloc(R * E);

    const auto embed = [&](TensorRef row_ids, std::size_t r0, std::size_t n) {
        I.be->get_rows(*st.s, backend::GetRowsArgs{I.embd.ref.type(), TensorRef::of(*I.embd.buf), row_ids, Impl::rows_at(a.x, r0, E),
                                                   u32(I.embd.ref.ne(1)), u32(E), u32(n), {}, {}});
    };
    if (draft_ids.empty()) {
        embed(rids, 0, R);
    } else {
        // Host rows in runs, device-sourced draft rows in runs of ids adjacent in one buffer (e.g. a lone
        // drafting sequence's chain ids, see record_chain): every row of a.x is written once.
        std::size_t run0 = 0;  // first row of the pending host run
        for (std::size_t si = 0; si < steps.size(); ++si) {
            const std::vector<TensorRef>& d = draft_ids[si];
            if (d.empty()) continue;
            const std::size_t r0 = seqs[si].r0;
            embed(rids.shifted(run0 * sizeof(std::int32_t)), run0, r0 + 1 - run0);  // ... up to and including row 0 (x)
            for (std::size_t j = 0; j < d.size();) {
                std::size_t n = 1;
                while (j + n < d.size() && d[j + n].buffer == d[j].buffer &&
                       d[j + n].offset == d[j].offset + n * sizeof(std::int32_t)) {
                    ++n;
                }
                embed(TensorRef{d[j].buffer, d[j].offset, n * sizeof(std::int32_t), 0}, r0 + 1 + j, n);
                j += n;
            }
            run0 = r0 + seqs[si].n;
        }
        if (run0 < R) embed(rids.shifted(run0 * sizeof(std::int32_t)), run0, R - run0);
    }
    cost.embedding_bytes += R * embd_row_bytes;
    // mixer_norm_fused (norm_fused_rows): that layer's mixer normalizes x itself, so its input xn is never written.
    const auto mixer_fused = [&](std::size_t li) { return Impl::norm_fused_rows(st, R) && I.mixer_norm_fused(I.layers[li]); };
    if (!I.layers.empty() && !mixer_fused(0)) I.rms_norm(st, a.x, R, E, I.layers.front().attn_norm, a.xn);
    for (std::size_t li = 0; li < I.layers.size(); ++li) {
        const LayerW& l = I.layers[li];
        Impl::Acts la = a;
        if (mixer_fused(li)) la.mnorm = &l.attn_norm;
        if (opts.capture_layer_inputs) {
            out.layer_inputs.emplace_back(R * E);
            st.download(a.x, out.layer_inputs.back());
        }
        const bool last = li + 1 == I.layers.size();
        const Vec& next_norm = last ? I.output_norm : I.layers[li + 1].attn_norm;
        const TensorRef next_out = last ? hbuf : a.xn;
        const bool next_fused = !last && mixer_fused(li + 1);
        if (l.kind == LayerKind::FullAttention) {
            I.decoder_layer(st, la, l, R, [&] { I.attention(st, la, *l.attn, l.kind_index, R, seqs, rpos, replay_positions); },
                            next_norm, next_out, next_fused);
        } else {
            I.decoder_layer(st, la, l, R, [&] { I.gdn(st, la, *l.gdn, l.kind_index, R, seqs, tr.gseqs); }, next_norm, next_out,
                            next_fused);
        }
        // attn_norm (layer 0) / post_norm / next norm accounting as one rms_norm per norm:
        // add_rms_norm counted the add and the norm; the 2 adds of the layer are counted there.
    }
    if (I.layers.empty()) I.rms_norm(st, a.x, R, E, I.output_norm, hbuf);
    // No sync here: the hidden download and the head are recorded into the same command
    // buffer, so one submit and one fence wait (in head() / the caller's sync) cover the whole forward.

    // ---- head ------------------------------------------------------------------------------
    // H1/M1 (ADR-001 WS-BI-2 step 1): KV/GDN commit happens AFTER head() succeeds, not before.
    // head() can throw (NaN logit, Error(Kernel); allocation failure, Error(Memory)/bad_alloc)
    // after this point but before any state below is touched, so on that exception pre-tick
    // KV/GDN state is genuinely intact — the precondition the engine's Memory-error retry
    // already assumes (M1) and a future per-sequence fault domain (H1) will need.
    std::vector<Impl::HeadReq> reqs;
    // The kept recording (st.hidden_rows) takes every want_hidden row of the batch into one fixed buffer, row r at
    // r * E, sized before any download is recorded (a later resize would move the memory the downloads target).
    if (st.hidden_rows != nullptr && std::any_of(steps.begin(), steps.end(), [](const SeqStep& s) { return s.want_hidden; })) {
        st.hidden_rows->resize(R * E);
    }
    for (std::size_t si = 0; si < steps.size(); ++si) {
        const SeqStep& s = steps[si];
        SeqOutput& o = out.seqs[si];
        if (s.want_hidden) {
            const std::size_t n = s.tokens.size() * E;
            std::span<float> h;
            if (st.hidden_rows != nullptr) {
                h = std::span(*st.hidden_rows).subspan(seqs[si].r0 * E, n);
            } else {
                o.hidden.resize(n);
                h = o.hidden;
            }
            st.download(Impl::rows_at(hbuf, seqs[si].r0, E), h);
        }
        if (s.want_hidden_device) {
            // Every row stays on the device for the MTP (MtpStep::hidden_device): one D2D copy into a Buffer that
            // outlives this call, instead of a download here and an upload there. The kept recording
            // (st.hidden_devs) copies into its fixed buffer for this sequence, which a replay writes again; a
            // buffer a caller still holds is never written: it gets a fresh one (and the recording re-records).
            const std::size_t bytes = seqs[si].n * E * kF32;
            if (st.hidden_devs != nullptr) {
                std::shared_ptr<Buffer>& b = st.hidden_devs->at(si);
                if (!b || b.use_count() > 1 || b->bytes() != bytes) b = std::shared_ptr<Buffer>(I.be->allocate(bytes, backend::Tier::Vram));
                o.hidden_device = b;
            } else {
                o.hidden_device = std::shared_ptr<Buffer>(I.be->allocate(bytes, backend::Tier::Vram));
            }
            I.be->copy(*st.s, backend::CopyArgs{Impl::rows_at(hbuf, seqs[si].r0, E), TensorRef::of(*o.hidden_device), bytes, {}});
        }
        if (s.logits == LogitsMode::None) continue;
        o.argmax.resize(s.logit_rows.size());
        if (s.logits == LogitsMode::Full) o.logits.resize(s.logit_rows.size() * I.n_vocab);
        for (std::size_t j = 0; j < s.logit_rows.size(); ++j) {
            reqs.push_back({seqs[si].r0 + s.logit_rows[j], &o, j, s.logits == LogitsMode::Full});
        }
    }
    I.head(st, I.lm_head, I.head_bytes, hbuf, reqs);
}

/// After the step's sync: every sequence's KV grows by its rows, its GDN slots count as written.
void commit_forward(std::span<const SeqStep> steps) {
    for (const SeqStep& s : steps) {
        s.kv->commit(s.tokens.size());
        s.gdn->mark_slots_written(s.tree_parents.empty() ? s.tokens.size() : s.tokens.size() - 1, s.n_state_slots);
    }
}

}  // namespace

namespace {

/// What a kept trunk recording binds or baked in (DecodeReplay, ChainReplay's verify): replayable only for this
/// sequence, pool and block table. The pool's and the GDN state's storage ids, not their addresses, name the device
/// buffers the recording binds: a new object can land at a freed one's address.
struct TrunkKey {
    const kv_cache::SequenceKv* kv = nullptr;
    const kv_cache::KvPool* pool = nullptr;
    std::uint64_t pool_id = 0, gdn_id = 0;
    std::size_t pool_blocks = 0;
    const kv_cache::BlockId* blocks = nullptr;
    std::size_t n_blocks = 0;
    const state::GdnState* gdn = nullptr;
    std::size_t ring = 0;
    std::size_t rows = 0, slots = 0;  // the recorded step's tokens and rollback slots (R = k + 1 verify: k + 1, k + 1)
    bool want_hidden = false;
    bool want_hidden_device = false;  // the recording copies the rows into DecodeReplay::hidden_dev (one more op)

    [[nodiscard]] bool same_key(const SeqStep& s) const noexcept {
        return kv == s.kv && pool == &s.kv->pool() && pool_id == s.kv->pool().storage_id() &&
               gdn_id == s.gdn->storage_id() && pool_blocks == s.kv->pool().total_blocks() &&
               blocks == s.kv->blocks().data() && n_blocks == s.kv->blocks().size() && gdn == s.gdn &&
               ring == s.gdn->ring_size() && rows == s.tokens.size() && slots == s.n_state_slots &&
               want_hidden == s.want_hidden && want_hidden_device == s.want_hidden_device;
    }
    void set_key(const SeqStep& s) noexcept {
        kv = s.kv;
        pool = &s.kv->pool();
        pool_id = s.kv->pool().storage_id();
        gdn_id = s.gdn->storage_id();
        pool_blocks = s.kv->pool().total_blocks();
        blocks = s.kv->blocks().data();
        n_blocks = s.kv->blocks().size();
        gdn = s.gdn;
        ring = s.gdn->ring_size();
        rows = s.tokens.size();
        slots = s.n_state_slots;
        want_hidden = s.want_hidden;
        want_hidden_device = s.want_hidden_device;
    }
};

}  // namespace

/// Qwen35Options::replay_decode: the kept recording of the last plain decode step (one sequence or a batch of
/// several, slice 3g-i). Not movable (the Step refers to `cost`, the recorded imports to `tr`'s vectors, the head
/// download to `words`).
struct Qwen35::Impl::DecodeReplay {
    std::vector<TrunkKey> keys;  // one per recorded sequence, in batch order (the rows' order in the recording)
    StepCost cost;  // the recording's cost (declared before st, which refers to it)
    Step st;
    TrunkRec tr;
    std::vector<std::byte> words;  // the head's argmax words (row r0 + j of every sequence), written again by every replay
    std::vector<float> hidden;     // the want_hidden rows (row r of the batch at r * E), written again by every replay
    /// Per sequence (batch order): the device buffer a want_hidden_device step's rows are copied into (rows x n_embd
    /// fp32), handed out as SeqOutput::hidden_device and written again by every replay; null for the others.
    std::vector<std::shared_ptr<Buffer>> hidden_dev;
    std::vector<std::size_t> len_rec;  // the recorded history lengths (StepResult::cost swaps their attention shares)
    bool forms = false;       // the recording read every per-step scalar from a word (else never replayed)

    /// Same sequences in the same order, each with its recorded pool, block table, GDN state and shape?
    [[nodiscard]] bool same_key(std::span<const SeqStep> steps) const noexcept {
        if (keys.size() != steps.size()) return false;
        for (std::size_t si = 0; si < steps.size(); ++si) {
            if (!keys[si].same_key(steps[si])) return false;
        }
        return true;
    }
    /// May a replay write every device hidden buffer the recording copies into? Not while a caller still holds one
    /// (a SeqOutput::hidden_device it was handed): that step re-records into a fresh buffer instead.
    [[nodiscard]] bool hidden_dev_free() const noexcept {
        for (std::size_t si = 0; si < keys.size(); ++si) {
            if (keys[si].want_hidden_device && (si >= hidden_dev.size() || !hidden_dev[si] || hidden_dev[si].use_count() > 1)) {
                return false;
            }
        }
        return true;
    }
    /// Does the recording bind this sequence's KV?
    [[nodiscard]] bool binds(const kv_cache::SequenceKv* kv) const noexcept {
        return std::any_of(keys.begin(), keys.end(), [kv](const TrunkKey& k) { return k.kv == kv; });
    }

    explicit DecodeReplay(const Impl& I) : st(I, cost) {}
    DecodeReplay(const DecodeReplay&) = delete;
    DecodeReplay& operator=(const DecodeReplay&) = delete;
};

namespace {

/// Is this validated step the shape Qwen35Options::replay_decode keeps: one or more sequences (slice 3g-i: a batch
/// keeps one recording for the whole batch), each of linear decode rows (a plain decode step, R = 1, or an MTP
/// verify step, R = k + 1 with its rollback slots), the argmax of every row in order, optionally its hidden rows,
/// the recurrent GDN path?
bool decode_replay_shape(const Impl& I, std::span<const SeqStep> steps, const TrunkRec& tr, const ForwardOptions& opts) {
    if (!I.replay_decode || steps.empty() || opts.capture_layer_inputs) return false;
    // A kernel-1 conv keeps the plain ring (its live slot baked in), so such a model never replays.
    const bool any_gdn = std::any_of(I.layers.begin(), I.layers.end(), [](const LayerW& l) { return l.gdn.has_value(); });
    if (any_gdn && I.conv_k < 2) return false;
    for (std::size_t si = 0; si < steps.size(); ++si) {
        const SeqStep& s = steps[si];
        bool rows_in_order = s.logit_rows.size() == s.tokens.size();
        for (std::size_t j = 0; rows_in_order && j < s.logit_rows.size(); ++j) rows_in_order = s.logit_rows[j] == j;
        if (!s.tree_parents.empty() || s.prefill || s.logits != LogitsMode::Argmax || !rows_in_order || tr.gseqs[si].chunked) {
            return false;
        }
    }
    return true;
}

/// Whether a trunk decode slot keeps a recording (call with replay_mu held).
void note_decode_kept(const Impl& I) noexcept {
    I.replay_kept.store(std::any_of(I.decode_replay.begin(), I.decode_replay.end(), [](const auto& p) { return p != nullptr; }),
                        std::memory_order_relaxed);
}

/// One begun decode step of decode_replay_shape (one sequence or a batch) through the kept recording: replayed when
/// the recording matches the step (same sequences in the same order, each with its recorded key) and the stream can
/// replay it, recorded again (into the same buffers) otherwise. Leaves out.seqs and out.cost as the plain forward
/// would. Drops the recording on any error.
void forward_decode_replay(const Impl& I, std::shared_ptr<Impl::DecodeReplay>& slot, std::span<const SeqStep> steps,
                           TrunkRec& vtr, StepResult& out, std::uint64_t embd_row_bytes) {
    std::size_t n_attn = 0;
    for (const LayerW& l : I.layers) n_attn += l.kind == LayerKind::FullAttention ? 1 : 0;
    const std::size_t E = I.E;
    try {
        if (!slot) slot = std::make_shared<Impl::DecodeReplay>(I);
        Impl::DecodeReplay& c = *slot;
        if (c.forms && c.same_key(steps) && c.hidden_dev_free() && c.st.s->replayable()) {
            // Same sequences, pools and block tables: rewrite the words in place, re-read them, run the recording
            // again. Each sequence's rows sit at its recorded r0 (same sequences, same row counts, same order).
            for (std::size_t si = 0; si < steps.size(); ++si) {
                const SeqStep& s = steps[si];
                const std::size_t r0 = c.tr.seqs[si].r0, len = s.kv->length();
                for (std::size_t i = 0; i < s.tokens.size(); ++i) {
                    c.tr.ids[r0 + i] = s.tokens[i];
                    c.tr.pos[r0 + i] = static_cast<std::int32_t>(len + i);
                }
                c.tr.live[si] = static_cast<std::int32_t>(s.gdn->live());
            }
            for (const auto& b : c.st.imports) I.be->refresh_step_input(*b);
            c.st.clean = false;
            c.st.s->replay();
            c.st.s->wait();
            c.st.clean = true;
            const std::vector<backend::ArgmaxResult> best = backend::decode_argmax(c.words);
            // The recording's cost with every sequence's history length attention share swapped for this step's.
            StepCost rec, now;
            for (std::size_t si = 0; si < steps.size(); ++si) {
                const std::size_t r0 = c.tr.seqs[si].r0, n = c.keys[si].rows;
                SeqOutput& o = out.seqs[si];
                o.argmax.resize(n);
                for (std::size_t j = 0; j < n; ++j) o.argmax[j] = cpu::TopKEntry{best.at(r0 + j).index, best.at(r0 + j).value};
                if (c.keys[si].want_hidden) {
                    const auto first = c.hidden.begin() + static_cast<std::ptrdiff_t>(r0 * E);
                    o.hidden.assign(first, first + static_cast<std::ptrdiff_t>(n * E));
                }
                if (c.keys[si].want_hidden_device) o.hidden_device = c.hidden_dev[si];
                for (std::size_t i = 0; i < n_attn; ++i) {
                    I.attention_len_cost(rec, n, c.len_rec[si]);
                    I.attention_len_cost(now, n, steps[si].kv->length());
                }
            }
            out.cost = c.cost;
            out.cost.kv_bytes = out.cost.kv_bytes - rec.kv_bytes + now.kv_bytes;
            out.cost.activation_bytes = out.cost.activation_bytes - rec.activation_bytes + now.activation_bytes;
            I.replay_replayed.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // Record (again): the previous recording's buffers are handed out again, so this one zero-fills none of
        // them and the next step can replay it. The validated TrunkRec moves in: its vectors are the step words.
        c.forms = false;
        c.keys.clear();
        c.st.recycle();
        c.st.head_words = &c.words;
        c.st.hidden_rows = &c.hidden;
        // Keep each device hidden buffer only for a sequence index that still wants one (record_forward reuses it
        // when its size fits and no caller holds it); free the rest.
        c.hidden_dev.resize(steps.size());
        for (std::size_t si = 0; si < steps.size(); ++si) {
            if (!steps[si].want_hidden_device) c.hidden_dev[si].reset();
        }
        c.st.hidden_devs = &c.hidden_dev;
        c.tr = std::move(vtr);
        c.cost = {};
        c.cost.weight_passes = 1;
        record_forward(I, c.st, steps, c.tr, out, ForwardOptions{}, {}, embd_row_bytes);
        // head() submitted and waited (row 0 wants its argmax): no second, empty submission, which would end the
        // replayable recording.
        out.cost = c.cost;
        const bool any_gdn = std::any_of(I.layers.begin(), I.layers.end(), [](const LayerW& l) { return l.gdn.has_value(); });
        bool forms = n_attn == 0 || c.tr.replay_positions > 0;
        c.keys.resize(steps.size());
        c.len_rec.resize(steps.size());
        for (std::size_t si = 0; si < steps.size(); ++si) {
            const SeqStep& s = steps[si];
            if (s.want_hidden) {
                const auto first = c.hidden.begin() + static_cast<std::ptrdiff_t>(c.tr.seqs[si].r0 * E);
                out.seqs[si].hidden.assign(first, first + static_cast<std::ptrdiff_t>(s.tokens.size() * E));
            }
            c.keys[si].set_key(s);
            c.len_rec[si] = s.kv->length();
            forms = forms && (n_attn == 0 || !c.tr.seqs[si].row_word.empty()) && (!any_gdn || !c.tr.gseqs[si].live_word.empty());
        }
        c.forms = forms;
        c.st.drop_spare();
        I.replay_recorded.fetch_add(1, std::memory_order_relaxed);
        I.replay_kept.store(true, std::memory_order_relaxed);
    } catch (...) {
        slot.reset();  // aborts the stream; the next decode step records afresh
        note_decode_kept(I);
        throw;
    }
}

/// One depth of a recorded draft chain: what it leaves behind for the next depth, the verify and the decode.
struct ChainDepth {
    std::vector<std::size_t> at;        // sequences drafting at this depth (ascending)
    std::vector<std::size_t> last_row;  // per participant: its row in `hbuf` (head input / next hidden)
    TensorRef hbuf{}, ids{};            // ids: one device int32 winning id per participant (when recorded)
    std::vector<std::byte> words;       // argmax result words, downloaded at the sync
    std::size_t slot0 = 0;              // first of its participants' entries in ChainRec::slots (when kept)
};

/// A validated draft chain (mtp_draft_chain, mtp_draft_chain_verify). The host vectors are read by recorded
/// ops at submit time: keep it alive until the sync returns.
struct ChainRec {
    std::vector<SeqRows> seqs;  // the depth-1 rows of every sequence
    std::vector<std::size_t> len0;  // MTP KV lengths on entry (the rollback point)
    std::size_t R1 = 0, max_k = 0;
    std::vector<std::int32_t> ids1, pos1;
    std::vector<std::vector<std::int32_t>> pos_d;
    std::vector<ChainDepth> depths;
    // Every drafting sequence's ids of depths 1..k side by side (sequence si at seq_base[si]), written by the
    // same argmax_ids op as each depth's ids (LmHeadArgs::ids_scatter), so the fused verify embeds one
    // sequence's drafts with one GET_ROWS in any batch. Empty when the depth-major ids already are that.
    TensorRef seq_ids{};
    std::vector<std::size_t> seq_base;
    // One entry per participant of every depth with ids, depth after depth (the order of the depth-major ids):
    // its id's element in seq_ids. Imported once for the whole chain (slots_dev), each depth reads its run.
    std::vector<std::uint32_t> slots;
    TensorRef slots_dev{};
    // Qwen35Options::replay_form: every depth's MTP KV length words, depth-major (depth d of sequence si at
    // (d - 1) * n_seq + si), all filled and imported once before depth 1 is recorded (a step import's bytes must not
    // change while it lives); the RoPE replay range record_chain chose for every depth (0 = plain RoPE).
    std::vector<std::int32_t> lens;
    TensorRef lens_dev{};
    std::uint32_t replay_positions = 0;
    /// Qwen35Options::replay_decode kept chain (host-hidden steps, slice 3e-ii; a batch, slice 3g-iii): the depth-1
    /// hidden rows of every sequence (R1 * E floats, sequence si's rows at seqs[si].r0 * E) are imported from here (a
    /// step import a replay refreshes) and copied on the device, instead of a staged upload (which a replay would not
    /// read again). Off: the plain upload of steps[i].hidden.
    std::vector<float> hidden;
    bool import_hidden = false;
};

/// Every check of a draft chain, before any state is touched.
void validate_chain(const Impl& I, const kv_cache::KvLayout& want_kv, std::span<const MtpStep> steps,
                    std::span<const std::size_t> k, ChainRec& rc, const char* what) {
    HALO_CHECK(I.mtp.has_value(), ErrorCode::Unsupported, "{}: the model has no MTP block", what);
    HALO_CHECK(I.limits.lm_head_ids, ErrorCode::Unsupported,
               "{}: the {} backend cannot write device-side winning ids (Limits::lm_head_ids)", what,
               backend::to_string(I.be->kind()));
    HALO_CHECK(k.size() == steps.size(), ErrorCode::Api, "{}: {} draft counts for {} steps", what, k.size(), steps.size());
    const std::size_t E = I.E;
    const std::size_t n_seq = steps.size();
    rc.seqs.assign(n_seq, {});
    std::vector<kv_cache::SequenceKv*> kv_ptrs(n_seq);
    std::size_t R1 = 0, max_k = 0;
    for (std::size_t si = 0; si < n_seq; ++si) {
        const MtpStep& s = steps[si];
        check_tokens(s.tokens, I.n_vocab, what, si);
        check_kv(s.kv, want_kv, what, si);
        if (s.hidden_device) {
            HALO_CHECK(s.hidden.empty() && s.tokens.size() == 1 && s.hidden_device->bytes() >= E * kF32 &&
                           s.hidden_device->backend() == I.be,
                       ErrorCode::Api,
                       "{} step {}: hidden_device needs a one-row step with no host hidden and a {}-byte buffer of "
                       "this backend",
                       what, si, E * kF32);
        } else {
            HALO_CHECK(s.hidden.size() == s.tokens.size() * E, ErrorCode::Api, "{} step {}: {} hidden floats for {} rows", what,
                       si, s.hidden.size(), s.tokens.size());
        }
        HALO_CHECK(s.first_position >= 0 &&
                       static_cast<std::size_t>(s.first_position) + s.tokens.size() + k[si] <=
                           static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
                   ErrorCode::Api, "{} step {}: bad first position {}", what, si, s.first_position);
        kv_ptrs[si] = s.kv;
        rc.seqs[si] = {R1, s.tokens.size(), s.kv, s.first_position, {}};
        R1 += s.tokens.size();
        max_k = std::max(max_k, k[si]);
    }
    check_all_distinct<kv_cache::SequenceKv>(kv_ptrs, what, "KV cache");
    rc.R1 = R1;
    rc.max_k = max_k;
    rc.len0.resize(n_seq);
    for (std::size_t si = 0; si < n_seq; ++si) rc.len0[si] = steps[si].kv->length();
}

/// Records every depth of a validated, non-empty draft chain into `st` (no sync). MTP KV lengths advance
/// as the depths are recorded: on any exception the caller truncates them back to rc.len0. Device winning
/// ids are kept for every depth that feeds a further one, and for every depth when `ids_every_depth`.
void record_chain(const Impl& I, Impl::Step& st, std::span<const MtpStep> steps, std::span<const std::size_t> k, ChainRec& rc,
                  bool ids_every_depth) {
    HALO_CHECK(I.mtp.has_value(), ErrorCode::Unsupported, "draft chain: the model has no MTP block");  // validate_chain checked
    st.prompt_rows = false;  // MTP rows: never prompt steps (norm_fused_rows)
    const MtpW& M = *I.mtp;
    const std::size_t E = I.E;
    const std::size_t n_seq = steps.size();
    const std::size_t R1 = rc.R1, max_k = rc.max_k;
    std::vector<SeqRows>& seqs = rc.seqs;
    StepCost& cost = st.cost;
    // Rows of every depth are reserved up front: the block table imported once below stays valid for
    // the whole chain, while the host-side length is advanced per depth as the ops are recorded
    // (attention / kv_write read kv->length() at record time).
    for (std::size_t si = 0; si < n_seq; ++si) steps[si].kv->reserve(steps[si].tokens.size() + (k[si] > 1 ? k[si] - 1 : 0));

    std::vector<std::int32_t>& ids1 = rc.ids1;
    std::vector<std::int32_t>& pos1 = rc.pos1;
    ids1.assign(R1, 0);
    pos1.assign(R1, 0);
    rc.pos_d.assign(max_k + 1, {});
    for (std::size_t si = 0; si < n_seq; ++si) {
        std::copy(steps[si].tokens.begin(), steps[si].tokens.end(), &ids1[seqs[si].r0]);
        for (std::size_t i = 0; i < seqs[si].n; ++i) pos1[seqs[si].r0 + i] = seqs[si].pos0 + static_cast<std::int32_t>(i);
    }
    for (SeqRows& s : seqs) I.import_kv(st, s);
    const TensorRef rids = st.import_ro(std::as_bytes(std::span(ids1)));
    const TensorRef rpos1 = st.import_ro(std::as_bytes(std::span(pos1)));
    // Qwen35Options::replay_form (next.md step 4 slice 3e): the chain's MTP block in the replay forms, as record_mtp's.
    // Each depth's rows of a sequence read their start row / history length from a word holding that sequence's MTP
    // KV length at that depth: len0 at depth 1 (its n teacher-forced rows), len0 + n + d - 2 at depth d >= 2 (one row
    // per deeper depth). All of them are known now and imported once for the whole chain (a step import's bytes must
    // not change while it lives). The block table imported above covers every depth's rows (reserved up front) and every depth
    // keeps off = position - length = pos0 - len0, so one RoPE range serves all depths: the largest cap + max(off, 0).
    const std::size_t n_depths = std::max<std::size_t>(max_k, 1);
    rc.lens.clear();
    rc.lens_dev = {};
    rc.replay_positions = 0;
    // The word of sequence si at depth d (1-based), set to its current MTP KV length; empty = the plain form.
    const auto len_word = [&](std::size_t si, std::size_t d) -> TensorRef {
        if (rc.lens_dev.empty()) return {};
        const std::uint64_t cap = std::uint64_t{steps[si].kv->blocks().size()} * steps[si].kv->pool().layout().block_tokens;
        if (cap > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) return {};  // no int32 word
        const std::size_t at = (d - 1) * n_seq + si;
        HALO_CHECK(static_cast<std::size_t>(rc.lens[at]) == steps[si].kv->length(), ErrorCode::Api,
                   "draft chain: sequence {} depth {}: length word {} but MTP KV length {}", si, d, rc.lens[at],
                   steps[si].kv->length());
        return TensorRef{rc.lens_dev.buffer, rc.lens_dev.offset + at * sizeof(std::int32_t), sizeof(std::int32_t), 0};
    };
    const auto cap_rows = [&](std::size_t si) {
        return static_cast<std::uint32_t>(std::uint64_t{steps[si].kv->blocks().size()} * steps[si].kv->pool().layout().block_tokens);
    };
    if (I.replay_form) {
        rc.lens.assign(n_depths * n_seq, 0);
        for (std::size_t si = 0; si < n_seq; ++si) {
            for (std::size_t d = 1; d <= n_depths; ++d) {
                const std::size_t len = rc.len0[si] + (d == 1 ? 0 : seqs[si].n + d - 2);
                // Past int32 no word is used (len_word: cap bounds every length); 0 keeps the import well-formed.
                rc.lens[(d - 1) * n_seq + si] =
                    len <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ? static_cast<std::int32_t>(len) : 0;
            }
        }
        rc.lens_dev = st.import_ro(std::as_bytes(std::span(rc.lens)));
        std::uint64_t max_rp = 0;
        for (std::size_t si = 0; si < n_seq; ++si) {
            const std::uint64_t cap = std::uint64_t{steps[si].kv->blocks().size()} * steps[si].kv->pool().layout().block_tokens;
            const std::uint64_t len = rc.len0[si];
            const auto pos0 = static_cast<std::uint64_t>(seqs[si].pos0);
            max_rp = std::max(max_rp, cap + (pos0 > len ? pos0 - len : 0));
            seqs[si].row_word = len_word(si, 1);
            seqs[si].replay_rows = seqs[si].row_word.empty() ? 0U : cap_rows(si);
        }
        // Plain RoPE past the backend's indexed-table cap (Limits::max_rope_replay_table_bytes), as in record_mtp.
        const std::uint64_t table_cap = I.limits.max_rope_replay_table_bytes;
        if (max_rp <= std::numeric_limits<std::uint32_t>::max() &&
            (table_cap == 0 || max_rp * std::uint64_t{I.rot} * 4 <= table_cap)) {
            rc.replay_positions = static_cast<std::uint32_t>(max_rp);
        }
    }
    const std::uint32_t replay_positions = rc.replay_positions;
    const std::uint64_t emb_row_bytes = tensor::row_bytes(M.embedding.ref.type(), static_cast<std::int64_t>(E));
    const TensorRef emb_table = TensorRef::of(*M.embedding.buf);

    // One MTP layer pass over Rd rows (mtp_forward's body); returns the post-head-norm hidden rows.
    const auto layer_pass = [&](std::size_t Rd, std::span<const SeqRows> sd, TensorRef rpos, const auto& fill_embed,
                                const auto& fill_hidden) {
        cost.weight_passes += 1;
        Impl::Acts a = I.make_acts(st, Rd, false);
        const TensorRef e = st.alloc(Rd * E), hh = st.alloc(Rd * E), cat = st.alloc(Rd * 2 * E), hbuf = st.alloc(Rd * E);
        fill_embed(e);
        fill_hidden(hh);
        cost.embedding_bytes += Rd * emb_row_bytes;
        I.rms_norm(st, e, Rd, E, M.enorm, cat.with_stride(2 * E * kF32));
        I.rms_norm(st, hh, Rd, E, M.hnorm, cat.shifted(E * kF32).with_stride(2 * E * kF32));
        I.gemv(st, cat, Rd, M.eh_proj, a.x);
        if (Impl::norm_fused_rows(st, Rd) && I.mixer_norm_fused(M.block)) {
            a.mnorm = &M.block.attn_norm;
        } else {
            I.rms_norm(st, a.x, Rd, E, M.block.attn_norm, a.xn);
        }
        I.decoder_layer(st, a, M.block, Rd, [&] { I.attention(st, a, *M.block.attn, 0, Rd, sd, rpos, replay_positions); }, M.head_norm, hbuf);
        return hbuf;
    };

    std::vector<ChainDepth>& depths = rc.depths;
    depths.assign(std::max<std::size_t>(max_k, 1), {});

    // Every depth's device winning ids live in ONE buffer, depth after depth (each depth's participants in
    // sequence order): depth d >= 2 gathers runs of participants consecutive at d-1 with one GET_ROWS. A lone
    // drafting sequence's d1..dk are then side by side already; with two or more, rc.seq_ids (below) keeps
    // sequence-major copies, so the verify embeds each sequence's drafts with one GET_ROWS (record_forward
    // joins adjacent ids).
    const auto wants_ids = [&](std::size_t d) { return ids_every_depth || d < max_k; };
    std::size_t n_ids = 0;
    for (std::size_t d = 1; d <= max_k; ++d) {
        if (wants_ids(d)) n_ids += static_cast<std::size_t>(std::count_if(k.begin(), k.end(), [&](std::size_t ks) { return ks >= d; }));
    }
    TensorRef all_ids;
    // Through the step arena (alloc_bytes), so a kept chain's re-recording gets the same buffers back and zero-fills
    // none of them (Qwen35Options::replay_decode: a recording that zero-fills a fresh buffer never replays).
    if (n_ids > 0) all_ids = st.alloc_bytes(n_ids * sizeof(std::int32_t), backend::Tier::Vram);
    std::size_t ids_used = 0;

    // The depth-major buffer interleaves sequences by depth once two or more sequences draft; the verify
    // then wants each sequence's ids together too (sequence-major copies, written by the same op).
    const auto n_drafting = static_cast<std::size_t>(std::count_if(k.begin(), k.end(), [](std::size_t ks) { return ks > 0; }));
    rc.seq_ids = {};
    rc.seq_base.assign(n_seq, 0);
    if (ids_every_depth && n_drafting > 1) {
        std::size_t n_seq_ids = 0;
        for (std::size_t si = 0; si < n_seq; ++si) {
            rc.seq_base[si] = n_seq_ids;
            n_seq_ids += k[si];
        }
        rc.seq_ids = st.alloc_bytes(n_seq_ids * sizeof(std::int32_t), backend::Tier::Vram);
        // Depth d's participants are the sequences with k >= d, ascending: every depth's slots are known now.
        rc.slots.clear();
        rc.slots.reserve(n_ids);
        for (std::size_t d = 1; d <= max_k; ++d) {
            if (!wants_ids(d)) continue;
            for (std::size_t si = 0; si < n_seq; ++si) {
                if (k[si] >= d) rc.slots.push_back(u32(rc.seq_base[si] + d - 1));
            }
        }
        HALO_CHECK(rc.slots.size() == n_ids, ErrorCode::Api, "draft chain: {} slots for {} device ids", rc.slots.size(), n_ids);
        rc.slots_dev = st.import_ro(std::as_bytes(std::span(rc.slots)));
    }

    // Head over one row per participant: no host round trip. Winning ids stay on the device (`want_ids`)
    // for the next depth's GET_ROWS; the result words are downloaded at the single sync.
    // A gathered draft head (HALO_MTP_DRAFT_IDS) maps its winning rows to token ids on the device (id_map)
    // for the next depth's GET_ROWS and the verify, and on the host in decode_chain.
    const DraftHead* dh = I.draft_head ? &*I.draft_head : nullptr;
    const std::size_t vocab_rows = dh != nullptr ? dh->ids.size()
                                   : (I.draft_vocab == 0 || I.draft_vocab > I.n_vocab) ? I.n_vocab
                                                                                        : I.draft_vocab;
    const auto head_rows = [&](ChainDepth& D, bool want_ids) {
        const std::size_t n = D.at.size();
        const TensorRef xs = st.alloc(n * E);
        for (std::size_t i = 0; i < n; ++i) {
            I.be->copy(*st.s, backend::CopyArgs{Impl::rows_at(D.hbuf, D.last_row[i], E), Impl::rows_at(xs, i, E), E * kF32, {}});
        }
        const TensorRef res = st.alloc_bytes(n * backend::kArgmaxResultBytes, backend::Tier::Host);
        TensorRef slots;
        if (want_ids) {
            HALO_CHECK(ids_used + n <= n_ids, ErrorCode::Api, "draft chain: {} + {} device ids past the {} reserved", ids_used, n,
                       n_ids);
            D.ids = all_ids.shifted(ids_used * sizeof(std::int32_t));
            D.ids.bytes = n * sizeof(std::int32_t);
            if (!rc.seq_ids.empty()) {
                // Depth d of sequence si -> element seq_base[si] + d - 1: this depth's run of rc.slots.
                D.slot0 = ids_used;
                slots = rc.slots_dev.shifted(ids_used * sizeof(std::uint32_t));
                slots.bytes = n * sizeof(std::uint32_t);
            }
            ids_used += n;
        }
        I.be->lm_head(*st.s, backend::LmHeadArgs{backend::GemvArgs{dh != nullptr ? dh->type : M.lm_head.ref.type(),
                                                                   TensorRef::of(dh != nullptr ? *dh->buf : *M.lm_head.buf), xs,
                                                                   TensorRef{}, u32(vocab_rows), u32(E), u32(n), {}},
                                                 res,
                                                 u32(dh != nullptr ? 0 : std::min<std::size_t>(I.valid_vocab, vocab_rows)),
                                                 {},
                                                 {},
                                                 D.ids,
                                                 slots,
                                                 slots.empty() ? TensorRef{} : rc.seq_ids,
                                                 (dh != nullptr && want_ids) ? TensorRef::of(*dh->map_buf) : TensorRef{}});
        D.words.resize(n * backend::kArgmaxResultBytes);
        I.be->download(*st.s, res, std::span(D.words));
        const std::uint64_t bytes = M.lm_head.ref.n_bytes();
        cost.weight_bytes += dh != nullptr ? dh->bytes : vocab_rows == I.n_vocab ? bytes : bytes / I.n_vocab * vocab_rows;
        cost.activation_bytes += cpu::traffic_matmul(n, E, vocab_rows, 0).total();
    };

    // ---- depth 1: teacher-forced rows (+ the first draft) ---------------------------------
    {
        const TensorRef hbuf = layer_pass(
            R1, seqs, rpos1,
            [&](TensorRef e) {
                I.be->get_rows(*st.s, backend::GetRowsArgs{M.embedding.ref.type(), emb_table, rids, e,
                                                           u32(M.embedding.ref.ne(1)), u32(E), u32(R1), {}, {}});
            },
            [&](TensorRef hh) {
                if (rc.import_hidden) {
                    const TensorRef rh = st.import_ro(std::as_bytes(std::span(rc.hidden)));
                    I.be->copy(*st.s, backend::CopyArgs{rh, hh, R1 * E * kF32, {}});
                    return;
                }
                for (std::size_t si = 0; si < n_seq; ++si) {
                    if (steps[si].hidden_device) {
                        I.be->copy(*st.s, backend::CopyArgs{TensorRef::of(*steps[si].hidden_device),
                                                            Impl::rows_at(hh, seqs[si].r0, E), E * kF32, {}});
                    } else {
                        I.be->upload(*st.s, Impl::rows_at(hh, seqs[si].r0, E), std::as_bytes(steps[si].hidden));
                    }
                }
            });
        for (std::size_t si = 0; si < n_seq; ++si) steps[si].kv->commit(seqs[si].n);
        ChainDepth& D = depths[0];
        D.hbuf = hbuf;
        for (std::size_t si = 0; si < n_seq; ++si) {
            if (k[si] == 0) continue;
            D.at.push_back(si);
            D.last_row.push_back(seqs[si].r0 + seqs[si].n - 1);
        }
        if (!D.at.empty()) head_rows(D, wants_ids(1));
    }

    // ---- depth d >= 2: one row per sequence still drafting; token and hidden come from depth d-1
    // on the device (ids -> GET_ROWS, D2D copy of the hidden row) ------------------------------
    for (std::size_t d = 2; d <= max_k; ++d) {
        const ChainDepth& P = depths[d - 2];
        ChainDepth& D = depths[d - 1];
        for (std::size_t si = 0; si < n_seq; ++si) {
            if (k[si] >= d) D.at.push_back(si);
        }
        const std::size_t Rd = D.at.size();
        std::vector<std::size_t> prev(Rd);  // index of each participant among P.at
        std::vector<SeqRows> sd(Rd);
        rc.pos_d[d].resize(Rd);
        for (std::size_t i = 0; i < Rd; ++i) {
            const std::size_t si = D.at[i];
            prev[i] = static_cast<std::size_t>(std::lower_bound(P.at.begin(), P.at.end(), si) - P.at.begin());
            const std::int32_t pos = seqs[si].pos0 + static_cast<std::int32_t>(seqs[si].n + d - 2);
            sd[i] = {i, 1, steps[si].kv, pos, seqs[si].table};
            sd[i].row_word = len_word(si, d);  // its MTP KV length after depths 1..d-1 (empty: plain form)
            sd[i].replay_rows = sd[i].row_word.empty() ? 0U : cap_rows(si);
            rc.pos_d[d][i] = pos;
            D.last_row.push_back(i);
        }
        const TensorRef rpos = st.import_ro(std::as_bytes(std::span(rc.pos_d[d])));
        D.hbuf = layer_pass(
            Rd, sd, rpos,
            [&](TensorRef e) {
                // One GET_ROWS per run of participants that were consecutive at depth d-1 (all of them when
                // every sequence drafts this deep).
                for (std::size_t i = 0; i < Rd;) {
                    std::size_t n = 1;
                    while (i + n < Rd && prev[i + n] == prev[i] + n) ++n;
                    I.be->get_rows(*st.s, backend::GetRowsArgs{M.embedding.ref.type(), emb_table,
                                                               P.ids.shifted(prev[i] * sizeof(std::int32_t)),
                                                               Impl::rows_at(e, i, E), u32(M.embedding.ref.ne(1)), u32(E), u32(n), {}, {}});
                    i += n;
                }
            },
            [&](TensorRef hh) {
                for (std::size_t i = 0; i < Rd; ++i) {
                    I.be->copy(*st.s, backend::CopyArgs{Impl::rows_at(P.hbuf, P.last_row[prev[i]], E), Impl::rows_at(hh, i, E),
                                                        E * kF32, {}});
                }
            });
        for (std::size_t i = 0; i < Rd; ++i) steps[D.at[i]].kv->commit(1);
        head_rows(D, wants_ids(d));
    }
}

/// The device id of sequence `si`'s depth-`d` draft (recorded with ids for that depth): its sequence-major
/// copy when the chain kept one, so a sequence's d1..dk are adjacent for record_forward's joined GET_ROWS.
TensorRef chain_draft_id(const ChainRec& rc, std::size_t si, std::size_t d) {
    const ChainDepth& D = rc.depths.at(d - 1);
    const auto it = std::lower_bound(D.at.begin(), D.at.end(), si);
    HALO_CHECK(it != D.at.end() && *it == si && !D.ids.empty(), ErrorCode::Api,
               "draft chain: sequence {} has no device id at depth {}", si, d);
    const std::size_t i = static_cast<std::size_t>(it - D.at.begin());
    if (!rc.seq_ids.empty()) {
        return TensorRef{rc.seq_ids.buffer, rc.seq_ids.offset + rc.slots.at(D.slot0 + i) * sizeof(std::int32_t), sizeof(std::int32_t), 0};
    }
    return D.ids.shifted(i * sizeof(std::int32_t));
}

/// After the chain's sync: every depth's winners into out.seqs[i].argmax, in depth order. A poisoned
/// (NaN) winner and every deeper draft of that sequence (fed id 0 on the device, not a continuation of
/// anything) are reported with index -1, never as an error: the chain already ran every depth.
/// A gathered draft head's rows map back to token ids here (`dh`).
void decode_chain(const ChainRec& rc, StepResult& out, const DraftHead* dh) {
    std::vector<char> poisoned(out.seqs.size(), 0);
    for (std::size_t d = 1; d <= rc.max_k; ++d) {
        const ChainDepth& D = rc.depths[d - 1];
        const std::vector<backend::ArgmaxResult> best = backend::decode_argmax(D.words);
        for (std::size_t i = 0; i < D.at.size(); ++i) {
            const std::size_t si = D.at[i];
            poisoned[si] = static_cast<char>(poisoned[si] != 0 || best[i].index < 0);
            const std::int32_t id = poisoned[si] != 0 ? -1
                                    : dh != nullptr   ? dh->ids[static_cast<std::size_t>(best[i].index)]
                                                      : best[i].index;
            out.seqs[si].argmax.push_back(cpu::TopKEntry{id, best[i].value});
        }
    }
}

}  // namespace

/// Qwen35Options::replay_decode: the kept recording of a fused draft + verify tick (mtp_draft_chain_verify, slice
/// 3e-ii; a batch of several sequences, slice 3g-iii): every sequence's draft chain and its linked verify in one stream.
/// Not movable (the Step refers to `cost`, the recorded imports to `rc`'s and `tr`'s vectors, the downloads to
/// `rc.depths[*].words`, `words` and `hidden`).
struct Qwen35::Impl::ChainReplay {
    /// One sequence of the recorded tick: its verify half's key, and what its chain half binds or baked in: the MTP KV
    /// (by its pool's storage id, see TrunkKey), its block-table storage and size after the chain's rows are reserved,
    /// the depth-1 row count, the draft count and first_position - MTP KV length (RoPE's replay range covers cap +
    /// off). The token, position, length, live and hidden words are rewritten per replay.
    struct SeqKey {
        TrunkKey verify;
        const kv_cache::SequenceKv* mtp_kv = nullptr;
        const kv_cache::KvPool* mtp_pool = nullptr;
        std::uint64_t mtp_pool_id = 0;
        std::size_t mtp_pool_blocks = 0;
        const kv_cache::BlockId* mtp_blocks = nullptr;
        std::size_t mtp_n_blocks = 0;
        std::size_t mtp_rows = 0, k = 0;
        std::int64_t off = 0;
        std::size_t len0_rec = 0, len_rec = 0;  // the recorded MTP KV / trunk lengths (the costs swap their attention shares)

        [[nodiscard]] bool same_key(const MtpStep& m, std::size_t km, const SeqStep& v) const noexcept {
            return verify.same_key(v) && mtp_kv == m.kv && mtp_pool == &m.kv->pool() &&
                   mtp_pool_id == m.kv->pool().storage_id() && mtp_pool_blocks == m.kv->pool().total_blocks() &&
                   mtp_blocks == m.kv->blocks().data() && mtp_n_blocks == m.kv->blocks().size() &&
                   mtp_rows == m.tokens.size() && k == km &&
                   off == std::int64_t{m.first_position} - static_cast<std::int64_t>(m.kv->length());
        }
        /// `len0`: the MTP KV length on entry (record_chain has committed the chain's rows by now).
        void set_key(const MtpStep& m, std::size_t km, const SeqStep& v, std::size_t len0) noexcept {
            verify.set_key(v);
            mtp_kv = m.kv;
            mtp_pool = &m.kv->pool();
            mtp_pool_id = m.kv->pool().storage_id();
            mtp_pool_blocks = m.kv->pool().total_blocks();
            mtp_blocks = m.kv->blocks().data();
            mtp_n_blocks = m.kv->blocks().size();
            mtp_rows = m.tokens.size();
            k = km;
            off = std::int64_t{m.first_position} - static_cast<std::int64_t>(len0);
            len0_rec = len0;
            len_rec = v.kv->length();
        }
    };

    StepCost cost;  // the recording's running cost (declared before st, which refers to it)
    Step st;
    ChainRec rc;
    TrunkRec tr;
    std::vector<std::byte> words;  // the verify head's argmax words (row r0 + j of every sequence), written again by every replay
    std::vector<float> hidden;     // the verify's want_hidden rows (batch row r at r * E), written again by every replay
    StepCost draft_cost, verify_cost;  // the recording's two StepResult costs
    std::vector<SeqKey> keys;          // one per recorded sequence, in batch order (chain step i linked to verify step i)
    bool forms = false;  // the recording read every per-step scalar from a word (else never replayed)

    explicit ChainReplay(const Impl& I) : st(I, cost) {}
    ChainReplay(const ChainReplay&) = delete;
    ChainReplay& operator=(const ChainReplay&) = delete;

    /// Same sequences in the same order, each with its recorded KVs, block tables, GDN state and shape? `chains` must be
    /// reserved for the chain's rows already (the block table the recording imported).
    [[nodiscard]] bool same_key(std::span<const MtpStep> chains, std::span<const std::size_t> k,
                                std::span<const SeqStep> verify) const noexcept {
        if (keys.size() != chains.size()) return false;
        for (std::size_t si = 0; si < chains.size(); ++si) {
            if (!keys[si].same_key(chains[si], k[si], verify[si])) return false;
        }
        return true;
    }
    /// Does the recording bind this KV (a trunk or an MTP one)?
    [[nodiscard]] bool binds(const kv_cache::SequenceKv* kv) const noexcept {
        return std::any_of(keys.begin(), keys.end(), [kv](const SeqKey& s) { return s.verify.kv == kv || s.mtp_kv == kv; });
    }
};

namespace {

/// Is this validated fused tick the shape Qwen35Options::replay_decode keeps: one or more host-hidden chain steps,
/// each with k >= 1 drafts and linked to the verify step of the same index (chain_of[i] == i; slice 3g-iii: a batch
/// keeps one recording for the whole tick), the verify steps being decode_replay_shape (k + 1 linear rows, the Argmax
/// of every row in order, hidden rows optional, the recurrent GDN path)?
bool chain_replay_shape(const Impl& I, std::span<const MtpStep> mtp, std::span<const std::size_t> k,
                        std::span<const SeqStep> verify, std::span<const std::ptrdiff_t> chain_of, const TrunkRec& tr) {
    if (!I.replay_decode || mtp.empty() || mtp.size() != verify.size()) return false;
    for (std::size_t i = 0; i < mtp.size(); ++i) {
        // A verify that keeps its rows on the device takes the plain path: the kept chain recording has no fixed
        // device hidden buffer to copy them into (DecodeReplay::hidden_dev is the lone trunk step's).
        if (chain_of[i] != static_cast<std::ptrdiff_t>(i) || k[i] < 1 || mtp[i].hidden_device || verify[i].want_hidden_device) {
            return false;
        }
    }
    return decode_replay_shape(I, verify, tr, ForwardOptions{});
}

/// Whether the chain slot keeps a recording (call with mtp_replay_mu held).
void note_chain_kept(const Impl& I) noexcept {
    I.chain_replay_kept.store(I.chain_replay != nullptr, std::memory_order_relaxed);
}

/// One begun fused tick of chain_replay_shape (one sequence or a batch) through the kept recording: replayed when the
/// recording matches the tick (same sequences in the same order, each with its recorded key) and the stream can
/// replay it, recorded again (into the same buffers) otherwise. Leaves draft_out, verify_out, the MTP KVs (grown by
/// the chain's rows) and the trunk KVs / GDN states (committed) as the plain fused tick would. Drops the recording on
/// any error; the caller then truncates the MTP KVs back to their entry lengths.
void chain_verify_replay(const Impl& I, std::shared_ptr<Impl::ChainReplay>& slot, std::span<const MtpStep> mtp,
                         std::span<const std::size_t> k, ChainRec& vrc, std::span<const SeqStep> verify, TrunkRec& vtr,
                         StepResult& draft_out, StepResult& verify_out, std::uint64_t embd_row_bytes) {
    std::size_t n_attn = 0;
    for (const LayerW& l : I.layers) n_attn += l.kind == LayerKind::FullAttention ? 1 : 0;
    const std::size_t E = I.E;
    const std::size_t n_seq = mtp.size();
    const DraftHead* dh = I.draft_head ? &*I.draft_head : nullptr;
    // A sequence's chain attention shares: n rows at len0, then one row per deeper depth (record_chain's lengths).
    const auto chain_attn = [&](StepCost& c, std::size_t n, std::size_t km, std::size_t l0) {
        I.attention_len_cost(c, n, l0);
        for (std::size_t d = 2; d <= km; ++d) I.attention_len_cost(c, 1, l0 + n + d - 2);
    };
    const auto swap_share = [](StepCost& c, const StepCost& rec, const StepCost& now) {
        c.kv_bytes = c.kv_bytes - rec.kv_bytes + now.kv_bytes;
        c.activation_bytes = c.activation_bytes - rec.activation_bytes + now.activation_bytes;
    };
    std::vector<std::size_t> len0(n_seq);
    for (std::size_t si = 0; si < n_seq; ++si) len0[si] = mtp[si].kv->length();
    // The chains' rows (n at depth 1, one per deeper depth), reserved before the key check: their block tables are
    // the ones the chain imports.
    for (std::size_t si = 0; si < n_seq; ++si) mtp[si].kv->reserve(mtp[si].tokens.size() + k[si] - 1);
    try {
        if (!slot) slot = std::make_shared<Impl::ChainReplay>(I);
        Impl::ChainReplay& c = *slot;
        if (c.forms && c.same_key(mtp, k, verify) && c.st.s->replayable()) {
            // Rewrite every word in place, re-read them, run the recording again. Each sequence's rows sit where they
            // were recorded (same sequences, same row and draft counts, same order).
            ChainRec& rc = c.rc;
            const std::size_t n_depths = rc.lens.size() / n_seq;
            for (std::size_t si = 0; si < n_seq; ++si) {
                const MtpStep& m = mtp[si];
                const std::size_t r0 = rc.seqs[si].r0, n = m.tokens.size();
                for (std::size_t i = 0; i < n; ++i) {
                    rc.ids1[r0 + i] = m.tokens[i];
                    rc.pos1[r0 + i] = m.first_position + static_cast<std::int32_t>(i);
                }
                rc.seqs[si].pos0 = m.first_position;
                for (std::size_t d = 1; d <= n_depths; ++d) {
                    const std::size_t len = len0[si] + (d == 1 ? 0 : n + d - 2);
                    rc.lens[(d - 1) * n_seq + si] =
                        len <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ? static_cast<std::int32_t>(len) : 0;
                }
                std::copy(m.hidden.begin(), m.hidden.end(), rc.hidden.begin() + static_cast<std::ptrdiff_t>(r0 * E));
            }
            // Depth d >= 2: one row per participant (the sequences with k >= d, ascending).
            for (std::size_t d = 2; d <= rc.max_k; ++d) {
                const ChainDepth& D = rc.depths[d - 1];
                for (std::size_t i = 0; i < D.at.size(); ++i) {
                    const std::size_t si = D.at[i];
                    rc.pos_d[d][i] = mtp[si].first_position + static_cast<std::int32_t>(mtp[si].tokens.size() + d - 2);
                }
            }
            for (std::size_t si = 0; si < n_seq; ++si) {
                const SeqStep& v = verify[si];
                const std::size_t r0 = c.tr.seqs[si].r0, len = v.kv->length();
                for (std::size_t i = 0; i < v.tokens.size(); ++i) {
                    c.tr.ids[r0 + i] = v.tokens[i];
                    c.tr.pos[r0 + i] = static_cast<std::int32_t>(len + i);
                }
                c.tr.live[si] = static_cast<std::int32_t>(v.gdn->live());
            }
            for (const auto& b : c.st.imports) I.be->refresh_step_input(*b);
            c.st.clean = false;
            c.st.s->replay();
            c.st.s->wait();
            c.st.clean = true;
            decode_chain(rc, draft_out, dh);
            const std::vector<backend::ArgmaxResult> best = backend::decode_argmax(c.words);
            StepCost crec, cnow, vrec, vnow;
            for (std::size_t si = 0; si < n_seq; ++si) {
                const Impl::ChainReplay::SeqKey& key = c.keys[si];
                const std::size_t r0 = c.tr.seqs[si].r0, rows = key.verify.rows;
                SeqOutput& o = verify_out.seqs[si];
                o.argmax.resize(rows);
                for (std::size_t j = 0; j < rows; ++j) o.argmax[j] = cpu::TopKEntry{best.at(r0 + j).index, best.at(r0 + j).value};
                if (key.verify.want_hidden) {
                    const auto first = c.hidden.begin() + static_cast<std::ptrdiff_t>(r0 * E);
                    o.hidden.assign(first, first + static_cast<std::ptrdiff_t>(rows * E));
                }
                chain_attn(crec, key.mtp_rows, key.k, key.len0_rec);
                chain_attn(cnow, key.mtp_rows, key.k, len0[si]);
                for (std::size_t i = 0; i < n_attn; ++i) {
                    I.attention_len_cost(vrec, rows, key.len_rec);
                    I.attention_len_cost(vnow, rows, verify[si].kv->length());
                }
            }
            draft_out.cost = c.draft_cost;
            swap_share(draft_out.cost, crec, cnow);
            verify_out.cost = c.verify_cost;
            swap_share(verify_out.cost, vrec, vnow);
            for (std::size_t si = 0; si < n_seq; ++si) mtp[si].kv->commit(mtp[si].tokens.size() + k[si] - 1);
            I.chain_replay_replayed.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // Record (again) into the previous recording's buffers, so this one zero-fills none of them and the next
        // tick can replay it. The validated ChainRec / TrunkRec move in: their vectors are the step words.
        c.forms = false;
        c.keys.clear();
        c.st.recycle();
        c.st.head_words = &c.words;
        c.st.hidden_rows = &c.hidden;
        c.rc = std::move(vrc);
        c.rc.hidden.resize(c.rc.R1 * E);
        for (std::size_t si = 0; si < n_seq; ++si) {
            std::copy(mtp[si].hidden.begin(), mtp[si].hidden.end(), c.rc.hidden.begin() + static_cast<std::ptrdiff_t>(c.rc.seqs[si].r0 * E));
        }
        c.rc.import_hidden = true;
        c.tr = std::move(vtr);
        c.cost = {};
        record_chain(I, c.st, mtp, k, c.rc, /*ids_every_depth=*/true);  // commits the chains' MTP rows
        c.draft_cost = c.cost;
        c.cost = {};
        c.cost.weight_passes = 1;
        std::vector<std::vector<TensorRef>> draft_ids(n_seq);
        for (std::size_t si = 0; si < n_seq; ++si) {
            for (std::size_t d = 1; d <= k[si]; ++d) draft_ids[si].push_back(chain_draft_id(c.rc, si, d));
        }
        record_forward(I, c.st, verify, c.tr, verify_out, ForwardOptions{}, draft_ids, embd_row_bytes);
        // head() submitted and waited for chain + verify (every verify row wants its argmax): no second, empty
        // submission, which would end the replayable recording.
        c.verify_cost = c.cost;
        decode_chain(c.rc, draft_out, dh);
        draft_out.cost = c.draft_cost;
        verify_out.cost = c.verify_cost;
        const bool any_gdn = std::any_of(I.layers.begin(), I.layers.end(), [](const LayerW& l) { return l.gdn.has_value(); });
        bool forms = c.rc.replay_positions > 0 && (n_attn == 0 || c.tr.replay_positions > 0);
        c.keys.resize(n_seq);
        for (std::size_t si = 0; si < n_seq; ++si) {
            const SeqStep& v = verify[si];
            if (v.want_hidden) {
                const auto first = c.hidden.begin() + static_cast<std::ptrdiff_t>(c.tr.seqs[si].r0 * E);
                verify_out.seqs[si].hidden.assign(first, first + static_cast<std::ptrdiff_t>(v.tokens.size() * E));
            }
            // Recorded before verify's commit (commit_forward runs after this returns): v.kv->length() is the entry length.
            c.keys[si].set_key(mtp[si], k[si], v, len0[si]);
            forms = forms && !c.rc.seqs[si].row_word.empty() && (n_attn == 0 || !c.tr.seqs[si].row_word.empty()) &&
                    (!any_gdn || !c.tr.gseqs[si].live_word.empty());
        }
        c.forms = forms;
        c.st.drop_spare();
        I.chain_replay_recorded.fetch_add(1, std::memory_order_relaxed);
        note_chain_kept(I);
    } catch (...) {
        slot.reset();  // aborts the stream; the next fused tick records afresh
        note_chain_kept(I);
        throw;
    }
}

}  // namespace

void Qwen35::forward(std::span<const SeqStep> steps, StepResult& out, const ForwardOptions& opts) const {
    const Impl& I = *impl_;
    TrunkRec tr;
    validate_forward(I, gdn_shape(), kv_layout(), steps, tr, "forward");
    begin_forward(I, steps, tr, out);
    if (steps.empty()) return;
    if (decode_replay_shape(I, steps, tr, opts)) {
        std::unique_lock<std::mutex> lk(I.replay_mu, std::try_to_lock);
        if (lk.owns_lock()) {  // else another thread holds the kept recording: the plain path below
            forward_decode_replay(I, I.decode_replay[steps.size() > 1 ? 1 : 0], steps, tr, out, embedding_row_bytes());
            commit_forward(steps);
            return;
        }
    }
    StepCost& cost = out.cost;
    cost.weight_passes = 1;
    Impl::Step st(I, cost);
    record_forward(I, st, steps, tr, out, opts, {}, embedding_row_bytes());
    st.sync();
    commit_forward(steps);
}

ReplayStats Qwen35::replay_stats() const noexcept {
    return {.recorded = impl_->replay_recorded.load(std::memory_order_relaxed),
            .replayed = impl_->replay_replayed.load(std::memory_order_relaxed),
            .kept = impl_->replay_kept.load(std::memory_order_relaxed),
            .mtp_recorded = impl_->mtp_replay_recorded.load(std::memory_order_relaxed),
            .mtp_replayed = impl_->mtp_replay_replayed.load(std::memory_order_relaxed),
            .mtp_kept = impl_->mtp_replay_kept.load(std::memory_order_relaxed),
            .chain_recorded = impl_->chain_replay_recorded.load(std::memory_order_relaxed),
            .chain_replayed = impl_->chain_replay_replayed.load(std::memory_order_relaxed),
            .chain_kept = impl_->chain_replay_kept.load(std::memory_order_relaxed)};
}

Qwen35::~Qwen35() = default;

namespace {

/// A validated MTP step (mtp_forward). The host vectors are read by recorded ops at submit time (and again by every
/// replay of a kept recording, through refresh_step_input): keep it alive until the sync returns.
struct MtpRec {
    std::vector<SeqRows> seqs;
    std::size_t R = 0;
    std::vector<std::int32_t> ids, pos;
    std::vector<std::int32_t> lens;  // Qwen35Options::replay_form: per-step MTP KV length words (imported)
    std::uint32_t replay_positions = 0;  // the RoPE replay range record_mtp chose (0 = plain RoPE)
    /// Qwen35Options::replay_decode kept recording (host-hidden steps): every step's hidden rows are imported from here
    /// (a step import a replay refreshes) and copied on the device, instead of a staged upload (which a replay
    /// would not read again). Empty: the plain upload of steps[i].hidden.
    std::vector<float> hidden;
    bool import_hidden = false;
    /// Qwen35Options::replay_decode kept recording: the last hidden row is always copied here (Impl::mtp_dev_hidden,
    /// a fixed address a replay writes again), whether or not the step wants it (want_hidden_device then hands this
    /// buffer out). Null: the plain path's fresh buffer per want_hidden_device step.
    Buffer* hidden_out = nullptr;
};

/// Every check of an MTP step, before any state is touched.
void validate_mtp(const Impl& I, const kv_cache::KvLayout& want_kv, std::span<const MtpStep> steps, MtpRec& mr) {
    const std::size_t E = I.E;
    std::vector<SeqRows>& seqs = mr.seqs;
    seqs.assign(steps.size(), {});
    std::vector<kv_cache::SequenceKv*> kv_ptrs(steps.size());
    std::size_t R = 0;
    for (std::size_t si = 0; si < steps.size(); ++si) {
        const MtpStep& s = steps[si];
        check_tokens(s.tokens, I.n_vocab, "mtp_forward", si);
        check_kv(s.kv, want_kv, "mtp_forward", si);
        if (s.hidden_device) {
            // Device-resident hidden rows (see MtpStep::hidden_device): no host copy exists.
            HALO_CHECK(s.hidden.empty() && s.hidden_device->bytes() >= s.tokens.size() * E * kF32 &&
                           s.hidden_device->backend() == I.be,
                       ErrorCode::Api,
                       "mtp_forward step {}: hidden_device needs no host hidden and a buffer of this backend of at least {} "
                       "bytes ({} rows)",
                       si, s.tokens.size() * E * kF32, s.tokens.size());
        } else {
            HALO_CHECK(s.hidden.size() == s.tokens.size() * E, ErrorCode::Api, "mtp_forward step {}: {} hidden floats for {} rows",
                       si, s.hidden.size(), s.tokens.size());
        }
        HALO_CHECK(s.first_position >= 0 &&
                       static_cast<std::size_t>(s.first_position) + s.tokens.size() <=
                           static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
                   ErrorCode::Api, "mtp_forward step {}: bad first position {}", si, s.first_position);
        kv_ptrs[si] = s.kv;
        check_rows(s.logit_rows, s.tokens.size(), "mtp_forward", si);
        seqs[si] = {R, s.tokens.size(), s.kv, s.first_position, {}};
        R += s.tokens.size();
    }
    check_all_distinct<kv_cache::SequenceKv>(kv_ptrs, "mtp_forward", "KV cache");
    mr.R = R;
}

/// Records the MTP block and its head into `st` (head() submits and waits when a row wants logits; no other sync).
/// Each step's MTP KV must already be reserved for its rows. With `st.head_words` / `st.hidden_rows` set (the kept
/// recording, one step or a batch) the argmax words / want_hidden rows land there instead of in `out`.
void record_mtp(const Impl& I, Impl::Step& st, std::span<const MtpStep> steps, MtpRec& mr, StepResult& out) {
    HALO_CHECK(I.mtp.has_value(), ErrorCode::Unsupported, "mtp_forward: the model has no MTP block");
    st.prompt_rows = false;  // MTP rows: never prompt steps (norm_fused_rows)
    const MtpW& M = *I.mtp;
    const std::size_t E = I.E;
    const std::size_t R = mr.R;
    std::vector<SeqRows>& seqs = mr.seqs;
    StepCost& cost = st.cost;
    mr.ids.assign(R, 0);
    mr.pos.assign(R, 0);
    for (std::size_t si = 0; si < steps.size(); ++si) {
        std::copy(steps[si].tokens.begin(), steps[si].tokens.end(), &mr.ids[seqs[si].r0]);
        for (std::size_t i = 0; i < seqs[si].n; ++i) mr.pos[seqs[si].r0 + i] = seqs[si].pos0 + static_cast<std::int32_t>(i);
    }
    const TensorRef rids = st.import_ro(std::as_bytes(std::span(mr.ids)));
    const TensorRef rpos = st.import_ro(std::as_bytes(std::span(mr.pos)));
    for (SeqRows& s : seqs) I.import_kv(st, s);
    // Qwen35Options::replay_form: the MTP block's per-step scalars become step-import words too. Unlike the trunk,
    // an MTP row's position is not its KV row (the Speculator drafts at MTP length + 1), so each sequence gets its
    // own word holding its MTP KV length (start row and history length). RoPE's range must hold every position a
    // replay under the same block table can see: with off = position - length (the Speculator's +1), a row at
    // length len' <= cap - n sits at most at cap + off - 1, so the range is the batch's largest cap + max(off, 0)
    // (which also holds this call's own positions, pos0 + n <= cap + off).
    mr.lens.clear();
    mr.replay_positions = 0;
    if (I.replay_form) {
        mr.lens.resize(steps.size());
        for (std::size_t si = 0; si < steps.size(); ++si) {
            // A length past int32 has no word (plain KV / attention below); 0 keeps the import well-formed.
            const std::size_t len = steps[si].kv->length();
            mr.lens[si] = len <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ? static_cast<std::int32_t>(len) : 0;
        }
        const TensorRef rlens = st.import_ro(std::as_bytes(std::span(mr.lens)));
        std::uint64_t max_rp = 0;
        for (std::size_t si = 0; si < steps.size(); ++si) {
            SeqRows& s = seqs[si];
            const std::uint64_t cap = std::uint64_t{s.kv->blocks().size()} * s.kv->pool().layout().block_tokens;
            const std::uint64_t len = s.kv->length();
            const std::uint64_t pos0 = static_cast<std::uint64_t>(s.pos0);
            max_rp = std::max(max_rp, cap + (pos0 > len ? pos0 - len : 0));
            // No int32 length word (cap bounds len + n): plain KV / attention.
            if (cap > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) continue;
            s.row_word = TensorRef{rlens.buffer, rlens.offset + si * sizeof(std::int32_t), sizeof(std::int32_t), 0};
            s.replay_rows = static_cast<std::uint32_t>(cap);
        }
        // Plain RoPE past the backend's indexed-table cap (Limits::max_rope_replay_table_bytes), as in the trunk.
        const std::uint64_t table_cap = I.limits.max_rope_replay_table_bytes;
        if (max_rp <= std::numeric_limits<std::uint32_t>::max() &&
            (table_cap == 0 || max_rp * std::uint64_t{I.rot} * 4 <= table_cap)) {
            mr.replay_positions = static_cast<std::uint32_t>(max_rp);
        }
    }
    const std::uint32_t replay_positions = mr.replay_positions;
    Impl::Acts a = I.make_acts(st, R, false);
    // concat(rmsnorm(embed(tok); enorm), rmsnorm(h; hnorm)) — embedding first (D-005): both
    // norms write straight into their half of the [R, 2E] concat rows.
    const TensorRef e = st.alloc(R * E), hh = st.alloc(R * E), cat = st.alloc(R * 2 * E), hbuf = st.alloc(R * E);
    I.be->get_rows(*st.s, backend::GetRowsArgs{M.embedding.ref.type(), TensorRef::of(*M.embedding.buf), rids, e,
                                               u32(M.embedding.ref.ne(1)), u32(E), u32(R), {}, {}});
    if (mr.import_hidden) {
        // The kept recording (host-hidden steps, every row of the batch): a step import the replay refreshes, copied
        // on the device.
        const TensorRef rh = st.import_ro(std::as_bytes(std::span(mr.hidden)));
        I.be->copy(*st.s, backend::CopyArgs{rh, hh, R * E * kF32, {}});
    } else {
        for (std::size_t si = 0; si < steps.size(); ++si) {
            if (steps[si].hidden_device) {
                I.be->copy(*st.s, backend::CopyArgs{TensorRef::of(*steps[si].hidden_device), Impl::rows_at(hh, seqs[si].r0, E),
                                                    seqs[si].n * E * kF32, {}});
            } else {
                I.be->upload(*st.s, Impl::rows_at(hh, seqs[si].r0, E), std::as_bytes(steps[si].hidden));
            }
        }
    }
    cost.embedding_bytes += R * tensor::row_bytes(M.embedding.ref.type(), static_cast<std::int64_t>(E));
    I.rms_norm(st, e, R, E, M.enorm, cat.with_stride(2 * E * kF32));
    I.rms_norm(st, hh, R, E, M.hnorm, cat.shifted(E * kF32).with_stride(2 * E * kF32));
    I.gemv(st, cat, R, M.eh_proj, a.x);
    if (Impl::norm_fused_rows(st, R) && I.mixer_norm_fused(M.block)) {
        a.mnorm = &M.block.attn_norm;
    } else {
        I.rms_norm(st, a.x, R, E, M.block.attn_norm, a.xn);
    }
    I.decoder_layer(st, a, M.block, R, [&] { I.attention(st, a, *M.block.attn, 0, R, seqs, rpos, replay_positions); }, M.head_norm,
                    hbuf);
    // No sync: the head is recorded into the same command buffer (see Qwen35::forward).

    // H1/M1: see the matching comment in Qwen35::forward -- commit after head() succeeds.
    std::vector<Impl::HeadReq> reqs;
    // The kept recording (st.hidden_rows) takes every want_hidden row of the batch into one fixed buffer, row r at
    // r * E, sized before any download is recorded (a later resize would move the memory the downloads target).
    if (st.hidden_rows != nullptr && std::any_of(steps.begin(), steps.end(), [](const MtpStep& s) { return s.want_hidden; })) {
        st.hidden_rows->resize(R * E);
    }
    for (std::size_t si = 0; si < steps.size(); ++si) {
        const MtpStep& s = steps[si];
        SeqOutput& o = out.seqs[si];
        if (s.want_hidden) {
            const std::size_t n = s.tokens.size() * E;
            std::span<float> h;
            if (st.hidden_rows != nullptr) {
                h = std::span(*st.hidden_rows).subspan(seqs[si].r0 * E, n);
            } else {
                o.hidden.resize(n);
                h = o.hidden;
            }
            st.download(Impl::rows_at(hbuf, seqs[si].r0, E), h);
        }
        if (mr.hidden_out != nullptr) {
            // The kept recording (one step): the last row always lands in the fixed buffer (handed out by the caller).
            I.be->copy(*st.s, backend::CopyArgs{Impl::rows_at(hbuf, seqs[si].r0 + seqs[si].n - 1, E),
                                                TensorRef::of(*mr.hidden_out), E * kF32, {}});
        } else if (s.want_hidden_device) {
            // The last row stays on the device for the next MTP depth: one D2D copy into a Buffer that
            // outlives this call, instead of a download here and an upload there.
            o.hidden_device = std::shared_ptr<Buffer>(I.be->allocate(E * kF32, backend::Tier::Vram));
            I.be->copy(*st.s, backend::CopyArgs{Impl::rows_at(hbuf, seqs[si].r0 + seqs[si].n - 1, E),
                                                TensorRef::of(*o.hidden_device), E * kF32, {}});
        }
        if (s.logits == LogitsMode::None) continue;
        o.argmax.resize(s.logit_rows.size());
        if (s.logits == LogitsMode::Full) o.logits.resize(s.logit_rows.size() * I.n_vocab);
        for (std::size_t j = 0; j < s.logit_rows.size(); ++j) {
            reqs.push_back({seqs[si].r0 + s.logit_rows[j], &o, j, s.logits == LogitsMode::Full});
        }
    }
    // Drafts only need a good guess (the trunk head verifies every token), so score a
    // token-row prefix of the MTP head (HALO_MTP_DRAFT_VOCAB) unless a request wants full logits.
    const bool any_full = std::any_of(reqs.begin(), reqs.end(), [](const Impl::HeadReq& r) { return r.full; });
    // A gathered draft head (HALO_MTP_DRAFT_IDS) replaces the prefix.
    I.head(st, M.lm_head, M.lm_head.ref.n_bytes(), hbuf, reqs, any_full ? 0 : I.draft_vocab,
           any_full || !I.draft_head ? nullptr : &*I.draft_head);
}

}  // namespace

namespace {

/// What a kept MTP recording binds or baked in per sequence: the MTP KV (by its pool's storage id, see TrunkKey),
/// its block-table storage and the step's shape. The token, position, length and hidden words are rewritten per
/// replay.
struct MtpKey {
    const kv_cache::SequenceKv* kv = nullptr;
    const kv_cache::KvPool* pool = nullptr;
    std::uint64_t pool_id = 0;
    std::size_t pool_blocks = 0;
    const kv_cache::BlockId* blocks = nullptr;
    std::size_t n_blocks = 0;
    std::size_t rows = 0, logit_row = 0;
    std::int64_t off = 0;  // first_position - MTP KV length: RoPE's replay range covers cap + off (record_mtp)

    static std::int64_t offset_of(const MtpStep& s) noexcept {
        return std::int64_t{s.first_position} - static_cast<std::int64_t>(s.kv->length());
    }
    [[nodiscard]] bool same_key(const MtpStep& s) const noexcept {
        return kv == s.kv && pool == &s.kv->pool() && pool_id == s.kv->pool().storage_id() &&
               pool_blocks == s.kv->pool().total_blocks() && blocks == s.kv->blocks().data() &&
               n_blocks == s.kv->blocks().size() && rows == s.tokens.size() && logit_row == s.logit_rows[0] &&
               off == offset_of(s);
    }
    void set_key(const MtpStep& s) noexcept {
        kv = s.kv;
        pool = &s.kv->pool();
        pool_id = s.kv->pool().storage_id();
        pool_blocks = s.kv->pool().total_blocks();
        blocks = s.kv->blocks().data();
        n_blocks = s.kv->blocks().size();
        rows = s.tokens.size();
        logit_row = s.logit_rows[0];
        off = offset_of(s);
    }
};

}  // namespace

/// Qwen35Options::replay_decode: the kept recording of the last MTP draft step of one sequence (slice 3d-ii-b) or a
/// batch of several (slice 3g-ii). Not movable (the Step refers to `cost`, the recorded imports to `mr`'s vectors,
/// the head download to `words`).
struct Qwen35::Impl::MtpReplay {
    StepCost cost;  // the recording's cost (declared before st, which refers to it)
    Step st;
    MtpRec mr;
    std::vector<std::byte> words;  // the head's argmax words (one per sequence, in order), written again by every replay
    std::vector<float> hidden;     // every row's hidden (row r of the batch at r * E; always downloaded, so want_hidden is
                                   // not in the key)
    std::vector<MtpKey> keys;      // one per recorded sequence, in batch order (the rows' order in the recording)
    std::vector<std::size_t> len_rec;  // the recorded MTP KV lengths (StepResult::cost swaps their attention shares)
    bool forms = false;       // the recording read every per-step scalar from a word (else never replayed)
    // The Impl::mtp_dev_hidden the recording copies its last hidden row into (slot 2 also reads its hidden from it).
    // Held, so a buffer the Impl replaced stays alive while a recording bakes it in, and is not mistaken for a new
    // one at its address. Null for host-only recordings (and every batch).
    std::shared_ptr<Buffer> dev;
    // Slot 5: the device hidden rows the recording reads (MtpStep::hidden_device, e.g. a kept trunk recording's
    // buffer, which that recording rewrites in place before every catch-up). Weak, so the recording never makes the
    // trunk's buffer look held (DecodeReplay::hidden_dev_free would re-record every verify into a fresh one); once
    // it expires the address may be reused by another buffer, which the key then refuses (the recording re-records).
    // A freed input leaves the idle recording referring to a destroyed buffer, which Vulkan allows as long as the
    // command buffer is only reset or freed afterwards, never submitted: the key refuses an expired input, a replay
    // always waits before mtp_forward returns, and while it runs the caller's MtpStep holds the input strongly.
    std::weak_ptr<const Buffer> dev_in;
    bool reads_dev_in = false;  // recorded with such an input (slot 5), expired or not

    explicit MtpReplay(const Impl& I) : st(I, cost) {}
    MtpReplay(const MtpReplay&) = delete;
    MtpReplay& operator=(const MtpReplay&) = delete;

    /// The same device hidden buffer and the same sequences in the same order, each with its recorded key?
    [[nodiscard]] bool same_key(std::span<const MtpStep> steps, const Buffer* dev_now) const noexcept {
        if (dev.get() != dev_now || keys.size() != steps.size()) return false;
        const Buffer* in = input_of(steps, dev_now);
        if (reads_dev_in != (in != nullptr) || (in != nullptr && dev_in.lock().get() != in)) return false;
        for (std::size_t si = 0; si < steps.size(); ++si) {
            if (!keys[si].same_key(steps[si])) return false;
        }
        return true;
    }
    void set_key(std::span<const MtpStep> steps, std::shared_ptr<Buffer> dev_now) {
        reads_dev_in = input_of(steps, dev_now.get()) != nullptr;
        dev_in = reads_dev_in ? std::weak_ptr<const Buffer>(steps[0].hidden_device) : std::weak_ptr<const Buffer>();
        dev = std::move(dev_now);
        keys.resize(steps.size());
        len_rec.resize(steps.size());
        for (std::size_t si = 0; si < steps.size(); ++si) {
            keys[si].set_key(steps[si]);
            len_rec[si] = steps[si].kv->length();
        }
    }
    /// Does the recording bind this MTP KV?
    [[nodiscard]] bool binds(const kv_cache::SequenceKv* kv) const noexcept {
        return std::any_of(keys.begin(), keys.end(), [kv](const MtpKey& k) { return k.kv == kv; });
    }
    /// The device hidden a lone step reads that is not the recording's own fixed buffer (slot 2 reads `dev` itself,
    /// which is in the key already), or null.
    [[nodiscard]] static const Buffer* input_of(std::span<const MtpStep> steps, const Buffer* dev_now) noexcept {
        if (steps.size() != 1 || !steps[0].hidden_device || steps[0].hidden_device.get() == dev_now) return nullptr;
        return steps[0].hidden_device.get();
    }
};

namespace {

/// The kept MTP slot of this validated step under Qwen35Options::replay_decode, or -1: one sequence, the argmax of
/// one row (a per-depth draft: the depth-1 catch-up + draft, or a deeper one-row draft), optionally its host and/or
/// device hidden out. Host hidden rows in: slot 0 (one row) or 1 (several); a device hidden in of one row:
/// slot 2, which mtp_forward takes only when that buffer is the model's own Impl::mtp_dev_hidden (any other buffer,
/// e.g. a kept trunk recording's rows for SpecConfig::trunk_device_hidden: slot 5, as are several device rows).
/// Slice 3g-ii: a batch of several sequences, each with host hidden rows in, no device hidden out and the argmax of
/// one row (the per-depth Speculator's batched drafts): slot 3 when every member has one row (depths >= 2), 4 when
/// some member brings a catch-up of several (depth 1), so a tick's depths don't evict each other (one fixed device
/// hidden buffer can't serve several sequences, so device-hidden batches take the plain path).
int mtp_replay_slot(const Impl& I, std::span<const MtpStep> steps) {
    if (!I.replay_decode || steps.empty()) return -1;
    if (steps.size() > 1) {
        for (const MtpStep& s : steps) {
            if (s.logits != LogitsMode::Argmax || s.logit_rows.size() != 1 || s.first_position < 0 || s.hidden_device ||
                s.want_hidden_device) {
                return -1;
            }
        }
        return std::all_of(steps.begin(), steps.end(), [](const MtpStep& s) { return s.tokens.size() == 1; }) ? 3 : 4;
    }
    const MtpStep& s = steps[0];
    if (s.logits != LogitsMode::Argmax || s.logit_rows.size() != 1 || s.first_position < 0) return -1;
    // Several device rows: slot 5 (the model's own buffer holds one row; mtp_forward moves a one-row step reading any
    // other buffer from slot 2 to 5 under mtp_replay_mu, where Impl::mtp_dev_hidden may be read).
    if (s.hidden_device) return s.tokens.size() == 1 ? 2 : 5;
    return s.tokens.size() == 1 ? 0 : 1;
}

/// The fixed MTP hidden buffer a kept step of `slot` with a device hidden in or out writes (call with mtp_replay_mu
/// held), or null when that step must take the plain path. Slot 2 reads its hidden from the buffer and writes it in place, so its step must pass
/// the model's current one (anything else, e.g. a plain step's fresh buffer, is the plain path). A host-hidden slot
/// overwrites it: when a caller still holds the last one handed out (more owners than the Impl and the kept
/// recordings), the Impl takes a fresh buffer and leaves the old one to its holders; the recordings that baked the
/// old one re-record (their key holds it).
std::shared_ptr<Buffer> mtp_dev_hidden_for(const Impl& I, int slot, const MtpStep& s) {
    if (slot == 2) return s.hidden_device.get() == I.mtp_dev_hidden.get() ? I.mtp_dev_hidden : nullptr;
    long owners = 1;  // the Impl
    for (const auto& r : I.mtp_replay) {
        if (r && r->dev == I.mtp_dev_hidden) ++owners;
    }
    if (!I.mtp_dev_hidden || I.mtp_dev_hidden.use_count() > owners) {
        I.mtp_dev_hidden = std::shared_ptr<Buffer>(I.be->allocate(I.E * kF32, backend::Tier::Vram));
    }
    return I.mtp_dev_hidden;
}

/// Whether any MTP slot keeps a recording (call with mtp_replay_mu held).
void note_mtp_kept(const Impl& I) noexcept {
    I.mtp_replay_kept.store(std::any_of(I.mtp_replay.begin(), I.mtp_replay.end(), [](const auto& p) { return p != nullptr; }),
                            std::memory_order_relaxed);
}

/// One MTP step of a kept slot (mtp_replay_slot) through its recording: replayed when the recording matches the
/// step and the stream can replay it, recorded again (into the same buffers) otherwise. Leaves out.seqs and
/// out.cost as the plain mtp_forward would, except that a want_hidden_device step gets `dev` (valid until the next
/// kept MTP step) instead of a fresh buffer. Drops the recording on any error. The recording always downloads
/// every row's hidden (no StepResult::cost), so steps with and without want_hidden share it (the last draft depth of
/// a tick wants none, the ones before do); with a non-null `dev` it also copies the last row there (no cost either),
/// so a slot-2 step with and without want_hidden_device shares it too. `dev` is part of the key. Slots 3 and 4
/// (slice 3g-ii) keep a batch the same way: the same sequences in the same order, each with its recorded key, replay.
void mtp_forward_replay(const Impl& I, std::shared_ptr<Impl::MtpReplay>& slot, std::span<const MtpStep> steps, MtpRec& vmr,
                        const std::shared_ptr<Buffer>& dev, StepResult& out) {
    const std::size_t E = I.E;
    try {
        if (!slot) slot = std::make_shared<Impl::MtpReplay>(I);
        Impl::MtpReplay& c = *slot;
        if (c.forms && c.same_key(steps, dev.get()) && c.st.s->replayable()) {
            // Same MTP KVs, pools, block tables and shapes in the same order: rewrite the words in place, re-read
            // them, run it again. Each sequence's rows sit at its recorded r0.
            for (std::size_t si = 0; si < steps.size(); ++si) {
                const MtpStep& s = steps[si];
                const std::size_t r0 = c.mr.seqs[si].r0;
                for (std::size_t i = 0; i < s.tokens.size(); ++i) {
                    c.mr.ids[r0 + i] = s.tokens[i];
                    c.mr.pos[r0 + i] = s.first_position + static_cast<std::int32_t>(i);
                }
                c.mr.lens[si] = static_cast<std::int32_t>(s.kv->length());
                std::copy(s.hidden.begin(), s.hidden.end(), c.mr.hidden.begin() + static_cast<std::ptrdiff_t>(r0 * E));
            }
            for (const auto& b : c.st.imports) I.be->refresh_step_input(*b);
            c.st.clean = false;
            c.st.s->replay();
            c.st.s->wait();
            c.st.clean = true;
            const std::vector<backend::ArgmaxResult> best = backend::decode_argmax(c.words);
            // The recording's cost with every MTP KV length's attention share swapped for this step's (one layer).
            StepCost rec, now;
            for (std::size_t si = 0; si < steps.size(); ++si) {
                const MtpStep& s = steps[si];
                SeqOutput& o = out.seqs[si];
                const std::int32_t row = best.at(si).index;
                const std::int32_t id = (I.draft_head && row >= 0) ? I.draft_head->ids[static_cast<std::size_t>(row)] : row;
                o.argmax.assign(1, cpu::TopKEntry{id, best.at(si).value});
                if (s.want_hidden) {
                    const auto first = c.hidden.begin() + static_cast<std::ptrdiff_t>(c.mr.seqs[si].r0 * E);
                    o.hidden.assign(first, first + static_cast<std::ptrdiff_t>(s.tokens.size() * E));
                }
                if (s.want_hidden_device) o.hidden_device = dev;
                I.attention_len_cost(rec, s.tokens.size(), c.len_rec[si]);
                I.attention_len_cost(now, s.tokens.size(), s.kv->length());
            }
            out.cost = c.cost;
            out.cost.kv_bytes = out.cost.kv_bytes - rec.kv_bytes + now.kv_bytes;
            out.cost.activation_bytes = out.cost.activation_bytes - rec.activation_bytes + now.activation_bytes;
            I.mtp_replay_replayed.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // Record (again) into the previous recording's buffers, so this one zero-fills none of them and the next
        // step can replay it. The validated MtpRec moves in: its vectors are the step words.
        c.forms = false;
        c.st.recycle();
        c.st.head_words = &c.words;
        c.st.hidden_rows = &c.hidden;
        c.mr = std::move(vmr);
        // Every sequence's host hidden rows in batch order (row r at r * E, as validate_mtp laid the rows out).
        c.mr.hidden.clear();
        for (const MtpStep& s : steps) c.mr.hidden.insert(c.mr.hidden.end(), s.hidden.begin(), s.hidden.end());
        // A device hidden in (one step) is `dev` itself (slot 2) or the buffer in the key (slot 5): record_mtp copies
        // it on the device from a fixed address, so a replay reads its current contents.
        c.mr.import_hidden = !steps[0].hidden_device;
        c.mr.hidden_out = dev.get();  // null: a host-only recording (every batch) copies nothing to the device
        c.cost = {};
        c.cost.weight_passes = 1;
        std::vector<MtpStep> rec(steps.begin(), steps.end());
        for (MtpStep& m : rec) {
            m.want_hidden = true;  // into c.hidden (st.hidden_rows); handed out below only when asked
            m.want_hidden_device = false;  // the copy into mr.hidden_out stands in for it
        }
        record_mtp(I, c.st, rec, c.mr, out);
        // head() submitted and waited (every step wants one argmax): no second, empty submission, which would end
        // the replayable recording.
        out.cost = c.cost;
        bool forms = c.mr.replay_positions > 0;
        for (std::size_t si = 0; si < steps.size(); ++si) {
            const MtpStep& s = steps[si];
            if (s.want_hidden) {
                const auto first = c.hidden.begin() + static_cast<std::ptrdiff_t>(c.mr.seqs[si].r0 * E);
                out.seqs[si].hidden.assign(first, first + static_cast<std::ptrdiff_t>(s.tokens.size() * E));
            }
            if (s.want_hidden_device) out.seqs[si].hidden_device = dev;
            forms = forms && !c.mr.seqs[si].row_word.empty();
        }
        c.set_key(steps, dev);
        c.forms = forms;
        c.st.drop_spare();
        I.mtp_replay_recorded.fetch_add(1, std::memory_order_relaxed);
        note_mtp_kept(I);
    } catch (...) {
        slot.reset();  // aborts the stream; the next MTP step records afresh
        note_mtp_kept(I);
        throw;
    }
}

}  // namespace

void Qwen35::mtp_forward(std::span<const MtpStep> steps, StepResult& out) const {
    const Impl& I = *impl_;
    HALO_CHECK(I.mtp.has_value(), ErrorCode::Unsupported, "mtp_forward: the model has no MTP block");
    MtpRec mr;
    validate_mtp(I, mtp_kv_layout(), steps, mr);
    out.seqs.assign(steps.size(), {});
    out.cost = {};
    out.layer_inputs.clear();
    out.gdn_paths.clear();
    if (steps.empty()) return;
    for (const MtpStep& s : steps) s.kv->reserve(s.tokens.size());
    if (int slot = mtp_replay_slot(I, steps); slot >= 0) {
        std::unique_lock<std::mutex> lk(I.mtp_replay_mu, std::try_to_lock);
        if (lk.owns_lock()) {  // else another thread holds the kept recording: the plain path below
            // One device row that is not the model's own buffer (a trunk verify's kept rows): slot 5, keyed on it. An
            // older fixed buffer a recording still bakes in (the model replaced it while a caller held it) takes the
            // plain path, as before, so a stale depth never evicts the depth-1 catch-up's slot-5 recording.
            if (slot == 2 && steps[0].hidden_device.get() != I.mtp_dev_hidden.get()) {
                const Buffer* in = steps[0].hidden_device.get();
                const bool baked = std::any_of(I.mtp_replay.begin(), I.mtp_replay.end(),
                                               [in](const auto& r) { return r && r->dev.get() == in; });
                slot = baked ? -1 : 5;
            }
            // Only a step with a device hidden in or out touches the fixed buffer (a host-only recording binds none:
            // its key holds a null buffer, so it never pays the copy).
            const bool uses_dev = slot == 2 || steps[0].want_hidden_device;
            const std::shared_ptr<Buffer> dev = slot >= 0 && uses_dev ? mtp_dev_hidden_for(I, slot, steps[0]) : nullptr;
            if (slot >= 0 && (!uses_dev || dev)) {
                mtp_forward_replay(I, I.mtp_replay[static_cast<std::size_t>(slot)], steps, mr, dev, out);
                for (const MtpStep& s : steps) s.kv->commit(s.tokens.size());
                return;
            }
        }
    }
    StepCost& cost = out.cost;
    cost.weight_passes = 1;
    Impl::Step st(I, cost);
    record_mtp(I, st, steps, mr, out);
    st.sync();
    for (const MtpStep& s : steps) s.kv->commit(s.tokens.size());
}

void Qwen35::drop_replays(const kv_cache::SequenceKv* only) const {
    {
        const std::lock_guard<std::mutex> lk(impl_->replay_mu);
        for (auto& slot : impl_->decode_replay) {
            if (slot && (only == nullptr || slot->binds(only))) slot.reset();
        }
        note_decode_kept(*impl_);
    }
    const std::lock_guard<std::mutex> lk(impl_->mtp_replay_mu);
    for (auto& slot : impl_->mtp_replay) {
        if (slot && (only == nullptr || slot->binds(only))) slot.reset();
    }
    note_mtp_kept(*impl_);
    if (only == nullptr) impl_->mtp_dev_hidden.reset();  // a caller still holding it keeps its own reference
    if (impl_->chain_replay && (only == nullptr || impl_->chain_replay->binds(only))) impl_->chain_replay.reset();
    note_chain_kept(*impl_);
}

void Qwen35::drop_mtp_replays() const {
    const std::lock_guard<std::mutex> lk(impl_->mtp_replay_mu);
    for (auto& slot : impl_->mtp_replay) slot.reset();
    note_mtp_kept(*impl_);
    impl_->mtp_dev_hidden.reset();  // a caller still holding it keeps its own reference
    impl_->chain_replay.reset();
    note_chain_kept(*impl_);
}

void Qwen35::mtp_draft_chain(std::span<const MtpStep> steps, std::span<const std::size_t> k, StepResult& out) const {
    const Impl& I = *impl_;
    constexpr const char* what = "mtp_draft_chain";
    ChainRec rc;
    validate_chain(I, mtp_kv_layout(), steps, k, rc, what);
    reset_result(out, steps.size());
    if (steps.empty()) return;
    try {
        Impl::Step st(I, out.cost);
        record_chain(I, st, steps, k, rc, false);
        // ---- the one submit / fence of the chain, then decode every depth's winners ----------------
        st.sync();
        decode_chain(rc, out, I.draft_head ? &*I.draft_head : nullptr);
    } catch (...) {
        for (std::size_t si = 0; si < steps.size(); ++si) steps[si].kv->truncate(rc.len0[si]);
        throw;
    }
}

void Qwen35::mtp_draft_chain_verify(std::span<const MtpStep> mtp, std::span<const std::size_t> k, StepResult& draft_out,
                                    std::span<const SeqStep> verify, std::span<const std::ptrdiff_t> chain_of,
                                    StepResult& verify_out) const {
    const Impl& I = *impl_;
    constexpr const char* what = "mtp_draft_chain_verify";
    ChainRec rc;
    validate_chain(I, mtp_kv_layout(), mtp, k, rc, what);
    TrunkRec tr;
    validate_forward(I, gdn_shape(), kv_layout(), verify, tr, what);
    HALO_CHECK(chain_of.size() == verify.size(), ErrorCode::Api, "{}: {} chain links for {} verify steps", what, chain_of.size(),
               verify.size());
    std::vector<char> linked(mtp.size(), 0);
    for (std::size_t i = 0; i < verify.size(); ++i) {
        const std::ptrdiff_t c = chain_of[i];
        if (c < 0) continue;
        HALO_CHECK(static_cast<std::size_t>(c) < mtp.size() && linked[static_cast<std::size_t>(c)] == 0, ErrorCode::Api,
                   "{} verify step {}: chain link {} is not one of the {} chain steps, or is linked twice", what, i, c, mtp.size());
        linked[static_cast<std::size_t>(c)] = 1;
        const std::size_t kc = k[static_cast<std::size_t>(c)];
        const SeqStep& v = verify[i];
        HALO_CHECK(kc >= 1 && v.tokens.size() == kc + 1 && v.tree_parents.empty() && v.positions.empty(), ErrorCode::Api,
                   "{} verify step {}: a linked step needs k >= 1 drafts (k = {}), exactly 1 + k tokens (has {}), no "
                   "tree_parents and no positions",
                   what, i, kc, v.tokens.size());
        // A link joins ONE sequence's chain and verify: the chain's last depth-1 row (x, after any queued
        // catch-up rows) sits at MTP position L, the verify's row 0 at trunk position L.
        const MtpStep& mc = mtp[static_cast<std::size_t>(c)];
        const std::size_t x_pos = static_cast<std::size_t>(mc.first_position) + mc.tokens.size() - 1;
        HALO_CHECK(x_pos == v.kv->length(), ErrorCode::Api,
                   "{} verify step {}: linked chain step {} has its x row at MTP position {}, but the trunk KV holds {} rows "
                   "(not the same sequence?)",
                   what, i, c, x_pos, v.kv->length());
    }
    reset_result(draft_out, mtp.size());
    begin_forward(I, verify, tr, verify_out);
    if (mtp.empty() && verify.empty()) return;
    if (chain_replay_shape(I, mtp, k, verify, chain_of, tr)) {
        std::unique_lock<std::mutex> lk(I.mtp_replay_mu, std::try_to_lock);
        if (lk.owns_lock()) {  // else another thread holds the kept recordings: the plain path below
            const std::vector<std::size_t> rc_len0 = rc.len0;  // the kept path moves rc away
            try {
                chain_verify_replay(I, I.chain_replay, mtp, k, rc, verify, tr, draft_out, verify_out, embedding_row_bytes());
            } catch (...) {
                for (std::size_t si = 0; si < mtp.size(); ++si) mtp[si].kv->truncate(rc_len0[si]);
                throw;
            }
            commit_forward(verify);
            return;
        }
    }
    try {
        StepCost total{};
        Impl::Step st(I, total);  // one stream: the chain, then the verify behind it
        if (!mtp.empty()) record_chain(I, st, mtp, k, rc, /*ids_every_depth=*/true);
        draft_out.cost = total;
        total = {};
        if (!verify.empty()) {
            total.weight_passes = 1;
            std::vector<std::vector<TensorRef>> draft_ids(verify.size());
            for (std::size_t i = 0; i < verify.size(); ++i) {
                if (chain_of[i] < 0) continue;
                const auto c = static_cast<std::size_t>(chain_of[i]);
                for (std::size_t d = 1; d <= k[c]; ++d) draft_ids[i].push_back(chain_draft_id(rc, c, d));
            }
            record_forward(I, st, verify, tr, verify_out, ForwardOptions{}, draft_ids, embedding_row_bytes());
        }
        // ---- the one submit / fence of the tick: chain + verify ------------------------------
        st.sync();
        verify_out.cost = total;
        if (!mtp.empty()) decode_chain(rc, draft_out, I.draft_head ? &*I.draft_head : nullptr);
        commit_forward(verify);
    } catch (...) {
        for (std::size_t si = 0; si < mtp.size(); ++si) mtp[si].kv->truncate(rc.len0[si]);
        throw;
    }
}

void Qwen35::kv_move_row(kv_cache::SequenceKv& kv, std::size_t from, std::size_t to) const {
    const Impl& I = *impl_;
    check_kv(&kv, kv_layout(), "kv_move_row", 0);
    kv_cache::KvPool& pool = kv.pool();
    const kv_cache::KvLayout& l = pool.layout();
    HALO_CHECK(l.type == backend::KvType::F32, ErrorCode::Unsupported, "kv_move_row: needs an fp32 KV cache");
    HALO_CHECK(from < kv.length() && to < kv.length() && from != to, ErrorCode::Api,
               "kv_move_row: rows {} -> {} of a {}-row KV cache", from, to, kv.length());
    if (!pool.attached()) pool.attach(*I.be);
    const std::uint64_t bt = l.block_tokens, row_bytes = l.kv_dim * kF32;
    const std::span<const kv_cache::BlockId> blocks = kv.blocks();
    const std::unique_ptr<backend::Stream> s = I.be->create_stream();
    for (std::size_t layer = 0; layer < l.n_layers; ++layer) {
        const kv_cache::KvPool::LayerImage img = pool.layer_image(layer);
        // block[layer][K|V][token][kv_dim] within the image (PerLayer segments: n_layers = 1, layer = 0).
        const std::uint64_t block_bytes = std::uint64_t{img.n_layers} * 2 * bt * row_bytes;
        for (std::uint64_t kvsel = 0; kvsel < 2; ++kvsel) {
            const auto at = [&](std::size_t row) {
                return std::uint64_t{blocks[row / bt]} * block_bytes + (std::uint64_t{img.layer} * 2 + kvsel) * bt * row_bytes +
                       (row % bt) * row_bytes;
            };
            I.be->copy(*s, backend::CopyArgs{img.ref.shifted(at(from)), img.ref.shifted(at(to)), row_bytes, {}});
        }
    }
    s->submit();
    s->wait();
}

}  // namespace halo::models
