#pragma once
// Qwen3.8 ("qwen35") forward pass (DECISIONS.md D-004, D-005, D-012, D-016, D-017).
//
// One forward for every backend (ADR-001 §4): the forward is composed from the ops of a
// halo::backend::Backend. The GGUF tensor bytes are imported into the backend read-only
// (on the CPU backend zero-copy; F32 matrices are then viewed in place and other types
// dequantize rows on demand, exactly as models::weight_matrix does); norms and other small
// vectors are dequantized once and uploaded. On the CPU backend every op is the halo::cpu
// function the pre-backend forward called, on the same values: results are bit-identical
// (tests/unit/models/test_backend_gate.cpp). The pool constructors build an internal CPU
// backend, so existing callers are unchanged.
//
// Batch-shaped entry point (ARCHITECTURE "Backend::forward", review H-1/H-2): one call
// runs S sequences, each with its own token rows, KV cache and GDN state; every matmul
// runs once over the rows of all sequences (one weight pass per call). Per-sequence ops
// (conv, GDN, attention) loop over sequences. Every per-row computation is independent of
// which other rows share the call, so a sequence's results are bit-identical whether it
// runs alone or batched (tested).
//
// GDN path: prefill uses the chunked form (chunk 64), decode and speculative verification
// the recurrent form. Recurrent calls are bit-identical however the rows are split, which
// is what makes "verify + rollback to r" == "decode r tokens" hold exactly (D-012).
//
// Failure atomicity: all inputs are validated and every KV reservation is made before any
// state is modified, so a thrown Error (bad token, KV pool exhausted) leaves every
// sequence's KV and GDN state as they were.
//
// GDN/conv state is the ADR-001 §5.3 ring and the KV pools are State-arena buffers
// (ADR-001 §5.2), both attached to the backend once (WS-BI-2: device-resident on GPU
// backends; zero-copy host memory on the CPU backend). The GDN commit is the `live` integer
// advance after the LM head succeeds (mark_slots_written); a failure leaves every sequence
// bit-for-bit at its pre-step state (KV rows are written past length(), committed after the
// status check).
//
// Not implemented yet (ADR-001 §9): the KernelPlan (WS-BI-4).
//
// Thread-safety: a Qwen35 is immutable after construction. On the CPU backend, forward()
// may be called from several threads with disjoint sequences (it shares the ThreadPool,
// which serializes). On a GPU backend the model and its backend are driven by one thread.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "halo/backends/cpu/ops.h"
#include "halo/backends/cpu/thread_pool.h"
#include "halo/backends/cpu/weight_matrix.h"
#include "halo/kv_cache/paged_kv.h"
#include "halo/model/model.h"
#include "halo/state/gdn_state.h"
#include "halo/tokenizer/tokenizer.h"

namespace halo::backend {
class Backend;
class Buffer;
}

namespace halo::models {

// ---------------------------------------------------------------------------------------
// Adapters (code review S-4)
// ---------------------------------------------------------------------------------------

/// A 2-D GGUF tensor (ggml ne = {K, N}) as an N x K WeightMatrix over rows
/// [first_row, first_row + n_rows) (n_rows = all remaining when nullopt). F32 tensors are
/// viewed in place (alignment checked); other types dequantize rows on demand with
/// tensor::dequantize_row over row_bytes(type, K). The model must outlive the matrix.
/// Throws Error(Model) for a non-2-D tensor or a row range outside it, Error(Unsupported)
/// for a type without dequantization.
[[nodiscard]] cpu::WeightMatrix weight_matrix(const model::WeightRef& w, std::size_t first_row = 0,
                                              std::optional<std::size_t> n_rows = std::nullopt);

/// Every element of a (small) tensor as fp32, in storage order (F32/F16/BF16/quantized).
[[nodiscard]] std::vector<float> weight_vector(const model::WeightRef& w);

/// Row `token` of an embedding tensor {n_embd, n_vocab} into `out` (n_embd floats).
/// Throws Error(Api) for a token outside [0, n_vocab).
void embedding_row(const model::WeightRef& embd, std::int32_t token, std::span<float> out);

/// GGUF tokenizer metadata -> tokenizer spec (D-008, D-015). Throws Error(Unsupported) for
/// a tokenizer model other than "gpt2" or a pre-tokenizer other than "qwen35", and
/// Error(Model) for missing tokens, out-of-range token types or special ids.
[[nodiscard]] tokenizer::VocabSpec vocab_spec(const model::TokenizerMetadata& meta);

// ---------------------------------------------------------------------------------------
// Batch-shaped step
// ---------------------------------------------------------------------------------------

enum class GdnPath : std::uint8_t {
    Auto,       ///< Chunked when rows > 1 and no state slots are requested, else Recurrent
    Chunked,    ///< prefill (transformers torch_chunk_gated_delta_rule semantics, chunk 64)
    Recurrent,  ///< decode / speculative verification
};

enum class LogitsMode : std::uint8_t {
    None,
    Argmax,  ///< greedy fast path (FR-007): only (index, value) of the best logit per row
    Full,    ///< the full vocab row (plus its argmax)
};

/// One sequence of a trunk step. Rows are appended at KV row kv->length() and RoPE
/// position kv->length() + i (text-only 1-D RoPE, D-004).
struct SeqStep {
    std::span<const std::int32_t> tokens;
    /// Optional; if given it must equal kv->length() + i (M-RoPE / gaps are rejected).
    std::span<const std::int32_t> positions;
    kv_cache::SequenceKv* kv = nullptr;  ///< trunk attention layers (Qwen35::kv_layout())
    state::GdnState* gdn = nullptr;      ///< Qwen35::gdn_shape()
    std::span<const std::size_t> logit_rows;  ///< row indices (ascending not required)
    LogitsMode logits = LogitsMode::Argmax;
    bool want_hidden = false;          ///< final output-normed hidden of every row (for MTP)
    std::size_t n_state_slots = 0;     ///< D-012 rollback slots to write (<= gdn->max_slots())
    GdnPath gdn_path = GdnPath::Auto;
    /// Tree verification (opt-in, HALO_MTP_TREE): parents of the rows of `tokens` (cpu::tree_*
    /// semantics; empty = an ordinary linear step). The one accepted shape is
    /// cpu::is_chain_plus_root_leaf: tokens = [x, d1 .. dk, d1'] with parents [-1, 0, 1 .. k-1, 0],
    /// i.e. the draft chain plus ONE alternate depth-1 token d1' (a sibling of d1). Requirements
    /// (Error(Api) otherwise): k >= 1, gdn_path Recurrent (or Auto), n_state_slots == k + 1,
    /// gdn->fits_tree_leaf(k + 1) (ring >= k + 3 states), `positions` empty, fp32 KV.
    /// Rows are appended in the given order (KV rows L .. L+k+1; the leaf's KV row is L+k+1)
    /// but row i sits at RoPE position L + depth(i) and attends its root path only.
    /// The GDN state is begun/committed as a (k+1)-row step: after the forward the sequence is in
    /// the "pending verify" state of the k+1 chain rows, and the leaf's state waits in the ring
    /// (GdnState::commit_tree_leaf). KV length grows by ALL k+2 rows; the caller must then either
    /// truncate to L + m (chain rows kept, commit_rows_kept(k+1, m)) or, to keep [x, d1'], call
    /// Qwen35::kv_move_row(kv, L+k+1, L+1), truncate to L+2 and GdnState::commit_tree_leaf(k+1).
    std::span<const std::int32_t> tree_parents{};
    /// Prompt rows, not decode / verify rows. Only a forward whose every step sets it may run its
    /// gemvs as the HALO_COOPMAT GEMM (fp16, not bitwise the matvec); otherwise every row is bitwise
    /// the same row decoded alone, which greedy speculative decoding relies on (a verify of 9 rows,
    /// or several sequences' rows in one forward, would otherwise exceed the GEMM's 8-vector gate).
    bool prefill = false;
    /// Keep the final output-normed hidden of EVERY row of this step on the device (SeqOutput::hidden_device: a fresh
    /// Buffer of rows x n_embd fp32, row i at i * n_embd): one device copy recorded into the forward, no download,
    /// so the rows can feed an MtpStep::hidden_device directly. Independent of want_hidden (the host download). On
    /// the plain path the buffer is allocated per step (rows x n_embd x 4 bytes of VRAM: a long prompt's rows too),
    /// so a caller short on memory keeps it to decode steps (the Speculator also asks for it on a sequence's first
    /// prefill chunk of at most kDeviceFlushChunks x SpecConfig::mtp_flush_rows rows). Under Qwen35Options::replay_decode a kept trunk step
    /// (one sequence or a batch) copies the rows into a fixed buffer of its recording per sequence instead, handed out
    /// here and written again by the next kept step of the same shape; it is part of the recording's key. A caller
    /// that still holds the shared_ptr then is never overwritten: that step gets a fresh buffer and re-records, and so
    /// does the step after it (a fresh buffer's first recording zero-fills it, which no replay may repeat), so drop it
    /// (e.g. once the MTP has read it) before the next step to keep replaying. Only the shared_ptr protects it: a raw
    /// pointer or TensorRef kept past it is overwritten by the next replay. The fused tick's verify step
    /// (mtp_draft_chain_verify) with it takes the plain path.
    bool want_hidden_device = false;
};

/// One sequence of an MTP step (D-005): row i = MTP(embed(tokens[i]), hidden[i]) at RoPE
/// position first_position + i, appended at MTP-KV row kv->length() + i.
struct MtpStep {
    std::span<const std::int32_t> tokens;  ///< the embedded tokens x_{p+1}
    std::span<const float> hidden;         ///< rows x n_embd: trunk (or MTP) hidden h_p
    kv_cache::SequenceKv* kv = nullptr;    ///< MTP layer (Qwen35::mtp_kv_layout())
    std::int32_t first_position = 1;
    std::span<const std::size_t> logit_rows;
    LogitsMode logits = LogitsMode::Argmax;
    bool want_hidden = false;              ///< post shared_head_norm hidden of every row
    /// Device-resident hidden: a Buffer of >= rows x n_embd fp32 (row i at i * n_embd) on this same backend, e.g.
    /// the SeqOutput::hidden_device an earlier mtp_forward (one row) or trunk forward (SeqStep::want_hidden_device,
    /// every row of that step) returned. When set, `hidden` must be empty and nothing is uploaded (the rows are
    /// copied device-side, in stream order). Several rows: mtp_forward only (mtp_draft_chain* take one row); under
    /// Qwen35Options::replay_decode a lone Argmax step reading any buffer but the model's own keeps its own recording
    /// (slice 3h), which a replay reads at the buffer's current contents.
    /// Additive: null (the default) is the host path, unchanged; the CPU backend accepts it too.
    /// Under Qwen35Options::replay_decode, passing back the model's own buffer (a kept step's
    /// SeqOutput::hidden_device) to a kept one-row step overwrites it in place with that step's hidden:
    /// don't branch two steps from one such buffer (copy it, or run replay_decode off).
    std::shared_ptr<const backend::Buffer> hidden_device{};
    /// Keep the LAST row of the post-head-norm hidden in a device Buffer (SeqOutput::hidden_device):
    /// a fresh one, except under Qwen35Options::replay_decode (see SeqOutput::hidden_device);
    /// independent of want_hidden (the host download).
    bool want_hidden_device = false;
};

struct SeqOutput {
    std::vector<cpu::TopKEntry> argmax;  ///< one per logit row (Argmax and Full)
    std::vector<float> logits;           ///< logit_rows.size() x n_vocab (Full only)
    std::vector<float> hidden;           ///< rows x n_embd (want_hidden only)
    /// Trunk forward with SeqStep::want_hidden_device: every row's hidden, rows x n_embd floats (a fresh Buffer, or
    /// under Qwen35Options::replay_decode the kept recording's buffer for this sequence: see SeqStep::want_hidden_device).
    /// MTP steps: the last hidden row as an n_embd-float device Buffer (MtpStep::want_hidden_device only). Under
    /// Qwen35Options::replay_decode a kept one-sequence step hands out the model's one fixed buffer instead of a
    /// fresh one: valid until the next kept MTP step (a step that passes it back as hidden_device overwrites it in
    /// place; any other kept step leaves it to a caller that still holds it and takes a new one, so a caller that
    /// keeps it past the draft phase makes every such step allocate and re-record instead of replaying).
    std::shared_ptr<backend::Buffer> hidden_device{};
};

/// Compulsory-traffic cost of one call (cpu/traffic.h model, review §3.3 / D-011):
/// weights are counted once per call because every matmul runs once over all rows.
struct StepCost {
    std::uint64_t weight_bytes = 0;      ///< stored bytes of every matrix read (each once per call) + LM head
    std::uint32_t weight_passes = 0;     ///< full weight passes (1 per forward/mtp_forward call)
    std::uint64_t embedding_bytes = 0;   ///< gathered embedding rows (one stored row per input row)
    std::uint64_t activation_bytes = 0;  ///< activations read + written by every op
    std::uint64_t state_bytes = 0;       ///< GDN recurrent/conv state read + written, + written slots
    std::uint64_t kv_bytes = 0;          ///< KV rows read by attention + rows written
    [[nodiscard]] std::uint64_t total() const noexcept {
        return weight_bytes + embedding_bytes + activation_bytes + state_bytes + kv_bytes;
    }
    StepCost& operator+=(const StepCost& o) noexcept;
};

struct StepResult {
    std::vector<SeqOutput> seqs;  ///< one per input step, same order
    StepCost cost;
    /// The GDN path each trunk step actually ran (Auto resolved); empty for mtp_forward.
    std::vector<GdnPath> gdn_paths;
    /// With ForwardOptions::capture_layer_inputs: [layer][rows x n_embd] over the
    /// concatenated rows of all sequences (layer 0 = token embeddings).
    std::vector<std::vector<float>> layer_inputs;
};

struct ForwardOptions {
    bool capture_layer_inputs = false;
};

/// Construction-time kernel choices (the CPU tunables the autotuner can set, TRD §64).
struct Qwen35Options {
    /// Chunk length of the chunked GDN prefill (transformers uses 64). Any value >= 1 is the
    /// same function within fp32 tolerance; results are bitwise reproducible per value.
    std::size_t gdn_chunk = 64;
    /// M2: the tokenizer's real vocabulary size, when smaller than the (possibly padded)
    /// GGUF LM-head row count. 0 = no clamp (the head's full row count is the vocabulary).
    /// Excludes padded rows from the fused greedy argmax; never affects full logits output.
    std::size_t valid_vocab = 0;
    /// next.md step 4: keep a small pool of backend streams instead of creating one per forward.
    /// nullopt = the HALO_STREAM_REUSE env var (default off), as before; set it to test both paths
    /// in one process.
    std::optional<bool> reuse_streams = std::nullopt;
    /// next.md step 6: which same-input projections load row-concatenated as one gemv (Vulkan
    /// only): "1" / "all", or a comma list of "ffn" (gate+up), "ba" (GDN beta+alpha), "qkv"
    /// (attention q+k+v); "" / "0" = none. nullopt = the HALO_FUSE_GEMV env var (default off).
    std::optional<std::string> fuse_gemv = std::nullopt;
    /// next.md step 2: MTP drafts score only the first N token rows of the MTP head (a contiguous
    /// prefix of the row-major matrix; the trunk head still verifies every draft, so greedy output
    /// cannot change). 0, or N >= n_vocab, = the full head. A step that asks for Full logits always
    /// gets the full head. nullopt = the HALO_MTP_DRAFT_VOCAB env var (default 0).
    std::optional<std::size_t> mtp_draft_vocab = std::nullopt;
    /// next.md step 2 (FR-Spec): MTP drafts score only these token ids' rows, gathered from the MTP head at
    /// load into a draft head of their own, in this order (put the most frequent first: ties go to the
    /// earlier id). The trunk head still verifies every draft, so greedy output cannot change. Every id must
    /// be below the valid vocabulary and appear once (Error(Model) otherwise). Set, it replaces
    /// mtp_draft_vocab's prefix; an empty list = no list. A step that asks for Full logits always gets the full
    /// head. nullopt (and mtp_draft_vocab nullopt too) = the HALO_MTP_DRAFT_IDS env var: the path of a text
    /// file of whitespace-separated ids (default unset). An explicit mtp_draft_vocab ignores the env list.
    std::optional<std::vector<std::int32_t>> mtp_draft_ids = std::nullopt;
    /// next.md step 8: upload the Q5_K / Q6_K / IQ4_XS gemv weights in the tensor::gemv_repack plane
    /// layout (Vulkan only; LM-head / embedding tables and fused-projection buffers stay raw).
    /// nullopt = the HALO_REPACK env var (default off).
    std::optional<bool> repack = std::nullopt;
    /// next.md step 4 slice 3 (opt-in; the engine sets it with replay_decode, HALO_REPLAY_DECODE): record every trunk
    /// forward in the backends' replay form, so its per-step scalars are read from step-import words on the device
    /// instead of being baked into the recording: RoPE gets RopeArgs::replay_positions (the batch's largest block-table
    /// capacity in rows), each linear (non-tree) sequence's KV write and attention read their start row / history
    /// length from its first position word (KvWriteArgs::start_row, AttentionArgs::q_offset_word, replay_rows = its
    /// table's capacity), and each recurrent non-tree sequence's GDN and conv read the ring's live slot from a word
    /// (StateRing::live_word). Tree rows keep the plain forms, a chunked step keeps the plain GDN and conv ring, and
    /// RoPE keeps the plain form when the capacity's indexed table would pass the backend's
    /// Limits::max_rope_replay_table_bytes (Vulkan: 64 MiB, 262144 positions at rot_dims 64), as does a KV write /
    /// attention whose table covers 2^32 rows or more. mtp_forward records the MTP block the same way (slice 3d-ii),
    /// except that each sequence's start row / history length comes from its own word holding its MTP KV length (an MTP
    /// row's position is not its KV row) and RoPE's range is the capacity + (position - length), so a replay under
    /// the same table stays in range; a KV / attention table past 2^31 rows keeps the plain form. The draft chain
    /// (mtp_draft_chain, the chain half of mtp_draft_chain_verify) records the same forms (slice 3e): depth d of a
    /// sequence reads its own word holding its MTP KV length at that depth (len0, then len0 + n + d - 2), and one RoPE
    /// range (largest capacity + max(position - length, 0)) serves every depth. Results are bit for bit the
    /// plain form's; replay_decode replays the trunk's. CPU and Vulkan backends only (Error(Unsupported) at
    /// construction otherwise: HIP refuses the replay forms).
    bool replay_form = false;
    /// next.md step 4 slice 3b (opt-in: CpuEngineOptions::replay_decode / HALO_REPLAY_DECODE; needs replay_form, Error(Api) at construction
    /// otherwise): forward() keeps the recording of its last decode step of one sequence or a batch of several
    /// (slice 3g-i; per sequence linear rows: a plain decode step, R = 1, or an MTP verify step, R = k + 1 with its
    /// rollback slots (slice 3d); Argmax of every row in order, hidden rows optional (host, and since next.md step 4's
    /// device-hidden work device rows too: SeqStep::want_hidden_device), no prefill, no tree, no layer
    /// capture, the recurrent GDN path) with every per-step buffer at a fixed address, and runs the next step of the
    /// same shape (the same sequences in the same order, each with the same rows, rollback slots, want_hidden and
    /// want_hidden_device, no device hidden buffer still held by a caller) by
    /// rewriting every sequence's token, position and ring live words in place (Backend::refresh_step_input) and
    /// replaying it (Stream::replay()) while every sequence, its KV pool and its block table (same blocks storage,
    /// same length) are the recorded ones; any other step re-records (a lone sequence's step and a batch keep
    /// separate recordings, so alternating between them evicts neither) (CPU streams never replay, so there every
    /// step re-records). The fused draft + verify tick (mtp_draft_chain_verify) has its own kept recording (below). Results, state and
    /// StepResult::cost are bit for bit the plain forward's. The kept recording binds the sequence's KV pool and
    /// GDN slab of every sequence; it is matched by their storage ids (KvPool::storage_id, GdnState::storage_id), so a
    /// new state at a destroyed one's address re-records instead of replaying. drop_replays() frees the kept
    /// recording and its buffers (e.g. when one of its sequences ends).
    /// Slice 3d-ii-b: mtp_forward() keeps two more recordings beside it (draft and verify alternate every tick), one
    /// for one-row steps and one for longer ones: its last step of one sequence with host hidden rows and the Argmax
    /// of one row (the per-depth Speculator's drafts: the depth-1 catch-up + draft and every deeper one-row draft),
    /// want_hidden optional (always downloaded, so not part of the key); device hidden in or out: slice 3f below. The next step
    /// with the same MTP SequenceKv (pool storage id, block-table storage and size), row count, logit row and
    /// first_position - MTP KV length rewrites its token, position, MTP KV length and hidden-row words and replays;
    /// anything else re-records that slot. The hidden rows are a step import copied on the
    /// device (not a staged upload, which a replay would not read again). Results, MTP KV and cost are bit for bit
    /// the plain mtp_forward's; ReplayStats::mtp_* count it.
    /// Slice 3f: the HALO_MTP_DEVICE_HIDDEN draft depths replay too. A kept MTP step that sets want_hidden_device
    /// copies its last hidden row into one fixed device buffer of the model, handed out as SeqOutput::hidden_device
    /// (the buffer is in the key; host-only recordings bind none), and a third slot keeps the one-row steps whose
    /// MtpStep::hidden_device is that buffer (it reads it and writes the next hidden in place). A device hidden that
    /// is not the model's current buffer (e.g. from a plain step) takes the plain path; when a host-hidden kept step
    /// would overwrite the buffer while a caller still holds it, the model takes a fresh one and the recordings
    /// that baked the old one re-record. drop_mtp_replays() / drop_replays() release the buffer with the slots.
    /// Slice 3g-ii: a batch of several sequences in one mtp_forward() (the per-depth Speculator's batched drafts),
    /// each with host hidden rows in, no device hidden out and the Argmax of one row, keeps two more recordings (one
    /// for batches of one-row drafts, one for depth-1 batches with a catch-up of several rows, apart from the lone
    /// sequence's, so neither a tick's depths nor lone and batched drafts evict each other). The next batch of the same sequences in the same
    /// order, each with the key above, rewrites every sequence's words at its recorded rows and replays; any other
    /// batch re-records it. A batch with a Full-logits member or a device hidden in or out takes the plain path.
    /// drop_replays(kv) frees every MTP recording that binds that MTP KV.
    /// Slice 3h: a lone step (Argmax of one row) whose MtpStep::hidden_device is any buffer but the model's own fixed
    /// one (one row or several: SpecConfig::trunk_device_hidden's depth-1 catch-up reading the kept trunk recording's
    /// SeqOutput::hidden_device, which that recording rewrites in place every verify) keeps a sixth recording, keyed
    /// like slot 1 plus that buffer. The key holds the buffer weakly (a strong hold would make the trunk recording
    /// see its buffer as held and re-record every verify): the next step reading the same live buffer with the same
    /// key replays over its current contents; another buffer, or one at the address of a freed one, re-records.
    /// want_hidden_device out writes the model's fixed buffer as the other slots do.
    /// Slice 3e-ii: mtp_draft_chain_verify() keeps one more recording, its last fused tick of one sequence: one
    /// host-hidden chain step with k >= 1 drafts linked to a verify step of the kept trunk shape above (k + 1 linear
    /// rows, Argmax of every row, hidden optional). The next tick with the same trunk key, the same MTP SequenceKv
    /// (pool storage id, block-table storage and size once the chain's rows are reserved), depth-1 row count, k and
    /// first_position - MTP KV length rewrites the chain's token, position, per-depth length and hidden words and the
    /// verify's token, position and live words, and replays; anything else re-records it. It binds the MTP KV as
    /// well, so drop_mtp_replays() frees it too. Drafts, verify rows, both costs and every KV / GDN state are bit for
    /// bit the plain fused tick's; ReplayStats::chain_* count it.
    /// Slice 3g-iii: a fused tick of several sequences (chain step i linked to verify step i, every one of the shape
    /// above) goes through the same kept recording: the next tick of the same sequences in the same order, each with
    /// the key above, rewrites every sequence's words at its recorded rows and replays; any other batch (order, size,
    /// member, one key field of one member) re-records it, and a chain_of that is not the identity takes the plain
    /// path. drop_replays(kv) frees it when it binds that trunk or MTP KV of any member.
    bool replay_decode = false;
    /// next.md step 10: forwards (one row, or several without prompt rows: decode batches, MTP verifies, every
    /// mtp_forward; a multi-row forward with a SeqStep::prefill step keeps the separate norms) skip the post-attention rms_norm and let the FFN gate / up gemvs
    /// normalize their raw input rows themselves (GemvArgs::norm_w), in every layer whose gate and up are unfused,
    /// non-repacked F32 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_XS Mats (the MTP block too). Likewise the mixer's input norm
    /// (attn_norm) in every layer whose attention q / k / v or GDN qkv / gate / beta / alpha all qualify: the previous
    /// layer's last add + norm becomes a plain add (layer 0 and the MTP block skip their rms_norm). Bit for bit the unfused norm + gemv, so it
    /// is used only where the backend guarantees that (Limits::max_fused_norm_cols > 0: Vulkan with the tree
    /// reduction at reduce_workgroup 256); elsewhere it is off whatever this says. nullopt = the HALO_FUSE_NORM env
    /// var (default off).
    std::optional<bool> fuse_norm = std::nullopt;
};

/// Counters of Qwen35Options::replay_decode (Qwen35::replay_stats()).
struct ReplayStats {
    std::uint64_t recorded = 0;  ///< decode / verify steps recorded into the kept stream (first use, shape change, CPU)
    std::uint64_t replayed = 0;  ///< decode / verify steps run by Stream::replay()
    bool kept = false;           ///< a decode recording is kept now (drop_replays() clears it)
    /// The kept MTP draft recording (slice 3d-ii-b; mtp_forward steps of one sequence, see replay_decode).
    std::uint64_t mtp_recorded = 0;  ///< MTP draft steps recorded into the kept MTP stream
    std::uint64_t mtp_replayed = 0;  ///< MTP draft steps run by Stream::replay()
    bool mtp_kept = false;           ///< an MTP draft recording is kept now (drop_replays() / drop_mtp_replays() clear it)
    /// The kept fused draft + verify ticks (slice 3e-ii / 3g-iii; mtp_draft_chain_verify, see replay_decode).
    std::uint64_t chain_recorded = 0;  ///< fused ticks recorded into the kept chain stream
    std::uint64_t chain_replayed = 0;  ///< fused ticks run by Stream::replay()
    bool chain_kept = false;           ///< a fused-tick recording is kept now (drop_replays() / drop_mtp_replays() clear it)
};

/// Which fused projection forms the loaded layers actually contain (Qwen35Options::fuse_gemv).
/// A requested fusion is skipped per layer when the backend is not Vulkan or the parts' types differ.
struct FusedProjections {
    bool ffn = false;
    bool ba = false;
    bool qkv = false;
    /// The fused beta|alpha gemv also applies the GDN gates (GemvArgs::gates; backend::Limits::gemv_gdn_gates and
    /// F32 / Q8_0 beta|alpha weights), so no layer runs a separate gdn_gates dispatch.
    bool ba_gates = false;
    /// The fused gate|up gemv also applies SwiGLU (GemvArgs::swiglu; backend::Limits::gemv_swiglu), so decode and
    /// MTP-verify forwards run no separate swiglu dispatch and write no [R, 2 n_ff] intermediate. Prefill
    /// forwards (SeqStep::prefill, which may take the HALO_COOPMAT GEMM) keep gemv + swiglu.
    bool ffn_swiglu = false;
};

class Qwen35 {
public:
    /// `model` and `pool` must outlive this object. pool may be null (single-threaded).
    /// Throws Error(Unsupported) for weight types without dequantization.
    Qwen35(const model::NormalizedModel& model, cpu::ThreadPool* pool);
    /// As above with explicit kernel options. Error(Config) for gdn_chunk outside [1, 4096];
    /// Error(Unsupported) for a gdn_chunk above the backend's limit (the CPU backend's chunked
    /// GDN accepts at most 1024; before ADR-001 such a chunk failed at the first chunked
    /// forward with Error(Kernel) instead).
    Qwen35(const model::NormalizedModel& model, cpu::ThreadPool* pool, const Qwen35Options& options);
    /// Over any backend (ADR-001 §6.1); `backend` must outlive this object. Error(Unsupported)
    /// when a model dimension or gdn_chunk exceeds the backend's Limits.
    Qwen35(const model::NormalizedModel& model, backend::Backend& backend, const Qwen35Options& options = {});
    ~Qwen35();
    Qwen35(const Qwen35&) = delete;
    Qwen35& operator=(const Qwen35&) = delete;
    /// Whether forwards reuse pooled streams (Qwen35Options::reuse_streams, else HALO_STREAM_REUSE).
    [[nodiscard]] bool reuse_streams() const noexcept;
    /// Whether trunk forwards record in the backends' replay form (Qwen35Options::replay_form).
    [[nodiscard]] bool replay_form() const noexcept;
    /// Whether plain decode steps keep and replay their recording (Qwen35Options::replay_decode).
    [[nodiscard]] bool replay_decode() const noexcept;
    /// Recorded / replayed decode steps since construction and whether a recording is kept
    /// (Qwen35Options::replay_decode; zeros when off). Lock-free: never waits for a forward.
    [[nodiscard]] ReplayStats replay_stats() const noexcept;
    /// Drops the kept decode and MTP draft recordings and their buffers (Qwen35Options::replay_decode; a no-op
    /// otherwise), e.g. when the sequence it last decoded ends. With `only` set, drops each only when it was recorded
    /// for that KV (a trunk SequenceKv names the decode recording, also a batch's that holds it; an MTP one the draft
    /// recording; other sequences' recordings stay).
    void drop_replays(const kv_cache::SequenceKv* only = nullptr) const;
    /// Drops every kept MTP draft recording (Qwen35Options::replay_decode slice 3d-ii-b; a no-op otherwise), e.g.
    /// when a sequence retires or loses its MTP KV: the next draft step records afresh.
    void drop_mtp_replays() const;
    /// Fused projection forms present in the loaded layers (all false unless fuse_gemv / HALO_FUSE_GEMV asked).
    [[nodiscard]] FusedProjections fused_projections() const noexcept;
    /// Token rows an Argmax MTP draft scores: the gathered list's length (mtp_draft_ids / HALO_MTP_DRAFT_IDS; its
    /// ids may lie anywhere below the valid vocabulary, see mtp_draft_ids()), else the prefix
    /// (Qwen35Options::mtp_draft_vocab, else HALO_MTP_DRAFT_VOCAB, clamped to n_vocab; n_vocab when unset);
    /// 0 without an MTP block.
    [[nodiscard]] std::size_t mtp_draft_vocab() const noexcept;
    /// The ids of the gathered draft head (Qwen35Options::mtp_draft_ids), in its row order; empty = none.
    [[nodiscard]] std::span<const std::int32_t> mtp_draft_ids() const noexcept;
    /// Weight matrices loaded in the repacked layout (Qwen35Options::repack, else HALO_REPACK); 0 when off,
    /// on a non-Vulkan backend, or when the model has no Q5_K / Q6_K / IQ4_XS gemv weights.
    [[nodiscard]] std::size_t repacked_mats() const noexcept;
    /// Layers (trunk + the MTP block) whose FFN takes the fused-norm gate / up gemvs (Qwen35Options::fuse_norm,
    /// else HALO_FUSE_NORM); 0 when off, when the backend cannot fuse bitwise, or when no layer's gate / up qualify.
    [[nodiscard]] std::size_t norm_fused_layers() const noexcept;
    /// Layers (trunk + the MTP block) whose mixer takes the fused-norm input gemvs (same option); 0 when off,
    /// when the backend cannot fuse bitwise, or when no layer's mixer input Mats all qualify.
    [[nodiscard]] std::size_t mixer_norm_fused_layers() const noexcept;

    [[nodiscard]] const model::Qwen35HParams& hparams() const noexcept;
    [[nodiscard]] const model::NormalizedModel& model() const noexcept { return *model_; }
    [[nodiscard]] bool has_mtp() const noexcept;
    [[nodiscard]] std::size_t n_vocab() const noexcept;
    [[nodiscard]] std::size_t n_embd() const noexcept;
    [[nodiscard]] std::size_t gdn_chunk() const noexcept;
    /// The backend the forward runs on (the internal CPU backend for the pool constructors).
    [[nodiscard]] backend::Backend& backend() const noexcept;

    [[nodiscard]] kv_cache::KvLayout kv_layout(std::size_t block_tokens = 16) const;
    [[nodiscard]] kv_cache::KvLayout mtp_kv_layout(std::size_t block_tokens = 16) const;
    [[nodiscard]] state::GdnShape gdn_shape() const;

    /// Trunk step over all sequences. On success every sequence's KV length grows by its
    /// row count and its GDN state has advanced (slots written as requested).
    void forward(std::span<const SeqStep> steps, StepResult& out, const ForwardOptions& opts = {}) const;

    /// MTP block step (D-005). Error(Unsupported) if the model has no MTP block.
    void mtp_forward(std::span<const MtpStep> steps, StepResult& out) const;

    /// Chained MTP drafting (HALO_MTP_CHAIN): the depth-1 step of every sequence (`steps`, as for
    /// mtp_forward: teacher-forced rows, host `hidden` or one-row `hidden_device`) followed by
    /// k[i] - 1 further one-row draft depths, recorded into ONE command stream with ONE submit / wait.
    /// The winning token of depth d feeds depth d + 1's embedding lookup straight from device memory
    /// (LmHeadArgs::ids -> GET_ROWS) and its hidden row stays on the device, so nothing crosses to the
    /// host until the end. k[i] == 0: the sequence only runs its depth-1 rows (teacher-forced flush,
    /// no logits). out.seqs[i].argmax holds the k[i] drafts in depth order (empty for k[i] == 0);
    /// out.cost sums every depth (weight_passes = depths run). steps[i].logits / logit_rows /
    /// want_hidden* are ignored. Requires Limits::lm_head_ids (Error(Unsupported) otherwise).
    /// Greedy drafts are identical to the equivalent mtp_forward sequence (same ops, same order).
    /// KV: on success each MTP KV grew by tokens.size() + k[i] - 1 rows (as the unchained sequence
    /// leaves it); on Error every touched MTP KV is truncated back to its length on entry. A poisoned
    /// (NaN) draft is not an error: its argmax entry and every deeper one of that sequence carry index -1
    /// (the device fed id 0 past it, so the deeper drafts continue nothing), as mtp_forward reports a
    /// NaN row; the MTP KV still grew by every depth's row.
    void mtp_draft_chain(std::span<const MtpStep> steps, std::span<const std::size_t> k, StepResult& out) const;

    /// A speculative tick in ONE submit / fence wait (next.md step 4): mtp_draft_chain(mtp, k) and then
    /// forward(verify) recorded into the same command stream, the verify rows embedding the chain's
    /// drafts straight from device memory. chain_of[i] (one per verify step) names the chain step whose
    /// k drafts are rows 1..k of verify[i].tokens (row 0 is the host token x), or is < 0 for a step whose
    /// rows are all host tokens. A linked verify step needs k >= 1 and exactly 1 + k tokens, no
    /// tree_parents and no positions; its host ids at rows 1..k are ignored (any in-vocab id); each chain
    /// step is linked at most once, and only to the same sequence's verify (the chain's x row at MTP
    /// position L = the verify's trunk KV length, Error(Api) otherwise). Results: draft_out as
    /// mtp_draft_chain's and verify_out as forward's, each with its own cost, bitwise those of the two
    /// calls made one after the other with the drafts as host tokens. A poisoned (NaN) draft is reported
    /// as by mtp_draft_chain (index -1 for it and every deeper one of that sequence), and the poisoned
    /// depth's verify row embedded id 0 (LmHeadArgs::ids) and the deeper drafts were drafted
    /// from it, so those verify rows continue nothing and the caller keeps none of them.
    /// On Error nothing changes: every touched MTP KV is truncated back and the trunk KV / GDN state is
    /// committed only after the sync. Requires Limits::lm_head_ids and an MTP block (Error(Unsupported)).
    void mtp_draft_chain_verify(std::span<const MtpStep> mtp, std::span<const std::size_t> k, StepResult& draft_out,
                                std::span<const SeqStep> verify, std::span<const std::ptrdiff_t> chain_of,
                                StepResult& verify_out) const;

    /// Copies KV row `from` to row `to` (both < kv.length()) of every trunk attention layer, K and
    /// V, on the model's backend (synchronous). The tree-verify commit of the alternate branch
    /// (SeqStep::tree_parents). fp32 KV pools only (Error(Unsupported) otherwise); the destination
    /// block must be exclusively owned (rows written by a forward always are). `kv` must be a
    /// trunk sequence KV.
    void kv_move_row(kv_cache::SequenceKv& kv, std::size_t from, std::size_t to) const;

    // ---- cost model inputs (stored bytes) ------------------------------------------------
    [[nodiscard]] std::uint64_t trunk_weight_bytes() const noexcept;  ///< all trunk layers + output_norm, no head/embedding
    [[nodiscard]] std::uint64_t lm_head_bytes() const noexcept;
    [[nodiscard]] std::uint64_t mtp_block_bytes() const noexcept;     ///< 0 without MTP
    /// LM-head bytes one MTP draft reads (0 without MTP): the whole head, the HALO_MTP_DRAFT_VOCAB prefix's share,
    /// or the gathered draft head (mtp_draft_ids). The speculative cost model's per-draft head cost.
    [[nodiscard]] std::uint64_t mtp_head_bytes() const noexcept;
    /// Bytes of the gathered draft head (mtp_draft_ids), a separate table beside the full head; 0 = none.
    [[nodiscard]] std::uint64_t mtp_draft_head_bytes() const noexcept;
    [[nodiscard]] std::uint64_t embedding_row_bytes() const noexcept;

    struct Impl;

private:
    Qwen35(const model::NormalizedModel& model, std::unique_ptr<backend::Backend> owned, const Qwen35Options& options,
           backend::Backend* borrowed = nullptr);

    const model::NormalizedModel* model_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace halo::models
