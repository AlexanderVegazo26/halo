#pragma once
/// \file
/// HALO backend interface (docs/adr/ADR-001-backend-interface.md, accepted by DECISIONS D-017).
///
/// One typed, per-op, asynchronous-enqueue interface. The single qwen35 forward
/// (models/qwen35) is composed over it, so there is exactly one model definition for every
/// backend (ADR §4). Each op method validates every operand on the host and throws before
/// anything is enqueued; the work then runs in stream order. The host reads results only
/// after Stream::wait() (CPU: the op has already run when the call returns).
///
/// Operands are TensorRefs: a byte range of a Buffer plus an optional row stride (the
/// hip::BufferView / vulkan::BufferView concept, made backend-neutral). fp32 operands need
/// 4-byte-aligned addresses and strides.
///
/// Neutral aliasing rule (ADR §5.2, the intersection of CPU, HIP and Vulkan): an output may
/// not overlap any other operand, with exactly two exceptions — the residual accumulate
/// `h = a + b` with h identical to a (ADD, ADD+RMS_NORM), and PARTIAL_ROPE, which is in place
/// by contract. Every backend enforces this rule even where its kernels could do more, so a
/// forward that passes on the CPU backend never relies on an alias another backend rejects.
///
/// Kernel selection is an argument: every args struct carries a KernelChoice (ADR §5.6);
/// variant ids are explicit, append-only and enumerable through Backend::variants().
///
/// Error mapping (ADR §5.5): shape / alias / range / alignment problems -> Error(Kernel);
/// dtype or limit problems -> Error(Unsupported); unknown variant id -> Error(Config);
/// allocation failure -> Error(Memory).
///
/// WS-BI-1 scope. Status words (StatusRef) are part of the contract, but no backend
/// implements them yet: every args struct's `status` must be empty, and a data error
/// (NaN logit, positive g in chunked GDN, bad block id) raises Error(Kernel) synchronously
/// on the CPU backend, exactly as the halo::cpu function does. Per-sequence status words
/// arrive with the rest of WS-BI-2. The GDN/conv state ring (ADR §5.3) exists: GdnArgs /
/// Conv1dArgs carry an optional StateRing, implemented by the CPU, Vulkan and HIP backends.
///
/// Threading: a Backend and its Streams are driven by one thread (the engine worker). The
/// CPU backend is the exception: its ops are synchronous and share only the ThreadPool, so
/// several threads may run ops on disjoint buffers concurrently.
///
/// Ownership: Buffers come from Backend::allocate / import_host and must not outlive the
/// Backend. Imported host memory must outlive its Buffer.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "halo/core/error.h"
#include "halo/tensor/dtype.h"

namespace halo::cpu {
class ThreadPool;
}

namespace halo::backend {

class Backend;

enum class Kind : std::uint8_t { Cpu, Hip, HipEmulation, Vulkan };
enum class Tier : std::uint8_t { Vram, Gtt, Host };

[[nodiscard]] std::string_view to_string(Kind k) noexcept;

/// Element format of a KV pool image (opt-in; F32 is the default and the only format the CPU
/// and HIP backends implement). One K (or V) row of `kv_dim` elements is stored as:
///   F32: kv_dim floats.
///   F16: kv_dim IEEE half values, two per 32-bit word (kv_dim even).
///   Q8:  kv_dim/32 groups of 9 words = [fp32 scale | 32 x int8, 4 per word], value =
///        scale * q with scale = max|x| / 127 (a group with max|x| < 2^-119 is all zeros;
///        kv_dim a multiple of 32; 1.125 B/element).
/// Only the Vulkan backend implements F16 and Q8 (kv_write quantizes, attention dequantizes).
enum class KvType : std::uint8_t { F32, F16, Q8 };

[[nodiscard]] constexpr std::string_view to_string(KvType t) noexcept {
    return t == KvType::F32 ? "f32" : t == KvType::F16 ? "f16" : "q8";
}

/// Bytes of one K (or V) row of `kv_dim` elements in format `t`. Error(Config) if `kv_dim` is
/// not representable in that format (F16 needs an even kv_dim, Q8 a multiple of 32) or the row
/// size does not fit in 64 bits.
[[nodiscard]] inline std::uint64_t kv_row_bytes(KvType t, std::uint64_t kv_dim) {
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    switch (t) {
        case KvType::F32: break;
        case KvType::F16:
            HALO_CHECK(kv_dim % 2 == 0, ErrorCode::Config, "KV type f16 needs an even kv_dim, got {}", kv_dim);
            HALO_CHECK(kv_dim <= kMax / 2, ErrorCode::Config, "KV row size overflow (f16, kv_dim {})", kv_dim);
            return kv_dim * 2;
        case KvType::Q8:
            HALO_CHECK(kv_dim % 32 == 0, ErrorCode::Config, "KV type q8 needs a kv_dim that is a multiple of 32, got {}",
                       kv_dim);
            HALO_CHECK(kv_dim / 32 <= kMax / 36, ErrorCode::Config, "KV row size overflow (q8, kv_dim {})", kv_dim);
            return kv_dim / 32 * 36;
    }
    HALO_CHECK(kv_dim <= kMax / 4, ErrorCode::Config, "KV row size overflow (f32, kv_dim {})", kv_dim);
    return kv_dim * 4;
}

/// Memory owned (or imported) by one Backend.
class Buffer {
public:
    virtual ~Buffer() = default;
    [[nodiscard]] virtual std::uint64_t bytes() const noexcept = 0;
    [[nodiscard]] virtual Tier tier() const noexcept = 0;
    /// The backend that owns this buffer; ops reject buffers of another backend.
    [[nodiscard]] virtual const Backend* backend() const noexcept = 0;
    /// False for a read-only import (e.g. the mmapped GGUF bytes); ops reject it as an output.
    [[nodiscard]] virtual bool writable() const noexcept = 0;
    /// Host address of byte 0, or null if the buffer is not host-addressable (ADR A-4: a
    /// design must never require host mapping of a GPU buffer).
    [[nodiscard]] virtual const std::byte* host_data() const noexcept = 0;
    /// As host_data(), but null unless the buffer is also writable.
    [[nodiscard]] virtual std::byte* host_ptr() const noexcept = 0;

protected:
    Buffer() = default;
    Buffer(const Buffer&) = default;
    Buffer& operator=(const Buffer&) = default;
};

/// An operand: bytes [offset, offset + bytes) of `buffer` (bytes 0 = to the end of the
/// buffer); row_stride = bytes between consecutive rows of a 2-D operand (0 = dense).
struct TensorRef {
    const Buffer* buffer = nullptr;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
    std::uint64_t row_stride = 0;

    [[nodiscard]] bool empty() const noexcept { return buffer == nullptr; }
    /// Whole buffer, dense.
    [[nodiscard]] static TensorRef of(const Buffer& b) noexcept { return {&b, 0, 0, 0}; }
    /// Bytes the view covers: `bytes`, or (bytes == 0) the rest of the buffer from `offset` (0 past its end).
    [[nodiscard]] std::uint64_t view_bytes() const noexcept {
        if (bytes != 0 || buffer == nullptr) return bytes;
        return buffer->bytes() > offset ? buffer->bytes() - offset : 0;
    }
    /// The same buffer from `offset` + `delta` bytes on; a bounded view (bytes != 0) shrinks
    /// by delta. Error(Kernel) if delta reaches past a bounded view's end (the result would
    /// otherwise become bytes == 0, i.e. unbounded), or on offset overflow.
    [[nodiscard]] TensorRef shifted(std::uint64_t delta) const {
        HALO_CHECK(bytes == 0 || delta < bytes, ErrorCode::Kernel, "TensorRef::shifted: {} bytes past a {}-byte view", delta,
                   bytes);
        HALO_CHECK(offset <= std::numeric_limits<std::uint64_t>::max() - delta, ErrorCode::Kernel,
                   "TensorRef::shifted: offset overflow");
        return {buffer, offset + delta, bytes == 0 ? 0 : bytes - delta, row_stride};
    }
    [[nodiscard]] TensorRef with_stride(std::uint64_t stride_bytes) const noexcept {
        return {buffer, offset, bytes, stride_bytes};
    }
};

/// Status bits a device op sets when it detects a data error (the HIP backend's values).
inline constexpr std::uint32_t kStatusPositiveG = 1u;
inline constexpr std::uint32_t kStatusNaN = 2u;
inline constexpr std::uint32_t kStatusBadBlock = 4u;
inline constexpr std::uint32_t kStatusBadIndex = 8u;
inline constexpr std::uint32_t kBatchWide = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::uint32_t kNoStatus = std::numeric_limits<std::uint32_t>::max();

/// One word of the step's status array and the sequence that owns it (ADR §5.5).
/// WS-BI-1: must be empty (word == kNoStatus) on every backend.
struct StatusRef {
    std::uint32_t word = kNoStatus;
    std::uint32_t owner = kBatchWide;
    [[nodiscard]] bool empty() const noexcept { return word == kNoStatus; }
};

/// Which registered variant runs the op; 0 = the backend's default (ADR §5.6).
struct KernelChoice {
    std::uint32_t variant_id = 0;
};

/// Gemv variant id 1 (Vulkan only): the W operand is in the planar layout produced by
/// tensor::gemv_repack (halo/tensor/repack.h; Q5_K, Q6_K, IQ4_XS), rows `row_stride` bytes
/// apart (a multiple of 16). Opt-in (HALO_REPACK=1 in the qwen35 loader, which only repacks
/// when the backend Kind is Vulkan). Not implemented by the CPU and HIP backends (ids are
/// per backend; do not send it there), and the Vulkan lm_head never accepts it.
inline constexpr std::uint32_t kGemvRepacked = 1;

/// TRD §9 operators of the interface. Values are stable (append only).
enum class OpId : std::uint16_t {
    GetRows = 0,
    RmsNorm = 1,
    AddRmsNorm = 2,
    Gemv = 3,
    GdnGates = 4,
    Conv1dSilu = 5,
    GatedDeltaRule = 6,
    GatedRmsNorm = 7,
    PartialRope = 8,
    KvWrite = 9,
    Attention = 10,
    Swiglu = 11,
    MulSigmoid = 12,
    Add = 13,
    LmHead = 14,
    Argmax = 15,
    TopK = 16,
    Copy = 17,
};
inline constexpr std::size_t kOpCount = 18;

[[nodiscard]] std::string_view op_name(OpId op) noexcept;

/// One registered kernel variant. `id` is explicit and append-only, never an index.
struct VariantInfo {
    std::uint32_t id = 0;
    std::string_view name;
    OpId op = OpId::GetRows;
    std::string_view form;  ///< e.g. "recurrent" / "chunked" for GATED_DELTANET; else empty
};

/// Operand limits of a backend; Qwen35 checks them at construction (Error(Unsupported)).
struct Limits {
    std::uint32_t max_gdn_dk = 0;
    std::uint32_t max_gdn_chunk = 0;
    std::uint32_t max_head_dim = 0;
    std::uint32_t max_conv_k = 0;
    std::uint32_t max_top_k = 0;
    std::uint32_t max_rope_dims = 0;
    bool gdn_chunked = false;  ///< the chunked GATED_DELTANET form exists
    /// Largest single host import the backend accepts (one Buffer::create per imported
    /// span); 0 = unlimited. (The engine no longer clamps the context to it: the KV pool is sized
    /// by max_pool_buffer_bytes below and split per layer.)
    std::uint64_t max_import_bytes = 0;
    /// Largest single buffer the attention / kv-write ops can bind as the KV pool (Vulkan:
    /// min(maxMemoryAllocationSize, maxStorageBufferRange)); 0 = unlimited. The engine splits
    /// a KV pool over per-layer buffers (kv_cache::Placement::PerLayer) to stay under it.
    std::uint64_t max_pool_buffer_bytes = 0;
    /// LmHeadArgs::ids is implemented (dense int32 winning ids written in stream order; CPU, Vulkan).
    bool lm_head_ids = false;
    /// Largest `cols` of a gemv with GemvArgs::norm_w (the fused input norm, HALO_FUSE_NORM) whose result is
    /// bit for bit rms_norm then the backend's own unfused gemv; 0 = no such gemv. Vulkan: unbounded
    /// (UINT32_MAX; bitwise-checked up to 20480 cols, VkHead.GemvFusedNorm*), but only with the tree
    /// reduction at reduce_workgroup 256 (the _normed shaders have no subgroupAdd form). Models fuse only
    /// within it: a fused decode must stay bitwise a verify forward over the same rows (fused at n_vec > 1, or
    /// with the separate norm where it holds prompt rows), or MTP could change greedy output.
    std::uint32_t max_fused_norm_cols = 0;
    /// GemvArgs::gates (the GDN gates epilogue) is implemented for F32 and Q8_0 weights (Vulkan). Models then
    /// run their fused beta|alpha gemv with it instead of gemv + gdn_gates (one dispatch less per GDN layer).
    bool gemv_gdn_gates = false;
    /// Largest W (bytes) of a gemv with GemvArgs::swiglu (the SwiGLU epilogue, every gemv weight type on Vulkan's
    /// tree reduction); 0 = no epilogue (CPU, HIP, Vulkan with HALO_SUBGROUP_REDUCE). The epilogue cannot run W as
    /// row slabs, so a larger W must keep gemv + swiglu. Models run each fused gate|up gemv within it with the
    /// epilogue instead of gemv + swiglu (no [R, 2 n_ff] intermediate, one dispatch less per layer).
    std::uint64_t max_gemv_swiglu_bytes = 0;
    /// Largest indexed cos/sin table a PARTIAL_ROPE with RopeArgs::replay_positions may need, in bytes
    /// (replay_positions * rot_dims * 4; Vulkan: 64 MiB, past it the call is Error(Unsupported)); 0 = unlimited.
    /// Models recording a replayable forward keep the plain RoPE form past it.
    std::uint64_t max_rope_replay_table_bytes = 0;
};

// ---------------------------------------------------------------------------------------
// Args structs. Sizes in elements unless named *_bytes. Composition notes name the CPU
// reference (a fixed sequence of halo::cpu / halo::tensor calls, ADR §5.4).
// ---------------------------------------------------------------------------------------

/// GET_ROWS (= tensor::dequantize_row per id): out[i] = dequant(table row ids[i]).
///  - table: n_rows rows of row_bytes(type, cols) (row_stride 0 = that size); ids: n_ids int32;
///  - out: n_ids rows of [cols] fp32. An id outside [0, n_rows) is a data error.
struct GetRowsArgs {
    DType type = DType::F32;
    TensorRef table{}, ids{}, out{};
    std::uint32_t n_rows = 0, cols = 0, n_ids = 0;
    KernelChoice kernel{};
    StatusRef status{};
};

/// RMS_NORM (cpu::rms_norm): rows x cols; w: [cols]. out must not overlap x.
/// Per-head norms use rows = T * heads, cols = head_dim, and x.row_stride = the head stride.
struct RmsNormArgs {
    TensorRef x{}, w{}, out{};
    std::uint32_t rows = 0, cols = 0;
    float eps = 1e-6f;
    KernelChoice kernel{};
};

/// ADD + RMS_NORM (= cpu::add(a, b -> h); cpu::rms_norm(h -> out)). h may be identical to a
/// (the residual accumulate); out must not overlap a, b or h.
struct AddRmsNormArgs {
    TensorRef a{}, b{}, h{}, w{}, out{};
    std::uint32_t rows = 0, cols = 0;
    float eps = 1e-6f;
    KernelChoice kernel{};
};

/// MATMUL / QUANT_GEMV (cpu::matmul over a WeightMatrix): y[t][n] = sum_i x[t][i] W[n][i].
///  - w: `rows` rows of row_bytes(wtype, cols) bytes (row_stride 0 = that size). F32 rows are
///    read in place; other types are dequantized with tensor::dequantize_row.
///  - x: n_vec rows of [cols]; y: n_vec rows of [rows]; y must not overlap x or w.
struct GemvArgs {
    DType wtype = DType::F32;
    TensorRef w{}, x{}, y{};
    std::uint32_t rows = 0, cols = 0, n_vec = 1;
    KernelChoice kernel{};
    /// Fused input norm (Vulkan only, HALO_FUSE_NORM): when non-empty the gemv computes
    /// y = W (rms_norm(x) * norm_w) with eps = norm_eps per vector, and `x` holds the RAW rows (any
    /// n_vec: never the coopmat GEMM). Requires a non-repacked F32/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS weight and not the LM head; the CPU and
    /// HIP backends and every other case throw (never silently ignore it). norm_w: [cols] fp32.
    /// The numerics differ from the separate rms_norm + gemv only in the reduction order's
    /// dependence on the reduce workgroup (see shaders common/matvec_normed.glsl).
    TensorRef norm_w{};
    float norm_eps = 1e-6f;
    /// The caller accepts the cooperative-matrix GEMM's fp16 numerics for these rows (Vulkan with
    /// HALO_COOPMAT only; other backends ignore it). Off (the default), every row is bitwise its own
    /// n_vec == 1 gemv whatever the batch, which decode and MTP verify rows rely on. qwen35 sets it
    /// only in a forward whose every step is a prefill (SeqStep::prefill).
    bool allow_gemm = false;
    /// GDN gates epilogue (Vulkan only, Limits::gemv_gdn_gates; next.md step 6): with n_v != 0 the gemv over
    /// a model's fused beta|alpha rows (rows == 2 * n_v: beta rows first) stores GdnGateArgs' outputs instead of
    /// y: row r < n_v gets sigmoid(y), row n_v + j gets a[j] * softplus(y + dt_bias[j]), bit for bit gemv then
    /// gdn_gates on the two row halves. F32 / Q8_0 weights only, no norm_w; the CPU and HIP backends and every
    /// other case throw (never silently store plain y). dt_bias, a: [n_v] fp32.
    struct Gates {
        TensorRef dt_bias{}, a{};
        std::uint32_t n_v = 0;
    } gates{};
    /// SwiGLU epilogue (Vulkan only, Limits::gemv_swiglu; next.md step 6): the gemv over a model's fused gate|up
    /// rows (rows == 2 n_ff: gate rows first) stores y = silu(gate) * up, n_vec rows of [rows / 2], instead of
    /// the [n_vec, rows] gemv output: bit for bit gemv then swiglu on the two row halves. Not with gates or
    /// norm_w, never the coopmat GEMM; the CPU and HIP backends throw (never silently store plain y).
    bool swiglu = false;
};

/// GDN gates (= the qwen35 sequence: beta_out = cpu::sigmoid(beta); t = alpha + dt_bias;
/// t = cpu::softplus(t); g_out = a * t). alpha, beta, g_out, beta_out: n_tokens rows of
/// [n_heads]; dt_bias, a: [n_heads]. Outputs must not overlap any operand or each other.
struct GdnGateArgs {
    TensorRef alpha{}, beta{}, dt_bias{}, a{}, g_out{}, beta_out{};
    std::uint32_t n_tokens = 0, n_heads = 0;
    KernelChoice kernel{};
};

/// State ring addressing (ADR-001 §5.3): with this set, the op's state operand names the
/// sequence's whole per-layer slab of `p` dense physical states. The op reads slab[live]
/// (never written), always writes the final state (logical slot 0) to slab[(live+1) mod p]
/// and rollback slot s to slab[(live+1+s) mod p] for s < min(T, n_slots). Requires
/// p >= 2, live < p and n_slots <= p - 1.
/// Replay form (next.md step 4): live_word names one int32 word holding the live slot, read when
/// the op runs instead of `live` (which must then be 0), so a replayed recording reads and writes
/// the slab slots the caller stored there since (a step import rewritten with
/// refresh_step_input). The word must hold a slot in [0, p) when the op is recorded (else
/// Error(Kernel), checked on the host: the CPU backend then runs at that slot; Vulkan checks the
/// word on the host when the op is recorded, so it must be a read-only host import, then reads it
/// on the device when the op runs: a replay at a slot >= p writes no state, slot or out element
/// and fails at that stream's wait() through the op's status word). The host check reads the
/// caller's bytes: rewrite the word only together with refresh_step_input, or the device runs at
/// the old slot. The word must not overlap the slab or out. Only the recurrent GATED_DELTANET and
/// a CONV1D_SHORT with kernel_size >= 2 (a kernel-1 conv has no state) have this form: the chunked
/// GDN refuses it (Error(Unsupported)), the kernel-1 conv too (Error(Kernel)). HIP:
/// Error(Unsupported).
struct StateRing {
    std::uint32_t p = 0;
    std::uint32_t live = 0;
    TensorRef live_word{};  ///< replay form: one int32 live slot (see above); empty = `live`
};

/// CONV1D_SHORT (cpu::causal_conv1d_silu). x, out: n_tokens rows of [channels]; weight:
/// channels rows of [kernel_size]; conv_state: kernel_size-1 rows of [channels], in/out;
/// state_slots: n_slots dense states (D-012). out must not overlap x.
/// With `ring` set (ADR-001 §5.3), conv_state instead names the whole slab of ring.p dense
/// conv states and state_slots must be empty — the ring overload of the cpu reference.
struct Conv1dArgs {
    TensorRef x{}, weight{}, conv_state{}, out{}, state_slots{};
    std::uint32_t n_tokens = 0, channels = 0, kernel_size = 4, n_slots = 0;
    std::optional<StateRing> ring{};
    KernelChoice kernel{};
};

enum class GdnForm : std::uint8_t { Recurrent, Chunked };
enum class GdnHeadMapping : std::uint8_t { Tiled, Grouped };

/// GATED_DELTANET (cpu::gated_delta_rule_recurrent / _chunked). D-016: q, k are raw; the
/// forward always sets qk_l2norm and q_scale explicitly. state: [n_v, d_k, d_v] in/out;
/// state_slots: n_slots states (D-012); out must not overlap anything.
/// With `ring` set (ADR-001 §5.3), state instead names the whole slab of ring.p dense
/// states and state_slots must be empty (the ring overloads of the cpu reference).
struct GdnArgs {
    GdnForm form = GdnForm::Recurrent;
    TensorRef q{}, k{}, v{}, g{}, beta{}, state{}, state_slots{}, out{};
    std::uint32_t n_k = 0, n_v = 0, d_k = 0, d_v = 0, n_tokens = 0, n_slots = 0;
    GdnHeadMapping mapping = GdnHeadMapping::Tiled;
    bool qk_l2norm = true;
    std::optional<float> q_scale{};  ///< nullopt = 1/sqrt(d_k) (D-016 amendment)
    std::uint32_t chunk_size = 64;   ///< Chunked only
    std::optional<StateRing> ring{};
    KernelChoice kernel{};
    StatusRef status{};
};

/// GATED_NORM (cpu::gated_rms_norm): rows x cols, w: [cols]. out must not overlap x or z.
struct GatedNormArgs {
    TensorRef x{}, z{}, w{}, out{};
    std::uint32_t rows = 0, cols = 0;
    float eps = 1e-6f;
    KernelChoice kernel{};
};

/// PARTIAL_ROPE (cpu::partial_rope_neox), in place on x: n_tokens rows of n_heads heads,
/// head h starting at element h * head_stride of the row (0 = head_dim, dense). positions:
/// n_tokens int32. A strided call is decomposed per head into dense single-head calls.
/// replay_positions (next.md step 4): 0 = the recording runs at these positions only. Otherwise it
/// may be replayed with the positions buffer rewritten to any values in [0, replay_positions), so
/// this call's positions must lie there too (else Error(Kernel), on the backends that read them on
/// the host: CPU, Vulkan) and a backend that bakes position-dependent data into the recording covers
/// every one of them up front: Vulkan sizes its indexed cos/sin table to at least replay_positions
/// rows (Error(Unsupported) past its 64 MiB cap) instead of to this call's largest position. HIP
/// reads the positions on the device and neither checks nor needs the range.
struct RopeArgs {
    TensorRef x{}, positions{};
    std::uint32_t n_tokens = 0, n_heads = 0, head_dim = 0, rot_dims = 0;
    float theta = 10000.0f;
    std::uint32_t head_stride = 0;
    KernelChoice kernel{};
    std::uint32_t replay_positions = 0;
};

/// KV write: n_tokens K and V rows at history rows start .. start + n_tokens - 1 of `layer`
/// through the block table, into a kv_cache::KvPool storage image (block[layer][K|V][token]
/// [kv_dim] fp32 unless kv_type says otherwise, n_pool_blocks blocks). Rows must lie in blocks
/// the caller reserved. k and v are always fp32; kv_type is the pool's format (KvType).
/// Replay form (next.md step 4): start_row names one int32 word holding the start row, read when
/// the op runs instead of `start` (which must then be 0), so a replayed recording writes at
/// whatever row the caller stored there since (a step import rewritten with refresh_step_input).
/// replay_rows (> 0, set together with start_row) bounds it: the block table must cover
/// replay_rows rows, and the word must hold a start in [0, replay_rows - n_tokens] (else
/// Error(Kernel), checked on the host when the op is recorded: the CPU backend then writes there;
/// Vulkan checks the word on the host when the op is recorded, so it must be a read-only host
/// import, then reads it on the device when the op runs: a replay at a start past the range leaves
/// the rows past it unwritten and fails at that stream's wait() through the op's status word).
/// The host check reads the caller's bytes: rewrite the word only together with refresh_step_input,
/// or the device runs at the old row. As for the push form, only the table entries of the rows
/// written must name pool blocks; the rest of the replay_rows rows need only exist in the table.
/// HIP: Error(Unsupported).
struct KvWriteArgs {
    TensorRef kv_pool{}, block_table{}, k{}, v{};
    std::uint32_t n_pool_blocks = 0, n_layers = 1, layer = 0, block_tokens = 16, kv_dim = 0;
    std::uint32_t n_block_table = 0;  ///< entries in block_table
    std::uint32_t start = 0, n_tokens = 1;
    KernelChoice kernel{};
    StatusRef status{};
    KvType kv_type = KvType::F32;
    TensorRef start_row{};          ///< replay form: one int32 start row (see above); empty = `start`
    std::uint32_t replay_rows = 0;  ///< replay form: rows the block table covers (> 0 with start_row)
};

/// ATTENTION (cpu::attention_gqa) over the same pool image and block table. q: n_tokens
/// rows of n_head heads, head h at element h * q_head_stride (0 = head_dim). Query t attends
/// history rows 0 ..= q_offset + t. out: n_tokens rows of [n_head * head_dim], distinct.
/// Replay form (next.md step 4): q_offset_word names one int32 word holding the history length,
/// read when the op runs instead of `q_offset` (which must then be 0), so a replayed recording
/// attends however many rows the caller stored there since (a step import rewritten with
/// refresh_step_input). replay_rows (> 0, set together with q_offset_word) bounds it: the block
/// table must cover replay_rows rows, and the word must hold a length in
/// [0, replay_rows - n_tokens] (else Error(Kernel), checked on the host when the op is recorded:
/// the CPU backend then attends that many history rows; Vulkan checks the word on the host when
/// the op is recorded, so it must be a read-only host import, then reads it on the device when the
/// op runs: a replay at a length past the range reads no key, leaves out unwritten and fails at
/// that stream's wait() through the op's status word). The host check reads the caller's bytes:
/// rewrite the word only together with refresh_step_input, or the device runs at the old length.
/// Only the table entries of the rows attended must name pool blocks; the rest of the replay_rows
/// rows need only exist in the table. The word must not overlap out. Not for tree attention
/// (Error(Unsupported)). HIP: Error(Unsupported).
struct AttentionArgs {
    TensorRef q{}, kv_pool{}, block_table{}, out{};
    std::uint32_t q_head_stride = 0;
    std::uint32_t n_pool_blocks = 0, n_layers = 1, layer = 0, block_tokens = 16;
    std::uint32_t n_block_table = 0;
    std::uint32_t n_head = 0, n_kv_head = 0, head_dim = 0, n_tokens = 1, q_offset = 0;
    float scale = 1.0f;
    KernelChoice kernel{};
    StatusRef status{};
    KvType kv_type = KvType::F32;  ///< format of the pool image (see KvType)
    /// Tree attention (opt-in, HALO_MTP_TREE): n_tokens int32 parents, cpu::check_tree_parents
    /// semantics (row 0 = root with parent -1, 0 <= parent[i] < i, at most cpu::kMaxTreeRows rows).
    /// Query t then attends history rows [0, q_offset) followed by the rows of its root path
    /// (cpu::attention_gqa_tree). Empty (default) = the ordinary causal attention, unchanged.
    /// CPU and Vulkan backends with an fp32 KV pool only; others throw Error(Unsupported).
    TensorRef tree_parent{};
    TensorRef q_offset_word{};      ///< replay form: one int32 history length (see above); empty = `q_offset`
    std::uint32_t replay_rows = 0;  ///< replay form: rows the block table covers (> 0 with q_offset_word)
};

/// SWIGLU out = silu(a) * b; MUL_SIGMOID out = a * sigmoid(b); ADD out = a + b.
/// rows x cols. out must not overlap a or b, except ADD's out identical to a.
struct EltwiseArgs {
    TensorRef a{}, b{}, out{};
    std::uint32_t rows = 0, cols = 0;
    KernelChoice kernel{};
};

/// ARGMAX result words of one vector: {index u32, value (f32 bits), nan (0/1)} (HIP layout).
inline constexpr std::uint32_t kArgmaxResultBytes = 12;

/// LM head: gemv over the vocabulary + fused argmax (= Impl::head: cpu::matmul in slabs of
/// 8192 rows, argmax over exactly those values, ties to the lowest index; a NaN logit is a
/// data error). gemv.y (optional): the full logits, n_vec rows of [rows].
/// result: n_vec * kArgmaxResultBytes.
struct LmHeadArgs {
    GemvArgs gemv{};
    TensorRef result{};
    /// M2: rows at/after this index are excluded from the argmax (GGUF LM-head padding past
    /// the tokenizer's real vocabulary). 0 = no clamp (argmax over all gemv.rows), the
    /// pre-M2 behavior; gemv.y (the full logits row, when requested) is unaffected either
    /// way -- the caller still gets every row's raw value, only the *argmax* is clamped.
    std::uint32_t valid_rows = 0;
    KernelChoice kernel{};
    StatusRef status{};
    /// Optional (Limits::lm_head_ids; Error(Unsupported) elsewhere): n_vec dense int32 winning token ids
    /// (the index word of each result triple), written in stream order after the argmax so a following
    /// op (GET_ROWS ids) can consume them from device memory with no host round trip. A poisoned vector
    /// (NaN logit / no result) writes id 0 -- always a valid row -- while its result triple still carries
    /// the poison for the host to reject. Empty = not written.
    TensorRef ids{};
    /// Optional, with `ids` (Limits::lm_head_ids): vector t's id is ALSO written to int32 element
    /// ids_slots[t] of ids_scatter, in the same op (no extra dispatch). ids_slots: n_vec uint32, read
    /// when the op runs (e.g. a host import). A draft chain uses it to keep every sequence's ids of all
    /// depths side by side for the verify. Both set or both empty. A slot past ids_scatter's end is a
    /// caller bug: the CPU backend throws Error(Api) when the op runs, Vulkan drops that write.
    TensorRef ids_slots{};
    TensorRef ids_scatter{};
    /// Optional, with `ids` (Limits::lm_head_ids): gemv.rows uint32 token ids, one per head row (next.md
    /// step 2, a draft head gathered from chosen rows of the full head). `ids` and `ids_scatter` then carry
    /// id_map[row] instead of the winning row; the result triple keeps the row (the host maps it). A poisoned
    /// vector still writes id 0. Read when the op runs. Caller precondition: every entry is a valid row of
    /// whatever consumes the ids (e.g. below the embedding's row count); the backends do not check them.
    TensorRef id_map{};
};

/// ARGMAX (cpu::argmax per vector): logits n_vec rows of [n]; result as LmHeadArgs.
struct ArgmaxArgs {
    TensorRef logits{}, result{};
    std::uint32_t n = 0, n_vec = 1;
    KernelChoice kernel{};
    StatusRef status{};
};

/// TOP_K (cpu::top_k per vector): ids int32 / values f32, n_vec rows of [k] (dense).
struct TopKArgs {
    TensorRef logits{}, ids{}, values{};
    std::uint32_t n = 0, k = 0, n_vec = 1;
    KernelChoice kernel{};
    StatusRef status{};
};

/// COPY: `bytes` bytes from src to dst (dense). Must not overlap.
struct CopyArgs {
    TensorRef src{}, dst{};
    std::uint64_t bytes = 0;
    KernelChoice kernel{};
};

/// A type-erased op call (tests, the tuner, future per-op mixing). EltwiseArgs serves three
/// ops, so the OpId selects which.
struct OpInvocation {
    OpId op = OpId::Copy;
    std::variant<GetRowsArgs, RmsNormArgs, AddRmsNormArgs, GemvArgs, GdnGateArgs, Conv1dArgs, GdnArgs, GatedNormArgs,
                 RopeArgs, KvWriteArgs, AttentionArgs, EltwiseArgs, LmHeadArgs, ArgmaxArgs, TopKArgs, CopyArgs>
        args;
};

/// Ordered work queue; one per engine worker; a single-threaded object.
class Stream {
public:
    virtual ~Stream() = default;
    virtual void submit() = 0;          ///< CPU: no-op
    virtual void wait() = 0;            ///< throws the translated device error
    virtual void abort() noexcept = 0;  ///< drain / discard (CPU: nothing)

    /// Replay (next.md step 4): true when replay() can run the last recording again. Vulkan: the
    /// last recording completed through wait() without a device data error, fit in one command
    /// buffer with no timestamps (vulkan::Stream::replayable()), and zero-filled no fresh
    /// allocate()d buffer (a replay would zero it again, so the recording after a buffer's first
    /// use is the replayable one). Recording anything new, abort() or a failed wait() clears it, and
    /// it is false from replay() until that run's wait().
    /// Host backends run ops eagerly and never replay.
    [[nodiscard]] virtual bool replayable() const noexcept { return false; }
    /// Submits the last recording again, unchanged: the same ops with the same arguments over the
    /// buffers' current device contents. Inputs change only through device-side writes ordered
    /// before the replay (e.g. upload() on another stream, waited for); host data an op read or
    /// copied at record time (imports' host bytes, RoPE positions, staged uploads) is not read
    /// again. The next wait() checks its device status words again, copies its downloads into the
    /// same host memory again and writes its writes to writable imports back, as for the first run.
    /// The caller keeps every operand buffer (and that host memory) alive while replayable(); the
    /// backend's own staging and tables stay alive until a new recording's wait(), abort() or the
    /// stream's end. Throws Error(Unsupported) on host backends and Error(Kernel) when replayable()
    /// is false, something was recorded since, or a replay is still waiting for its wait().
    virtual void replay() { throw_error(ErrorCode::Unsupported, "Stream::replay: this backend does not replay"); }

protected:
    Stream() = default;
    Stream(const Stream&) = default;
    Stream& operator=(const Stream&) = default;
};

class Backend {
public:
    virtual ~Backend() = default;
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    [[nodiscard]] virtual Kind kind() const noexcept = 0;
    [[nodiscard]] virtual std::string describe() const = 0;
    [[nodiscard]] virtual Limits limits() const noexcept = 0;
    /// True once the device behind this backend is hung or lost (a submission did not complete
    /// in its wait budget): every later stream fails, and only a restart helps. Sticky,
    /// lock-free, callable from any thread. Host backends never report it.
    [[nodiscard]] virtual bool lost() const noexcept { return false; }

    // ---- memory ----------------------------------------------------------------------
    /// Zero-filled on the CPU backend. Error(Memory) on failure.
    [[nodiscard]] virtual std::unique_ptr<Buffer> allocate(std::uint64_t bytes, Tier tier) = 0;
    /// Wraps caller-owned host memory (CPU: zero-copy). The memory must outlive the Buffer.
    [[nodiscard]] virtual std::unique_ptr<Buffer> import_host(std::span<std::byte> bytes) = 0;
    /// Write-only variant for device-written snapshots (the GDN/conv rollback slots, D-012):
    /// the device never reads the memory, so a backend may skip the upload entirely, and only
    /// the first `writeback_bytes` (the slots the op actually writes) are mirrored back to the
    /// caller at Stream::wait(); the rest of the caller's memory is left untouched. The default
    /// is a plain writable import (the CPU backend is zero-copy either way).
    [[nodiscard]] virtual std::unique_ptr<Buffer> import_host_writeonly(std::span<std::byte> bytes,
                                                                        std::uint64_t writeback_bytes) {
        (void)writeback_bytes;
        return import_host(bytes);
    }
    /// Read-only import (the mmapped GGUF weights): writable() is false.
    [[nodiscard]] virtual std::unique_ptr<Buffer> import_host_readonly(std::span<const std::byte> bytes) = 0;
    /// Read-only import of a small per-step input that lives for one forward (token ids,
    /// positions, KV block tables, tree parents): the same contract as import_host_readonly (the
    /// bytes stay unchanged while the Buffer lives, ops may also read them on the host), but a
    /// device backend may place it where the device reads it in place, so the import needs no
    /// transfer (Vulkan: host-visible memory and a memcpy instead of a staged copy behind the
    /// context's transfer fence). Not for weights. The default is import_host_readonly.
    [[nodiscard]] virtual std::unique_ptr<Buffer> import_step_readonly(std::span<const std::byte> bytes) {
        return import_host_readonly(bytes);
    }
    /// Makes an import_step_readonly buffer read the caller's bytes again after the caller
    /// rewrote them in place (same memory, same size): the per-step inputs of a replayed
    /// recording (Stream::replay(), next.md step 4), e.g. the next decode step's ids and
    /// positions. Only between recordings: Error(Kernel) while any stream of this backend has
    /// recorded an op that reads `b` and not yet completed it through wait() or abort() (ops may
    /// also have read the bytes on the host at record time, e.g. RoPE's positions, and the device
    /// may be reading the old copy; an op whose validation then failed counts too), and while a
    /// stream keeps a replayable recording that baked `b`'s bytes in on the host (Vulkan
    /// PARTIAL_ROPE positions without RopeArgs::replay_positions). Error(Api) if `b` is not a
    /// read-only step import of this backend; Error(Backend) once the device is lost. Ops recorded
    /// afterwards, and replays, read the new bytes. The CPU backend is zero-copy and accepts any
    /// read-only import of its own (a check only). The default is Error(Unsupported).
    virtual void refresh_step_input(const Buffer& b) {
        (void)b;
        throw_error(ErrorCode::Unsupported, "Backend::refresh_step_input: this backend cannot refresh a step input");
    }
    [[nodiscard]] virtual std::unique_ptr<Stream> create_stream() = 0;
    /// Ordered in the stream; `src` must stay valid until wait() returns.
    virtual void upload(Stream& s, TensorRef dst, std::span<const std::byte> src) = 0;
    /// `dst` is valid after wait() returns (CPU: immediately).
    virtual void download(Stream& s, TensorRef src, std::span<std::byte> dst) = 0;

    // ---- registry --------------------------------------------------------------------
    /// Registered variants of `op` (optionally of one form). Never empty for an implemented op.
    [[nodiscard]] virtual std::span<const VariantInfo> variants(OpId op, std::string_view form = {}) const = 0;

    // ---- ops: validate on the host (throw before enqueuing), then enqueue --------------
    virtual void get_rows(Stream&, const GetRowsArgs&) = 0;
    virtual void rms_norm(Stream&, const RmsNormArgs&) = 0;
    virtual void add_rms_norm(Stream&, const AddRmsNormArgs&) = 0;
    virtual void gemv(Stream&, const GemvArgs&) = 0;
    virtual void gdn_gates(Stream&, const GdnGateArgs&) = 0;
    virtual void conv1d_silu(Stream&, const Conv1dArgs&) = 0;
    virtual void gated_delta_rule(Stream&, const GdnArgs&) = 0;
    virtual void gated_rms_norm(Stream&, const GatedNormArgs&) = 0;
    virtual void partial_rope(Stream&, const RopeArgs&) = 0;
    virtual void kv_write(Stream&, const KvWriteArgs&) = 0;
    virtual void attention(Stream&, const AttentionArgs&) = 0;
    virtual void swiglu(Stream&, const EltwiseArgs&) = 0;
    virtual void mul_sigmoid(Stream&, const EltwiseArgs&) = 0;
    virtual void add(Stream&, const EltwiseArgs&) = 0;
    virtual void lm_head(Stream&, const LmHeadArgs&) = 0;
    virtual void argmax(Stream&, const ArgmaxArgs&) = 0;
    virtual void top_k(Stream&, const TopKArgs&) = 0;
    virtual void copy(Stream&, const CopyArgs&) = 0;

    /// Dispatches to the typed method. Error(Api) if `inv.args` does not hold the args type
    /// of `inv.op`.
    void run_op(Stream& s, const OpInvocation& inv);

protected:
    Backend() = default;
};

/// The CPU reference backend over halo::cpu (WS-BI-1). `pool` may be null
/// (single-threaded) and must outlive the backend. One "reference" variant (id 0) per op.
[[nodiscard]] std::unique_ptr<Backend> make_cpu_backend(cpu::ThreadPool* pool);

/// Decodes argmax result words (n_vec * 3 u32). Error(Kernel) naming the vector if its NaN
/// word is set (D-016).
struct ArgmaxResult {
    std::int32_t index = -1;
    float value = 0.0f;
};
[[nodiscard]] std::vector<ArgmaxResult> decode_argmax(std::span<const std::byte> words);

}  // namespace halo::backend
