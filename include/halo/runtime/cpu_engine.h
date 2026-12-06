#pragma once
// CPU reference Engine (WS-G M3): options and observability beyond the engine.h contract.
// create_engine(cfg) == create_cpu_engine(cfg, {}); backend "auto" resolves to vulkan, and is an
// error (never a CPU fallback) when no Vulkan device opens. "cpu" is the test reference only.
//
// Scheduling (ARCHITECTURE "Scheduler", review H-1): one worker thread. Each tick issues
// ONE batched trunk forward over every active sequence — decode rows (with MTP drafts for
// greedy requests) and at most one prefill chunk per prefilling sequence — so one weight
// pass serves every stream. Tokens are handed to each request's own queue; the request's
// generate() thread invokes the callback (engine.h threading guarantee).
//
// Prefix cache (D-013): a finished (or cancelled) sequence keeps its KV blocks as a cache
// entry (refcounted, shared with later sequences by copy-on-write) plus GDN checkpoints
// taken during its prefill (every `checkpoint_spacing` tokens and at prompt end - tail) and
// at retirement (all fed tokens). A new prompt restores the longest checkpoint whose owner
// entry is still cached and whose length is <= min(LCP, prompt - 1), shares the owner's KV
// blocks up to it, and recomputes only the tail. Always-recompute is the fallback. Rows
// restored this way are bit-identical to the owner's; they equal a fresh computation of
// the same tokens within fp32 tolerance (a different chunking), not bitwise.
//
// Memory: the model is planned with memory::plan_memory over the discovered tiers
// (hardware::discover, root "/"); a plan that does not fit is Error(Memory) at creation. The
// tiers are sampled before the backend opens and the weights load, so the engine's own weights
// are never counted as VRAM that something else already uses.
// D-013 puts checkpoints in the GPU pool; with no GPU tier (the CPU reference on the dev
// host) the planner assigns them none, and the CPU backend then budgets the planner's
// requested count on the host instead (logged at creation). The plan includes the prefix
// cache's KV share (shrunk to fit), and the real allocation (KV pools incl. that share and
// the per-sequence slack, the host checkpoint budget) is always checked against the plan's
// tier budgets and max_memory_bytes (memory::require_footprint_fits): Error(Memory) at creation.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "halo/runtime/engine.h"
#include "halo/speculative/speculative.h"

namespace halo::backend { class Backend; }

namespace halo::runtime {

/// One scheduler tick, reported on the worker thread (tests / profiling).
struct TickInfo {
    std::size_t sequences = 0;
    std::size_t prefill_rows = 0;
    std::size_t decode_rows = 0;         ///< fed decode rows (pending token + drafts)
    std::size_t max_draft = 0;           ///< deepest draft chain in the tick
    std::size_t drafted = 0;
    std::size_t accepted = 0;
    /// Additive (WS-G M6): the draft tokens of every decode sequence, in tick order
    /// (drafted == drafts.size()). Lets tests compare what two MTP sources proposed.
    std::vector<std::int32_t> drafts;
    /// Pass counters count forward / mtp_forward *calls* (review N-4). Each call is one
    /// weight pass by construction (every matmul runs once over all rows of the call), so a
    /// count of 1 proves one batched forward, not a measured byte count; the byte figure is
    /// measured_weight_bytes.
    std::uint32_t weight_passes = 0;     ///< trunk + MTP forward calls
    std::uint32_t trunk_passes = 0;      ///< trunk forward calls; must be 1 (one batched forward per tick)
    std::uint64_t predicted_bytes = 0;   ///< CostModel: trunk + head + max_draft * (MTP block + head)
    /// Weight bytes the tick's forwards accounted (models::StepCost): every matrix read,
    /// counted once per call, plus the LM head. Excludes norm/conv vectors, so it sits just
    /// below predicted_bytes.
    std::uint64_t measured_weight_bytes = 0;
    bool mtp_fallback = false;           ///< retried with k = 0 after MTP-KV exhaustion
    /// Additive (next.md step 4 slice 3g): this tick's forwards through the kept recordings under
    /// CpuEngineOptions::replay_decode (its share of EngineStats::replay_*; zeros when off): trunk decode /
    /// verify steps, MTP draft steps and fused draft + verify ticks, each recorded or replayed.
    std::uint32_t replay_recorded = 0;
    std::uint32_t replay_replayed = 0;
    std::uint32_t replay_mtp_recorded = 0;
    std::uint32_t replay_mtp_replayed = 0;
    std::uint32_t replay_chain_recorded = 0;
    std::uint32_t replay_chain_replayed = 0;
};

/// Failure injection for tests (review R-5(a)). Each hook runs on the worker thread and
/// may throw to simulate a failure at that point; null hooks cost nothing.
struct FaultInjection {
    /// Before the tick's batched step (a throw here is a tick-wide failure; Error(Memory)
    /// exercises the evict / MTP-fallback retry loop).
    std::function<void(std::span<const speculative::StepRequest>)> before_step;
    /// In the per-sequence output phase, after the step committed (R-1 isolation).
    std::function<void(std::span<const std::int32_t> prompt)> output;
    /// Inside a best-effort GDN prefix checkpoint (D-013).
    std::function<void()> checkpoint;
    /// Inside retirement's prefix-cache part (R-2: must never escape the worker).
    std::function<void()> retire_cache;
};

struct CpuEngineOptions {
    std::size_t prefill_chunk = 256;     ///< rows per prefill chunk (a multiple of 64 keeps GDN chunks aligned)
    std::size_t kv_block_tokens = 16;
    std::optional<std::size_t> kv_blocks;       ///< trunk KV pool size override (default: planned)
    std::optional<std::size_t> mtp_kv_blocks;   ///< MTP KV pool size override
    /// Test seam: the largest single KV pool buffer in bytes, replacing the backend's own limit
    /// (Limits::max_pool_buffer_bytes; 0 = unlimited). A pool whose contiguous image exceeds it is
    /// split per layer (kv_cache::Placement::PerLayer); one that cannot fit even so is Error(Config)
    /// for an explicit max_context, else the context is halved (>= 1024) with a warning.
    std::optional<std::uint64_t> kv_buffer_cap_bytes;
    speculative::GateMode gate_mode = speculative::GateMode::Auto;
    std::size_t gate_window = 16;
    std::size_t gate_probe_interval = 256;
    std::optional<std::uint64_t> checkpoint_budget_bytes;  ///< default: from the memory plan
    std::size_t checkpoint_spacing = 0;         ///< 0 = the planner's spacing (8192)
    std::size_t checkpoint_tail = 1;            ///< checkpoint at prompt end - tail (D-013 "N - k")
    std::size_t checkpoint_min_spacing = 64;    ///< minimum distance between two prompt checkpoints
    std::size_t prefix_cache_entries = 0;       ///< cached finished sequences; 0 = max_sequences
    std::string hardware_root = "/";
    /// Test seam: treat this id as EOS instead of the tokenizer's.
    std::optional<std::int32_t> eos_token;
    /// Test / external-drafter seam, worker thread: forced drafts for a greedy decode step
    /// given (prompt, generated so far; pending = generated.back()). Empty = the n-gram lookup
    /// when ngram_draft is on, else MTP drafting.
    /// At most mtp_max_draft are used.
    using DraftHook = std::function<std::vector<std::int32_t>(std::span<const std::int32_t>, std::span<const std::int32_t>)>;
    DraftHook draft_hook;
    /// Prompt-lookup drafts ahead of MTP for greedy decodes (speculative::ngram_draft, next.md
    /// step 11): a step whose context suffix recurs drafts the tokens that followed it instead of
    /// running the MTP head. nullopt = the HALO_NGRAM_DRAFT=1 env flag (default off). Needs
    /// mtp_max_draft > 0; a non-empty draft_hook result takes precedence (the step skips the lookup).
    std::optional<bool> ngram_draft;
    /// Tree verification of the top-2 depth-1 drafts (SpecConfig::tree, next.md step 5).
    /// nullopt = the HALO_MTP_TREE env flag (read once, default off). Needs an fp32 KV cache:
    /// with HALO_KV_FP16 / HALO_KV_TYPE=f16|q8 engine creation fails with Error(Config).
    std::optional<bool> mtp_tree;
    /// Every draft depth of a tick in one submit, fused with the verify (SpecConfig::chain, next.md step 4).
    /// nullopt = the HALO_MTP_CHAIN env flag (read once, default off).
    std::optional<bool> mtp_chain;
    /// Keep and replay the plain decode step's recording (next.md step 4 slice 3c; Qwen35Options::replay_form +
    /// replay_decode): a greedy decode or verify tick (one sequence or the same batch of several, slice 3g-i)
    /// rewrites the recording's token / position / ring words and replays it instead of recording the forward
    /// again. Greedy output is bit for bit the same; every member of a batch must have the kept shape (see
    /// Qwen35Options::replay_decode: e.g. a prefilling or sampled member sends the whole tick down the plain path). The kept
    /// recording is dropped whenever a sequence retires. nullopt = the HALO_REPLAY_DECODE=1 env flag (read once,
    /// default off). CPU and Vulkan backends only: on HIP engine creation fails with Error(Config).
    std::optional<bool> replay_decode;
    /// Called on the worker thread after every tick. Must not block or call the engine.
    std::function<void(const TickInfo&)> on_tick;
    FaultInjection faults;  ///< tests only
    /// Test seam (BI-6): overrides GPU backend construction when cfg.backend is
    /// "vulkan"/"hip" (e.g. HIP emulation, a Vulkan context with test options).
    /// Null = the real factories. Ignored for "cpu"; when set, "auto" stays on cpu.
    std::function<std::unique_ptr<backend::Backend>()> backend_factory;
};

/// Throws Error(Unsupported) for an unknown backend name or one whose adapter is not
/// compiled in (BI-6: "vulkan"/"hip" construct a GPU backend when available; HIP device
/// mode constructs but cannot run a forward until WS-BI-2), Error(Model/Io) for model
/// files, Error(Memory) if the memory plan does not fit.
[[nodiscard]] std::unique_ptr<Engine> create_cpu_engine(const EngineConfig& cfg, const CpuEngineOptions& opts = {});

}  // namespace halo::runtime
