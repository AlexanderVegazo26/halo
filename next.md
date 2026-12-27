# HALO decode-speed plan: 16.8 → ~25+ tok/s

> **Retargeted 2026-12-21 (D-018):** the main performance target is now Qwen4-35B-A3B. Everything below is the
> Qwen3.8-27B plan and its measurements. Qwen4 numbers to beat: 63.8 tok/s plain, 102.9 with MTP, 109.5 with
> any speculation, 14.54 s to first token at 32K (published, not yet re-measured; conditions in D-018).

## Context
HALO is at **16.8 tok/s** (MTP k=2) and **11.0 tok/s** plain, measured today on the EVO-X2. The model is Qwen3.8-27B UD-Q4_K_XL on Vulkan/RADV. For comparison, llama.cpp gets 12.0 plain and 22 with MTP. The easy wins are already done: SWAR matvecs, a device-resident GDN ring, and a device-resident KV pool. The GPU is now busy most of the time, so the remaining speed has to come from three places:
- getting more useful work out of each byte of weights read;
- cutting the GPU work that isn't trunk-weight reads;
- emitting more tokens per tick.

(The nected.ai article is about rule engines and the Rete algorithm, so it doesn't apply here. The envisioning.com link returned HTTP 429.)

### Fresh profile (`HALO_VK_OP_TIMINGS`, 2026-09-29, `-n 32`, 13-token prompt)
The run was 44 forwards: 1 prefill, 15 verify (R=3) and 28 MTP drafts. That comes to ≈2.1 tokens/tick and **≈129 ms wall per tick**.

| Cost per tick (approx.) | ms | Note |
|---|---|---|
| Trunk matvecs at R=3 (verify) | **~109** | The ideal is ~80 ms (16.5 GB at ~210 GB/s). Batching 3 rows costs ~35% more than R=1. |
| 3× LM head, Q6_K 1 GiB, 5.1 ms each | **~15** | 2 of the 3 are MTP drafts that use a full 248k-vocab head. |
| `gated_delta_rule_decode` 48 × ~167 µs | **~8** | 3 MiB state per layer; about 4× slower than the bandwidth limit. |
| MTP block matvecs, 2 × ~1.7 ms | ~3.5 | |
| Small ops: norms, eltwise, q8_0 gemvs, conv, rope | ~3 | ~400 dispatches per forward |
| Syncs and host round-trips | rest | 6 fence waits per tick, plus hidden-state download and upload for MTP |

## Recommended work, in order of payoff

### 1. Batched matvec at weight-bandwidth speed (biggest win, ~−25 ms/tick)
- **Problem:** the `BATCHED` path in the `backends/vulkan/shaders/common/matvec_*_main.glsl` files is slow. Line ~127-137 in `matvec_q5_k_main.glsl` re-dequantizes every block once per vector (`q5k_apply_` is called per `t`). It then runs `n_vec` serial shared-memory tree reductions, each with barriers.
- **Fix:**
  - dequantize each block once into registers, then FMA it against all `n_vec` x-vectors;
  - replace the tree reductions with `subgroupAdd` (the workgroup is one wave, WG=64), or with a single reduction that covers all vectors;
  - specialize `MAX_VEC` for the actual R (1-4) through a specialization constant so the loop unrolls.
- **Where:** do the hot types first (q5_k, q6_k, iq4_xs, q4_k), then iq4_nl, q3_k and iq3_s. The dispatch site is `Ops::gemv_impl` in `backends/vulkan/src/ops.cpp:163`.
- **Target:** R=3 should cost ≤1.1× R=1. Verify with the existing `test_vulkan` VkMatvec tests plus a micro-benchmark (R=1 vs R=3, GB/s).
- This also makes step 5 (deeper speculation) cheap.

### 2. Cheaper MTP draft head (~−9 ms/tick)
- Each draft runs `head()` (`src/models/qwen35.cpp:879-881`) over `M.lm_head`, which is the full 248,320-row Q6_K matrix, about 1 GiB.
- **Option A (low risk):** if the MTP `lm_head` is byte-identical to the trunk head, dedupe it at load in `qwen35.cpp:605-616`. This saves 1 GiB of VRAM but no time. **Done 2026-11-14:** a pack without its own nextn shared head / embedding (the 27B UD pack and the tiny models: `MtpTensorOrigin::Trunk`) resolves them to the trunk's `output` / `token_embd`, and qwen35 imported each a second time (a second Vulkan device copy, 0.97 + 0.67 GiB on the 27B, not counted by the memory plan). `Impl::share_table` now reuses the trunk's buffer when the MTP tensor is the same tensor bytes (BackendLimits.MtpSharesTheTrunkTablesWhenTheyAreTheSameTensor). A separate but byte-identical copy (a split pack's MTP-file `output` / `token_embd` with `use_mtp_file_head`, `MtpTensorOrigin::MtpFile`, or a nextn head written as a copy of the trunk's) now shares the trunk's buffer too: `share_table` compares the bytes when type and shape match (early exit on the first difference; BackendLimits.MtpSharesTheTrunkTablesWhenASeparateCopyHasTheSameBytes, which also keeps a one-byte-different copy separate).
- **Main fix:** a reduced-vocab draft head, the FR-Spec technique.
  - At load, build a sub-matrix of the ~32k most frequent tokens. Rank frequency by tokenizer merge rank, or use a shipped list.
  - Drafts take the argmax over the sub-vocab and map it back to full token ids.
  - Verification still uses the full trunk head, so output stays bit-identical to greedy.
  - **Gathered head done 2026-12-04 (code, not measured):** `Qwen35Options::mtp_draft_ids` / `HALO_MTP_DRAFT_IDS=<file>`
    (whitespace-separated token ids, most frequent first) gathers those rows of the MTP head at load into a draft head
    of their own (`DraftHead`; replaces the `HALO_MTP_DRAFT_VOCAB` prefix; ~137 MB for 32k Q6_K rows on the 27B, not in
    the memory plan). Its winning rows map back to token ids on the host, and on the device through the new
    `LmHeadArgs::id_map` (`argmax_ids_map` / `argmax_ids_scatter_map`), so the draft chain's next-depth GET_ROWS and the
    fused verify read real token ids. Bad lists (duplicate, negative, >= valid vocab, unparsable file) fail the load.
    GPU-verified on RADV: VulkanBackend.LmHeadIdMapWritesTheMappedTokenIdsLikeCpu (CPU and Vulkan, with and without
    scatter), VulkanSpec.GatheredDraftIds* (draft = the listed id with the largest full-head logit, same value bit for
    bit; greedy tokens and state equal plain decoding for k = 1..3, chained drafts equal the per-depth path; hand
    mutants: shader ignoring the map, host not mapping rows, both fail).
  - **List builder done 2026-12-04 (code, not measured):** `halo tokenize <model> --file <corpus>... --rank --top 32768`
    writes the list (distinct ids, most frequent first, ties to the lower id, each file encoded on its own;
    CliTokenize.RankListsDistinctIdsMostFrequentFirstForAGatheredDraftHead, hand mutants for tie order, file
    concatenation and `--top` fail it), and `scripts/bench_decode.py --draft-ids FILE` adds the `draft-ids` variant
    (bitwise; `all` includes it only with the file). No list ships: the corpus choice (text like the real workload:
    chat, code, the user's agent transcripts) is the user's, and acceptance rate and tok/s are measured with it.
- **Cost:** 5.1 ms → ~0.7 ms per draft.
- **Where:** `src/models/qwen35.cpp` (`head`, `mtp_forward`, MTP load), plus an argmax index remap.

### 3. Faster `gated_delta_rule_decode` (~−6 ms/tick)
- The kernel takes ~167 µs per layer to move ~3 MiB in plus 3 MiB out (plus slot writes), when ~40 µs would be bandwidth-bound.
- **Fix:**
  - check the occupancy and memory-access pattern in `backends/vulkan/shaders/linear_attn/gated_delta_rule_decode.comp`: coalesced state rows, one workgroup per (head, d_v tile), state held in registers across the R tokens;
  - write only the rollback slots that are actually needed; **Done 2026-12-03 (as far as it goes):** every slot
    1..T-1 can be the rollback target (accepted count is unknown when the verify runs), so the only waste was
    ring slot 0, which is the final state's own address: `gated_delta_rule_decode.comp`, `gated_delta_rule_chunked.comp`
    and `conv1d_silu.comp` (Vulkan; the unused HIP kernels still do) stored it twice (the `_reg` variant already skipped it). They now store it once, which
    saves one 3 MiB state write per GDN layer per slot-writing (verify) forward (48 GDN calls per forward on the 27B), bitwise
    neutral (VkGdn.RingFormMatchesSlotFormBitwise, VkGdn.DecodeVariants*, VkLayer.Conv1dRingMatchesCpuBitwise;
    hand mutants skipping ring slot 1 instead fail them). VkLayer.Conv1dRing* used to upload the CPU's finished
    slab to the device, which hid any skipped store; it now starts from the untouched slab. tok/s not measured.
  - make sure R=3 reads and writes the state once rather than 3 times. **Done 2026-12-04:** the reference
    `gated_delta_rule_decode.comp` reads the whole state twice per row (kv pass, update pass) and writes it once
    per row, so an R=3 verify moves it 9 times; the register-resident `gated_delta_rule_decode_reg.comp` (one
    thread per d_v column, its d_k rows in registers for all T rows) reads it once and writes it once (plus the
    rollback slots). It is now the default wherever it fits (d_k <= 128, the 27B's 128), bitwise the reference
    shader on RADV (VkGdn.DecodeVariantsAreBitwiseTheReferenceShader; neither shader is `precise`, so another
    driver's FMA contraction could differ: that test is the check there), so greedy output does not change on
    this machine; `HALO_GDN_REG=0` (also `false`/`off`/`no`)
    (or `OpsOptions::gdn_decode_reg = false`) selects the reference shader, which also still runs for d_k > 128
    (VkGdn.RegisterDecodeIsTheDefaultAndHaloGdnReg0OptsOut; the in-place and deep-arena tests run both). The
    HIP backend's `k_gdn_recurrent` already worked this way. `scripts/bench_decode.py`'s `gdn-reg` variant became
    `gdn-ref`. tok/s not measured (11-17 sweep, one run: +2.6% as an opt-in flag).
- **Gate:** the existing differential tests against the CPU `backends/cpu/gated_delta_rule.cpp`.

### 4. One submission per tick: remove host round-trips (~−5-10 ms/tick)
- **Drop the mid-forward sync.** `st.sync()` at `qwen35.cpp:773` (and at `:863` in MTP) sits before `head()`. Record the head into the same command buffer so there is one submit and one wait per forward. **Done** (the mid-forward sync is gone). **Also done 2026-11-18:** `head()` itself waited twice when a row wanted `LogitsMode::Full` (every sampled, temperature > 0, token): once for the argmax words, then again for the logits rows it only recorded after that wait. Both downloads now ride one submission, so a Full-logits decode step and MTP step wait on one fence instead of two (VulkanForwardFences.FullLogitsRideTheArgmaxFenceWait, red on the old code). tok/s not measured (GPU busy); greedy decoding (Argmax rows only) was already one wait.
- **Keep the MTP hidden state on the device.** `forward` downloads `hbuf` and `mtp_forward` uploads it again (`Qwen35::forward` / `mtp_forward`, the `want_hidden` and `hidden` paths). **Small win (checked 2026-11-17):** both are Stream ops, recorded into the forward's own command buffer through host-mapped staging (`VkStream::add_download` / `stage`), so they cost one recorded copy each plus a ~20 KiB memcpy per row, and no extra fence: `VulkanBackend.StreamUploadAndDownloadRideTheStreamFenceNotATransferFence` pins that (no `# transfer` line, one `# wait`). MTP depth to depth already stays on the device (`HALO_MTP_DEVICE_HIDDEN`, `HALO_MTP_CHAIN`). Passing a device `TensorRef` from the trunk would also have to keep `SequenceState::last_hidden` / `mtp_queue_hidden` and the checkpoints on the device; do the bigger items in this step first.
- **Record the small per-forward inputs into the stream.** The host round trips that do exist are `Step::import_ro` (token ids, positions, tree parents, each sequence's KV block table): `import_host_readonly` makes a DeviceLocal copy with `Buffer::upload`, which on RADV is a staged copy waiting on the context's transfer fence, one per import, before the forward is even recorded. **Done 2026-11-17:** `Backend::import_step_readonly` (default: `import_host_readonly`) is the read-only import for these per-step inputs, and `Step::import_ro` uses it. On Vulkan it is host-visible memory filled by a memcpy, which the kernels read in place: no staged copy and no transfer fence, and RoPE still reads the positions on the host. A step that gathers rows by imported ids and ropes by imported positions now waits once with no `# transfer` line, where the same step over `import_host_readonly` showed one per import (VulkanBackend.StepReadonlyImportsNeedNoTransferFence). `# transfer` lines per token on the 27B (`scripts/op_profile.py summary`) not measured (GPU busy).
- **Chain the drafts on the GPU.**
  - The draft 1 argmax index feeds `get_rows` directly, using device ids, for draft 2.
  - Draft 2 and verify token ids are also produced on the device.
  - Result: drafts plus verify become **one submit and one fence per tick**. **Measured 2026-11-18 (tiny f32 model, RADV):** a steady greedy tick waits on k + 1 fences on the per-depth path (k MTP steps + the verify forward; with or without `HALO_MTP_DEVICE_HIDDEN`), and on 2 with `HALO_MTP_CHAIN` (the draft chain + the verify forward) for every k, with no `# transfer` line in either (VulkanSpec.SpeculativeTickFenceWaitsPerDraftPath pins these counts). So the default k = 2 tick costs 3 fences, and the chain already cuts it to 2: the remaining step is recording the verify forward behind the chain, reading the draft ids from the chain's device ids. **Model side done 2026-11-18:** `Qwen35::mtp_draft_chain_verify` records `mtp_draft_chain` and the trunk verify `forward` into one stream (shared record helpers; the verify's draft rows embed the chain's device ids through one-id GET_ROWS), so a tick of chain + verify waits on **one** fence where the two calls wait on two (VulkanSpec.DraftChainVerifyIsOneFenceAndBitwiseChainThenForward, bitwise equal drafts, verify rows, costs, trunk KV, GDN and MTP KV on RADV; Spec.DraftChainVerify* on the CPU). A poisoned draft is reported as -1 instead of thrown, since the verify already ran. **Speculator side done 2026-11-18:** `Speculator::step()` now calls `draft_verify()`, which sends a chained tick (HALO_MTP_CHAIN, at least one sequence drafting from the MTP) through `mtp_draft_chain_verify`; without chaining, or with only forced-draft / plain sequences, it is exactly `draft()` + `verify()` (the separate phases stay for cancellation). A steady chained greedy tick now waits on **one** fence for every k (VulkanSpec.SpeculativeTickFenceWaitsPerDraftPath chain row 2 -> 1); Spec.ChainedTickFusesDraftAndVerifyAndEqualsTheSeparatePhases pins it bitwise equal to the phases on the CPU (`Metrics::fused_ticks` counts fused ticks). A poisoned draft depth keeps the verified row count (`Tick::Seq::k`) and cuts `drafts` before it, so acceptance never reaches past it. Spec.FusedTickWithAPoisonedDraftDepthEmitsTheTrunkTokenAndDropsTheDrafts (2026-11-18) poisons a fused tick with a NaN in the carried trunk hidden, which only the MTP reads: that sequence offers and counts no draft, feeds x plus the embedded placeholder 0 (never a -1 id), emits the trunk's plain greedy token, and decodes the next tick too, while a healthy sequence in the batch still drafts. The separate draft() + verify() phases with chained drafts agree since 2026-11-18: `mtp_draft_chain` used to throw Error(Api) on a NaN draft and fail the whole batch, where the per-depth path and the fused tick drop that sequence's drafts; it now reports -1 like they do (Spec.PhasedChainedDraftWithAPoisonedDepthOffersNoDraftsLikeThePerDepthPath, red on the old code). tok/s not measured (GPU busy).
  - **Fewer GET_ROWS per chained tick (2026-11-18):** the chain keeps every depth's device draft ids in one buffer, depth after depth, and both consumers gather runs of adjacent ids with one GET_ROWS: depth d >= 2 embeds all participants that were consecutive at depth d-1 at once, and the verify embeds each run of a sequence's ids that sit side by side at once: a lone drafting sequence's d1..dk, or a sequence's deeper ids once it is the last participant at a depth and the only one below it (before: one GET_ROWS per device id, and on the 27B each is one dispatch per embedding slab). One sequence with k drafts now issues k + 2 GET_ROWS per fused tick instead of 2k + 1; two sequences at k = 2 issue 8 instead of 9 (their verify ids interleave by depth) (VulkanSpec.ChainedDraftIdsAreGatheredOneGetRowsPerAdjacentRun, red on the old code; also pins k = [2, 3] and [3, 1, 3]). tok/s not measured (GPU busy). Follow-up: in batched ticks every verify draft id is still its own GET_ROWS; argmax_ids could also write each winner to a sequence-major slot so the verify reads every sequence's d1..dk with one call whatever the batch shape.
  - **Batched verify: one GET_ROWS per sequence (2026-11-18):** done. With two or more drafting sequences the chain also keeps sequence-major copies of the ids (`LmHeadArgs::ids_slots` / `ids_scatter`: the same `argmax_ids` dispatch writes each winner to its depth-major slot and to `seq_base[si] + d - 1`, variant `argmax_ids_scatter`, no extra dispatch), and the verify reads each sequence's d1..dk from there. Verify GET_ROWS per batched tick: 2 per drafting sequence (host x + its drafts) instead of 1 + one per draft id: k = [2, 2] 6 -> 4, [2, 3] 6 -> 4, [3, 1, 3] 10 -> 6 calls (VulkanSpec.ChainedDraftIdsAreGatheredOneGetRowsPerAdjacentRun; backend contract VulkanBackend.LmHeadIdsScatterWritesEachIdAtItsSlotLikeCpu). tok/s not measured (GPU busy).
  - Touch points: `src/speculative/speculative.cpp:119-304` and the `Backend` interface (`include/halo/backend/backend.h`).
- **Reuse the stream.**
  - `Step` creates a new `Stream` for every forward (`qwen35.cpp:237`), with its own command pool, fence and descriptor pools. Keep a small per-model pool of streams. **Implemented (opt-in):** `HALO_STREAM_REUSE=1` / `Qwen35Options::reuse_streams` pools them (`acquire_stream` / `release_stream`; VulkanSpec.StreamReuseIsBitwiseNeutral); the first idle-GPU sweep measured it at -2.0% (one run, within noise).
  - The 512-dispatch cap (`stream.cpp:179`) currently forces a submit and wait mid-forward. Rotate 2-3 command buffers with their own descriptor pools so a split doesn't need a CPU wait. **Done 2026-11-17:** a `Stream` has two command buffers, each with its own fence and descriptor pools. The dispatch past 512 submits the full buffer and keeps recording into the other one behind a full barrier, so the host waits only when one recording needs a third buffer (it then waits for the oldest and reuses it) and in `wait()`. A 600-dispatch dependent chain now completes with one `# wait` instead of two, and an 1100-dispatch chain with two instead of three, bit for bit a chain flushed every 100 dispatches (VkStream.SubmitSplitKeepsRecordingWithoutAFenceWait). With `HALO_VK_OP_TIMINGS`, a recording whose free timestamp slots can't hold another full buffer still waits at the split. On RADV, dropping the continuation barrier doesn't change any result (the driver already idles between submissions), but the Vulkan spec requires it. tok/s not measured (GPU busy). The second command buffer and fence are created by the first split, so a stream that stays under 512 dispatches (every decode forward, one `Stream` per forward by default) pays for one buffer and one fence as before (VkStream.SecondCommandBufferIsCreatedOnlyByASubmitSplit).
- **Cut per-dispatch CPU cost.**
  - Use `VK_KHR_push_descriptor`, or cache descriptor sets per (kernel, bindings) because decode shapes don't change. **Push descriptors implemented (opt-in, 2026-11-16):** `HALO_VK_PUSH_DESCRIPTORS=1` / `ContextOptions::push_descriptors` enables `VK_KHR_push_descriptor` (needs `maxPushDescriptors` >= 16), kernels get push-descriptor set layouts and `Stream::dispatch` records `vkCmdPushDescriptorSetKHR`, so no descriptor set is allocated or written per dispatch and no pool exists. First idle-GPU sweep (2026-11-17, below): 15.84 vs 15.91 tok/s baseline (-0.4%, within one-run noise).
  - Swap the `std::unordered_map touched_` and the per-dispatch `std::vector` allocations in `Stream::dispatch` for small fixed arrays. **Done:** `touched_` is a `std::array` of `kMaxTouched` entries and `dispatch` uses fixed-size scratch bounded by `Context::kMaxBindings` (default, not a flag).
  - Longer term: record the fixed-shape decode command buffer once and replay it, with positions and lengths read from a device buffer.
    **Slice 1 done 2026-12-04, the stream primitive:** `Stream::replay()` submits the last recording again, unchanged
    (same dispatches, push constants, bindings and barriers over the buffers' current contents: one fence, no
    per-dispatch CPU cost, no descriptor pool), and `Stream::replayable()` says when it can: the recording fit in one
    command buffer (no 512-dispatch split), holds no timestamps, and neither `HALO_VK_OP_TIMINGS` nor
    `HALO_VK_SYNC_EVERY` is on; a new recording or `discard()` clears it, and every other case throws instead of running
    a partial command buffer. Command buffers are now begun without `ONE_TIME_SUBMIT` (a usage hint; nothing else
    changes). A replay over rewritten host-visible inputs is bit for bit a fresh recording over them, and two replays in
    a row equal one recording twice as long (VkStream.ReplayRerunsTheRecordingOverTheBuffersCurrentContents,
    VkStream.ReplayRefusesWhatItCannotResubmitWhole; hand mutants of each refusal and of the resubmit fail them).
    **Slice 2, RoPE part done 2026-12-04:** the backend's PARTIAL_ROPE no longer stages a per-step cos/sin table.
    It keeps one host-visible table per (rot_dims, theta) of positions 0..rows-1 (the same host double values,
    `rope_cos_sin_table`, filled by a memcpy so building it adds no transfer fence; at least 4096 rows, grown to the next power of two as positions climb, outgrown tables kept
    alive for recordings that bind them, capped at 64 MiB = 262144 positions at rot_dims 64), and `rope_neox.comp`
    reads each token's row through the positions buffer on the device (`vulkan::RopeArgs::positions` /
    `table_rows`). So a replayed recording ropes by the positions buffer's contents at execution time. Negative
    positions and positions past the cap keep the per-step staged table; the host still reads the positions to pick
    the form and size the table (they stay a read-only host import), and a position outside the table leaves its
    token untouched instead of reading out of bounds. Bit for bit the CPU op in every form, across table growth and
    per (rot_dims, theta) (VulkanBackend.RopeIsBitwiseCpuAcrossTableGrowthAndThePerStepFallback); a replay over
    rewritten positions equals the CPU op at the new positions
    (VkLayer.IndexedRopeTableReadsPositionsOnTheDeviceAndReplaysOverNewOnes). Hand mutants (row = t, off-by-one
    bound, no growth, theta not in the key, negatives indexed, no cap) fail them; `pos_off` is always 0 on RADV
    (offset alignment 4), so the test puts the positions at 5 ints, which lavapipe's 16-byte alignment turns into
    `pos_off` 1 (ci-local runs there). **Before slice 3 replays a forward:** the recorded table only covers the
    positions seen at record time and the shader skips (silently) a token past it, so the replaying model must size
    the table for its replay capacity up front (a backend hook taking the capacity, or a status bit that forces a
    re-record). **Done 2026-12-04, the capacity hook:** `backend::RopeArgs::replay_positions` (0 = no replay) says a
    replay may rewrite the positions to anything in [0, replay_positions); Vulkan then sizes the indexed table to that
    many rows at record time (Error(Unsupported) past the 64 MiB cap, since the per-step staged fallback bakes the
    positions in), and CPU and Vulkan refuse a position outside the range (Error(Kernel); HIP reads positions on the
    device and doesn't check). VulkanBackend.RopeReplayRangeSizesTheIndexedTableUpFront (hand mutants: no up-front
    size, no range check on either backend, off-by-one end, no cap check, all fail it;
    ~/.cache/halo-loop/q65replay/mutants.sh). Slice 3 passes the replay capacity (the block table's token capacity)
    when it records a replayable forward. **Done 2026-12-04, the status bit:** a replayed position past the table now
    fails loudly. `vulkan::RopeArgs::status` (indexed form, optional) is a 4-byte status word the op zeroes with a
    recorded fill (so every replay zeroes it again), and `rope_neox.comp` ORs `k_status_bad_index` into it for a
    position outside [0, table_rows) (the token is still left untouched). The adapter passes one only for a replayable
    call (`replay_positions` > 0), where it is read at that stream's `wait()`: other calls had every position checked
    on the host, and status words share chunk buffers, whose per-buffer barrier tracking would otherwise put full
    barriers between RoPE Q and K on every attention layer. Without a status word the op neither fills nor writes it
    (VkLayer.IndexedRopeTableReadsPositionsOnTheDeviceAndReplaysOverNewOnes: each bad kind alone and together, a
    clean replay after a flagged one reads 0, the no-status call leaves the word and the table it binds in that slot
    unchanged; hand mutants: no bit, flag ignored, negatives only, past-table only, flag never set, no zeroing, no
    overlap check, status on the per-token form, all fail it; the word offset mutant is equivalent on RADV
    (alignment 4) and fails on lavapipe; ~/.cache/halo-loop/q65status/mutants.sh). **Slice 3 must re-check the
    words after a backend-level replay:** `VkStream::wait()` forgets its status words, so a replay has to register
    its rope (and GET_ROWS / KV / attention) words again. Separately, growth kept outgrown tables until the backend went away (freed since 2026-12-04, below). **Done 2026-12-04: growth computes only the new rows** (`RopeTable::host` keeps the
    rows on the host and growth appends cos/sin for positions old_rows..rows-1 only, then copies the whole table
    into the new host-visible buffer; before, each doubling recomputed every row, up to ~16M cos/sin at
    262144 x 64). The old rows are never read back from the device buffer: its mapping is uncached (slow CPU
    reads) and, under `force_staging`, a staged download with a fence. Cost: the host copy (1 MiB per
    (rot_dims 64, theta) at 4096 rows, up to 64 MiB at the cap). Same bits: a row depends only on its position.
    VulkanBackend.RopeIsBitwiseCpuAcrossTableGrowthAndThePerStepFallback pins it (hand mutants: old rows dropped,
    new rows computed from position 0, rows count not updated, all fail it; ~/.cache/halo-loop/q65grow/mutants.sh).
    **Done 2026-12-04: outgrown tables are freed once no recording binds them.** A table's buffer is shared:
    each stream whose recording binds it holds a reference (`VkStream::hold`) until its `wait()`, `abort()` or
    destruction, and the backend keeps only a weak reference to an outgrown one, so a growth nothing binds frees it at
    once and a submitted recording still reads its table after another stream grows it. On a hung device `abort()`
    hands the held tables to the backend instead (kept until it goes away; a freed buffer goes to the context's
    recycle cache, and the GPU may still read it: VulkanBackend.AbortOnAHungDeviceKeepsTheOutgrownRopeTablesItBinds).
    `vulkan_rope_table_stats(backend)` (src/backend/vulkan_adapter.h) counts live and retired tables
    (VulkanBackend.OutgrownRopeTablesAreFreedOnceNoRecordingBindsThem; hand mutants: no hold, hold never released,
    retired kept forever, expired counted, hung tables recycled, all fail them; ~/.cache/halo-loop/q65free/mutants.sh). **Slice 3 must move
    the hold to the recording's lifetime:** a backend-level replay after `wait()` would otherwise bind a freed table.
    **Done 2026-12-04, the backend-level replay (slice 3's primitive):** `backend::Stream::replayable()` / `replay()`
    (host backends: false / Error(Unsupported)). On Vulkan a recording that completes through `wait()` is kept while it
    is replayable: it is the only recording since the last `wait()` (a `submit()` followed by more ops begins a second
    command buffer, and only that part would rerun), `vulkan::Stream::replayable()` holds, it zero-filled no fresh
    `allocate()`d buffer (a replay would zero it again, so the recording after a buffer's first use is the replayable
    one) and its status words read clean. `replay()` resubmits it, and that run's `wait()` checks its status words
    again (RoPE, GET_ROWS, KV, attention...), copies its downloads into the same host memory again and writes its
    writes to writable imports back (their write ranges are marked again), as for the first run. It is not replayable
    from `replay()` until that run's `wait()`, and ops recorded in between drop it. The kept recording's staging, scratch and held RoPE tables (`VkStream::hold`) live
    until a later recording's `wait()`, `abort()` or the stream's end, which closes the two slice-3 notes above
    (status words re-checked, hold for the recording's lifetime). A device data error, a new recording or `abort()`
    drops it (VulkanBackend.StreamReplayRerunsTheRecordingWithItsDownloadsAndStatusWords,
    VulkanBackend.StreamReplayWritesImportsBackAgain, VulkanBackend.StreamReplayRefusesWhatItCannotRunAgainWhole,
    VulkanBackend.AKeptRecordingHoldsTheRopeTablesItBindsUntilTheNextRecording; 15 hand mutants of the retention,
    restore, import write-back, zero-fill / window / in-flight / error checks, abort and held-table paths all fail them;
    ~/.cache/halo-loop/q65bereplay/mutants.py). `hv::Stream::recording_id()` counts recordings begun on a stream.
    Nothing calls `replay()` yet. A step's per-step inputs are not yet rewritable in place at this level:
    `import_step_readonly` copies the host bytes once and RoPE reads the positions on the host at record time, so
    slice 3 needs host-writable step inputs (positions, ids, block tables, lengths) before `Qwen35` can replay. The
    caller keeps every operand buffer alive while a recording is replayable (the backend holds only its own staging
    and tables).
    **Done 2026-12-04, host-writable step inputs:** `Backend::refresh_step_input(buf)` makes an
    `import_step_readonly` buffer read the caller's bytes again after the caller rewrote them in place (same memory,
    same size), so a replay gathers by the new ids and ropes by the new positions (RoPE with `replay_positions`;
    the host-side checks at record time saw the old values, the device status word catches a bad new one). Vulkan:
    a memcpy into the host-visible copy; CPU: zero-copy, a check only; other backends Error(Unsupported). Refused
    (Error(Kernel)) while any stream of the backend has recorded an op that reads the buffer and not completed it
    through `wait()`/`abort()`, a replay included (a shared busy counter per step import: `VkStream::note_step_input`
    in operand resolution, released in `clear()`, marked again by `replay()`; a stream that outlives the import
    releases it safely; an op that failed validation after resolving it counts until wait()/abort() but doesn't drop
    the kept recording). Also refused while a stream keeps a replayable recording whose PARTIAL_ROPE had no
    `replay_positions` and so baked the positions in on the host (table size or staged table, no status word): a
    replay would rope by the old positions or skip a token silently; `VkStream::note_host_read` pins such inputs while
    the recording is kept (unpinned by a new recording, `abort()` or the stream's end). Error(Api) for anything but
    a step import of that backend (the CPU backend accepts any read-only import of its own)
    (VulkanBackend.RefreshedStepInputsFeedAReplayTheRewrittenIdsAndPositions: GET_ROWS + RoPE replays bit for bit the
    CPU ops at two rewritten id/position sets; VulkanBackend.RefreshStepInputRefusesWhileARecordingReadsIt; 13 hand
    mutants (no upload, no busy check, replay not re-marked, replay overwrites a failed op's marks, never released,
    never noted, kept recording loses the list, no pin check, host read never / always noted, kept recording not
    pinned, drop never unpins, CPU accepts any buffer) all fail them; ~/.cache/halo-loop/q65refresh/mutants.py).
    Slice 3 records its replayable forward with `replay_positions`. Nothing calls it yet; tok/s not measured
    (default path unchanged).
    **Done 2026-12-04, slice 2's KV write start (Vulkan op level):** `vulkan::KvWriteArgs::start_row` (one uint32 word)
    with `rows_cap` makes `kv_write` (fp32, fp16 and Q8 pools) read its start row on the device when the dispatch
    runs, so a replayed recording writes at whatever row the caller stored there since; the block table is bound for
    `rows_cap` rows, and a token whose row is at or past `rows_cap` (or wraps past 2^32) sets `k_status_bad_index` and
    is not written. Host checks: start_row and rows_cap go together, `start` must be 0 then, the table must cover
    rows_cap rows, start_row must not overlap the pool or status (Error(Kernel)). Without start_row nothing changes
    (the table is bound again in the unread slot; two more push words). One recording replayed over seven rewritten
    start words equals push-constant writes at the same starts, word for word, in all three formats
    (VkKv.KvWriteReadsItsStartRowOnTheDeviceAndReplaysAtNewRows, VkKv.KvWriteDeviceStartRowValidation; 13 hand
    mutants (device start ignored per shader, no cap / no wrap check per shader, cap off by one, wrong status bit,
    start_off 0, table sized for push rows, each host check dropped) all fail them; start_off 0 is equivalent on RADV
    (offset alignment 4) and fails on lavapipe; ~/.cache/halo-loop/q65kvstart/mutants.py). Not yet exposed through
    `backend::KvWriteArgs`; nothing passes it yet; tok/s not measured (default path unchanged).
    **Done 2026-12-05, the KV start through the backend:** `backend::KvWriteArgs::start_row` (one int32 word, a step
    import the caller rewrites and refreshes with `refresh_step_input`) with `replay_rows` is the replay form: `start`
    must be 0, the block table must cover `replay_rows` rows, and the word's value must lie in
    [0, replay_rows - n_tokens] when the op is recorded (Error(Kernel) on both backends). The CPU backend writes at the
    word's row; the Vulkan adapter passes the word to `vulkan::KvWriteArgs::start_row` (rows_cap = replay_rows), so a
    replay writes at the refreshed row and a replayed start past the range fails at that replay's `wait()` through the
    op's status word (Vulkan needs a read-only host import, Error(Unsupported) otherwise; HIP refuses the form). The
    word is not pinned (`note_host_read`): nothing about its value is baked into the recording. One recording replayed
    at three refreshed start words over rewritten K/V equals the CPU backend's push-constant writes at the same rows,
    bit for bit, and the fp16 / Q8 pools replay like their push writes (VulkanBackend.KvWriteReplayFormWritesAtTheRefreshedStartRow,
    VulkanBackend.KvWriteReplayFormCoversTheQuantizedPools, VulkanBackend.KvWriteReplayFormValidation). Like the push
    form, only the written rows' table entries must name pool blocks (an unreserved tail is fine on both backends).
    15 hand mutants, all killed except the Vulkan adapter's start == 0 check, which the op level repeats
    (~/.cache/halo-loop/q65kvbe/mutants.py). Nothing passes it yet; tok/s not measured (default path unchanged).
    **Done 2026-12-05, slice 2's attention length (Vulkan op level):** `vulkan::AttentionArgs::q_offset_word` (one
    uint32 word) with `rows_cap` makes `attention` (fp32, fp16 and Q8 pools) read its `q_offset` on the device when
    the dispatch runs, so a replayed recording attends however many history rows the caller stored there since; the
    block table is bound for `rows_cap` rows, and a q_offset + n_tokens past `rows_cap` (or one that wraps past 2^32)
    sets `k_status_bad_index`, reads no key and leaves out untouched (the check is uniform per workgroup, so the early
    return never splits a barrier). Host checks: the pair goes together, `q_offset` must be 0 then, `rows_cap` >=
    n_tokens, the table must cover `rows_cap` rows, the word must not overlap out or status (Error(Kernel)); tree
    attention refuses the form (Error(Unsupported)). Without the word nothing changes (the table is bound again in
    the unread slot; two more push words). One recording replayed over eight rewritten words (shorter, zero, across
    key tiles, exactly at the cap, one past it, wrapping, then clean again) equals push-constant attention at the same
    q_offset bit for bit in all three formats (VkKv.AttentionReadsItsLengthOnTheDeviceAndReplaysAtNewLengths,
    VkKv.AttentionDeviceLengthValidation; 22 hand mutants, 21 killed, the word-offset-0 one equivalent on RADV
    (alignment 4); ~/.cache/halo-loop/q65attn/mutants.py). Not yet exposed through `backend::AttentionArgs`; nothing
    passes it yet; tok/s not measured (default path unchanged).
    **Done 2026-12-05, the attention length through the backend:** `backend::AttentionArgs::q_offset_word` (one
    int32 word, a step import the caller rewrites and refreshes with `refresh_step_input`) with `replay_rows` is the
    replay form: `q_offset` must be 0, the block table must cover `replay_rows` rows, the word's value must lie in
    [0, replay_rows - n_tokens] when the op is recorded, and the word must not overlap out (Error(Kernel) on both
    backends); tree attention refuses it (Error(Unsupported)). The CPU backend attends the word's length; the Vulkan
    adapter passes the word to `vulkan::AttentionArgs::q_offset_word` (rows_cap = replay_rows), so a replay attends
    the refreshed length and a replayed length past the range fails at that replay's `wait()` through the op's status
    word (Vulkan needs a read-only host import, Error(Unsupported) otherwise; HIP refuses the form). Only the attended
    rows' table entries must name pool blocks. One recording replayed at four refreshed length words (zero, the
    range's end, across blocks) over a rewritten q equals push-constant attention at the same q_offset bit for bit
    (and the CPU backend within 1e-4), fp16 / Q8 pools too (VulkanBackend.AttentionReplayForm{AttendsTheRefreshedLength,
    CoversTheQuantizedPools,Validation}; CpuBackendTest.AttentionReplayFormAttendsTheWordsLengthAndValidates runs
    without a GPU). 19 hand mutants, 16 killed, 3 equivalent (Vulkan adapter checks the op level repeats:
    q_offset == 0, tree, the table bound for replay_rows; ~/.cache/halo-loop/q65attnbe/mutants.py). Nothing passes it
    yet; tok/s not measured (default path unchanged).
    **Done 2026-12-05, slice 2's GDN/conv ring live index (Vulkan op level):** `vulkan::GdnDecodeArgs::live_word` /
    `vulkan::Conv1dArgs::live_word` (one uint32 word) with a required `live_status` word make the recurrent GDN decode
    (reference and register-resident shaders) and the conv read the ring's live slot on the device when the dispatch
    runs, so a replayed recording reads slab[live] and writes the final state and rollback slots at (live + 1 + s) mod p
    for whatever slot the caller stored there since. A word >= p sets `k_status_bad_index` and the op writes nothing (no
    state, slot or out element; the check is uniform per workgroup and comes before any barrier). Host checks: the word
    needs a ring with `ring.live` 0 and a status word (and, for the conv, kernel >= 2), a status word alone is refused,
    the word must not overlap the slab, out or status, the status no operand (Error(Kernel)); the chunked GDN refuses
    the form (Error(Unsupported)). Without the word nothing changes (q/x and out are bound again in the two unread
    slots; three more push words, GDN push 116 bytes). One recording replayed over rewritten words (a slot, the wrap
    p - 1, slot 0, p, 2^32 - 1, then clean again) equals a push-constant ring call at the same live slot bit for bit,
    out and every physical slot, at the MTP-verify shape (T 3, 2 slots, p 4) and the 27B decode shape (GDN 48 x 128 x
    128, conv 10240 channels; T 1, p 2), both GDN shaders (VkGdn.RingReadsItsLiveSlotOnTheDeviceAndReplaysAtNewSlots,
    VkGdn.RingDeviceLiveIndexValidation, VkLayer.Conv1dRingReadsItsLiveSlotOnTheDeviceAndReplaysAtNewSlots,
    VkLayer.Conv1dRingDeviceLiveIndexValidation). 35 hand mutants, 31 killed, 4 equivalent (status-required checks,
    which the empty status view's own check repeats; word offset 0 on RADV, alignment 4;
    ~/.cache/halo-loop/q65ring/mutants.py). Not yet exposed through the backend's GDN/conv ring args; nothing passes
    it yet; tok/s not measured (default path unchanged).
    **Done 2026-12-05, the ring live word through the backend:** `backend::StateRing::live_word` (one int32 word, a
    step import the caller rewrites and refreshes with `refresh_step_input`) is the ring's replay form for
    `GdnArgs` and `Conv1dArgs`: `ring.live` must be 0, the word's value must lie in [0, p) when the op is recorded,
    and the word must not overlap the slab or out (Error(Kernel) on both backends); the chunked GDN refuses it
    (Error(Unsupported)), a kernel_size 1 conv too (Error(Kernel): it has no state). The CPU backend runs the ring at
    the word's slot; the Vulkan adapter checks the word on the host (a read-only host import, Error(Unsupported)
    otherwise) and passes it to `vulkan::GdnDecodeArgs::live_word` / `vulkan::Conv1dArgs::live_word` with a fresh
    status word, so a replay reads and writes the refreshed slot and a replayed slot >= p writes no slab slot and
    fails at that replay's `wait()`; HIP refuses the form (Error(Unsupported)). One recording replayed at refreshed
    live words (the wrap p - 1, slot 0, a middle slot) over rewritten inputs and a reset slab equals a push-constant
    ring call at the same live slot bit for bit, out and every slab slot, for both ops
    (VulkanBackend.RingReplayFormRunsAtTheRefreshedLiveSlot, VulkanBackend.RingReplayFormValidation;
    CpuBackendTest.RingReplayFormRunsAtTheWordsLiveSlotAndValidates runs without a GPU). 21 hand mutants, 13
    killed, 8 equivalent (range/negative checks the CPU ring kernels and the uint64 cast repeat; `ring.live` 0,
    chunked and kernel-1 checks the Vulkan op level repeats; the 4-byte view of a 4-byte import;
    ~/.cache/halo-loop/q65ringbe/mutants.py). Not covered here: the HIP refusal (no HIP build on this machine), and
    a refused record-time word leaves its step import marked busy until the stream's `abort()`/`wait()` (the same
    as KV_WRITE's start word and ATTENTION's length word). Nothing passes it yet; tok/s not measured (default path
    unchanged).
    **Done 2026-12-05, slice 3a, the model records its trunk forwards in the replay forms (opt-in):**
    `Qwen35Options::replay_form` (default off, no env knob yet; CPU and Vulkan only, Error(Unsupported) at
    construction on any other backend) makes every trunk forward (`forward`, the verify half of
    `mtp_draft_chain_verify`) pass its per-step scalars as step-import words instead of baking them into the recording:
    RoPE gets `replay_positions` = the batch's largest block-table capacity (n_table * block_tokens rows), each linear
    sequence's KV write and attention read the start row / history length from its first position word
    (`KvWriteArgs::start_row`, `AttentionArgs::q_offset_word`, `replay_rows` = its table's capacity; start / q_offset
    0), and each recurrent linear sequence's GDN and conv read the ring's live slot from a per-sequence word
    (`StateRing::live_word`, one int32 import per call). Tree rows keep the plain attention and leaf ring (tree
    attention has no replay form), the chunked GDN keeps the plain ring, and the MTP block keeps the plain forms.
    Bit for bit the plain forms: the whole backend-gate scenario (prefill, decode, ragged batches, chunked and
    recurrent GDN, verify with rollback slots, copy-on-write) against the legacy model with a spy backend counting
    each form (BackendGateReplay.ReplayFormForwardIsBitIdenticalToLegacy, 3 tiny models/chunks), the construction
    refusal (BackendLimits.ReplayFormNeedsTheCpuOrVulkanBackend), and on RADV greedy decode, per-depth and chained
    MTP verify and tree verify against the plain forms, tokens, drafts and state
    (VulkanSpec.ReplayFormForwardsAreBitwiseThePlainForms). RoPE keeps the plain form when the capacity's indexed
    table would pass the new `Limits::max_rope_replay_table_bytes` (Vulkan 64 MiB; a replayable RoPE past it is
    Error(Unsupported)), as do a KV write / attention whose table covers 2^32 rows or more
    (BackendLimits.ReplayFormKeepsThePlainRopePastTheIndexedTableCap). 14 hand mutants (start word at the last row,
    every sequence on the first live word, form never on, no backend-kind check, no / one-short RoPE range, ring
    word on chunked steps, plain start beside the word, tree rows taking the word, no / off-by-one table-cap check)
    all fail them (~/.cache/halo-loop/q65form/mutants.py). Not covered on the CPU: a tree step under the replay form
    (the Vulkan test covers it). Nothing replays a recording yet; tok/s not measured (default path unchanged).
    **Done 2026-12-05, slice 3b, the model replays its plain decode step (opt-in):** `Qwen35Options::replay_decode`
    (default off, no env knob yet; needs `replay_form`, Error(Api) at construction otherwise) keeps the recording of
    the last plain decode step (one sequence, one token, the argmax of row 0, no hidden, no prefill, no tree, no layer
    capture, the recurrent GDN path with no rollback slots, and a kernel size >= 2 conv) in one kept `Step`: its arena
    is handed out again in allocation order when it re-records (so the new recording zero-fills no fresh buffer and is
    replayable), its token / position / ring live words are host vectors at fixed addresses, and the head downloads its
    argmax words into fixed host memory. The next such step on the same sequence (same SequenceKv, KvPool storage,
    block-table storage and length, GdnState storage, ring size) rewrites the three words, `refresh_step_input`s every
    step import (the block table included) and runs `Stream::replay()`; anything else re-records (CPU streams never
    replay, so there every step re-records). `StepResult::cost` swaps the recorded history length's attention share
    for the new one's (`attention_len_cost`). The key uses the new `KvPool::storage_id()` / `GdnState::storage_id()`
    (process-unique, issued at construction) rather than addresses alone, so a state built at a destroyed one's
    address re-records instead of replaying into the freed slab; `drop_replays()` frees the kept recording,
    `replay_stats()` counts recorded / replayed steps. Bit for bit the plain model on RADV: 64 decode steps of one
    sequence (four block-table growths, >= 50 replays), two sequences alternating (re-record each step), a want_hidden
    step in between and 6 more replays, tokens, argmax logit bits, cost, hidden rows, KV rows and GDN state
    (VulkanSpec.ReplayedDecodeStepsAreBitwiseThePlainForward); a GdnState replaced in place beside the same cleared
    SequenceKv records afresh and matches the plain model (VulkanSpec.ReplayedDecodeNeverRunsOnANewStateAtAnOldAddress);
    the CPU records every step and matches the plain model, and replay_decode without replay_form is refused
    (BackendLimits.ReplayDecodeOnTheCpuRecordsEveryStepAndMatchesThePlainModel, .ReplayDecodeNeedsTheReplayForm).
    15 hand mutants, 13 killed, 2 equivalent: the activation-cost swap (attention's activation bytes don't depend on
    the length) and the block-count key check (`SequenceKv::reserve` reserves exactly, so every growth moves the block
    vector and the storage check already differs; kept as a guard) (~/.cache/halo-loop/q65decode/mutants.py). Not
    covered: the HIP path (replay_form refuses HIP). Nothing outside the tests sets replay_decode yet; tok/s not
    measured (default path unchanged).
    **Done 2026-12-05, slice 3c, the engine replays plain decode ticks (opt-in):** `CpuEngineOptions::replay_decode`
    (nullopt = the `HALO_REPLAY_DECODE=1` env flag, default off) builds the model with `replay_form` + `replay_decode`,
    so `halo run` / `serve` / `bench` with MTP off (`--mtp-draft 0`) replay every plain decode tick of a lone sequence;
    HIP is refused at engine creation with Error(Config) naming the flag. `retire()` calls `drop_replays()`, so the
    kept recording (it binds the sequence's KV blocks and GDN slab) never outlives its sequence. `EngineStats` gains
    `replay_decode`, `replay_recorded`, `replay_replayed` and `replay_kept` (`ReplayStats::kept` on the model);
    `Qwen35::replay_stats()` is lock-free now (atomics), so a `/metrics` scrape never waits for a decode step nor makes
    its try_lock fall back to the plain path, and `drop_replays(&seq.kv)` drops only the retiring sequence's recording.
    With MTP drafting on the engine warns that nothing replays yet (slice 3d).
    `scripts/bench_decode.py --variants replay-decode` (`HALO_REPLAY_DECODE=1 --mtp-draft 0`, in SPEED_FLAGS; compare
    with `plain`). Tests: VulkanEngine.ReplayDecodeIsBitwiseThePlainEngineAndReplaysPlainDecodeTicks (three 40-token
    greedy requests in a row = the plain engine bit for bit, all 39 decode steps through the kept recording, 4
    recorded / 35 replayed each, the recording dropped after each request; two concurrent sequences = their solo
    output), EngineTest.ReplayDecodeOnTheCpuRecordsEveryDecodeStepAndMatchesThePlainEngine,
    .ReplayDecodeFollowsTheEnvFlagUnlessTheOptionIsSet, .ReplayDecodeOnHipIsRefusedAtCreationNamingTheFlag (needs a
    HIP build: skipped here), and `kept` / `drop_replays()` in VulkanSpec.ReplayedDecodeStepsAreBitwiseThePlainForward.
    14 hand mutants, 12 killed; the 2 survivors are engine-level and need a timed overlap to show (`kept` copied as
    false into EngineStats; dropping every recording instead of the retiring sequence's): the model test covers
    `kept` and the per-sequence drop (~/.cache/halo-loop/q65engine/mutants.py).
    tok/s not measured (default path unchanged).
    **Done 2026-12-05, slice 3d-i, the MTP verify step replays (opt-in, per-depth drafting):** the kept recording
    now covers every decode step of one sequence with linear rows: a plain decode step (R = 1) or the Speculator's
    greedy verify (R = k + 1, k + 1 GDN rollback slots, the Argmax of every row in order), with or without its hidden
    rows. A replay rewrites all R token / position words and the ring live word; the hidden rows download into a
    fixed host buffer of the recording (`Step::hidden_rows`) and are copied out after every replay; the key adds the
    row count, the rollback-slot count and want_hidden, so any other shape re-records; the cost swap uses R rows.
    So with `HALO_REPLAY_DECODE=1` and MTP on (the default per-depth drafting, `HALO_MTP_CHAIN` off) every greedy
    tick's verify forward replays between block-table growths and k changes; the engine's startup line says so (and
    warns that tree verification, `HALO_MTP_TREE=1`, still replays nothing). Not replayed: the MTP draft forwards
    (`mtp_forward`), the fused `HALO_MTP_CHAIN` tick, tree steps, sampled requests (Full logits).
    `scripts/bench_decode.py --variants replay-mtp` (compare with the MTP baseline). Tests:
    VulkanSpec.ReplayedVerifyForwardsAreBitwiseThePlainForwardOnEveryRow (36 verify-shaped forwards + the
    Speculator's commit, kept rows cycling, R = 4 / 2 with and without rollback slots and hidden rows: every row's
    argmax token and logit bits, hidden rows, cost, KV rows and GDN state = the plain model; every shape change
    re-records), VulkanSpec.ReplayedVerifyStepsAreBitwiseThePlainSpeculator (the per-depth Speculator, host and
    device hidden, k = 1 and 3, 48 tokens: tokens, drafts, per-tick StepCost, final state; every verify through
    the kept recording, at least half replayed), and ReplayedDecodeStepsAreBitwiseThePlainForward now also replays
    a want_hidden decode step. 13 hand mutants, 11 killed, 2 equivalent: the rollback-slot key (a recording with
    more slots only writes non-live ring slots; kept as a guard) and the cost swap's row count (the KV delta
    2 * 4 * (len - len_rec) * kv_dim does not depend on it) (~/.cache/halo-loop/q65verify/mutants.py).
    tok/s not measured.
    **Done 2026-12-05, slice 3d-ii-a, the MTP block records in the replay forms (opt-in, under `replay_form`):**
    `mtp_forward` passes its per-step scalars as step-import words like the trunk: each sequence's KV write and
    attention read the start row / history length from a word of its own holding its MTP KV length (an MTP row's
    position is not its KV row: the Speculator drafts at MTP length + 1, so the trunk's first-position word would be
    one off), `replay_rows` = its table's capacity, and RoPE gets `replay_positions` = the batch's largest
    capacity + max(position - length, 0), so every position a later replay under the same block table can see is in
    range (a recording at length 0 / position 1 covers the draft at length 15 / position 16 = the capacity; code-review
    finding: capacity or highest position + 1 alone would not). Same plain fallbacks as the trunk: RoPE past
    `Limits::max_rope_replay_table_bytes`, and KV / attention for a table past 2^31 rows (the length word is int32). The draft chain (`mtp_draft_chain`, the chain half of `mtp_draft_chain_verify`) keeps the plain
    forms (its MTP lengths advance per depth at record time). Bit for bit the plain model:
    BackendLimits.ReplayFormMtpForwardReadsItsOwnLengthWordAndMatchesThePlainModel (a 15-row catch-up, a draft at
    position 16 = the capacity, one that grows the table, a 2-sequence batch of different lengths; argmax bits,
    hidden rows, MTP KV pool, the RoPE range per call; a 17-row RoPE cap keeps the grown-table draft's RoPE plain
    and its KV / attention replayable),
    BackendGateReplay.ReplayFormForwardIsBitIdenticalToLegacy (no plain RoPE / KV / attention is left in the gate
    scenario), and on RADV VulkanSpec.ReplayFormForwardsAreBitwiseThePlainForms (its per-depth runs now draft
    through the replay-form MTP block). 8 hand mutants all killed (~/.cache/halo-loop/q65mtpform/mutants.py).
    Also fixed: BackendLimits.ReplayDecodeOnTheCpuRecordsEveryStepAndMatchesThePlainModel still counted the
    want_hidden decode step as not kept, which slice 3d-i changed (recorded 24 vs 23; it runs only with the tiny
    models, `HALO_REF_DIR`). Nothing replays an MTP forward yet; tok/s not measured (default path unchanged).
    **Done 2026-12-05, slice 3d-ii-b, the MTP draft steps replay (opt-in, per-depth drafting):** under
    `Qwen35Options::replay_decode` (`HALO_REPLAY_DECODE=1`) `mtp_forward` keeps two more recordings beside the trunk's
    (draft and verify alternate every tick): slot 0 for one-row steps (draft depth >= 2, or depth 1 with an empty
    catch-up queue), slot 1 for the longer depth-1 catch-up + draft, so the depths of one tick don't evict each other.
    A kept step is one sequence with host hidden rows and the Argmax of one row, no `hidden_device` in or out. The key
    is the MTP SequenceKv (pool storage id, block-table storage and size), the row count, the logit row and
    first_position - MTP KV length; a replay rewrites the token, position, MTP-KV-length and hidden-row words. The
    hidden rows are a step import copied on the device (a staged upload is not read again by a replay), and the
    recording always downloads every row's hidden (no cost), so `want_hidden` is not in the key: the last depth of a
    tick (no hidden) replays the recording of the depths before it. `StepResult::cost` swaps the recorded MTP KV
    length's attention share for the new one's. `ReplayStats::mtp_recorded / mtp_replayed / mtp_kept`,
    `EngineStats::replay_mtp_*`; `Qwen35::drop_mtp_replays()` frees both slots, and the engine calls it at every retire
    and before the Memory fallback resets MTP KVs (the Speculator also calls it before a failed catch-up flush drops
    them), so a recording never outlives the MTP KV it binds (code-review findings: an MTP KV reset before retire,
    and one try around both drops). Not replayed: `HALO_MTP_DEVICE_HIDDEN=1` draft depths (fresh device buffers in and
    out), the fused `HALO_MTP_CHAIN` tick, tree depth 1 (Full logits), batched drafts of several sequences.
    Bit for bit the plain model: VulkanSpec.ReplayedMtpDraftsAreBitwiseThePlainMtpForward (48 steps: tokens and
    hidden rows changing every step, MTP KV rollbacks, two table growths, each key field changed alone, a
    Full-logits step on the plain path; argmax bits, hidden rows, cost, MTP KV rows; a want_hidden-less step replays
    and hands out no hidden; drop_replays / drop_mtp_replays), VulkanSpec.ReplayedVerifyStepsAreBitwiseThePlainSpeculator
    (its host per-depth runs now draft through the kept MTP recordings: drafts, tokens, per-tick cost and state as
    before, some drafts replay), VulkanEngine.ReplayDecodeWithMtpDraftsIsBitwiseThePlainEngineAndDropsTheMtpRecordings
    (k = 2, gate Always: the plain engine's output, drafts replay, `replay_mtp_kept` false after each retire), and
    BackendLimits.ReplayDecodeOnTheCpuRecordsEveryMtpStepAndMatchesThePlainModel (CPU: every kept-shape step records
    and matches). A key change can record twice before replaying: the first re-record allocates the buffers whose
    size changed, and fresh buffers are zero-filled, so that recording is not replayable (the trunk's is the same).
    20 hand mutants, 19 killed, 1 equivalent guard (the recording's forms flag: replay_decode needs replay_form, and the RoPE table cap that would turn a form off is out of reach in the tests) (~/.cache/halo-loop/q65mtpreplay/mutants.py). tok/s not measured.
    **Done 2026-12-05, slice 3e-i, the draft chain in the replay forms (opt-in):** under `Qwen35Options::replay_form`
    `record_chain` (`mtp_draft_chain` and the chain half of `mtp_draft_chain_verify`) gives every depth's rows of a
    sequence its own int32 word holding its MTP KV length at that depth (len0 at depth 1, len0 + n + d - 2 at depth
    d >= 2), all known before recording and imported once for the whole chain (`ChainRec::lens`, depth-major; a step
    import's bytes must not change while it lives, so they are not filled per depth); a recorded depth checks its word
    against the MTP KV length (Error(Api) on a mismatch). The block table is imported once after reserving every
    depth's rows and off = position - length is the same at every depth, so one RoPE range (`ChainRec::replay_positions`
    = largest capacity + max(off, 0)) serves all depths. Same plain fallbacks as record_mtp (RoPE past
    `Limits::max_rope_replay_table_bytes`, KV / attention past 2^31 rows). Bit for bit the plain model:
    BackendLimits.ReplayFormDraftChainReadsPerDepthLengthWordsAndMatchesThePlainModel (a 2-sequence chain of depths
    3 and 2 over one and two blocks, then a 1-row chain; drafts, logit bits, MTP KV lengths and pool; per-depth form
    counts; RoPE range 33; a 17-row RoPE cap keeps only RoPE plain), red on the old code; on RADV
    VulkanSpec.ReplayFormForwardsAreBitwiseThePlainForms's chain variant (fused draft + verify ticks) now drafts through
    the replay-form chain. 5 hand mutants all killed (~/.cache/halo-loop/q65chainform/mutants.py). Nothing replays the
    chain yet; tok/s not measured (default path unchanged).
    **Done 2026-12-05, slice 3e-ii, the fused `HALO_MTP_CHAIN` tick replays (opt-in, `HALO_REPLAY_DECODE=1`):**
    `mtp_draft_chain_verify` keeps one more recording (`Impl::ChainReplay`, under `mtp_replay_mu` since it binds the
    MTP KV too) for one sequence's fused tick: one host-hidden chain step with k >= 1 drafts linked to a verify step of
    the kept trunk shape (k + 1 linear rows, Argmax of every row, hidden optional, recurrent GDN). The key is the
    verify's (`TrunkKey`, now shared with `DecodeReplay`) plus the MTP SequenceKv (pool storage id, block-table storage
    and size after the chain's rows are reserved), the depth-1 row count, k and first_position - MTP KV length on
    entry; a replay rewrites the chain's token, position (depth 1 and every deeper depth), per-depth length and hidden
    words and the verify's token, position and ring live words, commits the chain's n + k - 1 MTP rows, and swaps
    both costs' attention shares (chain: n rows at len0, one row per deeper depth; verify as the decode replay). For
    that, `record_chain` now allocates its id / sequence-id / argmax-result buffers through the Step arena
    (`alloc_bytes`, so a re-record reuses them and zero-fills none) and imports the depth-1 hidden rows of a kept chain
    (`ChainRec::import_hidden`) instead of a staged upload. `Step::drop_spare()` frees the spare buffers a re-record
    did not take back (all three kept recordings; code-review finding: a key change kept the old arena beside the new
    one). `ReplayStats::chain_*`, `EngineStats::replay_chain_*`; `drop_replays()` (trunk or MTP KV) and
    `drop_mtp_replays()` free it. Bit for bit the plain fused tick:
    VulkanSpec.ReplayedFusedTicksAreBitwiseThePlainFusedTickOnEveryRow (48 forward-level ticks: every draft, every
    verify row, hidden, both costs, trunk KV, GDN state and MTP KV; k, the depth-1 row count, want_hidden and the offset
    each change alone after a replayable recording, so a key check that missed one would replay; drop paths),
    VulkanSpec.ReplayedFusedTicksAreBitwiseThePlainChainSpeculator (the chain Speculator, k = 1 and 3, 48 tokens:
    drafts, tokens, per-tick cost, state; every fused tick through the kept recording, at least half replayed) and on
    the CPU Spec.ReplayDecodeKeepsTheOneSequenceFusedTickAndMatchesThePlainModel (records, a two-sequence tick takes
    the plain path). 22 hand mutants, 20 killed, 2 equivalent guards: k in the key (a linked verify has k + 1 rows, so
    the verify key already changes with it) and the MTP block count (same storage with fewer blocks only follows a
    rollback, and the chain reserves its rows before the key check) (~/.cache/halo-loop/q65chainreplay/mutants.py). tok/s not measured
    (`--variants mtp-chain,replay-mtp-chain`, To measure).
    **Done 2026-12-06, slice 3f, the `HALO_MTP_DEVICE_HIDDEN` draft depths replay (opt-in, `HALO_REPLAY_DECODE=1`):**
    every kept MTP recording now copies its last hidden row into one fixed device buffer of the model
    (`Impl::mtp_dev_hidden`, n_embd floats, under `mtp_replay_mu`; `MtpRec::hidden_out`) and hands that buffer out as
    `SeqOutput::hidden_device` when the step sets `want_hidden_device` (the copy costs nothing in `StepCost`, so
    `want_hidden_device` is not in the key, like `want_hidden`), and a third slot keeps the one-row steps whose
    `MtpStep::hidden_device` is that buffer: the recording reads it and writes the next depth's hidden into it in place
    (the stream's hazard tracking puts a barrier between the read and the write). So the depth-1 catch-up + draft
    (host hidden in, device hidden out) replays in slot 0 / 1 and depths 2..k in slot 2, with no fresh buffer per
    depth. A device hidden that is not the model's current buffer (a plain step's fresh one, the caller's own) takes
    the plain path. When a host-hidden kept step would overwrite the buffer while a caller still holds it (more owners
    than the Impl and the recordings that baked it), the model takes a fresh buffer and leaves the old one to its
    holder; every recording holds the buffer it baked (`MtpReplay::dev`, in the key), so those re-record and an old
    buffer never dangles or reappears at a reused address. Contract change under `replay_decode` only: a kept step's
    handed-out device hidden is valid until the next kept MTP step (the per-depth Speculator drops it after the draft
    phase). Bit for bit the plain model: VulkanSpec.ReplayedDeviceHiddenMtpDraftsAreBitwiseThePlainMtpForward (24
    forward-level ticks of k = 3 / 2 device-hidden depths, 1- and 2-row catch-ups, MTP KV rollbacks and table growth:
    every draft token and logit bits, host hidden rows, every handed-out device hidden downloaded, cost, MTP KV; every
    step through a kept recording, most device depths replay and get back the buffer they passed; a held buffer is
    never overwritten; a foreign device hidden takes the plain path) and VulkanSpec.ReplayedVerifyStepsAreBitwiseThePlainSpeculator
    (its device_hidden k = 3 runs now draft every depth through the kept recordings), red on the old code. Hand
    mutants: ~/.cache/halo-loop/q65devhidden/mutants.py. tok/s not measured (`--variants mtp-device-hidden,replay-mtp-device-hidden`, To measure).
    **Done 2026-12-06, slice 3g-i, batched trunk decode / verify steps replay (opt-in, `HALO_REPLAY_DECODE=1`):** the
    kept trunk recording (`Impl::DecodeReplay`) now covers a batch of several sequences as well as one: every
    sequence of linear decode rows (plain decode R = 1 beside MTP verify steps R = k + 1 with rollback slots, Argmax
    of every row in order, hidden rows optional, recurrent GDN) records into one stream, and the next step with the
    same sequences in the same order, each with its recorded `TrunkKey` (pool / GDN storage ids, block-table storage
    and size, ring, rows, rollback slots, want_hidden), rewrites every sequence's token, position and ring live words
    at its recorded r0 and replays; any other batch (another order, size or member, one key field of one sequence)
    re-records. The kept want_hidden rows land in one fixed buffer (batch row r at r * E, sized before any download is
    recorded) and each sequence gets its slice; `StepResult::cost` swaps every sequence's attention share for its new
    history length. A lone sequence's step and a batch keep separate slots (`Impl::decode_replay[2]`), so ticks that
    alternate between them (requests joining and retiring) don't evict each other (code-review finding).
    `drop_replays(kv)` frees every recording that binds that sequence (the engine's retire). The
    fused chain tick and the MTP draft steps stay one-sequence. Bit for bit the plain model:
    VulkanSpec.ReplayedBatchedDecodeStepsAreBitwiseThePlainForward (73 batched steps of [plain decode, R = 3 verify
    with hidden] with cycling rollbacks and table growth; the order, one sequence's want_hidden, row count and
    rollback slots and a third member each change alone and re-record, the third member stays 3 steps so the batch
    that drops it meets a replayable recording of more sequences; every row's argmax bits, every sequence's hidden
    rows, cost, final KV / GDN of all three; the repeated batch replays; then 16 ticks alternating a lone sequence 2
    and the batch [1, 0] replay their own recordings; drop_replays of the lone sequence keeps the batch's, of the
    batch's second member frees it),
    red on the old code. Hand mutants: ~/.cache/halo-loop/q65batch/mutants.py. tok/s not
    measured (concurrent requests with `HALO_REPLAY_DECODE=1`, To measure).
    **Done 2026-12-06, slice 3g-ii, batched MTP draft steps replay (opt-in, `HALO_REPLAY_DECODE=1`):** the
    per-depth Speculator's batched drafts (several sequences in one `mtp_forward`, each with host hidden rows in, no
    device hidden out and the Argmax of one row: the depth-1 catch-up + draft and every deeper host-hidden depth) keep
    one recording in two more MTP slots (`Impl::mtp_replay[3]`: every member one row, the deeper depths; `[4]`: some
    member brings a catch-up of several rows, depth 1; code-review finding: one shared slot made a tick's depths evict
    each other), beside the lone sequence's slots 0..2, so a tick whose batch shrinks to one sequence evicts neither. `Impl::MtpReplay` now keys per sequence (`MtpKey`: MTP SequenceKv,
    pool storage id, block-table storage and size, rows, logit row, first_position - length, in batch order; the
    device hidden buffer stays one per recording), and a replay rewrites every sequence's token, position, MTP KV
    length and hidden-row words at its recorded r0, hands each sequence its argmax word and hidden slice and swaps
    every sequence's attention share in `StepResult::cost`. `record_mtp`'s kept hidden rows land in one fixed buffer
    (row r at r * E, sized before any download is recorded, as the trunk's). `drop_replays(kv)` frees every MTP slot
    that binds that KV. A batch with a Full-logits member (tree drafts), a forced-draft flush (LogitsMode::None) or a
    device hidden in or out (`HALO_MTP_DEVICE_HIDDEN`: one fixed buffer can't serve several sequences) takes the plain
    path. Bit for bit the plain model: VulkanSpec.ReplayedBatchedMtpDraftsAreBitwiseThePlainMtpForward (72 batched
    steps: the order, one member's row count, logit row and first_position - length and the batch size both ways
    each change alone after a replayable step and re-record; want_hidden off replays; Full / device-hidden-out
    members take the plain path; tokens, hidden rows, rollbacks and table growth every step; every member's argmax
    bits, hidden rows, cost, final MTP KV of all three; then 16 ticks alternating a lone draft and the batch replay
    their own recordings; drop_replays of the lone sequence keeps the batch's, of the batch's second member frees it),
    red on the old code (106 failures). Hand mutants: ~/.cache/halo-loop/q65mtpbatch/mutants.py. tok/s not measured
    (concurrent requests with `HALO_REPLAY_DECODE=1`, To measure).
    **Done 2026-12-06, slice 3g-iii, batched fused chain ticks replay (opt-in, `HALO_REPLAY_DECODE=1`):** the kept
    fused-tick recording (`Impl::ChainReplay`) now covers a batch of several sequences as well as one: every chain step
    i (host hidden, k >= 1) linked to verify step i (`chain_of` the identity; anything else, e.g. a sequence that
    drafts nothing this tick, takes the plain path), the verify steps of the kept trunk shape. The key is per sequence
    (`ChainReplay::SeqKey`: the verify's `TrunkKey` plus the MTP SequenceKv, pool storage id, block-table storage and
    size after the chain's rows are reserved, depth-1 rows, k, first_position - MTP length, in batch order); a replay
    rewrites every sequence's depth-1 token / position / hidden words at its r0, every depth's length words
    (depth-major), the deeper depths' position words per participant and every verify sequence's token / position /
    live words, hands each sequence its drafts, verify rows and hidden slice and swaps every sequence's chain and
    verify attention shares in both costs. One slot, not a lone/batch pair: the engine drops it at every retire
    (`drop_mtp_replays`), so a lone and a batched tick only meet across a join and a second slot would only hold
    buffers (code-review finding). `drop_replays(kv)` frees it when any member's trunk or MTP KV is that KV. Bit for
    bit the plain fused tick: VulkanSpec.ReplayedBatchedFusedTicksAreBitwiseThePlainFusedTickOnEveryRow (54 batched
    ticks: one member's offset, a member swapped, one member's k, the order, one member's want_hidden, a third member
    joining and leaving and one member's 2-row catch-up each change alone after a replayable recording and re-record;
    then 16 ticks alternating a lone sequence and a batch; a reversed `chain_of` tick takes the plain path; every
    draft and verify row's bits, hidden rows, both costs, every sequence's trunk KV / GDN / MTP KV; drop paths) and on
    the CPU Spec.ReplayDecodeKeepsTheFusedTickOfOneOrSeveralSequencesAndMatchesThePlainModel, red on the old code (94
    GPU + 2 CPU failures). Hand mutants: 24, 22 killed; 2 survive: an equivalent guard (the forms check of members after the first, false only past int32 KV capacity) and the error-path truncation of every member (needs an exception mid-replay) (~/.cache/loop-tmp/q65chainbatch/mutants.py). tok/s not measured
    (concurrent requests with `HALO_MTP_CHAIN=1` + `HALO_REPLAY_DECODE=1`, To measure).
    **Done 2026-12-06, the batched replays through the engine:** the forward-level tests above drive batches
    directly, so nothing showed that the engine's real batched ticks reach the kept batch recordings. `TickInfo` now
    reports each tick's share of the replay counters (`replay_recorded` / `replay_replayed`, `replay_mtp_*`,
    `replay_chain_*`), and `CpuEngineOptions::mtp_chain` sets `SpecConfig::chain` per engine (nullopt = HALO_MTP_CHAIN).
    VulkanEngine.ReplayDecodeReplaysTheBatchedTicksOfTwoOverlappingRequests submits request B (24 tokens) from request
    A's (96 tokens) first token callback, for plain decode, per-depth MTP k = 2 and HALO_MTP_CHAIN k = 2: both outputs
    bit for bit the plain engine's, every decode tick (lone or batched) goes through the kept recordings (one trunk step
    and max_draft MTP steps, or one fused tick), and at least half of the batched ticks' forwards replay (on RADV when
    written: 19 of 23 trunk, 41 of 46 MTP, 15 of 23 fused). Hand mutants (each kind's batches sent down the plain path,
    the option ignored, the tick counters unreported) all fail it (~/.cache/halo-loop/q65overlap/mutants.py). The fused
    tick records twice per 16 tokens even alone (trunk and MTP block tables grow on different ticks, and the
    re-record after a key change allocates zero-filled buffers, so the next tick records once more): 8 of the 23
    batched fused ticks recorded (To measure: whether that host time matters).
    **Done 2026-12-06, the trunk hidden on the device, model side (slice 1 of "keep the MTP hidden state on the
    device" above):** `SeqStep::want_hidden_device` keeps every row of a trunk step's output-normed hidden in a fresh
    device Buffer (`SeqOutput::hidden_device`, rows x n_embd, one D2D copy recorded into the forward, no download), and
    `MtpStep::hidden_device` now takes several rows (a buffer of >= rows x n_embd; `mtp_draft_chain*` still one row).
    Neither goes through a replay_decode recording: a trunk step with it takes the plain path (`decode_replay_shape`,
    so the whole batch and a fused tick's verify do), and so does an MTP step with several device rows.
    VulkanSpec.TrunkDeviceHiddenRowsFeedTheMtpBitwiseLikeTheHostRows: a 9-row prompt, one-row decode steps, 3-row
    verify-shaped steps and a 2-sequence batch (3 + 2 rows) fed through the device rows on a replay_decode model equal
    the plain model fed through the host rows bit for bit (device rows = host rows, trunk and MTP argmax tokens and
    logit bits, MTP hidden rows and cost, trunk and MTP KV), no kept recording is touched, a too-small buffer is
    refused. Hand mutants (one row copied, the last row copied, batch row offsets dropped on either side, device steps
    allowed to replay) all fail it; the relaxed size check survives because the backend's copy bounds check still
    refuses the step (~/.cache/halo-loop/q65trunkdev/mutants.py). The Speculator does not use it yet (tok/s not measured).
    **Done 2026-12-06, the kept trunk recordings keep the device hidden rows (slice 2, the caveat above):** under
    replay_decode a kept trunk step (one sequence or a batch) with `SeqStep::want_hidden_device` copies each
    sequence's rows into a fixed device buffer of the recording (`DecodeReplay::hidden_dev`, rows x n_embd per
    sequence), handed out as `SeqOutput::hidden_device` and written again by the next replay; `want_hidden_device` is
    part of the key (`TrunkKey`). A buffer a caller still holds (its shared_ptr) is never written: that step records
    into a fresh one and the next step records again (a fresh buffer's first recording zero-fills it), so the
    Speculator must drop it once the MTP has read it, before the next verify. The fused tick's verify with it still takes the plain
    path (`chain_replay_shape`: the chain recording has no such buffer). VulkanSpec.ReplayDecodeKeepsTheTrunkDeviceHiddenRowsInAFixedBufferPerSequence:
    one-row decode steps, 3-row verify-shaped steps (rollback slots) and a 2-sequence batch on a replay_decode model
    hand out device rows bit for bit the plain model's host rows, argmax tokens and logit bits equal, the same buffer
    again once dropped, at least half of each repeated shape replays (red on the old code: 0 replays), a
    want_hidden_device change re-records, a held buffer gets a fresh one and keeps its rows; trunk KVs equal.
    ReplayedFusedTicksAreBitwiseThePlainFusedTickOnEveryRow adds 3 fused ticks whose verify keeps device rows: plain
    path, rows equal. Hand mutants 8, 7 killed; the survivor (not freeing a batch index's buffer when that index stops
    wanting one) only changes VRAM (~/.cache/loop-tmp/q65trunkrep/mutants.py). tok/s not measured (nothing uses it yet).
    **Done 2026-12-06, the Speculator side, part 1 (the depth-1 catch-up reads the trunk's device rows):**
    `SpecConfig::trunk_device_hidden` (nullopt = `HALO_MTP_TRUNK_DEVICE_HIDDEN` when set, else
    `device_hidden && !model.replay_decode()`, so `HALO_MTP_DEVICE_HIDDEN=1` turns it on unless decode steps replay;
    per-depth drafting only, chained drafting never uses it) makes a decode
    verify that drafted set `SeqStep::want_hidden_device`; commit() hands the buffer to the sequence
    (`SequenceState::hidden_device`, with the row count, trunk length and MTP KV length it covers) when the MTP was
    flushed and no runner-up was kept, since then the queue + `last_hidden` are exactly the verify's first n_keep rows.
    The next tick's depth-1 catch-up reads them as a several-row `MtpStep::hidden_device` (no upload) when all three
    still match, and every sequence's buffer leaves its state in the draft phase (read or dropped), so a
    replay_decode model's kept trunk recording still replays the verify. The host rows are still downloaded
    (checkpoints, the prefix cache and every fallback read them). `Metrics::trunk_device_rows` counts the rows read
    (at commit: an aborted tick counts none; its rows are then uploaded again on the retry).
    VulkanSpec.TrunkDeviceHiddenFeedsTheNextCatchUpBitwiseLikeTheHostRows: p0-p2, k = 1..3, real drafts (one-row
    catch-ups) and forced drafts equal to plain greedy (all accepted: up to k + 1 device rows), with and without
    device_hidden depths, in lockstep with the host-row Speculator: drafts, tokens, trunk KV, GDN, carried hidden and
    MTP KV bit for bit, and exactly the previous verify's kept rows counted per tick.
    VulkanSpec.TrunkDeviceHiddenUnderReplayDecodeStillReplaysTheVerify: forced on under replay_decode, most verify
    steps still replay and the outputs equal the plain model's. Hand mutants 6/6 killed (never read, buffer held into
    the verify, stale length, host rows passed too, verify keeps none, rows = fed rows;
    ~/.cache/halo-loop/q65spec/mutants.py). tok/s not measured (To measure).
    **Done 2026-12-06, the Speculator side, part 2 (a whole-prompt prefill keeps its rows on the device too):** a
    greedy prefill of a whole prompt in one step (`len0 == 0`, `want_output`, the gate open) whose MTP queue stays
    below `mtp_flush_rows` (rows <= 64 by default) sets `want_hidden_device`, and commit() hands the buffer to the
    sequence (`Tick::Seq::keep_dev`: build_verify's decision, the one condition), so the first decode tick's depth-1
    catch-up reads the prompt's rows from the device instead of uploading them. Chunked prompts (an unfinished chunk:
    the next chunk queues its last_hidden first), longer prompts (flushed from the host rows right after the tick)
    and non-greedy prefills keep only the host rows, so the VRAM cost is at most 64 x n_embd x 4 bytes per prompt.
    The engine's real prompts are mostly longer than 64 tokens: this helps short prompts only (To measure).
    VulkanSpec.TrunkDeviceHiddenFeedsTheNextCatchUpBitwiseLikeTheHostRows now covers the 4-row p1 prompt (device
    rows = prompt rows, read by the first tick) and the 150-row p0/p2 (none);
    VulkanSpec.TrunkDeviceHiddenKeepsAPrefillOnlyWhenItsRowsAreTheNextBlock (named ...KeepsOnlyAShortWholePromptPrefill then): one chunk below / one row below / at the flush
    threshold, two chunks, non-greedy, each in lockstep with the host-row Speculator bit for bit. Hand mutants 7/7
    killed (~/.cache/halo-loop/q65prefill/mutants.py). tok/s not measured (To measure).
    **Done 2026-12-06, the Speculator side, part 3 (a long first prefill chunk flushes from the device):** a
    sequence's first prefill chunk (`len0 == 0`, greedy or not, last chunk or not) whose MTP queue reaches
    `mtp_flush_rows` keeps its rows on the device too, up to `kDeviceFlushChunks` (4) x `mtp_flush_rows` rows (VRAM
    bound: 256 x n_embd floats by default, the engine's default `prefill_chunk`), and `flush_mtp` (step()'s flush
    right after the tick) feeds the queue, the buffer's first rows, as a several-row `MtpStep::hidden_device`
    instead of uploading `mtp_queue_hidden`. flush_mtp reads any kept buffer only while its rows / length / MTP KV
    length still match (a decode verify's kept rows too, when the engine's `cache_retired` flushes a retiring
    sequence) and drops it either way; `Metrics::trunk_device_flush_rows` counts the rows read. Later chunks (their
    queue starts with the previous chunk's last_hidden) and longer chunks keep flushing from the host rows.
    VulkanSpec.TrunkDeviceHiddenFlushesALongFirstPrefillChunkFromTheDeviceRows: one chunk over / at the threshold /
    one row below it, non-greedy, two chunks (the second below or over the threshold), a first chunk of exactly the
    threshold's rows, over and exactly at the VRAM cap, each in lockstep with the host-row Speculator (MTP KV after the
    prefill, decode, final state bit for bit); a direct flush with each bookkeeping field stale reads the host rows;
    a decode verify's kept rows flush from the device. Hand mutants 12/12 killed
    (~/.cache/halo-loop/q65flush/mutants.py). tok/s not measured (To measure).
    **Done 2026-12-06, slice 3h (the device-row catch-up replays under replay_decode):** a lone MTP step (Argmax of one
    row) whose `MtpStep::hidden_device` is any buffer but the model's own fixed one, one row or several (the
    depth-1 catch-up reading the kept trunk recording's rows, which that recording rewrites in place every verify),
    keeps a sixth MTP recording (slot 5), keyed like slot 1 plus that buffer, held weakly: a strong hold would make
    the trunk recording see its buffer as held and re-record every verify. The same live buffer with the same key
    replays over its current contents; another buffer, or one at a freed one's address (the allocator does hand the
    next same-size buffer out there), re-records. An older fixed MTP buffer that a recording still bakes in keeps the
    plain path, so it cannot evict the catch-up's recording. `SpecConfig::trunk_device_hidden`'s nullopt now follows
    `device_hidden` under replay_decode too, but there only a tick of one sequence keeps device rows: a batched
    depth-1 draft with device rows would take the plain path instead of slot 4's batch recording.
    VulkanSpec.ReplayedForeignDeviceRowsAreKeyedOnTheirLiveBuffer (replay / re-record per key change, bitwise the
    plain model fed the host rows; the old-baked-buffer case), VulkanSpec.TrunkDeviceHiddenUnderReplayDecodeStillReplaysTheVerify
    (nullopt on; every draft depth through a kept recording, most k = 1 catch-ups replay, most verifies still
    replay), VulkanSpec.TrunkDeviceHiddenUnderReplayDecodeKeepsHostRowsInBatchedTicks (no device rows after the
    first batched tick, batched depth-1 drafts replay, bitwise the host-row Speculator); the two older tests that
    pinned the plain path now pin slot 5. Hand mutants 8/8 killed (~/.cache/halo-loop/q65s3h/mutants.py).
    `scripts/bench_decode.py` gains `replay-mtp-device-hidden-host-trunk`. tok/s not measured (To measure).
    **Next slice:** drop the host download where nothing needs it: carry `last_hidden` / the queue as device rows
    only, downloading for checkpoints and the engine's prefix cache on demand (engine.cpp's `c.last_hidden` copies).
    The download is a recorded copy plus a ~20 KiB memcpy per row with no extra fence (checked 2026-11-17), while
    every fallback that then needs the host rows would pay a staged download with its own transfer fence: measure
    the To-measure entries above before coding it. Also open: the device-hidden depths of a batch (one fixed buffer
    per batch row) if 3g-ii's measurement says batched drafting is worth it.
### 5. More tokens per tick
- Once step 1 makes R=4-8 nearly free, try `--mtp-draft 3` and measure. The profit gate already exists in `speculative.cpp`.
- **Tree verification** (implemented, `HALO_MTP_TREE=1`): the top-2 at draft depth 1 verified as a small tree in one forward, through `attention_tree.comp` and a GDN leaf slot. Correctness is GPU-verified (status table); First idle-GPU sweep (2026-11-17, below): 67.6% of drafts accepted vs 61.4%, but 13.92 vs 15.91 tok/s (-12.5%) on the story prompt.
- Target: 2.1 → ~2.6-3 tokens per tick.

### 6. Kernel fusion (small ops, ~−2-3 ms/tick)
- **FFN:** fuse gate+up+SwiGLU. Either use a dual-matrix gemv that writes `silu(g)*u` directly, or concatenate the weights at load when their quant types match (`qwen35.cpp:467-473`). **Done 2026-12-03:** with `HALO_FUSE_GEMV=ffn` on Vulkan (tree reduction, i.e. `HALO_SUBGROUP_REDUCE` off: `Limits::gemv_swiglu`), the fused gate|up gemv stores silu(gate) * up itself (`GemvArgs::swiglu`, `matvec_<type>_swiglu` for all 9 gemv types, `common/matvec_swiglu.glsl`): one workgroup per output row runs the type's row body for W rows r and r + n_ff and keeps both sums in shared memory (`HALO_TREE_STORE` hook of `matvec_tree_reduce.glsl`), so decode and MTP-verify forwards drop the swiglu dispatch and the [R, 2 n_ff] intermediate write + read (64 layers on the 27B). Prefill forwards (`SeqStep::prefill`, may take the coopmat GEMM) keep gemv + swiglu, and so does a gate|up weight larger than one binding (`Limits::max_gemv_swiglu_bytes`: the epilogue cannot split W into row slabs; VulkanSpec.FusedGateUpOverTheBindingLimitKeepsGemvThenSwiglu). Bit for bit gemv then swiglu for every type, n_vec 1 / 3 / 9, offset and strided y (VkHead.GemvSwiglu*), and model-level through VulkanSpec.FusedProjectionsAreBitwiseTheSeparateGemvs (`FusedProjections::ffn_swiglu`); hand mutants (halves swapped, up row = gate row, half index ignored) fail both. The shared F32 / Q8_0 body's accumulators are now `precise`: inlined twice, its batched form was contracted into fma differently from the plain build (last-bit differences); this also changes the plain F32 / Q8_0 gemv's last bits (no fma contraction of `acc += w * x` any more) and its speed is not measured. tok/s not measured (GPU busy).
- **GDN projections:**
  - merge the `beta` and `alpha` q8_0 gemvs, which are tiny (48×5120), latency-bound and ~1900 dispatches per run, into one dispatch;
  - fold `gdn_gates` into that dispatch's epilogue. **Done (2026-11-17):** with `HALO_FUSE_GEMV=ba` on Vulkan and F32 / Q8_0 beta|alpha weights (the 27B's are Q8_0), the fused gemv stores sigmoid(b) and ssm_a * softplus(a + dt_bias) itself (`GemvArgs::gates`, `matvec_{f32,q8_0}_gates`), so the 48 GDN layers drop their `gdn_gates` dispatch (~48 of ~400 per forward). tok/s not measured (GPU busy).
- **Attention:** merge the q/k/v gemvs into one dispatch.

### 7. Separate track: prefill and TTFT
- Prefill uses matvec loops and is ~10× slower than llama HIP (140 t/s). Add a real tiled matmul using `VK_KHR_cooperative_matrix` (WMMA on gfx1151) for R > 8. Speed up `gated_delta_rule_chunked` (1.2 ms per layer).
  **GEMM type coverage done 2026-12-03:** `matmul_cm_<type>` (opt-in `HALO_COOPMAT=1`) covered only Q4_K / Q5_K / Q6_K,
  so a 27B prefill still ran its IQ4_XS / IQ4_NL / Q3_K / IQ3_S layer gemvs as the fp32 matvec. It now covers every
  SWAR-main type (`matmul_cm_{iq4_xs,iq4_nl,q3_k,iq3_s}`, same body `common/matmul_cm_main.glsl`; IQ3_S's shared grid is
  filled by `HALO_DEQUANT_SETUP` before the subgroup early returns). VkHead.CoopmatGemm* holds all 7 types to the
  fp16-product bound and VkHead.CoopmatOnlyReplacesSwarQuantGemvsOverEightVectors keeps F32 / Q8_0 and decode / verify
  bitwise the matvec; hand mutants (old 3-type gate, no IQ3_S grid setup) fail them. IQ4_XS / IQ4_NL stage their
  16 KVALUES in shared memory there (`HALO_DQ_KV_SHARED`), as their matvecs do. Model level: tiny-iq4_xs now runs all
  its IQ4_XS / IQ4_NL gemvs as the GEMM and stays at 2.9e-3 relative L2 of the CPU forward (tau_cm 1e-2); Q3_K and
  IQ3_S are kernel-gated only (no tiny model of those types). Prefill t/s not measured.
  **`gated_delta_rule_chunked` state passes 2026-12-13:** steps 4 (v_new) and 5 (q @ S) read the owned state column
  once per row instead of twice (one fused i loop, two accumulators in their old order), and the chunk-start / output /
  slot region bases are computed once per chunk / slot instead of per state element (ring mode paid an integer modulo
  per load and store). Bit-identical: an A/B dump of out, state and slots over VkChunkedGdn.* and
  VkGdn.RingFormMatchesSlotFormBitwise (real dims, WG 32 / 100, cs 1-64, two-chunk ring, slots) matches the old shader
  byte for byte; 6 hand mutants (ring start slot, q @ S from kcd, slot base without the head, output = input
  region, later chunks reading the input, attention without its own row) fail those tests. Prefill t/s not measured.
  **Shared kcd / q rows 2026-12-13:** the step 4/5 pass now runs row by row across the workgroup: each row's kcd row
  and scaled q row (q_a exp(gc_a), the same precise product) are staged once in shared memory (the step 1 `sk` / `sq`
  arrays, so no new shared memory), and every column reads them from there instead of reading both from the
  workspace and recomputing the product per state element (2 x d_k workspace loads per (row, column) became 2 x d_k
  per row, at the cost of two workgroup barriers and one staging pass per row; whether that nets a speedup is the
  To measure item). Bit-identical: the out / state / slot dump over VkChunkedGdn.* + VkGdn.* matches the old shader byte for
  byte (old dump reproducible 2/2); 6 hand mutants (kcd staged from q, q unscaled, row 0 staged, half the row staged,
  v_new from q, exp of row 0) fail those tests. Prefill t/s not measured.
  **Shared attention row 2026-12-13:** the same staging pass also copies row a's attn[a][0..a] into a 64-float shared
  array (`sat`, host shared-memory check counts it), so step 5's attention sum reads shared memory instead of
  a + 1 workspace loads per column; no extra barrier. Bit-identical: the out / state / slot dump over
  VkChunkedGdn.* + VkGdn.* matches the old shader byte for byte (md5 as the previous slice's); 5 hand mutants
  (row 0 staged, b < a, staged from ut, no workgroup stride, sat[0] read) fail those tests. Prefill t/s not measured.
  **Shared weighted keys in step 6, 2026-12-13:** the chunk-end state / rollback-slot pass used to reload k_b[i] and
  recompute k_b[i] exp(gc_a - gc_b) for every state column (d_v-fold redundant loads and multiplies). It now runs row
  by row across the workgroup: for each group of 32 state rows the workgroup stages the (a + 1) x 32 products once in
  shared memory (`skw`, 8 KiB at the 64-row chunk cap; the host shared-memory check counts it), and each column reads
  them from there, one barrier pair per group (8 per written row at d_k 128). The per-element tiles of 8 and the
  b = 0..a order are unchanged. Bit-identical: the out / state / slot dump over VkChunkedGdn.* + VkGdn.* matches the
  old shader byte for byte (md5 as the previous slice's); 10 hand mutants (keys of group 0, decay of row 0, no decay,
  b < a staged, no workgroup stride, b = 0 read, tile 0 read, partial group read past d_k, one tile per group, second
  barrier dropped) fail those tests (~/.cache/halo-loop/gdnk/mutants.py). Only rows that write a slot or the final
  state pay the barriers; auto mode takes the chunked form only without state slots (one written row per chunk).
  Prefill t/s not measured.
  **Shared ut row in step 3, 2026-12-13:** the forward substitution read ut[a][b] from the workspace once per value
  column and once per key index (d_v + d_k loads of the same a coefficients per row). The workgroup now stages row a's
  ut[a][0..a) once in shared memory (the `sat` row array, free until the step 4/5 pass, so no new shared memory), one
  barrier pair per row (row 0 has no terms and skips it). Same values and b order: the out / state / slot dump over
  VkChunkedGdn.* + VkGdn.* matches the old shader byte for byte (md5 as the previous slice's); 7 hand mutants (row 0
  staged, staged from attn, one term short, no workgroup stride, sat[0] read in either loop, reversed b) fail those
  tests (~/.cache/halo-loop/gdnu/mutants.py); dropping the second barrier survives (a cross-subgroup race the tests
  can't force). Whether the barrier pair costs more than the saved loads at small heads is the To measure item.
  Prefill t/s not measured.
  **One pass over k_b for ut and attn in step 2, 2026-12-14:** below the diagonal, ut[a][b] = kb_a . k_b and
  attn[a][b] = q_a . k_b each loaded the same k_b row from the workspace. `dot8x2` now computes both dots in one
  pass (each k element loaded once, 3 x d_k loads per pair instead of 4 x d_k); the diagonal (attn only) keeps
  `dot8`. Each sum keeps its own 8 lane accumulators, lane order and tail: the out / state / slot dump over
  VkChunkedGdn.* + VkGdn.* matches the old shader byte for byte (md5 as the previous slice's). New case d_k = 13
  (every other case had d_k a multiple of 8, so no test reached the dots' scalar tail; dropping either tail now
  fails it); 7/9 hand mutants fail the tests (~/.cache/halo-loop/gdnd/mutants.py), the 2 survivors (lane-0-only
  and a reordered lane sum) only reorder rounding inside the CPU tolerance and are caught by the A/B dump. Staging
  K rows in shared memory (the rest of the step 2 idea) still needs tiling: 64 x 256 floats don't fit beside sdec.
  Prefill t/s not measured.
  **Shared K rows in step 2, 2026-12-14:** every (a, b) pair read the k_b row from the workspace. The workgroup now
  stages the chunk's K rows in groups of 2048 / d_k rows (16 at d_k 128, 8 at 256) in step 6's weighted-key array
  (`skw`, free until step 6: no new shared memory) and computes the pairs of each group, so the dots read k_b from
  shared memory; one barrier pair per group (the first group reuses step 1's). Same values and lane order: the out /
  state / slot dump over VkChunkedGdn.* + VkGdn.* matches the old shader byte for byte, including two new cases
  (d_k 256 with five full groups and a partial one, d_k 200 whose groups don't fill the array). The chunked form now
  caps d_k at 2048 (one K row in `skw`; the host refuses more, and the shader returns before looping if it gets it).
  8/10 hand mutants fail the tests (~/.cache/halo-loop/gdnt/mutants.py); survivors: dropping the second barrier (a
  cross-subgroup race the tests can't force) and staging krows instead of nb rows (equivalent: unread rows).
  Prefill t/s not measured.
  **Step 1's L2 norms in row groups, 2026-12-14:** step 1 ran one full tree reduction per row (with WG 128, 9
  workgroup barriers per row, 576 per 64-row chunk). It now reduces RG = 4096 / (2 WG) rows at a time (16 at WG 128):
  each row's q and k partials sit side by side in the decay table `sdec` (free until step 2, so `red_q` / `red_k`
  are gone and the chunked form needs 2 WG floats less shared memory), and one set of barriers serves the whole
  group (36 per chunk at WG 128). Without qk_l2norm nothing is reduced and step 1 has no barriers at all. Each row
  keeps its per-thread partial order and tree order, so the out / state / slot dump over VkChunkedGdn.* + VkGdn.*
  matches the old shader byte for byte, including new WorkgroupSizes cases at WG 1024 (2-row groups) and without L2 at
  WG 32 / 100 / 1024. The chunked form now refuses WG > 2048 (one row's partials must fit; above every current
  device's limit). 8/9 hand mutants fail the tests (~/.cache/halo-loop/gdnr/mutants.py); dropping the group's first
  barrier survives (a cross-subgroup race the tests can't force). Prefill t/s not measured.
- This matters for agent and long-context workloads, but it doesn't affect decode tok/s.

## Additions from exllamav2 (turboderp-org/exllamav2)

What exllamav2 does, and whether each idea transfers to HALO:
- **What transfers:** a KV cache stored in Q4 or Q8 instead of fp16 (the README says Q4 "performs better" than FP8), mixed-bitrate quantization (EXL2, 2-8 bpw), fused projection and MLP kernels, weights reordered into a GPU-friendly layout at load time, and speculative decoding (a draft model or n-gram lookup) in its dynamic generator.
- **What HALO already has:** dynamic batching and prefix-cache deduplication, through its paged KV cache with copy-on-write.

### 8. Repack weights into a kernel-friendly layout at load (~5-10% on trunk matvecs)
- exllama shuffles its quantized weights once at load so the kernels can do aligned 128-bit loads and unpack in bulk.
- **For HALO:** at upload (`make_mat` in `qwen35.cpp:153-165`), split the GGUF Q5_K, Q6_K and IQ4_XS blocks (176, 210 and 136 B) into separate 16-byte-aligned planes: `qs`, `qh`, `scales` and `d`.
  - The SWAR mains can then use `uvec4` loads.
  - This removes the funnel-shift path Q6_K currently needs for its 210 B blocks.
- **Target:** take the matvecs from ~200 GB/s toward llama.cpp's ~244 GB/s ceiling on this machine.
- **Pairs with step 1:** repack while rewriting the batched path.
- **Implemented (opt-in; first idle-GPU sweep 2026-11-17: 16.11 vs 15.91 tok/s, +1.3%, within one-run noise):** `HALO_REPACK=1` repacks the `make_mat` Mats (Q5_K/Q6_K/IQ4_XS, Vulkan only) with `tensor::gemv_repack` (`include/halo/tensor/repack.h` documents the plane layouts) and gemv runs them as Vulkan gemv variant `backend::kGemvRepacked` (shaders `matvec_{q5_k,q6_k,iq4_xs}_rp`; same apply/reduction expression as the raw kernels). Fused-projection buffers (`HALO_FUSE_GEMV`) and tables stay raw. Kernel bitwise gate vs the raw kernels: done on RADV 2026-11-14 (VkHead.GemvRepacked*). Model-level check: done on RADV 2026-11-14 (VulkanRepack.*: `Qwen35Options::repack` overrides the env, `Qwen35::repacked_mats()` reports what loaded). Still to do: a decode measurement on an idle GPU.

### 9. Quantized KV cache: fp16, then Q8 or Q4 with group scales
- HALO stores KV in **fp32**, 64 KiB per token.
- **Why it matters:**
  - it limits context, because of the 4 GiB single-buffer cap that triggers the ctx clamp in `6c19ef4`;
  - at long context, attention reads KV every token: at 32k context that is about 2 GiB per token, ≈10 ms.
- **Path:**
  - store KV as fp16 first (2× smaller);
  - then Q8 or Q4 with per-32 group scales, the way exllama does it (4-8× smaller);
  - `kv_write.comp` quantizes on write, and `attention.comp` dequantizes on read.
- **Gate:** accuracy against the CPU golden tests, with a stated tolerance.
- **Payoff:** mostly for agent and long-context workloads. It also removes the context clamp.

### 10. Fuse the norm into the matvec prologue
- This is the exllama-style fused-kernel idea taken one step further than step 6.
- A gemv whose input is `rms_norm(x)*w` would compute the row's RMS itself and apply `w` as it loads x. The separate `xn` write and read, and one dispatch per norm, disappear.
- **Where:** `add_rms_norm` → gemv in `decoder_layer` (`qwen35.cpp:477-486`).

### 11. N-gram / prompt-lookup drafts alongside MTP
- exllamav2's dynamic generator does speculative decoding. The general technique is to find a matching n-gram in the prompt or earlier output and propose the tokens that followed it, at no model cost.
- Agent and code-editing output repeats long spans of the context.
- **Plan:**
  - when an n-gram match exists, propose up to 8 tokens and verify them in one R≤9 forward. This becomes cheap after step 1.
  - otherwise fall back to MTP;
  - greedy output stays identical because the trunk still verifies every token.
- **Where:** `src/speculative/speculative.cpp` (draft source), using the existing profit gate.

### 12. Owner decision: mixed-bitrate quant (the EXL2 idea)
- UD-Q4_K_XL is ≈5.2 bpw (16.34 GiB for 27B params).
- Decode is bandwidth-bound, so fewer bytes mean proportionally more tok/s. A measured per-layer mix averaging ~4.0 bpw would be ~+25%.
- For Qwen3.8 this conflicts with D-014 (the canonical pack) and needs a calibration and quality study. List it as an option, not as planned work.

## Expected result
- Steps 1-4 take the tick from ~129 ms to ~85-90 ms at 2.1 tokens per tick, which is **~24 tok/s**.
- Adding step 5 at ~2.7 tokens per tick gives **~30 tok/s**.
- Steps 8 and 10 add another ~5-10%. Step 11 lifts tokens per tick a lot on repetitive agent and code output. Step 9 matters at long context.
- Plain decode is bounded by weight bandwidth at ~12.5-13 tok/s: 16.5 GB at ~210 GB/s.

## Verification (every step)
1. **Correctness:**
   - run `scripts/build.sh` with `test_vulkan` and the forward differential tests;
   - greedy output must be token-identical with MTP on and off, and must match the CPU reference on the tiny goldens.
2. **Speed:** run the same command before and after each change:
   `build-dev/tools/halo/halo run <model> -p "<13-tok prompt>" --raw --temperature 0 --backend vulkan -n 128 --ctx 4096 --parallel 1`, with and without `--mtp-draft 0`. Baseline: 16.79 / 10.97 tok/s. Since 2026-11-14 the run also prints the request's draft acceptance on stderr (`[halo] drafts A accepted of P proposed (R%)`; with `HALO_NGRAM_DRAFT=1` split into MTP and n-gram acceptance plus hits in lookups, then MTP fallbacks, all per request; `docs/cli.md`), so record the acceptance rate beside tok/s for steps 2, 5 and 11. Only take numbers when `gpu_busy_percent` is near 0 before the run. `scripts/bench_decode.py --halo <build>/tools/halo/halo --model <gguf>` runs this command for the baseline, `--mtp-draft 0`, `--mtp-draft 3` and each flag of steps 1-11 alone (inherited `HALO_*` speed flags stripped), checks `gpu_busy_percent` <= 5 before every run and stops with exit 3 ("not measured") when the GPU is busy (`--wait-idle S` waits up to S seconds per run for it to go idle first, and `--overlap-retries N` reruns a run another process overlapped up to N times, so a sweep beside the model server can catch its quiet gaps; both default 0), fails a bitwise flag whose greedy output differs from the baseline, and writes tok/s, the change vs the baseline and the draft line per variant to `.test-report/bench-decode/summary.md` + `bench-decode.json` (`--variants a,b`; `a+b` runs those flags together, bitwise only if every part is; `--repeat N` for the median; `--workload long-context` (a 6047-token field log, `--ctx 8192`) or `--workload code-edit` (a reply that copies a 430-token source file) instead of the default story prompt).
3. **Attribution:** re-profile with `HALO_VK_OP_TIMINGS` and aggregate by kernel, as in the table above. Also confirm the per-tick wall time and fence count drop. `scripts/op_profile.py summary <file> [--per N]` prints that per-kernel table (dispatches, total ms, avg/max µs, % GPU, matvec share), and `scripts/op_profile.py compare <before> <after> [--per-before N --per-after M]` the per-kernel change between two profiles, largest first, with kernels only one side ran marked new/gone (`--per` = the run's generated tokens, so runs of different lengths compare per token; `--json` for the rows). The fence count comes from the same file: every completed `Stream::wait()` appends a `# wait` line after its dispatches, so `summary` prints the fence waits (and dispatches per wait) and `compare` their change. Staged uploads and downloads (`Buffer::upload`/`download` of a non-host-visible buffer, e.g. weight loads and every `import_host_readonly`; not step 4's `hbuf` round trip, which is stream-recorded, and not a forward's `Step::import_ro` since 2026-11-17, which uses the host-visible `import_step_readonly`) wait on the context's own transfer fence instead, and append one `# transfer <bytes>` line per staging chunk, so `summary` also prints the transfer fences with their bytes and `compare` their change. Profiles from before these markers say "not recorded". Profiling doesn't change a recording's fence count at any length: the 8192 timestamp slots are a ring that each submit split refills from the parts already done (2026-11-17; before, a profiled recording waited for the whole recording every ~4096 dispatches, a host stall production doesn't have). The profile file is appended to: delete it before each run.
4. Commit each step separately, with the before and after tok/s in the message, matching the repo's existing convention.

## Implementation status (written 2026-09-29 compile-checked only; since GPU-verified per row, tok/s in the idle-GPU sweep below)
All new paths are opt-in (env flag, default off) except the `stream.cpp` per-dispatch allocation removal, the fused batched reduction (bitwise-neutral by construction) and, since 2026-12-04, the register-resident GDN decode (`HALO_GDN_REG=0` opts out; bitwise the reference shader on RADV).

| Step | Flag / state |
|---|---|
| 1 batched matvec | shared-tree fusion (default); `HALO_SUBGROUP_REDUCE=1` subgroupAdd + unrolled NV variants (every SWAR-main type: q4_k/q5_k/q6_k/iq4_xs, and iq4_nl/q3_k/iq3_s since 2026-12-03). **GPU-verified 2026-11-14 (RADV):** within the CPU bound for n_vec 1-17; it now also runs the n_vec = 1 chunks, because R=1 on the tree shader and R>1 on subgroupAdd broke the bitwise batch == single contract (MTP verify vs decode); `OpsOptions::subgroup_reduce` overrides the env (VkHead gemv test covers both). Qwen3.8-27B greedy 64 tokens identical with MTP on/off and vs the tree path. tok/s not measured (GPU busy). **All SWAR types (2026-12-03):** the subgroupAdd variants now also cover IQ4_NL, Q3_K and IQ3_S (`matvec_{iq4_nl,q3_k,iq3_s}_sg`, the same -D build of each .comp; the 27B carries 6 / 3 / 1 such tensors, which used to keep the tree under the flag), so `HALO_SUBGROUP_REDUCE=1` now covers every gemv on a SWAR main; F32 / Q8_0 (matvec_quant_main) and the `_rp` / `_normed` / `_gates` shaders keep the tree. VkHead.GemvBatched* holds the CPU bound and batch == single for the new shaders, and VkHead.GemvSubgroupReduceRunsTheSgShaderForEverySwarType proves each type ran its _sg shader (red on the old host type set for the three new types). tok/s not measured (GPU busy) |
| 2 draft head | `HALO_MTP_DRAFT_IDS=<file>` (gathered rows of listed ids, 2026-12-04; see the step 2 text) or `HALO_MTP_DRAFT_VOCAB=32768` (first-N-ids prefix; not a frequency list). **GPU-verified 2026-11-14 (RADV):** on the tiny f32 model (vocab 248320), an Argmax MTP step with N rows (1, 7, V/3, V-1) returns exactly the argmax of the full head's logits over [0, min(N, valid_vocab)) with the same logit value (lowest index on ties), a Full step on the reduced model still scores every row (logits bit for bit the full head's), and N > V clamps to the full head; with N = V/8, speculative decoding drafts only prefix ids (the full head drafted 228 ids outside it), chain and chain + device hidden draft exactly what the per-depth path drafts, and greedy tokens and trunk KV / GDN / hidden / MTP KV equal plain decoding for k = 1..3 on p0-p2 (VulkanSpec.ReducedDraftVocab*). `Qwen35Options::mtp_draft_vocab` overrides the env per instance and `Qwen35::mtp_draft_vocab()` reports the effective rows. Acceptance rate vs the full head on the 27B and tok/s not measured (GPU busy) |
| 3 GDN decode | `HALO_GDN_DV_TILE=32`; `HALO_GDN_REG=1` register-resident state kernel (d_k <= 128; the default since 2026-12-04, `HALO_GDN_REG=0` = reference shader). **GPU-verified 2026-11-14 (RADV):** both (and combined, incl. uneven tiles 48/5 and d_v > workgroup) hold the CPU bound over 20 steps and multi-row slots, keep ring == slot form, and are bitwise the reference shader (out, final state, slots), so a flag cannot change greedy output; `OpsOptions::gdn_decode_reg` / `gdn_dv_tile` override the env per Ops (VkGdn.DecodeVariants*). tok/s not measured (GPU busy) |
| 4 host round-trips | mid-forward sync removed; `HALO_STREAM_REUSE=1`; `HALO_MTP_DEVICE_HIDDEN=1`; `HALO_MTP_CHAIN=1` (chained drafts, one submit for the draft phase; verify still its own forward). **GPU-verified 2026-11-14 (RADV):** on the tiny f32 model, k = 1..3, prompts p0-p2, each flag alone and chain + device hidden give every tick's drafts bit for bit equal to the per-depth host path, greedy tokens equal to MTP off, and identical trunk KV / GDN / hidden / MTP KV; pooled streams are bitwise neutral (VulkanSpec.*). `SpecConfig::device_hidden` / `chain` and `Qwen35Options::reuse_streams` override the env per instance. `HALO_VK_PUSH_DESCRIPTORS=1` (2026-11-16, `ContextOptions::push_descriptors` overrides the env): 600 dependent dispatches over offset views (past the 512-dispatch submit split) and the tiny-q6_k 70-row prefill (recurrent and chunked GDN: hidden, full logits, trunk KV) are bit for bit the descriptor-set path, and the stream creates no descriptor pool (VkStream.PushDescriptors*, VulkanPushDescriptors.*; mutants: push ignored, bindings 0/1 swapped). tok/s not measured (GPU busy) |
| 5 tokens/tick | `HALO_MTP_TREE=1` (chain + one runner-up leaf); `--mtp-draft 3` needs no code. **GPU-verified 2026-11-14 (RADV):** on the tiny f32 model, tree verify with the host or device hidden gives greedy tokens and trunk KV / GDN / hidden / MTP KV bit for bit equal to plain decoding for k = 1..3 on prompts p0-p2 (14 of 15 ticks verify a tree); a forced runner-up d1' is kept with the leaf row's argmax from `attention_tree.comp` equal to plain decode's, and committing it (KV row move + GDN leaf slot) or only x leaves the sequence bitwise plain decode; a correct chain or a wrong d1' is never replaced by the leaf (VulkanSpec.Tree*). Mutants of the shader's root-path key mapping and of `kv_move_row` (V row) fail it. tok/s not measured (GPU busy) |
| 6 fusion | `HALO_FUSE_GEMV=1\|all\|ffn,ba,qkv` (gemv-level; the GDN gates (ba, 2026-11-17) and SwiGLU (ffn, 2026-12-03) are folded into the epilogue, see the step 6 text). **GPU-verified 2026-11-14 (RADV):** on the tiny f32 model, each form (ffn, ba, qkv) and all three give tokens, MTP drafts (k = 3) and trunk KV / GDN / hidden / MTP KV bit for bit equal to the separate gemvs, at R == 1 (one fused qkv dispatch) and R > 1 (row slices); `Qwen35Options::fuse_gemv` overrides the env per instance and `Qwen35::fused_projections()` reports what loaded (VulkanSpec.FusedProjectionsAreBitwiseTheSeparateGemvs). **GDN gates epilogue (2026-11-17, RADV):** with ba fused and F32 / Q8_0 weights the gemv also applies the gates (`Qwen35::fused_projections().ba_gates`); its output is bit for bit gemv then gdn_gates for F32 and Q8_0, nv 48 x 5120 cols and 5 x 96, n_vec 1 / 3 / 9, both softplus branches, view offsets (VkHead.GemvGdnGates*), and the model test above now runs through it. tok/s not measured (GPU busy) |
| 7 prefill | `HALO_COOPMAT=1` cooperative-matrix GEMM (q4_k/q5_k/q6_k; iq4_xs/iq4_nl/q3_k/iq3_s since 2026-12-03), chunked-GDN step-6 speedup. **GEMM GPU-verified 2026-11-14 (RADV, which offers f16 x f16 -> f32 16x16x16 subgroup matrices):** no test had ever enabled it. For Q4_K / Q5_K / Q6_K, cols 256 / 1280, rows 37 / 64 and n_vec 9 / 31 / 32 / 33 / 70 (edge tiles), strided x / y views with a lead, every output is within (cols + 4) u sum\|h(W) h(x)\| of the fp64 sum of the fp16-rounded (round-to-nearest-even) products, worst 3% of that bound, and no y element outside the rows is written; the fp32 matvec misses that bound, so the test also proves the GEMM ran. Only K-quant gemvs (since 2026-12-03 every SWAR-main type: + IQ4_XS / IQ4_NL / Q3_K / IQ3_S) with n_vec > 8 take it: decode, MTP verify (n_vec <= 8) and F32 / Q8_0 stay bitwise the per-vector matvec (VkHead.Coopmat*). `ContextOptions::coopmat` overrides the env per context. Hand mutants of the n_vec gate (never / >= 8), the store row bound and a dropped tile fail it. **Model-level GPU-verified 2026-11-14 (RADV):** the full ADR §6.3 forward sequence (70-row prefill across the GDN chunk and KV blocks, decode, ragged S = 3, K = 3 verify + rollback, MTP step; recurrent and chunked GDN) with coopmat on stays within tau_cm = 1e-2 relative L2 of the CPU forward on tiny-q6_k and tiny-iq4_xs (worst 4.1e-3, no argmax change; the bound comes from the fp16 rounding model), the coopmat prefill is not bitwise the fp32 matvec prefill (the GEMM ran), and tiny-q8_0 (no gemv of a GEMM type) stays bitwise unchanged with it on (VulkanCoopmatForward.*, VulkanCoopmatGate.*). `VulkanForward.MatchesCpuBackend` now pins coopmat off, so HALO_COOPMAT=1 in the env no longer fails its fp32 tau = 1e-4. Hand mutants (gate never / also Q8_0, a dropped 16x16 sub-tile, the first k sub-step skipped) fail it. **Decode / verify stay off the GEMM (2026-11-14):** the n_vec > 8 gate counted a forward's rows across all its sequences, so a verify of `mtp_max_draft` 8 (9 rows) or a batched tick (3 sequences x 4 rows) ran the trunk gemvs and the LM head as the fp16 GEMM, and speculative greedy was no longer plain greedy (state off by ~1e-3 relative L2). The GEMM is now opt-in per gemv (`GemvArgs::allow_gemm`), which qwen35 sets only in a forward whose every step is `SeqStep::prefill` (the speculator marks prefill requests); a mixed prefill + decode forward and every MTP forward keep the matvec (VulkanCoopmatGate.VerifyRowsOfABatchedForwardAreBitwiseTheSameVerifyAlone, VulkanSpecCoopmat.BatchedSpeculativeTicksAreBitwisePlainDecodeAndPrefillStillTakesTheGemm, VkHead.CoopmatOnly*). Not covered: the chunked-GDN part; prefill t/s and 27B greedy agreement not measured (GPU busy) |
| 8 repack | `HALO_REPACK=1`. **GPU-verified 2026-11-14 (RADV):** `Ops::gemv_repacked` over `tensor::gemv_repack` rows is bit for bit the raw-layout tree gemv for Q5_K / Q6_K / IQ4_XS at 1, 3 and 20 blocks per row (padded and unpadded strides), n_vec 1-17, view offsets 0/8/48, with subgroup_reduce on or off (the `_rp` shaders always use the tree reduction), and as row slabs stepping by the repacked stride (VkHead.GemvRepacked*); layout mutants in repack.cpp fail it. **Model-level GPU-verified 2026-11-14 (RADV):** qwen35 with `Qwen35Options::repack` (nullopt = the env) on tiny-q6_k and tiny-iq4_xs (64 gemv Mats repacked each) gives greedy tokens, MTP drafts (k = 0 and 3, prompts p0-p2) and trunk KV / GDN / hidden / MTP KV bit for bit equal to the raw layout; the CPU backend loads raw (`Qwen35::repacked_mats()` 0) (VulkanRepack.*). Hand mutants (raw shader over repacked bytes, option ignored, no Vulkan gate) fail it. Q5_K is covered by the kernel gate only: tiny-q4_k_m / tiny-q5_k_m carry Q5_0 / Q5_1 tensors the Vulkan backend can't load. Raw and repacked differ by design when HALO_SUBGROUP_REDUCE or HALO_COOPMAT is on (the `_rp` shaders keep the tree and never take the GEMM). tok/s not measured (GPU busy) |
| 9 KV | `HALO_KV_FP16=1` / `HALO_KV_TYPE=q8`; per-layer pool segments (next2.md 2a). **GPU-verified 2026-11-14 (RADV):** no test had ever run the fp16 / q8 shaders. kv_write_f16 used `packHalf2x16`, which RADV rounds toward zero (65520 -> 65504 instead of inf, ties and about half of all values 1 ulp short: a bias toward zero in every stored K/V); it now converts with an integer round-to-nearest-even bit for bit `tensor::fp32_to_fp16` (overflow, NaN, half subnormals; VkKv.KvWriteF16StoresRoundToNearestEvenHalves, red on the old shader; mutants of the tie, subnormal, overflow and NaN branches fail it). kv_write_q8 holds its contract (scale within 3 ulp of max\|x\|/127, q the nearest int8, the max at +-127, zero groups zero) and leaves other rows byte for byte; attention_f16 / attention_q8 match `cpu::attention_gqa` on the decoded values within the fp32 bound at qwen35 shapes ([Q\|gate] stride, 3 and 8 tiles, workgroups 32-256, large scores, bad block), and the kv_write -> attention seam in one recording (VkKv.*F16* / *Q8* / Quantized*). **Model-level GPU-verified 2026-11-14 (RADV):** no test had run a model forward over an fp16 / q8 pool; the full ADR §6.3 sequence (70-row prefill, decode, ragged S = 3, K = 3 verify + rollback, MTP step; recurrent and chunked GDN) with both pools fp16 or q8 stays within the storage rounding bound of the fp32 CPU forward (tau_f16 = 2e-3, tau_q8 = 3e-2, derived from RNE half / per-32 group rounding over the 2 attention layers + MTP; worst 1.7e-4 and 6.3e-3 on tiny-f32 / tiny-q6_k, no argmax change), and the prefill differs from the fp32-KV one (the format was used) (VulkanKvQuantForward.*). Hand mutants (fp16 halves swapped, q8 first group's scale for every group) fail it. HALO_MTP_TREE with an fp16 / q8 pool is refused at engine creation with Error(Config) (before, the Speculator silently verified plain chains while the plan still reserved the tree leaf's KV row and GDN state; VulkanEngine.TreeVerificationWithAnFp16OrQ8KvCacheIsRefusedAtCreation). tok/s and 27B quality vs fp32 not measured (GPU busy) |
| 10 norm fusion | `HALO_FUSE_NORM=1` (FFN gate/up and mixer input gemvs; every forward but a multi-row one with prompt rows, since 2026-12-12). **GPU-verified 2026-11-14 (RADV):** the fused gemv was NOT bitwise rms_norm + gemv (about a third of outputs 1 ulp off: the compiler built the two RMS computations differently), so R == 1 fused decode could disagree with the R > 1 MTP verify; the RMS math is now `precise` in rms_norm, add_rms_norm and the four `_normed` shaders, and the fused gemv is bit for bit that row of the unfused batch for Q4_K / Q5_K / Q6_K / IQ4_XS, view offsets (VkHead.GemvFusedNorm*). Until the change below, the staged row had to fit in shared memory: `cols` = 16384, which the op accepted, crashed RADV's compiler (SIGFPE), so `Ops::fused_norm_max_cols()` capped it (16047 on RADV). qwen35 fuses only within `Limits::max_fused_norm_cols` (0 with HALO_SUBGROUP_REDUCE or reduce_workgroup != 256: the `_normed` shaders keep the tree). **No staged row (2026-11-17):** the first sweep measured -7.1%. Each fused workgroup covers one row and read each staged element once, so the 20 KiB shared-memory row (at n_embd 5120) bought no reuse and only cut how many workgroups fit on a CU. The main now reads `(x * inv_rms) * norm_w` element by element through `HALO_X(i)` (the default `x[i]` leaves the plain shaders unchanged). Only the per-workgroup RMS stays, and the width cap is gone (`fused_norm_max_cols()` = UINT32_MAX). Still bit for bit the unfused batch for cols 256-20480 (VkHead.GemvFusedNorm*; 16384 and 20480 are new and were refused before). **Model-level GPU-verified 2026-12-09 (RADV):** no test had run a model with the fused norm on. `Qwen35Options::fuse_norm` (nullopt = the env) now overrides HALO_FUSE_NORM per instance and `Qwen35::norm_fused_layers()` reports how many layers (trunk + MTP block) take it; on tiny-q6_k and tiny-iq4_xs (9 of 9 each) greedy tokens, MTP drafts (k = 0 and 3, p0-p2) and trunk KV / GDN / hidden / MTP KV are bit for bit the separate norm, so the fused R == 1 decode and per-depth drafts agree with the unfused R > 1 verify; row-fused (`fuse_gemv` ffn) or repacked gate / up Mats and the CPU backend fuse none (VulkanFuseNorm.*; hand mutants: attn_norm for post_norm, residual add dropped, option ignored, MTP block uncounted all killed; ~/.cache/halo-loop/q65fnorm/mutants.py). tok/s not measured (GPU busy) **Mixer input norm + F32 / Q8_0 (2026-12-12):** the F32 / Q8_0 `_normed` shaders (8e7e7b9) now count as fusable (FFN too), and `Qwen35::mixer_norm_fused_layers()` counts the layers whose R == 1 mixer takes attn_norm in its input gemvs (attention q / k / v, GDN qkv / gate / beta / alpha, all unfused and fusable): the previous layer's last add + rms_norm becomes a plain add, and layer 0's and the MTP block's rms_norm are skipped. Row-fused q|k|v or beta|alpha (HALO_FUSE_GEMV) keep the separate norm, so the GDN gates epilogue never meets a fused norm. GPU-verified at busy 0: 9 of 9 mixers fused on tiny-q6_k / iq4_xs / q8_0 / f32, 6 of 9 with `fuse_gemv` qkv (GDN only), greedy tokens, drafts (k = 0, 3 per-depth and chained) and state bit for bit the separate norms (VulkanFuseNorm.*; 9/9 hand mutants killed, ~/.cache/halo-loop/q65mix/mutants.py). tok/s not measured. **Batched form (2026-12-12, kernel level):** the `_normed` shaders now take any n_vec (the MTP-verify shape): the prologue runs one rms_norm tree per vector of the dispatch into `g_inv_rms[MAX_VEC]`, and each main's batched loop calls `HALO_SET_VEC(t)` before it reads vector t, so `HALO_X` scales by that vector's inv_rms and reads norm weight c; the host splits batches into k_gemv_max_vec chunks on the BATCHED pipeline like the plain gemv and never sends a fused norm to the coopmat GEMM (no norm prologue there). GPU-verified at busy 0: every row is bit for bit rms_norm over the batch + the batched gemv for F32 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_XS, n_vec 2 / 4 / 8 / 9 (two chunks), cols 256 / 5120, view offsets, row slabs, allow_gemm set (VkHead.GemvFusedNormBatched*); 9/9 hand mutants killed (the GEMM exclusion under HALO_COOPMAT=1; ~/.cache/halo-loop/q65bn/mutants.py). tok/s not measured. **R > 1 in the model (2026-12-12):** qwen35 now fuses in every multi-row forward without prompt rows (`Step::prompt_rows`: some `SeqStep::prefill`): MTP verifies, decode batches of several sequences, every `mtp_forward` (MTP flushes and catch-ups too); a prompt-only forward (it may take the coopmat GEMM, which has no norm prologue) and a prompt chunk batched with decode rows keep the separate norms. GPU-verified: a 3 + 2-row batch and a 3-row `mtp_forward` dispatch `_normed` gemvs and one add_rms_norm each (the output / MTP head norm), prompt steps and a 1-row decode + 3-row prompt chunk none, all bit for bit the separate norms on tiny-q8_0 / q6_k / iq4_xs (VulkanFuseNorm.MultiRowForwardsFuseTheNormButPromptStepsKeepIt; red on the R == 1 rule; the `all_of` prompt-rows mutant killed), and the k = 3 verify / chain runs of the existing VulkanFuseNorm tests now go through the batched form. tok/s not measured |
| 11 n-gram | `HALO_NGRAM_DRAFT=1`. **GPU-checked 2026-11-14 (RADV):** the lookup is `speculative::ngram_draft` (include/halo/speculative/ngram.h; longest recurring suffix 8..3 wins, then the latest start, overlaps allowed, capped at k and at the end of the context; NgramDraft.*). `CpuEngineOptions::ngram_draft` overrides the env per engine; `EngineStats::ngram_lookups` / `ngram_drafts` count the searches and hits, and each request's `GenerateResult::ngram_lookups` / `ngram_hits` / `ngram_draft_tokens` / `ngram_accepted_draft_tokens` its own share (EngineTest.ResultSplitsTheRequestsNgramDraftsFromItsMtpDrafts: a recurring p0 context does hit on tiny-f32). The tiny model never repeats a 3-gram (no hit in 300 greedy tokens from p0-p2), so on the device: forced drafts (the path n-gram drafts take; an oracle wrong at a rotating depth) are verified over Vulkan with greedy tokens equal to plain decoding, every acceptance count 0..3, fewer decode ticks, one trunk forward per tick, and batched with an MTP-drafted and a sampled sequence each equal to running alone; n-gram on without a match is bitwise MTP-only drafting (same drafts, tokens, ticks) with one lookup per greedy decode step (VulkanEngine.*). Hit rate and acceptance on the 27B and tok/s not measured (GPU busy) |
| 12 mixed-bitrate | not implemented: owner decision (conflicts with D-014) |

Verify on the EVO-X2 in this order: full test suite (differential + VkHead/VkViews bitwise gates), baseline tok/s, then each flag alone.

## First idle-GPU sweep (2026-11-17, `scripts/bench_decode.py`)
Qwen3.8-27B UD-Q4_K_XL, Vulkan/RADV, `-n 128 --ctx 4096`, default prompt, **one run per variant** (so differences within about ±2% are noise), GPU idle (gpu_busy_percent 0, no other model loaded) before each run. Every measured variant's greedy output equals the baseline's.

| variant | step | tok/s | vs baseline | drafts accepted |
|---|---|---|---|---|
| baseline (MTP k=2) | - | 15.91 | - | 70 / 114 (61.4%) |
| plain (`--mtp-draft 0`) | - | 11.12 | -30.1% | - |
| `--mtp-draft 3` | 5 | 13.99 | -12.1% | 75 / 156 (48.1%) |
| `HALO_SUBGROUP_REDUCE=1` | 1 | 16.75 | +5.3% | same |
| `HALO_MTP_DRAFT_VOCAB=32768` | 2 | 16.87 | +6.0% | same |
| `HALO_GDN_REG=1` | 3 | 16.33 | +2.6% | same |
| `HALO_GDN_DV_TILE=32` | 3 | 15.79 | -0.8% | same |
| `HALO_STREAM_REUSE=1` | 4 | 15.59 | -2.0% | same |
| `HALO_VK_PUSH_DESCRIPTORS=1` | 4 | 15.84 | -0.4% | same |
| `HALO_MTP_DEVICE_HIDDEN=1` | 4 | 15.71 | -1.3% | same |
| `HALO_MTP_CHAIN=1` | 4 | 15.74 | -1.1% | same |
| `HALO_MTP_TREE=1` | 5 | 13.92 | -12.5% | 73 / 108 (67.6%) |
| `HALO_FUSE_GEMV=all` | 6 | 15.86 | -0.3% | same |
| `HALO_COOPMAT=1` | 7 | 15.71 | -1.3% | same |
| `HALO_REPACK=1` | 8 | 16.11 | +1.3% | same |
| `HALO_KV_FP16=1` | 9 | 15.78 | -0.3% * | same |
| `HALO_KV_TYPE=q8` | 9 | 15.75 | -0.4% * | same |
| `HALO_FUSE_NORM=1` | 10 | 14.70 | -7.1% * | same |
| `HALO_NGRAM_DRAFT=1` | 11 | 15.70 | -0.8% * | same (n-gram: 0 hits in 57 lookups) |

\* Measured in a second sweep the same morning (08:42, `--variants kv-fp16,kv-q8,fuse-norm,ngram`), against that sweep's own baseline of 15.82 tok/s (70 / 114 drafts accepted). The Ornith model server was loaded but idle (gpu_busy_percent 0, about 46 GiB VRAM free). The lossy KV formats (fp16, q8) still gave greedy output identical to the baseline on this prompt.

Reading: only subgroup-reduce (step 1) and the reduced draft head (step 2) clearly beat the baseline; gdn-reg and repack are within noise. Deeper drafts and tree verification cost more than their extra accepted tokens on this prompt. The KV formats (step 9) don't change decode speed at 4096 context: attention over 145 rows is a tiny share of a tick, so their payoff is VRAM and long contexts, which this prompt doesn't measure. Norm fusion (step 10) is the only clear loss among the bitwise flags (-7.1%): the FFN gate/up `_normed` gemvs stage the whole normed row in shared memory per workgroup, which seems to cost more than the separate rms_norm dispatch it saves. N-gram drafts (step 11) never hit on this prompt (a short story without repeated 3-grams), so the -0.8% is only lookup overhead and noise; a code-editing or summarizing prompt would show its upside. Next: `--repeat 3` on the four positive flags and their combination, then `--workload long-context --variants kv-fp16,kv-q8,ngram` for step 9 and `--workload code-edit --variants ngram,draft-vocab-32k+ngram` for step 11.

The second sweep's first attempt (08:39) lost the device on `HALO_KV_FP16=1` with MTP after 27 tokens (`VK_ERROR_DEVICE_LOST`; the kernel logged an illegal-opcode reset of ring comp_1.0.1 blamed on halo). It did not reproduce: the same command right after ran 128 tokens clean twice (once with `--mtp-draft 0` at 11.08 tok/s, once with MTP at 15.78) and in the sweep, with no reset. It matches the intermittent illegal-opcode resets the GPU gate has seen in other suites, so it is not attributed to the fp16 KV path.

The sweep's first attempt discarded every run: amdgpu smooths gpu_busy_percent, so halo's own load reads 72% at exit and 28% a second later, fading to <= 5% only after ~2.75 s. The post-run check now polls for up to `--busy-settle` (default 10 s) before it calls the GPU shared.

## To measure (user, one window with Ornith stopped)
User decision 2026-12-03: ticks code the steps now and record tok/s as "not measured"; the user runs one measurement
with the GPU idle. Each entry below landed after (or was changed since) the 2026-11-17 sweep and still needs its number
from `scripts/bench_decode.py` (`--repeat 3`, gpu_busy_percent <= 5 before every run):
- Step 1, `HALO_SUBGROUP_REDUCE=1` over all SWAR types (2026-12-03: IQ4_NL / Q3_K / IQ3_S added): `--variants subgroup-reduce`.
- Step 1's target, R=3 costing <= 1.1x R=1 (micro-benchmark added 2026-12-27; prints ms per gemv, GB/s and the
  ratio for Q4_K / Q5_K / Q6_K / IQ4_XS, tree and subgroupAdd, R = 1..4):
  `<build>/tests/unit/vulkan/test_vulkan_head --gtest_also_run_disabled_tests --gtest_filter=VkHead.DISABLED_GemvBatchCost`.
  First numbers (RADV, gpu_busy_percent 0, two runs): R=3 over R=1 with subgroupAdd is 1.06-1.11x (Q4_K),
  1.06-1.13x (Q5_K), 1.09x (Q6_K) and 1.32-1.33x (IQ4_XS); with the default tree reduction 1.25-1.40x. So the
  target is near for the K types under `HALO_SUBGROUP_REDUCE=1` and missed by IQ4_XS and by the default path.
- Step 4, one fence per Full-logits step (2026-11-18), `Step::import_ro` without transfer fences (2026-11-17), two
  command buffers per stream (2026-11-17): default path, so the baseline itself moves; compare with the 15.91 tok/s
  baseline of the 11-17 sweep and the fence / `# transfer` counts from `scripts/op_profile.py summary`.
- Step 4, chained draft + verify in one fence and fewer GET_ROWS per chained tick (2026-11-18): `--variants mtp-chain`.
- Step 6, GDN gates folded into the fused beta|alpha gemv (2026-11-17): `--variants fuse-gemv` (all three forms; `HALO_FUSE_GEMV=ba` alone has no bench variant).
- Step 3, ring slot 0 stored once in the default GDN decode / chunked / conv shaders (2026-12-03): default path,
  so the baseline moves; MTP k=2 verify forwards are where it shows.
- Step 6, SwiGLU folded into the fused gate|up gemv (2026-12-03; `HALO_SUBGROUP_REDUCE` off only):
  `--variants fuse-gemv` again, and the swiglu dispatches gone from `scripts/op_profile.py summary`.
- Step 10, fused norm without the staged row (2026-11-17, after the sweep's -7.1%): `--variants fuse-norm`.
- Step 10, batched `_normed` gemvs (2026-12-12; qwen35 fuses at R > 1 without prompt rows since the same day): `--variants mtp-chain+fuse-norm` against `mtp-chain` (verify forwards fuse now), and time a fused n_vec 4-8 gemv against rms_norm + the batched gemv on the 27B's FFN shape (every workgroup recomputes each vector's RMS, n_vec x cols extra reads per row); the R == 1 decode pipeline keeps a scalar inv_rms (BATCHED == 0), so `--variants fuse-norm` should not move.
- Step 10, the mixer input norm fused too + F32 / Q8_0 gemvs (2026-12-12): `--variants fuse-norm` again; on the 27B
  the Q8_0 attn_v / ssm_beta / ssm_alpha now take it, so check `scripts/op_profile.py summary` for the add_rms_norm count per
  decode forward (none left inside the trunk where every mixer and FFN fuses, only the output norm) beside tok/s.
- Step 3, register-resident GDN decode as the default (2026-12-04): default path, so the baseline moves;
  `--variants gdn-ref` (`HALO_GDN_REG=0`, the old default) for the difference, `--repeat 3`.
- Step 7, `HALO_COOPMAT=1` prefill GEMM over every SWAR type (2026-12-03: IQ4_XS / IQ4_NL / Q3_K / IQ3_S added): prefill
  t/s and TTFT on a long prompt with and without it (`scripts/bench_decode.py` reports decode only: time the prefill).
- Step 7, `gated_delta_rule_chunked` reads the state column once per row and stages each row's kcd / scaled q in
  shared memory, and its attention row too, step 6's weighted keys per 32-row group and step 3's ut row (all 2026-12-13), and computes step 2's ut and attn dots in one pass over k_b, reading k_b from shared K-row groups, and reduces step 1's L2 norms in row groups (all 2026-12-14; the row groups also read each q / k element from the inputs twice instead of once plus a shared-memory reload): default path; prefill t/s and
  TTFT on a long prompt (time the prefill), and the kernel's ms per layer from `scripts/op_profile.py summary` against
  the 1.2 ms in the plan.
- Step 4, `Stream::replay()` (2026-12-04): nothing to measure yet (no forward replays until slice 3); command buffers
  lost `ONE_TIME_SUBMIT`, so the default path's baseline is the check that this hint cost nothing.
- Step 4 slice 2, indexed RoPE table (2026-12-04): default path, so the baseline moves (no per-step host
  cos/sin table or staging buffer per rope call; one extra position read per token on the device).
  Growth past 4096 positions now computes only the new rows (2026-12-04): host time of the first step past each
  power of two, not tok/s.
  `RopeArgs::replay_positions` (2026-12-04): nothing to measure (no caller sets it until slice 3). Its status
  word (2026-12-04) costs one fill per replayable rope call and nothing on the default path.
  Backend-level `Stream::replay()` (2026-12-04): nothing to measure until a forward replays; a replayable recording
  now keeps its staging buffers until the stream's next `wait()`, so peak host-visible memory, not tok/s, is the check.
  KV start, attention length and GDN/conv ring live words (2026-12-05): nothing to measure until slice 3 passes them;
  the default path only pushes a few more words per dispatch.
  Slices 3b + 3c, decode-step replay (2026-12-05): `--variants plain,replay-decode` (`HALO_REPLAY_DECODE=1`, MTP off),
  `--repeat 3`: tok/s and host time per token (record vs replay) against `plain`.
  Slice 3d-i, verify-step replay with MTP on (2026-12-05), and slice 3d-ii-b, the per-depth draft steps replay too
  (2026-12-05): `--variants replay-mtp` against the MTP baseline, `--repeat 3` (verify and host-hidden draft
  forwards replay; `EngineStats::replay_mtp_replayed` / `replay_replayed` show how many).
  Slice 3e-i, the draft chain in the replay forms (2026-12-05): with `HALO_REPLAY_DECODE=1` + `HALO_MTP_CHAIN=1`
  every chain depth records replay-form RoPE / KV write / attention (status words and their barriers on RADV,
  capacity-sized RoPE table) and nothing replays the chain until slice 3e-ii, so check `replay-mtp` + chain against
  chain alone for a tok/s loss before 3e-ii lands.
  Slice 3e-ii, the fused chain + verify tick replays (2026-12-05): `--variants mtp-chain,replay-mtp-chain`, `--repeat 3`
  (`EngineStats::replay_chain_replayed` shows how many fused ticks replayed; host time per tick, record vs replay).
  Slice 3f, the device-hidden draft depths replay (2026-12-06): `--variants mtp-device-hidden,replay-mtp-device-hidden`,
  `--repeat 3` (`EngineStats::replay_mtp_replayed` now counts depths 2..k too; host time per tick, record vs replay).
  Slice 3g-i, batched trunk decode / verify steps replay (2026-12-06): `scripts/bench_decode.py` runs `--parallel 1`, so
  this needs concurrent requests (e.g. `halo serve --parallel 2` + two clients, or `load/`'s k6 smoke) with and without
  `HALO_REPLAY_DECODE=1`: aggregate tok/s and `EngineStats::replay_replayed` against `replay_recorded`.
  Slice 3g-ii, batched MTP draft steps replay (2026-12-06): same concurrent-request run, per-depth MTP (not
  `HALO_MTP_CHAIN`, not `HALO_MTP_DEVICE_HIDDEN`): `EngineStats::replay_mtp_replayed` against `replay_mtp_recorded`
  and the host time per draft depth, with and without `HALO_REPLAY_DECODE=1`.
  Slice 3g-iii, batched fused chain ticks replay (2026-12-06): same concurrent-request run with `HALO_MTP_CHAIN=1`:
  `EngineStats::replay_chain_replayed` against `replay_chain_recorded` and host time per fused tick, with and without
  `HALO_REPLAY_DECODE=1`.
  Trunk hidden on the device, Speculator side part 1 (2026-12-06): `--variants mtp-device-hidden,mtp-device-hidden-host-trunk`
  (the second keeps the depth-1 upload: `HALO_MTP_TRUNK_DEVICE_HIDDEN=0`): tok/s and host time per tick, without
  `HALO_REPLAY_DECODE` (with it nullopt kept the host rows until slice 3h).
  Part 2, a short whole-prompt prefill keeps its rows on the device (2026-12-06): the same two variants on a prompt of
  at most 64 tokens (the story prompt is longer, so it shows nothing there): first-tick latency.
  Part 3, a long first prefill chunk flushes its MTP queue from the device (2026-12-06): the same two variants on the
  story prompt: TTFT (the prefill tick's flush skips a ~64-256-row upload).
  Slice 3h, the device-row catch-up replays under replay_decode (2026-12-06):
  `--variants replay-mtp-device-hidden,replay-mtp-device-hidden-host-trunk`, `--repeat 3`: tok/s and host time per
  tick (`EngineStats::replay_mtp_replayed` against `replay_mtp_recorded`).
- Step 2, gathered draft head (2026-12-04): build the list with `halo tokenize <model> --file <corpus>... --rank --top 32768
  > ids.txt`, then `--draft-ids ids.txt --variants draft-vocab-32k,draft-ids`: acceptance rate and tok/s.
- Still open from the 11-17 sweep: `--repeat 3` on subgroup-reduce, draft-vocab-32k, gdn-reg (now the default: gdn-ref), repack and their
  combination; `--workload long-context --variants kv-fp16,kv-q8,ngram`; `--workload code-edit --variants ngram,draft-vocab-32k+ngram`.
