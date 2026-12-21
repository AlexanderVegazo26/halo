# HALO — Engineering Decisions & Ground Truth

This file records (a) facts measured or read from primary sources that correct the
PRD v1.1 / TRD (file header says v1.2), and (b) the decisions HALO's implementation
follows because of them. Where this file and the PRD/TRD disagree, **this file wins**
until the PRD/TRD are revised. Every fact carries its source.

Sources used (fetched 2026-09-23):

- **[CFG]** `Qwen/Qwen3.8-27B/config.json` (HF)
- **[HF]** `transformers` 5.17.0 `models/qwen3_5/modeling_qwen3_5.py` (reference semantics)
- **[LCPP]** llama.cpp commit `bd4f514db` — `src/models/qwen35.cpp`, `conversion/qwen.py`,
  `src/models/delta-net-base.cpp`. Same commit as the target machine's llama.cpp build.
- **[GGUF]** Real GGUF headers fetched by HTTP Range (no weights) — see
  `python/tools/fetch_gguf_headers.py`: ggml-org `Qwen3.8-27B-Q4_K_M.gguf`,
  ggml-org `mtp-Qwen3.8-27B-Q4_0.gguf`, unsloth `Qwen3.8-27B-UD-Q4_K_XL.gguf`.
- **[HW]** `docs/strix-halo-qwen38-engine-report.md` — measured on the actual EVO-X2.

---

## D-001 — Development host is not the target (status: fact)

Development happens on a Windows laptop (Ryzen 7 4800H, RTX 3060, 63 GB) with a WSL2
Ubuntu 24.04 toolchain (clang 18, CMake 3.28, Mesa lavapipe). Consequences:

- **No performance number produced on the dev host is a HALO performance claim.** PR-004
  targets can only be measured on the EVO-X2.
- Vulkan shaders are validated for **correctness** on lavapipe (CPU Vulkan 1.3); speed is
  unmeasured until run on RADV/gfx1151.
- HIP kernels are compile-checked at best; execution is unverified until run on gfx1151.
- Phase-0 (TRD §68 steps 1–11) is **blocked on hardware access**; HALO ships the harness.

## D-002 — Memory topology: 96 GiB carveout, not small-carveout + large-GTT (fact, [HW])

The PRD/TRD model assumes a 0.5–2 GB BIOS carveout and a ~120 GB GTT pool. The actual
EVO-X2 is configured with **96 GiB of VRAM carveout** (`amdgpu: 98304M of VRAM memory
ready`) and **~32 GiB OS-visible RAM**.

Decision: the memory planner is **tier-discovery-driven, never assumption-driven**. Tier
sizes come from sysfs (`mem_info_vram_total`, `mem_info_gtt_total`, `/proc/meminfo`).
Placement policy prefers VRAM (carveout) for everything when it fits, falling back to GTT.
The "state must live in a tiny carveout" reasoning in TRD §13.3 is inapplicable on this
unit. Both topologies are supported and unit-tested with sysfs fixtures.

## D-003 — DeltaNet state is ~6× larger than the TRD states, and fp32 (fact, [CFG][HF][LCPP])

Real config: `linear_num_key_heads=16`, `linear_num_value_heads=48`,
`linear_key_head_dim=128`, `linear_value_head_dim=128`, `linear_conv_kernel_dim=4`,
`mamba_ssm_dtype=float32`. The recurrent state is per **value** head, `d_k × d_v`:

- recurrent state = 48 layers × 48 heads × 128 × 128 × 4 B = **144 MiB / sequence (fp32)**
- conv state = 48 layers × 3 × 10240 channels × 4 B ≈ **5.6 MiB / sequence**

TRD §2.2's 24 MiB (and §69's 38 MB) are wrong. State format default is **fp32** (the
reference dtype); fp16/bf16 state is an experiment gated on long-context divergence (TRD §16).

## D-004 — Exact Qwen3.8 ("qwen35") layer semantics (fact, [HF][LCPP])

Per decoder layer: `x += mixer(rmsnorm(x))`; `x += ffn(rmsnorm(x))`.
RMSNorm in HF is zero-centered (`x̂·(1+w)`); **GGUF stores `w+1`**, so HALO uses plain
`x̂·w` for every GGUF norm **except** `ssm_norm` (stored as-is, also plain `x̂·w`).

**Full-attention layer** (layers where `(il+1) % 4 == 0`):
- `attn_q` outputs `n_head × (2·256)`; per head the first 256 are Q, the next 256 are the
  output gate.
- Q and K get per-head RMSNorm (`attn_q_norm`, `attn_k_norm`, dim 256).
- RoPE on the first 64 of 256 dims (`rope.dimension_count=64`), theta 1e7, NeoX-style
  (rotate-half) layout. M-RoPE sections `[11,11,10]` are interleaved, but **for text-only
  input all three position components are equal, so M-RoPE ≡ standard 1-D RoPE** — HALO
  v1 implements 1-D RoPE and rejects multimodal positions.
- GQA 24 Q / 4 KV heads, scale `1/sqrt(256)`, causal softmax.
- `out = o_proj(attn · sigmoid(gate))`.

**Gated DeltaNet layer**:
1. `qkv = attn_qkv(x)` (10240 = 2048 q + 2048 k + 6144 v), `z = attn_gate(x)` (6144),
   `b = ssm_beta(x)` (48), `a = ssm_alpha(x)` (48).
2. Causal depthwise conv1d (kernel 4, no bias) over the 10240 qkv channels, then SiLU.
   Conv state holds the previous 3 inputs.
3. Split q[16×128], k[16×128], v[48×128]; L2-normalize q and k per head (eps 1e-6);
   q *= 1/sqrt(128).
4. `beta = sigmoid(b)`; `g = ssm_a · softplus(a + ssm_dt.bias)` where GGUF `ssm_a = -exp(A_log)`.
5. **Head mapping — GGUF tiled order:** the converter reorders V heads from grouped
   (`[K0: v0..v2, K1: v0..v2, …]`) to tiled (`[K0v0, K1v0, …, K15v0, K0v1, …]`). In GGUF,
   value head `j` uses key head `j % 16`. (HF grouped order would be `j / 3`.) This applies
   to `attn_qkv` V rows, `attn_gate`, `ssm_alpha/beta`, `ssm_a`, `ssm_dt`, conv V channels,
   and `ssm_out` columns — all already reordered in the file.
6. Per value head, per token (recurrent form; chunked form must be numerically equivalent):
   `S ← S·exp(g)`; `kv = Sᵀk`; `δ = (v − kv)·β`; `S ← S + k δᵀ`; `o = Sᵀq`.
   `S` is `d_k × d_v` = 128 × 128.
7. `o = rmsnorm(o; ssm_norm) · silu(z)` per head (dim 128); `out = ssm_out(o)`.

**FFN**: `down(silu(gate(x)) · up(x))`, 5120 → 17408 → 5120.

**Head**: `logits = output(rmsnorm(x; output_norm))`. Untied (`token_embd` ≠ `output`).

## D-005 — MTP / NextN drafter (fact, [LCPP]; HF transformers does not implement it)

One MTP block (`nextn_predict_layers=1`) stored as `blk.64.*`:
`h' = eh_proj(concat(rmsnorm(embed(tok); enorm), rmsnorm(h; hnorm)))` — **embedding first,
hidden second** — then one full-attention block (same structure as D-004 attention layer,
with its own KV cache), then `rmsnorm(·; nextn.shared_head_norm)` and the shared LM head
(`output` unless `nextn.shared_head_head` exists). `h` is the trunk's **final
output-normed** hidden state (`t_h_nextn` in llama.cpp; set after `output_norm` in
`qwen35.cpp`) for the position of `tok`'s predecessor.

**Position/pairing convention** (llama.cpp `common/speculative.cpp`,
`common_speculative_impl_draft_mtp`): MTP row pairs `(h_p, x_{p+1})` and runs at RoPE
position **p+1** (the position of the embedded token). The MTP block keeps its **own KV
cache** (one attention layer), which must be populated for every prompt position during
prefill ("catch-up decode": target hidden rows shifted right by one, the last row carried
over to the next call). Drafting starts from the last sampled token at `pos0` with the
carried-over `h`; llama.cpp drafts with a top-k=10 sampler. llama.cpp is the only
executable reference; HALO's MTP golden tests compare against a NumPy port of that graph
(`python/tools/make_tiny_model.py`).

## D-006 — Two MTP packagings must both load (fact, [GGUF][HW])

- **Embedded**: unsloth UD files (the one on the EVO-X2) — `block_count=65`,
  `nextn_predict_layers=1`, `blk.64.*` in the same file.
- **Separate file**: ggml-org pack — main file `block_count=64` without MTP; the
  `mtp-*.gguf` file has `block_count=65`, only `blk.64.*` + its **own** `token_embd`,
  `output`, `output_norm` copies (Q4_0 in the Q4_0 pack).

Decision: `--mtp <file>` is optional; if absent, HALO uses embedded `blk.64` when present.
When a separate MTP file carries its own embeddings/head, HALO uses the **trunk's** tensors
by default (saves ~1.7 GB of duplicate reads) and records the choice in the plan.

## D-007 — Real quantization mix (fact, [GGUF])

| File | Types present |
|---|---|
| ggml-org Q4_K_M (18.97 GB) | Q4_K (FFN, embed), Q8_0 (attn/GDN projections), Q6_K (LM head, attn_output), F32 |
| unsloth UD-Q4_K_XL (17.56 GB) | Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ3_S, IQ4_NL, IQ4_XS, F32 |
| ggml-org mtp Q4_0 | Q4_0, F32 |

The LM head is **Q6_K (~1.04 GB/token read)** in both main files — not Q4 (PRD's 0.7 GB).
Decision: the CPU reference dequantizes F32, F16, BF16, Q4_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K,
IQ3_S, IQ4_NL, IQ4_XS. Dequantization is differentially tested against `gguf-py` on real
blocks range-fetched from the published files. IQ lookup grids are taken from ggml (MIT).

## D-008 — Tokenizer (fact, [GGUF])

`tokenizer.ggml.model=gpt2`, `pre=qwen35`, 248,320 tokens, 247,587 merges. BOS 248044,
EOS 248046, `add_bos_token=False`; pad differs per file (248044 ggml-org, 248055 unsloth).
The chat template ships in GGUF (`tokenizer.chat_template`, 8952 chars ggml-org /
9993 chars unsloth). HALO renders the template embedded in the loaded file.

## D-009 — Baselines already measured on the EVO-X2 (fact, [HW])

llama.cpp HIP (`bd4f514db`), UD-Q4_K_XL, MTP draft n=2, f16 KV, 131k ctx, 8 slots:
decode **18–21 tok/s**, cold prefill **330–430 tok/s** (12k–24k prompts), cached 24k
TTFT **0.22 s (331×)**, 4-stream aggregate 22.7 tok/s, 8-stream 30.2 tok/s. HIP works on
this unit (HIP 7.15). These are the numbers PR-004 progress is judged against until
Phase 0 re-measures them in HALO's harness. Note the PR-004 "≥45 tok/s" target exceeds the
TRD's own naive roofline (~15 tok/s at 17 GB/256 GB/s) and must be re-derived from a
measured roofline (TRD §2.3).

## D-010 — Build & dependency choices (decision)

- C++23 (TRD's C++20 minimum; 23 used for `std::expected`/`std::format`), clang, CMake + Ninja. Dependencies pinned by FetchContent tag:
  nlohmann/json, cpp-httplib (HTTP/SSE server), minja (Jinja subset, if it renders the
  shipped template — verified by golden tests), GoogleTest. SQLite from the system.
- Python (uv, 3.12) for reference generation, golden data, benchmarks — never in serving.
- The build tree lives on the Linux filesystem (`~/halo-build`), sources on `/mnt/c`.

---

# Amendments after independent architecture review (2026-09-24)

Source: `docs/reviews/2026-09-23-architecture-review.md` (solution-architect, evidence cited
to llama.cpp `bd4f514` file:line). Earlier entries are kept as written; these amend them.

## D-003 (annotation)
`mamba_ssm_dtype` was not verifiable from the local reference set. fp32 is corroborated by
the HF compute dtype and llama.cpp's hard-coded F32 recurrent cache.

## D-005 (amendment) — MTP details
- The MTP block is a **full decoder block**, including `post_attention_norm` and the FFN.
- Fallbacks: `nextn.shared_head_norm` → `output_norm`; `nextn.embed_tokens` → `token_embd`;
  `nextn.shared_head_head` → `output`.
- Draft chain: draft step 1 feeds the carried-over trunk `h`. Steps ≥ 2 feed the MTP's **own**
  post-`shared_head_norm` hidden at position `pos0+i+1` (`speculative.cpp:1672,1723-1724`).
- After verification, `pending_h` is the trunk hidden row at index `n_accepted`
  (`:1763-1765`).
- Drafting uses argmax with `p_min` confidence gating. MTP KV rolls back past `pos_max`.
- The golden covers only the teacher-forced catch-up mode. A draft-chain golden is owed.

## D-006 (amendment)
The duplicated tensors in the separate MTP file are **1.43 GB resident**, not per-token
reads. Using the trunk's Q6_K head costs about +0.33 GB per draft token compared with the
MTP file's Q4_0 head. The head choice is therefore a **measured plan decision**, not a fixed
default. On the embedded (unsloth) pack HALO's default matches llama.cpp.

## D-011 — Bytes per token and the decode ceiling (fact, computed from real headers)
UD-Q4_K_XL trunk ≈ 16.48 GB per step; ggml-org Q4_K_M ≈ 18.25 GB (+10.7%); LM head (Q6_K)
1.04 GB. Ceiling model:

    tok/s ≤ S·τ·η·BW / B_step
    B_step = W_trunk + (n+1)·W_mtp + n·W_head + S·[(1+K)·0.157 GB + ctx·64 KiB]

At S=1, n=0, η=1 and 256 GB/s the ceiling is about **15.2 tok/s**. The measured no-MTP
llama-cli result (12.0 tok/s) is η ≈ 0.79. The TRD §2.3 "empirical contradiction" is
explained by MTP (18–21 tok/s ran with `--spec-type draft-mtp`), not by bandwidth above
nameplate. Every decode target must state its context length (KV read = 64 KiB × ctx).

## D-012 — Recurrent rollback uses per-row state slots (decision; supersedes ARCHITECTURE v1)
The GDN and conv ops optionally write the state after each of the last K rows
(K = n_draft+1; slot 0 = most recent), as llama.cpp does (`delta-net-base.cpp:497-603`).
Rollback selects a slot: no restore copy and no replay forward. Cost: K × ~150 MiB per
sequence. Snapshot + replay was rejected because it adds a full 16.5 GB trunk pass on most
MTP steps. Deferred replay remains the fallback for memory-tight configurations.

## D-013 — GDN prefix checkpoints are committed (decision; supersedes TRD §12.2 "R&D spike")
KV-only reuse gives almost no time-to-first-token win on this hybrid model; llama-server
re-processes fully without a checkpoint (`server-context.cpp:3379-3384`). HALO places full
GDN-state checkpoints at the end of the system/tool preamble, at user-message starts, and
near the prompt end (N−k), with a minimum spacing between them. A hit uses the newest
checkpoint at a position ≤ the longest common prefix, and only the tail is recomputed.
Checkpoints use a planner-owned budget in the **GPU pool**, not the 32 GiB OS pool
(llama.cpp keeps them in host RAM). The template returns message-boundary offsets.
Always-recompute is the fallback.

## D-014 — PENDING HUMAN DECISION: performance targets and canonical pack
1. PR-004's batch-1 ≥ 45 tok/s is physically unreachable (it would need ≥ 742 GB/s). The
   ≥ 70 tok/s MTP-effective and ≥ 120 tok/s 4-agent targets are infeasible at realistic
   acceptance. Proposed replacement NFRs: review §6.
2. The canonical pack (ggml-org Q4_K_M, 3 quant types) differs from the file every baseline
   ran on (UD-Q4_K_XL, 8 quant types, 10.7% fewer bytes per token).

Until the owner decides, HALO **loads both** packs, keeps the PR-004 numbers as recorded
aspirations, and reports against the review's §6 NFRs. GPU kernel work is prioritised for
UD-Q4_K_XL's types (the file on the target machine), starting with Q4_K, Q5_K, Q6_K and Q8_0.

## D-014 — RESOLVED by the owner (2026-09-24)
(Item 2, the canonical pack, is superseded by D-018 for new work.)
1. **Success is defined by efficiency NFRs** (review §6), not PR-004's absolute numbers:
   - decode bandwidth efficiency η ≥ 0.80 of measured bandwidth (S=1, n=0, 4K context);
   - MTP net speedup ≥ 1.5× at measured acceptance, auto-disabled below 1.05×;
   - rollback costs ≤ (K−1)·0.157 GB extra and no extra weight passes;
   - aggregate decode above llama.cpp's same-file 22.7 tok/s at S=4 (stretch ≥ 40);
   - cached TTFT ≤ 300 ms for a 24K re-submit and for 32K multi-turn replay at ≥ 80% hits;
   - checkpoints use the GPU pool only.
   PR-004's numbers are recorded as aspirations.
2. **The canonical performance pack is unsloth UD-Q4_K_XL** (embedded MTP), the file every
   baseline used. ggml-org Q4_K_M plus a separate MTP file remains supported and tested.
   GPU kernel priority is UD's types: Q4_K, Q5_K, Q6_K, Q8_0, then IQ4_XS, IQ4_NL, Q3_K, IQ3_S.

## D-015 — Tokenizer reference is tokenizer.json, not AutoTokenizer (fact, WS-B)
In transformers 5.17 this checkpoint's `tokenizer_config.json` names `Qwen2Tokenizer`, which
rebuilds the Qwen2 regex (no `\p{M}`) and ignores tokenizer.json. That class tokenized 56
golden cases differently, including Devanagari and Thai. The shipped `tokenizer.json`,
`Qwen3_5Tokenizer` and llama.cpp `llama-tokenize` all agree with each other. HALO matches
`tokenizers.Tokenizer.from_file(tokenizer.json)` and applies the **NFC** normalizer, which
llama.cpp does not; on non-NFC input HALO and llama.cpp can differ. Model goldens store
token ids, so they are unaffected.

## D-008 (amendment)
unsloth UD-Q4_K_XL has **no** `tokenizer.ggml.add_bos_token` key; ggml-org files have it
set to False. Absent is treated as "do not add BOS", which matches both HF configs.

## D-016 — One GATED_DELTANET input contract for every backend (decision; code review M-1)
Every backend's GDN op takes raw q and k (after conv+SiLU) plus two explicit parameters:
`qk_l2norm` (bool: L2-normalize q and k per head, eps 1e-6) and `q_scale` (float, applied
to q *after* the optional normalization; the model passes 1/sqrt(d_k)). A kernel applies
exactly what the parameters say and nothing else; neither backend scales implicitly. The
qwen35 forward calls with `qk_l2norm=true, q_scale=1/sqrt(128)`, i.e. normalization fused
into the kernel. GPU kernels are accepted only by differential tests against `halo::cpu`
and `halo::tensor` on the same input buffers (TRD §30; review M-2) — private test-tree
oracles are allowed only for error-bound scaling.
Also: ARGMAX on NaN raises `Error(Kernel)` on every backend (review S-3).

**D-016 amendment (2026-09-25, code review N-6).** "Neither backend scales implicitly" means no
backend scales beyond what its parameters say. The API has one named default, identical on CPU,
Vulkan and HIP: `q_scale` omitted (`std::nullopt`) means `1/sqrt(d_k)`, and `qk_l2norm` defaults
to `true`. A caller that wants no scaling passes `q_scale = 1.0f`. The qwen35 forward always
passes both fields explicitly.

## D-017 — Backend interface, failure isolation, state ring, v0.2 serving scope (owner, 2026-09-25)
- **ADR-001 accepted** (docs/adr/ADR-001-backend-interface.md). Backends expose one typed,
  per-op, async interface. The host syncs once per step. There is exactly one qwen35
  forward over any backend, and fused ops are defined as fixed sequences of `halo::cpu`
  calls.
- **Frozen CPU contract, additive change allowed.** `include/halo/backends/cpu/ops.h` may
  gain the three ring-based state overloads (recurrent GDN, chunked GDN, conv) that ADR-001
  §5.3 needs to close TD-1. The existing overloads stay until the owner sets a sunset.
- **Failure isolation.** A data error in one sequence (NaN logit, sampler or grammar error)
  fails only that sequence; the rest of its batch commits. This needs commit-after-status
  ordering and supersedes today's whole-batch failure (review 2026-09-25 R-1).
- **GDN rollback-state default: the atomic ring** (P = K+1 states per sequence with MTP,
  one extra state when MTP is off). A failed step leaves GDN and KV untouched. D-012's
  "K x 150 MiB" means K copies beyond the live state. No in-place mode is required for v0.2.
- **v0.2 serving scope is loopback-only.** A non-loopback bind needs the explicit opt-in
  flag, and the docs require a reverse proxy that enforces connection and header timeouts.
  Header and read deadlines are still implemented. Security finding S-13 is therefore
  graded Medium for v0.2 and does not block release.
- **Still open** (ADR-001 §8): Q3 (copy vs. import mmapped weights on GPU), Q5 (graph
  replay: a later ADR after EVO-X2 launch-overhead measurements), Q6 (whether Vulkan may
  fall back to CPU per op), Q7 (hip-emulation timings kept out of `hip` profiles). Pending
  answers, the ADR's proposals apply: copy at load, no graph replay yet, no Vulkan CPU
  fallback, a separate `hip-emulation` profile label.

## D-018 — Qwen4-35B-A3B is the main performance target (owner, 2026-12-21)
- **Target.** Qwen4-35B-A3B (GGUF architecture `qwen4exp`) replaces Qwen3.8-27B as the model HALO's
  performance is judged on. This supersedes D-014 item 2 (the canonical pack) for new work. Qwen3.8-27B
  keeps loading and stays tested; D-014 item 1's byte figures (0.157 GB of state, 22.7 tok/s at S=4) are
  that model's and do not carry over.
- **Scope.** HALO should improve every Qwen4 capability it can, not only load the model: plain and MTP
  decode, prefill, long context (sparse attention), memory (the n-gram table), tokenizer and template.
- **Where it runs.** On the GPU, through Vulkan. The CPU forward (`src/models/qwen4.cpp`,
  `backends/cpu/qwen4_ops.cpp`) is the reference GPU kernels are accepted against (D-016), not a
  serving path, and gets no speed work.
- **Success** is beating the fastest published way to run this model on Strix Halo, not only stock
  llama.cpp (owner, 2026-12-21). Batch 1:

  | Capability | Number to beat | Held by | Stock llama.cpp Vulkan |
  |---|---|---|---|
  | Decode, no speculation | 63.8 tok/s | AMD HIP EP [1] | 42-50 [1][4] |
  | Decode, MTP | 102.9 tok/s | patched llama.cpp, n-max 4 [2] | 57-78 [1][3] |
  | Decode, any speculation | 109.5 tok/s | AMD HIP EP with DFlash2 [1] | - |
  | Time to first token, 32K prompt | 14.54 s | AMD HIP EP [1] | 37.9-38.3 s [1][2] |
  | Decode, MTP, 32K deep | 94.7 tok/s | patched llama.cpp, n-max 4 [2] | 77.4 [2] |
  | Decode, MTP, 131K deep | 92.6 tok/s | patched llama.cpp, n-max 3 [2] | 64.5 [2] |
  | Decode, MTP, 262K deep | 90.2 tok/s | patched llama.cpp, n-max 3 [2] | 52.6 [2] |

  Beating stock llama.cpp is a milestone on the way, not the goal.
  - **These are published figures, not measured by this project, and not like for like.** [2] ran unsloth
    Q8_0 on a Framework Desktop; [1] ran AMD's own INT4 export; prompts differ. 109.5 is one prompt with
    thinking on (101.3 with it off). HALO's working pack is UD-Q4_K_XL, which reads fewer bytes per token
    than Q8_0, so passing 102.9 on it does not by itself show HALO is faster than the fork.
  - **Before quoting a win:** run stock llama.cpp and the fork (branch `qwen4-strix-halo`) on the EVO-X2 with
    HALO's file and prompts, and AMD's runtime with its own model on the same prompts. The measured
    numbers then replace the ones above.
  - Sources: [1] amd.com, "Day-0 Qwen4-35B-A3B on AMD Ryzen AI Max Processor" (2026-12-09);
    [2] github.com/sudoingX/qwen4-35b-mtp, `strix-halo/`; [3] the same repository's README;
    [4] github.com/hogeheer499-commits/strix-halo-guide.
- **Pack.** Loader work was checked against unsloth UD-Q4_K_XL (two shards, embedded MTP). It is the
  working pack, not yet an owner decision; new efficiency NFRs for this model are also still open.
- **Status.** The serving engine, the Vulkan backend and the CLI do not run Qwen4 yet.
