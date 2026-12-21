"""Generate a tiny random Qwen4 ("qwen4exp") GGUF and its llama.cpp reference outputs.

The tiny model keeps every structural property of Qwen4-35B-A3B that the runtime must get right
(DECISIONS.md D-018): hyper-connections, sigmoid-gated DeltaNet layers, QSA attention every 4th
layer with a budget far below the prompt length, a sparse MoE with a shared expert, one PLE layer
with multipliers above 2^32, and an MTP block. Weights are random, so only numerics are tested.

  uv run --with numpy python python/tools/make_tiny_qwen4.py --llama-cpp <checkout> [--out DIR]

<checkout> is a llama.cpp tree with qwen4exp support, built with shared libraries in build/bin.
Outputs (default ~/halo-ref/tiny_qwen4):
  tiny.gguf                      merged projections, as the converter writes them
  tiny-separate.gguf             the same weights with the merged projections split
  tiny-split-0000{1,2}-of-00002.gguf   the PLE table alone in the second shard, as published
  golden.json + golden.bin       tokens and little-endian f32 tensors from tools/qwen4_oracle.cpp
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

E, HC, RANK, HEADS, KV, HD = 64, 4, 16, 4, 2, 32
KH, VH, SD, CONV = 2, 4, 16, 4
EXPERTS, USED, FF = 8, 3, 48
IH, ID, BUDGET, BLOCK = 2, 16, 16, 4
LAYERS, PLE_LAYER, NGRAM, PER_GRAM, ROW, PLE_K = 8, 1, 3, 2, 16, 4
WORDS = ["hello", "Ġworld", "he", "ll", "Ġw", "or"]
MERGES = ["h e", "l l", "Ġ w", "o r"]  # "hello" and "Ġworld" are not reachable by merging
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def byte_tokens() -> list[str]:
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extra = iter(range(256, 512))
    return [chr(b) if b in keep else chr(next(extra)) for b in range(256)]


def tensors(rng: np.random.Generator, vocab: int, sizes: list[int]) -> dict[str, np.ndarray]:
    def mat(n_in: int, n_out: int, scale: float = 1.0) -> np.ndarray:  # y = W x with W [out, in]
        return (rng.standard_normal((n_out, n_in)) * scale / np.sqrt(n_in)).astype(np.float32)

    def gamma(n: int) -> np.ndarray:
        return (1.0 + 0.2 * rng.standard_normal(n)).astype(np.float32)

    w: dict[str, np.ndarray] = {
        "token_embd.weight": rng.standard_normal((vocab, E)).astype(np.float32),
        "output.weight": mat(E, vocab, 4.0),
        "output_hc_norm.weight": gamma(HC * E),
        "output_hc_down.weight": mat(HC * E, RANK, 4.0),
        "output_hc_up.weight": mat(RANK, HC * E, 2.0),
        "per_layer_token_embd.weight": rng.standard_normal((sum(sizes) + 7, ROW)).astype(np.float32),
    }
    kd, vd = KH * SD, VH * SD
    for il in range(LAYERS + 1):
        p = f"blk.{il}."
        for which in ("attn", "ffn"):
            w[p + f"hc_{which}_norm.weight"] = gamma(HC * E)
            w[p + f"hc_{which}_down_inject.weight"] = mat(HC * E, RANK + HC, 4.0)
            w[p + f"hc_{which}_up.weight"] = mat(RANK, HC * E, 2.0)
        if il == LAYERS or (il + 1) % 4 == 0:
            w[p + "attn_q.weight"] = mat(E, 2 * HEADS * HD, 2.0)
            w[p + "attn_k.weight"] = mat(E, KV * HD)
            w[p + "attn_v.weight"] = mat(E, KV * HD)
            w[p + "attn_output.weight"] = mat(HEADS * HD, E)
            w[p + "attn_q_norm.weight"] = gamma(HD)
            w[p + "attn_k_norm.weight"] = gamma(HD)
            w[p + "indexer.q_proj.weight"] = mat(E, IH * ID)
            w[p + "indexer.k_proj.weight"] = mat(E, ID)
            w[p + "indexer.q_norm.weight"] = gamma(ID)
            w[p + "indexer.k_norm.weight"] = gamma(ID)
        else:
            w[p + "attn_qkv_gate.weight"] = mat(E, 2 * kd + vd + vd, 2.0)
            w[p + "ssm_conv1d.weight"] = (0.5 * rng.standard_normal((2 * kd + vd, CONV))).astype(np.float32)
            w[p + "ssm_dt.bias"] = rng.uniform(-4, 0, VH).astype(np.float32)
            w[p + "ssm_a"] = (-np.exp(rng.uniform(0, 1.5, VH))).astype(np.float32)
            w[p + "ssm_beta_alpha.weight"] = mat(E, 2 * VH)
            w[p + "ssm_norm.weight"] = gamma(SD)
            w[p + "ssm_out.weight"] = mat(vd, E)
        w[p + "ffn_gate_inp.weight"] = mat(E, EXPERTS, 2.0)
        for name, i, o in (("gate", E, FF), ("up", E, FF), ("down", FF, E)):
            w[p + f"ffn_{name}_exps.weight"] = np.stack([mat(i, o, 2.0) for _ in range(EXPERTS)])
            w[p + f"ffn_{name}_shexp.weight"] = mat(i, o, 2.0)
        w[p + "ffn_gate_inp_shexp.weight"] = mat(E, 1, 2.0)[0]
    p = f"blk.{PLE_LAYER}."
    w[p + "ple_key.weight"] = mat(E, HC * E)
    w[p + "ple_value.weight"] = mat(E, E)
    for n in ("key", "query", "conv"):
        w[p + f"ple_norm_{n}.weight"] = gamma(HC * E)
    w[p + "ple_conv1d.weight"] = (0.5 * rng.standard_normal((HC * E, PLE_K))).astype(np.float32)
    p = f"blk.{LAYERS}.nextn."
    w[p + "eh_proj.weight"] = mat(2 * E, E)
    w[p + "enorm.weight"] = gamma(E)
    w[p + "hnorm.weight"] = gamma(HC * E)
    w[p + "hc_head_norm.weight"] = gamma(HC * E)
    w[p + "hc_head_down.weight"] = mat(HC * E, RANK, 4.0)
    w[p + "hc_head_up.weight"] = mat(RANK, HC * E, 2.0)
    return w


def separate(w: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    rules = {"attn_down_inject": ("hc_attn_down", "hc_attn_inject", RANK), "ffn_down_inject": ("hc_ffn_down", "hc_ffn_inject", RANK),
             "attn_qkv_gate": ("attn_qkv", "attn_gate", 2 * KH * SD + VH * SD), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha", VH)}
    out = {}
    for name, t in w.items():
        rule = next((r for k, r in rules.items() if name.endswith(k + ".weight")), None)
        if rule is None:
            out[name] = t
            continue
        blk = ".".join(name.split(".")[:2])
        out[f"{blk}.{rule[0]}.weight"], out[f"{blk}.{rule[1]}.weight"] = t[: rule[2]], t[rule[2]:]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path.home() / "halo-ref" / "tiny_qwen4")
    a = ap.parse_args()
    sys.path.insert(0, str(a.llama_cpp / "gguf-py"))
    import gguf

    a.out.mkdir(parents=True, exist_ok=True)
    toks = byte_tokens() + WORDS + SPECIAL
    eos = len(toks) - len(SPECIAL)
    sizes = [53, 59, 61, 67]
    offsets = [0, 53, 112, 173]
    w = tensors(np.random.default_rng(20261221), len(toks), sizes)
    T = gguf.GGUFValueType

    def metadata(g) -> None:
        k = "qwen4exp."
        for name, v in {
            "block_count": LAYERS + 1, "context_length": 4096, "embedding_length": E, "nextn_predict_layers": 1,
            "attention.head_count": HEADS, "attention.head_count_kv": KV, "attention.key_length": HD, "attention.value_length": HD,
            "attention.indexer.head_count": IH, "attention.indexer.key_length": ID, "attention.indexer.top_k": BUDGET,
            "rope.dimension_count": HD // 2, "ssm.conv_kernel": CONV, "ssm.state_size": SD, "ssm.group_count": KH,
            "ssm.time_step_rank": VH, "ssm.inner_size": VH * SD, "full_attention_interval": 4,
            "hyper_connection.count": HC, "hyper_connection.low_rank": RANK, "expert_count": EXPERTS, "expert_used_count": USED,
            "expert_feed_forward_length": FF, "expert_shared_feed_forward_length": FF, "ple.ngram_size": NGRAM,
            "ple.heads_per_ngram": PER_GRAM, "ple.conv_kernel": PLE_K, "ple.eos_token_id": eos,
            "embedding_length_per_layer_input": ROW,
        }.items():
            g.add_uint32(k + name, v)
        g.add_float32(k + "attention.layer_norm_rms_epsilon", 1e-6)
        g.add_float32(k + "rope.freq_base", 1e7)
        g.add_array(k + "rope.dimension_sections", [3, 3, 2, 0])
        g.add_array(k + "attention.compress_ratios", [BLOCK if i == LAYERS or (i + 1) % 4 == 0 else 0 for i in range(LAYERS + 1)])
        g.add_array(k + "ple.layers", [PLE_LAYER])
        for name, v in {"layer_multipliers": [23456789012347, 17592186044423, 9876543210987], "head_offsets": offsets,
                        "head_vocab_sizes": sizes}.items():
            g.add_key_value(k + "ple." + name, v, T.ARRAY, T.UINT64)
        g.add_tokenizer_model("gpt2")
        g.add_tokenizer_pre("qwen4")
        g.add_token_list(toks)
        g.add_token_types([1] * eos + [3] * len(SPECIAL))
        g.add_token_merges(MERGES)
        g.add_eos_token_id(eos + 2)

    def write(path: Path, weights: dict[str, np.ndarray], split: tuple[int, int, int] | None = None, meta: bool = True) -> None:
        g = gguf.GGUFWriter(path, "qwen4exp")
        if meta:
            metadata(g)
        if split:
            g.add_uint16("split.no", split[0])
            g.add_uint16("split.count", split[1])
            g.add_int32("split.tensors.count", split[2])
        for name, t in weights.items():
            g.add_tensor(name, t)
        g.write_header_to_file()
        g.write_kv_data_to_file()
        g.write_tensors_to_file()
        g.close()

    write(a.out / "tiny.gguf", w)
    write(a.out / "tiny-separate.gguf", separate(w))
    table = "per_layer_token_embd.weight"
    write(a.out / "tiny-split-00001-of-00002.gguf", {k: v for k, v in w.items() if k != table}, (0, 2, len(w)))
    write(a.out / "tiny-split-00002-of-00002.gguf", {table: w[table]}, (1, 2, len(w)), meta=False)

    # A long prompt (the QSA budget is 16 cells), EOS tokens inside it for the PLE window, and a short one.
    rng = np.random.default_rng(7)
    long = rng.integers(0, eos, 90)
    long[[0, 20, 21, 47]] = eos
    prompts = [long.tolist(), rng.integers(0, eos, 11).tolist()]
    (a.out / "prompts.txt").write_text("\n".join(" ".join(map(str, p)) for p in prompts) + "\n")

    lib = a.llama_cpp / "build" / "bin"
    exe = a.out / "qwen4_oracle"
    subprocess.run(["c++", "-std=c++17", "-O2", str(Path(__file__).with_name("qwen4_oracle.cpp")), "-I", str(a.llama_cpp / "include"),
                    "-I", str(a.llama_cpp / "ggml/include"), "-L", str(lib), f"-Wl,-rpath,{lib}", "-lllama", "-lggml", "-lggml-base",
                    "-o", str(exe)], check=True)
    subprocess.run([str(exe), str(a.out)], check=True)


if __name__ == "__main__":
    main()
