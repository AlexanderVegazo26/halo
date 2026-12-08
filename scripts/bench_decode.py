#!/usr/bin/env python3
"""Decode tok/s sweep over the next.md speed flags, measured only on an idle GPU.

Runs next.md's "Verification (every step)" speed command once per variant (the baseline,
plain decode, deeper drafts, and each opt-in HALO_* flag alone) and writes a table with
tok/s, the change against the baseline, the request's draft acceptance, and whether the
greedy output is identical to the baseline's. `--variants subgroup-reduce+draft-vocab-32k`
measures several flags together (env and args merged; bitwise only if every part is).

    scripts/bench_decode.py --halo build-dev/tools/halo/halo --model Qwen3.8-27B-UD-Q4_K_XL.gguf \
        [--variants all|NAME,NAME+NAME] [--workload story|long-context|code-edit | --prompt TEXT] [-n 128] \
        [--ctx N (default: the workload's)] [--repeat 1] [--busy-max 5] [--busy-settle 10] \
        [--wait-idle 0] [--overlap-retries 0] [--draft-ids FILE] \
        [--report-dir .test-report/bench-decode]

`--draft-ids FILE` adds the `draft-ids` variant: the gathered MTP draft head over that token id
list (HALO_MTP_DRAFT_IDS, next.md step 2), e.g. from
`halo tokenize <model> --file <corpus> --rank --top 32768 > FILE`; compare it with draft-vocab-32k.

Numbers taken while another process keeps the GPU busy are not benchmarks (2026-11-14: a
24-token prompt + 4 tokens took 62 s beside a busy model server). So before every run the
script samples gpu_busy_percent; above --busy-max it runs nothing more, marks the remaining
variants "not measured", and exits 3. It samples again after every run: gpu_busy_percent is
smoothed by amdgpu, so halo's own load takes a few seconds to fade once it has exited (measured
2026-11-17 on the idle EVO-X2: 72 -> 28 after 1 s, <= 5 only after ~2.75 s). The script polls
until the reading is back under --busy-max, for up to --busy-settle seconds; a GPU still busy
after that means another process overlapped the run, so that run's tok/s is discarded the same
way instead of being reported as measured.
On a machine that shares the GPU (the EVO-X2's model server keeps it at 85-100% for most of
the day), `--wait-idle S` waits up to S seconds before each run for the reading to drop under
--busy-max instead of giving up at once, and `--overlap-retries N` reruns a run that another
process overlapped (after waiting again) up to N times before discarding it. Every tok/s that
counts still comes from a run with an idle GPU before and after it; the time waited and the
reruns are reported per variant.
Every inherited HALO_* speed flag is removed so the baseline really is the default build
behaviour.

Exit: 0 every variant measured, no failure · 1 a run failed, printed no tok/s, or a variant
that must be bitwise the baseline produced different output · 2 usage · 3 GPU busy (or
gpu_busy_percent unreadable): some variants not measured. stdlib only; safe to rerun.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_PROMPT = "The quick brown fox jumps over the lazy dog. Write a short story about it."


def _long_context_prompt() -> str:
    """A field log of 12 stations over 15 days (6047 Qwen3.8 tokens), then a question about
    it: long enough that attention over the KV cache is a real share of a decode tick, which the
    story prompt (145 rows) is not. Built from fixed tables, so it is the same text on every call."""
    stations = ("Alder", "Birch", "Cedar", "Dunmore", "Elm", "Fennel", "Granite", "Harbor", "Ivy", "Juniper",
                "Kestrel", "Linden")
    weather = ("clear skies", "overcast", "light rain", "morning fog", "wind from the north", "a late frost",
               "heavy rain")
    items = ("water pumps", "seed trays", "fence posts", "solar panels", "rain gauges", "beehives", "tool sheds",
             "irrigation valves")
    notes = ("The access road was passable.", "A school group visited in the afternoon.",
             "Supplies arrived a day late.", "The radio link dropped twice.", "Two volunteers joined the crew.",
             "The north trail was closed for repairs.", "Nothing unusual was reported.")
    lines = ["Field log of the Northern Valley stations. Each entry gives the day, the station, the number of "
             "visitors, the weather, the repairs and a note.", ""]
    for day in range(1, 16):
        for s, name in enumerate(stations):
            visitors = (37 * day + 101 * s) % 900 + 50
            lines.append(f"Day {day}, {name} station: {visitors} visitors, {weather[(5 * day + 3 * s) % len(weather)]}. "
                         f"The crew repaired {(day * (s + 1)) % 9 + 2} {items[(day + 2 * s) % len(items)]}. "
                         f"{notes[(3 * day + s) % len(notes)]}")
    lines += ["", "Question: On which day did Cedar station report the most visitors, what was the weather that "
              "day, and what did the crew repair? Answer:"]
    return "\n".join(lines)


_CODE_EDIT_SOURCE = '''\
"""Stock levels for a small parts store."""

from dataclasses import dataclass, field


@dataclass
class Item:
    sku: str
    name: str
    quantity: int
    reorder_level: int
    unit_cost_cents: int


@dataclass
class Inventory:
    items: dict[str, Item] = field(default_factory=dict)

    def add(self, item: Item) -> None:
        if item.sku in self.items:
            raise ValueError(f"duplicate sku {item.sku}")
        self.items[item.sku] = item

    def remove(self, sku: str, quantity: int) -> int:
        item = self.items[sku]
        if quantity > item.quantity:
            raise ValueError(f"only {item.quantity} of {sku} in stock")
        item.quantity -= quantity
        return item.quantity

    def restock(self, sku: str, quantity: int) -> int:
        if quantity <= 0:
            raise ValueError("restock quantity must be positive")
        item = self.items[sku]
        item.quantity += quantity
        return item.quantity

    def below_reorder_level(self) -> list[Item]:
        return sorted((i for i in self.items.values() if i.quantity <= i.reorder_level), key=lambda i: i.sku)

    def value_cents(self) -> int:
        return sum(i.quantity * i.unit_cost_cents for i in self.items.values())


def restock_all(inventory: Inventory, batch: int) -> list[str]:
    restocked = []
    for item in inventory.below_reorder_level():
        inventory.restock(item.sku, batch)
        restocked.append(item.sku)
    return restocked
'''


def _code_edit_prompt() -> str:
    """A source file, then the opening of the same file after a one-word rename: a faithful reply
    copies long spans of the prompt, which is the case n-gram (prompt-lookup) drafts are for. The
    story prompt never repeats a 3-gram, so n-gram drafting could only show its overhead there."""
    return ("Here is inventory.py:\n\n```python\n" + _CODE_EDIT_SOURCE + "```\n\n"
            "Here is the same file with the method `restock` renamed to `replenish` everywhere and nothing else "
            "changed:\n\n```python\n" + _CODE_EDIT_SOURCE.split("\n", 1)[0])


@dataclass(frozen=True)
class Workload:
    name: str
    prompt: str
    ctx: int  # default --ctx: room for the prompt plus generation
    use: str  # what it measures


WORKLOADS = {w.name: w for w in (
    Workload("story", DEFAULT_PROMPT, 4096, "the default: short prompt, every step"),
    Workload("long-context", _long_context_prompt(), 8192, "step 9 (KV formats) and attention at ~6k rows"),
    Workload("code-edit", _code_edit_prompt(), 4096, "step 11 (n-gram drafts): the reply copies the prompt"),
)}
# Prompts longer than this are also saved as <report-dir>/prompt.txt and the rerun lines read them
# from there ("$(cat f)" drops trailing newlines, so a prompt ending in one stays inline).
PROMPT_INLINE_MAX = 200

DEFAULT_BUSY_GLOB = "/sys/class/drm/card*/device/gpu_busy_percent"

# Every env var that changes decode speed or numerics. They are stripped from the inherited
# environment so only the variant's own setting is in effect.
SPEED_FLAGS = (
    "HALO_SUBGROUP_REDUCE", "HALO_MTP_DRAFT_VOCAB", "HALO_MTP_DRAFT_IDS", "HALO_GDN_REG", "HALO_GDN_DV_TILE",
    "HALO_STREAM_REUSE", "HALO_MTP_DEVICE_HIDDEN", "HALO_MTP_CHAIN", "HALO_MTP_TREE",
    "HALO_FUSE_GEMV", "HALO_FUSE_NORM", "HALO_COOPMAT", "HALO_REPACK", "HALO_KV_FP16",
    "HALO_KV_TYPE", "HALO_NGRAM_DRAFT", "HALO_VK_GEMV_WG", "HALO_VK_SYNC_EVERY", "HALO_VK_OP_TIMINGS",
    "HALO_VK_PUSH_DESCRIPTORS", "HALO_REPLAY_DECODE", "HALO_MTP_TRUNK_DEVICE_HIDDEN",
)


@dataclass(frozen=True)
class Variant:
    name: str
    step: str  # next.md step it measures
    env: dict = field(default_factory=dict)
    args: tuple = ()
    # False when the variant may legitimately change greedy output (lossy KV storage, fp16
    # GEMM products): its output is reported, not required to equal the baseline's.
    bitwise: bool = True


VARIANTS = (
    Variant("baseline", "-", {}, ()),
    Variant("plain", "-", {}, ("--mtp-draft", "0")),
    Variant("mtp-draft-3", "5", {}, ("--mtp-draft", "3")),
    Variant("subgroup-reduce", "1", {"HALO_SUBGROUP_REDUCE": "1"}),
    Variant("draft-vocab-32k", "2", {"HALO_MTP_DRAFT_VOCAB": "32768"}),
    # The register-resident GDN decode is the default since 2026-12-04: this measures the reference shader.
    Variant("gdn-ref", "3", {"HALO_GDN_REG": "0"}),
    Variant("gdn-dv-tile-32", "3", {"HALO_GDN_DV_TILE": "32"}),
    Variant("stream-reuse", "4", {"HALO_STREAM_REUSE": "1"}),
    Variant("push-descriptors", "4", {"HALO_VK_PUSH_DESCRIPTORS": "1"}),
    Variant("mtp-device-hidden", "4", {"HALO_MTP_DEVICE_HIDDEN": "1"}),
    # The device-hidden draft depths alone, the trunk rows still uploaded for the depth-1 catch-up: the difference
    # to "mtp-device-hidden" is the trunk device rows (SpecConfig::trunk_device_hidden).
    Variant("mtp-device-hidden-host-trunk", "4", {"HALO_MTP_DEVICE_HIDDEN": "1", "HALO_MTP_TRUNK_DEVICE_HIDDEN": "0"}),
    Variant("mtp-chain", "4", {"HALO_MTP_CHAIN": "1"}),
    # Plain decode (MTP off) replaying its kept recording: compare with "plain", not the MTP baseline.
    Variant("replay-decode", "4", {"HALO_REPLAY_DECODE": "1"}, ("--mtp-draft", "0")),
    # MTP on (per-depth drafting, the default): the greedy verify steps replay; compare with the MTP baseline.
    Variant("replay-mtp", "4", {"HALO_REPLAY_DECODE": "1"}),
    # Chained drafting with the fused draft + verify tick replaying its kept recording: compare with "mtp-chain".
    Variant("replay-mtp-chain", "4", {"HALO_REPLAY_DECODE": "1", "HALO_MTP_CHAIN": "1"}),
    # Device-hidden draft depths replaying their kept recordings (slice 3f): compare with "mtp-device-hidden".
    Variant("replay-mtp-device-hidden", "4", {"HALO_REPLAY_DECODE": "1", "HALO_MTP_DEVICE_HIDDEN": "1"}),
    # The same with the trunk rows uploaded for the depth-1 catch-up: the difference to "replay-mtp-device-hidden" is
    # the trunk device rows under replay (slice 3h: that catch-up replays through its own kept MTP recording).
    Variant("replay-mtp-device-hidden-host-trunk", "4",
            {"HALO_REPLAY_DECODE": "1", "HALO_MTP_DEVICE_HIDDEN": "1", "HALO_MTP_TRUNK_DEVICE_HIDDEN": "0"}),
    Variant("mtp-tree", "5", {"HALO_MTP_TREE": "1"}),
    Variant("fuse-gemv", "6", {"HALO_FUSE_GEMV": "all"}),
    Variant("coopmat", "7", {"HALO_COOPMAT": "1"}, bitwise=False),
    Variant("repack", "8", {"HALO_REPACK": "1"}),
    Variant("kv-fp16", "9", {"HALO_KV_FP16": "1"}, bitwise=False),
    Variant("kv-q8", "9", {"HALO_KV_TYPE": "q8"}, bitwise=False),
    Variant("fuse-norm", "10", {"HALO_FUSE_NORM": "1"}),
    Variant("ngram", "11", {"HALO_NGRAM_DRAFT": "1"}),
)

# Needs a file (--draft-ids), so it is not in VARIANTS: `all` includes it only when the file is given.
DRAFT_IDS = "draft-ids"

_TPS = re.compile(r"\[halo\] prompt (\d+) tokens, generated (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s decode\), finish (\w+)")
_DRAFTS = re.compile(r"\[halo\] drafts (\d+) accepted of (\d+) proposed(?: \(([\d.]+)%\))?(.*)$")


@dataclass
class Result:
    name: str
    step: str
    env: dict
    args: list
    bitwise: bool
    status: str = "not measured"  # measured | failed | not measured
    note: str = ""
    tps: list = field(default_factory=list)
    tps_median: float | None = None
    vs_baseline_pct: float | None = None
    prompt_tokens: int | None = None
    generated: int | None = None
    drafts: str = ""
    same_output: bool | None = None
    busy_before: int | None = None
    busy_after: int | None = None  # highest sample right after the last run that finished
    idle_wait_s: float = 0.0  # seconds spent waiting for an idle GPU before this variant's runs
    overlap_reruns: int = 0  # runs discarded as overlapped and run again (--overlap-retries)
    command: str = ""


def gpu_busy(pattern: str, samples: int, interval: float) -> int | None:
    """Highest gpu_busy_percent over `samples` reads of every matching file; None if unreadable."""
    files = sorted(glob.glob(pattern))
    worst = None
    for i in range(max(1, samples)):
        for f in files:
            try:
                v = int(Path(f).read_text().strip())
            except (OSError, ValueError):
                continue
            worst = v if worst is None else max(worst, v)
        if i + 1 < samples:
            time.sleep(interval)
    return worst


def clean_env(base: dict) -> tuple[dict, list]:
    env = {k: v for k, v in base.items() if k not in SPEED_FLAGS}
    return env, sorted(k for k in base if k in SPEED_FLAGS)


def parse_run(stderr: str) -> dict:
    out: dict = {}
    for line in stderr.splitlines():
        if m := _TPS.search(line):
            out.update(prompt_tokens=int(m[1]), generated=int(m[2]), tps=float(m[4]), finish=m[5])
        elif m := _DRAFTS.search(line):
            out["drafts"] = line.strip().removeprefix("[halo] ")
    return out


def wait_settled(a) -> int | None:
    """Busy reading once halo's own load has faded: polls until <= --busy-max or --busy-settle
    seconds have passed, and returns the last reading (None if unreadable)."""
    deadline = time.monotonic() + a.busy_settle
    while True:
        busy = gpu_busy(a.busy_file, a.busy_samples, a.busy_interval)
        if busy is None or busy <= a.busy_max or time.monotonic() >= deadline:
            return busy
        time.sleep(max(a.busy_interval, 0.05))


WAIT_POLL_S = 5.0  # seconds between busy readings while --wait-idle waits


def wait_idle(a) -> tuple[int | None, float]:
    """Busy reading before a run: with --wait-idle, polls until <= --busy-max or the wait has
    run out. Returns the last reading (None if unreadable: never waited on) and the seconds waited."""
    start = time.monotonic()
    deadline = start + a.wait_idle
    while True:
        busy = gpu_busy(a.busy_file, a.busy_samples, a.busy_interval)
        left = deadline - time.monotonic()
        if busy is None or busy <= a.busy_max or left <= 0:
            return busy, time.monotonic() - start
        time.sleep(min(WAIT_POLL_S, left))


# bash $'...' escapes: a prompt with a newline still reruns from a single summary.md line.
_ANSI_C = {"\\": "\\\\", "'": "\\'", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def speed_command(v: Variant, a) -> tuple[list, str]:
    """The variant's speed command as argv, and as the shell line that reruns it alone."""
    cmd = [a.halo, "run", a.model, "-p", a.prompt, "--raw", "--temperature", "0", "-n", str(a.max_tokens),
           "--ctx", str(a.ctx), "--parallel", "1", *v.args]
    words = list(map(shlex.quote, cmd))
    if a.prompt_file:  # a long prompt would bury the command: read it back from the report's copy
        words[4] = f'"$(cat {shlex.quote(str(a.prompt_file))})"'
    elif any(c in a.prompt for c in "\n\r\t"):  # keep the rerun command on one line
        words[4] = "$'" + "".join(_ANSI_C.get(c, c) for c in a.prompt) + "'"
    return cmd, " ".join([*(f"{k}={shlex.quote(x)}" for k, x in v.env.items()), *words])


def run_variant(v: Variant, a, env: dict) -> tuple[Result, list]:
    cmd, line = speed_command(v, a)
    r = Result(v.name, v.step, dict(v.env), list(v.args), v.bitwise, command=line)
    outputs = []
    for i in range(a.repeat):
        attempt = 0
        while True:
            busy, waited = wait_idle(a)
            r.idle_wait_s += waited
            if i == 0 and attempt == 0:
                r.busy_before = busy
            if busy is None:
                r.note = f"gpu_busy_percent unreadable ({a.busy_file}): idle GPU not confirmed"
                r.tps = []
                return r, outputs
            if busy > a.busy_max:
                r.note = f"GPU busy {busy}% > {a.busy_max}% before run {i + 1}" + (
                    f" (still after waiting {a.wait_idle:g} s)" if a.wait_idle else "")
                r.tps = []
                return r, outputs
            try:
                p = subprocess.run(cmd, env={**env, **v.env}, capture_output=True, text=True, timeout=a.timeout)
            except subprocess.TimeoutExpired:
                r.status, r.note = "failed", f"timed out after {a.timeout} s"
                return r, outputs
            info = parse_run(p.stderr)
            if p.returncode != 0 or "tps" not in info:
                tail = " | ".join(p.stderr.strip().splitlines()[-3:])
                r.status, r.note = "failed", f"exit {p.returncode}{'' if 'tps' in info else ', no tok/s line'}: {tail}"
                return r, outputs
            # halo has exited, so its own work is done once its smoothed load has faded: a GPU
            # still busy after the settle window was shared with another process during the run,
            # and the run's tok/s is not a benchmark. With --overlap-retries it is run again once
            # the GPU is idle (an unreadable reading is never retried).
            after = wait_settled(a)
            r.busy_after = after
            if after is not None and after > a.busy_max and attempt < a.overlap_retries:
                attempt += 1
                r.overlap_reruns += 1
                continue
            if after is None or after > a.busy_max:
                seen = "unreadable" if after is None else f"{after}% > {a.busy_max}%"
                r.note = (f"GPU busy {seen} right after run {i + 1} (still after {a.busy_settle:g} s settle): "
                          "another process overlapped it, tok/s discarded"
                          + (f" after {attempt} rerun(s)" if attempt else ""))
                r.tps = []
                return r, []
            break
        r.tps.append(info["tps"])
        r.prompt_tokens, r.generated = info["prompt_tokens"], info["generated"]
        r.drafts = info.get("drafts", "")
        outputs.append(p.stdout)
    if len(set(outputs)) > 1:
        r.status, r.note = "failed", "greedy output changed between repeats"
        return r, outputs
    r.status = "measured"
    r.tps_median = statistics.median(r.tps)
    if r.overlap_reruns:
        r.note = f"{r.overlap_reruns} overlapped run(s) discarded and run again"
    return r, outputs


def combine(name: str, parts: list[Variant]) -> Variant:
    """One variant that applies every part's flags at once (`a+b`): its env and args merged, bitwise
    only if every part is. Parts that set the same HALO_* knob or both pass CLI args (e.g. two
    --mtp-draft depths) can't be combined: one would silently override the other."""
    env: dict = {}
    args: list = []
    for p in parts:
        clash = sorted(k for k in p.env if k in env)
        if clash:
            raise SystemExit(f"bench_decode: variant {name}: {p.name} sets {', '.join(clash)} again")
        if p.args and args:
            raise SystemExit(f"bench_decode: variant {name}: {p.name} passes {' '.join(p.args)} after "
                             f"{' '.join(args)}; only one part may set CLI args")
        env.update(p.env)
        args += p.args
    return Variant(name, "+".join(p.step for p in parts), env, tuple(args), all(p.bitwise for p in parts))


def draft_ids_variant(path: str) -> Variant:
    """next.md step 2's gathered draft head over a frequency list (`halo tokenize --rank --top N`)."""
    return Variant(DRAFT_IDS, "2", {"HALO_MTP_DRAFT_IDS": str(Path(path).resolve())})


def select(names: str, draft_ids: str | None = None) -> list[Variant]:
    known = list(VARIANTS) + ([draft_ids_variant(draft_ids)] if draft_ids else [])
    if names == "all":
        return known
    by_name = {v.name: v for v in known}
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    if not draft_ids and any(p == DRAFT_IDS for n in wanted for p in n.split("+")):
        raise SystemExit(f"bench_decode: variant {DRAFT_IDS} needs --draft-ids FILE (a token id list, most frequent "
                         "first: halo tokenize <model> --file <corpus> --rank --top 32768)")
    for n in wanted:
        if {DRAFT_IDS, "draft-vocab-32k"} <= set(n.split("+")):
            raise SystemExit(f"bench_decode: variant {n}: the draft-ids list replaces the draft-vocab prefix, "
                             "so the combination would measure draft-ids alone")
    unknown = [p for n in wanted for p in n.split("+") if p not in by_name]
    if unknown:
        raise SystemExit(f"bench_decode: unknown variant(s) {', '.join(unknown)}; known: {', '.join(by_name)}")
    chosen = []
    for n in wanted:
        parts = n.split("+")
        if len(parts) == 1:
            chosen.append(by_name[n])
            continue
        if len(set(parts)) != len(parts) or "baseline" in parts:
            raise SystemExit(f"bench_decode: variant {n}: a combination needs distinct parts other than baseline")
        chosen.append(combine(n, [by_name[p] for p in parts]))
    # The baseline always runs first: every comparison is against it.
    return [by_name["baseline"], *(v for v in chosen if v.name != "baseline")]


def write_report(a, results: list[Result], stripped: list, rc: int) -> Path:
    d = Path(a.report_dir)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"halo": a.halo, "model": a.model, "workload": a.workload, "prompt": a.prompt,
            "prompt_file": str(a.prompt_file) if a.prompt_file else None, "max_tokens": a.max_tokens, "ctx": a.ctx,
            "repeat": a.repeat, "busy_max": a.busy_max, "busy_settle": a.busy_settle, "wait_idle": a.wait_idle,
            "overlap_retries": a.overlap_retries, "stripped_env": stripped,
            "exit": rc,
            "date": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    (d / "bench-decode.json").write_text(json.dumps({"meta": meta, "results": [asdict(r) for r in results]}, indent=2) + "\n")
    lines = [f"# Decode sweep: {'PASS' if rc == 0 else 'GPU BUSY: not measured' if rc == 3 else 'FAIL'}", "",
             f"- model `{a.model}`, workload `{a.workload}`, `-n {a.max_tokens} --ctx {a.ctx}`, {a.repeat} run(s) per variant (median), "
             f"busy limit {a.busy_max}%, {meta['date']}"]
    if a.wait_idle or a.overlap_retries:
        waited = sum(r.idle_wait_s for r in results)
        reruns = sum(r.overlap_reruns for r in results)
        lines.append(f"- waited up to {a.wait_idle:g} s for an idle GPU before each run ({waited:.0f} s in all); "
                     f"{reruns} overlapped run(s) run again (up to {a.overlap_retries} per run)")
    if stripped:
        lines.append(f"- removed from the inherited environment: {', '.join(stripped)}")
    lines += ["", "| variant | step | tok/s | vs baseline | drafts | output == baseline | status |", "|---|---|---|---|---|---|---|"]
    for r in results:
        tps = f"{r.tps_median:.2f}" if r.tps_median is not None else "-"
        vs = f"{r.vs_baseline_pct:+.1f}%" if r.vs_baseline_pct is not None else "-"
        same = "-" if r.same_output is None else "yes" if r.same_output else ("NO" if r.bitwise else "no (lossy, allowed)")
        status = r.status + (f": {r.note}" if r.note else "")
        lines.append(f"| {r.name} | {r.step} | {tps} | {vs} | {r.drafts.replace('|', '/') or '-'} | {same} | {status} |")
    lines += ["", "Rerun one variant:", ""]
    lines += [f"- {r.name}: `{r.command}`" for r in results]
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--halo", required=True, help="halo CLI binary (Vulkan build)")
    ap.add_argument("--model", required=True)
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--prompt", help="custom prompt text (default: the story workload's prompt)")
    which.add_argument("--workload", choices=list(WORKLOADS), default="story",
                       help="built-in prompt: " + "; ".join(f"{w.name} = {w.use}" for w in WORKLOADS.values()))
    ap.add_argument("-n", "--max-tokens", type=int, default=128)
    ap.add_argument("--ctx", type=int, help="context size (default: the workload's, 4096 for story and --prompt)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--variants", default="all",
                    help="all, or a comma list; a+b runs those variants' flags together (baseline always runs first)")
    ap.add_argument("--busy-max", type=int, default=5, help="highest gpu_busy_percent allowed before a run")
    ap.add_argument("--busy-file", default=DEFAULT_BUSY_GLOB, help="glob of gpu_busy_percent files")
    ap.add_argument("--busy-samples", type=int, default=5)
    ap.add_argument("--busy-interval", type=float, default=0.2, help="seconds between busy samples")
    ap.add_argument("--busy-settle", type=float, default=10.0,
                    help="seconds a run's own smoothed GPU load may take to fade before the GPU counts as "
                         "shared with another process")
    ap.add_argument("--wait-idle", type=float, default=0.0,
                    help="seconds to wait before each run for gpu_busy_percent to drop under --busy-max "
                         "(default 0: give up at once)")
    ap.add_argument("--overlap-retries", type=int, default=0,
                    help="times a run another process overlapped is run again (after --wait-idle) "
                         "before it is discarded")
    ap.add_argument("--draft-ids", metavar="FILE",
                    help="token id list for the draft-ids variant (HALO_MTP_DRAFT_IDS, next.md step 2), most "
                         "frequent first: `halo tokenize <model> --file <corpus> --rank --top 32768 > FILE`")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per run")
    ap.add_argument("--report-dir", default=".test-report/bench-decode")
    a = ap.parse_args(argv)
    if a.repeat < 1 or a.max_tokens < 1:
        ap.error("--repeat and -n must be >= 1")
    if a.busy_settle < 0 or a.wait_idle < 0 or a.overlap_retries < 0:
        ap.error("--busy-settle, --wait-idle and --overlap-retries must be >= 0")
    w = WORKLOADS[a.workload]
    if a.prompt is not None:
        a.workload = "custom"
    else:
        a.prompt = w.prompt
    if a.ctx is None:
        a.ctx = w.ctx
    if a.draft_ids is not None and not Path(a.draft_ids).is_file():
        ap.error(f"--draft-ids: no such file: {a.draft_ids}")
    variants = select(a.variants, a.draft_ids)
    a.prompt_file = None
    if len(a.prompt) > PROMPT_INLINE_MAX and not a.prompt.endswith("\n"):
        Path(a.report_dir).mkdir(parents=True, exist_ok=True)
        a.prompt_file = Path(a.report_dir).resolve() / "prompt.txt"
        a.prompt_file.write_text(a.prompt, encoding="utf-8")
    env, stripped = clean_env(dict(os.environ))

    results: list[Result] = []
    base_out = None
    busy = False
    for v in variants:
        if busy:  # once busy, measure nothing more: a later idle moment would mix conditions
            results.append(Result(v.name, v.step, dict(v.env), list(v.args), v.bitwise, note="skipped after GPU busy",
                                  command=speed_command(v, a)[1]))
            continue
        r, outs = run_variant(v, a, env)
        results.append(r)
        if r.status == "not measured":
            busy = True
            print(f"[bench-decode] {r.name}: not measured: {r.note}", file=sys.stderr)
            continue
        if r.status != "measured":
            print(f"[bench-decode] {r.name}: {r.status}: {r.note}", file=sys.stderr)
            continue
        if v.name == "baseline":
            base_out = outs[0]
        if base_out is not None:
            r.same_output = outs[0] == base_out
            base_tps = results[0].tps_median
            if base_tps:
                r.vs_baseline_pct = 100.0 * (r.tps_median - base_tps) / base_tps
            if not r.same_output and r.bitwise:
                r.status, r.note = "failed", "greedy output differs from the baseline (must be bitwise)"
        print(f"[bench-decode] {r.name}: {r.tps_median:.2f} tok/s" if r.status == "measured"
              else f"[bench-decode] {r.name}: {r.status}: {r.note}", file=sys.stderr)

    rc = 1 if any(r.status == "failed" for r in results) else 3 if any(r.status != "measured" for r in results) else 0
    d = write_report(a, results, stripped, rc)
    print(f"[bench-decode] {'PASS' if rc == 0 else 'FAIL' if rc == 1 else 'NOT MEASURED (GPU busy)'}: {d / 'summary.md'}",
          file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
