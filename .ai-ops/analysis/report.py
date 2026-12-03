"""`ai-ops analyze` (registry update) and the markdown report (3.8)."""
import collections
import glob
import json
import os
import time

from common import REGISTRY, REPORTS, DATA, config, load_json, write_json
from dataset import Dataset
import mine_sequences
import mine_errors
import mine_outputs
import mine_conventions
import score


def _reg(name, default):
    return load_json(os.path.join(REGISTRY, name), default)


def analyze(days=30):
    cfg = config()
    ds = Dataset(days)
    errors = mine_errors.mine(ds, cfg, _reg("known_errors.json", []))
    pats = mine_sequences.mine(ds, cfg) + mine_sequences.hot_commands(ds, cfg)
    pats = score.score_all(pats, cfg, errors, days)
    registry = score.merge_registry(pats, _reg("patterns.json", []))
    top_out, wrap_cands = mine_outputs.bloat(ds, cfg)
    explore = mine_outputs.exploration(ds, cfg)
    conventions, bad = mine_conventions.mine(ds, cfg)
    write_json(os.path.join(REGISTRY, "patterns.json"), registry)
    write_json(os.path.join(REGISTRY, "known_errors.json"), errors)
    write_json(os.path.join(REGISTRY, "conventions.json"),
               {"conventions": conventions, "known_bad_candidates": bad, "exploration": explore,
                "output_bloat": top_out, "compact_wrapper_candidates": wrap_cands})
    return {"ds": ds, "patterns": registry, "errors": errors, "top_out": top_out, "wrap": wrap_cands,
            "explore": explore, "conventions": conventions, "bad": bad, "days": days}


def _fmt(n):
    n = float(n or 0)
    for u, d in (("M", 1e6), ("k", 1e3)):
        if n >= d:
            return "%.1f%s" % (n / d, u)
    return "%d" % n


def _overhead():
    t = collections.defaultdict(list)
    for line in open(os.path.join(DATA, "hook-timings.jsonl")) if os.path.exists(os.path.join(DATA, "hook-timings.jsonl")) else []:
        try:
            r = json.loads(line)
            t[r["hook"]].append(r["ms"])
        except Exception:
            pass
    out = {}
    for h, xs in t.items():
        xs.sort()
        out[h] = {"n": len(xs), "p50": round(xs[len(xs) // 2], 1), "p95": round(xs[int(len(xs) * 0.95) - 1 if len(xs) > 1 else 0], 1)}
    return out


def skill_desc_chars():
    from common import REPO
    n = c = 0
    for p in glob.glob(os.path.join(REPO, ".claude", "skills", "*", "SKILL.md")):
        txt = open(p, encoding="utf-8").read()
        if "generated_by: ai-ops" not in txt:
            continue
        n += 1
        for line in txt.splitlines()[1:]:
            if line.startswith("description:"):
                c += len(line) - len("description:")
                break
    return n, c


def render(res, since_days=7):
    ds = res["ds"]
    t = ds.totals()
    cfg = config()
    L = ["# ai-ops report %s" % time.strftime("%Y-%m-%d"), "",
         "Window: last %d days. Token figures are **estimates** from transcript usage fields." % res["days"], "",
         "## Totals", "",
         "| sessions | tasks | prompts | tool calls | failures | compactions | fresh in | cached in | out |",
         "|---|---|---|---|---|---|---|---|---|",
         "| %d | %d | %d | %d | %d | %d | %s | %s | %s |" % (
             t.get("sessions", 0), t.get("tasks", 0), t.get("prompts", 0), t.get("tool_calls", 0), t.get("failures", 0),
             t.get("compactions", 0), _fmt(t.get("tok_fresh_in")), _fmt(t.get("tok_cached_in")), _fmt(t.get("tok_out"))), ""]
    by_agent = collections.Counter()
    for sid, evs in ds.sessions.items():
        by_agent[(ds.meta.get(sid) or {}).get("harness") or (evs[0].get("harness") if evs else None) or "claude"] += 1
    L += ["Sessions by agent: " + ", ".join("%s %d" % kv for kv in by_agent.most_common()) +
          ". Token figures cover Claude Code only (other agents' history has no usage fields here).", ""]
    # token sinks by intent / signature
    by_int, by_sig = collections.Counter(), collections.Counter()
    for sid, e in ds.tool_events():
        o, f, c = e.get("_tok") or (0, 0, 0)
        by_int[e.get("intent") or "other"] += o + f
        by_sig[e.get("sig")] += o + f
    L += ["## Top token sinks (fresh in + out, est.)", "", "| intent | tokens |  | signature | tokens |", "|---|---|---|---|---|"]
    ti, ts = by_int.most_common(10), by_sig.most_common(10)
    for i in range(max(len(ti), len(ts))):
        a = ti[i] if i < len(ti) else ("", 0)
        b = ts[i] if i < len(ts) else ("", 0)
        L.append("| %s | %s | | `%s` | %s |" % (a[0], _fmt(a[1]) if a[0] else "", (b[0] or "")[:70].replace("|", "\\|"), _fmt(b[1]) if b[0] else ""))
    L += ["", "## Top candidates", "", "| id | class | action | occ | sess | success | est. tokens saved/30d | risk | pattern |", "|---|---|---|---|---|---|---|---|---|"]
    live = [p for p in res["patterns"] if p.get("seen_in_window", True) and p.get("status") not in ("rejected", "retired")]
    for p in live[:10]:
        L.append("| %s | %s | %s | %d | %d | %.0f%% | %s | %s | `%s` |" % (
            p["id"], p["class"], p["action"], p["occurrences"], p["n_sessions"], 100 * p["success_rate"],
            _fmt(p["est_tokens_saved_30d"]), p["risk"], p["key"][:90].replace("|", "\\|")))
    if not live:
        L.append("| – | | | | | | | | no pattern reached min_occurrences=%d across min_sessions=%d |" % (cfg.get("min_occurrences"), cfg.get("min_sessions")))
    L += ["", "## Output bloat", "", ("Compact-wrapper candidates (median output >= 8 KB, repeated):" if res["wrap"] else
                                      "No compact-wrapper candidate yet; largest outputs:"), "",
          "| signature | calls | median bytes | total out tokens (est.) |", "|---|---|---|---|"]
    for r in res["wrap"][:8] or res["top_out"][:5]:
        L.append("| `%s` | %d | %s | %s |" % (r["sig"][:80].replace("|", "\\|"), r["calls"], _fmt(r["median_bytes"]), _fmt(r["tool_output_tokens_est"])))
    L += ["", "## Repeated errors", "", "| id | status | count | sessions | recovery | signature |", "|---|---|---|---|---|---|"]
    rep = [e for e in res["errors"] if e.get("repeated")]
    for e in rep[:12]:
        L.append("| %s | %s | %d | %d | %.0f%% | `%s` |" % (e["id"], e["status"], e["count"], e["n_sessions"],
                                                     100 * (e.get("recovery_rate") or 0), (e.get("error_sig_text") or "")[:90].replace("|", "\\|")))
    rec = [e for e in res["errors"] if e.get("status") == "recurring"]
    if rec:
        L += ["", "**Recurring after a fix:** " + ", ".join(e["id"] for e in rec)]
    ex = res["explore"]
    if ex["top_files"]:
        L += ["", "## Repeated exploration", "", "Files read in many sessions (%d sessions total):" % ex["sessions"], ""]
        L += ["- `%s`: %d sessions" % (f, n) for f, n in ex["top_files"][:8]]
    if res["conventions"] or res["bad"]:
        L += ["", "## Conventions", ""]
        L += ["- %s: `%s` (%d%% of %d)" % (c["intent"], c["form"], 100 * c["share"], c["count"]) for c in res["conventions"][:8]]
        L += ["- known-bad candidate: `%s` fails %d%% vs `%s` %d%%" % (b["form"], 100 * b["fail_rate"], b["dominant"], 100 * b["dominant_fail_rate"]) for b in res["bad"][:5]]
    # adoption + stale
    scripts = load_json(os.path.join(REGISTRY, "scripts.json"), []) or []
    skills = load_json(os.path.join(REGISTRY, "skills.json"), []) or []
    L += ["", "## Adoption", ""]
    if not scripts and not skills:
        L.append("Nothing promoted yet.")
    used = collections.Counter()
    for sid, e in ds.tool_events():
        for s in scripts:
            if s.get("name") and s["name"] in (e.get("sig_exact") or ""):
                used[s["name"]] += 1
        if e.get("tool") == "Skill":
            used["skill:" + (e.get("sig") or "").split(":", 1)[-1]] += 1
    pats = {p["id"]: p for p in res["patterns"]}
    for s in scripts:
        manual = sum(pats.get(pid, {}).get("occurrences", 0) for pid in s.get("replaces_patterns") or [])
        L.append("- script `%s`: %d uses vs %d manual recurrences%s" % (s["name"], used[s["name"]], manual, "  **stale**" if not used[s["name"]] else ""))
    for s in skills:
        L.append("- skill `%s`: %d invocations%s" % (s["name"], used["skill:" + s["name"]], "  **stale**" if not used["skill:" + s["name"]] else ""))
    hints = collections.Counter(h.get("kind") for h in ds.hints)
    n, c = skill_desc_chars()
    ov = _overhead()
    L += ["", "## ai-ops overhead", "",
          "- hook latency: " + (", ".join("%s p50 %sms / p95 %sms (n=%d)" % (h, v["p50"], v["p95"], v["n"]) for h, v in sorted(ov.items())) or "no samples yet"),
          "- hints injected: %d (%s)" % (sum(hints.values()), ", ".join("%s %d" % kv for kv in hints.items()) or "none"),
          "- ai-ops skills: %d, description chars: %d" % (n, c)]
    # KPIs
    elig = sum(p["occurrences"] for p in res["patterns"] if p.get("class") in ("D0", "D1", "D2"))
    served = sum(used[s["name"]] for s in scripts)
    rep_n = len(rep)
    L += ["", "## KPIs", "",
          "- eligible calls served by scripts: %s" % ("%.0f%%" % (100.0 * served / (served + elig)) if served + elig else "n/a"),
          "- est. tokens saved (30d, if all D0–D2 candidates were scripts): %s" % _fmt(sum(p["est_tokens_saved_30d"] for p in res["patterns"] if p.get("class") in ("D0", "D1", "D2"))),
          "- repeated errors: %d (recurring after fix: %d)" % (rep_n, len(rec))]
    return "\n".join(L[:150]) + "\n"


def write_report(res):
    os.makedirs(REPORTS, exist_ok=True)
    path = os.path.join(REPORTS, time.strftime("%Y-%m-%d") + ".md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(render(res))
    return path
