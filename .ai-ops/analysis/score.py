"""Determinism classes (3.7), risk, savings and priority; stable pattern ids in registry/patterns.json.

D0 fixed: identical exact steps in every occurrence.
D1 parameterized: same signatures, <= 3 varying slots.
D2 rule-based: <= 3 exact variants.
J judgment: anything else, or any step that edits/writes content (content needs understanding).
"""
import hashlib
import re
import time

JUDGMENT_INTENTS = {"edit", "write", "subagent"}
# inline code whose body the signature hides: same signature, different program each time
INLINE_CODE = re.compile(r"<HEREDOC>|<SUBST>|\b(python3?|node|bun|deno|ruby|perl) (-c|-e|-) <STR>|\b(bash|sh|zsh) -c <STR>|-e <STR>")


READ_ONLY = {"git", "read", "search"}


def classify(p):
    if set(p.get("intents") or []) & JUDGMENT_INTENTS:
        return "J"
    if p.get("exact_variants", 99) > 1 and any(INLINE_CODE.search(s or "") for s in p.get("steps") or []):
        return "J"
    if p.get("sig_variants", 1) > 1:
        # a family of variants of one snippet: one script printing the union serves all of them
        # when every variant only reads (git queries, cat, grep); otherwise only few variants qualify
        if set(p.get("intents") or []) <= READ_ONLY and not any(re.search(r"\bgit (push|commit|reset|checkout|switch|rebase|merge|stash|add|rm|clean)\b", v) for v in p.get("variants") or []):
            return "D2"
        return "D2" if p["sig_variants"] <= 3 else "J"
    if p.get("exact_variants", 99) <= 1:
        return "D0"
    if len(p.get("varying_slots") or {}) <= 3:
        return "D1"
    if p.get("exact_variants", 99) <= 3:
        return "D2"
    return "J"


def risk(p, cfg):
    rx = re.compile(cfg.get("risk_patterns") or r"$^")
    if set(p.get("intents") or []) & {"deploy", "db"}:
        return "high"
    texts = list(p.get("steps") or [])
    for ex in p.get("examples") or []:
        texts += [s or "" for s in ex.get("steps") or []]
    return "high" if any(rx.search(t or "") for t in texts) else "low"


def action_for(p, cls, rsk):
    """What to do with a candidate. 'observe' = keep in the report, no proposal: a script wrapping
    one or two short commands saves nothing, the agent types them as cheaply as the script name."""
    if p["kind"] == "hot" and (p.get("median_output_bytes") or 0) >= 8000:
        return "compact-wrapper"
    if cls == "J":
        return "skill"
    if (p.get("n_subs") or 1) < 3:
        return "observe"
    return "script"


def pid_key(p):
    return hashlib.sha1(p["key"].encode()).hexdigest()[:12]


def score_all(pats, cfg, errors, days):
    rep_err_sigs = {e["error_sig_hash"] for e in errors if e.get("repeated")}
    for p in pats:
        cls = classify(p)
        rsk = risk(p, cfg)
        freq = p["occurrences"] * 30.0 / max(days, 1)
        saved = freq * p["median_tokens"] * 0.9
        # repeated_error_bonus: the procedure hits errors seen in >= 2 sessions, so a script with
        # precondition checks would also prevent those
        hits = set(p.get("error_sigs") or []) & rep_err_sigs
        bonus = 0.25 * saved if hits else 0
        p["repeated_errors"] = sorted(hits)
        mult = 1.0 if cls in ("D0", "D1", "D2") else 0.3
        p.update({"class": cls, "risk": rsk, "freq_30d": round(freq, 1),
                  "est_tokens_saved_30d": int(saved),
                  "priority": int(saved * p.get("success_rate", 0) * mult + bonus),
                  "action": action_for(p, cls, rsk)})
    return sorted(pats, key=lambda p: -p["priority"])


def merge_registry(pats, existing):
    """Assign stable P-#### ids; keep status/notes of known patterns; mark vanished ones."""
    by_key = {e.get("hash"): e for e in existing}
    nxt = max([int(e["id"].split("-")[1]) for e in existing if e.get("id", "").startswith("P-")] or [0]) + 1
    out, seen = [], set()
    for p in pats:
        h = pid_key(p)
        seen.add(h)
        prev = by_key.get(h)
        ent = {k: v for k, v in p.items() if k not in ("examples",)}
        ent["sessions"] = p["sessions"][-20:]
        ent["n_sessions"] = len(p["sessions"])
        ent["examples"] = p.get("examples")
        ent["hash"] = h
        if prev:
            ent["id"] = prev["id"]
            for k in ("status", "reject_reason", "rejected_at_occurrences", "proposal", "promoted_at", "merged_into",
                      "script", "skill", "occurrences_at_promotion"):
                if k in prev:
                    ent[k] = prev[k]
        else:
            ent["id"] = "P-%04d" % nxt
            nxt += 1
            ent["status"] = "candidate"
        ent["updated"] = time.strftime("%Y-%m-%d")
        out.append(ent)
    for e in existing:
        if e.get("hash") not in seen and e.get("status") in ("proposed", "promoted", "rejected", "retired"):
            e = dict(e)
            e["seen_in_window"] = False
            out.append(e)
    return out
