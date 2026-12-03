"""Conventions (3.5): the dominant command form per intent, and minority forms that fail more."""
import collections

INTENTS = ("test", "lint", "format", "typecheck", "build", "install", "db", "deploy", "run")


def _form(sig):
    """First sub-command with its first two words: 'bash:pnpm vitest run <PATH.ts>' -> 'pnpm vitest run'."""
    s = (sig or "").split(":", 1)[-1].split(" && ")[0]
    words = [w for w in s.split(" ") if not w.startswith("<") and "=" not in w]
    return " ".join(words[:3])


def mine(ds, cfg):
    by = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, set()]))
    for sid, e in ds.tool_events():
        if e.get("tool") != "Bash" or e.get("intent") not in INTENTS:
            continue
        f = _form(e.get("sig"))
        if not f:
            continue
        c = by[e["intent"]][f]
        c[0] += 1; c[1] += 1 if e.get("ok") == 0 else 0; c[2].add(sid)
    conventions, bad = [], []
    for intent, forms in by.items():
        total = sum(v[0] for v in forms.values())
        if total < cfg.get("min_occurrences", 3):
            continue
        dom, (n, nf, ss) = max(forms.items(), key=lambda kv: kv[1][0])
        share = n / float(total)
        dom_fail = nf / float(n)
        if share >= 0.8 and len(ss) >= cfg.get("min_sessions", 2):
            conventions.append({"intent": intent, "form": dom, "share": round(share, 2), "count": n})
        for f, (m, mf, ms) in forms.items():
            if f == dom or m < 2:
                continue
            fr = mf / float(m)
            if fr >= dom_fail + 0.3 and mf >= 2:
                bad.append({"intent": intent, "form": f, "fail_rate": round(fr, 2), "count": m,
                            "dominant": dom, "dominant_fail_rate": round(dom_fail, 2)})
    conventions.sort(key=lambda c: -c["count"])
    bad.sort(key=lambda b: -b["count"])
    return conventions, bad
