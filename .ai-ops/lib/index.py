"""registry/index.json: precomputed lookup tables for the sync hooks (dict lookups only at runtime).

Built by `ai-ops analyze` and `ai-ops promote`. Hooks call load() and never scan the registry.
"""
import os
import re

from common import REGISTRY, load_json, write_json, config

STOP = set("""a an and are as at be by can do does for from get how i in is it its me my of on or our please run
should so that the this to up us we what when where which why will with you your use using make new add fix
el la de que en los las un una por para con es lo y o se del al""".split())

INDEX = os.path.join(REGISTRY, "index.json")


def terms(text):
    return sorted({w for w in re.findall(r"[a-z][a-z0-9_-]{2,}", (text or "").lower()) if w not in STOP})


def _err_msg(e):
    head = "Known error %s (seen %d× in %d sessions)" % (e["id"], e.get("count", 0), e.get("n_sessions", 0))
    if e.get("cause") or e.get("fix_steps"):
        fix = "; ".join(e.get("fix_steps") or [])
        if e.get("script"):
            fix = (fix + "; " if fix else "") + "or run " + e["script"]
        return ("%s: %s Fix: %s" % (head, e.get("cause") or "", fix or "see " + (e.get("skill") or "registry")))[:800]
    t0 = (e.get("fix_trajectories") or [{}])[0]
    tr = t0.get("steps") or [] if (t0.get("count") or 0) >= 2 else []
    if tr:
        steps = " → ".join(s.split(":", 1)[-1][:80] for s in tr[-4:])
        return ("%s. Past recovery in this repo: %s" % (head, steps))[:800]
    return None


def build():
    from signatures import sig_tokens
    errors = load_json(os.path.join(REGISTRY, "known_errors.json"), []) or []
    scripts = load_json(os.path.join(REGISTRY, "scripts.json"), []) or []
    skills = load_json(os.path.join(REGISTRY, "skills.json"), []) or []
    patterns = {p["id"]: p for p in load_json(os.path.join(REGISTRY, "patterns.json"), []) or []}
    idx = {"v": 1, "errors": {}, "error_tokens": [], "first_sig": {}, "known_bad": [], "terms": {}, "refs": {}, "families": {},
           "known_hashes": sorted(e["error_sig_hash"] for e in errors if e.get("error_sig_hash"))}
    for e in errors:
        if not (e.get("repeated") or e.get("cause")):
            continue
        msg = _err_msg(e)
        if not msg:
            continue
        idx["errors"][e["error_sig_hash"]] = {"id": e["id"], "msg": msg}
        idx["error_tokens"].append([e["error_sig_hash"], sorted(sig_tokens(e.get("error_sig_text")))])
    for s in scripts:
        ref = "script:" + s["name"]
        idx["refs"][ref] = "%s (`%s`)" % (s.get("purpose", "")[:80], s["path"])
        for pid in s.get("replaces_patterns") or []:
            p = patterns.get(pid)
            if p and p.get("class") in ("D0", "D1", "D2") and p.get("steps"):
                first = next((x for x in p["steps"] if x != "explore"), None)
                if first:
                    idx["first_sig"][first] = {"script": s["path"], "pattern": pid}
                if p.get("family"):  # hot-command family: any variant sharing the first sub-commands
                    idx["families"][p["family"]] = {"script": s["path"], "pattern": pid}
        for t in terms(s["name"].replace("-", " ") + " " + s.get("purpose", "") + " " + " ".join(s.get("keywords") or [])):
            idx["terms"].setdefault(t, []).append(ref)
    for s in skills:
        if s.get("user_only"):
            continue
        ref = "skill:" + s["name"]
        idx["refs"][ref] = "/%s (skill)" % s["name"]
        for t in terms(s["name"].replace("-", " ") + " " + " ".join(s.get("keywords") or [])):
            idx["terms"].setdefault(t, []).append(ref)
    for b in config().get("known_bad") or []:
        if b.get("regex") and b.get("fix"):
            idx["known_bad"].append([b["regex"], b["fix"][:300], b.get("id", "")])
    write_json(INDEX, idx)
    return idx


_cache = None


def load():
    global _cache
    if _cache is None:
        _cache = load_json(INDEX, {}) or {}
    return _cache
