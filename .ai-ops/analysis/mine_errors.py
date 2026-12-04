"""Error mining (3.6): group failures by signature, find recoveries, keep authored fields stable."""
import collections

from common import now_iso


def _family(sig):
    """First two words of the first sub-command: 'pnpm test' and 'pnpm install' are different families."""
    s = (sig or "").split(":", 1)[-1].split(" && ")[0]
    return " ".join(w for w in s.split(" ")[:2] if not w.startswith("<"))


def mine(ds, cfg, existing):
    K = cfg.get("recovery_window", 15)
    groups = collections.defaultdict(lambda: {"events": [], "traj": collections.Counter(), "recovered": 0})
    for sid, evs in ds.sessions.items():
        tools = [e for e in evs if e.get("tool")]
        for i, e in enumerate(tools):
            if e.get("ok") != 0 or not e.get("error_sig") or e.get("error_sig") == "denied":
                continue
            g = groups[e["error_sig"]]
            g["events"].append((sid, e))
            for j in range(i + 1, min(len(tools), i + 1 + K)):
                f = tools[j]
                if f.get("ok") == 1 and (f.get("intent") == e.get("intent") or _family(f.get("sig")) == _family(e.get("sig"))) \
                        and f.get("intent") not in ("read", "search"):
                    mid = tools[i + 1:j]
                    traj = tuple(m.get("sig") for m in mid if m.get("intent") not in ("read", "search"))[:6]
                    g["traj"][traj + (f.get("sig"),)] += 1
                    g["recovered"] += 1
                    break
    by_hash = {k.get("error_sig_hash"): k for k in existing}
    nxt = max([int(k["id"].split("-")[1]) for k in existing if k.get("id", "").startswith("KE-")] or [0]) + 1
    out = []
    for h, g in groups.items():
        evs = g["events"]
        sess = sorted({s for s, _ in evs})
        e0 = evs[-1][1]
        ts = [e.get("ts") for _, e in evs if isinstance(e.get("ts"), (int, float))]
        prev = by_hash.get(h)
        if prev is None and len(evs) < 2:
            continue
        ent = dict(prev) if prev else {"id": "KE-%03d" % nxt, "cause": "", "fix_steps": [], "prevention": "",
                                        "skill": None, "script": None, "status": "new"}
        if not prev:
            nxt += 1
        ent.update({
            "error_sig_hash": h, "error_sig_text": e0.get("error_sig_text"),
            "example": (e0.get("output_preview") or "")[:300],
            "command_example": ((e0.get("input_digest") or {}).get("command") or e0.get("sig_exact") or "")[:200],
            "tools": sorted({e.get("tool") for _, e in evs}), "intent": e0.get("intent"),
            "count": len(evs), "sessions": sess[-20:], "n_sessions": len(sess),
            "first_seen": now_iso(min(ts)) if ts else None, "last_seen": now_iso(max(ts)) if ts else None,
            "recovery_rate": round(g["recovered"] / float(len(evs)), 2),
            "fix_trajectories": [{"steps": list(t), "count": c} for t, c in g["traj"].most_common(3)],
            "repeated": len(sess) >= 2,
        })
        # recurring: authored/prevented error seen again after it was documented
        if ent.get("status") in ("documented", "scripted", "prevented") and ent.get("count_at_status") is not None \
                and ent["count"] > ent["count_at_status"]:
            ent["status"] = "recurring"
        out.append(ent)
    # keep authored entries that fell out of the window
    seen = {e["error_sig_hash"] for e in out}
    out += [k for k in existing if k.get("error_sig_hash") not in seen and (k.get("cause") or k.get("status") != "new")]
    out.sort(key=lambda k: (-int(k.get("repeated", False)), -k.get("count", 0)))
    return out
