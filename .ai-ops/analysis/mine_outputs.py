"""Output bloat (3.3) and repeated exploration (3.4)."""
import collections

from dataset import median


def bloat(ds, cfg, top=10):
    agg = collections.defaultdict(lambda: [0, 0, set(), []])
    for sid, e in ds.tool_events():
        a = agg[e.get("sig")]
        b = e.get("output_bytes") or 0
        a[0] += b; a[1] += 1; a[2].add(sid); a[3].append(b)
    rows = []
    for sig, (tot, n, sess, sizes) in agg.items():
        rows.append({"sig": sig, "bytes": tot, "calls": n, "sessions": len(sess),
                     "tool_output_tokens_est": tot // 4, "median_bytes": int(median(sizes))})
    rows.sort(key=lambda r: -r["bytes"])
    cands = [r for r in rows if r["sig"].startswith("bash:") and r["median_bytes"] >= 8000
             and r["calls"] >= cfg.get("min_occurrences", 3) and r["sessions"] >= cfg.get("min_sessions", 2)]
    return rows[:top], cands[:top]


def exploration(ds, cfg):
    n_sess = len(ds.sessions) or 1
    reads = collections.defaultdict(set)
    greps = collections.defaultdict(set)
    for sid, e in ds.tool_events():
        if e.get("tool") == "Read" and e.get("sig_exact"):
            reads[e["sig_exact"]].add(sid)
        elif e.get("intent") == "search" and e.get("tool") in ("Grep", "Glob"):
            greps[e["sig"]].add(sid)
    min_s = max(cfg.get("min_sessions", 2), 3)
    hot_files = sorted(((f, len(s)) for f, s in reads.items() if len(s) >= min_s and len(s) / float(n_sess) >= 0.3),
                       key=lambda x: -x[1])
    # also the top files regardless of the 30% bar, for a repo-map knowledge skill
    top_files = sorted(((f, len(s)) for f, s in reads.items() if len(s) >= min_s), key=lambda x: -x[1])[:15]
    hot_greps = sorted(((g, len(s)) for g, s in greps.items() if len(s) >= min_s), key=lambda x: -x[1])[:10]
    return {"hot_files": hot_files, "top_files": top_files, "hot_greps": hot_greps, "sessions": n_sess}
