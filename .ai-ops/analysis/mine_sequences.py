"""Repeated procedures (3.1) and hot single commands (3.2), with slot analysis.

Tokens: read/search steps collapse to one `explore` token. Patterns are contiguous n-grams
(n=2..8) over two views of each task: with explore tokens, and with them removed (= gaps of
explore steps allowed). A pattern must start and end on an action, reach min_occurrences
across min_sessions, and be closed (dropped if a longer super-pattern keeps >= 80% of its support).
"""
import collections

from dataset import median, tok

EXPLORE_INTENTS = {"read", "search"}
NOISE = {"tool:TodoWrite", "tool:ToolSearch", "tool:TaskOutput", "tool:TaskCreate", "tool:TaskUpdate",
         "tool:TaskList", "tool:TaskGet", "tool:AskUserQuestion", "tool:ExitPlanMode", "tool:EnterPlanMode",
         "tool:SendMessage", "tool:Monitor", "tool:ScheduleWakeup", "tool:ReadNotifications"}


def token(e, collapse=True):
    if collapse and (e.get("intent") in EXPLORE_INTENTS):
        return "explore"
    return e.get("sig") or "?"


def task_views(ds, collapse=True):
    """Yield (sid, task, tokens, events) for both views; events aligned with tokens."""
    for sid, tk, evs in ds.tasks():
        evs = [e for e in evs if e.get("sig") not in NOISE]
        toks, refs = [], []
        for e in evs:
            t = token(e, collapse)
            if t == "explore" and toks and toks[-1] == "explore":
                refs[-1].append(e)
                continue
            toks.append(t)
            refs.append([e])
        yield sid, tk, "full", toks, refs
        g_t, g_r = [], []
        for t, r in zip(toks, refs):
            if t != "explore":
                g_t.append(t)
                g_r.append(r)
        if len(g_t) != len(toks):
            yield sid, tk, "gapped", g_t, g_r


def mine(ds, cfg):
    min_occ, min_sess = cfg.get("min_occurrences", 3), cfg.get("min_sessions", 2)
    occ = collections.defaultdict(list)        # key -> [(sid, task, [events per step])]
    for sid, tk, view, toks, refs in task_views(ds, cfg.get("explore_collapse", True)):
        n_t = len(toks)
        for n in range(2, 9):
            last_end = {}
            for i in range(0, n_t - n + 1):
                gram = tuple(toks[i:i + n])
                if gram[0] == "explore" or gram[-1] == "explore":
                    continue
                if sum(1 for g in gram if g != "explore") < 2:
                    continue
                if len(set(gram)) == 1 and n > 2:
                    continue  # same command repeated: a hot command, not a procedure
                key = tuple(g for g in gram if g != "explore") if view == "gapped" else gram
                if last_end.get(key, -1) > i:
                    continue  # non-overlapping within a task
                last_end[key] = i + n
                steps = [r[0] if g != "explore" else None for g, r in zip(gram, refs[i:i + n])]
                allev = [e for r in refs[i:i + n] for e in r]
                occ[(key, view)].append((sid, tk, steps, allev))
    # merge views: keep the view with more support per key
    best = {}
    for (key, view), lst in occ.items():
        # dedupe the same (sid,task,start) seen in both views
        if key not in best or len(lst) > len(best[key][1]):
            best[key] = (view, lst)
    pats = []
    for key, (view, lst) in best.items():
        sessions = {o[0] for o in lst}
        if len(lst) < min_occ or len(sessions) < min_sess:
            continue
        pats.append(_describe(key, view, lst))
    return _closed(pats)


def _closed(pats):
    pats.sort(key=lambda p: -len(p["steps"]))
    keep = []
    for p in pats:
        dominated = False
        for q in keep:
            if len(q["steps"]) > len(p["steps"]) and _contains(q["steps"], p["steps"]) \
                    and q["occurrences"] >= 0.8 * p["occurrences"]:
                dominated = True
                break
        if not dominated:
            keep.append(p)
    return keep


def _contains(big, small):
    n = len(small)
    return any(tuple(big[i:i + n]) == tuple(small) for i in range(len(big) - n + 1))


def _describe(key, view, lst):
    steps = list(key)
    act = [s for s in steps if s != "explore"]
    exact_tuples = collections.Counter()
    slot_vals = collections.defaultdict(collections.Counter)  # (step, slot#) -> values
    ok = 0
    toks, durs = [], []
    examples = []
    errs = set()
    for sid, tk, st, allev in lst:
        acts = [e for e in st if e is not None]
        exact_tuples[tuple(e.get("sig_exact") for e in acts)] += 1
        for si, e in enumerate(acts):
            for k, sl in enumerate(e.get("slots") or []):
                try:
                    slot_vals[(si, k)][str(sl[1])] += 1
                except Exception:
                    pass
        errs.update(e.get("error_sig") for e in acts if e.get("ok") == 0 and e.get("error_sig"))
        if all(e.get("ok") == 1 for e in acts):
            ok += 1
        toks.append(sum(tok(e) for e in allev))
        durs.append(sum(e.get("duration_ms") or 0 for e in allev))
        if len(examples) < 3:
            examples.append({"session": sid, "steps": [(e.get("input_digest") or {}).get("command") or e.get("sig_exact") for e in acts]})
    varying = {"%d.%d" % k: [v for v, _ in c.most_common(5)] for k, c in slot_vals.items() if len(c) > 1}
    return {
        "key": " ⟶ ".join(steps), "steps": steps, "view": view, "kind": "sequence",
        "intents": sorted({(e.get("intent") or "other") for _, _, st, _ in lst for e in st if e is not None}),
        "occurrences": len(lst), "sessions": sorted({o[0] for o in lst}),
        "success_rate": round(ok / float(len(lst)), 3),
        "median_tokens": int(median(toks)), "median_duration_ms": int(median(durs)),
        "exact_variants": len(exact_tuples), "varying_slots": varying,
        "examples": examples, "last_ts": max([e.get("ts") for _, _, _, allev in lst for e in allev if isinstance(e.get("ts"), (int, float))] or [0]),
        "n_actions": len(act), "error_sigs": sorted(errs)[:10], "n_subs": n_subs(steps),
    }


def _family(sig, n=3):
    """Hot-command family: the first n sub-commands. Variants of one snippet (different tails or
    `head -N`) group together instead of competing as separate candidates."""
    subs = (sig or "").split(":", 1)[-1].split(" && ")
    return "bash:" + " && ".join(subs[:n])


def n_subs(steps):
    return sum(len(st.split(":", 1)[-1].split(" && ")) for st in steps if st != "explore")


def hot_commands(ds, cfg):
    by = collections.defaultdict(list)
    for sid, e in ds.tool_events():
        if e.get("tool") == "Bash" and e.get("intent") not in EXPLORE_INTENTS:
            by[_family(e["sig"])].append((sid, e))
    out = []
    floor = max(cfg.get("min_occurrences", 3) * 2, 6)
    for fam, lst in by.items():
        sess = {s for s, _ in lst}
        if len(lst) < floor or len(sess) < cfg.get("min_sessions", 2):
            continue
        evs = [e for _, e in lst]
        sigs = collections.Counter(e["sig"] for e in evs)
        rep = sigs.most_common(1)[0][0]
        slot_vals = collections.defaultdict(collections.Counter)
        for e in evs:
            if e["sig"] != rep:
                continue
            for k, sl in enumerate(e.get("slots") or []):
                try:
                    slot_vals[k][str(sl[1])] += 1
                except Exception:
                    pass
        intents = sorted({e.get("intent") or "other" for e in evs})
        out.append({
            "key": rep if len(sigs) == 1 else fam + " …(%d variants)" % len(sigs), "steps": [rep], "kind": "hot", "view": "single",
            "family": fam, "sig_variants": len(sigs), "variants": [s for s, _ in sigs.most_common(5)],
            "intents": intents, "n_subs": n_subs([rep]),
            "occurrences": len(lst), "sessions": sorted(sess),
            "success_rate": round(sum(1 for e in evs if e.get("ok") == 1) / float(len(evs)), 3),
            "median_tokens": int(median([tok(e) for e in evs])),
            "median_duration_ms": int(median([e.get("duration_ms") or 0 for e in evs])),
            "median_output_bytes": int(median([e.get("output_bytes") or 0 for e in evs])),
            "exact_variants": len({e.get("sig_exact") for e in evs}),
            "varying_slots": {"0.%d" % k: [v for v, _ in c.most_common(5)] for k, c in slot_vals.items() if len(c) > 1},
            "examples": [{"session": s, "steps": [(e.get("input_digest") or {}).get("command") or e.get("sig_exact")]}
                         for s, e in sorted(lst, key=lambda x: x[1]["sig"] != rep)[:3]],
            "last_ts": max([e.get("ts") for e in evs if isinstance(e.get("ts"), (int, float))] or [0]),
            "n_actions": 1, "error_sigs": sorted({e.get("error_sig") for e in evs if e.get("ok") == 0 and e.get("error_sig")})[:10],
        })
    return out
