"""Ingest Claude Code transcripts into this repo's event store.

Every transcript under config "transcripts_dir" is a candidate (sessions often run from another
folder, e.g. a loop runner that works in worktrees). A cheap byte search drops files that never
mention this repo; the rest are parsed and only events attributed to this repo are kept
(see common.belongs). Idempotent: data/ingest-state.json remembers (size, mtime) per file, and
a session's output file is rewritten whole on each re-ingest.
"""
import glob
import json
import os
import time

from common import DATA, config, load_json, write_json, rel, repo_identity, _aliases
import harnesses
import store
import transcript

STATE = os.path.join(DATA, "ingest-state.json")


def _needles():
    out = set()
    for a in _aliases():
        out.add(a.encode())
    ident = repo_identity() or ""
    name = ident.rstrip("/").split("/")[-1]
    if name:
        # worktrees and other checkouts of the same remote: '/<name>' then a path end
        for end in (b"/", b'"', b"\\"):
            out.add(b"/" + name.encode() + end)
    return [n for n in out if n]


def _mentions(path, needles):
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(8 << 20)
                if not chunk:
                    return False
                if any(n in chunk for n in needles):
                    return True
    except Exception:
        return False


def transcript_files(session=None, days=None):
    root = os.path.expanduser(config().get("transcripts_dir") or "~/.claude/projects")
    mains = glob.glob(os.path.join(root, "*", "*.jsonl"))
    if session:
        mains = [m for m in mains if os.path.basename(m)[:-6] == session]
    cutoff = time.time() - days * 86400 if days else 0
    out = []
    for m in mains:
        try:
            if os.path.getmtime(m) < cutoff:
                continue
        except OSError:
            continue
        sid = os.path.basename(m)[:-6]
        subs = sorted(glob.glob(os.path.join(os.path.dirname(m), sid, "subagents", "agent-*.jsonl")))
        out.append((sid, m, subs))
    return sorted(out, key=lambda x: x[1])


def _agent_meta(path):
    meta = load_json(path[:-6] + ".meta.json", {}) or {}
    aid = os.path.basename(path)[len("agent-"):-6]
    return aid, meta.get("agentType") or meta.get("agent_type") or meta.get("subagent_type")


def _finish(events, source):
    out = []
    for e in events:
        cwd = e.pop("cwd", None)
        e["cwd_rel"] = rel(cwd) if cwd else None
        e["v"] = 1
        e["source"] = source
        out.append(e)
    return out


def ingest_session(sid, main, subs, source="backfill"):
    parsed = [transcript.parse(main, session_hint=sid)]
    for sp in subs:
        aid, at = _agent_meta(sp)
        parsed.append(transcript.parse(sp, session_hint=sid, agent_id=aid, agent_type=at))
    return store_parsed(sid, parsed, len(subs), source)


def store_parsed(sid, parsed, n_subagents=0, source="backfill", harness="claude"):
    """Keep the events attributed to this repo (plus their prompts) and write them; 0 if none."""
    keep_all, usage_all = [], []
    sess = parsed[0]["session"]
    for p in parsed:
        evs = p["events"]
        hit_prompts = {e.get("prompt_id") for e in evs if e.get("in_repo") and e.get("tool")}
        keep = [e for e in evs if (e.get("tool") and e.get("in_repo"))
                or (e["event"] == "UserPromptSubmit" and e.get("prompt_id") in hit_prompts)
                or (e["event"] == "Compact" and hit_prompts)]
        msgs = {e.get("msg_id") for e in keep if e.get("msg_id")}
        usage_all += [u for u in p["usage"] if u["msg_id"] in msgs]
        keep_all += keep
    if not any(e.get("tool") for e in keep_all):
        store.drop_session(sid)   # a re-ingest may find that an earlier rule attributed it wrongly
        return 0
    keep_all = _finish(keep_all, source)
    store.write_session_events(sid, keep_all)
    summary = {k: sess.get(k) for k in ("first_ts", "last_ts", "compactions", "n_prompts", "model", "entrypoint")}
    summary["cwd_rel"] = rel(sess.get("cwd")) if sess.get("cwd") else None
    summary["subagents"] = n_subagents
    summary["harness"] = harness
    write_json(os.path.join(DATA, "usage", store.safe_id(sid) + ".json"), {"session": summary, "usage": usage_all})
    return len(keep_all)


def run(session=None, backfill=False, days=None, force=False, quiet=False):
    os.makedirs(DATA, exist_ok=True)
    lockf = open(os.path.join(DATA, "ingest.lock"), "w")
    if store.fcntl:
        try:
            store.fcntl.flock(lockf, store.fcntl.LOCK_EX | store.fcntl.LOCK_NB)
        except OSError:
            return {"status": "busy"}
    if days is None and not session:
        days = config().get("ingest_days") if backfill else 3
    state = load_json(STATE, {}) or {}
    needles = _needles()
    n_files = n_sessions = n_events = skipped = 0
    t0 = time.time()
    for sid, main, subs in transcript_files(session, days):
        sig = []
        for p in [main] + subs:
            try:
                st = os.stat(p)
                sig.append([st.st_size, int(st.st_mtime)])
            except OSError:
                sig.append([0, 0])
        prev = state.get(main)
        if prev and prev.get("sig") == sig and not force:
            skipped += 1
            continue
        n_files += 1
        rel_ = any(_mentions(p, needles) for p in [main] + subs)
        n = 0
        if rel_:
            try:
                n = ingest_session(sid, main, subs)
            except Exception as e:  # one bad transcript must not stop the rest
                with open(os.path.join(DATA, "ingest-errors.log"), "a") as f:
                    f.write("%s %s %s\n" % (time.strftime("%FT%T"), main, e))
        if n:
            n_sessions += 1
            n_events += n
        state[main] = {"sig": sig, "events": n, "at": int(time.time())}
    by_harness = {}
    if not session or ":" in session:
        cutoff = time.time() - days * 86400 if days else 0
        for h in harnesses.enabled():
            if session and not session.startswith(h + ":"):
                continue
            reader, kind = harnesses.READERS[h]
            for src in harnesses.sources(h):
                if kind == "file" and cutoff and harnesses.mtime(src) < cutoff:
                    continue
                sig = harnesses.signature(src)
                prev = state.get(src)
                if prev and prev.get("sig") == sig and not force:
                    skipped += 1
                    continue
                n_files += 1
                n_h = 0
                if kind == "db" or any(_mentions(p, needles) for p in harnesses.files_of(src)):
                    try:
                        for r in (reader(src) if kind == "file" else reader(src, since=cutoff)):
                            if session and r["session"]["session_id"] != session:
                                continue
                            n = store_parsed(r["session"]["session_id"], [r], 0, source="backfill", harness=h)
                            if n:
                                n_sessions += 1
                                n_events += n
                                n_h += 1
                    except Exception as e:  # one unreadable history must not stop the rest
                        with open(os.path.join(DATA, "ingest-errors.log"), "a") as f:
                            f.write("%s %s %s: %s\n" % (time.strftime("%FT%T"), h, src, e))
                state[src] = {"sig": sig, "events": n_h, "at": int(time.time())}
                by_harness[h] = by_harness.get(h, 0) + n_h
    write_json(STATE, state)
    res = {"status": "ok", "parsed_files": n_files, "unchanged": skipped, "sessions_with_repo_events": n_sessions,
           "events": n_events, "other_agents": {k: v for k, v in by_harness.items() if v},
           "seconds": round(time.time() - t0, 1)}
    if not quiet:
        print(json.dumps(res))
    return res
