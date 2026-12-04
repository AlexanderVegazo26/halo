"""Append-only event storage.

data/events/<YYYY-MM-DD>/<session_id>.jsonl   live hook events (one file per session per day)
data/ingested/<session_id>.jsonl              transcript-derived events (rewritten whole per ingest: idempotent)
data/usage/<session_id>.json                  per assistant-message token usage
data/session-state/<session_id>.json          hint suppression + injected-chars counter
"""
import glob
import json
import os
import re
import time

from common import DATA, day, load_json, write_json

MAX_LINE = 4096

try:
    import fcntl
except Exception:  # Windows
    fcntl = None

_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def safe_id(s):
    return _SAFE.sub("_", str(s or "unknown"))[:80]


def _shrink(ev):
    line = json.dumps(ev, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(line.encode()) <= MAX_LINE:
        return line
    for k in ("output_preview", "input_digest", "slots", "subs", "sig_exact"):
        if k in ev:
            ev[k] = None if k != "sig_exact" else str(ev[k])[:200]
            line = json.dumps(ev, ensure_ascii=False, separators=(",", ":"), default=str)
            if len(line.encode()) <= MAX_LINE:
                return line
    return line.encode()[:MAX_LINE - 2].decode("utf-8", "ignore")


def append(path, ev):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = _shrink(ev) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        if fcntl:
            try:
                fcntl.flock(f, fcntl.LOCK_EX)
            except Exception:
                pass
        f.write(line)


def append_event(ev):
    sid = safe_id(ev.get("session_id"))
    append(os.path.join(DATA, "events", day(), sid + ".jsonl"), ev)


def read_jsonl(path):
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
    except Exception:
        pass
    return out


def write_session_events(sid, events):
    path = os.path.join(DATA, "ingested", safe_id(sid) + ".jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for e in events:
            f.write(_shrink(e) + "\n")
    os.replace(tmp, path)


def live_files():
    return sorted(glob.glob(os.path.join(DATA, "events", "*", "*.jsonl")))


def drop_session(sid):
    """Forget a session's transcript-derived events (it no longer has any in this repo)."""
    for p in (os.path.join(DATA, "ingested", safe_id(sid) + ".jsonl"), os.path.join(DATA, "usage", safe_id(sid) + ".json")):
        try:
            os.remove(p)
        except OSError:
            pass


def ingested_files():
    return sorted(glob.glob(os.path.join(DATA, "ingested", "*.jsonl")))


def session_state(sid):
    return load_json(os.path.join(DATA, "session-state", safe_id(sid) + ".json"), {}) or {}


def save_session_state(sid, st):
    write_json(os.path.join(DATA, "session-state", safe_id(sid) + ".json"), st)


def record_timing(hook, ms):
    # sample: always record slow runs, 1 in 4 otherwise
    if ms < 20 and int(time.time() * 1000) % 4:
        return
    append(os.path.join(DATA, "hook-timings.jsonl"), {"ts": time.time(), "hook": hook, "ms": round(ms, 2)})


def gc(retention_days, max_mb):
    """Delete events older than retention_days, then oldest files until under max_mb."""
    cutoff = time.time() - retention_days * 86400
    removed = 0
    files = []
    for sub in ("events", "ingested", "usage", "session-state", "logs"):
        for p in glob.glob(os.path.join(DATA, sub, "**", "*"), recursive=True):
            if os.path.isfile(p):
                files.append((os.path.getmtime(p), os.path.getsize(p), p))
    for mt, sz, p in files:
        if mt < cutoff:
            os.remove(p); removed += 1
    files = sorted(f for f in files if os.path.exists(f[2]))
    total = sum(f[1] for f in files)
    while files and total > max_mb * 1024 * 1024:
        mt, sz, p = files.pop(0)
        os.remove(p); total -= sz; removed += 1
    for d in glob.glob(os.path.join(DATA, "events", "*")):
        if os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
    return {"removed": removed, "bytes": total}
