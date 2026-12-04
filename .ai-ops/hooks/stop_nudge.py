#!/usr/bin/env python3
"""SYNC tiny Stop: user-facing '/harvest' reminder once per session when this session recovered
from an error signature the registry has never seen. Never blocks, never returns a decision."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from hookio import run, budget_take  # noqa: E402


def main(inp):
    from common import config, DATA, day
    if not config().get("nudge_harvest", True) or config().get("mode") == "observe":
        return None
    import index
    import store
    sid = inp.get("session_id")
    if not sid:
        return None
    path = os.path.join(DATA, "events", day(), store.safe_id(sid) + ".jsonl")
    if not os.path.exists(path) or os.path.getsize(path) > 2_000_000:
        return None
    known = set(index.load().get("known_hashes") or [])
    failed = {}
    lesson = None
    for e in store.read_jsonl(path):
        if e.get("ok") == 0 and e.get("error_sig") and e.get("error_sig") not in known:
            failed[e.get("intent")] = e["error_sig"]
        elif e.get("ok") == 1 and e.get("intent") in failed:
            lesson = failed.pop(e.get("intent"))
    if not lesson:
        return None
    msg = budget_take(sid, "nudge", "harvest", "ai-ops: new lesson detected. Run /harvest to save it.")
    return {"systemMessage": msg} if msg else None


run("stop_nudge", main)
