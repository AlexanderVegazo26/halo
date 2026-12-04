#!/usr/bin/env python3
"""SYNC UserPromptSubmit: point at a promoted script/skill on a confident keyword match (<= 300 chars)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from hookio import run, mode, budget_take  # noqa: E402


def main(inp):
    if mode() == "observe":
        return None
    import collections
    import index
    from common import config
    idx = index.load()
    if not idx.get("terms"):
        return None
    hits = collections.Counter()
    for t in index.terms(inp.get("prompt") or ""):
        for ref in idx["terms"].get(t, []):
            hits[ref] += 1
    need = config().get("prompt_match_min_terms", 2)
    refs = [r for r, n in hits.most_common(3) if n >= need]
    if not refs:
        return None
    text = ("ai-ops: relevant here: " + "; ".join(idx["refs"].get(r, r) for r in refs))[:300]
    msg = budget_take(inp.get("session_id"), "prompt", ",".join(refs), text)
    if not msg:
        return None
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": msg}}


run("on_prompt", main)
