#!/usr/bin/env python3
"""SYNC PostToolUseFailure: known-error lookup -> additionalContext (<= 800 chars). No match -> no output."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from hookio import run, mode, budget_take  # noqa: E402


def main(inp):
    if mode() == "observe":
        return None
    import index
    from signatures import error_signature, sig_tokens, jaccard, tool_signature
    from common import config
    idx = index.load()
    if not idx.get("errors"):
        return None
    err = str(inp.get("error") or "")
    if not err:
        return None
    h, txt, _ = error_signature(err)
    hit = idx["errors"].get(h)
    if not hit and txt.startswith("exit code"):
        ti = inp.get("tool_input") if isinstance(inp.get("tool_input"), dict) else {}
        head = tool_signature(inp.get("tool_name"), ti).get("head")
        h, txt, _ = error_signature(err, head)
        hit = idx["errors"].get(h)
    if not hit:
        toks = sig_tokens(txt)
        best, score = None, 0.0
        for hh, et in idx.get("error_tokens") or []:
            j = jaccard(toks, set(et))
            if j > score:
                best, score = hh, j
        if best and score >= config().get("hint_jaccard", 0.8):
            hit = idx["errors"].get(best)
    if not hit:
        return None
    msg = budget_take(inp.get("session_id"), "error", hit["id"], "ai-ops: " + hit["msg"])
    if not msg:
        return None
    return {"hookSpecificOutput": {"hookEventName": "PostToolUseFailure", "additionalContext": msg[:800]}}


run("on_failure", main)
