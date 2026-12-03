#!/usr/bin/env python3
"""SYNC PreToolUse (Bash): scripted-procedure and known-bad-command guard.
observe: nothing. suggest: additionalContext hint. enforce: deny with the reason. Each hint once per session."""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from hookio import run, mode, budget_take  # noqa: E402


def main(inp):
    m = mode()
    if m == "observe" or inp.get("tool_name") != "Bash":
        return None
    import index
    idx = index.load()
    if not (idx.get("first_sig") or idx.get("families") or idx.get("known_bad")):
        return None
    cmd = str((inp.get("tool_input") or {}).get("command") or "")
    if not cmd:
        return None
    reason = key = None
    for rx, fix, bid in idx.get("known_bad") or []:
        try:
            if re.search(rx, cmd):
                reason, key = "ai-ops: known-bad command form%s. %s" % ((" (" + bid + ")") if bid else "", fix), "bad:" + rx
                break
        except re.error:
            continue
    if not reason and (idx.get("first_sig") or idx.get("families")):
        from normalize import bash_signature
        sig = bash_signature(cmd)["sig"]
        hit = idx.get("first_sig", {}).get(sig)
        if not hit and idx.get("families"):
            fam = "bash:" + " && ".join(sig.split(":", 1)[-1].split(" && ")[:3])
            hit = idx["families"].get(fam)
        if hit and os.path.basename(hit["script"]) not in cmd:
            reason = ("ai-ops: this is step 1 of procedure %s, which `%s` runs whole (cheaper, guards known errors). "
                      "Prefer the script.") % (hit["pattern"], hit["script"])
            key = "script:" + hit["script"]
    if not reason:
        return None
    if m == "enforce":
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                       "permissionDecisionReason": reason[:600]}}
    msg = budget_take(inp.get("session_id"), "pre_tool", key, reason[:600])
    if not msg:
        return None
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": msg}}


run("pre_tool", main)
