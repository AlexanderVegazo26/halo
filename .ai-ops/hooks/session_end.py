#!/usr/bin/env python3
"""SYNC tiny SessionEnd: append an end marker, spawn a fully detached ingest of this session."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from hookio import run  # noqa: E402


def main(inp):
    import subprocess
    import time
    from common import ROOT
    import store
    sid = inp.get("session_id")
    store.append_event({"v": 1, "ts": time.time(), "event": "SessionEnd", "source": "claude-code",
                        "session_id": sid, "reason": inp.get("reason")})
    if sid and os.environ.get("AI_OPS_NO_SPAWN") != "1":
        subprocess.Popen([sys.executable, os.path.join(ROOT, "bin", "ai-ops"), "ingest", "--session", str(sid), "--quiet"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, close_fds=True)
    return None


run("session_end", main)
