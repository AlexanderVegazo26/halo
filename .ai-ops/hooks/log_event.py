#!/usr/bin/env python3
"""ASYNC universal logger: one compact, redacted event per hook call -> data/events/<day>/<session>.jsonl.
SessionStart also starts a detached ingest of past sessions (at most once an hour)."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
from hookio import run  # noqa: E402


def main(inp):
    import hashlib
    from common import REPO, DATA, ROOT, read_branch, rel, config
    import store
    from redact import redact, preview, sensitive_path
    ev_name = inp.get("hook_event_name") or "?"
    harness = _harness()
    ev = {"v": 1, "ts": time.time(), "event": ev_name, "source": "claude-code" if harness == "claude" else harness,
          "harness": harness,
          "session_id": inp.get("session_id") if harness == "claude" else "%s:%s" % (harness, inp.get("session_id")), "prompt_id": inp.get("prompt_id"),
          "agent_id": inp.get("agent_id"), "agent_type": inp.get("agent_type"),
          "cwd_rel": rel(inp.get("cwd")) if inp.get("cwd") else None, "branch": read_branch(REPO)}
    if ev_name == "SessionStart":
        ev.update(start_source=inp.get("source"), model=inp.get("model"))
        _maybe_ingest(ROOT, DATA)
    elif ev_name == "UserPromptSubmit":
        from signatures import prompt_signature
        p = inp.get("prompt") or ""
        ev.update(prompt_sha256=hashlib.sha256(p.encode()).hexdigest()[:16], prompt_len=len(p),
                  prompt_sig=prompt_signature(p)[:200],
                  prompt_head=redact(p if config().get("store_prompt_text") else p[:200]))
    elif ev_name in ("PostToolUse", "PostToolUseFailure"):
        from signatures import tool_signature, error_signature
        from common import base_for, belongs
        tool = inp.get("tool_name") or "?"
        ti = inp.get("tool_input") if isinstance(inp.get("tool_input"), dict) else {}
        raw_tool = tool
        if harness != "claude":
            from harnesses import canonical
            tool, ti = canonical(tool, ti)
        cwd = inp.get("cwd")
        s = tool_signature(tool, ti, base_for(cwd) if cwd and belongs(cwd) else REPO)
        fp = s.get("file_path")
        digest = {}
        if tool == "Bash":
            digest["command"] = s["sig_exact"][5:305]
        if fp:
            digest["file_path"] = rel(fp) if isinstance(fp, str) else None
        ev.update(tool=tool, harness_tool=raw_tool if raw_tool != tool else None, tool_use_id=inp.get("tool_use_id"), sig=s["sig"], sig_exact=s["sig_exact"],
                  subs=s.get("subs"), slots=s.get("slots"), intent=s.get("intent"), input_digest=digest,
                  duration_ms=inp.get("duration_ms"))
        sens = sensitive_path(fp)
        if ev_name == "PostToolUseFailure":
            err = str(inp.get("error") or "")
            h, txt, code = error_signature(err)
            if txt.startswith("exit code") and s.get("head"):
                h, txt, code = error_signature(err, s["head"])
            ev.update(ok=0, exit_code=code, error_sig=h, error_sig_text=txt, is_interrupt=inp.get("is_interrupt"),
                      output_bytes=len(err.encode()), output_preview=None if sens else preview(err, 200, 200))
        else:
            r = inp.get("tool_response")
            text = r if isinstance(r, str) else ""
            if isinstance(r, dict):
                text = "\n".join(str(r.get(k) or "") for k in ("stdout", "stderr", "content", "output") if r.get(k))
                if not text:
                    text = str(r)[:20000]
            ok = 1
            code = None
            if isinstance(r, dict) and (r.get("interrupted") or r.get("is_error")):
                ok = 0
            if harness == "commandcode" and tool == "Bash":
                from harnesses import CC_FAILED
                if CC_FAILED.search(text):   # Command Code reports a failed command as a normal result
                    h, et, code = error_signature(text, s.get("head"))
                    ok = 0
                    ev.update(event="PostToolUseFailure", error_sig=h, error_sig_text=et)
            ev.update(ok=ok, exit_code=0 if tool == "Bash" and ok else code, output_bytes=len(text.encode()),
                      output_sha256=hashlib.sha256(text.encode()).hexdigest()[:16] if text else None,
                      output_preview=None if (sens or tool in ("Read", "Edit", "Write", "MultiEdit")) else preview(text, 200, 200))
    elif ev_name in ("PreCompact", "PostCompact"):
        ev.update(trigger=inp.get("trigger"))
    store.append_event({k: v for k, v in ev.items() if v is not None})


def _harness():
    a = sys.argv[1:]
    return a[a.index("--harness") + 1] if "--harness" in a and a.index("--harness") + 1 < len(a) else "claude"


def _maybe_ingest(root, data):
    import subprocess
    if os.environ.get("AI_OPS_NO_SPAWN") == "1":
        return
    st = os.path.join(data, "ingest-state.json")
    try:
        if os.path.exists(st) and time.time() - os.path.getmtime(st) < 3600:
            return
    except OSError:
        pass
    subprocess.Popen([sys.executable, os.path.join(root, "bin", "ai-ops"), "ingest", "--quiet"],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True, close_fds=True)


run("log_event", main, sync=False)
