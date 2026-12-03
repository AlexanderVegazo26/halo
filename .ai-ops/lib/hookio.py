"""Hook plumbing: fail open, time ourselves, respect mode + per-session hint budget.

Usage in a hook:
    from hookio import run
    def main(inp, ctx): ... return dict | None
    run("on_failure", main)
"""
import json
import os
import sys
import time

T0 = time.perf_counter()


def run(name, fn, sync=True):
    if os.environ.get("AI_OPS_DISABLE") == "1":
        sys.exit(0)
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
        raw = sys.stdin.read() if not sys.stdin.isatty() else ""
        try:
            inp = json.loads(raw) if raw.strip() else {}
        except Exception:
            inp = {}
        if not isinstance(inp, dict):
            inp = {}
        out = fn(inp)
        if out:
            sys.stdout.write(json.dumps(out))
    except Exception as e:  # fail open
        try:
            from common import log_hook_error
            log_hook_error(name, e)
        except Exception:
            pass
    finally:
        if sync:
            try:
                import store
                store.record_timing(name, (time.perf_counter() - T0) * 1000)
            except Exception:
                pass
    sys.exit(0)


def mode():
    from common import config
    return config().get("mode", "suggest")


def budget_take(sid, kind, key, text):
    """Return text if this hint may be injected (not seen this session, under the char cap); log it."""
    from common import config
    import store
    st = store.session_state(sid)
    seen = st.setdefault("seen", [])
    k = "%s:%s" % (kind, key)
    if k in seen:
        return None
    cap = config().get("max_injected_chars_per_session", 4000)
    used = st.get("chars", 0)
    if used + len(text) > cap:
        return None
    seen.append(k)
    st["chars"] = used + len(text)
    store.save_session_state(sid, st)
    store.append_event({"v": 1, "ts": time.time(), "event": "Hint", "source": "claude-code", "session_id": sid,
                        "kind": kind, "key": key, "chars": len(text)})
    return text
