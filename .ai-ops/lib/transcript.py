"""Parse one Claude Code transcript (JSONL) into ai-ops events.

Observed schema (Claude Code 2.1.335, verified on real transcripts 2026-12-03, see RECON.md):
- assistant records: message.id, message.model, message.usage{input_tokens, output_tokens,
  cache_creation_input_tokens, cache_read_input_tokens}, message.content[] with
  {type: tool_use, id, name, input}; record fields timestamp, cwd, gitBranch, requestId.
- user records: promptId, cwd, gitBranch, timestamp, message.content (str | blocks).
  tool_result blocks: {tool_use_id, content, is_error}; record.toolUseResult carries
  {stdout, stderr, interrupted} for Bash.
- system records: subtype (e.g. compact_boundary, stop_hook_summary).
- Subagents live in <session>/subagents/agent-<id>.jsonl (+ .meta.json).
"""
import hashlib
import json
import os
import re

from common import belongs, base_for, config
from signatures import tool_signature, error_signature, prompt_signature
from redact import redact, preview, sensitive_path

_KEEP = ('"type":"assistant"', '"type":"user"', '"type":"system"')
_DENIED = re.compile(r"doesn't want to proceed|was rejected|tool use was rejected|Permission to use .* (has been )?denied|PreToolUse:\w+ hook|blocked by (a )?hook|requires approval|auto mode classifier|denied by the user|Permission for this action", re.I)
_PERSISTED = re.compile(r"Output too large \(([\d.]+)\s*(KB|MB|B)\)")
_SKIP_PROMPT = ("<local-command", "<command-", "<system-reminder", "[SYSTEM NOTIFICATION", "<task-notification",
                "Caveat:", "<bash-", "This session is being continued")


def _ts(s):
    if not s:
        return None
    try:
        s = s.replace("Z", "+00:00")
        from datetime import datetime
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def _text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for b in content:
            if isinstance(b, dict):
                if b.get("type") == "text":
                    out.append(b.get("text", ""))
                elif b.get("type") == "image":
                    out.append("<image>")
            elif isinstance(b, str):
                out.append(b)
        return "\n".join(out)
    return str(content)


def _out_bytes(text, tur):
    m = _PERSISTED.search(text[:400]) if text else None
    if m:
        mult = {"B": 1, "KB": 1024, "MB": 1024 * 1024}[m.group(2)]
        return int(float(m.group(1)) * mult)
    if isinstance(tur, dict) and ("stdout" in tur or "stderr" in tur):
        return len((tur.get("stdout") or "").encode()) + len((tur.get("stderr") or "").encode())
    return len(text.encode()) if text else 0


def _abs(p, cwd):
    if not p or not isinstance(p, str):
        return None
    p = os.path.expanduser(p)
    if not os.path.isabs(p):
        if not cwd:
            return None
        p = os.path.normpath(os.path.join(cwd, p))
    return p


def new_tool_event(sid, tool_id, name, ti, cwd, ts, prompt_id, seq, cwd_attributes=True, **extra):
    """One tool call as an ai-ops event (result fields filled by close_tool_event). `name` and `ti`
    must already be canonical (Bash/Read/Edit/Write/Grep/Glob or the harness's own name).
    cwd_attributes=False: the working directory alone does not put the call in this repo (an agent
    whose sessions all start in one folder); only a file path or a `cd` target does."""
    ti = ti if isinstance(ti, dict) else {}
    fp = _abs(ti.get("file_path") or ti.get("notebook_path") or ti.get("path"), cwd)
    # attribution: file path > bash cd target > cwd
    sig0 = tool_signature(name, ti, None)
    anchor = fp
    if not anchor and sig0.get("cwd"):
        anchor = _abs(sig0["cwd"], cwd)
    if not anchor and cwd_attributes:
        anchor = cwd
    inr = belongs(anchor) if anchor else False
    base = base_for(anchor) if inr else None
    s = tool_signature(name, dict(ti, file_path=fp) if fp and "file_path" in ti else ti, base)
    digest = {}
    if name == "Bash":
        digest["command"] = s["sig_exact"][5:305]
    if fp:
        digest["file_path"] = s["sig_exact"].split(":", 1)[1][:200] if name != "Bash" else fp
    ev = dict(uid="%s:%s" % (sid, tool_id), event="PostToolUse", ts=ts, session_id=sid, prompt_id=prompt_id,
              tool_use_id=tool_id, seq=seq, tool=name, sig=s["sig"], sig_exact=s["sig_exact"],
              subs=s.get("subs") or [], slots=s.get("slots") or [], intent=s.get("intent") or "other",
              input_digest=digest, ok=None, cwd=cwd, in_repo=inr, _head=(s.get("head") or name),
              _sensitive=sensitive_path(fp))
    ev.update(extra)
    return ev


def close_tool_event(ev, text, is_err, ts=None, out_bytes=None):
    """Fill result fields: ok, exit code, redacted preview (none for file tools/sensitive paths)."""
    text = text or ""
    ev["output_bytes"] = len(text.encode()) if out_bytes is None else out_bytes
    ev["output_sha256"] = hashlib.sha256(text.encode()).hexdigest()[:16] if text else None
    if ev.get("_sensitive") or ev["tool"] in ("Read", "Edit", "Write", "MultiEdit", "NotebookEdit"):
        ev["output_preview"] = None
    else:
        ev["output_preview"] = preview(text, 150, 150)
    if ts and ev.get("ts"):
        ev["duration_ms"] = int(max(0, ts - ev["ts"]) * 1000)
    if is_err:
        ev["ok"] = 0
        if _DENIED.search(text[:400]):
            ev["error_sig"], ev["error_sig_text"] = "denied", "<denied>"
        else:
            h, et, code = error_signature(text)
            if et.startswith("exit code") and ev.get("_head"):
                h, et, code = error_signature(text, ev["_head"])
            ev["error_sig"], ev["error_sig_text"], ev["exit_code"] = h, et, code
    else:
        ev["ok"] = 1
        if ev["tool"] == "Bash":
            ev["exit_code"] = 0
    return ev


def strip_private(events):
    for e in events:
        e.pop("_head", None)
        e.pop("_sensitive", None)
    return events


def parse(path, session_hint=None, agent_id=None, agent_type=None):
    """Return dict(events=[...], usage=[...], session={...})."""
    events, usage = [], {}
    pending = {}          # tool_use_id -> event dict awaiting result
    sess = {"compactions": 0, "models": {}, "first_ts": None, "last_ts": None, "cwd": None,
            "n_prompts": 0, "entrypoint": None, "session_id": session_hint}
    prompt_id = "agent:" + agent_id if agent_id else None
    seq = 0
    with open(path, "rb") as f:
        for raw in f:
            try:
                line = raw.decode("utf-8", "replace")
            except Exception:
                continue
            if not any(k in line[:200] or k in line for k in _KEEP):
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            t = o.get("type")
            if t not in ("assistant", "user", "system"):
                continue
            ts = _ts(o.get("timestamp"))
            sid = o.get("sessionId") or session_hint
            sess["session_id"] = sess["session_id"] or sid
            if ts:
                sess["first_ts"] = ts if sess["first_ts"] is None else min(sess["first_ts"], ts)
                sess["last_ts"] = ts if sess["last_ts"] is None else max(sess["last_ts"], ts)
            cwd = o.get("cwd")
            if cwd and not sess["cwd"]:
                sess["cwd"] = cwd
            if o.get("entrypoint") and not sess["entrypoint"]:
                sess["entrypoint"] = o.get("entrypoint")
            if t == "system":
                st = str(o.get("subtype") or "")
                if "compact" in st:
                    sess["compactions"] += 1
                    seq += 1
                    events.append(dict(uid="%s:compact:%s" % (sid, o.get("uuid")), event="Compact", ts=ts,
                                       session_id=sid, prompt_id=prompt_id, seq=seq, tool=None,
                                       sig="compact", sig_exact="compact", intent="other", ok=1, cwd=cwd,
                                       in_repo=belongs(cwd), agent_id=agent_id,
                                       agent_type=agent_type))
                continue
            msg = o.get("message") or {}
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if t == "user":
                if o.get("isCompactSummary"):
                    continue
                if not agent_id and o.get("promptId"):
                    pass
                blocks = content if isinstance(content, list) else None
                has_result = blocks and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks)
                if not has_result:
                    txt = _text_of(content).strip()
                    if not txt or o.get("isMeta") or txt.startswith(_SKIP_PROMPT):
                        continue
                    if not agent_id:
                        prompt_id = o.get("promptId") or o.get("uuid")
                    sess["n_prompts"] += 1
                    seq += 1
                    keep_full = config().get("store_prompt_text")
                    events.append(dict(
                        uid="%s:prompt:%s" % (sid, o.get("uuid")), event="UserPromptSubmit", ts=ts,
                        session_id=sid, prompt_id=prompt_id, seq=seq, tool=None,
                        sig="prompt:" + prompt_signature(txt)[:200],
                        sig_exact="prompt:" + hashlib.sha256(txt.encode()).hexdigest()[:16],
                        intent="prompt", ok=1, cwd=cwd, in_repo=belongs(cwd),
                        input_digest={"prompt_len": len(txt),
                                      "prompt_head": redact(txt if keep_full else txt[:200])},
                        agent_id=agent_id, agent_type=agent_type, branch=o.get("gitBranch")))
                    continue
                tur = o.get("toolUseResult")
                for b in blocks:
                    if not isinstance(b, dict) or b.get("type") != "tool_result":
                        continue
                    ev = pending.pop(b.get("tool_use_id"), None)
                    if not ev:
                        continue
                    text = _text_of(b.get("content"))
                    is_err = bool(b.get("is_error"))
                    if isinstance(tur, dict) and tur.get("interrupted"):
                        is_err = True
                    close_tool_event(ev, text, is_err, ts, _out_bytes(text, tur))
                continue
            # assistant
            mid = msg.get("id")
            model = msg.get("model")
            if model and model != "<synthetic>":
                sess["models"][model] = sess["models"].get(model, 0) + 1
            u = msg.get("usage")
            if mid and isinstance(u, dict):
                usage[mid] = dict(msg_id=mid, session_id=sid, agent_id=agent_id, ts=ts, model=model,
                                  input=int(u.get("input_tokens") or 0), output=int(u.get("output_tokens") or 0),
                                  cache_create=int(u.get("cache_creation_input_tokens") or 0),
                                  cache_read=int(u.get("cache_read_input_tokens") or 0))
            if not isinstance(content, list):
                continue
            for b in content:
                if not isinstance(b, dict) or b.get("type") != "tool_use":
                    continue
                seq += 1
                ev = new_tool_event(sid, b.get("id"), b.get("name") or "?", b.get("input"), cwd, ts, prompt_id, seq,
                                    branch=o.get("gitBranch"), msg_id=mid, model=model, agent_id=agent_id,
                                    agent_type=agent_type)
                events.append(ev)
                if b.get("id"):
                    pending[b["id"]] = ev
    for e in events:
        e.pop("_head", None)
        e.pop("_sensitive", None)
        if e.get("event") == "PostToolUse" and e.get("ok") is None:
            e["ok"] = None  # no result seen (session cut / still running)
    sess["model"] = max(sess["models"], key=sess["models"].get) if sess["models"] else None
    return {"events": events, "usage": list(usage.values()), "session": sess}
