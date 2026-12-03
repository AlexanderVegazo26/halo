"""Readers for coding agents other than Claude Code: Command Code, Pi, Codex, Kimi, OpenCode, Hermes.

Each reader turns one agent's native history into the same events lib/transcript.py makes from a
Claude Code transcript, so mining, errors and proposals work across agents. Tool names are mapped to
one vocabulary (a shell call is `Bash` whichever agent ran it), so a habit shared by several agents
counts once. Readers only open history for reading; SQLite stores are opened read-only.

Formats were checked against real history on 2026-12-03 (Command Code 1.94, Pi 1.7, Kimi 2.1,
Hermes state.db, OpenCode 2.2). Codex follows the documented rollout format (`~/.codex/sessions`);
it was not installed on the machine this was written on, so its reader is covered by fixtures only.
"""
import calendar
import glob
import json
import os
import re
import shlex
import sqlite3
import time

from common import belongs, config
from redact import redact
import transcript

# ---------------------------------------------------------------- tool vocabulary

SHELL = {"Bash", "bash", "shell", "shell_command", "shell_command>", "exec_command", "terminal",
         "local_shell", "container.exec", "run_shell_command"}
READ = {"Read", "read", "read_file", "view", "NotebookRead"}
WRITE = {"Write", "write", "write_file", "create_file"}
EDIT = {"Edit", "edit", "edit_file", "patch", "apply_patch", "MultiEdit", "str_replace", "multi_edit"}
GREP = {"Grep", "grep", "search_files", "search"}
GLOB = {"Glob", "glob", "find_files"}
# Command Code reports a failed shell call as a normal result whose text starts like this.
CC_FAILED = re.compile(r"\A(?:Exit code: (?!0\b)-?\d+|Signal: |Command timed out)|\nCommand timed out after \d+ms[^\n]*\s*\Z")
NOT_RUN = re.compile(r"doesn't want to proceed|Permission .{0,40}denied|Request interrupted|User (denied|rejected)|denied by (the )?user|Command aborted")
_EXIT = re.compile(r"(?:Process exited with code|Exit code:?|exit_code[\"']?:)\s*(-?\d+)")
_PATCH_FILE = re.compile(r"^\*\*\* (Update|Add|Delete) File: (.+)$", re.M)


def _shell_command(ti):
    c = ti.get("command") if ti.get("command") is not None else ti.get("cmd")
    if isinstance(c, list):
        c = [str(x) for x in c]
        if len(c) >= 3 and os.path.basename(c[0]) in ("bash", "sh", "zsh") and c[1] in ("-lc", "-c", "-l"):
            c = c[-1]
        else:
            c = shlex.join(c)
    c = c or ""
    if isinstance(ti.get("args"), list) and ti.get("args"):
        c += " " + shlex.join(map(str, ti["args"]))
    return c


def canonical(name, ti):
    """(tool, input) in Claude Code's vocabulary, which signatures.tool_signature understands."""
    ti = ti if isinstance(ti, dict) else {}
    if name in SHELL:
        return "Bash", {"command": _shell_command(ti), "run_in_background": ti.get("run_in_background") or ti.get("background")}
    path = ti.get("file_path") or ti.get("path") or ti.get("filePath")
    if not path and isinstance(ti.get("paths"), list) and ti["paths"]:
        path = ti["paths"][0]
    if name == "apply_patch":
        m = _PATCH_FILE.search(str(ti.get("input") or ti.get("patch") or ""))
        if m:
            return ("Write" if m.group(1) == "Add" else "Edit"), {"file_path": m.group(2).strip()}
        return "Edit", {}
    if name in READ:
        return "Read", {"file_path": path}
    if name in WRITE:
        return "Write", {"file_path": path}
    if name in EDIT:
        return "Edit", {"file_path": path}
    if name in GREP:
        return "Grep", {"pattern": ti.get("pattern") or ti.get("query") or "", "path": ti.get("path") or ti.get("target")}
    if name in GLOB:
        return "Glob", {"pattern": ti.get("pattern") or "", "path": ti.get("path")}
    return name or "?", ti


# ---------------------------------------------------------------- helpers

def _ts(v):
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return v / 1000.0 if v > 1e11 else float(v)
    try:
        return transcript._ts(str(v)) or float(calendar.timegm(time.strptime(str(v)[:19], "%Y-%m-%dT%H:%M:%S")))
    except Exception:
        return None


def _jsonl(path):
    with open(path, "rb") as f:
        for raw in f:
            try:
                d = json.loads(raw)
            except Exception:
                continue
            if isinstance(d, dict):
                yield d


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join((b.get("text") or "") if isinstance(b, dict) else str(b) for b in content)
    if isinstance(content, dict):
        return str(content.get("output") or content.get("text") or content.get("content") or "")
    return "" if content is None else str(content)


_CD = re.compile(r"^\s*cd(?:\s+(\"[^\"$`]*\"|'[^']*'|[^\s'\"$`<>|()]+))?\s*(?:\d?>\s*/dev/null\s*)?$")


def follow_cd(command, cwd):
    """Where a persistent shell is after `command` ("" when it can't be known)."""
    text = re.sub(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n.*?\n\s*\2\b", r"\3", command or "", flags=re.S)
    if "(cd " in text:
        text = re.sub(r"\([^()]*\)", "", text)
    for seg in re.split(r"&&|;|\n", text):
        if not re.match(r"\s*(cd|pushd|popd)\b", seg):
            continue
        m = _CD.match(seg)
        if not m:
            return ""
        target = os.path.expanduser((m.group(1) or "~").strip("\"'"))
        if target == "-" or (not target.startswith("/") and not cwd):
            return ""
        cwd = os.path.normpath(os.path.join(cwd or "/", target))
    return cwd


class Session:
    """Collects one session's events in the same shape transcript.parse returns."""

    def __init__(self, harness, sid, cwd=None, trust_cwd=True):
        self.harness, self.sid, self.cwd = harness, "%s:%s" % (harness, sid), cwd
        self.trust_cwd = trust_cwd   # False: the session cwd is a default, not where the work happened
        self.events, self.pending, self.seq = [], {}, 0
        self.prompt_id, self.n_prompts, self.first, self.last, self.models = None, 0, None, None, {}

    def _seen(self, ts):
        if ts:
            self.first = ts if self.first is None else min(self.first, ts)
            self.last = ts if self.last is None else max(self.last, ts)

    def prompt(self, text, ts=None, pid=None):
        text = (text or "").strip()
        self._seen(ts)
        if not text or text.startswith(transcript._SKIP_PROMPT + ("<environment_context", "<user_instructions", "# AGENTS.md")):
            return
        self.n_prompts += 1
        self.seq += 1
        self.prompt_id = "%s:%s" % (self.sid, pid or self.seq)
        import hashlib
        from signatures import prompt_signature
        keep = config().get("store_prompt_text")
        self.events.append(dict(uid="%s:prompt:%s" % (self.sid, pid or self.seq), event="UserPromptSubmit", ts=ts,
                                session_id=self.sid, prompt_id=self.prompt_id, seq=self.seq, tool=None,
                                sig="prompt:" + prompt_signature(text)[:200],
                                sig_exact="prompt:" + hashlib.sha256(text.encode()).hexdigest()[:16],
                                intent="prompt", ok=1, cwd=self.cwd, in_repo=self.trust_cwd and belongs(self.cwd), harness=self.harness,
                                input_digest={"prompt_len": len(text), "prompt_head": redact(text if keep else text[:200])}))

    def turn(self, pid):
        """Agents without prompt records: a new turn id starts a new task."""
        if pid and not (self.prompt_id or "").endswith(":" + str(pid)):
            self.prompt_id = "%s:%s" % (self.sid, pid)

    def call(self, tid, name, ti, ts=None, cwd=None, model=None, explicit_cwd=False):
        self._seen(ts)
        if model:
            self.models[model] = self.models.get(model, 0) + 1
        tool, cti = canonical(name, ti)
        self.seq += 1
        ev = transcript.new_tool_event(self.sid, tid, tool, cti, cwd or self.cwd, ts, self.prompt_id, self.seq,
                                       cwd_attributes=self.trust_cwd or explicit_cwd, harness=self.harness, harness_tool=name if name != tool else None, model=model)
        ev["_bg"] = bool(cti.get("run_in_background")) if tool == "Bash" else False
        self.events.append(ev)
        if tid is not None:
            self.pending[tid] = ev
        return ev

    def result(self, tid, text, is_err=False, ts=None, denied=False):
        ev = self.pending.pop(tid, None)
        if not ev:
            return None
        self._seen(ts)
        text = _text(text)
        if denied or NOT_RUN.search(text[:600]):
            transcript.close_tool_event(ev, text, True, ts)
            ev["error_sig"], ev["error_sig_text"] = "denied", "<denied>"
        else:
            transcript.close_tool_event(ev, text, bool(is_err), ts)
        return ev

    def done(self):
        events = [e for e in self.events if not e.pop("_bg", False)]
        transcript.strip_private(events)
        model = max(self.models, key=self.models.get) if self.models else None
        return {"events": events, "usage": [],
                "session": {"session_id": self.sid, "harness": self.harness, "cwd": self.cwd, "first_ts": self.first,
                            "last_ts": self.last, "n_prompts": self.n_prompts, "compactions": 0, "model": model,
                            "entrypoint": self.harness}}


def _blocks(msg):
    c = msg.get("content") if isinstance(msg, dict) else None
    return [b for b in c if isinstance(b, dict)] if isinstance(c, list) else []


# ---------------------------------------------------------------- readers (one source -> sessions)

def read_commandcode(path):
    s = Session("commandcode", os.path.basename(path)[:-6])
    cmds = {}
    for d in _jsonl(path):
        if d.get("type") == "session":
            s = Session("commandcode", d.get("id") or os.path.basename(path)[:-6], d.get("cwd"))
            continue
        msg = d.get("message") or {}
        if not isinstance(msg, dict):
            continue
        ts, parts = _ts(d.get("timestamp")), _blocks(msg)
        if msg.get("role") == "user" and not any(b.get("type") == "tool_result" for b in parts):
            s.prompt(_text(msg.get("content")), ts, d.get("uuid") or d.get("id"))
        for b in parts:
            if b.get("type") == "tool_use":
                inp = b.get("input") or {}
                s.call(b.get("id"), b.get("name"), inp, ts, inp.get("cwd") or inp.get("directory") or s.cwd, msg.get("model"))
                if b.get("name") in SHELL and not (inp.get("cwd") or inp.get("directory")):
                    cmds[b.get("id")] = _shell_command(inp)
            elif b.get("type") == "tool_result":
                ev = s.pending.get(b.get("tool_use_id"))
                out = re.sub(r"\A<repair_note>.*?</repair_note>\s*", "", _text(b.get("content")), flags=re.S)
                err = bool(b.get("is_error")) or (ev is not None and ev["tool"] == "Bash" and bool(CC_FAILED.search(out)))
                ev = s.result(b.get("tool_use_id"), out, err, ts)
                cmd = cmds.pop(b.get("tool_use_id"), None)
                if ev and cmd and ev.get("ok") and "[cwd change to" not in out:
                    s.cwd = follow_cd(cmd, s.cwd) or s.cwd
    return [s.done()]


def read_pi(path):
    s = Session("pi", os.path.basename(path)[:-6])
    for d in _jsonl(path):
        if d.get("type") == "session":
            s = Session("pi", d.get("id") or s.sid.split(":", 1)[1], d.get("cwd"))
            continue
        msg = d.get("message") or {}
        if not isinstance(msg, dict):
            continue
        ts = _ts(d.get("timestamp") or msg.get("timestamp"))
        role = msg.get("role")
        if role == "user":
            s.prompt(_text(msg.get("content")), ts, d.get("id"))
        elif role == "assistant":
            for b in _blocks(msg):
                if b.get("type") == "toolCall":
                    s.call(b.get("id"), b.get("name"), b.get("arguments") or {}, ts, model=msg.get("model"))
        elif role == "toolResult":
            s.result(msg.get("toolCallId"), msg.get("content"), msg.get("isError"), ts)
    return [s.done()]


def read_codex(path):
    s = Session("codex", os.path.basename(path)[:-6])
    for d in _jsonl(path):
        typ, p = d.get("type"), d.get("payload") if isinstance(d.get("payload"), dict) else {}
        ts = _ts(d.get("timestamp"))
        if typ == "session_meta":
            s = Session("codex", p.get("id") or s.sid.split(":", 1)[1], p.get("cwd"))
        elif typ == "turn_context":
            s.cwd = p.get("cwd") or s.cwd
            if p.get("model"):
                s.models[p["model"]] = s.models.get(p["model"], 0) + 1
        elif typ == "event_msg" and p.get("type") == "user_message":
            s.prompt(p.get("message") or "", ts)
        elif typ == "response_item":
            pt = p.get("type")
            if pt == "function_call":
                try:
                    args = json.loads(p.get("arguments") or "{}")
                except Exception:
                    args = {}
                s.call(p.get("call_id"), p.get("name"), args, ts, args.get("workdir") or s.cwd)
            elif pt == "custom_tool_call":
                s.call(p.get("call_id"), p.get("name"), {"input": p.get("input")}, ts)
            elif pt == "local_shell_call":
                a = p.get("action") or {}
                s.call(p.get("call_id"), "local_shell", {"command": a.get("command")}, ts, a.get("working_directory") or s.cwd)
                if p.get("status") in ("completed", "failed"):
                    pass  # output arrives as function_call_output when there is one
            elif pt in ("function_call_output", "custom_tool_call_output"):
                out, code = p.get("output"), None
                if isinstance(out, dict):
                    out = out.get("content") or out.get("output") or json.dumps(out)
                text = str(out or "")
                try:
                    j = json.loads(text)
                    if isinstance(j, dict):
                        code = (j.get("metadata") or {}).get("exit_code")
                        text = str(j.get("output") or "")
                except Exception:
                    m = _EXIT.search(text[:400])
                    code = int(m.group(1)) if m else None
                s.result(p.get("call_id"), text, code not in (None, 0), ts)
    return [s.done()]


def read_kimi(session_dir):
    sid = os.path.basename(session_dir)
    cwd = ""
    index = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(session_dir))), "session_index.jsonl")
    if os.path.exists(index):
        cwd = next((d.get("workDir", "") for d in _jsonl(index) if d.get("sessionId") == sid), "")
    s = Session("kimi", sid, cwd)
    for wire in sorted(glob.glob(os.path.join(session_dir, "agents", "*", "wire.jsonl"))):
        agent = os.path.basename(os.path.dirname(wire))
        for d in _jsonl(wire):
            e = d.get("event") if isinstance(d.get("event"), dict) else d
            ts = _ts(d.get("time"))
            tid = "%s:%s" % (agent, e.get("toolCallId"))
            if e.get("type") == "tool.call":
                s.turn("%s:%s" % (agent, e.get("turnId")))
                ev = s.call(tid, e.get("name"), e.get("args") or {}, ts, (e.get("args") or {}).get("cwd") or cwd)
                if agent != "main":
                    ev["agent_id"] = agent
            elif e.get("type") == "tool.result":
                r = e.get("result") or {}
                s.result(tid, r.get("output"), r.get("isError"), ts)
    return [s.done()]


def _ro(path):
    return sqlite3.connect("file:%s?mode=ro" % path, uri=True, timeout=10)


def read_hermes(path, since=0):
    con = _ro(path)
    try:
        homes = dict(con.execute("SELECT id, cwd FROM sessions"))
        counts = {}
        for h in homes.values():
            counts[h] = counts.get(h, 0) + 1
        # Hermes's configured start folders (current and past): where it opened 50+ sessions.
        defaults = {h for h, n in counts.items() if n >= 50} | {None, ""}
        sessions, here = {}, {}
        for sid, role, content, call_id, tool_calls, ts in con.execute(
                "SELECT session_id, role, content, tool_call_id, tool_calls, timestamp FROM messages "
                "WHERE session_id IN (SELECT DISTINCT session_id FROM messages WHERE timestamp >= ?) "
                "ORDER BY session_id, timestamp, id", (since,)):
            s = sessions.get(sid)
            if s is None:
                # Hermes starts every chat in its configured folder, so that folder says nothing.
                s = sessions[sid] = Session("hermes", sid, homes.get(sid) or "", trust_cwd=homes.get(sid) not in defaults)
            if role == "user":
                s.prompt(content if isinstance(content, str) else "", ts)
            try:
                calls = json.loads(tool_calls) if tool_calls else []
            except Exception:
                calls = []
            for c in calls or []:
                fn = c.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                s.call(c.get("call_id") or c.get("id"), fn.get("name"), args, ts,
                       args.get("workdir") or here.get(sid) or s.cwd, explicit_cwd=bool(args.get("workdir")) or here.get(sid) not in defaults)
            if role == "tool" and call_id in s.pending:
                text, err = content or "", False
                try:
                    out = json.loads(content)
                    if isinstance(out, dict):
                        if out.get("status") in ("blocked", "pending_approval", "approval_required"):
                            s.result(call_id, "", denied=True, ts=ts)
                            continue
                        code = out.get("exit_code")
                        err = bool(out.get("error")) or (code not in (None, 0))
                        text = "\n".join(str(out.get(k) or "") for k in ("output", "error") if out.get(k))
                        if out.get("cwd"):
                            here[sid] = out["cwd"]
                except Exception:
                    pass
                s.result(call_id, text, err, ts)
        return [x.done() for x in sessions.values()]
    finally:
        con.close()


def read_opencode(path, since=0):
    con = _ro(path)
    try:
        homes = dict(con.execute("SELECT id, directory FROM session_v2"))
        sessions = {}
        for mid, sid, kind, created, data in con.execute(
                "SELECT id, session_id, type, time_created, data FROM session_message WHERE session_id IN "
                "(SELECT DISTINCT session_id FROM session_message WHERE time_created >= ?) "
                "ORDER BY session_id, seq", (since * 1000,)):
            s = sessions.get(sid)
            if s is None:
                s = sessions[sid] = Session("opencode", sid, homes.get(sid) or "")
            try:
                parts = _blocks(json.loads(data))
            except Exception:
                continue
            ts = (created or 0) / 1000.0
            if kind == "user":
                s.prompt("\n".join(b.get("text") or "" for b in parts if b.get("type") == "text"), ts, mid)
                continue
            for b in parts:
                if b.get("type") != "tool":
                    continue
                st = b.get("state") or {}
                inp, meta = st.get("input") or {}, st.get("metadata") or {}
                name = "bash" if b.get("name") in ("shell", "execute") else b.get("name")
                s.call(b.get("id"), name, inp, ts, inp.get("workdir") or s.cwd)
                code = meta.get("exit", meta.get("exitCode"))
                if st.get("status") == "error":
                    s.result(b.get("id"), st.get("error") or st.get("output") or "", True, ts)
                elif st.get("status") == "completed":
                    s.result(b.get("id"), st.get("output") or "", isinstance(code, int) and code != 0, ts)
        return [x.done() for x in sessions.values()]
    finally:
        con.close()


# ---------------------------------------------------------------- sources

def _home(env, default):
    return os.path.expanduser(os.environ.get(env) or default)


def _overrides():
    return config().get("harness_dirs") or {}


# name -> (reader, kind, list of sources). kind "file": one source is one session (or session dir);
# kind "db": one database holding many sessions (reader takes a `since` epoch).
def sources(name):
    o = _overrides()
    if name == "commandcode":
        root = os.path.expanduser(o.get(name) or "~/.commandcode/projects")
        return [p for p in glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True) if not p.endswith(".checkpoints.jsonl")]
    if name == "pi":
        root = os.path.expanduser(o.get(name) or "~/.pi/agent/sessions")
        return glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True)
    if name == "codex":
        root = os.path.expanduser(o.get(name) or os.path.join(_home("CODEX_HOME", "~/.codex"), "sessions"))
        return glob.glob(os.path.join(root, "**", "rollout-*.jsonl"), recursive=True)
    if name == "kimi":
        root = os.path.expanduser(o.get(name) or "~/.kimi-code/sessions")
        return [d for d in glob.glob(os.path.join(root, "*", "*")) if os.path.isdir(os.path.join(d, "agents"))]
    if name == "hermes":
        p = os.path.expanduser(o.get(name) or os.path.join(_home("HERMES_HOME", "~/.hermes"), "state.db"))
        return [p] if os.path.exists(p) else []
    if name == "opencode":
        p = os.path.expanduser(o.get(name) or "~/.local/share/opencode/opencode.db")
        return [p] if os.path.exists(p) else []
    return []


READERS = {"commandcode": (read_commandcode, "file"), "pi": (read_pi, "file"), "codex": (read_codex, "file"),
           "kimi": (read_kimi, "file"), "hermes": (read_hermes, "db"), "opencode": (read_opencode, "db")}


def enabled():
    want = config().get("harnesses")
    return [h for h in READERS if want is None or h in want]


def signature(path):
    """Changes whenever the source may hold new history."""
    paths = [path]
    if os.path.isdir(path):
        paths = sorted(glob.glob(os.path.join(path, "agents", "*", "wire.jsonl")))
    elif path.endswith(".db"):
        paths = [path, path + "-wal"]
    sig = []
    for p in paths:
        try:
            st = os.stat(p)
            sig.append([st.st_size, int(st.st_mtime)])
        except OSError:
            pass
    return sig


def mtime(path):
    return max((s[1] for s in signature(path)), default=0)


def files_of(path):
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "agents", "*", "wire.jsonl")))
    return [path]
