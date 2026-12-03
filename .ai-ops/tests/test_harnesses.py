"""Other agents' history readers (lib/harnesses.py) and the Command Code live hook.

Each reader gets a minimal file in its agent's real format with one successful and one failed shell
call inside this repo, one call outside it, and a file edit. Expected: the same canonical events a
Claude Code transcript would give (tool `Bash`/`Edit`, ok 1/0, error signature, in_repo)."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
sys.path[:0] = [os.path.join(ROOT, "lib"), os.path.join(ROOT, "analysis")]

import harnesses  # noqa: E402

OUT = "/tmp" if os.path.isdir("/tmp") else os.path.expanduser("~")
TOKEN = "ghp_" + "Ab3" * 12          # built at runtime: no literal token in the repo


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestCanonical(unittest.TestCase):
    def test_shell_names_become_bash(self):
        for name, ti in [("shell_command", {"command": "ls"}), ("bash", {"command": "ls"}), ("terminal", {"command": "ls"}),
                         ("exec_command", {"cmd": "ls"}), ("shell", {"command": ["bash", "-lc", "ls"]}),
                         ("local_shell", {"command": ["ls"]})]:
            self.assertEqual(harnesses.canonical(name, ti), ("Bash", {"command": "ls", "run_in_background": None}), name)

    def test_file_tools(self):
        self.assertEqual(harnesses.canonical("read_file", {"paths": ["a.py"]})[0:2], ("Read", {"file_path": "a.py"}))
        self.assertEqual(harnesses.canonical("edit", {"path": "a.py", "edits": []}), ("Edit", {"file_path": "a.py"}))
        self.assertEqual(harnesses.canonical("patch", {"path": "a.py"}), ("Edit", {"file_path": "a.py"}))
        self.assertEqual(harnesses.canonical("apply_patch", {"input": "*** Begin Patch\n*** Add File: x/y.py\n+1\n"}),
                         ("Write", {"file_path": "x/y.py"}))
        self.assertEqual(harnesses.canonical("web_search", {"query": "q"}), ("web_search", {"query": "q"}))


class ReaderCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ai-ops-harness-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def check(self, result, harness):
        evs = [e for e in result["events"] if e.get("tool")]
        bash = [e for e in evs if e["tool"] == "Bash"]
        self.assertEqual(result["session"]["harness"], harness)
        self.assertTrue(result["session"]["session_id"].startswith(harness + ":"))
        ok = [e for e in bash if e["in_repo"] and e["ok"] == 1]
        bad = [e for e in bash if e["in_repo"] and e["ok"] == 0]
        self.assertTrue(ok, evs)
        self.assertTrue(bad, evs)
        self.assertTrue(bad[0].get("error_sig"))
        self.assertTrue(any(not e["in_repo"] for e in bash), "a call outside the repo must not count")
        self.assertTrue(any(e["tool"] in ("Edit", "Write") and e["in_repo"] for e in evs), evs)
        blob = json.dumps(result)
        self.assertNotIn(TOKEN, blob)
        return evs


class TestReaders(ReaderCase):
    def test_commandcode(self):
        p = os.path.join(self.tmp, "s1.jsonl")
        ts = "2026-12-01T10:00:0%dZ"
        _write_jsonl(p, [
            {"type": "session", "id": "s1", "cwd": REPO},
            {"timestamp": ts % 0, "message": {"role": "user", "content": "run the tests"}},
            {"timestamp": ts % 1, "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "a", "name": "shell_command", "input": {"command": "git status --short"}},
                {"type": "tool_use", "id": "b", "name": "shell_command", "input": {"command": "pnpm test"}},
                {"type": "tool_use", "id": "c", "name": "edit_file", "input": {"file_path": "src/x.ts", "old_string": "a", "new_string": "b"}},
                {"type": "tool_use", "id": "d", "name": "shell_command", "input": {"command": "ls", "cwd": OUT}}]}},
            {"timestamp": ts % 2, "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "M a.ts"},
                {"type": "tool_result", "tool_use_id": "b", "content": "Exit code: 1\nError: token=" + TOKEN},
                {"type": "tool_result", "tool_use_id": "c", "content": "ok"},
                {"type": "tool_result", "tool_use_id": "d", "content": "x"}]}},
        ])
        evs = self.check(harnesses.read_commandcode(p)[0], "commandcode")
        self.assertEqual([e for e in evs if e["tool"] == "Bash"][0]["harness_tool"], "shell_command")

    def test_pi(self):
        p = os.path.join(self.tmp, "s.jsonl")
        _write_jsonl(p, [
            {"type": "session", "id": "p1", "cwd": REPO, "timestamp": "2026-12-01T10:00:00Z"},
            {"type": "message", "id": "u1", "timestamp": "2026-12-01T10:00:01Z", "message": {"role": "user", "content": [{"type": "text", "text": "fix it"}]}},
            {"type": "message", "timestamp": "2026-12-01T10:00:02Z", "message": {"role": "assistant", "content": [
                {"type": "toolCall", "id": "1", "name": "bash", "arguments": {"command": "make build"}},
                {"type": "toolCall", "id": "2", "name": "bash", "arguments": {"command": "make test"}},
                {"type": "toolCall", "id": "3", "name": "edit", "arguments": {"path": REPO + "/a.py", "edits": []}},
                {"type": "toolCall", "id": "4", "name": "bash", "arguments": {"command": "cd %s && ls" % OUT}}]}},
            {"type": "message", "message": {"role": "toolResult", "toolCallId": "1", "content": [{"type": "text", "text": "built"}]}},
            {"type": "message", "message": {"role": "toolResult", "toolCallId": "2", "isError": True, "content": [{"type": "text", "text": "FAIL test_a\nexit 2"}]}},
            {"type": "message", "message": {"role": "toolResult", "toolCallId": "3", "content": [{"type": "text", "text": "ok"}]}},
            {"type": "message", "message": {"role": "toolResult", "toolCallId": "4", "content": [{"type": "text", "text": "x"}]}},
        ])
        self.check(harnesses.read_pi(p)[0], "pi")

    def test_codex(self):
        p = os.path.join(self.tmp, "rollout-2026-12-01T10-00-00-c1.jsonl")
        out = lambda code, text: json.dumps({"output": text, "metadata": {"exit_code": code, "duration_seconds": 0.1}})
        _write_jsonl(p, [
            {"timestamp": "2026-12-01T10:00:00Z", "type": "session_meta", "payload": {"id": "c1", "cwd": REPO}},
            {"timestamp": "2026-12-01T10:00:00Z", "type": "turn_context", "payload": {"cwd": REPO, "model": "gpt-x"}},
            {"timestamp": "2026-12-01T10:00:01Z", "type": "event_msg", "payload": {"type": "user_message", "message": "add a test"}},
            {"timestamp": "2026-12-01T10:00:02Z", "type": "response_item", "payload": {"type": "function_call", "name": "shell", "call_id": "x1",
                                                                                        "arguments": json.dumps({"command": ["bash", "-lc", "cargo build"], "workdir": REPO})}},
            {"timestamp": "2026-12-01T10:00:03Z", "type": "response_item", "payload": {"type": "function_call_output", "call_id": "x1", "output": out(0, "ok")}},
            {"timestamp": "2026-12-01T10:00:04Z", "type": "response_item", "payload": {"type": "function_call", "name": "exec_command", "call_id": "x2",
                                                                                        "arguments": json.dumps({"cmd": "cargo test"})}},
            {"timestamp": "2026-12-01T10:00:05Z", "type": "response_item", "payload": {"type": "function_call_output", "call_id": "x2",
                                                                                        "output": "Process exited with code 101\nOutput:\nerror[E0308]: mismatched types"}},
            {"timestamp": "2026-12-01T10:00:06Z", "type": "response_item", "payload": {"type": "custom_tool_call", "name": "apply_patch", "call_id": "x3",
                                                                                        "input": "*** Begin Patch\n*** Update File: src/lib.rs\n@@\n-a\n+b\n*** End Patch"}},
            {"timestamp": "2026-12-01T10:00:07Z", "type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "x3", "output": out(0, "Success")}},
            {"timestamp": "2026-12-01T10:00:08Z", "type": "response_item", "payload": {"type": "function_call", "name": "shell", "call_id": "x4",
                                                                                        "arguments": json.dumps({"command": ["ls"], "workdir": OUT})}},
            {"timestamp": "2026-12-01T10:00:09Z", "type": "response_item", "payload": {"type": "function_call_output", "call_id": "x4", "output": out(0, "x")}},
        ])
        r = harnesses.read_codex(p)[0]
        self.check(r, "codex")
        self.assertEqual(r["session"]["model"], "gpt-x")

    def test_kimi(self):
        sess = os.path.join(self.tmp, "sessions", "ws", "k1")
        os.makedirs(os.path.join(sess, "agents", "main"))
        _write_jsonl(os.path.join(self.tmp, "session_index.jsonl"), [{"sessionId": "k1", "workDir": REPO}])
        _write_jsonl(os.path.join(sess, "agents", "main", "wire.jsonl"), [
            {"time": 1764583200000, "event": {"type": "tool.call", "toolCallId": "1", "turnId": "t1", "name": "Bash", "args": {"command": "npm run lint"}}},
            {"time": 1764583201000, "event": {"type": "tool.result", "toolCallId": "1", "result": {"output": "clean"}}},
            {"time": 1764583202000, "event": {"type": "tool.call", "toolCallId": "2", "turnId": "t1", "name": "Bash", "args": {"command": "npm test"}}},
            {"time": 1764583203000, "event": {"type": "tool.result", "toolCallId": "2", "result": {"output": "1 failing", "isError": True}}},
            {"time": 1764583204000, "event": {"type": "tool.call", "toolCallId": "3", "turnId": "t1", "name": "Edit", "args": {"path": REPO + "/x.js"}}},
            {"time": 1764583205000, "event": {"type": "tool.result", "toolCallId": "3", "result": {"output": "ok"}}},
            {"time": 1764583206000, "event": {"type": "tool.call", "toolCallId": "4", "turnId": "t2", "name": "Bash", "args": {"command": "ls", "cwd": OUT}}},
            {"time": 1764583207000, "event": {"type": "tool.result", "toolCallId": "4", "result": {"output": "x"}}},
        ])
        self.check(harnesses.read_kimi(sess)[0], "kimi")

    def test_hermes_counts_only_explicit_repo_work(self):
        db = os.path.join(self.tmp, "state.db")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE sessions (id TEXT, cwd TEXT)")
        con.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, tool_call_id TEXT, tool_calls TEXT, timestamp REAL)")
        # 60 chat sessions start in the repo: that folder is Hermes's default, so cwd alone says nothing
        con.executemany("INSERT INTO sessions VALUES (?, ?)", [("h%d" % i, REPO) for i in range(60)])
        call = lambda cid, name, args: json.dumps([{"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}])
        rows = [("h0", "user", "check the build", None, None, 1.0),
                ("h0", "assistant", "", None, call("1", "web_search", {"query": "weather"}), 2.0),
                ("h0", "tool", json.dumps({"results": []}), "1", None, 3.0),
                ("h0", "assistant", "", None, call("2", "terminal", {"command": "make", "workdir": REPO}), 4.0),
                ("h0", "tool", json.dumps({"output": "ok", "exit_code": 0}), "2", None, 5.0),
                ("h0", "assistant", "", None, call("3", "terminal", {"command": "make test", "workdir": REPO}), 6.0),
                ("h0", "tool", json.dumps({"output": "boom", "exit_code": 2}), "3", None, 7.0),
                ("h0", "assistant", "", None, call("4", "patch", {"path": REPO + "/a.py", "old_string": "a", "new_string": "b"}), 8.0),
                ("h0", "tool", json.dumps({"success": True}), "4", None, 9.0),
                ("h0", "assistant", "", None, call("5", "terminal", {"command": "ls", "workdir": OUT}), 10.0),
                ("h0", "tool", json.dumps({"output": "x", "exit_code": 0}), "5", None, 11.0),
                ("h0", "assistant", "", None, call("6", "terminal", {"command": "uptime"}), 12.0),
                ("h0", "tool", json.dumps({"output": "up", "exit_code": 0, "cwd": REPO}), "6", None, 13.0)]
        con.executemany("INSERT INTO messages (session_id, role, content, tool_call_id, tool_calls, timestamp) VALUES (?,?,?,?,?,?)", rows)
        con.commit()
        con.close()
        r = [x for x in harnesses.read_hermes(db) if x["session"]["session_id"] == "hermes:h0"][0]
        evs = self.check(r, "hermes")
        by = {e["tool_use_id"]: e for e in evs}
        self.assertFalse(by["1"]["in_repo"], "a web search in Hermes's default folder is not repo work")
        self.assertFalse(by["6"]["in_repo"], "a bare command in the default folder is not repo work")


class TestCommandCodeHook(unittest.TestCase):
    def test_failed_shell_logged_as_failure(self):
        tmp = tempfile.mkdtemp(prefix="ai-ops-cc-")
        self.addCleanup(shutil.rmtree, tmp, True)
        env = dict(os.environ, AI_OPS_DATA=os.path.join(tmp, "data"), AI_OPS_NO_SPAWN="1")
        env.pop("AI_OPS_DISABLE", None)
        payload = {"hook_event_name": "PostToolUse", "session_id": "cc1", "cwd": REPO, "tool_name": "shell_command",
                   "tool_input": {"command": "pnpm test"}, "tool_response": "Exit code: 1\nError: secret=" + TOKEN}
        r = subprocess.run([sys.executable, os.path.join(ROOT, "hooks", "log_event.py"), "--harness", "commandcode"],
                           input=json.dumps(payload), capture_output=True, text=True, env=env, timeout=20)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = []
        for d, _, fs in os.walk(os.path.join(tmp, "data", "events")):
            for f in fs:
                with open(os.path.join(d, f)) as fh:
                    lines += [json.loads(x) for x in fh]
        self.assertEqual(len(lines), 1, lines)
        e = lines[0]
        self.assertEqual((e["tool"], e["ok"], e["harness"], e["session_id"], e["event"]),
                         ("Bash", 0, "commandcode", "commandcode:cc1", "PostToolUseFailure"))
        self.assertNotIn(TOKEN, json.dumps(e))


if __name__ == "__main__":
    unittest.main()
