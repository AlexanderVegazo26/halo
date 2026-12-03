"""Hook tests: every fixture into every hook, exit 0, valid JSON, matching/non-matching, malformed input,
redaction of what lands on disk, and latency (50 runs per sync hook, wall time incl. interpreter start).
Set AI_OPS_TIMING=0 to skip the latency runs."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HOOKS = os.path.join(ROOT, "hooks")
FIX = os.path.join(HERE, "fixtures")
SYNC = ["on_failure.py", "on_prompt.py", "pre_tool.py", "stop_nudge.py", "session_end.py"]


# fake secrets are built at runtime so secret scanners (gitleaks) see no literal token in the repo
SECRETS = {"@SECRET1@": "ghp_" + "Zx9" * 12, "@SECRET2@": "Qw7" * 5 + "pLm", "@SECRET3@": "hunter2" * 3}


def fixtures():
    out = {}
    for p in glob.glob(os.path.join(FIX, "*.json")):
        with open(p) as f:
            txt = f.read()
        for k, v in SECRETS.items():
            txt = txt.replace(k, v)
        out[os.path.basename(p)[:-5]] = txt
    return out


class HookEnv:
    def __init__(self, mode="suggest"):
        self.tmp = tempfile.mkdtemp(prefix="ai-ops-hooks-")
        self.data = os.path.join(self.tmp, "data")
        self.reg = os.path.join(self.tmp, "registry")
        os.makedirs(self.reg)
        with open(os.path.join(ROOT, "config.json")) as f:
            cfg = json.load(f)
        cfg["mode"] = mode
        cfg["known_bad"] = [{"id": "KB-1", "regex": r"^npm install\b", "fix": "This repo uses pnpm: run `pnpm add <pkg>`."}]
        self.cfg = os.path.join(self.tmp, "config.json")
        with open(self.cfg, "w") as f:
            json.dump(cfg, f)
        sys.path[:0] = [os.path.join(ROOT, "lib")]
        from signatures import error_signature
        h, txt, _ = error_signature("Exit code 1\nError: Cannot find module 'express'")
        idx = {"v": 1, "errors": {h: {"id": "KE-001", "msg": "Known error KE-001 (seen 4× in 3 sessions): deps missing. Fix: pnpm install"}},
               "error_tokens": [[h, txt.split()]], "known_hashes": [h],
               "first_sig": {"bash:pnpm vitest run <PATH.ts>": {"script": "scripts/test-changed.sh", "pattern": "P-0001"}},
               "families": {"bash:git status --short && head <N> && git log --oneline <N>": {"script": "scripts/repo-context.sh", "pattern": "P-0009"}},
               "known_bad": [[r"^npm install\b", "This repo uses pnpm: run `pnpm add <pkg>`.", "KB-1"]],
               "terms": {"database": ["skill:db-reset-local"], "reset": ["skill:db-reset-local"], "seed": ["skill:db-reset-local"]},
               "refs": {"skill:db-reset-local": "/db-reset-local (skill)"}}
        with open(os.path.join(self.reg, "index.json"), "w") as f:
            json.dump(idx, f)
        self.env = dict(os.environ, AI_OPS_DATA=self.data, AI_OPS_REGISTRY=self.reg, AI_OPS_CONFIG=self.cfg, AI_OPS_NO_SPAWN="1")
        self.env.pop("AI_OPS_DISABLE", None)

    def run(self, hook, payload, extra=None):
        env = dict(self.env, **(extra or {}))
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, os.path.join(HOOKS, hook)], input=payload, capture_output=True, text=True, env=env, timeout=20)
        return r, (time.perf_counter() - t0) * 1000

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestHooks(unittest.TestCase):
    def setUp(self):
        self.h = HookEnv("suggest")

    def tearDown(self):
        self.h.close()

    def _json(self, r):
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout) if r.stdout.strip() else None

    def test_every_fixture_every_hook_exits_0(self):
        for name, payload in fixtures().items():
            for hook in sorted(os.listdir(HOOKS)):
                if not hook.endswith(".py"):
                    continue
                with self.subTest(hook=hook, fixture=name):
                    r, _ = self.h.run(hook, payload)
                    self._json(r)
        el = os.path.join(self.h.data, "hook-errors.log")
        self.assertFalse(os.path.exists(el) and open(el).read().strip(), open(el).read() if os.path.exists(el) else "")

    def test_malformed_and_empty_stdin(self):
        for hook in os.listdir(HOOKS):
            if hook.endswith(".py"):
                for bad in ("", "not json", "[1,2]", "{\"hook_event_name\": 5}", "\x00\xff"):
                    r, _ = self.h.run(hook, bad)
                    self.assertEqual(r.returncode, 0, (hook, bad, r.stderr))

    def test_kill_switch(self):
        r, _ = self.h.run("on_failure.py", fixtures()["PostToolUseFailure"], {"AI_OPS_DISABLE": "1"})
        self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_known_error_hint(self):
        o = self._json(self.h.run("on_failure.py", fixtures()["PostToolUseFailure"])[0])
        self.assertIn("KE-001", o["hookSpecificOutput"]["additionalContext"])
        self.assertLessEqual(len(o["hookSpecificOutput"]["additionalContext"]), 800)
        # once per session
        self.assertIsNone(self._json(self.h.run("on_failure.py", fixtures()["PostToolUseFailure"])[0]))

    def test_unknown_error_no_output(self):
        p = json.loads(fixtures()["PostToolUseFailure"])
        p["error"] = "Exit code 3\nsomething entirely different happened here"
        self.assertIsNone(self._json(self.h.run("on_failure.py", json.dumps(p))[0]))

    def test_prompt_hint(self):
        o = self._json(self.h.run("on_prompt.py", fixtures()["UserPromptSubmit"])[0])
        self.assertIn("/db-reset-local", o["hookSpecificOutput"]["additionalContext"])
        p = json.loads(fixtures()["UserPromptSubmit"])
        p["prompt"] = "write a poem about autumn"
        p["session_id"] = "other"
        self.assertIsNone(self._json(self.h.run("on_prompt.py", json.dumps(p))[0]))

    def test_pre_tool_suggest_and_enforce(self):
        o = self._json(self.h.run("pre_tool.py", fixtures()["PreToolUse"])[0])
        self.assertIn("pnpm add", o["hookSpecificOutput"]["additionalContext"])
        self.assertNotIn("permissionDecision", o["hookSpecificOutput"])
        p = json.loads(fixtures()["PreToolUse"])
        p["tool_input"]["command"] = "pnpm vitest run src/x.test.ts"
        o = self._json(self.h.run("pre_tool.py", json.dumps(p))[0])
        self.assertIn("scripts/test-changed.sh", o["hookSpecificOutput"]["additionalContext"])
        p["tool_input"]["command"] = "git status --short | head -30; git log --oneline -5; git diff --stat"
        o = self._json(self.h.run("pre_tool.py", json.dumps(p))[0])
        self.assertIn("scripts/repo-context.sh", o["hookSpecificOutput"]["additionalContext"])  # family match
        enf = HookEnv("enforce")
        try:
            o = self._json(enf.run("pre_tool.py", fixtures()["PreToolUse"])[0])
            self.assertEqual(o["hookSpecificOutput"]["permissionDecision"], "deny")
        finally:
            enf.close()
        obs = HookEnv("observe")
        try:
            for hook, fx in (("pre_tool.py", "PreToolUse"), ("on_failure.py", "PostToolUseFailure"), ("on_prompt.py", "UserPromptSubmit")):
                self.assertIsNone(self._json(obs.run(hook, fixtures()[fx])[0]))
        finally:
            obs.close()

    def test_logged_events_are_redacted(self):
        for fx in ("PostToolUse", "PostToolUse_sensitive", "UserPromptSubmit"):
            self._json(self.h.run("log_event.py", fixtures()[fx])[0])
        blob = "".join(open(p).read() for p in glob.glob(os.path.join(self.h.data, "events", "*", "*.jsonl")))
        self.assertIn("pnpm vitest run", blob)
        for secret in SECRETS.values():
            self.assertNotIn(secret, blob)
        for line in blob.splitlines():
            self.assertLessEqual(len(line.encode()), 4096)

    def test_stop_nudge_after_new_recovery(self):
        sid = "nudge-sess"
        fail = json.loads(fixtures()["PostToolUseFailure"]); fail["session_id"] = sid
        fail["error"] = "Exit code 1\nzzz brand new failure kind"
        ok = json.loads(fixtures()["PostToolUse"]); ok["session_id"] = sid
        ok["tool_input"]["command"] = "pnpm test"
        self._json(self.h.run("log_event.py", json.dumps(fail))[0])
        self._json(self.h.run("log_event.py", json.dumps(ok))[0])
        stop = json.loads(fixtures()["Stop"]); stop["session_id"] = sid
        o = self._json(self.h.run("stop_nudge.py", json.dumps(stop))[0])
        self.assertIn("/harvest", o["systemMessage"])
        self.assertNotIn("decision", o)

    @unittest.skipIf(os.environ.get("AI_OPS_TIMING") == "0", "timing disabled")
    def test_latency(self):
        budget = json.load(open(os.path.join(ROOT, "config.json"))).get("max_hook_ms", 150)
        fx = {"on_failure.py": "PostToolUseFailure", "on_prompt.py": "UserPromptSubmit", "pre_tool.py": "PreToolUse",
              "stop_nudge.py": "Stop", "session_end.py": "SessionEnd"}
        report = []
        for hook in SYNC:
            ts = []
            for i in range(50):
                p = json.loads(fixtures()[fx[hook]])
                p["session_id"] = "lat-%d" % i
                _, ms = self.h.run(hook, json.dumps(p))
                ts.append(ms)
            ts.sort()
            p50, p95 = ts[24], ts[47]
            report.append("%s p50=%.1fms p95=%.1fms" % (hook, p50, p95))
            self.assertLess(p95, budget, hook)
        with open(os.path.join(tempfile.gettempdir(), "ai-ops-hook-latency.txt"), "w") as f:
            f.write("\n".join(report) + "\n")
        print("\n" + "\n".join(report))


if __name__ == "__main__":
    unittest.main()
