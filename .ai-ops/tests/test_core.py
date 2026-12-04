"""Unit tests: normalization, redaction, error signatures, miner, classification, scoring.
Run: python3 -m unittest discover -s .ai-ops/tests -t .ai-ops   (stdlib only)"""
import os
import random
import string
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TMP = tempfile.mkdtemp(prefix="ai-ops-test-")
os.environ["AI_OPS_DATA"] = os.path.join(TMP, "data")
os.environ["AI_OPS_REGISTRY"] = os.path.join(TMP, "registry")
sys.path[:0] = [os.path.join(ROOT, "lib"), os.path.join(ROOT, "analysis")]

from normalize import bash_signature  # noqa: E402
from signatures import tool_signature, error_signature, jaccard, sig_tokens  # noqa: E402
from redact import redact, preview  # noqa: E402
import score  # noqa: E402
import mine_sequences  # noqa: E402
import mine_errors  # noqa: E402

CASES = [
    ("cd /home/a/repo && npx jest src/foo.test.ts --runInBand", "bash:jest <PATH.ts> --runInBand"),
    ("pnpm vitest run src/a/b.test.ts", "bash:pnpm vitest run <PATH.ts>"),
    ("uv run pytest tests/test_x.py -q", "bash:pytest <PATH.py> -q"),
    ("FOO=1 BAR=2 make build", "bash:BAR=<V> FOO=<V> make build"),
    ("sudo systemctl restart docker", "bash:systemctl restart docker"),
    ("time npm test", "bash:npm test"),
    ("git commit -m 'fix: thing && other'", "bash:git commit -m <STR>"),
    ("echo 'a;b' | grep a", "bash:echo <STR> && grep a"),
    ("git log --oneline -5", "bash:git log --oneline <N>"),
    ("ls -la /tmp/x", "bash:ls -la <PATH>"),
    ("curl -s https://api.github.com/repos/o/r", "bash:curl -s <URL:api.github.com>"),
    ("git checkout 1a2b3c4d5e6f", "bash:git checkout <ID>"),
    ("docker logs 3f2a9c1b-1111-2222-3333-444455556666", "bash:docker logs <ID>"),
    ("sleep 30", "bash:sleep <N>"),
    ("python3 -m http.server --port 8080", "bash:python3 -m http.server --port <PORT>"),
    ("cat 'C:\\Users\\a\\file.txt'", "bash:cat <PATH.txt>"),
    ("pnpm dlx prettier --check .", "bash:prettier --check ."),
    ("timeout 60 cargo test", "bash:cargo test"),
    ("git diff HEAD~1 -- src/x.py src/y.py", "bash:git diff HEAD~1 -- <PATH.py>…"),
    ("cd sub && ls", "bash:ls"),
    ("npm run lint || true", "bash:npm run lint"),
    ("docker run -e APP_MODE=prod -e DB_URL=x img", "bash:docker run -e APP_MODE=<V> -e DB_URL=<V> img"),
]


class TestNormalize(unittest.TestCase):
    def test_table(self):
        for cmd, want in CASES:
            with self.subTest(cmd=cmd):
                self.assertEqual(bash_signature(cmd)["sig"], want)

    def test_heredoc(self):
        s = bash_signature("cat > /tmp/x.py <<'EOF'\nprint(1) && rm -rf /\nEOF\npython3 /tmp/x.py")
        self.assertIn("<HEREDOC>", s["sig"])
        self.assertNotIn("rm -rf", s["sig"])

    def test_multiline_continuation(self):
        self.assertEqual(bash_signature("git log \\\n  --oneline")["sig"], "bash:git log --oneline")

    def test_quoted_operators_not_split(self):
        self.assertEqual(len(bash_signature("echo \"a && b; c | d\"")["subs"]), 1)

    def test_pipe_split(self):
        self.assertEqual(len(bash_signature("cat a.txt | head -5 | wc -l")["subs"]), 3)

    def test_cwd_captured(self):
        self.assertEqual(bash_signature("cd /srv/app && make")["cwd"], "/srv/app")

    def test_long_command_capped(self):
        s = bash_signature("echo " + "x" * 5000)
        self.assertLessEqual(len(s["sig"]), 410)
        self.assertLessEqual(len(s["sig_exact"]), 310)

    def test_slots_recorded(self):
        s = bash_signature("pnpm vitest run src/foo.test.ts")
        self.assertIn(("<PATH.ts>", "src/foo.test.ts"), [tuple(x) for x in s["slots"]])

    def test_intent(self):
        self.assertEqual(bash_signature("pnpm vitest run x.test.ts")["intent"], "test")
        self.assertEqual(bash_signature("git status")["intent"], "git")
        self.assertEqual(bash_signature("wrangler deploy")["intent"], "deploy")

    def test_tools(self):
        self.assertEqual(tool_signature("Read", {"file_path": "/r/src/a/b/c.ts"}, "/r")["sig"], "read:src/a/*.ts")
        self.assertEqual(tool_signature("Read", {"file_path": "/r/src/a/b/c.ts"}, "/r")["sig_exact"], "read:src/a/b/c.ts")
        self.assertEqual(tool_signature("mcp__gh__get_pr", {"b": 1, "a": 2})["sig"], "mcp:gh:get_pr(a,b)")
        self.assertEqual(tool_signature("Agent", {"subagent_type": "Explore"})["sig"], "subagent:Explore")
        self.assertTrue(tool_signature("WebFetch", {"url": "https://docs.x.com/a?b=1"})["sig"].startswith("http:fetch docs.x.com"))
        self.assertEqual(tool_signature("Grep", {"pattern": "foo123", "path": "/r/src"}, "/r")["intent"], "search")


def _fake_secrets(rng):
    a = string.ascii_letters + string.digits
    r = lambda n, al=a: "".join(rng.choice(al) for _ in range(n))
    return [
        "sk-" + r(40), "sk-ant-api03-" + r(60), "AKIA" + r(16, string.ascii_uppercase + string.digits),
        "ghp_" + r(36), "github_pat_" + r(50), "xoxb-" + r(12) + "-" + r(20), "AIza" + r(35),
        "eyJ" + r(20) + "." + r(30) + "." + r(25), "postgres://user:" + r(12) + "@db.host:5432/x",
        "-----BEGIN RSA PRIVATE KEY-----\n" + r(64) + "\n-----END RSA PRIVATE KEY-----",
    ]


class TestRedact(unittest.TestCase):
    def test_property_no_secret_survives(self):
        rng = random.Random(7)
        ctx = ["{}", "export TOKEN={}", "curl -H 'Authorization: Bearer {}' x", '{{"api_key": "{}"}}', "password={}",
               "line1\n{}\nline3", "url=https://x/?k={}&a=b", "  {}  ", "Error: bad key {} for user",
               "N8N_ENCRYPTION_KEY={} node x", "x-api-key: {}"]
        for _ in range(60):
            for sec in _fake_secrets(rng):
                for c in ctx:
                    text = c.format(sec)
                    red = redact(text)
                    core = sec.split("\n")[1] if "PRIVATE KEY" in sec else sec
                    self.assertNotIn(core[-16:], red, (text, red))

    def test_preview_redacts_both_ends(self):
        p = preview("ghp_" + "a" * 36 + " " + "x" * 2000 + " sk-" + "b" * 40)
        self.assertNotIn("a" * 36, p)
        self.assertNotIn("b" * 40, p)

    def test_plain_text_untouched(self):
        self.assertEqual(redact("pnpm vitest run src/a.ts"), "pnpm vitest run src/a.ts")
        self.assertEqual(redact("monkey=banana KEYBOARD=us"), "monkey=banana KEYBOARD=us")

    def test_env_style_secret(self):
        self.assertNotIn("protokey123", redact("N8N_ENCRYPTION_KEY=" + "proto" + "key" + "123456789 node x"))
        self.assertNotIn(os.path.expanduser("~") + "/", redact("cat %s/x" % os.path.expanduser("~")))
        user = os.path.basename(os.path.expanduser("~"))
        if len(user) >= 4:
            self.assertNotIn(user, redact("fatal: unable to auto-detect email address (got '%s@box.(none)')" % user))
        self.assertNotIn("abcdef123456", redact("key " + "sk_" + "live_" + "abcdef123456"))
        long = "x" * 190 + os.path.expanduser("~").replace("/", "-") + "-repo " + "y" * 3000
        self.assertNotIn(os.path.expanduser("~").replace("/", "-")[3:], preview(long))
        self.assertEqual(redact("Token figures are estimates"), "Token figures are estimates")
        enc = os.path.expanduser("~").replace("/", "-")
        self.assertNotIn(enc, redact("S=/tmp/claude-1000/%s-repo/x" % enc))


class TestErrorSig(unittest.TestCase):
    def test_ts_error(self):
        h1, t1, _ = error_signature("src/a.ts(3,4): error TS2307: Cannot find module './x' or its types")
        h2, t2, _ = error_signature("lib/b.ts(9,1): error TS2307: Cannot find module '../y' or its types")
        self.assertEqual(h1, h2)
        self.assertIn("ts", t1)

    def test_python_traceback_last_line(self):
        _, t, _ = error_signature("Traceback (most recent call last):\n  File \"/a/b.py\", line 3\nModuleNotFoundError: No module named 'yaml'")
        self.assertTrue(t.startswith("modulenotfounderror"))

    def test_exit_code(self):
        h, t, code = error_signature("Exit code 2\n")
        self.assertEqual(code, 2)

    def test_jaccard(self):
        self.assertGreater(jaccard(sig_tokens("cannot find module <str>"), sig_tokens("cannot find module <str> x")), 0.7)


class _DS:
    """Minimal Dataset stand-in."""
    def __init__(self, sessions):
        self.sessions = sessions

    def tasks(self):
        for sid, evs in self.sessions.items():
            yield sid, "t", [e for e in evs if e.get("tool")]

    def tool_events(self):
        for sid, evs in self.sessions.items():
            for e in evs:
                yield sid, e


def _ev(sig, intent="run", ok=1, exact=None, slots=None, err=None, cmd=None):
    return {"tool": "Bash", "sig": sig, "sig_exact": exact or sig, "intent": intent, "ok": ok, "slots": slots or [],
            "error_sig": err, "error_sig_text": err and "e " + err, "input_digest": {"command": cmd or sig[5:]}, "_tok": (10, 100, 0)}


class TestMiner(unittest.TestCase):
    def setUp(self):
        # known answer: A -> explore -> B -> C occurs in 4 sessions; noise elsewhere
        sess = {}
        for i in range(4):
            sess["s%d" % i] = [_ev("bash:noise%d" % i), _ev("bash:make build", "build"),
                               _ev("bash:cat x", "read"), _ev("bash:cat y", "read"),
                               _ev("bash:pytest <PATH.py>", "test", exact="bash:pytest t%d.py" % (i % 2), slots=[["<PATH.py>", "t%d.py" % (i % 2)]]),
                               _ev("bash:git status", "git")]
        sess["s9"] = [_ev("bash:make build", "build"), _ev("bash:other")]
        self.ds = _DS(sess)
        self.cfg = {"min_occurrences": 3, "min_sessions": 2, "explore_collapse": True}

    def test_finds_closed_pattern(self):
        pats = mine_sequences.mine(self.ds, self.cfg)
        keys = [p["key"] for p in pats]
        self.assertIn("bash:make build ⟶ explore ⟶ bash:pytest <PATH.py> ⟶ bash:git status", keys)
        # sub-patterns with the same support are dropped (closed)
        self.assertNotIn("bash:pytest <PATH.py> ⟶ bash:git status", keys)
        p = [p for p in pats if p["key"].startswith("bash:make build ⟶ explore")][0]
        self.assertEqual(p["occurrences"], 4)
        self.assertEqual(len(p["sessions"]), 4)
        self.assertEqual(len(p["varying_slots"]), 1)

    def test_classification(self):
        pats = score.score_all(mine_sequences.mine(self.ds, self.cfg), {"risk_patterns": r"\bgit push\b"}, [], 30)
        p = [p for p in pats if p["key"].startswith("bash:make build ⟶ explore")][0]
        self.assertEqual(p["class"], "D1")
        self.assertEqual(p["risk"], "low")
        self.assertGreater(p["priority"], 0)

    def test_classes(self):
        self.assertEqual(score.classify({"intents": ["test"], "exact_variants": 1}), "D0")
        self.assertEqual(score.classify({"intents": ["test"], "exact_variants": 5, "varying_slots": {"a": 1}}), "D1")
        self.assertEqual(score.classify({"intents": ["test"], "exact_variants": 3, "varying_slots": dict.fromkeys("abcd")}), "D2")
        self.assertEqual(score.classify({"intents": ["test"], "exact_variants": 9, "varying_slots": dict.fromkeys("abcd")}), "J")
        self.assertEqual(score.classify({"intents": ["edit", "test"], "exact_variants": 1}), "J")
        self.assertEqual(score.classify({"intents": ["run"], "exact_variants": 4, "steps": ["bash:python3 - <<<HEREDOC>"]}), "J")

    def test_actions(self):
        hot = {"kind": "hot", "n_subs": 1, "median_output_bytes": 100}
        self.assertEqual(score.action_for(hot, "D0", "low"), "observe")      # one short command: no script
        self.assertEqual(score.action_for(dict(hot, n_subs=4), "D1", "low"), "script")
        self.assertEqual(score.action_for(dict(hot, median_output_bytes=50000), "D0", "low"), "compact-wrapper")
        self.assertEqual(score.action_for({"kind": "sequence", "n_subs": 5}, "J", "low"), "skill")

    def test_hot_family_groups_variants(self):
        sess = {}
        for i in range(8):
            tail = ["git rev-parse --abbrev-ref HEAD", "git diff --stat"][i % 2]
            sig = "bash:git status --short && head <N> && git log --oneline <N> && " + tail
            sess["h%d" % i] = [_ev(sig, "git", exact=sig)]
        hot = mine_sequences.hot_commands(_DS(sess), {"min_occurrences": 3, "min_sessions": 2})
        self.assertEqual(len(hot), 1)
        self.assertEqual(hot[0]["sig_variants"], 2)
        self.assertEqual(hot[0]["occurrences"], 8)
        self.assertEqual(score.classify(hot[0]), "D2")   # read-only family -> one union script

    def test_risk(self):
        self.assertEqual(score.risk({"steps": ["bash:git push origin x"], "intents": ["git"]}, {"risk_patterns": r"\bgit push\b"}), "high")
        self.assertEqual(score.risk({"steps": ["bash:wrangler deploy"], "intents": ["deploy"]}, {}), "high")

    def test_errors_recovery(self):
        sess = {}
        for i in range(3):
            sess["e%d" % i] = [_ev("bash:pnpm test", "test", ok=0, err="h1"), _ev("bash:pnpm install", "install"),
                               _ev("bash:pnpm test", "test")]
        out = mine_errors.mine(_DS(sess), {"recovery_window": 15}, [])
        self.assertEqual(len(out), 1)
        e = out[0]
        self.assertEqual(e["count"], 3)
        self.assertTrue(e["repeated"])
        self.assertEqual(e["fix_trajectories"][0]["steps"], ["bash:pnpm install", "bash:pnpm test"])
        # authored fields survive a re-mine; a documented error seen more often becomes recurring
        e.update(cause="missing deps", status="documented", count_at_status=2)
        out2 = mine_errors.mine(_DS(sess), {"recovery_window": 15}, [e])
        self.assertEqual(out2[0]["cause"], "missing deps")
        self.assertEqual(out2[0]["status"], "recurring")


if __name__ == "__main__":
    unittest.main()
