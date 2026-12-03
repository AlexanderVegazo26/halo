"""Phase 0 recon -> .ai-ops/RECON.md. Deterministic: same repo state, same file (except versions/dates)."""
import collections
import glob
import os
import platform
import re
import subprocess
import time

from common import REPO, ROOT, DATA, config, load_json, repo_identity
import store


def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, cwd=REPO, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def _files():
    out = _sh("git ls-files")
    return out.splitlines() if out else []


def languages(files):
    ext = collections.Counter()
    for f in files:
        b = os.path.basename(f)
        if "." in b:
            ext[b.rsplit(".", 1)[1].lower()] += 1
    return ext.most_common(10)


LOCKS = {"pnpm-lock.yaml": "pnpm", "package-lock.json": "npm", "yarn.lock": "yarn", "bun.lock": "bun", "bun.lockb": "bun",
         "uv.lock": "uv", "poetry.lock": "poetry", "requirements.txt": "pip", "Cargo.lock": "cargo", "go.sum": "go",
         "pubspec.lock": "flutter/dart", "Gemfile.lock": "bundler", "CMakeLists.txt": "cmake"}


def commands(files):
    L = []
    pj = load_json(os.path.join(REPO, "package.json"))
    if isinstance(pj, dict) and pj.get("scripts"):
        L.append("package.json scripts: " + ", ".join("`%s`" % k for k in list(pj["scripts"])[:25]))
    for mk in ("Makefile", "justfile", "Taskfile.yml"):
        p = os.path.join(REPO, mk)
        if os.path.exists(p):
            tg = re.findall(r"^([A-Za-z0-9_.-]+):", open(p, encoding="utf-8", errors="replace").read(), re.M)
            L.append("%s targets: %s" % (mk, ", ".join("`%s`" % t for t in tg[:25])))
    pp = os.path.join(REPO, "pyproject.toml")
    if os.path.exists(pp):
        txt = open(pp, encoding="utf-8", errors="replace").read()
        tools = sorted(set(re.findall(r"^\[tool\.([\w-]+)", txt, re.M)))
        L.append("pyproject tools: " + ", ".join(tools))
    for f in ("turbo.json", "nx.json", "pnpm-workspace.yaml", "tox.ini", "noxfile.py"):
        if f in files:
            L.append("task runner/monorepo: `%s`" % f)
    return L


def agent_config():
    L = []
    for p in (".claude/settings.json", ".claude/settings.local.json"):
        fp = os.path.join(REPO, p)
        if os.path.exists(fp):
            s = load_json(fp, {}) or {}
            L.append("`%s`: hooks on %s" % (p, ", ".join(sorted((s.get("hooks") or {}).keys())) or "none"))
    for d in ("skills", "commands", "agents", "rules"):
        n = glob.glob(os.path.join(REPO, ".claude", d, "*"))
        if n:
            L.append("`.claude/%s/`: %d entries" % (d, len(n)))
    for f in ("CLAUDE.md", "AGENTS.md", ".github/copilot-instructions.md", ".cursorrules"):
        fp = os.path.join(REPO, f)
        if os.path.exists(fp):
            L.append("`%s`: %d lines" % (f, sum(1 for _ in open(fp, encoding="utf-8", errors="replace"))))
    if os.path.isdir(os.path.join(REPO, ".cursor")):
        L.append("`.cursor/` present")
    return L


def history():
    ing = store.ingested_files()
    meta = []
    for p in ing:
        u = load_json(os.path.join(DATA, "usage", os.path.basename(p)[:-6] + ".json"), {}) or {}
        s = u.get("session") or {}
        if s.get("first_ts"):
            meta.append(s)
    size = sum(os.path.getsize(p) for p in ing)
    if not meta:
        return ["No Claude Code sessions with events in this repo were found in %s (last %s days)." % (
            config().get("transcripts_dir"), config().get("ingest_days"))]
    first = time.strftime("%Y-%m-%d", time.gmtime(min(s["first_ts"] for s in meta)))
    last = time.strftime("%Y-%m-%d", time.gmtime(max(s["last_ts"] for s in meta)))
    where = collections.Counter((s.get("cwd_rel") or "?").split("/")[0] if not (s.get("cwd_rel") or "").startswith("~") else "/".join((s.get("cwd_rel") or "").split("/")[:4]) for s in meta)
    return ["Sessions with events in this repo: **%d** (%s → %s), %.1f MB of extracted events." % (len(meta), first, last, size / 1e6),
            "Session start folders: " + ", ".join("`%s` %d" % kv for kv in where.most_common(6))]


SCHEMA = """Transcript JSONL schema as observed (Claude Code 2.1.335), which `lib/transcript.py` follows:
- one JSON record per line; `type` ∈ `user`, `assistant`, `system` (+ `summary`, `file-history-snapshot`, ignored).
- common: `sessionId`, `uuid`, `parentUuid`, `timestamp` (ISO), `cwd`, `gitBranch`, `entrypoint`; user records carry `promptId`.
- assistant: `message.id`, `message.model`, `message.content[]` with `{type: tool_use, id, name, input}`;
  `message.usage` = `input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`.
  One API message can span several records (same `message.id`); usage is keyed by `message.id`.
- user: `message.content` is a string (a prompt) or blocks; `{type: tool_result, tool_use_id, content, is_error}`
  pairs with the tool_use; `toolUseResult` holds `stdout`/`stderr`/`interrupted` for Bash.
- system: `subtype` such as `compact_boundary` (compaction).
- subagents: `<project>/<sessionId>/subagents/agent-<id>.jsonl` with a sibling `.meta.json` (`agentType`)."""


def write():
    files = _files()
    import scan_llm
    llm = scan_llm.run()
    gi = os.path.join(REPO, ".gitignore")
    cfg = config()
    L = ["# RECON: %s" % (repo_identity() or os.path.basename(REPO)), "",
         "Generated by `ai-ops recon` on %s. Facts only; re-run to refresh." % time.strftime("%Y-%m-%d"), "",
         "## Toolchain", "",
         "- Languages (tracked files by extension): " + ", ".join("%s %d" % kv for kv in languages(files)),
         "- Package managers / build files: " + (", ".join(sorted({v for k, v in LOCKS.items() if os.path.exists(os.path.join(REPO, k))})) or "none found"),
         "- Default branch: `%s`" % (_sh("git symbolic-ref --short refs/remotes/origin/HEAD").replace("origin/", "") or "?")]
    L += ["- " + c for c in commands(files)]
    ci = sorted(glob.glob(os.path.join(REPO, ".github", "workflows", "*.y*ml")))
    L.append("- CI: " + (", ".join("`%s`" % os.path.relpath(c, REPO) for c in ci) or "none"))
    sd = [d for d in ("scripts", "bin", "tools") if os.path.isdir(os.path.join(REPO, d))]
    L.append("- Scripts convention: " + (", ".join("`%s/` (%d files)" % (d, len(os.listdir(os.path.join(REPO, d)))) for d in sd) or "none, so promoted scripts go to `.ai-ops/scripts/`"))
    L += ["", "## Agent config", ""] + ["- " + x for x in agent_config() or ["none"]]
    L += ["", "## Environment", "",
          "- python3: %s; Claude Code: %s; OS: %s %s" % (platform.python_version(), _sh("claude --version") or "?", platform.system(), platform.release()),
          "", "## Claude Code history", ""] + ["- " + x for x in history()] + ["", SCHEMA, "",
          "## LLM calls in application code", "",
          "- %d call sites (%s); details in `AI_CALLS.md`." % (llm["count"], ", ".join(sorted(llm["providers"])) or "none")]
    L += ["", "## .gitignore", "", "- %d lines; ai-ops entries present: %s" % (
        sum(1 for _ in open(gi)) if os.path.exists(gi) else 0,
        "yes" if os.path.exists(gi) and ".ai-ops/data/" in open(gi).read() else "no")]
    L += ["", "## Plan / deviations from AI_OPS_SETUP", "",
          "- Attribution: sessions are attributed by path, not by project folder, because most work here runs from other folders",
          "  (repo-loop worktrees, the home folder). Any checkout whose `origin` is `%s` counts." % (repo_identity() or "?"),
          "- Ingest re-parses a transcript whole when its size/mtime changes, instead of tracking byte offsets; the output",
          "  per session is rewritten, so it stays idempotent.",
          "- Event `ts` is epoch seconds (float), not an ISO string, so ingested and live events sort together.",
          "- Mode `%s`, autonomy `%s` (no checkpoint stops; nothing is promoted without `ai-ops promote`)." % (cfg.get("mode"), cfg.get("autonomy"))]
    p = os.path.join(ROOT, "RECON.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return p
