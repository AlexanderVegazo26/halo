# ai-ops: activity ledger, determinism harvester, skill capture

A local-first layer that records what AI agents do in this repo, finds work they repeat
deterministically (and the errors they repeat), turns that into tested scripts and skills, and
points the agent at them before it spends tokens re-deriving them.

Works with **Claude Code** (2.1.335), **Command Code**, **Codex**, **Pi**, **Kimi**, **OpenCode** and
**Hermes**: see "Agents" below. Python 3 standard library only (no installs), no network, no
model calls inside ai-ops. The model is used only to author drafts in `proposals/`.

## How it works

| Layer | Where | What |
|---|---|---|
| Observe | `hooks/log_event.py` (async) | one redacted event per tool call/prompt → `data/events/<day>/<session>.jsonl` |
| Backfill | `ai-ops ingest` | reads every agent's session history (table below); keeps events whose path is in any checkout of this repo's `origin`; token usage from Claude Code transcripts |
| Detect | `ai-ops analyze` | n-gram mining of tasks, hot commands, output bloat, repeated reads, conventions, errors + recoveries → `registry/` and `reports/` |
| Codify | `ai-ops analyze` → `proposals/<id>/` | evidence + draft script/skill; `ai-ops promote <id>` moves it into place |
| Close the loop | `hooks/on_failure.py`, `on_prompt.py`, `pre_tool.py`, `stop_nudge.py` (sync) | inject a short hint from `registry/index.json`: known fix, relevant script/skill, `/harvest` nudge |

Sync hooks read one precomputed JSON file, run no subprocess and no network, fail open
(any internal error → one line in `data/hook-errors.log`, exit 0) and are timed into
`data/hook-timings.jsonl`. Measured p95 at install: 40–52 ms (budget 150 ms, `config.json`
`max_hook_ms`), including interpreter start. Hints are once per session and capped at
`max_injected_chars_per_session` (4000) per session.

## Commands

`.ai-ops/bin/ai-ops <cmd> [--json]` (also `python3 .ai-ops/bin/ai-ops`):
`status · ingest [--backfill|--session ID] · analyze · report [--since 7d] · proposals ·
promote <id> · reject <id> --reason · errors list · errors find "<msg>" · session-digest --session ID ·
sync-claude-md · gc · doctor · mode <observe|suggest|enforce> · exec [--compact] -- CMD ·
recon · scan-llm · install-hooks [--dry-run] · uninstall [--purge]`.
Exit codes: 0 ok, 1 check failed/refused, 2 usage error, 3 precondition missing.

Skills: `/harvest` (save what a session learned, user-invoked only) and `/ai-ops-report` (weekly review).

## Modes, disabling, uninstalling

- `ai-ops mode observe` logs only; `suggest` (default) adds hints; `enforce` also denies
  known-bad commands and manual re-runs of a scripted procedure, with the fix as the reason.
- Kill switch: `AI_OPS_DISABLE=1` makes every hook exit 0 at once.
- `ai-ops uninstall` removes the hooks from `.claude/settings.json` and the managed CLAUDE.md block
  (backups in `.ai-ops/backups/`); `--purge` also removes promoted scripts/skills. Then delete `.ai-ops/`.

## Operating loop

- **Every session (automatic):** events logged; the transcript is ingested after the session ends
  (`SessionEnd` spawns a detached `ingest --session`; `SessionStart` catches up hourly).
- **After a painful task:** `/harvest`.
- **Weekly:** `/ai-ops-report` → review `ai-ops proposals` → `promote` / `reject`.
- **Monthly:** retire or merge stale scripts/skills (report "Adoption"), check `ai-ops doctor`,
  review `recurring` errors.
- **KPIs in every report:** % of eligible calls served by promoted scripts · est. tokens saved (30d) ·
  repeated-error recurrence · tokens per intent · ai-ops's own overhead.

## Proposals and promotion

Nothing lands outside `proposals/` without `ai-ops promote`. Promotion refuses drafts that still
contain `AUTHOR:` markers (parts the data could not show), refuses `risk: high` (deploy, push,
delete, migrate, DB writes, messages, payments) unless `--allow-risky`, and runs the proposal's
tests first. Rejections are remembered and only re-proposed when the pattern's frequency doubles.

Determinism classes: **D0** identical steps · **D1** same steps, ≤ 3 varying slots · **D2** ≤ 3
variants · **J** judgment (edits content, inline programs) → skill guidance, never a script.
`priority = est_tokens_saved_30d × success_rate × (1.0 for D0–D2, 0.3 for J) + repeated_error_bonus`.

### Script standard

Verb-noun name, in the repo's `scripts/` (or `bin/`, `tools/`, else `.ai-ops/scripts/`). Header with
purpose, `generated-from: P-####`, last verified date. `--help`, `--dry-run`, `--json`, a flag per
varying slot. `set -euo pipefail`, idempotent, no prompts. Exit 0 ok / 1 check failed / 2 usage /
3 precondition missing. Known errors become up-front precondition checks with a one-line fix.
Compact output: ≤ 30 lines on success; on failure the failing items, ≤ 20 lines of context, and the
log path. Tests: smoke, one per guarded error, golden output for wrappers.

### Known-error prevention ladder

1. fix the root cause in the repo · 2. guard in the script · 3. `pre_tool.py` guard (`config.json`
`known_bad`: `{"id","regex","fix"}`) · 4. gotchas row in a skill · 5. one CLAUDE.md line, only if it
applies to nearly every session.

## Data, privacy, tokens

- `data/` and `backups/` are gitignored. `registry/`, `proposals/`, `reports/` are committed so the
  team shares what was learned.
- Secrets are redacted before anything touches disk (`lib/redact.py`; extend with
  `config.json` `redaction_extra`). No file contents or full outputs are stored: path, byte length,
  sha256 and a redacted 200-char head/tail. Files like `.env*`, `*.pem`, `*.key`, `id_*`, `secrets.*`,
  `credentials*` get no preview. Prompts: hash, length, signature and 200 redacted chars
  (`store_prompt_text: false`).
- Token figures are **estimates**: each assistant message's `usage` from the transcript is split
  across the tool calls it made; `tool_output_tokens_est = output_bytes / 4`. Org-level truth can come
  from Claude Code's OpenTelemetry export (`CLAUDE_CODE_ENABLE_TELEMETRY=1`; metrics
  `claude_code.token.usage`, `claude_code.cost.usage`); ai-ops does not depend on it.
- Retention: `ai-ops gc` keeps `retention_days` (30) and `max_data_mb` (200).

## Agents

| Agent | Live logging | History read by `ingest` | Instructions | Skills |
|---|---|---|---|---|
| Claude Code | hooks in `.claude/settings.json` (all events, hints) | `~/.claude/projects` | `CLAUDE.md` (or `AGENTS.md` via `@AGENTS.md`) | `.claude/skills/` |
| Command Code | `PostToolUse` + `SessionStart` hooks in `.commandcode/settings.json` (gitignored: it also holds your permission grants; Command Code asks you to trust them once) | `~/.commandcode/projects` | `AGENTS.md` | `.commandcode/skills/` |
| Codex | none; use `ai-ops exec` | `$CODEX_HOME/sessions` (`~/.codex/sessions`) | `AGENTS.md` | `.agents/skills/` |
| Pi | none; use `ai-ops exec` | `~/.pi/agent/sessions` | `AGENTS.md` | `.agents/skills/` |
| Kimi | none; use `ai-ops exec` | `~/.kimi-code/sessions` | `AGENTS.md` | `.kimi-code/skills/` |
| OpenCode | none; use `ai-ops exec` | `~/.local/share/opencode/opencode.db` (read-only) | `AGENTS.md` | `.agents/skills/`, `.claude/skills/` |
| Hermes | none | `$HERMES_HOME/state.db` (read-only) | its own config | — |

- Every agent's tool names are mapped to one vocabulary (`shell_command`, `bash`, `exec_command`,
  `terminal` → `Bash`; `read_file`/`edit_file`/`patch`/`apply_patch` → `Read`/`Edit`/`Write`), so a
  habit shared by several agents is one pattern. Events carry `harness` (and `harness_tool` when renamed).
- Hermes opens every chat in its configured folder, so for Hermes only a file path, an explicit
  `workdir` or a `cd` into this repo counts; the folder it started in does not.
- History is read hourly (detached) when Claude Code or Command Code starts a session, and by the
  `harvest`/`ai-ops-report` skills, so agents without hooks are picked up too.
- Token figures come from Claude Code transcripts only; the others' history is counted in calls.
- `config.json`: `harnesses` (list, default all), `harness_dirs` (`{"pi": "/other/path"}`),
  `live_hook_agents` (default `["claude", "commandcode"]`), `skill_dirs`.
- `ai-ops exec [--compact] -- <cmd>` logs a command from any agent (`source: "wrapper"`; `--compact`
  saves the full log and prints status, failing lines with context, and the log path).
- `ai-ops promote` copies a skill into every folder in `skill_dirs`; `ai-ops install-skills` refreshes
  the `harvest` and `ai-ops-report` copies (Claude Code gets `skills/*/SKILL.claude.md`, which
  injects the digest; the others get the portable `SKILL.md`, which tells the agent what to run).

## Install elsewhere

`.ai-ops/install.sh <target-repo>` copies the layer (no data, registry contents, proposals or
reports), merges the Claude Code and Command Code hooks, adds the `.gitignore` lines, puts the
skills in every agent's folder, writes the AGENTS.md/CLAUDE.md block and runs `ai-ops doctor`. Then `ai-ops ingest --backfill && ai-ops analyze` in the target.

## Doc assumptions (verified 2026-12-03 against code.claude.com/docs hooks + skills)

- Events used: `SessionStart, UserPromptSubmit, PreToolUse, PostToolUse, PostToolUseFailure,
  SubagentStart, SubagentStop, PreCompact, PostCompact, Stop, SessionEnd`. Inputs are read with
  `.get()`; unknown fields are ignored.
- Failed Bash calls arrive as `PostToolUseFailure` with `error` = `"Exit code N\n<output>"`; a
  `PostToolUse` whose `tool_response` has `interrupted`/`is_error` is also logged as a failure.
- `additionalContext` is accepted on `UserPromptSubmit`, `PreToolUse`, `PostToolUseFailure`;
  `Stop` returns only `systemMessage` (no `decision`, so it can never loop).
- `$CLAUDE_PROJECT_DIR` is the main checkout even inside a worktree, so hooks run from it.
- Skill frontmatter: `disable-model-invocation`, `user-invocable`, `allowed-tools`, `metadata`;
  `!`cmd`` injection with `${CLAUDE_PROJECT_DIR}` and `${CLAUDE_SESSION_ID}`.
- Transcript schema: see `RECON.md`.

## Tests

`python3 -m unittest discover -s .ai-ops/tests -p 'test_*.py'` (normalization, redaction property
test, error signatures, miner with a known answer, classes, every hook with every fixture,
malformed input, modes, latency). `AI_OPS_TIMING=0` skips the latency runs.
