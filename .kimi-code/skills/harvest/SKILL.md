---
name: harvest
description: Save what this session learned (a repeatable procedure, an error and its fix, a repo convention) as ai-ops proposals. Use only when the user asks to harvest, after a hard or repetitive task.
metadata:
  generated_by: ai-ops
  version: 1
  last_verified: 2026-12-03
---
# Harvest this session

Only when the user asks for it. Works in any agent; paths are relative to the repo root.

## 1. Get the digest (computed, not recalled)
Run: `python3 .ai-ops/bin/ai-ops session-digest --latest --harness <your agent>`
(`<your agent>` is one of claude, commandcode, codex, pi, kimi, opencode, hermes; leave out
`--harness` if unsure). It reads your session history, so recent steps are included.

## 2. What to capture
From the digest and the conversation, decide what is worth keeping. Most sessions yield 0–2 items.
1. **Script** if a procedure ran with the same steps (D0), the same steps with a few varying values (D1),
   or a few variants chosen by a visible condition (D2). Follow the script standard in
   `.ai-ops/README.md#script-standard`: `--help`, `--dry-run`, `--json`, exit codes 0/1/2/3,
   preconditions first, compact output, a smoke test.
2. **Skill** for judgment work: a checklist, conventions, gotchas. Extend an existing skill
   (bump `metadata.version`) instead of adding one. Drafts target `.claude/skills/<name>/SKILL.md`;
   `ai-ops promote` copies them to every agent's skill folder.
3. **Known error**: for each failure the digest shows was recovered, run
   `python3 .ai-ops/bin/ai-ops errors find "<error text>"`. If it matches, add `cause`, `fix_steps`,
   `prevention` to that entry in `.ai-ops/registry/known_errors.json` and set `status: documented`.
   If not, add a new entry (next `KE-###`). Prefer fixing the root cause in the repo when it is clear.

## Rules
- Write new scripts/skills as proposals: `.ai-ops/proposals/<id>/` with `PROPOSAL.md` (evidence: the
  digest lines that show it), `manifest.json`, and the draft under `files/<target path>`. Look at an
  existing proposal for the format. Do not promote; the user runs `ai-ops promote <id>`.
- Anything with side effects (deploy, push, delete, migrate, DB writes, messages, payments) gets
  `risk: high`.
- Show a diff for any change to an already promoted skill or script.
- Ask at most one question, and only if the procedure's intent is ambiguous.
- Finish with a 5-line summary: what was captured, where, and what still needs the user.
