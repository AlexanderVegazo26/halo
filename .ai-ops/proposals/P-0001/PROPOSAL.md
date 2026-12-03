# Proposal P-0001: script `scripts/repo-context.sh`

Recommended action: **script** (authored from the evidence; ready to promote).

Agents (mostly the repo-loop ticks) type a variant of the same read-only orientation one-liner at the
start of a task: `git status --short | head -N; git log --oneline -5; git rev-parse --abbrev-ref @{upstream}`.
20 runs across this pattern and the folded P-0010. In detached-HEAD worktrees `@{upstream}` fails
(`fatal: HEAD does not point to a branch`, KE-003), so the call exits 128 and the agent
re-reads an error. `repo-context.sh` prints the same facts in one call, says "detached" instead of failing,
and has `--json` for agents.

Root cause outside this repo: the loop's orientation instructions. Fixing them there (ladder step 1) removes
the failure for every repo; this script is step 2 (guard in a script).

## Evidence


- Pattern: `P-0001` (hot)
- Steps: `bash:git status --short && head <N> && git log --oneline <N> && git rev-parse --abbrev-ref @{upstrea`
- Occurrences: 14 in 14 sessions; success rate 43%
- Class: **D2**; risk: **low**; est. tokens saved/30d: 191072 (estimate; median 30329 tokens per occurrence)
- Sessions: `395c5ed7`, `41da4d98`, `425b7aea`, `4eb3b5d8`, `55a1c7f6`, `5a6cb051`, `6703648e`, `6f28f5bf`, `88716a2b`, `b48a5d89`
- Varying slots: {"0.0": ["-30", "-50"], "0.1": ["-5", "-3"]}
- Repeated errors inside this procedure: 4d64839c19ba

### Example trajectories (redacted)

Session `395c5ed7`:
    git status --short | head -50; git log --oneline -5; git rev-parse --abbrev-ref @{upstream} 2>&1

Session `41da4d98`:
    git status --short | head -30; git log --oneline -5; git rev-parse --abbrev-ref @{upstream} 2>&1

Session `55a1c7f6`:
    git status --short | head -30; git log --oneline -3; git rev-parse --abbrev-ref @{upstream} 2>&1


Folded into this proposal (same snippet, other variants): P-0010.

## On approval (`ai-ops promote P-0001`)

- creates `scripts/repo-context.sh` and `.ai-ops/tests/scripts/test_repo_context.sh` (runs first; promotion aborts if it fails)
- registers it in `.ai-ops/registry/scripts.json`; `pre_tool.py` then points agents at it when they start typing the one-liner
- regenerates the CLAUDE.md block with one pointer line
