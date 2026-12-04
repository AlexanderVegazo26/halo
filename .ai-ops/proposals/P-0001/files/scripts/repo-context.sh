#!/usr/bin/env bash
# repo-context: one read-only snapshot of where this checkout stands: branch (or detached HEAD),
# upstream with ahead/behind when there is one, working-tree changes, recent commits.
# Replaces the orientation one-liner agents type at the start of a task:
#   git status --short | head -50; git log --oneline -5; git rev-parse --abbrev-ref @{upstream} 2>&1
# generated-from: P-0001 (ai-ops, D2: 7-13 variants of that one-liner)   last-verified: 2026-12-03
# Guards: "fatal: HEAD does not point to a branch" — loop worktrees are detached, so the one-liner's
# `@{upstream}` exited 128 in ~45% of runs; this script reports "detached" and exits 0.
# Exit codes: 0 ok | 1 unused (read-only, nothing to check) | 2 usage error | 3 not inside a git work tree
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: repo-context.sh [--lines N] [--log N] [--json] [--dry-run]
Read-only snapshot of this checkout: branch or detached HEAD, upstream ahead/behind,
changed files (first N, default 50), last N commits (default 5).
  --lines N   changed files to list (default 50)
  --log N     commits to list (default 5)
  --json      one-line JSON for agents
  --dry-run   print the git commands it would run
Exit codes: 0 ok, 2 usage error, 3 not inside a git work tree
USAGE
}

LINES=50; LOG=5; JSON=0; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0;;
    --lines) shift; LINES="${1:-}";;
    --log) shift; LOG="${1:-}";;
    --json) JSON=1;;
    --dry-run) DRY=1;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2;;
  esac
  shift
done
case "$LINES$LOG" in ''|*[!0-9]*) echo "--lines and --log take a number" >&2; exit 2;; esac

if [ "$DRY" = 1 ]; then
  printf '%s\n' "git symbolic-ref --quiet --short HEAD" "git rev-parse --short HEAD" \
    "git rev-parse --abbrev-ref --symbolic-full-name @{upstream}  (only on a branch)" \
    "git rev-list --left-right --count @{upstream}...HEAD  (only with an upstream)" \
    "git status --porcelain" "git log --oneline -$LOG"
  exit 0
fi

git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "repo-context: not inside a git work tree (cd into the repo first)" >&2; exit 3; }

branch="$(git symbolic-ref --quiet --short HEAD 2>/dev/null || true)"
head="$(git rev-parse --short HEAD 2>/dev/null || echo none)"
upstream=""; ahead=""; behind=""
if [ -n "$branch" ]; then
  upstream="$(git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}' 2>/dev/null || true)"
fi
if [ -n "$upstream" ]; then
  counts="$(git rev-list --left-right --count "$upstream...HEAD" 2>/dev/null || echo "")"
  behind="${counts%%[[:space:]]*}"; ahead="${counts##*[[:space:]]}"
fi
changes="$(git status --porcelain 2>/dev/null || true)"
n_changes=0; [ -n "$changes" ] && n_changes="$(printf '%s\n' "$changes" | wc -l | tr -d ' ')"
recent="$(git log --oneline -n "$LOG" 2>/dev/null || true)"

if [ "$JSON" = 1 ]; then
  BRANCH="$branch" HEADSHA="$head" UPSTREAM="$upstream" AHEAD="$ahead" BEHIND="$behind" CHANGES="$changes" \
  LINES="$LINES" RECENT="$recent" python3 -c '
import json, os
e = os.environ
ch = [l for l in e["CHANGES"].splitlines() if l]
print(json.dumps({"branch": e["BRANCH"] or None, "detached": not e["BRANCH"], "head": e["HEADSHA"],
  "upstream": e["UPSTREAM"] or None, "ahead": int(e["AHEAD"]) if e["AHEAD"] else None,
  "behind": int(e["BEHIND"]) if e["BEHIND"] else None, "changed": len(ch), "changes": ch[: int(e["LINES"])],
  "recent": [l for l in e["RECENT"].splitlines() if l]}))'
  exit 0
fi

if [ -n "$branch" ]; then
  if [ -n "$upstream" ]; then echo "branch: $branch @ $head (upstream $upstream: ahead $ahead, behind $behind)"
  else echo "branch: $branch @ $head (no upstream)"; fi
else
  echo "detached HEAD at $head (no branch, no upstream)"
fi
echo "changes: $n_changes"
if [ "$n_changes" -gt 0 ]; then
  printf '%s\n' "$changes" | sed -n "1,${LINES}p"
  [ "$n_changes" -gt "$LINES" ] && echo "… $((n_changes - LINES)) more"
fi
echo "recent:"
printf '%s\n' "$recent"
