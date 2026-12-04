#!/usr/bin/env bash
# git-push-origin: git push -q origin HEAD:main && git fetch -q origin && git r
# generated-from: P-0005   last-verified: 2026-12-03   class: D1
# Exit codes: 0 ok | 1 check failed | 2 usage error | 3 precondition missing / draft not authored
set -euo pipefail

usage() { cat <<'USAGE'
Usage: git-push-origin [--dry-run] [--json]
Runs the recorded procedure P-0005 and prints a compact result.
  --dry-run   print the commands, run nothing
  --json      one-line JSON summary for agents
Exit codes: 0 ok, 1 check failed, 2 usage error, 3 precondition missing
USAGE
}

DRY=0; JSON=0
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0;;
    --dry-run) DRY=1;;
    --json) JSON=1;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2;;
  esac; shift
done

cd "$(git rev-parse --show-toplevel)"
LOG_DIR=".ai-ops/data/logs"; mkdir -p "$LOG_DIR"; LOG="$LOG_DIR/git-push-origin-$(date +%Y%m%dT%H%M%S).log"


STEPS=(
  'cd ~/Documents/repos/personal/.repo-loop/wt/halo; git push -q origin HEAD:main && git fetch -q origin && git rev-parse --short origin/main'
)

if [ "$DRY" = 1 ]; then printf "%s\n" "${STEPS[@]}"; exit 0; fi
i=0; for s in "${STEPS[@]}"; do
  i=$((i+1))
  if ! bash -c "$s" >>"$LOG" 2>&1; then
    if [ "$JSON" = 1 ]; then printf '{"ok":false,"failed_step":%d,"log":"%s"}\n' "$i" "$LOG";
    else echo "FAILED step $i: $s"; tail -n 20 "$LOG"; echo "full log: $LOG"; fi
    exit 1
  fi
done
if [ "$JSON" = 1 ]; then printf '{"ok":true,"steps":%d,"log":"%s"}\n' "$i" "$LOG"; else echo "ok: $i steps (log: $LOG)"; fi
