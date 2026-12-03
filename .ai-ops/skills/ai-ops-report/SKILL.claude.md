---
name: ai-ops-report
description: Weekly ai-ops review. Mines agent activity in this repo and summarizes the top recommended actions (scripts, skills, error fixes) in 15 lines.
disable-model-invocation: true
allowed-tools: Bash(python3 "${CLAUDE_PROJECT_DIR}/.ai-ops/bin/ai-ops" *)
metadata:
  generated_by: ai-ops
  version: 1
  last_verified: 2026-12-03
---
# ai-ops report

!`python3 "${CLAUDE_PROJECT_DIR}/.ai-ops/bin/ai-ops" ingest --quiet 2>&1 | tail -3 || true`
!`python3 "${CLAUDE_PROJECT_DIR}/.ai-ops/bin/ai-ops" analyze 2>&1 | tail -3 || true`
!`python3 "${CLAUDE_PROJECT_DIR}/.ai-ops/bin/ai-ops" report --since 7d 2>&1 | head -150 || true`
!`python3 "${CLAUDE_PROJECT_DIR}/.ai-ops/bin/ai-ops" proposals 2>&1 | head -20 || true`

Summarize the report above for the user in at most 15 lines:
1. One line of totals (sessions, failures, estimated tokens).
2. The top 5 recommended actions, most valuable first. For each: proposal or pattern id, what to do
   (`ai-ops promote <id>`, author the draft, `ai-ops reject <id> --reason ...`, or fix a root cause),
   and why in a few words (est. tokens saved, repeated error count).
3. Anything recurring after a fix, stale, or over budget in "ai-ops overhead".
Use only numbers from the report. Do not promote or reject anything yourself.
