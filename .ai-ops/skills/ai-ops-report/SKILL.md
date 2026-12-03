---
name: ai-ops-report
description: Weekly ai-ops review of agent activity in this repo, with the top recommended actions (scripts, skills, error fixes). Use only when the user asks for the ai-ops report.
metadata:
  generated_by: ai-ops
  version: 1
  last_verified: 2026-12-03
---
# ai-ops report

Only when the user asks for it. From the repo root, run these and read their output:

1. `python3 .ai-ops/bin/ai-ops ingest --quiet` (reads every agent's recent history)
2. `python3 .ai-ops/bin/ai-ops analyze | tail -3`
3. `python3 .ai-ops/bin/ai-ops report --since 7d | head -150`
4. `python3 .ai-ops/bin/ai-ops proposals | head -20`

Summarize for the user in at most 15 lines:
1. One line of totals (sessions per agent, failures, estimated tokens where known).
2. The top 5 recommended actions, most valuable first. For each: proposal or pattern id, what to do
   (`ai-ops promote <id>`, author the draft, `ai-ops reject <id> --reason ...`, or fix a root cause),
   and why in a few words (est. tokens saved, repeated error count).
3. Anything recurring after a fix, stale, or over budget in "ai-ops overhead".
Use only numbers from the report. Do not promote or reject anything yourself.
