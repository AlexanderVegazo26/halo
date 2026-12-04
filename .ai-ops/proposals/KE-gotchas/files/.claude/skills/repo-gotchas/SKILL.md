---
name: repo-gotchas
description: Known errors in this repo and their fixes. Use when a command fails with an error seen before.
metadata:
  generated_by: ai-ops
  pattern_ids: []
  known_errors: [KE-001, KE-003, KE-002, KE-004, KE-005, KE-006, KE-007]
  version: 1
  last_verified: 2026-12-03
---
# Repo gotchas

## Use when
A command fails in this repo with one of these errors.

## Known errors

| Symptom (error signature) | Cause | Fix (recovery seen in history) |
|---|---|---|
| KE-001 `no such file or directory` (22×) | AUTHOR | `git checkout <PATH.cpp> && cat > <PATH.py> <<<HERE` |
| KE-003 `fatal: head does not point to a branch` (8×) | AUTHOR | `git diff HEAD` |
| KE-002 `for: exit code 1: === q4_k` (3×) | AUTHOR | `python3 - <<<HEREDOC> && grep -rln <STR> tests && ` → `test-agent > <PATH> 2>&1 && echo <STR> >> <PATH> &` → `code-review` |
| KE-004 `error: unexpected argument <str> found` (3×) | AUTHOR | `ls <PATH.h> && rm -rf build && (cmake -S . -B buil` → `T=<V> rm -rf build && (cmake -S . -B build -G Ninj` |
| KE-005 `cannot resolve, such as a shell variable that, if unset or empty, turn` (3×) | AUTHOR | `d=<V> id=<V> -d <PATH> && echo $d && run list -R <` |
| KE-006 `command not found` (2×) | AUTHOR | `G=<V> S=<V> T=<V> for f in <PATH>… && do $G --targ` |
| KE-007 `git: exit code 1: <id>` (2×) | AUTHOR | `git diff` |

## Verify
- Re-run the failing command; `.ai-ops/bin/ai-ops errors find "<message>"` for details.
