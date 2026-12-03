# Proposal P-0003: script `scripts/git-diff-head.sh`

Recommended action: **compact-wrapper**.

## Evidence

- Pattern: `P-0003` (hot)
- Steps: `bash:git diff HEAD`
- Occurrences: 8 in 8 sessions; success rate 100%
- Class: **D0**; risk: **low**; est. tokens saved/30d: 18428 (estimate; median 5119 tokens per occurrence)
- Sessions: `209c157b`, `4eb3b5d8`, `88716a2b`, `b283dc6e`, `b48a5d89`, `cf956a68`, `e8274fa9`, `f0f8f718`
- Varying slots: {}

### Example trajectories (redacted)

Session `209c157b`:
    git diff HEAD

Session `4eb3b5d8`:
    git diff HEAD

Session `88716a2b`:
    git diff HEAD

## On approval (`ai-ops promote P-0003`)

- creates `.ai-ops/tests/scripts/test_git_diff_head.sh`
- creates `scripts/git-diff-head.sh`
- registers it in `.ai-ops/registry/scripts.json`, rebuilds `index.json`, regenerates the CLAUDE.md block

