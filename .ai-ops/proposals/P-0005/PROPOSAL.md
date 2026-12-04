# Proposal P-0005: script `scripts/git-push-origin.sh`

**Side effects detected: this is never auto-promoted.**

Recommended action: **script**.

## Evidence

- Pattern: `P-0005` (hot)
- Steps: `bash:git push -q origin HEAD:main && git fetch -q origin && git rev-parse --short <PATH>`
- Occurrences: 20 in 20 sessions; success rate 100%
- Class: **D1**; risk: **high**; est. tokens saved/30d: 10071 (estimate; median 1119 tokens per occurrence)
- Sessions: `0cf0ab34`, `0dd275b4`, `26bf2847`, `36257bba`, `395c5ed7`, `3a820786`, `425b7aea`, `57bbc840`, `6f28f5bf`, `8d86b8d8`
- Varying slots: {}

### Example trajectories (redacted)

Session `0cf0ab34`:
    cd ~/Documents/repos/personal/.repo-loop/wt/halo; git push -q origin HEAD:main && git fetch -q origin && git rev-parse --short origin/main

Session `0dd275b4`:
    cd ~/Documents/repos/personal/.repo-loop/wt/halo; git push -q origin HEAD:main && git fetch -q origin && git rev-parse --short origin/main

Session `26bf2847`:
    git push -q origin HEAD:main && git fetch -q origin && git rev-parse --short origin/main

## On approval (`ai-ops promote P-0005`)

- creates `.ai-ops/tests/scripts/test_git_push_origin.sh`
- creates `scripts/git-push-origin.sh`
- registers it in `.ai-ops/registry/scripts.json`, rebuilds `index.json`, regenerates the CLAUDE.md block

