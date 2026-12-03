# Proposal KE-gotchas: gotchas skill `repo-gotchas`

Consolidates 7 repeated errors (seen in >= 2 sessions) into one skill instead of one per error.

## Evidence

- KE-001: `no such file or directory`, 22× in 21 sessions, recovery 45%, example command `set -u; f=tests/unit/vulkan/test_vk_rows.cpp; for n in 138 152 182 267; do sed -n "${n}p" $f | grep `
- KE-003: `fatal: head does not point to a branch`, 8× in 8 sessions, recovery 100%, example command `git status --short | head -30; git log --oneline -3; git rev-parse --abbrev-ref @{upstream} 2>&1; gi`
- KE-002: `for: exit code 1: === q4_k`, 3× in 3 sessions, recovery 33%, example command `cd ~/Documents/repos/personal/.repo-loop/wt/halo/backends/vulkan/shaders/matmul; for f in q4_k q5_k `
- KE-004: `error: unexpected argument <str> found`, 3× in 3 sessions, recovery 33%, example command `C=~/.cache/halo-loop; until [ -f $C/s72-vdone.rc ]; do sleep 5; done; for x in gpu ta cpuref tidy; d`
- KE-005: `cannot resolve, such as a shell variable that, if unset or empty, turns this into <str> or`, 3× in 3 sessions, recovery 33%, example command `mkdir -p /tmp/halo-ci-art && cd /tmp/halo-ci-art && rm -rf ./* ; id=$(gh run list -R AlexanderVegazo`
- KE-006: `command not found`, 2× in 2 sessions, recovery 50%, example command `G=$(command -v glslc); echo $G; S=backends/vulkan/shaders; for f in matmul/matvec_q6_k_rp matmul/mat`
- KE-007: `git: exit code 1: <id>`, 2× in 2 sessions, recovery 100%, example command `git fetch -q origin && git rev-parse --short origin/main && T="$HOME/AI/research/halo-toolchain/usr"`

Rows marked AUTHOR need a cause/fix written from the evidence; per the prevention ladder (4.3),
prefer fixing the root cause in the repo when one row has a clear one.

## On approval

- creates `.claude/skills/repo-gotchas/SKILL.md`
- marks these errors `documented` in `known_errors.json`

