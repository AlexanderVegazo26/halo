#!/usr/bin/env bash
# Install (or update) ai-ops into another git repo. Safe to rerun.
# Usage: .ai-ops/install.sh <target-repo> [--no-agents-md]
#   --no-agents-md   don't mirror the managed block into AGENTS.md (use when AGENTS.md is generated)
# Copies code only: data/, registry contents, proposals, reports and backups stay behind.
# Keeps the target's config.json values and adds keys it lacks. Then merges hooks into
# .claude/settings.json and the gitignored .commandcode/settings.json (backups in .ai-ops/backups/),
# puts the harvest/report skills in every agent's skill folder (.claude, .agents, .commandcode,
# .kimi-code), writes the AGENTS.md/CLAUDE.md block, runs doctor.
# Exit codes: 0 ok, 2 usage error, 3 precondition missing.
set -euo pipefail

usage() { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; }
[ $# -ge 1 ] || { usage >&2; exit 2; }
case "$1" in -h|--help) usage; exit 0;; esac
MIRROR=1
[ "${2:-}" = "--no-agents-md" ] && MIRROR=0

command -v python3 >/dev/null || { echo "python3 is required (stdlib only)" >&2; exit 3; }
SRC="$(cd "$(dirname "$0")" && pwd)"
T="$(git -C "$1" rev-parse --show-toplevel 2>/dev/null)" || { echo "not a git repo: $1" >&2; exit 3; }
D="$T/.ai-ops"
if [ "$(cd "$SRC/.." && pwd)" = "$T" ]; then echo "source and target are the same repo" >&2; exit 2; fi

mkdir -p "$D"/{bin,lib,hooks,analysis,tests/fixtures,registry,proposals,reports} "$D"/skills/{harvest,ai-ops-report}
cp "$SRC"/bin/ai-ops "$D/bin/"
cp "$SRC"/lib/*.py "$D/lib/"
cp "$SRC"/hooks/*.py "$D/hooks/"
cp "$SRC"/analysis/*.py "$D/analysis/"
cp "$SRC"/tests/*.py "$D/tests/"
cp "$SRC"/tests/fixtures/*.json "$D/tests/fixtures/"
cp "$SRC"/README.md "$SRC"/install.sh "$D/"
for s in harvest ai-ops-report; do cp "$SRC"/skills/$s/SKILL.md "$SRC"/skills/$s/SKILL.claude.md "$D/skills/$s/"; done
chmod +x "$D/bin/ai-ops" "$D"/hooks/*.py "$D/install.sh"
touch "$D/proposals/.gitkeep" "$D/reports/.gitkeep" "$D/registry/.gitkeep"

python3 - "$SRC/config.json" "$D/config.json" "$MIRROR" <<'PY'
import json, os, sys
src, dst, mirror = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
base = json.load(open(src))
for k in ("repo_identity", "path_aliases", "known_bad"):
    base[k] = None if k == "repo_identity" else []
cur = json.load(open(dst)) if os.path.exists(dst) else {}
out = dict(base)
out.update(cur)                      # target's own values win
if "mirror_agents_md" not in cur:
    out["mirror_agents_md"] = mirror
with open(dst, "w") as f:
    json.dump(out, f, indent=2)
    f.write("\n")
PY

GI="$T/.gitignore"
touch "$GI"
for line in ".ai-ops/data/" ".ai-ops/backups/" ".ai-ops/**/__pycache__/"; do
  grep -qxF "$line" "$GI" || { [ -s "$GI" ] && [ "$(tail -c1 "$GI")" != "" ] && echo >> "$GI"; echo "$line" >> "$GI"; }
done

python3 "$D/bin/ai-ops" install-hooks
python3 "$D/bin/ai-ops" install-skills
python3 "$D/bin/ai-ops" sync-claude-md
python3 "$D/bin/ai-ops" doctor || true
echo "installed ai-ops into $T. Next: python3 .ai-ops/bin/ai-ops ingest --backfill && python3 .ai-ops/bin/ai-ops analyze"
