"""Proposals (Phase 4): evidence + draft files in proposals/<id>/, promoted only by a human.

Layout of a proposal:
  proposals/<id>/PROPOSAL.md      evidence, class, savings, risk, files it creates
  proposals/<id>/manifest.json    machine-readable: kind, targets, registry entries, risk
  proposals/<id>/files/<target>   the draft files, at their repo-relative target paths
Drafts are generated from the evidence, not invented; anything the data cannot show is left as an
explicit `AUTHOR:` marker and the draft script refuses to run (exit 3) until it is authored.
"""
import json
import os
import re
import shutil
import time

from common import REPO, PROPOSALS, REGISTRY, config, load_json, write_json
from score import INLINE_CODE

TODAY = time.strftime("%Y-%m-%d")


def _script_dir():
    for d in ("scripts", "bin", "tools"):
        if os.path.isdir(os.path.join(REPO, d)):
            return d
    return ".ai-ops/scripts"


def _slug(s, n=40):
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:n].strip("-") or "procedure"


def _name_for(p):
    words = []
    for st in p["steps"]:
        if st == "explore":
            continue
        body = st.split(":", 1)[-1]
        for w in body.split(" "):
            if w.startswith("<") or w.startswith("-") or "=" in w or "/" in w:
                continue
            if w in ("&&", "|", "||", "2>&1", "cd", "git", "bash", "python3", "node", "pnpm", "npm", "run", "uv"):
                continue
            words.append(w)
            if len(words) >= 2:
                break
        if len(words) >= 3:
            break
    verb = (p.get("intents") or ["run"])[0]
    verb = {"other": "run", "git": "git", "read": "show", "search": "find"}.get(verb, verb)
    return _slug("%s-%s" % (verb, "-".join(dict.fromkeys(words)) or "steps"), 32)


def _bash_quote(s):
    return "'" + s.replace("'", "'\\''") + "'"


def _draft_script(p, name, kes):
    ex = (p.get("examples") or [{}])[0].get("steps") or []
    cmds = [c for c in ex if c]
    authorable = bool(cmds) and not any(("…" in c) or ("<REDACTED" in c) for c in cmds)
    slots = p.get("varying_slots") or {}
    args, subs = [], []
    for i, (k, vals) in enumerate(sorted(slots.items())[:3]):
        a = "ARG%d" % (i + 1)
        args.append((a, vals[0] if vals else ""))
        if vals:
            subs.append((vals[0], "${%s}" % a))
    body = []
    for c in cmds:
        for v, ph in subs:
            if v and len(v) > 2:
                c = c.replace(v, ph)
        body.append(c)
    guards = []
    for e in kes:
        guards.append("# guards %s: %s" % (e["id"], (e.get("error_sig_text") or "")[:100]))
        guards.append("# AUTHOR: precondition check for %s with a one-line fix message (exit 3)" % e["id"])
    L = ["#!/usr/bin/env bash",
         "# %s: %s" % (name, " -> ".join(s.split(":", 1)[-1][:60] for s in p["steps"] if s != "explore")),
         "# generated-from: %s   last-verified: %s   class: %s" % (p["id"], TODAY, p["class"]),
         "# Exit codes: 0 ok | 1 check failed | 2 usage error | 3 precondition missing / draft not authored",
         "set -euo pipefail", "",
         "usage() { cat <<'USAGE'",
         "Usage: %s [--dry-run] [--json]%s" % (name, "".join(" [--%s V]" % a.lower() for a, _ in args)),
         "Runs the recorded procedure %s and prints a compact result." % p["id"],
         "  --dry-run   print the commands, run nothing",
         "  --json      one-line JSON summary for agents"] + \
        ["  --%s V      varying slot (seen: %s)" % (a.lower(), ", ".join(str(v)[:30] for v in (slots[k] if k in slots else [])[:3]))
         for (a, _), k in zip(args, sorted(slots)[:3])] + \
        ["Exit codes: 0 ok, 1 check failed, 2 usage error, 3 precondition missing", "USAGE", "}", "",
         "DRY=0; JSON=0"] + ['%s=%s' % (a, _bash_quote(str(d))) for a, d in args] + [
         "while [ $# -gt 0 ]; do", "  case \"$1\" in",
         "    -h|--help) usage; exit 0;;", "    --dry-run) DRY=1;;", "    --json) JSON=1;;"] + \
        ['    --%s) shift; %s="${1:?--%s needs a value}";;' % (a.lower(), a, a.lower()) for a, _ in args] + \
        ["    *) echo \"unknown argument: $1\" >&2; usage >&2; exit 2;;", "  esac; shift", "done", "",
         'cd "$(git rev-parse --show-toplevel)"',
         'LOG_DIR=".ai-ops/data/logs"; mkdir -p "$LOG_DIR"; LOG="$LOG_DIR/%s-$(date +%%Y%%m%%dT%%H%%M%%S).log"' % name, ""] + guards
    if not authorable:
        L += ["", "# AUTHOR: the recorded commands were truncated or redacted; write the steps from the evidence in PROPOSAL.md.",
              'echo "%s: draft not authored yet (see .ai-ops/proposals/%s/PROPOSAL.md)" >&2; exit 3' % (name, p["id"])]
    else:
        L += ["", "STEPS=("] + ["  %s" % _bash_quote(c) for c in body] + [")", "",
              'if [ "$DRY" = 1 ]; then printf "%s\\n" "${STEPS[@]}"; exit 0; fi',
              "i=0; for s in \"${STEPS[@]}\"; do",
              "  i=$((i+1))",
              '  if ! bash -c "$s" >>"$LOG" 2>&1; then',
              '    if [ "$JSON" = 1 ]; then printf \'{"ok":false,"failed_step":%d,"log":"%s"}\\n\' "$i" "$LOG";',
              '    else echo "FAILED step $i: $s"; tail -n 20 "$LOG"; echo "full log: $LOG"; fi',
              "    exit 1", "  fi", "done",
              'if [ "$JSON" = 1 ]; then printf \'{"ok":true,"steps":%d,"log":"%s"}\\n\' "$i" "$LOG"; else echo "ok: $i steps (log: $LOG)"; fi']
    return "\n".join(L) + "\n", authorable


def _draft_test(name, path):
    return "\n".join([
        "#!/usr/bin/env bash", "# smoke test for %s (generated by ai-ops)" % name, "set -uo pipefail",
        'S="$(git rev-parse --show-toplevel)/%s"' % path,
        'bash "$S" --help >/dev/null || { echo "FAIL --help"; exit 1; }',
        'bash "$S" --bogus >/dev/null 2>&1; [ $? -eq 2 ] || { echo "FAIL usage exit code"; exit 1; }',
        'out=$(bash "$S" --dry-run 2>&1); rc=$?; [ $rc -eq 0 ] || [ $rc -eq 3 ] || { echo "FAIL --dry-run rc=$rc"; exit 1; }',
        "# AUTHOR: one test per guarded known error", 'echo "ok"', ""])


def _evidence(p):
    L = ["- Pattern: `%s` (%s)" % (p["id"], p["kind"]),
         "- Steps: " + " → ".join("`%s`" % s[:100] for s in p["steps"]),
         "- Occurrences: %d in %d sessions; success rate %.0f%%" % (p["occurrences"], p["n_sessions"], 100 * p["success_rate"]),
         "- Class: **%s**; risk: **%s**; est. tokens saved/30d: %d (estimate; median %d tokens per occurrence)" % (
             p["class"], p["risk"], p["est_tokens_saved_30d"], p["median_tokens"]),
         "- Sessions: " + ", ".join("`%s`" % s[:8] for s in p["sessions"][:10]),
         "- Varying slots: " + (json.dumps(p.get("varying_slots"), ensure_ascii=False)[:400] or "none")]
    if p.get("repeated_errors"):
        L.append("- Repeated errors inside this procedure: " + ", ".join(p["repeated_errors"]))
    L += ["", "### Example trajectories (redacted)", ""]
    for ex in p.get("examples") or []:
        L.append("Session `%s`:" % ex["session"][:8])
        L += ["    %s" % (c or "")[:240] for c in ex.get("steps") or []]
        L.append("")
    return L


def _write(pid, kind, md, files, manifest):
    d = os.path.join(PROPOSALS, pid)
    if os.path.isdir(d):
        shutil.rmtree(d)
    for target, (content, mode) in files.items():
        fp = os.path.join(d, "files", target)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        with open(fp, "w", encoding="utf-8") as f:
            f.write(content)
        if mode:
            os.chmod(fp, 0o755)
    manifest.update({"id": pid, "kind": kind, "created": TODAY, "targets": sorted(files)})
    write_json(os.path.join(d, "manifest.json"), manifest)
    with open(os.path.join(d, "PROPOSAL.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def _taken(path):
    """A target path already used by the repo or by another pending proposal."""
    if os.path.exists(os.path.join(REPO, path)):
        return True
    for m in list_proposals():
        if path in (m.get("targets") or []):
            return True
    return False


def _script_proposal(p, errors):
    name = _name_for(p)
    sd = _script_dir()
    base, i = name, 2
    while _taken("%s/%s.sh" % (sd, name)):
        name = "%s-%d" % (base, i)
        i += 1
    path = "%s/%s.sh" % (sd, name)
    kes = [e for e in errors if e["error_sig_hash"] in set(p.get("repeated_errors") or [])]
    script, authored = _draft_script(p, name, kes)
    test_path = ".ai-ops/tests/scripts/test_%s.sh" % name.replace("-", "_")
    files = {path: (script, True), test_path: (_draft_test(name, path), True)}
    md = ["# Proposal %s: script `%s`" % (p["id"], path), "", "Recommended action: **%s**%s." % (
        p["action"], "" if authored else " (draft needs authoring: recorded commands were truncated or redacted)"), "",
          "## Evidence", ""] + _evidence(p) + [
          "## On approval (`ai-ops promote %s`)" % p["id"], ""] + ["- creates `%s`" % t for t in sorted(files)] + [
          "- registers it in `.ai-ops/registry/scripts.json`, rebuilds `index.json`, regenerates the CLAUDE.md block", ""]
    if p["risk"] == "high":
        md.insert(2, "**Side effects detected: this is never auto-promoted.**\n")
    reg = {"name": name, "path": path, "purpose": " → ".join(s.split(":", 1)[-1][:40] for s in p["steps"] if s != "explore")[:160],
           "args": ["--%s" % ("arg%d" % (i + 1)) for i in range(min(3, len(p.get("varying_slots") or {})))],
           "intent": (p.get("intents") or ["other"])[0], "replaces_patterns": [p["id"]],
           "guards_errors": [e["id"] for e in kes], "risk": p["risk"], "created": TODAY, "last_verified": TODAY,
           "usage_count": 0, "keywords": [w for w in name.split("-") if len(w) > 2]}
    _write(p["id"], "script", md, files, {"risk": p["risk"], "authored": authored, "script": reg, "tests": [test_path]})


def _skill_md(name, desc, body, pids, kes, user_invocable=True, side_effects=False):
    fm = ["---", "name: %s" % name, "description: %s" % desc[:300]]
    if not user_invocable:
        fm.append("user-invocable: false")
    if side_effects:
        fm.append("disable-model-invocation: true")
    fm += ["metadata:", "  generated_by: ai-ops", "  pattern_ids: [%s]" % ", ".join(pids),
           "  known_errors: [%s]" % ", ".join(kes), "  version: 1", "  last_verified: %s" % TODAY, "---"]
    return "\n".join(fm + body) + "\n"


def _skill_proposal(p):
    name = _slug("how-" + _name_for(p), 40)
    path = ".claude/skills/%s/SKILL.md" % name
    steps = [s.split(":", 1)[-1][:100] for s in p["steps"] if s != "explore"]
    body = ["# %s" % name.replace("-", " ").capitalize(), "", "## Use when",
            "AUTHOR: one line on the task this procedure serves (the data shows only the steps).", "",
            "## Steps seen in %d sessions" % p["n_sessions"], ""] + ["%d. `%s`" % (i + 1, s) for i, s in enumerate(steps)] + [
            "", "## Conventions / invariants", "- AUTHOR: what must always/never happen here", "",
            "## Verify", "- AUTHOR: a deterministic check that the task succeeded"]
    md = ["# Proposal %s: skill `%s`" % (p["id"], name), "",
          "Class J (judgment): the steps depend on content, so this is captured as guidance, not a script.", "",
          "## Evidence", ""] + _evidence(p) + ["## On approval", "", "- creates `%s`" % path, ""]
    _write(p["id"], "skill", md, {path: (_skill_md(name, "AUTHOR: use case + trigger words for %s." % " → ".join(steps)[:120],
                                                  body, [p["id"]], [], side_effects=p["risk"] == "high"), False)},
           {"risk": p["risk"], "authored": False, "skill": {"name": name, "path": path, "kind": "procedure",
                                                             "pattern_ids": [p["id"]], "keywords": steps[:3]}})


def _gotchas_proposal(errors):
    rep = [e for e in errors if e.get("repeated") and e.get("status") in ("new", "recurring")][:12]
    if len(rep) < 2:
        return None
    pid = "KE-gotchas"
    name = "repo-gotchas"
    path = ".claude/skills/%s/SKILL.md" % name
    rows = []
    for e in rep:
        tr = (e.get("fix_trajectories") or [{}])[0].get("steps") or []
        fix = " → ".join("`%s`" % s.split(":", 1)[-1][:50] for s in tr[-3:]) if tr else "AUTHOR"
        rows.append("| %s `%s` (%d×) | %s | %s |" % (e["id"], (e.get("error_sig_text") or "")[:70].replace("|", "/"),
                                                    e["count"], e.get("cause") or "AUTHOR", fix))
    body = ["# Repo gotchas", "", "## Use when", "A command fails in this repo with one of these errors.", "",
            "## Known errors", "", "| Symptom (error signature) | Cause | Fix (recovery seen in history) |", "|---|---|---|"] + rows + [
            "", "## Verify", "- Re-run the failing command; `.ai-ops/bin/ai-ops errors find \"<message>\"` for details."]
    md = ["# Proposal %s: gotchas skill `%s`" % (pid, name), "",
          "Consolidates %d repeated errors (seen in >= 2 sessions) into one skill instead of one per error." % len(rep), "",
          "## Evidence", ""] + ["- %s: `%s`, %d× in %d sessions, recovery %.0f%%, example command `%s`" % (
              e["id"], (e.get("error_sig_text") or "")[:90], e["count"], e["n_sessions"], 100 * (e.get("recovery_rate") or 0),
              (e.get("command_example") or "")[:100]) for e in rep] + [
          "", "Rows marked AUTHOR need a cause/fix written from the evidence; per the prevention ladder (4.3),",
          "prefer fixing the root cause in the repo when one row has a clear one.", "", "## On approval", "", "- creates `%s`" % path,
          "- marks these errors `documented` in `known_errors.json`", ""]
    _write(pid, "skill", md, {path: (_skill_md(name, "Known errors in this repo and their fixes. Use when a command fails with an error seen before.",
                                              body, [], [e["id"] for e in rep]), False)},
           {"risk": "low", "authored": False, "skill": {"name": name, "path": path, "kind": "gotchas",
                                                         "keywords": ["error", "fails", "failed", "gotcha"]},
            "documents_errors": [e["id"] for e in rep]})
    return pid


def _first_line(path):
    try:
        with open(os.path.join(REPO, path), encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                s = line.strip().strip('#"/*-; ').strip()
                if len(s) > 12 and not s.startswith(("!", "import", "from", "use ", "package", "---", "<")):
                    return s[:100]
                if i > 30:
                    break
    except Exception:
        return None
    return None


def _knowledge_proposal(explore):
    files = [(f.split(":", 1)[-1], n) for f, n in explore.get("top_files") or [] if not f.split(":", 1)[-1].startswith(("~", "/"))]
    files = [(f, n) for f, n in files if os.path.exists(os.path.join(REPO, f))][:12]
    if len(files) < 3:
        return None
    pid = "KN-repo-map"
    name = "repo-map"
    path = ".claude/skills/%s/SKILL.md" % name
    rows = ["| `%s` | %d | %s |" % (f, n, _first_line(f) or "") for f, n in files]
    body = ["# Repo map", "", "Files agents re-read in many sessions. Read the row before opening the file.", "",
            "| File | sessions | What it is (its own first line) |", "|---|---|---|"] + rows
    md = ["# Proposal %s: knowledge skill `%s`" % (pid, name), "",
          "These files were read in >= %d sessions each (of %d)." % (files[-1][1], explore.get("sessions", 0)), "",
          "## Evidence", ""] + ["- `%s`: %d sessions" % (f, n) for f, n in files] + ["", "## On approval", "", "- creates `%s` (background knowledge, `user-invocable: false`)" % path, ""]
    _write(pid, "skill", md, {path: (_skill_md(name, "Map of the files agents keep re-reading in this repo and what each holds. Use when exploring where things live.",
                                              body, [], [], user_invocable=False), False)},
           {"risk": "low", "authored": True, "skill": {"name": name, "path": path, "kind": "knowledge", "user_only": False,
                                                        "keywords": ["where", "find", "structure", "layout", "architecture"]}})
    return pid


def generate(res):
    cfg = config()
    limit = cfg.get("proposals_per_run", 5)
    errors = res["errors"]
    made = []
    reg = res["patterns"]
    existing = set(os.listdir(PROPOSALS)) if os.path.isdir(PROPOSALS) else set()
    for p in reg:
        if len(made) >= limit:
            break
        if not p.get("seen_in_window", True):
            continue
        st = p.get("status", "candidate")
        if st == "rejected" and p["occurrences"] < 2 * (p.get("rejected_at_occurrences") or 1e9):
            continue
        if st in ("promoted", "retired") or (st == "proposed" and p["id"] in existing):
            continue
        if p.get("action") == "observe":
            continue
        acts = [s for s in p["steps"] if s != "explore"]
        if p["class"] == "J" and all(s.split(":", 1)[0] in ("edit", "write", "subagent", "tool", "skill", "mcp", "read", "search", "http")
                                     or INLINE_CODE.search(s) for s in acts):
            continue  # editing, inline programs, agent chatter: nothing reusable to capture
        if p["class"] == "J" and p["kind"] == "hot":
            continue
        if p["action"] in ("script", "compact-wrapper"):
            _script_proposal(p, errors)
        else:
            _skill_proposal(p)
        p["status"] = "proposed"
        p["proposal"] = "proposals/%s" % p["id"]
        made.append(p["id"])
    if len(made) < limit and "KE-gotchas" not in existing:
        g = _gotchas_proposal(errors)
        if g:
            made.append(g)
    if len(made) < limit and "KN-repo-map" not in existing:
        k = _knowledge_proposal(res["explore"])
        if k:
            made.append(k)
    write_json(os.path.join(REGISTRY, "patterns.json"), reg)
    return made


def list_proposals():
    out = []
    if not os.path.isdir(PROPOSALS):
        return out
    for d in sorted(os.listdir(PROPOSALS)):
        m = load_json(os.path.join(PROPOSALS, d, "manifest.json"))
        if m:
            out.append(m)
    return out
