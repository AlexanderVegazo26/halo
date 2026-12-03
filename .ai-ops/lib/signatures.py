"""Signatures for non-bash tools, errors and prompts. Bash lives in normalize.py."""
import hashlib
import os
import re

from redact import redact
from normalize import bash_signature, KNOWN_EXT, _URL, _ANSI

# ---------- non-bash tools ----------

def _rel(path, base):
    if not path:
        return ""
    p = str(path)
    if base and (p == base or p.startswith(base.rstrip("/") + "/")):
        p = p[len(base.rstrip("/")) + 1:] or "."
    else:
        home = os.path.expanduser("~")
        if p.startswith(home + "/"):
            p = "~/" + p[len(home) + 1:]
    return p


def _dir_glob(rel):
    parts = rel.split("/")
    d = "/".join(parts[:-1][:2]) or "."
    ext = parts[-1].rsplit(".", 1)[1].lower() if "." in parts[-1] and not parts[-1].startswith(".") else ""
    if parts[-1].startswith("."):
        ext = parts[-1]
    return "%s/*%s" % (d, ("." + ext) if ext and not ext.startswith(".") else ext)


def _norm_pattern(p):
    p = str(p or "")
    p = re.sub(r"\d+", "<N>", p)
    p = re.sub(r"\s+", " ", p)
    return redact(p[:80])


def tool_signature(tool, ti, base=None):
    ti = ti if isinstance(ti, dict) else {}
    t = tool or "?"
    if t == "Bash":
        r = bash_signature(ti.get("command", ""))
        r["file_path"] = None
        return r
    fp = ti.get("file_path") or ti.get("notebook_path") or ti.get("path")
    res = {"slots": [], "subs": [], "cwd": None, "file_path": fp, "head": t}
    if t in ("Read", "Edit", "MultiEdit", "Write", "NotebookEdit", "NotebookRead"):
        kind = {"Read": "read", "NotebookRead": "read", "Write": "write"}.get(t, "edit")
        rel = _rel(fp, base)
        res.update(sig="%s:%s" % (kind, _dir_glob(rel)), sig_exact="%s:%s" % (kind, rel), intent=kind)
        res["slots"] = [("<PATH>", rel)]
    elif t in ("Grep", "Glob"):
        pat = ti.get("pattern", "")
        scope = _rel(ti.get("path") or "", base) or "."
        res.update(sig="search:%s %s in %s" % (t.lower(), _norm_pattern(pat), _dir_glob(scope + "/x") if scope != "." else "."),
                   sig_exact="search:%s %s in %s" % (t.lower(), redact(str(pat))[:120], scope), intent="search")
        res["file_path"] = ti.get("path")
    elif t == "WebFetch":
        m = _URL.match(str(ti.get("url", "")))
        host = m.group(1).lower() if m else "?"
        res.update(sig="http:fetch %s" % host, sig_exact="http:fetch %s" % redact(str(ti.get("url", "")))[:200], intent="http")
        res["file_path"] = None
    elif t == "WebSearch":
        words = re.findall(r"[a-z0-9]+", str(ti.get("query", "")).lower())[:6]
        res.update(sig="http:search " + " ".join(words), sig_exact="http:search " + redact(str(ti.get("query", "")))[:200], intent="http")
        res["file_path"] = None
    elif t.startswith("mcp__"):
        parts = t.split("__")
        server = parts[1] if len(parts) > 1 else "?"
        name = "__".join(parts[2:]) if len(parts) > 2 else "?"
        keys = ",".join(sorted(ti.keys()))
        res.update(sig="mcp:%s:%s(%s)" % (server, name, keys), sig_exact="mcp:%s:%s" % (server, name), intent="mcp")
        res["file_path"] = None
    elif t in ("Task", "Agent"):
        st = ti.get("subagent_type") or "general"
        res.update(sig="subagent:%s" % st, sig_exact="subagent:%s" % st, intent="subagent")
        res["file_path"] = None
    elif t == "Skill":
        sk = ti.get("skill") or ti.get("name") or "?"
        res.update(sig="skill:%s" % sk, sig_exact="skill:%s" % sk, intent="other")
        res["file_path"] = None
    else:
        res.update(sig="tool:%s" % t, sig_exact="tool:%s" % t, intent="other")
        res["file_path"] = fp if isinstance(fp, str) else None
    return res


# ---------- error signatures ----------

_ERR_PATTERNS = [
    re.compile(r"^\s*([A-Z]\w*(Error|Exception)\b.*)$"),           # Python last traceback line
    re.compile(r"(error\s+TS\d+:.*)", re.I),
    re.compile(r"(npm ERR!.*|ERR_PNPM_\w+.*|ERR!.*)"),
    re.compile(r"(fatal:.*)"),
    re.compile(r"(\berror(\[E\d+\])?:.*)", re.I),
    re.compile(r"(\bFAIL(ED)?\b.*)"),
    re.compile(r"(\bException\b.*)"),
    re.compile(r"(command not found.*|No such file or directory.*|Permission denied.*)"),
    re.compile(r"(\bnot found\b.*|\bcannot\b.*|\bunable to\b.*)", re.I),
]


def _clean_err(line):
    s = _ANSI.sub("", line).strip().lower()
    s = re.sub(r"(['\"`‘’“”])[^'\"`‘’“”\n]{0,200}\1", "<str>", s)
    s = re.sub(r"[a-z][\w+.-]*://\S+", "<url>", s)
    s = re.sub(r"(?:[a-z]:)?(?:[~.]{0,2}/|\\)[\w./\\@+-]*", "<path>", s)
    s = re.sub(r"\b[\w.-]+\.(?:%s)\b" % "|".join(sorted(KNOWN_EXT)), "<path>", s)
    s = re.sub(r"(<path>)?:\d+(:\d+)?", r"\1", s)
    s = re.sub(r"\b[0-9a-f]{7,}\b", "<id>", s)
    s = re.sub(r"(?<![a-z0-9])\d+(\.\d+)*", "<n>", s)
    s = re.sub(r"\s+", " ", s)
    return redact(s)[:160]


def error_signature(text, head=None):
    """Return (hash12, readable text) for a failure text."""
    raw = _ANSI.sub("", str(text or ""))
    lines = [l for l in raw.splitlines() if l.strip()][:400]
    exit_code = None
    m = re.match(r"^\s*(?:Error:\s*)?Exit code (\d+)", raw)
    if m:
        exit_code = int(m.group(1))
    best = None
    for rx in _ERR_PATTERNS:
        cands = []
        for l in lines:
            if re.match(r"^\s*(?:Error:\s*)?Exit code \d+\s*$", l):
                continue
            mm = rx.search(l)
            if mm:
                cands.append(mm.group(1))
        if cands:
            best = cands[-1] if rx is _ERR_PATTERNS[0] else cands[0]
            break
    if best:
        txt = _clean_err(best)
    elif exit_code is not None:
        nxt = [l for l in lines[1:3] if l.strip()]
        txt = "exit code %d%s" % (exit_code, (": " + _clean_err(nxt[0])[:60]) if nxt else "")
    else:
        txt = _clean_err(lines[0]) if lines else "<empty error>"
    if head:
        txt = "%s: %s" % (head, txt)
    h = hashlib.sha1(txt.encode()).hexdigest()[:12]
    return h, txt, exit_code


def sig_tokens(text):
    return set(t for t in re.findall(r"[a-z0-9_<>.-]+", (text or "").lower()) if len(t) > 1)


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def prompt_signature(prompt):
    stop = {"the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "is", "it", "this", "that",
            "with", "please", "can", "you", "me", "my", "we", "i", "be", "at", "as", "do", "y", "el",
            "la", "de", "que", "en", "los", "las", "un", "una", "por", "para", "con", "es", "lo"}
    s = (prompt or "").lower()
    s = re.sub(r"[a-z][\w+.-]*://\S+", " url ", s)
    s = re.sub(r"(?:~|\.{0,2})?/[\w./-]+", " path ", s)
    s = re.sub(r"\b[0-9a-f]{7,}\b", " id ", s)
    s = re.sub(r"\d+", " n ", s)
    words = [w for w in re.findall(r"[a-záéíóúñü][\wáéíóúñü-]*", s) if w not in stop and len(w) > 1]
    return " ".join(words[:40])
