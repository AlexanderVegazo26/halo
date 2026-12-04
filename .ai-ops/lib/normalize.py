"""Bash command normalization: identify "the same command" regardless of incidental details.

bash_signature(cmd) -> dict(sig, sig_exact, subs, slots, cwd, intent, head)
classify_intent(text) -> intent class from config.json "intents" (first match wins)
"""
import re

from redact import redact

MAX_CMD = 300

_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][\w-]*)\1[^\n]*\n.*?\n\s*\2\s*(?=\n|$)", re.S)
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_URL = re.compile(r"^[a-zA-Z][\w+.-]*://([^/\s:?#]+)")
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}([T _]\d{2}:\d{2}(:\d{2})?(\.\d+)?Z?)?$")
_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_HEX = re.compile(r"^(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{7,}$")
_NUM = re.compile(r"^[+-]?\d+(\.\d+)?[a-zA-Z%]{0,3}$")
_HOSTPORT = re.compile(r"^([\w.-]+):(\d{2,5})$")
_FILEEXT = re.compile(r"^[\w.@+-]*\.([A-Za-z][A-Za-z0-9]{0,6})$")
_WINPATH = re.compile(r"^[A-Za-z]:\\")
_ENV = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)

WRAPPERS = {"sudo", "time", "nice", "ionice", "command", "exec", "env", "nohup", "stdbuf", "caffeinate"}
WRAP2 = {("pnpm", "dlx"), ("pnpm", "exec"), ("uv", "run"), ("poetry", "run"), ("yarn", "dlx"),
         ("npm", "exec"), ("bun", "x"), ("pipenv", "run"), ("hatch", "run")}
WRAP_ARG = {"timeout": 1, "nice": 0}
KNOWN_EXT = {"py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "json", "md", "sh", "yml", "yaml", "toml",
             "txt", "log", "html", "css", "go", "rs", "dart", "sql", "lock", "cfg", "ini", "env",
             "xml", "svg", "png", "jpg", "mp4", "csv", "jsonl", "vue", "svelte", "kt", "swift", "c",
             "h", "cpp", "hpp", "rb", "java", "gradle", "pdf", "zip", "gz", "tar", "db", "wav", "mp3"}


# ---------- tokenizer ----------

def split_compound(cmd):
    """Split on unquoted &&, ||, ;, |, newlines. Returns list of (segment, op_before)."""
    out, buf, op = [], [], None
    q = None
    depth = 0
    i, n = 0, len(cmd)
    while i < n:
        c = cmd[i]
        if q:
            buf.append(c)
            if c == "\\" and q == '"' and i + 1 < n:
                buf.append(cmd[i + 1]); i += 2; continue
            if c == q:
                q = None
            i += 1
            continue
        if c in "'\"":
            q = c; buf.append(c); i += 1; continue
        if c == "\\" and i + 1 < n:
            if cmd[i + 1] == "\n":
                buf.append(" "); i += 2; continue
            buf.append(c); buf.append(cmd[i + 1]); i += 2; continue
        if c == "$" and i + 1 < n and cmd[i + 1] == "(":
            depth += 1; buf.append("$("); i += 2; continue
        if c == "(" and depth:
            depth += 1
        if c == ")" and depth:
            depth -= 1
        if depth == 0:
            two = cmd[i:i + 2]
            if two in ("&&", "||"):
                out.append(("".join(buf), op)); buf = []; op = two; i += 2; continue
            if c in ";\n" or (c == "|" and two != "||"):
                out.append(("".join(buf), op)); buf = []; op = c if c != "\n" else ";"; i += 1; continue
            if c == "&" and two != "&&" and (i + 1 >= n or cmd[i + 1] != ">") and (i == 0 or cmd[i - 1] not in "<>"):
                out.append(("".join(buf), op)); buf = []; op = "&"; i += 1; continue
        buf.append(c)
        i += 1
    out.append(("".join(buf), op))
    return [(s.strip(), o) for s, o in out if s.strip()]


def tokenize(seg):
    """Whitespace split outside quotes. Returns list of (value, quoted)."""
    toks, buf, quoted, q, has = [], [], False, None, False
    i, n = 0, len(seg)
    while i < n:
        c = seg[i]
        if q:
            if c == q:
                q = None
            elif c == "\\" and q == '"' and i + 1 < n:
                buf.append(seg[i + 1]); i += 1
            else:
                buf.append(c)
        elif c in "'\"":
            q = c; quoted = True; has = True
        elif c == "\\" and i + 1 < n:
            buf.append(seg[i + 1]); has = True; i += 1
        elif c.isspace():
            if has or buf:
                toks.append(("".join(buf), quoted))
            buf, quoted, has = [], False, False
        else:
            buf.append(c); has = True
        i += 1
    if has or buf:
        toks.append(("".join(buf), quoted))
    return toks


# ---------- token normalization ----------

def _is_path(v):
    if not v or v.startswith("-") or "://" in v:
        return False
    if _WINPATH.match(v):
        return True
    if "/" in v and not v.startswith("<") and re.search(r"[\w.~]", v):
        return True
    m = _FILEEXT.match(v)
    return bool(m and m.group(1).lower() in KNOWN_EXT)


def _path_ph(v):
    base = re.split(r"[\\/]", v.rstrip("/\\"))[-1]
    m = re.match(r"^[^.]+.*\.([A-Za-z][A-Za-z0-9]{0,6})$", base)
    if m and m.group(1).lower() in KNOWN_EXT:
        return "<PATH.%s>" % m.group(1).lower()
    return "<PATH>"


def norm_value(v, quoted=False):
    """Return (placeholder-or-None, value). None means keep literal."""
    if v.startswith("<") and v.endswith(">") and len(v) < 40:
        return v  # already normalized (heredoc marker etc.)
    if quoted and (" " in v or len(v) > 40):
        return "<STR>"
    m = _URL.match(v)
    if m:
        return "<URL:%s>" % m.group(1).lower()
    if _TS.match(v):
        return "<TS>"
    if _UUID.match(v) or _HEX.match(v):
        return "<ID>"
    if _NUM.match(v):
        return "<N>"
    m = _HOSTPORT.match(v)
    if m and not _is_path(v):
        return "%s:<PORT>" % m.group(1)
    if _is_path(v):
        return _path_ph(v)
    if quoted:
        return "<STR>"
    if len(v) > 60:
        return "<STR>"
    if re.search(r"\$\(|`", v):
        return "<SUBST>"
    return None


def _norm_tok(v, quoted, slots, prev=None):
    if v.startswith("--") and "=" in v:
        k, val = v.split("=", 1)
        ph = norm_value(val, quoted)
        if ph:
            slots.append((ph, val))
            return "%s=%s" % (k, ph)
        return v
    if v.startswith("-") and not _NUM.match(v):
        return v if len(v) <= 40 else v[:40]
    m = _ENV.match(v)
    if m and not v.startswith("-"):
        slots.append(("<V>", m.group(2)))
        return "%s=<V>" % m.group(1)
    if prev in ("--port", "-p", "-P", "--listen") and v.isdigit():
        slots.append(("<PORT>", v))
        return "<PORT>"
    ph = norm_value(v, quoted)
    if ph:
        if ph != v:
            slots.append((ph, v))
        return ph
    return v


def _strip_wrappers(toks, env):
    changed = True
    while toks and changed:
        changed = False
        m = _ENV.match(toks[0][0])
        if m and not toks[0][1]:
            env.append(m.group(1))
            toks = toks[1:]; changed = True; continue
        head = toks[0][0]
        if head in WRAPPERS:
            toks = toks[1:]
            if head == "env":
                while toks and _ENV.match(toks[0][0]):
                    env.append(_ENV.match(toks[0][0]).group(1)); toks = toks[1:]
            while toks and toks[0][0].startswith("-") and head in ("sudo", "nice", "ionice", "env", "stdbuf"):
                toks = toks[1:]
            changed = True; continue
        if head == "timeout" and len(toks) > 1:
            toks = toks[1:]
            while toks and toks[0][0].startswith("-"):
                toks = toks[1:]
            if toks and re.match(r"^\d+[smhd]?$", toks[0][0]):
                toks = toks[1:]
            changed = True; continue
        if head in ("npx", "bunx", "pnpx", "uvx"):
            toks = toks[1:]
            while toks and toks[0][0].startswith("-"):
                toks = toks[1:]
            changed = True; continue
        if len(toks) > 1 and (head, toks[1][0]) in WRAP2:
            toks = toks[2:]
            while toks and toks[0][0].startswith("--") and toks[0][0] in ("--with", "--frozen", "--no-sync", "--silent"):
                toks = toks[1:]
            changed = True
    return toks


def _norm_exec(v):
    if "/" in v:
        b = v.rstrip("/").split("/")[-1]
        return b or v
    return v


_INTENTS = None
_PRIO = ["deploy", "db", "test", "typecheck", "lint", "build", "format", "install", "git", "http",
         "run", "read", "search"]


def classify_intent(text):
    global _INTENTS
    if _INTENTS is None:
        from common import config
        _INTENTS = [(k, re.compile(p)) for k, p in config().get("intents", [])]
    alt = re.sub(r"^(pnpm|yarn|bun|npm)( run| exec)? ", "", text)
    for k, rx in _INTENTS:
        if rx.search(text) or (alt != text and rx.search(alt)):
            return k
    return None


def bash_signature(cmd):
    raw = cmd or ""
    body = _HEREDOC.sub(lambda m: "<<<HEREDOC>", raw)
    segs = split_compound(body)
    subs, slots, env, intents, plain = [], [], [], [], []
    cwd = None
    for idx, (seg, op) in enumerate(segs):
        toks = tokenize(seg)
        toks = _strip_wrappers(toks, env)
        if not toks:
            continue
        head = toks[0][0]
        if head in ("cd", "pushd") and (idx == 0 or not subs):
            if len(toks) > 1:
                cwd = toks[1][0]
            continue
        if head in ("set", "export", "source", ".", "true", ":", "echo") and len(segs) > 1:
            if head != "echo":
                continue
        out = [_norm_exec(head)]
        prev = head
        for v, qd in toks[1:]:
            if v in (">", ">>", "2>", "2>&1", "&>", "<"):
                out.append(v); prev = v; continue
            out.append(_norm_tok(v, qd, slots, prev))
            prev = v
        s = " ".join(out)
        s = re.sub(r"(<PATH[^>]*>)( <PATH[^>]*>)+", r"\1…", s)
        subs.append(s[:160])
        plain_txt = " ".join([_norm_exec(head)] + [t[0] for t in toks[1:]])
        plain.append(plain_txt)
        it = classify_intent(plain_txt)
        if it:
            intents.append(it)
    intent = "other"
    for p in _PRIO:
        if p in intents:
            intent = p
            break
    if env:
        envp = " ".join("%s=<V>" % e for e in sorted(set(env)))
    else:
        envp = ""
    subs = [redact(x) for x in subs]
    sig = " && ".join(subs) if subs else "<empty>"
    if envp:
        sig = envp + " " + sig
    exact = re.sub(r"^\s*cd\s+\S+\s*&&\s*", "", raw.strip())
    exact = redact(exact)
    if len(exact) > MAX_CMD:
        exact = exact[:MAX_CMD] + "…"
    return {
        "sig": "bash:" + sig[:400],
        "sig_exact": "bash:" + exact,
        "subs": ["bash:" + s for s in subs],
        "slots": [(p, redact(v)[:120]) for p, v in slots[:20]],
        "cwd": cwd,
        "intent": intent,
        "head": subs[0].split(" ")[0] if subs else "",
    }

