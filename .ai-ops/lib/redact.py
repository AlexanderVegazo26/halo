"""Redact secrets from any string before it touches disk."""
import os
import re

_HOME = os.path.expanduser("~")
_USER = os.path.basename(_HOME.rstrip("/"))
try:
    import socket
    _HOST = socket.gethostname().split(".")[0]
except Exception:
    _HOST = ""

_BUILTIN = [
    ("private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END[A-Z ]*-----|$)"),
    ("anthropic_key", r"sk-ant-[A-Za-z0-9_-]+"),
    ("openai_key", r"sk-[A-Za-z0-9_-]{20,}"),
    ("stripe_key", r"\b(?:sk|rk|pk|whsec)_(?:live|test)_[A-Za-z0-9]{6,}"),
    ("aws_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("github_token", r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    ("github_pat", r"\bgithub_pat_\w+"),
    ("slack_token", r"\bxox[abpr]-[\w-]+"),
    ("google_key", r"\bAIza[0-9A-Za-z_-]{35}"),
    ("jwt", r"\beyJ[\w-]+\.[\w-]+\.[\w-]+"),
    ("conn_string", r"\b[a-zA-Z][\w+.-]*://[^:\s/@]+:[^@\s]+@"),
    # `name: value` / `name=value`, or `name <value>` only when the value looks like a credential
    # (16+ token chars with a digit), so prose such as "token figures" is left alone.
    ("assignment", r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|authorization|bearer)(?:(\s*[:=]\s*)(?!<REDACTED)[\"']?[^\s\"',;]{6,}[\"']?|(\s+)(?=[A-Za-z_./+=-]*\d)[A-Za-z0-9._~+/=-]{16,})"),
    ("bearer", r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    # env-style names that merely contain a secret word: N8N_ENCRYPTION_KEY=..., db_password: ...
    ("env_secret", r"(?i)(?<![A-Za-z0-9])((?:[A-Za-z0-9]+[_-])*(?:key|secret|token|passw(?:or)?d|pwd|credentials?|auth)(?:[_-][A-Za-z0-9]+)*)(\s*[:=]\s*)(?!<REDACTED)[\"']?[^\s\"',;<]{4,}[\"']?"),
    ("card", r"\b(?:\d[ -]?){13,19}\b"),
]
_EMAIL = ("email", r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

SENSITIVE_PATH = re.compile(
    r"(^|/)(\.env[^/]*|[^/]*\.pem|[^/]*\.key|id_[^/]*|secrets\.[^/]*|credentials[^/]*)$", re.I)

_compiled = None


def _patterns():
    global _compiled
    if _compiled is None:
        from common import config
        cfg = config()
        pats = list(_BUILTIN)
        if cfg.get("redact_emails"):
            pats.append(_EMAIL)
        for i, p in enumerate(cfg.get("redaction_extra", [])):
            pats.append(("extra%d" % i, p))
        _compiled = [(k, re.compile(p)) for k, p in pats]
    return _compiled


def redact(s):
    if not s:
        return s
    if not isinstance(s, str):
        s = str(s)
    if _HOME and len(_HOME) > 1:
        s = s.replace(_HOME, "~")  # personal paths stay out of committed registry/reports
        s = s.replace(_HOME.replace("/", "-"), "-~")  # encoded form in ~/.claude/projects and scratch dir names
    if len(_HOST) >= 4:
        s = s.replace(_HOST, "<host>")
    if len(_USER) >= 4:
        s = s.replace(_USER, "<user>")  # e.g. git's "unable to auto-detect email (got 'user@host')"
    for kind, rx in _patterns():
        if kind in ("assignment", "env_secret"):
            s = rx.sub(lambda m: m.group(1) + (m.group(2) or m.group(3) or "") + "<REDACTED:secret>", s)
        else:
            s = rx.sub("<REDACTED:%s>" % kind, s)
    return s


def sensitive_path(p):
    return bool(p) and bool(SENSITIVE_PATH.search(str(p)))


def preview(text, head=200, tail=200):
    """Redacted head … tail. Each side is redacted with margin before cutting, so a secret or path
    that straddles the cut is still matched whole."""
    if not text:
        return ""
    text = str(text)
    if len(text) <= head + tail + 5:
        return redact(text)
    m = 400
    return redact(text[:head + m])[:head] + " … " + redact(text[-(tail + m):])[-tail:]
