"""Shared paths, config, repo identity. Stdlib only, no subprocess: safe to import from sync hooks.

ROOT = <repo>/.ai-ops, REPO = <repo>. An event belongs to this repo when its anchor path
(file path, `cd` target, or cwd) is inside REPO, inside a path listed in config "path_aliases",
or inside any git checkout/worktree whose origin remote is the same repository as REPO's.
"""
import json
import os
import re
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
DATA = os.environ.get("AI_OPS_DATA") or os.path.join(ROOT, "data")
REGISTRY = os.environ.get("AI_OPS_REGISTRY") or os.path.join(ROOT, "registry")
PROPOSALS = os.path.join(ROOT, "proposals")
REPORTS = os.path.join(ROOT, "reports")
HOME = os.path.expanduser("~")
CONFIG = os.environ.get("AI_OPS_CONFIG") or os.path.join(ROOT, "config.json")

_cfg = None


def config():
    global _cfg
    if _cfg is None:
        try:
            with open(CONFIG) as f:
                _cfg = json.load(f)
        except Exception:
            _cfg = {}
    return _cfg


def save_config(cfg):
    global _cfg
    write_json(CONFIG, cfg, sort=False)
    _cfg = cfg


def disabled():
    return os.environ.get("AI_OPS_DISABLE") == "1"


def now_iso(ts=None):
    t = time.time() if ts is None else ts
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + ".%03dZ" % int((t % 1) * 1000)


def day(ts=None):
    return time.strftime("%Y-%m-%d", time.gmtime(time.time() if ts is None else ts))


def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path, obj, sort=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=sort, default=str, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


# ---------- git (file reads only) ----------

def _gitdir(top):
    g = os.path.join(top, ".git")
    if os.path.isfile(g):
        try:
            with open(g) as f:
                line = f.read().strip()
            if line.startswith("gitdir:"):
                return os.path.normpath(os.path.join(top, line.split(":", 1)[1].strip()))
        except Exception:
            return None
    return g


def _commondir(gd):
    try:
        with open(os.path.join(gd, "commondir")) as f:
            return os.path.normpath(os.path.join(gd, f.read().strip()))
    except Exception:
        return gd


def read_branch(top=REPO):
    try:
        with open(os.path.join(_gitdir(top), "HEAD")) as f:
            h = f.read().strip()
        return h.split("refs/heads/", 1)[1] if "refs/heads/" in h else h[:12]
    except Exception:
        return None


def norm_remote(url):
    """git@github.com:o/r.git, https://github.com/o/r -> github.com/o/r (lowercase)."""
    if not url:
        return None
    u = url.strip()
    u = re.sub(r"^[a-z+]+://", "", u)
    u = re.sub(r"^[^@/]+@", "", u)
    u = u.replace(":", "/", 1) if re.match(r"^[\w.-]+:[^/]", u) else u
    u = re.sub(r"\.git/?$", "", u).rstrip("/")
    return u.lower()


_remote_cache = {}


def origin_of(top):
    if top in _remote_cache:
        return _remote_cache[top]
    r = None
    gd = _gitdir(top)
    if gd:
        try:
            with open(os.path.join(_commondir(gd), "config")) as f:
                txt = f.read()
            m = re.search(r'\[remote "origin"\][^\[]*?url\s*=\s*(\S+)', txt)
            r = norm_remote(m.group(1)) if m else None
        except Exception:
            r = None
    _remote_cache[top] = r
    return r


_top_cache = {}


def git_toplevel(path):
    """Walk up from path to the folder holding .git. None if not in a repo (or path gone)."""
    if not path or not os.path.isabs(path):
        return None
    p = path if os.path.isdir(path) else os.path.dirname(path)
    seen, r = [], None
    while p and p != os.path.dirname(p):  # stops at "/" and at a Windows drive root
        if p in _top_cache:
            r = _top_cache[p]
            break
        seen.append(p)
        if os.path.exists(os.path.join(p, ".git")):
            r = p
            break
        p = os.path.dirname(p)
    for s in seen:
        _top_cache[s] = r
    return r


def repo_identity():
    return config().get("repo_identity") or origin_of(REPO) or REPO


def _aliases():
    out = [REPO]
    for a in config().get("path_aliases", []):
        out.append(os.path.realpath(os.path.expanduser(a)) if not a.startswith("/") else a)
    return out


def belongs(path):
    """True if an absolute path is part of this repository (any checkout of it)."""
    if not path or not isinstance(path, str) or not os.path.isabs(path):
        return False
    for a in _aliases():
        if path == a or path.startswith(a.rstrip("/") + "/"):
            return True
    top = git_toplevel(path)
    if top:
        o = origin_of(top)
        return bool(o) and o == repo_identity()
    return False


def base_for(path):
    """Checkout root used to make a path repo-relative."""
    for a in _aliases():
        if path == a or path.startswith(a.rstrip("/") + "/"):
            return a
    return git_toplevel(path)


def rel(path):
    if not path:
        return path
    b = base_for(path) if os.path.isabs(path) else None
    if b and path.startswith(b.rstrip("/") + "/"):
        return path[len(b.rstrip("/")) + 1:]
    if b and path == b:
        return "."
    if path == HOME:
        return "~"
    return path.replace(HOME, "~", 1) if path.startswith(HOME + "/") else path


def log_hook_error(where, exc):
    try:
        os.makedirs(DATA, exist_ok=True)
        with open(os.path.join(DATA, "hook-errors.log"), "a") as f:
            f.write("%s %s %s: %s\n" % (now_iso(), where, type(exc).__name__, str(exc)[:300].replace("\n", " ")))
    except Exception:
        pass
