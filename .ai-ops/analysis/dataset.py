"""Load events for analysis: transcript-derived (ingested) first, live hook events for the rest.

Token estimates: each assistant message's usage is split evenly across the tool calls it made,
so summing over events never double counts a message.
"""
import collections
import os
import time

from common import DATA, load_json
import store


class Dataset:
    def __init__(self, days=30):
        self.cutoff = time.time() - days * 86400 if days else 0
        self.sessions = collections.OrderedDict()   # sid -> [events]
        self.usage = {}                              # msg_id -> usage
        self.meta = {}                               # sid -> session summary
        self.hints = []                              # injected hints (live events)
        self._load()

    def _keep(self, e):
        ts = e.get("ts")
        if isinstance(ts, str):
            return True
        return not ts or ts >= self.cutoff

    def _load(self):
        seen = set()
        for p in store.ingested_files():
            evs = [e for e in store.read_jsonl(p) if self._keep(e)]
            if not evs:
                continue
            sid = evs[0].get("session_id") or os.path.basename(p)[:-6]
            evs.sort(key=lambda e: ((e.get("agent_id") or ""), e.get("seq") or 0))
            self.sessions[sid] = evs
            seen.add(sid)
            u = load_json(os.path.join(DATA, "usage", os.path.basename(p)[:-6] + ".json"), {}) or {}
            self.meta[sid] = u.get("session") or {}
            for x in u.get("usage") or []:
                self.usage[x["msg_id"]] = x
        live = collections.defaultdict(list)
        for p in store.live_files():
            for e in store.read_jsonl(p):
                if e.get("event") == "Hint":
                    self.hints.append(e)
                    continue
                if e.get("session_id") in seen or e.get("event") not in ("PostToolUse", "PostToolUseFailure"):
                    continue
                live[e.get("session_id")].append(e)
        for sid, evs in live.items():
            self.sessions[sid] = evs
        # per-event token split
        per_msg = collections.Counter(e.get("msg_id") for evs in self.sessions.values() for e in evs if e.get("msg_id"))
        for evs in self.sessions.values():
            for e in evs:
                u = self.usage.get(e.get("msg_id"))
                if not u:
                    e["_tok"] = (0, 0, 0)
                    continue
                k = float(per_msg[e["msg_id"]] or 1)
                e["_tok"] = (u["output"] / k, (u["input"] + u["cache_create"]) / k, u["cache_read"] / k)

    def tool_events(self):
        for sid, evs in self.sessions.items():
            for e in evs:
                if e.get("tool"):
                    yield sid, e

    def tasks(self):
        """(sid, task_key, [tool events]) in order. A task = one user prompt (or one subagent run)."""
        for sid, evs in self.sessions.items():
            cur = collections.OrderedDict()
            for e in evs:
                if not e.get("tool"):
                    continue
                k = e.get("prompt_id") or ("agent:" + e["agent_id"] if e.get("agent_id") else "session")
                cur.setdefault(k, []).append(e)
            for k, lst in cur.items():
                yield sid, k, lst

    def totals(self):
        t = collections.Counter()
        t["sessions"] = len(self.sessions)
        for sid, evs in self.sessions.items():
            t["compactions"] += (self.meta.get(sid) or {}).get("compactions") or 0
            for e in evs:
                if e.get("event") == "UserPromptSubmit":
                    t["prompts"] += 1
                elif e.get("tool"):
                    t["tool_calls"] += 1
                    t["failures"] += 1 if e.get("ok") == 0 else 0
        for u in self.usage.values():
            t["tok_out"] += u["output"]
            t["tok_fresh_in"] += u["input"] + u["cache_create"]
            t["tok_cached_in"] += u["cache_read"]
        t["tasks"] = sum(1 for _ in self.tasks())
        return dict(t)


def tok(e):
    o, f, c = e.get("_tok") or (0, 0, 0)
    return o + f  # cached reads are cheap; reported separately


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return 0
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0
