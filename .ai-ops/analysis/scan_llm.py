"""Phase 7.1: inventory LLM API calls in application code -> .ai-ops/AI_CALLS.md + registry/app_llm_calls.json.

Python files: AST (imports + call sites). Everything else: regex. Static facts only; `purpose` is
inferred from the enclosing function name and marked as such. Runtime candidates (7.3) need the
instrumentation from 7.2, so static hints are flagged as hints, not findings.
"""
import ast
import os
import re
import subprocess

from common import REPO, ROOT, REGISTRY, write_json, config

PY_MODS = {"openai": "openai", "anthropic": "anthropic", "google.genai": "google", "google.generativeai": "google",
           "vertexai": "google", "cohere": "cohere", "mistralai": "mistral", "groq": "groq", "litellm": "litellm",
           "langchain": "langchain", "langchain_core": "langchain", "langchain_openai": "langchain", "langchain_anthropic": "langchain",
           "llama_index": "llama_index"}
JS_PKGS = {"openai": "openai", "@anthropic-ai/sdk": "anthropic", "@anthropic-ai/claude-agent-sdk": "anthropic",
           "@google/genai": "google", "@google/generative-ai": "google", "ai": "vercel-ai", "langchain": "langchain",
           "@aws-sdk/client-bedrock-runtime": "bedrock", "cohere-ai": "cohere", "groq-sdk": "groq"}
ENDPOINTS = re.compile(r"(api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com|openrouter\.ai|/v1/chat/completions|/v1/messages\b|/v1/embeddings|bedrock-runtime)")
JS_IMPORT = re.compile(r"""(?:from\s+|require\(\s*|import\(\s*)['"](@ai-sdk/[\w-]+|@langchain/[\w-]+|[@\w./-]+)['"]""")
CALL_RX = re.compile(r"\b(chat\.completions\.create|responses\.create|messages\.create|messages\.stream|embeddings\.create|generateText|streamText|generateObject|streamObject|generateContent|generate_content|invoke|completion|acompletion|images\.generate|audio\.\w+\.create)\s*\(")
MODEL_RX = re.compile(r"""model\s*[:=]\s*['"]([\w.:/-]+)['"]""")
TEMP_RX = re.compile(r"""temperature\s*[:=]\s*([\d.]+)""")
SKIP = re.compile(r"(^|/)(node_modules|dist|build|vendor|\.venv|venv|__pycache__|\.ai-ops|\.git)/|\.(min\.js|lock)$|(^|/)(test|tests|__tests__|e2e|fixtures)/")
CODE_EXT = (".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".dart", ".rb", ".java", ".kt", ".swift")


def _files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, timeout=20).stdout
    except Exception:
        out = ""
    return [f for f in out.splitlines() if f.endswith(CODE_EXT) and not SKIP.search(f)]


def _kind(name):
    n = name.lower()
    if "embed" in n:
        return "embedding"
    if "image" in n:
        return "image"
    if "audio" in n:
        return "audio"
    return "chat"


def _ctx(lines, i):
    win = "\n".join(lines[max(0, i - 15):i])
    in_loop = bool(re.search(r"^\s*(for|while)\b|\.map\(|\.forEach\(|for await", win, re.M))
    fn = None
    for j in range(i, max(0, i - 80), -1):
        m = re.match(r"\s*(?:async\s+)?(?:def|function|export\s+(?:async\s+)?function)\s+(\w+)|\s*(?:const|let)\s+(\w+)\s*=\s*(?:async\s*)?\(", lines[j])
        if m:
            fn = m.group(1) or m.group(2)
            break
    return in_loop, fn


def _py_providers(src):
    prov = set()
    try:
        tree = ast.parse(src)
    except Exception:
        return prov
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        for n in names:
            for mod, p in PY_MODS.items():
                if n == mod or n.startswith(mod + "."):
                    prov.add(p)
            if n.startswith("boto3"):
                prov.add("bedrock?" if "bedrock" in src else None)
    prov.discard(None)
    return prov


def run():
    sites, providers = [], set()
    mode = config().get("scan_app_llm_calls", "auto")
    if mode == "no":
        return {"count": 0, "providers": set(), "sites": []}
    for f in _files():
        try:
            src = open(os.path.join(REPO, f), encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        if len(src) > 2_000_000:
            continue
        prov = set()
        if f.endswith(".py"):
            prov |= _py_providers(src)
        else:
            for m in JS_IMPORT.finditer(src):
                pk = m.group(1)
                if pk in JS_PKGS:
                    prov.add(JS_PKGS[pk])
                elif pk.startswith("@ai-sdk/"):
                    prov.add("vercel-ai")
                elif pk.startswith("@langchain/"):
                    prov.add("langchain")
        ep = ENDPOINTS.findall(src)
        if not prov and not ep:
            continue
        providers |= prov
        lines = src.splitlines()
        for i, line in enumerate(lines):
            m = CALL_RX.search(line)
            e = ENDPOINTS.search(line)
            if not m and not e:
                continue
            if m and m.group(1) == "invoke" and "langchain" not in prov:
                continue
            window = "\n".join(lines[i:i + 25])
            mm = MODEL_RX.search(window)
            tm = TEMP_RX.search(window)
            in_loop, fn = _ctx(lines, i)
            sites.append({
                "id": "AI-%03d" % (len(sites) + 1), "file": f, "line": i + 1,
                "provider": ",".join(sorted(prov)) or ("http:" + e.group(1) if e else "?"),
                "model": mm.group(1) if mm else "variable/unknown",
                "call_type": _kind(m.group(1) if m else (e.group(1) if e else "")),
                "api": m.group(1) if m else e.group(1),
                "temperature": tm.group(1) if tm else None,
                "structured_output": bool(re.search(r"response_format|json_schema|generateObject|tools\s*[:=]|output_config|zod", window)),
                "streaming": bool(re.search(r"stream", window, re.I)),
                "retries_timeouts": bool(re.search(r"retr|timeout|maxRetries|max_retries", window, re.I)),
                "caching": bool(re.search(r"cache_control|prompt_cache|cache", window)),
                "in_loop": in_loop,
                "purpose": ("inferred: " + fn) if fn else "inferred: unknown",
            })
    hints = []
    for s in sites:
        if s["in_loop"]:
            hints.append("%s `%s:%d` runs inside a loop → batching / dedup candidate" % (s["id"], s["file"], s["line"]))
        if s["temperature"] in ("0", "0.0") and s["structured_output"]:
            hints.append("%s `%s:%d` temperature 0 + structured output → exact-match cache candidate (verify with 7.2 logs)" % (s["id"], s["file"], s["line"]))
        if s["call_type"] == "chat" and not s["caching"] and "anthropic" in s["provider"]:
            hints.append("%s `%s:%d` no prompt caching seen → check for a large static prefix" % (s["id"], s["file"], s["line"]))
    write_json(os.path.join(REGISTRY, "app_llm_calls.json"), {"sites": sites, "providers": sorted(providers), "static_hints": hints})
    L = ["# LLM calls in application code", "",
         "Generated by `ai-ops scan-llm` (static scan: AST for Python, regex elsewhere; tests/vendor excluded).", ""]
    if not sites:
        L.append("No LLM API call sites found.")
    else:
        L += ["| id | file:line | provider | model | type | structured | stream | retries | cache | loop | purpose |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        yn = lambda b: "yes" if b else ""
        for s in sites[:200]:
            L.append("| %s | `%s:%d` | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                s["id"], s["file"], s["line"], s["provider"], s["model"], s["call_type"], yn(s["structured_output"]),
                yn(s["streaming"]), yn(s["retries_timeouts"]), yn(s["caching"]), yn(s["in_loop"]), s["purpose"]))
        L += ["", "## Static hints (7.3, need runtime evidence before acting)", ""] + ["- " + h for h in hints[:40]] + [
              "", "## Instrumentation proposal (7.2, not applied)", "",
              "Wrap each provider client once, behind `AI_OPS_LLM_LOG=1`, logging per call: `call_site_id, model, latency_ms,",
              "input/output/cache tokens (from response usage), cost_est, input_hash (normalized prompt+params), output_hash, error`",
              "to the app's logger or `.ai-ops/data/app-llm/*.jsonl`. Hashes only by default. Replacement follows 7.4:",
              "golden set → deterministic version → shadow mode → cut over at ≥ %.0f%% agreement on ≥ %d samples, with approval." % (
                  100 * config().get("shadow_agreement", 0.99), config().get("shadow_min_samples", 200))]
    with open(os.path.join(ROOT, "AI_CALLS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return {"count": len(sites), "providers": providers, "sites": sites}
