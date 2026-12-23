---
name: verify
description: Check a HALO change end to end - build CPU-only, call the real HTTP API over a fake engine, use the CLI, then run the suite and the sanitizers that fit. Use after any change to C++, the API, the CLI or kernels, before saying it is done, and when asked to "verify", "try it" or "does it work?".
---

# Verify a change

Use the change first, then run the suite. The CPU-only build needs no GPU and no model.

## 1. Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DHALO_BUILD_VULKAN=OFF -DHALO_BUILD_HIP=OFF
cmake --build build --target halo_load_server halo_cli_main     # about 5 min from scratch on 2 cores
```

## 2. Use the change

Write down in one line what you should see if it works. Then try the normal case, one edge case, and a hostile input.

**API:** `build/tests/unit/api/halo_load_server` is the real server over a deterministic fake engine. It prints
`PORT <n>` and runs until SIGTERM.

```bash
curl -s http://127.0.0.1:$PORT/v1/models
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:$PORT/v1/chat/completions -d '{bad'     # expect 400
```

Repeat with `"stream":true`, and with more parallel requests than `--concurrent=N --queue=N` allow (429 or 503).

**CLI:** `build/tools/halo/halo`. **Model files:** `halo inspect` on a truncated or corrupted copy must fail with a clear
error, never crash: model files are hostile input (`docs/security-hardening.md`).

**Kernels and speed:** a Vulkan or HIP result, and any speed claim, needs the Strix Halo machine. A CPU-only pass says
nothing about them. Give the host, the build type and the command with every number.

## 3. Run the suite

```bash
scripts/test-agent -- -R '^Api'     # a subset while you work
scripts/test-agent                  # everything; read .test-report/summary.md on failure
```

About 110 tests skip without `HALO_REF_DIR`: count them as not run. Then, by what changed:

- parsing, buffers or ownership: a `build-asan` directory, `scripts/test-agent --build-dir=build-asan`
- threads, the scheduler or the server: a `build-tsan` directory
- GGUF, request bodies or model output: the fuzz targets (`tests/fuzz/README.md`)

The cmake flags for each are at the top of `scripts/test-agent`.

## Report

Say what you saw work and how, what failed and whether it already failed on the default branch, and what you
could not verify and why. A skipped check is not a pass. If a step here was missing or wrong, fix this skill in
the same change.
