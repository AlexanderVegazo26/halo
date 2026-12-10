#!/usr/bin/env python3
"""Fail when a GPU test can run beside another GPU process under `ctest -j`.

tests/CMakeLists.txt gives every test of a `halo_add_test(... GPU ...)` binary the ctest
property RESOURCE_LOCK gpu, because several GPU processes at once wedged a compute ring on
gfx1151 (2026-09-29). A binary that runs GPU test cases but is registered without the GPU flag
slips through: its cases run in parallel with the locked ones (test_runtime's VulkanEngine.*
did, until 2026-12-10). This check reads the discovered tests of a build dir and lists every
test the GPU gate selects (name matching `(^|/)(Vk|Vulkan|Hip)`, as in halo-gpu-check's
`ctest -R`) that has no `gpu` resource lock.

    scripts/check_gpu_lock.py --build-dir BUILD [--ctest CTEST]

ctest runs it as `gpu_resource_lock`. Exit: 0 every GPU test is locked · 1 unlocked GPU tests
(one line each: name, then the rerun hint) · 2 usage, or ctest/JSON failure. stdlib only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

GPU_TEST = re.compile(r"(^|/)(Vk|Vulkan|Hip)")


def _locks(test: dict) -> list[str]:
    for prop in test.get("properties", []):
        if prop.get("name") == "RESOURCE_LOCK":
            value = prop.get("value")
            return list(value) if isinstance(value, list) else [str(value)]
    return []


def unlocked_gpu_tests(show_only: dict) -> list[str]:
    """Names of GPU-gate tests in a `ctest --show-only=json-v1` document without RESOURCE_LOCK gpu."""
    return [
        t["name"]
        for t in show_only.get("tests", [])
        if GPU_TEST.search(t.get("name", "")) and "gpu" not in _locks(t)
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--ctest", default="ctest")
    args = ap.parse_args(argv)
    cmd = [args.ctest, "--test-dir", args.build_dir, "--show-only=json-v1"]
    try:
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
        doc = json.loads(out)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as e:
        print(f"check_gpu_lock: cannot list tests with {' '.join(cmd)}: {e}", file=sys.stderr)
        return 2
    bad = unlocked_gpu_tests(doc)
    total = sum(1 for t in doc.get("tests", []) if GPU_TEST.search(t.get("name", "")))
    if not bad:
        print(f"check_gpu_lock: all {total} GPU tests carry RESOURCE_LOCK gpu")
        return 0
    print(f"check_gpu_lock: {len(bad)} of {total} GPU tests have no RESOURCE_LOCK gpu, so ctest -j runs "
          "them beside other GPU processes. Register their binary with halo_add_test(<name> GPU ...):")
    for name in bad:
        print(f"  {name}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
