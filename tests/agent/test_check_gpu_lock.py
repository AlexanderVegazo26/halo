"""Contract tests for scripts/check_gpu_lock.py (every GPU-gate test holds RESOURCE_LOCK gpu).

The inputs are `ctest --show-only=json-v1` documents trimmed to the fields the check reads.
Run: python3 -m unittest discover -s tests/agent (ctest runs it as `test_agent_report`; the
check itself on the real build runs as `gpu_resource_lock`).
"""

from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import check_gpu_lock as cg  # noqa: E402


def _test(name: str, lock: object = None, **extra: object) -> dict:
    props = [{"name": k, "value": v} for k, v in extra.items()]
    if lock is not None:
        props.append({"name": "RESOURCE_LOCK", "value": lock})
    return {"name": name, "properties": props}


class UnlockedGpuTestsTest(unittest.TestCase):
    def test_flags_a_vulkan_test_without_any_resource_lock(self) -> None:
        doc = {"tests": [_test("VulkanEngine.ReplayDecodeIsBitwise"), _test("VkStream.Waits", ["gpu"])]}
        self.assertEqual(cg.unlocked_gpu_tests(doc), ["VulkanEngine.ReplayDecodeIsBitwise"],
                         "only the GPU test with no lock should be reported")

    def test_flags_a_gpu_test_holding_a_different_lock(self) -> None:
        doc = {"tests": [_test("Hip/HipDecode.Matches/0", ["load_smoke"])]}
        self.assertEqual(cg.unlocked_gpu_tests(doc), ["Hip/HipDecode.Matches/0"],
                         "a lock other than 'gpu' does not serialize against GPU tests")

    def test_matches_parameterized_names_after_a_slash_like_the_gate(self) -> None:
        doc = {"tests": [_test("Tiny/VulkanCoopmatForward.Stays/tiny-q6_k.gguf chunked")]}
        self.assertEqual(len(cg.unlocked_gpu_tests(doc)), 1,
                         "Tiny/Vulkan* is selected by the gate's (^|/)(Vk|Vulkan) regex, so it must be locked")

    def test_ignores_cpu_tests_and_names_that_only_contain_vulkan_later(self) -> None:
        doc = {"tests": [_test("EngineTest.Greedy"), _test("Faults.VulkanLostDevice"), _test("test_agent_report")]}
        self.assertEqual(cg.unlocked_gpu_tests(doc), [],
                         "names not starting a segment with Vk/Vulkan/Hip are outside the gate")

    def test_accepts_gpu_among_several_locks_and_a_scalar_value(self) -> None:
        doc = {"tests": [_test("VkKv.A", ["gpu", "load_smoke"]), _test("VkKv.B", "gpu", RUN_SERIAL=True)]}
        self.assertEqual(cg.unlocked_gpu_tests(doc), [], "both tests hold the gpu lock")


class MainTest(unittest.TestCase):
    def _run(self, doc: dict) -> tuple[int, str]:
        done = mock.Mock(stdout=json.dumps(doc))
        buf = io.StringIO()
        with mock.patch.object(cg.subprocess, "run", return_value=done) as run, redirect_stdout(buf):
            rc = cg.main(["--build-dir", "/b", "--ctest", "/x/ctest"])
        self.assertEqual(run.call_args.args[0], ["/x/ctest", "--test-dir", "/b", "--show-only=json-v1"],
                         "the check must list the given build dir's tests with the given ctest")
        return rc, buf.getvalue()

    def test_exits_1_and_names_each_unlocked_test(self) -> None:
        rc, out = self._run({"tests": [_test("VulkanEngine.A"), _test("VulkanEngine.B"), _test("VkX.C", ["gpu"])]})
        self.assertEqual(rc, 1, f"unlocked GPU tests must fail the check; output:\n{out}")
        self.assertIn("2 of 3 GPU tests", out)
        self.assertIn("  VulkanEngine.A\n  VulkanEngine.B\n", out)

    def test_exits_0_when_every_gpu_test_is_locked(self) -> None:
        rc, out = self._run({"tests": [_test("VkX.C", ["gpu"]), _test("EngineTest.D")]})
        self.assertEqual(rc, 0, f"output:\n{out}")
        self.assertIn("all 1 GPU tests", out)

    def test_exits_2_when_ctest_fails(self) -> None:
        err = cg.subprocess.CalledProcessError(8, ["ctest"])
        with mock.patch.object(cg.subprocess, "run", side_effect=err), mock.patch.object(sys, "stderr", io.StringIO()):
            self.assertEqual(cg.main(["--build-dir", "/b"]), 2, "a ctest failure is a usage/tooling error, not a pass")


if __name__ == "__main__":
    unittest.main()
