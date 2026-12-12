"""Contract tests for scripts/install-k6.sh's tarball cache (K6_CACHE_DIR).

CI restores K6_CACHE_DIR with actions/cache so a run whose runner cannot reach github.com or
api.github.com (sanitizers job on 136a0e2, 2026-12-12) still installs k6. Offline: a fake `curl`
on PATH logs each URL and either serves a fake k6 tarball (built here, pinned through
K6_VERSION/K6_SHA256) or fails like an unreachable host.
Run: python3 -m unittest discover -s tests/agent (ctest runs it as `test_agent_report`).
"""

from __future__ import annotations

import hashlib
import io
import os
import platform
import subprocess
import tarfile
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "install-k6.sh"
VERSION = "9.9.9"
NAME = f"k6-v{VERSION}-linux-amd64"

FAKE_CURL = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    # Fake curl: logs the URL (last arg), copies $FAKE_K6_TARBALL to the -o target, or fails
    # with exit 7 ("couldn't connect") when FAKE_K6_TARBALL is empty.
    out=""
    prev=""
    for a in "$@"; do
      if [ "$prev" = "-o" ]; then out="$a"; fi
      prev="$a"
    done
    echo "${@: -1}" >> "$FAKE_CURL_LOG"
    if [ -z "${FAKE_K6_TARBALL:-}" ]; then exit 7; fi
    cp "$FAKE_K6_TARBALL" "$out"
    """
)


def make_tarball(path: Path, banner: str) -> str:
    """Write a k6 release-shaped tarball whose k6 prints `banner`; return its sha256."""
    body = f"#!/bin/sh\necho '{banner}'\n".encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(f"{NAME}/k6")
        info.size = len(body)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(body))
    path.write_bytes(buf.getvalue())
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(
    platform.system() == "Linux" and platform.machine() == "x86_64",
    "install-k6.sh pins linux-amd64 only",
)
class InstallK6CacheTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin = self.root / "fakebin"
        self.bin.mkdir()
        curl = self.bin / "curl"
        curl.write_text(FAKE_CURL)
        curl.chmod(0o755)
        self.log = self.root / "curl.log"
        self.log.write_text("")
        self.good = self.root / "good.tar.gz"
        self.sha = make_tarball(self.good, f"k6 v{VERSION} (fake)")
        self.cache = self.root / "cache"
        self.dest = self.root / "dest"

    def run_script(self, *, serve: bool, cache: bool = True) -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_PATH", "GITHUB_TOKEN", "K6_CACHE_DIR")}
        env.update(
            PATH=f"{self.bin}{os.pathsep}{env.get('PATH', '')}",
            K6_VERSION=VERSION,
            K6_SHA256=self.sha,
            K6_ASSET_ID="1",
            FAKE_CURL_LOG=str(self.log),
            FAKE_K6_TARBALL=str(self.good) if serve else "",
        )
        if cache:
            env["K6_CACHE_DIR"] = str(self.cache)
        return subprocess.run(
            ["bash", str(SCRIPT), str(self.dest)], env=env, capture_output=True, text=True, timeout=120
        )

    def downloads(self) -> list[str]:
        return self.log.read_text().split()

    def assert_installed(self, proc: subprocess.CompletedProcess[str], context: str) -> None:
        self.assertEqual(
            proc.returncode, 0, f"{context}: install-k6.sh exit {proc.returncode}\nstderr:\n{proc.stderr}"
        )
        self.assertIn(f"k6 v{VERSION} (fake)", proc.stdout, f"{context}: installed k6 should print its version")
        self.assertTrue((self.dest / "k6").is_file(), f"{context}: {self.dest}/k6 missing")

    def test_verified_cached_tarball_installs_without_any_download(self) -> None:
        self.cache.mkdir()
        (self.cache / f"{NAME}.tar.gz").write_bytes(self.good.read_bytes())
        proc = self.run_script(serve=False)  # every host unreachable, as on 136a0e2
        self.assert_installed(proc, "cache hit with github.com unreachable")
        self.assertEqual(self.downloads(), [], "a verified cached tarball must not trigger any curl call")

    def test_cache_miss_downloads_and_stores_the_verified_tarball(self) -> None:
        proc = self.run_script(serve=True)
        self.assert_installed(proc, "cache miss")
        self.assertEqual(len(self.downloads()), 1, f"expected one download, got {self.downloads()}")
        cached = self.cache / f"{NAME}.tar.gz"
        self.assertTrue(cached.is_file(), f"verified tarball should be stored at {cached}")
        self.assertEqual(
            hashlib.sha256(cached.read_bytes()).hexdigest(), self.sha, "cached tarball should be the verified one"
        )
        self.assertEqual(
            sorted(p.name for p in self.cache.iterdir()), [cached.name], "no temp files left in the cache dir"
        )

    def test_cached_tarball_with_wrong_checksum_is_ignored_and_replaced(self) -> None:
        self.cache.mkdir()
        cached = self.cache / f"{NAME}.tar.gz"
        make_tarball(cached, "k6 swapped")  # same name, different bytes: sha256 mismatch
        proc = self.run_script(serve=True)
        self.assert_installed(proc, "corrupt cache entry")
        self.assertEqual(len(self.downloads()), 1, "a cache entry failing the sha256 pin must be re-downloaded")
        self.assertEqual(
            hashlib.sha256(cached.read_bytes()).hexdigest(), self.sha, "corrupt cache entry should be replaced"
        )

    def test_corrupt_cache_and_no_network_fails_instead_of_installing_it(self) -> None:
        self.cache.mkdir()
        make_tarball(self.cache / f"{NAME}.tar.gz", "k6 swapped")
        proc = self.run_script(serve=False)
        self.assertNotEqual(proc.returncode, 0, "unverifiable cache + no network must fail, not install")
        self.assertFalse((self.dest / "k6").exists(), "nothing may be installed from a tarball failing the pin")

    def test_without_cache_dir_downloads_and_writes_no_cache(self) -> None:
        proc = self.run_script(serve=True, cache=False)
        self.assert_installed(proc, "no K6_CACHE_DIR")
        self.assertEqual(len(self.downloads()), 1, f"expected one download, got {self.downloads()}")
        self.assertFalse(self.cache.exists(), "no cache dir should be created when K6_CACHE_DIR is unset")


if __name__ == "__main__":
    unittest.main()
