from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts import gate_provenance as PROVENANCE


class ProvenanceTests(unittest.TestCase):
    def completed(self, command, stdout="", returncode=0, stderr=""):
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    def test_clean_commit_and_lockfile_are_reproducible(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary)
            lock = b"locked dependencies\n"
            (repository / "Cargo.lock").write_bytes(lock)
            outputs = [
                self.completed([], "a" * 40 + "\n"),
                self.completed([], ""),
                self.completed([], "Linux test 1\n"),
                self.completed([], "QEMU emulator version 10.1.5\n"),
                self.completed([], "GPU-test, NVIDIA RTX A5000, 1.2.3, vbios\n"),
            ]
            with mock.patch.object(PROVENANCE.subprocess, "run", side_effect=outputs):
                evidence = PROVENANCE.collect_provenance(repository, {"CI": "true"})

        self.assertTrue(PROVENANCE.provenance_is_reproducible(evidence))
        self.assertEqual(hashlib.sha256(lock).hexdigest(), evidence["repository"]["cargo_lock_sha256"])
        self.assertEqual({"CI": "true"}, evidence["environment"])
        self.assertEqual("QEMU emulator version 10.1.5", evidence["host"]["qemu"])

    def test_dirty_checkout_is_not_reproducible(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary)
            (repository / "Cargo.lock").write_text("lock\n")
            outputs = [
                self.completed([], "a" * 40 + "\n"),
                self.completed([], " M src/lib.rs\n?? local.txt\n"),
                self.completed([], "Linux test\n"),
                self.completed([], returncode=127, stderr="missing"),
                self.completed([], returncode=127, stderr="missing"),
            ]
            with mock.patch.object(PROVENANCE.subprocess, "run", side_effect=outputs):
                evidence = PROVENANCE.collect_provenance(repository, {})

        self.assertFalse(PROVENANCE.provenance_is_reproducible(evidence))
        self.assertIn("repository has tracked or untracked changes", evidence["integrity_errors"])
        self.assertEqual(" M src/lib.rs\n?? local.txt\n", evidence["raw_commands"]["git_status"]["stdout"])


if __name__ == "__main__":
    unittest.main()
