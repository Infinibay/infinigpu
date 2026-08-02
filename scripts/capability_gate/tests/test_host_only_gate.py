from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts import host_only_gate as GATE


class HostOnlyBundleTests(unittest.TestCase):
    def test_complete_commands_produce_closed_pass_bundle(self):
        provenance = {
            "schema": 1,
            "repository": {
                "head_sha": "a" * 40,
                "clean": True,
                "cargo_lock_sha256": "b" * 64,
            },
            "integrity_errors": [],
        }
        completed = subprocess.CompletedProcess(["test"], 0, "raw stdout\n", "raw stderr\n")
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "collect_provenance", return_value=provenance), \
                mock.patch.object(GATE.subprocess, "run", return_value=completed):
            status, bundle = GATE.run_bundle(Path(temporary), 5.0)
            self.assertEqual("PASS", status)
            GATE.verify_bundle(bundle)
            result = json.loads((bundle / "result.json").read_text())
            manifest = json.loads((bundle / "manifest.json").read_text())
            self.assertTrue(result["claim_enabled"])
            self.assertEqual("IG-G0-REPRO", manifest["gate_id"])
            self.assertIn("provenance.json", manifest["artifacts"])
            self.assertIn("rust-workspace.stdout.log", manifest["artifacts"])

    def test_dirty_source_is_infra_and_runs_no_commands(self):
        provenance = {
            "schema": 1,
            "repository": {"head_sha": "a" * 40, "clean": False, "cargo_lock_sha256": "b" * 64},
            "integrity_errors": ["repository has tracked or untracked changes"],
        }
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "collect_provenance", return_value=provenance), \
                mock.patch.object(GATE.subprocess, "run") as run:
            status, bundle = GATE.run_bundle(Path(temporary), 5.0)
            self.assertEqual("INFRA_ERROR", status)
            self.assertFalse(json.loads((bundle / "result.json").read_text())["claim_enabled"])
            GATE.verify_bundle(bundle)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
