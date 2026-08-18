from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts import h2_gate as GATE


def valid_document() -> dict[str, object]:
    shared = {
        "broker_id": "broker-instance-1",
        "ledger_id": "ledger-instance-1",
        "scheduler_id": "scheduler-instance-1",
    }
    return {
        "schema": 1,
        "type": "h2-shared-run",
        "completed": True,
        "run_id": "h2-run-1",
        "shared_instances": shared,
        "vms": [
            {
                "vm_id": "vm-a",
                **shared,
                "admitted": True,
                "quota_bytes": 1_000_000,
                "peak_bytes": 750_000,
                "weight": 1,
                "service_units": 100,
                "active_start_ns": 100,
                "active_end_ns": 10_000,
            },
            {
                "vm_id": "vm-b",
                **shared,
                "admitted": True,
                "quota_bytes": 2_000_000,
                "peak_bytes": 1_500_000,
                "weight": 2,
                "service_units": 200,
                "active_start_ns": 200,
                "active_end_ns": 11_000,
            },
        ],
        "trace": [
            {"event_id": "e1", "timestamp_ns": 1_000, "vm_id": "vm-a", "kind": "admitted"},
            {"event_id": "e2", "timestamp_ns": 2_000, "vm_id": "vm-b", "kind": "admitted"},
            {"event_id": "e3", "timestamp_ns": 3_000, "vm_id": "vm-a", "kind": "work"},
            {"event_id": "e4", "timestamp_ns": 4_000, "vm_id": "vm-b", "kind": "work"},
            {"event_id": "e5", "timestamp_ns": 5_000, "vm_id": "vm-a", "kind": "failure"},
            {
                "event_id": "e6",
                "timestamp_ns": 1_500_005_000,
                "vm_id": "vm-b",
                "kind": "peer_progress",
            },
        ],
    }


def reproducible_provenance() -> dict[str, object]:
    return {
        "schema": 1,
        "repository": {
            "head_sha": "a" * 40,
            "clean": True,
            "cargo_lock_sha256": "b" * 64,
        },
        "integrity_errors": [],
    }


class EvaluationTests(unittest.TestCase):
    def test_shared_instances_quotas_weighted_fairness_and_failure_isolation_pass(self):
        verdict = GATE.evaluate(valid_document())
        self.assertEqual("PASS", verdict.status)
        self.assertEqual(1_500_000_000, verdict.metrics["failure_impact_ns"])
        self.assertEqual(0.0, verdict.metrics["normalized_service_skew"])
        self.assertGreater(verdict.metrics["simultaneous_overlap_ns"], 0)

    def test_complete_bad_sharing_quota_fairness_and_failure_impact_fail(self):
        document = valid_document()
        vms = document["vms"]
        assert isinstance(vms, list)
        vms[1]["broker_id"] = "private-broker"
        vms[1]["peak_bytes"] = 2_000_001
        vms[1]["service_units"] = 100
        trace = document["trace"]
        assert isinstance(trace, list)
        trace[-1]["timestamp_ns"] = 2_000_005_000

        verdict = GATE.evaluate(document)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("does not match shared" in reason for reason in verdict.reasons))
        self.assertTrue(any("exceeded quota" in reason for reason in verdict.reasons))
        self.assertTrue(any("fairness skew" in reason for reason in verdict.reasons))
        self.assertTrue(any("not below" in reason for reason in verdict.reasons))

    def test_exact_two_second_failure_impact_fails_exclusive_threshold(self):
        document = valid_document()
        trace = document["trace"]
        assert isinstance(trace, list)
        failure_ns = trace[-2]["timestamp_ns"]
        trace[-1]["timestamp_ns"] = failure_ns + GATE.MAX_FAILURE_IMPACT_NS
        verdict = GATE.evaluate(document)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("not below" in reason for reason in verdict.reasons))

    def test_missing_vm_and_incomplete_trace_are_infrastructure_errors(self):
        one_vm = valid_document()
        vms = one_vm["vms"]
        assert isinstance(vms, list)
        vms.pop()
        with self.assertRaisesRegex(GATE.InfraError, "exactly 2"):
            GATE.evaluate(one_vm)

        no_admission = valid_document()
        trace = no_admission["trace"]
        assert isinstance(trace, list)
        trace.pop(0)
        with self.assertRaisesRegex(GATE.InfraError, "admission event for each VM"):
            GATE.evaluate(no_admission)

    def test_non_monotonic_trace_is_infrastructure_error(self):
        document = valid_document()
        trace = document["trace"]
        assert isinstance(trace, list)
        trace[2]["timestamp_ns"] = trace[1]["timestamp_ns"]
        with self.assertRaisesRegex(GATE.InfraError, "strictly increasing"):
            GATE.evaluate(document)

    def test_parser_rejects_trailing_non_json_output(self):
        with self.assertRaisesRegex(GATE.InfraError, "exactly one JSON document"):
            GATE.parse_document(json.dumps(valid_document()) + "\ndebug noise\n")


class BundleTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(
            GATE, "collect_provenance", return_value=reproducible_provenance()
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_result(
        self,
        output: Path,
        *,
        stdout: str | None = None,
        stderr: str = "observer raw stderr\n",
        returncode: int = 0,
    ) -> tuple[str, Path]:
        if stdout is None:
            stdout = json.dumps(valid_document()) + "\n"
        completed = subprocess.CompletedProcess(
            ["observer"], returncode, stdout, stderr
        )
        with mock.patch.object(GATE.subprocess, "run", return_value=completed):
            return GATE.run_bundle(output, "h2-observer", 5.0)

    def test_pass_run_preserves_raw_output_and_produces_closed_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            status, bundle = self.run_result(Path(temporary))
            self.assertEqual("PASS", status)
            GATE.verify_bundle(bundle)
            result = json.loads((bundle / "result.json").read_text())
            manifest = json.loads((bundle / "manifest.json").read_text())
            self.assertTrue(result["claim_enabled"])
            self.assertEqual(GATE.GATE_ID, manifest["gate_id"])
            self.assertEqual("observer raw stderr\n", (bundle / "observer.stderr.log").read_text())
            self.assertIn("observer.stdout.json", manifest["artifacts"])
            self.assertIn("observer.run.json", manifest["artifacts"])

    def test_complete_failed_observation_is_fail_and_disables_claim(self):
        document = valid_document()
        vms = document["vms"]
        assert isinstance(vms, list)
        vms[0]["admitted"] = False
        with tempfile.TemporaryDirectory() as temporary:
            status, bundle = self.run_result(
                Path(temporary), stdout=json.dumps(document) + "\n"
            )
            self.assertEqual("FAIL", status)
            result = json.loads((bundle / "result.json").read_text())
            self.assertFalse(result["claim_enabled"])
            GATE.verify_bundle(bundle)

    def test_malformed_or_nonzero_observer_is_infrastructure_error(self):
        for stdout, returncode, expected in (
            ("not-json\n", 0, "not exactly one JSON document"),
            ("partial evidence\n", 9, "exited 9"),
        ):
            with self.subTest(returncode=returncode), tempfile.TemporaryDirectory() as temporary:
                status, bundle = self.run_result(
                    Path(temporary), stdout=stdout, returncode=returncode
                )
                self.assertEqual("INFRA_ERROR", status)
                result = json.loads((bundle / "result.json").read_text())
                self.assertFalse(result["claim_enabled"])
                self.assertIn(expected, result["reasons"][0])
                GATE.verify_bundle(bundle)

    def test_timeout_is_infrastructure_error_and_preserves_partial_output(self):
        timeout = subprocess.TimeoutExpired(
            "h2-observer",
            5.0,
            output=b'{"partial":true}\n',
            stderr=b"observer stalled\n",
        )
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            GATE.subprocess, "run", side_effect=timeout
        ):
            status, bundle = GATE.run_bundle(Path(temporary), "h2-observer", 5.0)
            self.assertEqual("INFRA_ERROR", status)
            self.assertEqual('{"partial":true}\n', (bundle / "observer.stdout.json").read_text())
            self.assertEqual("observer stalled\n", (bundle / "observer.stderr.log").read_text())
            self.assertFalse(json.loads((bundle / "result.json").read_text())["claim_enabled"])
            GATE.verify_bundle(bundle)

    def test_dirty_source_is_infra_and_does_not_execute_observer(self):
        dirty = reproducible_provenance()
        repository = dirty["repository"]
        assert isinstance(repository, dict)
        repository["clean"] = False
        dirty["integrity_errors"] = ["repository has tracked or untracked changes"]
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "collect_provenance", return_value=dirty), \
                mock.patch.object(GATE.subprocess, "run") as run:
            status, bundle = GATE.run_bundle(Path(temporary), "h2-observer", 5.0)
            self.assertEqual("INFRA_ERROR", status)
            self.assertFalse(json.loads((bundle / "result.json").read_text())["claim_enabled"])
            GATE.verify_bundle(bundle)
            run.assert_not_called()

    def test_tampering_and_unexpected_artifacts_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, bundle = self.run_result(root)
            original = (bundle / "observer.stdout.json").read_bytes()
            (bundle / "observer.stdout.json").write_text("tampered\n")
            with self.assertRaisesRegex(GATE.InfraError, "SHA-256 mismatch"):
                GATE.verify_bundle(bundle)
            (bundle / "observer.stdout.json").write_bytes(original)
            (bundle / "hidden.log").write_text("unhashed evidence\n")
            with self.assertRaisesRegex(GATE.InfraError, "artifact set mismatch"):
                GATE.verify_bundle(bundle)


if __name__ == "__main__":
    unittest.main()
