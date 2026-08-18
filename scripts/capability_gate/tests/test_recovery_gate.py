from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from scripts import recovery_gate as GATE


def negative_evidence(index: int, base_ns: int) -> dict[str, object]:
    old_generation = index * 2 + 1
    new_generation = old_generation + 1
    return {
        "generation": {"before": old_generation, "after": new_generation},
        "quarantine": {
            "submit_attempted": True,
            "submit_accepted": False,
            "ready_ns": base_ns + 75_000_000,
        },
        "stale_attempts": [
            {"kind": kind, "generation": old_generation, "accepted": False}
            for kind in sorted(GATE.STALE_EVENT_KINDS)
        ],
        "resources_after_reset": {
            "tickets": 0,
            "vram_bytes": 0,
            "contexts": 0,
            "scanouts": 0,
            "targets": 0,
        },
        "identity_pairs": {
            kind: {"before": f"old-{kind}-{index}", "after": f"new-{kind}-{index}"}
            for kind in GATE.NON_REUSED_IDENTITIES
        },
        "first_frame": {
            "generation": new_generation,
            "timestamp_ns": base_ns + 70_000_000,
            "complete": True,
            "fresh": True,
        },
    }


def valid_campaign() -> dict[str, object]:
    """Return a complete reset/death/reconnect physical recovery campaign."""
    campaign: dict[str, object] = {
        "schema": 2,
        "type": "recovery-campaign",
        "run_id": "recovery-run-1",
        "completed": True,
        "platform": {
            "gpu_vendor": "NVIDIA Corporation",
            "gpu_model": "RTX A5000",
            "gpu_uuid": "GPU-00000000-0000-0000-0000-000000000001",
            "driver_version": "550.127.05",
            "operating_system": "Linux 6.8",
            "hypervisor": "QEMU-KVM 8.2",
            "physical_gpu_observed": True,
            "vm_ids": ["vm-a", "vm-b"],
        },
        "fault_catalog": [
            {
                "fault_id": "fault-context-a",
                "target_vm": "vm-a",
                "fault_type": "device-reset",
                "expected_contained": True,
            },
            {
                "fault_id": "fault-context-b",
                "target_vm": "vm-b",
                "fault_type": "qemu-mid-protocol-death",
                "expected_contained": True,
            },
        ],
        "observations": [
            {
                "run_id": "recovery-run-1",
                "fault_id": "fault-context-a",
                "target_vm": "vm-a",
                "fault_type": "device-reset",
                "executed": True,
                "injection_ns": 1_000_000_000,
                "detected": True,
                "detection_ns": 1_010_000_000,
                "detector": "broker-heartbeat",
                "contained": True,
                "automatically_recovered": True,
                "recovery_ns": 1_050_000_000,
                "affected_vms": ["vm-a"],
                "recovered_vms": ["vm-a"],
                "health_trace": [
                    {"timestamp_ns": 990_000_000, "state": "healthy"},
                    {"timestamp_ns": 1_005_000_000, "state": "unhealthy"},
                    {"timestamp_ns": 1_020_000_000, "state": "recovering"},
                    {"timestamp_ns": 1_060_000_000, "state": "healthy"},
                ],
            },
            {
                "run_id": "recovery-run-1",
                "fault_id": "fault-context-b",
                "target_vm": "vm-b",
                "fault_type": "qemu-mid-protocol-death",
                "executed": True,
                "injection_ns": 2_000_000_000,
                "detected": True,
                "detection_ns": 2_020_000_000,
                "detector": "fence-watchdog",
                "contained": True,
                "automatically_recovered": True,
                "recovery_ns": 2_080_000_000,
                "affected_vms": ["vm-b"],
                "recovered_vms": ["vm-b"],
                "health_trace": [
                    {"timestamp_ns": 1_990_000_000, "state": "healthy"},
                    {"timestamp_ns": 2_010_000_000, "state": "unhealthy"},
                    {"timestamp_ns": 2_040_000_000, "state": "recovering"},
                    {"timestamp_ns": 2_090_000_000, "state": "healthy"},
                ],
            },
        ],
    }
    catalog = campaign["fault_catalog"]
    assert isinstance(catalog, list)
    catalog.append({
        "fault_id": "fault-reconnect-a",
        "target_vm": "vm-a",
        "fault_type": "reconnect",
        "expected_contained": True,
    })
    raw_observations = campaign["observations"]
    assert isinstance(raw_observations, list)
    third = copy.deepcopy(raw_observations[1])
    assert isinstance(third, dict)
    third.update({
        "fault_id": "fault-reconnect-a",
        "target_vm": "vm-a",
        "fault_type": "reconnect",
        "injection_ns": 3_000_000_000,
        "detection_ns": 3_020_000_000,
        "recovery_ns": 3_080_000_000,
        "affected_vms": ["vm-a"],
        "recovered_vms": ["vm-a"],
        "health_trace": [
            {"timestamp_ns": 2_990_000_000, "state": "healthy"},
            {"timestamp_ns": 3_010_000_000, "state": "unhealthy"},
            {"timestamp_ns": 3_040_000_000, "state": "recovering"},
            {"timestamp_ns": 3_090_000_000, "state": "healthy"},
        ],
    })
    raw_observations.append(third)
    for index, observation in enumerate(raw_observations):
        assert isinstance(observation, dict)
        injection_ns = observation["injection_ns"]
        assert isinstance(injection_ns, int)
        observation["negative_evidence"] = negative_evidence(index, injection_ns)
    return campaign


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


def observations(document: dict[str, object]) -> list[dict[str, object]]:
    value = document["observations"]
    assert isinstance(value, list)
    return value  # type: ignore[return-value]


class EvaluationTests(unittest.TestCase):
    def test_complete_campaign_passes_and_derives_metrics(self):
        verdict = GATE.evaluate(valid_campaign())

        self.assertEqual("PASS", verdict.status)
        summary = verdict.metrics["summary"]
        self.assertEqual(1.0, summary["detection_rate"])
        self.assertAlmostEqual(50.0 / 3.0, summary["mttd_ms_mean"])
        self.assertEqual(20.0, summary["mttd_ms_max"])
        self.assertAlmostEqual(160.0 / 3.0, summary["mttr_ms_mean"])
        self.assertEqual(60.0, summary["mttr_ms_max"])
        self.assertEqual(1, summary["maximum_blast_radius_vm_count"])
        self.assertEqual(0.5, summary["maximum_blast_radius_fraction"])

    def test_omitted_duplicate_and_partial_fault_evidence_is_infra_error(self):
        mutations = (
            ("omitted observation", lambda doc: observations(doc).pop()),
            (
                "undeclared fault",
                lambda doc: observations(doc)[0].update(fault_id="not-in-catalog"),
            ),
            (
                "duplicate observation",
                lambda doc: observations(doc)[1].update(fault_id="fault-context-a"),
            ),
            (
                "not executed",
                lambda doc: observations(doc)[0].update(executed=False),
            ),
            (
                "partial timestamp",
                lambda doc: observations(doc)[0].update(detection_ns=None),
            ),
            (
                "wrong run",
                lambda doc: observations(doc)[0].update(run_id="another-run"),
            ),
        )
        for label, mutate in mutations:
            with self.subTest(label=label):
                document = valid_campaign()
                mutate(document)
                with self.assertRaises(GATE.InfraError):
                    GATE.evaluate(document)

    def test_missed_detection_false_healthy_and_failed_recovery_are_fail(self):
        scenarios: list[tuple[str, callable, str]] = [
            (
                "missed detection",
                lambda observation: observation.update(
                    detected=False,
                    detection_ns=None,
                    detector=None,
                    automatically_recovered=False,
                    recovery_ns=None,
                    recovered_vms=[],
                ),
                "was not detected",
            ),
            (
                "false healthy",
                lambda observation: observation["health_trace"].insert(
                    1, {"timestamp_ns": 1_001_000_000, "state": "healthy"}
                ),
                "falsely healthy",
            ),
            (
                "not automatically recovered",
                lambda observation: observation.update(
                    automatically_recovered=False,
                    recovery_ns=None,
                    recovered_vms=[],
                ),
                "did not recover automatically",
            ),
        ]
        for label, mutate, expected in scenarios:
            with self.subTest(label=label):
                document = valid_campaign()
                first = observations(document)[0]
                mutate(first)
                verdict = GATE.evaluate(document)
                self.assertEqual("FAIL", verdict.status)
                self.assertIn(expected, "\n".join(verdict.reasons))

    def test_missing_or_legacy_negative_evidence_is_infra_error(self):
        missing = valid_campaign()
        observations(missing)[0].pop("negative_evidence")
        with self.assertRaisesRegex(GATE.InfraError, "negative_evidence"):
            GATE.evaluate(missing)

        legacy = valid_campaign()
        legacy["schema"] = 1
        with self.assertRaisesRegex(GATE.InfraError, "document.schema must be 2"):
            GATE.evaluate(legacy)

        missing_scenario = valid_campaign()
        catalog = missing_scenario["fault_catalog"]
        assert isinstance(catalog, list)
        catalog.pop()
        observations(missing_scenario).pop()
        with self.assertRaisesRegex(GATE.InfraError, "must cover reset"):
            GATE.evaluate(missing_scenario)

    def test_complete_negative_recovery_violations_are_fail(self):
        scenarios: list[tuple[str, callable, str]] = [
            (
                "generation did not advance",
                lambda evidence: evidence["generation"].update(after=1),
                "did not advance",
            ),
            (
                "submit accepted in quarantine",
                lambda evidence: evidence["quarantine"].update(submit_accepted=True),
                "accepted a submit during quarantine",
            ),
            (
                "stale completion accepted",
                lambda evidence: next(
                    item for item in evidence["stale_attempts"]
                    if item["kind"] == "completion"
                ).update(accepted=True),
                "accepted stale completion",
            ),
            (
                "context retained",
                lambda evidence: evidence["resources_after_reset"].update(contexts=1),
                "retained contexts",
            ),
            (
                "IOVA reused",
                lambda evidence: evidence["identity_pairs"]["iova"].update(
                    after=evidence["identity_pairs"]["iova"]["before"]
                ),
                "reused iova",
            ),
            (
                "ready before fresh frame",
                lambda evidence: evidence["quarantine"].update(
                    ready_ns=evidence["first_frame"]["timestamp_ns"] - 1
                ),
                "became ready before",
            ),
            (
                "stale first frame",
                lambda evidence: evidence["first_frame"].update(fresh=False),
                "frame was stale",
            ),
        ]
        for label, mutate, expected in scenarios:
            with self.subTest(label=label):
                document = valid_campaign()
                evidence = observations(document)[0]["negative_evidence"]
                assert isinstance(evidence, dict)
                mutate(evidence)
                verdict = GATE.evaluate(document)
                self.assertEqual("FAIL", verdict.status)
                self.assertIn(expected, "\n".join(verdict.reasons))

    def test_global_reset_neighbor_impact_is_no_go_for_strong_isolation(self):
        document = valid_campaign()
        first = observations(document)[0]
        first["affected_vms"] = ["vm-a", "vm-b"]
        first["recovered_vms"] = ["vm-a", "vm-b"]

        verdict = GATE.evaluate(document)

        self.assertEqual("FAIL", verdict.status)
        self.assertEqual(
            "NO-GO", verdict.metrics["summary"]["strong_isolation_assessment"]
        )
        self.assertIn("NO-GO for strong isolation", "\n".join(verdict.reasons))

    def test_metrics_are_derived_instead_of_accepting_observer_aggregates(self):
        document = valid_campaign()
        document["summary"] = {
            "detection_rate": 0.0,
            "mttd_ms_mean": 999999,
            "mttr_ms_mean": 999999,
            "maximum_blast_radius_vm_count": 99,
        }

        verdict = GATE.evaluate(document)

        self.assertEqual("PASS", verdict.status)
        self.assertEqual(1.0, verdict.metrics["summary"]["detection_rate"])
        self.assertAlmostEqual(
            50.0 / 3.0, verdict.metrics["summary"]["mttd_ms_mean"]
        )

    def test_parser_rejects_empty_non_object_and_trailing_output(self):
        for stdout in ("", "[]\n", json.dumps(valid_campaign()) + "\ndebug\n"):
            with self.subTest(stdout=stdout[:16]), self.assertRaises(GATE.InfraError):
                GATE.parse_document(stdout)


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
        stderr: str = "recovery observer stderr\n",
        returncode: int = 0,
    ) -> tuple[str, Path]:
        if stdout is None:
            stdout = json.dumps(valid_campaign()) + "\n"
        completed = subprocess.CompletedProcess(
            ["recovery-observer"], returncode, stdout, stderr
        )
        with mock.patch.object(GATE.subprocess, "run", return_value=completed) as run:
            result = GATE.run_bundle(
                output, ["recovery-observer", "--inject-all"], 5.0
            )
        run.assert_called_once()
        self.assertFalse(run.call_args.kwargs["shell"])
        return result

    def test_pass_preserves_raw_evidence_and_closes_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            status, bundle = self.run_result(Path(temporary))

            self.assertEqual("PASS", status)
            GATE.verify_bundle(bundle)
            result = json.loads((bundle / "result.json").read_text())
            metrics = json.loads((bundle / "metrics.json").read_text())
            manifest = json.loads((bundle / "manifest.json").read_text())
            self.assertTrue(result["claim_enabled"])
            self.assertEqual(GATE.GATE_ID, manifest["gate_id"])
            self.assertEqual(1.0, metrics["summary"]["detection_rate"])
            self.assertEqual(
                "recovery observer stderr\n",
                (bundle / "observer.stderr.log").read_text(),
            )

    def test_complete_failed_campaign_disables_claim(self):
        document = valid_campaign()
        observations(document)[0]["automatically_recovered"] = False
        observations(document)[0]["recovery_ns"] = None
        observations(document)[0]["recovered_vms"] = []
        with tempfile.TemporaryDirectory() as temporary:
            status, bundle = self.run_result(
                Path(temporary), stdout=json.dumps(document) + "\n"
            )

            self.assertEqual("FAIL", status)
            result = json.loads((bundle / "result.json").read_text())
            self.assertFalse(result["claim_enabled"])
            self.assertIn("did not recover automatically", "\n".join(result["reasons"]))
            GATE.verify_bundle(bundle)

    def test_malformed_nonzero_timeout_and_dirty_source_are_infra_error(self):
        scenarios = (
            ("not-json\n", 0, "not exactly one JSON document"),
            ("partial\n", 9, "exited 9"),
        )
        for stdout, returncode, expected in scenarios:
            with self.subTest(returncode=returncode), tempfile.TemporaryDirectory() as temporary:
                status, bundle = self.run_result(
                    Path(temporary), stdout=stdout, returncode=returncode
                )
                self.assertEqual("INFRA_ERROR", status)
                result = json.loads((bundle / "result.json").read_text())
                self.assertIn(expected, result["reasons"][0])
                GATE.verify_bundle(bundle)

        timeout = subprocess.TimeoutExpired(
            ["recovery-observer"],
            5.0,
            output=b'{"partial":true}\n',
            stderr=b"observer stalled\n",
        )
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            GATE.subprocess, "run", side_effect=timeout
        ):
            status, bundle = GATE.run_bundle(
                Path(temporary), ["recovery-observer"], 5.0
            )
            self.assertEqual("INFRA_ERROR", status)
            self.assertEqual(
                '{"partial":true}\n', (bundle / "observer.stdout.json").read_text()
            )
            GATE.verify_bundle(bundle)

        dirty = reproducible_provenance()
        repository = dirty["repository"]
        assert isinstance(repository, dict)
        repository["clean"] = False
        dirty["integrity_errors"] = ["repository has tracked or untracked changes"]
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            GATE, "collect_provenance", return_value=dirty
        ), mock.patch.object(GATE.subprocess, "run") as run:
            status, bundle = GATE.run_bundle(
                Path(temporary), ["recovery-observer"], 5.0
            )
            self.assertEqual("INFRA_ERROR", status)
            run.assert_not_called()
            GATE.verify_bundle(bundle)

    def test_tampering_unexpected_files_and_symlinks_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, bundle = self.run_result(root)
            artifact = bundle / "observer.stdout.json"
            original = artifact.read_bytes()
            artifact.write_text("tampered\n")
            with self.assertRaisesRegex(GATE.InfraError, "SHA-256 mismatch"):
                GATE.verify_bundle(bundle)

            artifact.write_bytes(original)
            (bundle / "unhashed.log").write_text("unhashed\n")
            with self.assertRaisesRegex(GATE.InfraError, "artifact set mismatch"):
                GATE.verify_bundle(bundle)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, bundle = self.run_result(root)
            artifact = bundle / "observer.stdout.json"
            target = root / "outside.json"
            target.write_bytes(artifact.read_bytes())
            artifact.unlink()
            artifact.symlink_to(target)
            with self.assertRaisesRegex(GATE.InfraError, "symlink"):
                GATE.verify_bundle(bundle)


if __name__ == "__main__":
    unittest.main()
