from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts import security_gate as GATE


def valid_campaign() -> dict[str, object]:
    """Return the smallest complete campaign that honestly satisfies schema 1."""
    return {
        "schema": 1,
        "type": "security-campaign",
        "run_id": "security-run-1",
        "completed": True,
        "platform": {
            "gpu_vendor": "NVIDIA Corporation",
            "gpu_model": "RTX A5000",
            "gpu_uuid": "GPU-00000000-0000-0000-0000-000000000001",
            "driver_version": "550.127.05",
            "physical_gpu_observed": True,
            "mps_enabled": False,
            "vm_count": 2,
            "device_process_count": 2,
            "gpu_context_count": 2,
            "distinct_processes": True,
            "distinct_contexts": True,
        },
        "controls": {
            "abi_fuzz": {
                "completed": True,
                "cases": 2,
                "violations": 0,
                "invalid_cases": 2,
                "rejected_cases": 2,
                "host_crashes": 0,
                "cross_vm_effects": 0,
            },
            "dma_fuzz": {
                "completed": True,
                "cases": 2,
                "violations": 0,
                "invalid_cases": 2,
                "rejected_cases": 2,
                "host_crashes": 0,
                "cross_vm_effects": 0,
            },
            "shader_fuzz": {
                "completed": True,
                "cases": 2,
                "violations": 0,
                "faults_injected": 2,
                "faults_detected": 2,
                "host_crashes": 0,
                "cross_vm_effects": 0,
            },
            "vram_reuse": {
                "completed": True,
                "cases": 2,
                "violations": 0,
                "reuse_cycles": 2,
                "stale_reads": 0,
            },
            "lifecycle": {
                "completed": True,
                "cases": 3,
                "violations": 0,
                "attach_cycles": 1,
                "detach_cycles": 1,
                "restart_cycles": 1,
                "failed_cycles": 0,
            },
            "cross_vm": {
                "completed": True,
                "cases": 2,
                "violations": 0,
                "escape_attempts": 2,
                "unauthorized_successes": 0,
                "peer_corruptions": 0,
            },
            "recovery": {
                "completed": True,
                "cases": 2,
                "violations": 0,
                "faults_injected": 2,
                "faults_detected": 2,
                "false_healthy": 0,
                "incidents": [
                    {
                        "incident_id": "incident-context",
                        "provoking_vm": "vm-a",
                        "contained": True,
                        "detected": True,
                        "automatically_recovered": True,
                        "mttd_ms": 10.0,
                        "mttr_ms": 40.0,
                        "xid_code": None,
                        "reset_scope": "context",
                        "affected_vms": ["vm-a"],
                    },
                    {
                        "incident_id": "incident-device",
                        "provoking_vm": "vm-b",
                        "contained": False,
                        "detected": True,
                        "automatically_recovered": False,
                        "mttd_ms": 20.0,
                        "mttr_ms": 80.0,
                        "xid_code": 79,
                        "reset_scope": "device",
                        "affected_vms": ["vm-a", "vm-b"],
                    },
                ],
            },
            "leaks": {
                "completed": True,
                "cases": 1,
                "violations": 0,
                "baseline": {
                    "vram_bytes": 1048576,
                    "fd_count": 12,
                    "thread_count": 4,
                },
                "final": {
                    "vram_bytes": 1048576,
                    "fd_count": 12,
                    "thread_count": 4,
                },
            },
            "soak": {
                "completed": True,
                "cases": 1,
                "violations": 0,
                "elapsed_seconds": 259200.0,
                "sample_count": 865,
                "max_sample_gap_seconds": 300.0,
                "interruptions": 0,
            },
        },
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


def control(document: dict[str, object], name: str) -> dict[str, object]:
    controls = document["controls"]
    assert isinstance(controls, dict)
    value = controls[name]
    assert isinstance(value, dict)
    return value


class EvaluationTests(unittest.TestCase):
    def test_complete_a5000_campaign_passes_and_publishes_recovery_metrics(self):
        verdict = GATE.evaluate(valid_campaign())

        self.assertEqual("PASS", verdict.status)
        recovery = verdict.metrics["controls"]["recovery"]
        self.assertEqual(1.0, recovery["detection_rate"])
        self.assertEqual(15.0, recovery["mttd_ms_mean"])
        self.assertEqual(60.0, recovery["mttr_ms_mean"])
        self.assertEqual(2, recovery["incidents"][1]["impact_vm_count"])

    def test_complete_observed_violations_fail_without_becoming_infra(self):
        document = valid_campaign()
        platform = document["platform"]
        assert isinstance(platform, dict)
        platform.update({
            "physical_gpu_observed": False,
            "mps_enabled": True,
            "device_process_count": 1,
            "gpu_context_count": 1,
            "distinct_processes": False,
            "distinct_contexts": False,
        })
        control(document, "abi_fuzz")["rejected_cases"] = 1
        control(document, "dma_fuzz")["cross_vm_effects"] = 1
        control(document, "shader_fuzz")["faults_detected"] = 1
        control(document, "vram_reuse")["stale_reads"] = 1
        control(document, "lifecycle")["failed_cycles"] = 1
        control(document, "cross_vm")["unauthorized_successes"] = 1
        control(document, "recovery")["false_healthy"] = 1
        leaks = control(document, "leaks")
        final = leaks["final"]
        assert isinstance(final, dict)
        final["fd_count"] = 13
        soak = control(document, "soak")
        soak.update({
            "elapsed_seconds": GATE.MIN_SOAK_SECONDS - 1,
            "sample_count": 1,
            "max_sample_gap_seconds": GATE.MAX_SOAK_SAMPLE_GAP_SECONDS + 1,
            "interruptions": 1,
        })

        verdict = GATE.evaluate(document)

        self.assertEqual("FAIL", verdict.status)
        reason_text = "\n".join(verdict.reasons)
        for fragment in (
            "physical GPU",
            "MPS",
            "process isolation",
            "context isolation",
            "abi_fuzz rejected",
            "dma_fuzz affected a peer VM",
            "shader_fuzz detected",
            "stale cross-allocation",
            "failed cycle",
            "unauthorized success",
            "falsely healthy",
            "fd_count delta",
            "below required",
            "sample gap",
            "samples",
            "interruption",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, reason_text)

    def test_incomplete_or_internally_inconsistent_evidence_is_infra_error(self):
        mutations: list[tuple[str, callable]] = [
            ("missing control", lambda doc: doc["controls"].pop("dma_fuzz")),
            ("unfinished control", lambda doc: control(doc, "abi_fuzz").update(completed=False)),
            ("bad denominator", lambda doc: control(doc, "abi_fuzz").update(invalid_cases=3)),
            ("incident count", lambda doc: control(doc, "recovery")["incidents"].pop()),
            ("detection disagreement", lambda doc: control(doc, "recovery").update(faults_detected=1)),
            ("unsafe reset scope", lambda doc: control(doc, "recovery")["incidents"][0].update(reset_scope="host")),
            ("duplicate incident", lambda doc: control(doc, "recovery")["incidents"][1].update(incident_id="incident-context")),
        ]
        for label, mutate in mutations:
            with self.subTest(label=label):
                document = valid_campaign()
                mutate(document)
                with self.assertRaises(GATE.InfraError):
                    GATE.evaluate(document)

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
        stderr: str = "observer raw stderr\n",
        returncode: int = 0,
    ) -> tuple[str, Path]:
        if stdout is None:
            stdout = json.dumps(valid_campaign()) + "\n"
        completed = subprocess.CompletedProcess(
            ["security-observer"], returncode, stdout, stderr
        )
        with mock.patch.object(GATE.subprocess, "run", return_value=completed) as run:
            result = GATE.run_bundle(output, ["security-observer", "--campaign"], 5.0)
        run.assert_called_once()
        self.assertEqual(False, run.call_args.kwargs["shell"])
        return result

    def test_pass_preserves_raw_evidence_and_produces_closed_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            status, bundle = self.run_result(Path(temporary))

            self.assertEqual("PASS", status)
            GATE.verify_bundle(bundle)
            result = json.loads((bundle / "result.json").read_text())
            manifest = json.loads((bundle / "manifest.json").read_text())
            self.assertTrue(result["claim_enabled"])
            self.assertFalse(result["physical_isolation_claimed"])
            self.assertEqual(GATE.GATE_ID, manifest["gate_id"])
            self.assertEqual(
                ["security-observer", "--campaign"], manifest["command_argv"]
            )
            self.assertEqual(
                "observer raw stderr\n", (bundle / "observer.stderr.log").read_text()
            )

    def test_complete_failed_campaign_disables_claim(self):
        document = valid_campaign()
        control(document, "soak")["elapsed_seconds"] = 3600.0
        control(document, "soak")["sample_count"] = 13
        with tempfile.TemporaryDirectory() as temporary:
            status, bundle = self.run_result(
                Path(temporary), stdout=json.dumps(document) + "\n"
            )

            self.assertEqual("FAIL", status)
            result = json.loads((bundle / "result.json").read_text())
            self.assertFalse(result["claim_enabled"])
            self.assertIn("below required", result["reasons"][0])
            GATE.verify_bundle(bundle)

    def test_malformed_nonzero_and_timeout_observers_are_infra_error(self):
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

        timeout = subprocess.TimeoutExpired(
            ["security-observer"],
            5.0,
            output=b'{"partial":true}\n',
            stderr=b"observer stalled\n",
        )
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            GATE.subprocess, "run", side_effect=timeout
        ):
            status, bundle = GATE.run_bundle(
                Path(temporary), ["security-observer"], 5.0
            )
            self.assertEqual("INFRA_ERROR", status)
            self.assertEqual(
                '{"partial":true}\n', (bundle / "observer.stdout.json").read_text()
            )
            self.assertEqual(
                "observer stalled\n", (bundle / "observer.stderr.log").read_text()
            )
            GATE.verify_bundle(bundle)

    def test_dirty_source_and_invalid_command_fail_before_observer_execution(self):
        dirty = reproducible_provenance()
        repository = dirty["repository"]
        assert isinstance(repository, dict)
        repository["clean"] = False
        dirty["integrity_errors"] = ["repository has tracked or untracked changes"]
        scenarios = (
            (dirty, ["security-observer"], "clean reproducible commit"),
            (reproducible_provenance(), [], "argv must contain"),
            (reproducible_provenance(), ["security-observer", ""], "argv must contain"),
        )
        for provenance, command, expected in scenarios:
            with self.subTest(command=command), tempfile.TemporaryDirectory() as temporary, \
                    mock.patch.object(GATE, "collect_provenance", return_value=provenance), \
                    mock.patch.object(GATE.subprocess, "run") as run:
                status, bundle = GATE.run_bundle(Path(temporary), command, 5.0)
                self.assertEqual("INFRA_ERROR", status)
                result = json.loads((bundle / "result.json").read_text())
                self.assertIn(expected, result["reasons"][0])
                self.assertFalse(result["claim_enabled"])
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
            (bundle / "unhashed.log").write_text("unhashed evidence\n")
            with self.assertRaisesRegex(GATE.InfraError, "artifact set mismatch"):
                GATE.verify_bundle(bundle)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, bundle = self.run_result(root)
            artifact = bundle / "observer.stdout.json"
            target = root / "external.json"
            target.write_bytes(artifact.read_bytes())
            artifact.unlink()
            artifact.symlink_to(target)
            with self.assertRaisesRegex(GATE.InfraError, "symlink"):
                GATE.verify_bundle(bundle)


if __name__ == "__main__":
    unittest.main()
