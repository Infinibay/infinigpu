from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts.a5000_gate import a5000_gate as GATE


def telemetry(*, correct: bool = True, cadence_ns: int = 16_666_667) -> str:
    records = [{
        "type": "run",
        "schema": 1,
        "gpu": {
            "vendor": "NVIDIA",
            "model": "RTX A5000",
            "uuid": "GPU-test",
            "renderer": "NVIDIA RTX A5000",
        },
        "mode": {"width": 1920, "height": 1080, "refresh_hz": 60},
        "run_kind": "qualification",
    }]
    for sequence in range(60):
        records.append({
            "type": "vblank",
            "sequence": sequence,
            "timestamp_ns": 1 + sequence * cadence_ns,
        })
        records.append({
            "type": "present",
            "frame_id": sequence,
            "vblank_sequence": sequence,
            "correct": correct,
        })
    records.append({"type": "end", "reason": "completed", "elapsed_ns": 1_000_000_000})
    return "".join(json.dumps(record) + "\n" for record in records)


def args_for(output: Path) -> argparse.Namespace:
    return argparse.Namespace(
        output=str(output),
        run_kind="qualification",
        duration=1,
        timeout=5.0,
        health_timeout=2.0,
        telemetry_command="telemetry-producer",
        health_command=[
            "kernel=kernel-health",
            "validation=validation-health",
            "application=application-health",
        ],
    )


def completed(stdout: str = "", stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["test"], returncode, stdout, stderr)


class EvaluateTests(unittest.TestCase):
    def evaluate(self, text: str, logs: dict[str, str] | None = None):
        if logs is None:
            logs = {"kernel": "ok", "validation": "ok", "application": "ok"}
        with mock.patch.object(GATE, "QUALIFICATION_SECONDS", 1):
            return GATE.evaluate(
                GATE.parse_jsonl(text), logs,
                requested_seconds=1, run_kind="qualification",
            )

    def test_complete_correct_stream_passes(self):
        verdict = self.evaluate(telemetry())
        self.assertEqual("PASS", verdict.status)
        self.assertEqual(60, verdict.metrics["vblank_denominator"])
        self.assertEqual(0, verdict.metrics["missed_vblanks"])

    def test_incorrect_frames_fail(self):
        verdict = self.evaluate(telemetry(correct=False))
        self.assertEqual("FAIL", verdict.status)
        self.assertEqual(60, verdict.metrics["incorrect_frames"])
        self.assertTrue(any("incorrect frame" in reason for reason in verdict.reasons))

    def test_explicit_error_does_not_increment_health_count(self):
        records = GATE.parse_jsonl(telemetry())
        records.insert(-1, {"type": "error", "class": "DEVICE_LOST", "message": "lost"})
        with mock.patch.object(GATE, "QUALIFICATION_SECONDS", 1):
            verdict = GATE.evaluate(
                records,
                {"kernel": "ok", "validation": "ok", "application": "ok"},
                requested_seconds=1,
                run_kind="qualification",
            )
        self.assertEqual("FAIL", verdict.status)
        self.assertEqual(1, verdict.metrics["explicit_errors"])
        self.assertEqual(0, verdict.metrics["health_error_count"])

    def test_implausible_cadence_is_infrastructure_error(self):
        with self.assertRaisesRegex(GATE.InfraError, "cadence"):
            self.evaluate(telemetry(cadence_ns=1_000_000))

    def test_record_after_end_is_infrastructure_error(self):
        text = telemetry() + json.dumps({
            "type": "error", "class": "late", "message": "after end",
        }) + "\n"
        with self.assertRaisesRegex(GATE.InfraError, "final telemetry record"):
            self.evaluate(text)


class BundleVerificationTests(unittest.TestCase):
    def make_bundle(self, root: Path) -> Path:
        bundle = root / "bundle"
        bundle.mkdir()
        GATE._write(bundle / "telemetry.jsonl", b"evidence\n")
        GATE._write_bundle_metadata(
            bundle,
            {"schema": 1, "gate": "test", "artifacts": []},
            "PASS",
            [],
            {"vblank_denominator": 60},
        )
        GATE.verify_bundle(bundle)
        return bundle

    def test_generated_bundle_verifies(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.make_bundle(Path(temporary))

    def test_tampered_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = self.make_bundle(Path(temporary))
            (bundle / "telemetry.jsonl").write_text("tampered\n")
            with self.assertRaisesRegex(GATE.InfraError, "SHA-256 mismatch"):
                GATE.verify_bundle(bundle)

    def test_missing_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = self.make_bundle(Path(temporary))
            (bundle / "telemetry.jsonl").unlink()
            with self.assertRaisesRegex(GATE.InfraError, "artifact set mismatch"):
                GATE.verify_bundle(bundle)

    def test_unexpected_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = self.make_bundle(Path(temporary))
            (bundle / "unhashed.log").write_text("hidden evidence\n")
            with self.assertRaisesRegex(GATE.InfraError, "artifact set mismatch"):
                GATE.verify_bundle(bundle)

    def test_symlink_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = self.make_bundle(root)
            target = root / "replacement"
            target.write_text("evidence\n")
            artifact = bundle / "telemetry.jsonl"
            artifact.unlink()
            artifact.symlink_to(target)
            with self.assertRaisesRegex(GATE.InfraError, "symlink"):
                GATE.verify_bundle(bundle)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.provenance = mock.patch.object(
            GATE,
            "collect_provenance",
            return_value={
                "schema": 1,
                "repository": {
                    "head_sha": "a" * 40,
                    "clean": True,
                    "cargo_lock_sha256": "b" * 64,
                },
                "integrity_errors": [],
            },
        )
        self.provenance.start()
        self.addCleanup(self.provenance.stop)

    def test_run_bundle_passes_only_with_complete_verifiable_metadata(self):
        command_results = [completed(telemetry()), completed("ok"), completed("ok"), completed("ok")]
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "QUALIFICATION_SECONDS", 1), \
                mock.patch.object(GATE, "_run_command", side_effect=command_results):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("PASS", status)
            GATE.verify_bundle(bundle)
            result = json.loads((bundle / "result.json").read_text())
            manifest = json.loads((bundle / "manifest.json").read_text())
            hashes = json.loads((bundle / "sha256sums.json").read_text())
            self.assertEqual("PASS", result["status"])
            self.assertIn("metrics.json", manifest["artifacts"])
            self.assertEqual(set(manifest["artifacts"]) | {"manifest.json"}, set(hashes))

    def test_telemetry_timeout_is_infra_error_and_preserves_partial_output(self):
        timeout = subprocess.TimeoutExpired(
            "telemetry-producer", 5.0,
            output=b'{"type":"run"}\n',
            stderr=b"tracer stalled\n",
        )
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "QUALIFICATION_SECONDS", 1), \
                mock.patch.object(GATE, "_run_command", side_effect=timeout):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("INFRA_ERROR", status)
            self.assertEqual('{"type":"run"}\n', (bundle / "telemetry.jsonl").read_text())
            self.assertEqual("tracer stalled\n", (bundle / "telemetry.stderr.log").read_text())
            self.assertEqual("INFRA_ERROR", json.loads((bundle / "result.json").read_text())["status"])
            GATE.verify_bundle(bundle)

    def test_health_timeout_is_infra_error_and_preserves_partial_output(self):
        timeout = subprocess.TimeoutExpired(
            "kernel-health", 2.0,
            output=b"kernel partial\n",
            stderr=b"monitor stalled\n",
        )
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "QUALIFICATION_SECONDS", 1), \
                mock.patch.object(GATE, "_run_command", side_effect=[completed(telemetry()), timeout]):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("INFRA_ERROR", status)
            self.assertEqual("kernel partial\n", (bundle / "health-kernel.stdout.log").read_text())
            self.assertEqual("monitor stalled\n", (bundle / "health-kernel.stderr.log").read_text())
            self.assertEqual("INFRA_ERROR", json.loads((bundle / "result.json").read_text())["status"])
            GATE.verify_bundle(bundle)

    def test_nonzero_health_command_is_never_pass(self):
        command_results = [completed(telemetry()), completed("bad", "failure", 9)]
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "QUALIFICATION_SECONDS", 1), \
                mock.patch.object(GATE, "_run_command", side_effect=command_results):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("INFRA_ERROR", status)
            self.assertIn("exited 9", json.loads((bundle / "result.json").read_text())["reasons"][0])
            GATE.verify_bundle(bundle)


if __name__ == "__main__":
    unittest.main()
