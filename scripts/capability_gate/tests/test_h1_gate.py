from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts import h1_gate as GATE


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def valid_documents() -> dict[str, dict[str, object]]:
    def display(name: str) -> dict[str, object]:
        document: dict[str, object] = {
            "schema": 1,
            "type": "display-workload",
            "workload": name,
            "completed": True,
            "in_vm": True,
            "renderer": {
                "name": "infinigpu Vulkan on NVIDIA RTX A5000",
                "class": "hardware",
                "gpu_activity": True,
            },
            "client_received": True,
            "frame": {
                "fresh": True,
                "correct": True,
                "width": 1920,
                "height": 1080,
                "content_id": f"{name}-nonce-1",
                "expected_content_id": f"{name}-nonce-1",
                "sha256": DIGEST_A,
                "expected_sha256": DIGEST_A,
            },
        }
        if name == "kms2d":
            document.update({
                "display_api": "DRM/KMS",
                "atomic_modeset": True,
                "page_flip": True,
            })
        else:
            document.update({"api": "Vulkan", "window_system": "Wayland"})
        if name == "scene3d":
            document["features"] = [
                "indexed-draw",
                "texture-sampling",
                "uniform-buffer",
                "depth-test",
            ]
        return document

    return {
        "kms2d": display("kms2d"),
        "vkcube": display("vkcube"),
        "scene3d": display("scene3d"),
        "wire": {
            "schema": 1,
            "type": "wire-adversarial",
            "workload": "wire",
            "completed": True,
            "corpus_sha256": DIGEST_B,
            "cases_total": 64,
            "cases_rejected": 64,
            "cases_accepted": 0,
            "partial_executions": 0,
            "executor_state_before_sha256": DIGEST_A,
            "executor_state_after_sha256": DIGEST_A,
        },
    }


def clean_provenance() -> dict[str, object]:
    return {
        "schema": 1,
        "repository": {
            "head_sha": "c" * 40,
            "clean": True,
            "cargo_lock_sha256": "d" * 64,
        },
        "integrity_errors": [],
    }


def args_for(output: Path) -> argparse.Namespace:
    return argparse.Namespace(
        output=str(output),
        timeout=5.0,
        command=[f"{name}=probe-{name}" for name in GATE.H1_WORKLOADS],
    )


def successful_runs(documents: dict[str, dict[str, object]]) -> list[GATE.ProbeRun]:
    return [
        GATE.ProbeRun(
            name=name,
            command=f"probe-{name}",
            returncode=0,
            duration_seconds=0.01,
            timed_out=False,
            stdout=json.dumps(documents[name]),
            stderr=f"raw {name} diagnostics\n",
        )
        for name in GATE.H1_WORKLOADS
    ]


class OracleContractTests(unittest.TestCase):
    def test_complete_hardware_client_and_wire_evidence_passes(self):
        verdict = GATE.evaluate_h1(valid_documents())
        self.assertEqual("PASS", verdict.status)
        self.assertEqual(64, verdict.metrics["subgates"]["wire"]["cases_rejected"])
        self.assertTrue(verdict.metrics["subgates"]["scene3d"]["client_received"])

    def test_complete_wrong_frame_is_fail_not_infra(self):
        documents = valid_documents()
        frame = documents["vkcube"]["frame"]
        assert isinstance(frame, dict)
        frame["sha256"] = DIGEST_B
        verdict = GATE.evaluate_h1(documents)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("graphical oracle" in reason for reason in verdict.reasons))

    def test_wire_partial_execution_fails(self):
        documents = valid_documents()
        documents["wire"]["partial_executions"] = 1
        verdict = GATE.evaluate_h1(documents)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("partial execution" in reason for reason in verdict.reasons))

    def test_incomplete_wire_denominator_is_infrastructure_error(self):
        documents = valid_documents()
        documents["wire"]["cases_rejected"] = 63
        with self.assertRaisesRegex(GATE.H1InfraError, "denominator is incomplete"):
            GATE.evaluate_h1(documents)

    def test_probe_parser_rejects_trailing_output(self):
        text = json.dumps(valid_documents()["kms2d"]) + "\nnot-json\n"
        with self.assertRaisesRegex(GATE.H1InfraError, "not exactly one JSON document"):
            GATE.parse_probe_document("kms2d", text)


class H1BundleTests(unittest.TestCase):
    def setUp(self):
        provenance = mock.patch.object(
            GATE, "collect_provenance", return_value=clean_provenance()
        )
        provenance.start()
        self.addCleanup(provenance.stop)

    def test_simulated_complete_run_produces_verifiable_pass_bundle(self):
        documents = valid_documents()
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            GATE, "run_command", side_effect=successful_runs(documents)
        ):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("PASS", status)
            GATE.verify_bundle(bundle)
            result = json.loads((bundle / "result.json").read_text())
            manifest = json.loads((bundle / "manifest.json").read_text())
            self.assertTrue(result["claim_enabled"])
            self.assertEqual(GATE.GATE_ID, manifest["gate_id"])
            self.assertEqual(set(GATE.H1_WORKLOADS), set(manifest["probe_runs"]))
            for name in GATE.H1_WORKLOADS:
                self.assertEqual(
                    f"raw {name} diagnostics\n",
                    (bundle / f"{name}.stderr.log").read_text(),
                )
                self.assertIn(f"{name}.stdout.json", manifest["artifacts"])
                self.assertIn(f"{name}.stderr.log", manifest["artifacts"])
                self.assertIn(f"{name}.run.json", manifest["artifacts"])

    def test_complete_incorrect_evidence_is_closed_fail_bundle(self):
        documents = valid_documents()
        renderer = documents["scene3d"]["renderer"]
        assert isinstance(renderer, dict)
        renderer["class"] = "software"
        renderer["name"] = "llvmpipe"
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            GATE, "run_command", side_effect=successful_runs(documents)
        ):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("FAIL", status)
            GATE.verify_bundle(bundle)
            result = json.loads((bundle / "result.json").read_text())
            self.assertFalse(result["claim_enabled"])
            self.assertTrue(any("hardware renderer" in reason for reason in result["reasons"]))

    def test_timeout_is_infra_and_preserves_partial_raw_output(self):
        timeout = GATE.ProbeRun(
            name="kms2d",
            command="probe-kms2d",
            returncode=None,
            duration_seconds=5.0,
            timed_out=True,
            stdout='{"partial":true}\n',
            stderr="guest stalled\n",
        )
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            GATE, "run_command", return_value=timeout
        ):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("INFRA_ERROR", status)
            self.assertEqual(
                '{"partial":true}\n', (bundle / "kms2d.stdout.json").read_text()
            )
            self.assertEqual("guest stalled\n", (bundle / "kms2d.stderr.log").read_text())
            self.assertFalse(json.loads((bundle / "result.json").read_text())["claim_enabled"])
            GATE.verify_bundle(bundle)

    def test_dirty_source_is_infra_and_executes_no_probe(self):
        dirty = copy.deepcopy(clean_provenance())
        repository = dirty["repository"]
        assert isinstance(repository, dict)
        repository["clean"] = False
        dirty["integrity_errors"] = ["repository has tracked changes"]
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "collect_provenance", return_value=dirty), \
                mock.patch.object(GATE, "run_command") as run:
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("INFRA_ERROR", status)
            run.assert_not_called()
            GATE.verify_bundle(bundle)

    def test_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            GATE, "run_command", side_effect=successful_runs(valid_documents())
        ):
            _, bundle = GATE.run_bundle(args_for(Path(temporary)))
            (bundle / "scene3d.stdout.json").write_text("tampered\n")
            with self.assertRaisesRegex(GATE.H1InfraError, "SHA-256 mismatch"):
                GATE.verify_bundle(bundle)

    def test_unexpected_unhashed_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            GATE, "run_command", side_effect=successful_runs(valid_documents())
        ):
            _, bundle = GATE.run_bundle(args_for(Path(temporary)))
            (bundle / "hidden.log").write_text("unhashed evidence\n")
            with self.assertRaisesRegex(GATE.H1InfraError, "artifact set mismatch"):
                GATE.verify_bundle(bundle)


class CommandContractTests(unittest.TestCase):
    def test_command_set_is_exact(self):
        values = [f"{name}=probe-{name}" for name in GATE.H1_WORKLOADS]
        self.assertEqual(set(GATE.H1_WORKLOADS), set(GATE.parse_commands(values)))
        with self.assertRaisesRegex(GATE.H1InfraError, "command set mismatch"):
            GATE.parse_commands(values[:-1])
        with self.assertRaisesRegex(GATE.H1InfraError, "command set mismatch"):
            GATE.parse_commands(values + ["extra=probe-extra"])


if __name__ == "__main__":
    unittest.main()
