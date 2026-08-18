from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts import h1_kms2d_probe as PROBE
from scripts.kms_oracle import evaluate_h1


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def make_bundle(root: Path) -> Path:
    bundle = root / "guest-kms-pixel-run"
    bundle.mkdir()
    pixels = bytes((0, 0, 0, 255, 255, 255, 20, 40, 80, 5, 10, 15))
    (bundle / "decoded.ppm").write_bytes(b"P6\n2 2\n255\n" + pixels)
    frame_digest = sha256(bundle / "decoded.ppm")
    run_id = "physical-run-20260101T000000Z"
    write_json(
        bundle / PROBE.OBSERVATION_ARTIFACT,
        {
            "schema": 1,
            "type": PROBE.OBSERVATION_TYPE,
            "completed": True,
            "run_id": run_id,
            "renderer": {
                "name": "infinigpu Vulkan on NVIDIA RTX A5000",
                "class": "hardware",
                "gpu_activity": True,
                "activity_run_id": run_id,
            },
            "display": {
                "api": "DRM/KMS",
                "atomic_modeset": True,
                "page_flip": True,
                "run_id": run_id,
            },
            "client": {"received": True, "run_id": run_id},
            "frame": {
                "artifact": "decoded.ppm",
                "run_id": run_id,
                "fresh": True,
                "correct": True,
                "width": 2,
                "height": 2,
                "content_id": "kms2d-challenge-7",
                "expected_content_id": "kms2d-challenge-7",
                "sha256": frame_digest,
                "expected_sha256": frame_digest,
            },
        },
    )
    write_json(
        bundle / "result.json",
        {
            "schema": 1,
            "gate": PROBE.LEGACY_GATE,
            "status": "PASS",
            "reasons": [],
            "metrics": {
                "attempts_total": 1,
                "attempts_completed": 1,
                "qemu_exit_status": 0,
                "capture_exit_status": 0,
                "present_records": 3,
                "captured_frames": 10,
                "captured_keyframes": 1,
                "stream_dimensions": [2, 2],
            },
        },
    )
    artifacts = sorted(
        path.relative_to(bundle).as_posix()
        for path in bundle.rglob("*")
        if path.is_file()
    )
    write_json(
        bundle / "manifest.json",
        {
            "schema": 1,
            "gate": PROBE.LEGACY_GATE,
            "attempts_total": 1,
            "attempts_completed": 1,
            "artifacts": artifacts,
            "sha256": {name: sha256(bundle / name) for name in artifacts},
        },
    )
    return bundle


def h1_companions() -> dict[str, dict[str, object]]:
    def display(name: str) -> dict[str, object]:
        value: dict[str, object] = {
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
                "width": 2,
                "height": 2,
                "content_id": name,
                "expected_content_id": name,
                "sha256": DIGEST_A,
                "expected_sha256": DIGEST_A,
            },
            "api": "Vulkan",
            "window_system": "Wayland",
        }
        if name == "scene3d":
            value["features"] = [
                "indexed-draw",
                "texture-sampling",
                "uniform-buffer",
                "depth-test",
            ]
        return value

    return {
        "vkcube": display("vkcube"),
        "scene3d": display("scene3d"),
        "wire": {
            "schema": 1,
            "type": "wire-adversarial",
            "workload": "wire",
            "completed": True,
            "corpus_sha256": DIGEST_B,
            "cases_total": 1,
            "cases_rejected": 1,
            "cases_accepted": 0,
            "partial_executions": 0,
            "executor_state_before_sha256": DIGEST_A,
            "executor_state_after_sha256": DIGEST_A,
        },
    }


class Kms2dProbeTests(unittest.TestCase):
    def test_complete_closed_bundle_emits_valid_h1_document(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary))
            document = PROBE.adapt_bundle(bundle)
            documents = {"kms2d": document, **h1_companions()}
            self.assertEqual("PASS", evaluate_h1(documents).status)
            self.assertEqual("DRM/KMS", document["display_api"])
            self.assertEqual(sha256(bundle / "decoded.ppm"), document["frame"]["sha256"])

            command = [sys.executable, str(PROBE.__file__), "--bundle", str(bundle)]
            result = subprocess.run(command, text=True, capture_output=True, check=False)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(document, json.loads(result.stdout))

    def test_missing_explicit_observation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary))
            (bundle / PROBE.OBSERVATION_ARTIFACT).unlink()
            manifest = json.loads((bundle / "manifest.json").read_text())
            manifest["artifacts"].remove(PROBE.OBSERVATION_ARTIFACT)
            del manifest["sha256"][PROBE.OBSERVATION_ARTIFACT]
            write_json(bundle / "manifest.json", manifest)
            with self.assertRaisesRegex(PROBE.Kms2dProbeError, "lacks required"):
                PROBE.adapt_bundle(bundle)

    def test_tampered_hashed_frame_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary))
            (bundle / "decoded.ppm").write_bytes(b"tampered")
            with self.assertRaisesRegex(PROBE.Kms2dProbeError, "SHA-256 mismatch"):
                PROBE.adapt_bundle(bundle)

    def test_gpu_activity_from_another_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary))
            observation_path = bundle / PROBE.OBSERVATION_ARTIFACT
            observation = json.loads(observation_path.read_text())
            observation["renderer"]["activity_run_id"] = "different-run"
            write_json(observation_path, observation)
            manifest = json.loads((bundle / "manifest.json").read_text())
            manifest["sha256"][PROBE.OBSERVATION_ARTIFACT] = sha256(observation_path)
            write_json(bundle / "manifest.json", manifest)
            with self.assertRaisesRegex(PROBE.Kms2dProbeError, "different run"):
                PROBE.adapt_bundle(bundle)

    def test_cli_rejection_has_no_json_stdout(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary))
            (bundle / "decoded.ppm").write_bytes(b"tampered")
            command = [sys.executable, str(PROBE.__file__), "--bundle", str(bundle)]
            result = subprocess.run(command, text=True, capture_output=True, check=False)
            self.assertEqual(2, result.returncode)
            self.assertEqual("", result.stdout)
            self.assertIn("evidence rejected", result.stderr)


if __name__ == "__main__":
    unittest.main()
