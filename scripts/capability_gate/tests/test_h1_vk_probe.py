from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts import h1_vk_probe as PROBE
from scripts.kms_oracle import evaluate_h1


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def refresh_artifact_hash(bundle: Path, artifact: str) -> None:
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sha256"][artifact] = sha256(bundle / artifact)
    write_json(manifest_path, manifest)


def make_bundle(root: Path, workload: str) -> Path:
    bundle = root / f"{workload}-physical-run"
    bundle.mkdir()
    pixels = bytes((0, 0, 0, 255, 255, 255, 20, 40, 80, 5, 10, 15))
    (bundle / "decoded.ppm").write_bytes(b"P6\n2 2\n255\n" + pixels)
    frame_digest = sha256(bundle / "decoded.ppm")
    run_id = f"{workload}-run-20260101T000000Z"
    observation: dict[str, object] = {
        "schema": 1,
        "type": PROBE.OBSERVATION_TYPE,
        "workload": workload,
        "completed": True,
        "run_id": run_id,
        "vm": {"in_vm": True, "run_id": run_id},
        "wsi": {"api": "Vulkan", "window_system": "Wayland", "run_id": run_id},
        "renderer": {
            "name": "infinigpu Vulkan on NVIDIA RTX A5000",
            "class": "hardware",
            "gpu_activity": True,
            "activity_run_id": run_id,
        },
        "client": {"received": True, "run_id": run_id},
        "frame": {
            "artifact": "decoded.ppm",
            "run_id": run_id,
            "fresh": True,
            "correct": True,
            "width": 2,
            "height": 2,
            "content_id": f"{workload}-challenge-7",
            "expected_content_id": f"{workload}-challenge-7",
            "sha256": frame_digest,
            "expected_sha256": frame_digest,
        },
    }
    if workload == "scene3d":
        features = sorted(PROBE.H1_REQUIRED_SCENE_FEATURES)
        observation["features"] = features
        observation["feature_evidence"] = {
            feature: {"exercised": True, "run_id": run_id} for feature in features
        }
    write_json(bundle / PROBE.OBSERVATION_ARTIFACT, observation)

    artifacts = sorted(
        path.relative_to(bundle).as_posix()
        for path in bundle.rglob("*")
        if path.is_file()
    )
    write_json(
        bundle / "manifest.json",
        {
            "schema": 1,
            "gate": PROBE.BUNDLE_GATE,
            "workload": workload,
            "attempts_total": 1,
            "attempts_completed": 1,
            "artifacts": artifacts,
            "sha256": {name: sha256(bundle / name) for name in artifacts},
        },
    )
    return bundle


def h1_kms2d() -> dict[str, object]:
    return {
        "schema": 1,
        "type": "display-workload",
        "workload": "kms2d",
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
            "content_id": "kms2d",
            "expected_content_id": "kms2d",
            "sha256": DIGEST_A,
            "expected_sha256": DIGEST_A,
        },
        "display_api": "DRM/KMS",
        "atomic_modeset": True,
        "page_flip": True,
    }


def h1_wire() -> dict[str, object]:
    return {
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
    }


class VkProbeTests(unittest.TestCase):
    def test_complete_vkcube_and_scene3d_bundles_emit_valid_h1_documents(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            vkcube_bundle = make_bundle(root, "vkcube")
            scene_bundle = make_bundle(root, "scene3d")
            vkcube = PROBE.adapt_bundle(vkcube_bundle, "vkcube")
            scene3d = PROBE.adapt_bundle(scene_bundle, "scene3d")

            verdict = evaluate_h1(
                {
                    "kms2d": h1_kms2d(),
                    "vkcube": vkcube,
                    "scene3d": scene3d,
                    "wire": h1_wire(),
                }
            )
            self.assertEqual("PASS", verdict.status)
            self.assertEqual("Vulkan", vkcube["api"])
            self.assertEqual("Wayland", scene3d["window_system"])
            self.assertEqual(
                PROBE.H1_REQUIRED_SCENE_FEATURES,
                set(scene3d["features"]),
            )

            command = [
                sys.executable,
                str(PROBE.__file__),
                "--bundle",
                str(scene_bundle),
                "--workload",
                "scene3d",
            ]
            result = subprocess.run(command, text=True, capture_output=True, check=False)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(scene3d, json.loads(result.stdout))

    def test_missing_explicit_observation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary), "vkcube")
            (bundle / PROBE.OBSERVATION_ARTIFACT).unlink()
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            manifest["artifacts"].remove(PROBE.OBSERVATION_ARTIFACT)
            del manifest["sha256"][PROBE.OBSERVATION_ARTIFACT]
            write_json(bundle / "manifest.json", manifest)
            with self.assertRaisesRegex(PROBE.VkProbeError, "lacks required"):
                PROBE.adapt_bundle(bundle, "vkcube")

    def test_software_renderer_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary), "vkcube")
            observation_path = bundle / PROBE.OBSERVATION_ARTIFACT
            observation = json.loads(observation_path.read_text(encoding="utf-8"))
            observation["renderer"]["name"] = "llvmpipe (LLVM 18.1.8)"
            write_json(observation_path, observation)
            refresh_artifact_hash(bundle, PROBE.OBSERVATION_ARTIFACT)
            with self.assertRaisesRegex(PROBE.VkProbeError, "hardware renderer"):
                PROBE.adapt_bundle(bundle, "vkcube")

    def test_gpu_activity_from_another_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary), "vkcube")
            observation_path = bundle / PROBE.OBSERVATION_ARTIFACT
            observation = json.loads(observation_path.read_text(encoding="utf-8"))
            observation["renderer"]["activity_run_id"] = "different-run"
            write_json(observation_path, observation)
            refresh_artifact_hash(bundle, PROBE.OBSERVATION_ARTIFACT)
            with self.assertRaisesRegex(PROBE.VkProbeError, "different run"):
                PROBE.adapt_bundle(bundle, "vkcube")

    def test_tampered_hashed_frame_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary), "scene3d")
            (bundle / "decoded.ppm").write_bytes(b"tampered")
            with self.assertRaisesRegex(PROBE.VkProbeError, "SHA-256 mismatch"):
                PROBE.adapt_bundle(bundle, "scene3d")

    def test_scene3d_with_incomplete_feature_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary), "scene3d")
            observation_path = bundle / PROBE.OBSERVATION_ARTIFACT
            observation = json.loads(observation_path.read_text(encoding="utf-8"))
            del observation["feature_evidence"]["depth-test"]
            write_json(observation_path, observation)
            refresh_artifact_hash(bundle, PROBE.OBSERVATION_ARTIFACT)
            with self.assertRaisesRegex(PROBE.VkProbeError, "feature evidence set mismatch"):
                PROBE.adapt_bundle(bundle, "scene3d")

    def test_cli_rejection_has_no_json_stdout(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = make_bundle(Path(temporary), "vkcube")
            (bundle / "decoded.ppm").write_bytes(b"tampered")
            command = [
                sys.executable,
                str(PROBE.__file__),
                "--bundle",
                str(bundle),
                "--workload",
                "vkcube",
            ]
            result = subprocess.run(command, text=True, capture_output=True, check=False)
            self.assertEqual(2, result.returncode)
            self.assertEqual("", result.stdout)
            self.assertIn("evidence rejected", result.stderr)


if __name__ == "__main__":
    unittest.main()
