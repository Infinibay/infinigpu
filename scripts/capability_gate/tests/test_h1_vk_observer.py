from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from scripts import h1_vk_observer as OBSERVER
from scripts import h1_vk_probe as PROBE


HELPER = r'''#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def emit(value):
    print(json.dumps(value, sort_keys=True, separators=(",", ":")))


mode = sys.argv[1]
run_id = os.environ.get("INFINIGPU_RUN_ID", "")
workload = os.environ.get("INFINIGPU_WORKLOAD", "")
if mode == "workload":
    time.sleep(float(sys.argv[2]))
elif mode == "ready":
    renderer = sys.argv[2]
    value = {
        "schema": 1,
        "type": "h1-vk-ready",
        "run_id": run_id,
        "workload": workload,
        "in_vm": True,
        "api": "Vulkan",
        "window_system": "Wayland",
        "renderer": renderer,
        "renderer_class": "hardware",
    }
    if workload == "scene3d":
        value["features"] = [
            "depth-test", "indexed-draw", "mipmapping", "texture-sampling", "uniform-buffer", "vertex-buffer"
        ]
    emit(value)
elif mode == "telemetry":
    emit({
        "schema": 1,
        "type": "h1-vk-nvidia-sample",
        "run_id": run_id,
        "physical_gpu_observed": True,
        "gpu_vendor": "NVIDIA Corporation",
        "gpu_model": "NVIDIA RTX A5000",
        "gpu_uuid": "GPU-test-a5000",
        "driver_version": "550.163.01",
        "utilization_percent": float(sys.argv[2]),
    })
elif mode == "capture":
    challenge = os.environ["INFINIGPU_CHALLENGE_ID"]
    if sys.argv[2] == "stale":
        challenge = "stale-challenge"
    frame = Path(os.environ["INFINIGPU_FRAME_PATH"])
    pixels = bytes((11, 20, 30, 200, 100, 50, 1, 2, 3, 4, 5, 6))
    frame.write_bytes(b"P6\n2 2\n255\n" + pixels)
    digest = hashlib.sha256(frame.read_bytes()).hexdigest()
    emit({
        "schema": 1,
        "type": "h1-vk-client-frame",
        "run_id": run_id,
        "challenge_id": challenge,
        "received": True,
        "fresh": True,
        "correct": True,
        "content_id": challenge,
        "expected_content_id": challenge,
        "width": 2,
        "height": 2,
        "sha256": digest,
    })
else:
    raise SystemExit(2)
'''


class VkObserverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.helper = self.root / "physical_lab.py"
        self.helper.write_text(textwrap.dedent(HELPER), encoding="utf-8")
        self.output = self.root / "bundles"

    def config(
        self,
        workload: str = "vkcube",
        *,
        renderer: str = "infinigpu Vulkan on NVIDIA RTX A5000",
        utilization: str = "12.5",
        capture: str = "valid",
        workload_seconds: str = "10",
        duration: float = 0.08,
    ) -> dict[str, object]:
        return {
            "schema": 1,
            "run_id": f"{workload}-physical-short",
            "workload": workload,
            "duration_seconds": duration,
            "sample_interval_seconds": 0.02,
            "max_sample_gap_seconds": 1.0,
            "probe_timeout_seconds": 1.0,
            "workload_argv": [
                sys.executable,
                str(self.helper),
                "workload",
                workload_seconds,
            ],
            "readiness_argv": [
                sys.executable,
                str(self.helper),
                "ready",
                renderer,
            ],
            "telemetry_argv": [
                sys.executable,
                str(self.helper),
                "telemetry",
                utilization,
            ],
            "capture_argv": [
                sys.executable,
                str(self.helper),
                "capture",
                capture,
            ],
        }

    def test_short_vkcube_bundle_is_closed_and_adapter_valid(self) -> None:
        bundle = OBSERVER.run_observer(self.config(), self.output)

        document = PROBE.adapt_bundle(bundle, "vkcube")
        observation = json.loads(
            (bundle / OBSERVER.OBSERVATION_ARTIFACT).read_text(encoding="utf-8")
        )
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual("Vulkan", document["api"])
        self.assertEqual("Wayland", document["window_system"])
        self.assertGreaterEqual(observation["continuity"]["samples_completed"], 2)
        self.assertTrue(observation["continuity"]["all_samples_presented"])
        self.assertEqual(
            set(manifest["artifacts"]),
            set(manifest["sha256"]),
        )

    def test_scene3d_bundle_proves_every_required_feature(self) -> None:
        bundle = OBSERVER.run_observer(self.config("scene3d"), self.output)

        document = PROBE.adapt_bundle(bundle, "scene3d")
        self.assertEqual(PROBE.H1_REQUIRED_SCENE_FEATURES, set(document["features"]))

    def test_software_renderer_fails_without_completed_bundle(self) -> None:
        with self.assertRaisesRegex(OBSERVER.VkObserverError, "hardware renderer"):
            OBSERVER.run_observer(
                self.config(renderer="llvmpipe (LLVM 18.1.8)"), self.output
            )
        self.assertEqual([], list(self.output.iterdir()))

    def test_stale_client_challenge_fails_closed(self) -> None:
        with self.assertRaisesRegex(OBSERVER.VkObserverError, "stale or foreign"):
            OBSERVER.run_observer(self.config(capture="stale"), self.output)
        self.assertEqual([], list(self.output.iterdir()))

    def test_zero_gpu_activity_fails_closed(self) -> None:
        with self.assertRaisesRegex(OBSERVER.VkObserverError, "no non-zero GPU activity"):
            OBSERVER.run_observer(self.config(utilization="0"), self.output)
        self.assertEqual([], list(self.output.iterdir()))

    def test_workload_exit_during_campaign_fails_closed(self) -> None:
        with self.assertRaisesRegex(OBSERVER.VkObserverError, "exited"):
            OBSERVER.run_observer(
                self.config(workload_seconds="0.01", duration=0.2), self.output
            )
        self.assertEqual([], list(self.output.iterdir()))

    def test_long_campaign_requires_passing_short_trial(self) -> None:
        long_config = self.config(duration=OBSERVER.LONG_CAMPAIGN_SECONDS)
        with self.assertRaisesRegex(
            OBSERVER.VkObserverError, "require --prerequisite-bundle"
        ):
            OBSERVER.run_observer(long_config, self.output)
        self.assertFalse(self.output.exists())

    def test_adapter_invalid_prerequisite_does_not_enable_long_campaign(self) -> None:
        short = OBSERVER.run_observer(self.config(), self.output)
        (short / "decoded.ppm").write_bytes(b"tampered")
        second_output = self.root / "long"
        with mock.patch.object(OBSERVER, "LONG_CAMPAIGN_SECONDS", 0.05):
            with self.assertRaisesRegex(
                OBSERVER.VkObserverError, "prerequisite is invalid"
            ):
                OBSERVER.run_observer(
                    self.config(duration=0.08),
                    second_output,
                    prerequisite_bundle=short,
                )
        self.assertFalse(second_output.exists())

    def test_cli_failure_has_no_pass_document_or_bundle(self) -> None:
        config = self.config(renderer="lavapipe")
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                str(OBSERVER.__file__),
                "--config",
                str(config_path),
                "--output",
                str(self.output),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(2, result.returncode)
        self.assertEqual("", result.stdout)
        self.assertIn("observer failed", result.stderr)
        self.assertEqual([], list(self.output.iterdir()))


if __name__ == "__main__":
    unittest.main()
