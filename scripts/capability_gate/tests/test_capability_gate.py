from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from scripts.capability_gate import capability_gate as GATE


def valid_documents() -> dict[str, dict[str, object]]:
    return {
        "identity": {
            "type": "identity", "schema": 1, "in_vm": True,
            "gpu": {"vendor": "NVIDIA", "model": "RTX A5000", "uuid": "GPU-test"},
            "icd": {
                "name": "infinigpu", "path": "/usr/share/vulkan/icd.d/infinigpu.json",
                "api_version": "1.3.0",
            },
        },
        "egl": {
            "type": "egl", "schema": 1, "drm_device_match": "PASS",
            "gles2_control": "PASS", "gles3_control": "PASS",
            "robust_context": "PASS", "context_sweep_completed": True,
            "renderer_class": "hardware-zink", "render_readback": True,
            "completed": True,
        },
        "gl": {
            "type": "gl", "schema": 1, "api": "OpenGL",
            "version": "4.6 (Core Profile) Mesa 25.0",
            "renderer": "zink Vulkan 1.3 (infinigpu A5000 remote)",
            "window_system": "wayland",
        },
        "deqp": {
            "type": "conformance", "schema": 1, "suite": "dEQP-GL31",
            "total": 100, "passed": 100, "failed": 0, "crashed": 0,
            "timed_out": 0, "not_supported": 0, "completed": True,
        },
        "cts": {
            "type": "conformance", "schema": 1, "suite": "OpenGL-CTS-3.1",
            "total": 80, "passed": 80, "failed": 0, "crashed": 0,
            "timed_out": 0, "not_supported": 0, "completed": True,
        },
        "gtk": {
            "type": "toolkit", "schema": 1, "toolkit": "gtk4", "backend": "wayland",
            "renderer": "Zink (infinigpu)", "window_mapped": True,
            "frames": 120, "correct_frames": 120, "completed": True,
        },
        "qt": {
            "type": "toolkit", "schema": 1, "toolkit": "Qt6", "backend": "wayland",
            "renderer": "Zink (infinigpu)", "window_mapped": True,
            "frames": 120, "correct_frames": 120, "completed": True,
        },
    }


def args_for(output: Path) -> argparse.Namespace:
    return argparse.Namespace(
        output=str(output), timeout=5.0, expected_icd="infinigpu",
        command=[f"{name}=probe-{name}" for name in GATE.REQUIRED_PROBES],
    )


def probe_results(documents: dict[str, dict[str, object]]):
    return [
        GATE.ProbeResult(
            name=name,
            command=f"probe-{name}",
            returncode=0,
            duration_seconds=0.01,
            timed_out=False,
            stdout=json.dumps(documents[name]),
            stderr="",
        )
        for name in GATE.REQUIRED_PROBES
    ]


class EvaluateTests(unittest.TestCase):
    def test_complete_zink_gl31_toolkits_and_conformance_pass(self):
        verdict = GATE.evaluate(valid_documents())
        self.assertEqual("PASS", verdict.status)
        self.assertEqual(4, verdict.metrics["gl"]["major"])
        self.assertEqual(100, verdict.metrics["conformance"]["deqp"]["total"])

    def test_egl_bad_match_fails_after_positive_controls(self):
        documents = valid_documents()
        documents["egl"].update({
            "robust_context": "EGL_BAD_MATCH",
            "context_sweep_completed": False,
            "renderer_class": "unobserved",
            "render_readback": False,
            "completed": False,
        })
        verdict = GATE.evaluate(documents)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("robust-context request failed: EGL_BAD_MATCH" in reason
                            for reason in verdict.reasons))
        self.assertEqual("PASS", verdict.metrics["egl"]["gles2_control"])
        self.assertEqual("PASS", verdict.metrics["egl"]["gles3_control"])

    def test_egl_software_renderer_fails(self):
        documents = valid_documents()
        documents["egl"]["renderer_class"] = "software"
        verdict = GATE.evaluate(documents)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("EGL software renderer is forbidden" in reason
                            for reason in verdict.reasons))

    def test_egl_missing_drm_match_is_infrastructure_error(self):
        documents = valid_documents()
        documents["egl"]["drm_device_match"] = "INFRA"
        with self.assertRaisesRegex(GATE.InfraError, "DRM device match"):
            GATE.evaluate(documents)

    def test_egl_incomplete_success_is_infrastructure_error(self):
        documents = valid_documents()
        documents["egl"]["context_sweep_completed"] = False
        with self.assertRaisesRegex(GATE.InfraError, "context sweep did not complete"):
            GATE.evaluate(documents)

    def test_gl_below_31_fails(self):
        documents = valid_documents()
        documents["gl"]["version"] = "3.0 Mesa 25.0"
        verdict = GATE.evaluate(documents)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("below 3.1" in reason for reason in verdict.reasons))

    def test_non_zink_and_software_renderer_fail(self):
        documents = valid_documents()
        documents["gl"]["renderer"] = "llvmpipe (LLVM 19.1.7)"
        verdict = GATE.evaluate(documents)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("not Zink" in reason for reason in verdict.reasons))
        self.assertTrue(any("software renderer" in reason for reason in verdict.reasons))

    def test_wrong_icd_fails(self):
        documents = valid_documents()
        documents["identity"]["icd"] = {
            "name": "lavapipe", "path": "/usr/share/vulkan/icd.d/lvp_icd.json",
            "api_version": "1.3.0",
        }
        verdict = GATE.evaluate(documents)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("active ICD" in reason for reason in verdict.reasons))

    def test_absent_vm_is_infrastructure_error(self):
        documents = valid_documents()
        documents["identity"]["in_vm"] = False
        with self.assertRaisesRegex(GATE.InfraError, "inside the guest VM"):
            GATE.evaluate(documents)

    def test_incomplete_conformance_denominator_is_infrastructure_error(self):
        documents = valid_documents()
        documents["deqp"]["total"] = 101
        with self.assertRaisesRegex(GATE.InfraError, "denominator is incomplete"):
            GATE.evaluate(documents)

    def test_conformance_failure_is_fail_not_infra(self):
        documents = valid_documents()
        documents["cts"].update({"passed": 79, "failed": 1})
        verdict = GATE.evaluate(documents)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("cts did not pass completely" in reason for reason in verdict.reasons))

    def test_toolkit_requires_mapped_correct_wayland_window(self):
        documents = valid_documents()
        documents["gtk"].update({
            "window_mapped": False, "correct_frames": 119, "backend": "x11",
        })
        verdict = GATE.evaluate(documents)
        self.assertEqual("FAIL", verdict.status)
        self.assertTrue(any("did not map" in reason for reason in verdict.reasons))
        self.assertTrue(any("frame correctness" in reason for reason in verdict.reasons))
        self.assertTrue(any("backend is not Wayland" in reason for reason in verdict.reasons))

    def test_probe_parser_rejects_trailing_non_json_output(self):
        text = json.dumps(valid_documents()["gl"]) + "\nMesa debug noise\n"
        with self.assertRaisesRegex(GATE.InfraError, "not one JSON document"):
            GATE.parse_probe_document("gl", text)


class RobustnessContractTests(unittest.TestCase):
    """Keep the guest's EGL-enabling robustness claims backed by replay."""

    REPOSITORY = Path(__file__).resolve().parents[3]

    @staticmethod
    def source_without_comments(path: Path) -> str:
        source = path.read_text(encoding="utf-8")
        source = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
        return re.sub(r"//.*", "", source)

    def test_guest_robustness_claims_are_required_and_enabled_by_replay(self):
        guest = self.source_without_comments(
            self.REPOSITORY / "guest/icd/infinigpu_physical_device.c"
        )
        replay = self.source_without_comments(
            self.REPOSITORY / "crates/infinigpu-replay/src/lib.rs"
        )

        for feature in (
            "robustBufferAccess", "robustBufferAccess2", "robustImageAccess2",
        ):
            self.assertRegex(
                guest,
                rf"\.{feature}\s*=\s*true\s*,",
                f"guest ICD must advertise {feature}",
            )

        self.assertRegex(
            replay,
            r"if\s+core_features\.robust_buffer_access\s*!=\s*vk::TRUE\s*\{",
            "replay must reject hosts without core robustBufferAccess",
        )
        self.assertRegex(
            replay,
            r"if\s+!has_ext\(ash::ext::robustness2::NAME\)\s*\{",
            "replay must require VK_EXT_robustness2",
        )
        self.assertRegex(
            replay,
            r"if\s+robust2_supported\.robust_buffer_access2\s*!=\s*vk::TRUE\s*"
            r"\|\|\s*robust2_supported\.robust_image_access2\s*!=\s*vk::TRUE\s*\{",
            "replay must reject hosts missing either advertised robustness2 feature",
        )
        self.assertRegex(
            replay,
            r"PhysicalDeviceRobustness2FeaturesEXT::default\(\)\s*"
            r"\.robust_buffer_access2\(true\)\s*"
            r"\.robust_image_access2\(true\)",
            "replay must enable both advertised robustness2 features",
        )
        self.assertRegex(
            replay,
            r"enabled_exts\.push\(ash::ext::robustness2::NAME\.as_ptr\(\)\)",
            "replay must enable VK_EXT_robustness2 on the host device",
        )

    def test_guest_and_wire_abi_remain_0_36(self):
        guest_header = self.source_without_comments(
            self.REPOSITORY / "guest/icd/infinigpu_private.h"
        )
        wire = self.source_without_comments(
            self.REPOSITORY / "crates/infinigpu-abi/src/ids.rs"
        )
        self.assertRegex(guest_header, r"#define\s+INFINIGPU_ABI_MINOR\s+36u\b")
        self.assertRegex(wire, r"pub\s+const\s+ABI_MINOR:\s*u16\s*=\s*36\s*;")


class BundleTests(unittest.TestCase):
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

    def test_simulated_complete_run_passes_and_bundle_verifies(self):
        results = probe_results(valid_documents())
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "run_command", side_effect=results):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("PASS", status)
            GATE.verify_bundle(bundle)
            result = json.loads((bundle / "result.json").read_text())
            manifest = json.loads((bundle / "manifest.json").read_text())
            self.assertEqual("PASS", result["status"])
            self.assertEqual(set(GATE.REQUIRED_PROBES), set(manifest["probe_runs"]))
            for name in GATE.REQUIRED_PROBES:
                self.assertIn(f"{name}.stdout.json", manifest["artifacts"])
                self.assertIn(f"{name}.stderr.log", manifest["artifacts"])
                self.assertIn(f"{name}.run.json", manifest["artifacts"])

    def test_missing_commands_is_infra_error_with_verifiable_bundle(self):
        args = args_for(Path("unused"))
        args.command = []
        with tempfile.TemporaryDirectory() as temporary:
            args.output = temporary
            status, bundle = GATE.run_bundle(args)
            self.assertEqual("INFRA_ERROR", status)
            GATE.verify_bundle(bundle)
            result = json.loads((bundle / "result.json").read_text())
            self.assertIn("command set mismatch", result["reasons"][0])

    def test_timeout_is_infra_error_and_partial_output_is_preserved(self):
        timeout = GATE.ProbeResult(
            name="identity", command="probe-identity", returncode=None,
            duration_seconds=5.0, timed_out=True,
            stdout='{"type":"identity"}\n', stderr="probe stalled\n",
        )
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "run_command", return_value=timeout):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("INFRA_ERROR", status)
            self.assertEqual('{"type":"identity"}\n',
                             (bundle / "identity.stdout.json").read_text())
            self.assertEqual("probe stalled\n", (bundle / "identity.stderr.log").read_text())
            GATE.verify_bundle(bundle)

    def test_nonzero_probe_is_infra_error(self):
        failed = GATE.ProbeResult(
            name="identity", command="probe-identity", returncode=9,
            duration_seconds=0.1, timed_out=False, stdout="", stderr="no GPU\n",
        )
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "run_command", return_value=failed):
            status, bundle = GATE.run_bundle(args_for(Path(temporary)))
            self.assertEqual("INFRA_ERROR", status)
            result = json.loads((bundle / "result.json").read_text())
            self.assertIn("exited 9", result["reasons"][0])
            GATE.verify_bundle(bundle)

    def test_tampering_is_rejected(self):
        results = probe_results(valid_documents())
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "run_command", side_effect=results):
            _, bundle = GATE.run_bundle(args_for(Path(temporary)))
            (bundle / "gl.stdout.json").write_text("tampered\n")
            with self.assertRaisesRegex(GATE.InfraError, "SHA-256 mismatch"):
                GATE.verify_bundle(bundle)

    def test_unexpected_artifact_is_rejected(self):
        results = probe_results(valid_documents())
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "run_command", side_effect=results):
            _, bundle = GATE.run_bundle(args_for(Path(temporary)))
            (bundle / "unhashed.log").write_text("hidden evidence\n")
            with self.assertRaisesRegex(GATE.InfraError, "artifact set mismatch"):
                GATE.verify_bundle(bundle)


class CommandTests(unittest.TestCase):
    def test_command_set_must_be_exact(self):
        values = [f"{name}=probe-{name}" for name in GATE.REQUIRED_PROBES]
        self.assertEqual(set(GATE.REQUIRED_PROBES), set(GATE.parse_commands(values)))
        with self.assertRaisesRegex(GATE.InfraError, "command set mismatch"):
            GATE.parse_commands(values[:-1])
        with self.assertRaisesRegex(GATE.InfraError, "command set mismatch"):
            GATE.parse_commands(values + ["other=probe-other"])


if __name__ == "__main__":
    unittest.main()
