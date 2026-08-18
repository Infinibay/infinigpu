from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts import performance_gate as GATE


INTERVAL_NS = 1_000_000_000 // GATE.REFRESH_HZ


def telemetry_document(*, run_id: str = "run-1") -> dict[str, object]:
    frames: list[dict[str, object]] = []
    for index in range(GATE.REFRESH_HZ):
        produced = 1_000_000_000 + index * INTERVAL_NS
        display = produced + 10_000_000
        frames.append({
            "frame_id": f"frame-{index}",
            "content_id": f"content-{index}",
            "produced_ns": produced,
            "deadline_ns": produced + 16_000_000,
            "display_ns": display,
            "queue_depth": 1,
            "correct": True,
            "dropped": False,
        })
    inputs = [
        {
            "input_id": f"input-{index}",
            "frame_id": f"frame-{index}",
            "input_ns": int(frames[index]["display_ns"]) - 10_000_000,
            "display_ns": frames[index]["display_ns"],
        }
        for index in range(2)
    ]
    return {
        "schema": 1,
        "type": "performance-run",
        "completed": True,
        "run_id": run_id,
        "profile": {
            "id": GATE.PROFILE_ID,
            "guest_os": "linux",
            "client_os": "linux",
            "qemu_version": "10.1.5",
            "gpu": {
                "vendor": "NVIDIA",
                "model": "RTX A5000",
                "uuid": "GPU-test",
                "renderer": "NVIDIA RTX A5000",
            },
            "mode": {"width": 1920, "height": 1080, "refresh_hz": 60},
        },
        "duration_seconds": 1,
        "frames": frames,
        "input_samples": inputs,
    }


def provenance(*, driver: str = "A5000 driver 1") -> dict[str, object]:
    return {
        "schema": 1,
        "repository": {
            "head_sha": "a" * 40,
            "clean": True,
            "cargo_lock_sha256": "b" * 64,
        },
        "host": {
            "kernel": "Linux test",
            "qemu": "QEMU emulator version 10.1.5",
            "driver": driver,
            "firmware": {"bios_version": "test"},
        },
        "environment": {},
        "raw_commands": {},
        "integrity_errors": [],
    }


def evaluate(document: dict[str, object]) -> GATE.Verdict:
    with mock.patch.object(GATE, "FIXED_DURATION_SECONDS", 1), \
            mock.patch.object(GATE, "MIN_INPUT_SAMPLES", 2):
        return GATE.evaluate_run(document)


def make_run_bundle(
    root: Path,
    index: int,
    *,
    claims: dict[str, str] | None = None,
    driver: str = "A5000 driver 1",
) -> Path:
    if claims is None:
        claims = {"IG-P60-CADENCE": "PASS", "IG-P60-LATENCY": "PASS"}
    status = "FAIL" if "FAIL" in claims.values() else "PASS"
    bundle = root / f"run-{index}"
    bundle.mkdir()
    GATE.write(bundle / "provenance.json", GATE.canonical_json(provenance(driver=driver)))
    metrics = {
        "schema": 1,
        "run_id": f"run-{index}",
        "profile": telemetry_document()["profile"],
    }
    manifest = {
        "schema": 1,
        "gate": GATE.RUN_GATE,
        "started_utc": f"2026-01-01T00:00:{index:02d}+00:00",
        "artifacts": [],
    }
    GATE._write_metadata(bundle, manifest, status, [], metrics, claims)
    GATE.verify_bundle(bundle, GATE.RUN_GATE)
    return bundle


class RunEvaluationTests(unittest.TestCase):
    def test_complete_causal_60hz_run_passes_both_subclaims(self):
        verdict = evaluate(telemetry_document())
        self.assertEqual("PASS", verdict.status)
        self.assertEqual(
            {"IG-P60-CADENCE": "PASS", "IG-P60-LATENCY": "PASS"},
            verdict.claims,
        )
        self.assertEqual(60, verdict.metrics["frames_expected"])
        self.assertEqual(10_000_000, verdict.metrics["input_to_display_ns"]["p99"])

    def test_queue_deadline_and_latency_thresholds_fail_independently(self):
        document = telemetry_document()
        frames = document["frames"]
        assert isinstance(frames, list)
        frames[0]["queue_depth"] = GATE.MAX_QUEUE_DEPTH + 1
        frames[0]["display_ns"] = frames[0]["deadline_ns"] + 1
        inputs = document["input_samples"]
        assert isinstance(inputs, list)
        inputs[0]["display_ns"] = frames[0]["display_ns"]
        inputs[0]["input_ns"] = frames[0]["display_ns"] - 60_000_000
        verdict = evaluate(document)
        self.assertEqual("FAIL", verdict.status)
        self.assertEqual("FAIL", verdict.claims["IG-P60-CADENCE"])
        self.assertEqual("FAIL", verdict.claims["IG-P60-LATENCY"])
        self.assertTrue(any("queue depth" in reason for reason in verdict.reasons))
        # Nearest-rank over [60 ms, 10 ms] has p50=10 ms but p95/p99=60 ms.
        self.assertTrue(any("p95" in reason for reason in verdict.reasons))
        self.assertTrue(any("p99" in reason for reason in verdict.reasons))
        self.assertFalse(any("p50" in reason for reason in verdict.reasons))

    def test_production_timestamps_must_be_strict_and_physically_plausible(self):
        duplicate = telemetry_document()
        duplicate_frames = duplicate["frames"]
        assert isinstance(duplicate_frames, list)
        duplicate_frames[1]["produced_ns"] = duplicate_frames[0]["produced_ns"]
        with self.assertRaisesRegex(GATE.InfraError, "strictly increasing"):
            evaluate(duplicate)

        burst = telemetry_document()
        burst_frames = burst["frames"]
        assert isinstance(burst_frames, list)
        burst_frames[1]["produced_ns"] = int(burst_frames[0]["produced_ns"]) + 1
        burst_frames[1]["deadline_ns"] = int(burst_frames[1]["produced_ns"]) + 16_000_000
        with self.assertRaisesRegex(GATE.InfraError, "physically implausible"):
            evaluate(burst)

    def test_deadline_cannot_manufacture_more_than_one_refresh_interval(self):
        document = telemetry_document()
        frames = document["frames"]
        assert isinstance(frames, list)
        frames[0]["deadline_ns"] = (
            int(frames[0]["produced_ns"])
            + (1_000_000_000 // GATE.REFRESH_HZ)
            + 2
        )
        with self.assertRaisesRegex(GATE.InfraError, "exceeds one fixed-profile refresh interval"):
            evaluate(document)

    def test_display_timestamps_must_follow_observation_order(self):
        document = telemetry_document()
        frames = document["frames"]
        assert isinstance(frames, list)
        frames[0]["display_ns"] = frames[1]["display_ns"]
        with self.assertRaisesRegex(GATE.InfraError, "display_ns values must be strictly increasing"):
            evaluate(document)

    def test_profile_fields_are_fixed_not_just_profile_id(self):
        for mutate, expected in (
            (lambda profile: profile.update({"qemu_version": "10.2.0"}), "qemu_version"),
            (lambda profile: profile["mode"].update({"refresh_hz": 59}), "fixed mode"),
            (lambda profile: profile["gpu"].update({"renderer": "llvmpipe"}), "A5000|software"),
        ):
            with self.subTest(expected=expected):
                document = telemetry_document()
                profile = document["profile"]
                assert isinstance(profile, dict)
                mutate(profile)
                with self.assertRaisesRegex(GATE.InfraError, expected):
                    evaluate(document)

    def test_input_must_join_the_exact_displayed_frame(self):
        document = telemetry_document()
        inputs = document["input_samples"]
        assert isinstance(inputs, list)
        inputs[0]["frame_id"] = "not-observed"
        with self.assertRaisesRegex(GATE.InfraError, "missing or dropped frame_id"):
            evaluate(document)

    def test_incomplete_frame_denominator_is_infrastructure_error(self):
        document = telemetry_document()
        frames = document["frames"]
        assert isinstance(frames, list)
        frames.pop()
        with self.assertRaisesRegex(GATE.InfraError, "frame denominator is incomplete"):
            evaluate(document)


class FiveBundlePolicyTests(unittest.TestCase):
    def test_exactly_five_valid_runs_enable_both_claims(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [make_run_bundle(root, index) for index in range(5)]
            status, claim = GATE.claim_bundle(root / "claims", runs)
            self.assertEqual("PASS", status)
            GATE.verify_bundle(claim, GATE.CLAIM_GATE)
            result = json.loads((claim / "result.json").read_text())
            index = json.loads((claim / "claim-index.json").read_text())
            self.assertEqual(
                {"IG-P60-CADENCE": True, "IG-P60-LATENCY": True},
                result["claim_enabled"],
            )
            self.assertEqual(5, len(index["source_bundles"]))

    def test_four_runs_are_infra_and_enable_no_claim(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [make_run_bundle(root, index) for index in range(4)]
            status, claim = GATE.claim_bundle(root / "claims", runs)
            self.assertEqual("INFRA_ERROR", status)
            result = json.loads((claim / "result.json").read_text())
            self.assertFalse(any(result["claim_enabled"].values()))
            self.assertIn("exactly 5 bundles", result["reasons"][0])

    def test_one_complete_failed_run_blocks_only_its_claim(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [make_run_bundle(root, index) for index in range(4)]
            runs.append(make_run_bundle(
                root,
                4,
                claims={"IG-P60-CADENCE": "FAIL", "IG-P60-LATENCY": "PASS"},
            ))
            status, claim = GATE.claim_bundle(root / "claims", runs)
            self.assertEqual("FAIL", status)
            result = json.loads((claim / "result.json").read_text())
            self.assertEqual(
                {"IG-P60-CADENCE": False, "IG-P60-LATENCY": True},
                result["claim_enabled"],
            )

    def test_tampered_run_bundle_is_infrastructure_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [make_run_bundle(root, index) for index in range(5)]
            (runs[2] / "metrics.json").write_text("tampered\n")
            with self.assertRaisesRegex(GATE.InfraError, "SHA-256 mismatch"):
                GATE.evaluate_claim_bundles(runs)

    def test_different_host_profile_is_infrastructure_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [make_run_bundle(root, index) for index in range(4)]
            runs.append(make_run_bundle(root, 4, driver="A5000 driver 2"))
            with self.assertRaisesRegex(GATE.InfraError, "one immutable source/host/profile"):
                GATE.evaluate_claim_bundles(runs)


class RunBundleTests(unittest.TestCase):
    def test_single_pass_run_is_closed_but_does_not_enable_public_claim(self):
        completed = subprocess.CompletedProcess(
            ["telemetry"], 0, json.dumps(telemetry_document()), "raw stderr\n"
        )
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "collect_provenance", return_value=provenance()), \
                mock.patch.object(GATE, "FIXED_DURATION_SECONDS", 1), \
                mock.patch.object(GATE, "MIN_INPUT_SAMPLES", 2), \
                mock.patch.object(GATE.subprocess, "run", return_value=completed):
            status, bundle = GATE.run_bundle(Path(temporary), "telemetry", 5.0)
            self.assertEqual("PASS", status)
            GATE.verify_bundle(bundle, GATE.RUN_GATE)
            result = json.loads((bundle / "result.json").read_text())
            self.assertFalse(any(result["claim_enabled"].values()))
            self.assertEqual("raw stderr\n", (bundle / "telemetry.stderr.log").read_text())

    def test_timeout_is_infrastructure_error_with_partial_raw_output(self):
        timeout = subprocess.TimeoutExpired(
            "telemetry", 5.0, output=b'{"partial":true}\n', stderr=b"stalled\n"
        )
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch.object(GATE, "collect_provenance", return_value=provenance()), \
                mock.patch.object(GATE.subprocess, "run", side_effect=timeout):
            status, bundle = GATE.run_bundle(Path(temporary), "telemetry", 5.0)
            self.assertEqual("INFRA_ERROR", status)
            GATE.verify_bundle(bundle, GATE.RUN_GATE)
            result = json.loads((bundle / "result.json").read_text())
            self.assertFalse(any(result["claim_enabled"].values()))
            self.assertEqual('{"partial":true}\n', (bundle / "telemetry.stdout.json").read_text())
            self.assertEqual("stalled\n", (bundle / "telemetry.stderr.log").read_text())


if __name__ == "__main__":
    unittest.main()
