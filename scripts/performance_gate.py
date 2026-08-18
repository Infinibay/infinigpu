#!/usr/bin/env python3
"""Fail-closed causal 1080p60 performance gate and five-run claim policy.

``run`` executes one real-path telemetry producer and creates a closed evidence
bundle.  The producer must emit exactly one JSON object on stdout using schema 1.
The object contains the fixed Linux/A5000/QEMU profile, one record for every
expected frame, and causally joined input-to-display samples.  Timings reported
only as precomputed percentiles are deliberately not accepted.

``claim`` verifies exactly five closed run bundles, requires five independent
runs from one immutable source/host profile, and emits a closed claim-index
bundle.  Missing, malformed, timed-out, or tampered evidence is INFRA_ERROR;
complete evidence outside a threshold is FAIL.  Neither enables a claim.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from scripts.gate_provenance import collect_provenance, provenance_is_reproducible

SCHEMA_VERSION = 1
RUN_GATE = "infinigpu-performance-run"
CLAIM_GATE = "infinigpu-performance-five-run-policy"
PROFILE_ID = "linux-a5000-qemu10.1.5-1920x1080p60-v1"
REQUIRED_RUNS = 5
FIXED_DURATION_SECONDS = 300
REFRESH_HZ = 60
EXPECTED_WIDTH = 1920
EXPECTED_HEIGHT = 1080
MAX_DROP_RATE = 0.001
MAX_DEADLINE_MISS_RATE = 0.001
MAX_CONSECUTIVE_MISSES = 1
MAX_QUEUE_DEPTH = 2
MIN_INPUT_SAMPLES = 60
MAX_REFRESH_ERROR_HZ = 0.5
MIN_FRAME_INTERVAL_RATIO = 0.5
MAX_FRAME_INTERVAL_RATIO = 1.5
LATENCY_LIMITS_NS = {"p50": 25_000_000, "p95": 40_000_000, "p99": 50_000_000}
SOFTWARE_RENDERERS = (
    "llvmpipe", "softpipe", "lavapipe", "kms_swrast", "swrast",
    "software rasterizer",
)
DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")


class InfraError(Exception):
    """Evidence is incomplete, structurally invalid, or not trustworthy."""


@dataclasses.dataclass(frozen=True)
class Verdict:
    status: str
    reasons: tuple[str, ...]
    metrics: Mapping[str, Any]
    claims: Mapping[str, str]


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def write(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _required_int(obj: Mapping[str, Any], key: str, context: str, minimum: int = 0) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise InfraError(f"{context}.{key} must be an integer >= {minimum}")
    return value


def _required_string(obj: Mapping[str, Any], key: str, context: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InfraError(f"{context}.{key} must be a non-empty string")
    return value.strip()


def _required_bool(obj: Mapping[str, Any], key: str, context: str) -> bool:
    value = obj.get(key)
    if not isinstance(value, bool):
        raise InfraError(f"{context}.{key} must be a boolean")
    return value


def _percentile(values: Sequence[int], percentile: float) -> int:
    """Nearest-rank percentile; deterministic and conservative for small samples."""
    if not values:
        raise InfraError("cannot calculate a percentile from no samples")
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def _validate_profile(document: Mapping[str, Any]) -> dict[str, Any]:
    profile = document.get("profile")
    if not isinstance(profile, Mapping):
        raise InfraError("profile must be an object")
    if profile.get("id") != PROFILE_ID:
        raise InfraError(f"profile.id must be {PROFILE_ID}")
    if str(profile.get("guest_os", "")).lower() != "linux":
        raise InfraError("profile.guest_os must be linux")
    if str(profile.get("client_os", "")).lower() != "linux":
        raise InfraError("profile.client_os must be linux")
    if profile.get("qemu_version") != "10.1.5":
        raise InfraError("profile.qemu_version must be 10.1.5")
    gpu = profile.get("gpu")
    mode = profile.get("mode")
    if not isinstance(gpu, Mapping) or not isinstance(mode, Mapping):
        raise InfraError("profile.gpu and profile.mode must be objects")
    vendor = _required_string(gpu, "vendor", "profile.gpu")
    model = _required_string(gpu, "model", "profile.gpu")
    uuid = _required_string(gpu, "uuid", "profile.gpu")
    renderer = _required_string(gpu, "renderer", "profile.gpu")
    identity = " ".join((vendor, model, renderer)).lower()
    if "nvidia" not in identity or "a5000" not in identity:
        raise InfraError(f"fixed NVIDIA RTX A5000 is absent: {vendor} {model} ({renderer})")
    if any(token in identity for token in SOFTWARE_RENDERERS):
        raise InfraError(f"software renderer is forbidden: {renderer}")
    width = _required_int(mode, "width", "profile.mode", 1)
    height = _required_int(mode, "height", "profile.mode", 1)
    refresh = mode.get("refresh_hz")
    if isinstance(refresh, bool) or not isinstance(refresh, (int, float)):
        raise InfraError("profile.mode.refresh_hz must be numeric")
    if (width, height, float(refresh)) != (EXPECTED_WIDTH, EXPECTED_HEIGHT, float(REFRESH_HZ)):
        raise InfraError(
            f"fixed mode is {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}@{REFRESH_HZ}, "
            f"reported {width}x{height}@{refresh}"
        )
    return {
        "id": PROFILE_ID,
        "guest_os": "linux",
        "client_os": "linux",
        "qemu_version": "10.1.5",
        "gpu": {"vendor": vendor, "model": model, "uuid": uuid, "renderer": renderer},
        "mode": {"width": width, "height": height, "refresh_hz": REFRESH_HZ},
    }


def evaluate_run(document: Mapping[str, Any]) -> Verdict:
    """Evaluate one complete causal telemetry document without filesystem I/O."""
    if document.get("schema") != SCHEMA_VERSION or document.get("type") != "performance-run":
        raise InfraError(f"telemetry must be a performance-run object with schema {SCHEMA_VERSION}")
    if document.get("completed") is not True:
        raise InfraError("performance run did not report completion")
    run_id = _required_string(document, "run_id", "telemetry")
    profile = _validate_profile(document)
    duration = _required_int(document, "duration_seconds", "telemetry", 1)
    if duration != FIXED_DURATION_SECONDS:
        raise InfraError(
            f"duration_seconds must be the fixed {FIXED_DURATION_SECONDS}, reported {duration}"
        )
    frames = document.get("frames")
    inputs = document.get("input_samples")
    if not isinstance(frames, list) or not isinstance(inputs, list):
        raise InfraError("frames and input_samples must be arrays")
    expected = duration * REFRESH_HZ
    if len(frames) != expected:
        raise InfraError(f"frame denominator is incomplete: {len(frames)} != {expected}")
    if len(inputs) < MIN_INPUT_SAMPLES:
        raise InfraError(f"at least {MIN_INPUT_SAMPLES} causal input samples are required")

    reasons: list[str] = []
    frame_ids: set[str] = set()
    content_ids: set[str] = set()
    displayed: dict[str, tuple[int, bool]] = {}
    drops = 0
    deadline_misses = 0
    incorrect = 0
    max_miss_streak = 0
    miss_streak = 0
    max_queue = 0
    previous_produced: int | None = None
    previous_display: int | None = None
    produced_timestamps: list[int] = []
    first_produced: int | None = None
    last_display: int | None = None
    nominal_interval_ns = 1_000_000_000 / REFRESH_HZ
    shortest_interval_ns = nominal_interval_ns * MIN_FRAME_INTERVAL_RATIO
    longest_interval_ns = nominal_interval_ns * MAX_FRAME_INTERVAL_RATIO
    maximum_deadline_budget_ns = math.ceil(nominal_interval_ns)

    for index, raw in enumerate(frames):
        context = f"frames[{index}]"
        if not isinstance(raw, Mapping):
            raise InfraError(f"{context} must be an object")
        frame_id = _required_string(raw, "frame_id", context)
        content_id = _required_string(raw, "content_id", context)
        produced = _required_int(raw, "produced_ns", context, 1)
        deadline = _required_int(raw, "deadline_ns", context, 1)
        queue_depth = _required_int(raw, "queue_depth", context)
        correct = _required_bool(raw, "correct", context)
        dropped = _required_bool(raw, "dropped", context)
        if frame_id in frame_ids:
            raise InfraError(f"repeated frame_id is not fresh evidence: {frame_id}")
        if content_id in content_ids:
            raise InfraError(f"repeated content_id is not fresh evidence: {content_id}")
        frame_ids.add(frame_id)
        content_ids.add(content_id)
        if previous_produced is not None and produced <= previous_produced:
            raise InfraError("frame produced_ns values must be strictly increasing")
        if deadline <= produced:
            raise InfraError(f"{context}.deadline_ns must follow produced_ns")
        if deadline - produced > maximum_deadline_budget_ns:
            raise InfraError(
                f"{context}.deadline_ns exceeds one fixed-profile refresh interval"
            )
        if previous_produced is not None:
            interval = produced - previous_produced
            if interval < shortest_interval_ns or interval > longest_interval_ns:
                raise InfraError(
                    "frame production cadence is physically implausible: "
                    f"interval {interval}ns at index {index}"
                )
        previous_produced = produced
        produced_timestamps.append(produced)
        first_produced = produced if first_produced is None else first_produced
        max_queue = max(max_queue, queue_depth)

        display_value = raw.get("display_ns")
        if dropped:
            if display_value is not None:
                raise InfraError(f"{context} is dropped but has display_ns")
            drops += 1
            miss_streak += 1
        else:
            display = _required_int(raw, "display_ns", context, 1)
            if display < produced:
                raise InfraError(f"{context}.display_ns precedes produced_ns")
            if previous_display is not None and display <= previous_display:
                raise InfraError("display_ns values must be strictly increasing for displayed frames")
            previous_display = display
            displayed[frame_id] = (display, correct)
            last_display = display
            if display > deadline:
                deadline_misses += 1
                miss_streak += 1
            else:
                miss_streak = 0
        if not correct:
            incorrect += 1
        max_miss_streak = max(max_miss_streak, miss_streak)

    if first_produced is None or last_display is None:
        raise InfraError("run contains no displayed frame")
    observation_ns = last_display - first_produced
    minimum_observation_ns = duration * 1_000_000_000 - math.ceil(1_000_000_000 / REFRESH_HZ)
    if observation_ns < minimum_observation_ns:
        raise InfraError(
            f"frame observation window is too short: {observation_ns}ns < {minimum_observation_ns}ns"
        )
    production_span_ns = produced_timestamps[-1] - produced_timestamps[0]
    if production_span_ns <= 0:
        raise InfraError("frame production timestamps do not span an observable cadence")
    observed_refresh_hz = (expected - 1) * 1_000_000_000 / production_span_ns
    if not math.isclose(observed_refresh_hz, REFRESH_HZ, abs_tol=MAX_REFRESH_ERROR_HZ):
        raise InfraError(
            f"frame production cadence {observed_refresh_hz:.3f}Hz does not match "
            f"the fixed {REFRESH_HZ}Hz profile"
        )

    input_ids: set[str] = set()
    latencies: list[int] = []
    for index, raw in enumerate(inputs):
        context = f"input_samples[{index}]"
        if not isinstance(raw, Mapping):
            raise InfraError(f"{context} must be an object")
        input_id = _required_string(raw, "input_id", context)
        frame_id = _required_string(raw, "frame_id", context)
        input_ns = _required_int(raw, "input_ns", context, 1)
        display_ns = _required_int(raw, "display_ns", context, 1)
        if input_id in input_ids:
            raise InfraError(f"duplicate causal input_id: {input_id}")
        input_ids.add(input_id)
        if frame_id not in displayed:
            raise InfraError(f"{context} references missing or dropped frame_id {frame_id}")
        observed_display, correct = displayed[frame_id]
        if display_ns != observed_display:
            raise InfraError(f"{context}.display_ns does not match the referenced frame")
        if input_ns > display_ns:
            raise InfraError(f"{context}.input_ns follows display_ns")
        if not correct:
            raise InfraError(f"{context} references an incorrect frame")
        latencies.append(display_ns - input_ns)

    drop_rate = drops / expected
    deadline_miss_rate = deadline_misses / expected
    percentiles = {
        "p50": _percentile(latencies, 0.50),
        "p95": _percentile(latencies, 0.95),
        "p99": _percentile(latencies, 0.99),
    }
    cadence_reasons: list[str] = []
    latency_reasons: list[str] = []
    if incorrect:
        cadence_reasons.append(f"{incorrect} frame(s) failed the correctness oracle")
    if drop_rate > MAX_DROP_RATE:
        cadence_reasons.append(f"drop rate {drop_rate:.6%} exceeds {MAX_DROP_RATE:.3%}")
    if deadline_miss_rate > MAX_DEADLINE_MISS_RATE:
        cadence_reasons.append(
            f"deadline-miss rate {deadline_miss_rate:.6%} exceeds {MAX_DEADLINE_MISS_RATE:.3%}"
        )
    if max_miss_streak > MAX_CONSECUTIVE_MISSES:
        cadence_reasons.append(
            f"consecutive drop/deadline-miss streak {max_miss_streak} exceeds {MAX_CONSECUTIVE_MISSES}"
        )
    if max_queue > MAX_QUEUE_DEPTH:
        cadence_reasons.append(f"queue depth {max_queue} exceeds {MAX_QUEUE_DEPTH}")
    for name, limit in LATENCY_LIMITS_NS.items():
        if percentiles[name] > limit:
            latency_reasons.append(
                f"input-to-display {name} {percentiles[name]}ns exceeds {limit}ns"
            )

    reasons.extend(f"cadence: {reason}" for reason in cadence_reasons)
    reasons.extend(f"latency: {reason}" for reason in latency_reasons)
    claims = {
        "IG-P60-CADENCE": "FAIL" if cadence_reasons else "PASS",
        "IG-P60-LATENCY": "FAIL" if latency_reasons else "PASS",
    }
    metrics = {
        "schema": SCHEMA_VERSION,
        "run_id": run_id,
        "profile": profile,
        "duration_seconds": duration,
        "frames_expected": expected,
        "frames_displayed": expected - drops,
        "fresh_frame_ids": len(frame_ids),
        "fresh_content_ids": len(content_ids),
        "drops": drops,
        "drop_rate": drop_rate,
        "deadline_misses": deadline_misses,
        "deadline_miss_rate": deadline_miss_rate,
        "max_consecutive_misses": max_miss_streak,
        "max_queue_depth": max_queue,
        "input_samples": len(latencies),
        "input_to_display_ns": percentiles,
        "observation_ns": observation_ns,
        "production_span_ns": production_span_ns,
        "observed_refresh_hz": observed_refresh_hz,
        "production_interval_ns": {
            "minimum": min(
                later - earlier
                for earlier, later in zip(produced_timestamps, produced_timestamps[1:])
            ),
            "maximum": max(
                later - earlier
                for earlier, later in zip(produced_timestamps, produced_timestamps[1:])
            ),
        },
        "thresholds": {
            "max_drop_rate": MAX_DROP_RATE,
            "max_deadline_miss_rate": MAX_DEADLINE_MISS_RATE,
            "max_consecutive_misses": MAX_CONSECUTIVE_MISSES,
            "max_queue_depth": MAX_QUEUE_DEPTH,
            "max_refresh_error_hz": MAX_REFRESH_ERROR_HZ,
            "frame_interval_ratio": [
                MIN_FRAME_INTERVAL_RATIO,
                MAX_FRAME_INTERVAL_RATIO,
            ],
            "maximum_deadline_budget_ns": maximum_deadline_budget_ns,
            "latency_limits_ns": LATENCY_LIMITS_NS,
        },
    }
    return Verdict("FAIL" if reasons else "PASS", tuple(reasons), metrics, claims)


def verify_bundle(bundle: Path, expected_gate: str | None = None) -> dict[str, Any]:
    """Verify a closed flat bundle and return its manifest."""
    try:
        manifest = json.loads((bundle / "manifest.json").read_text())
        hashes = json.loads((bundle / "sha256sums.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise InfraError(f"bundle metadata is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(hashes, dict):
        raise InfraError("manifest and hash set must be JSON objects")
    if manifest.get("schema") != SCHEMA_VERSION:
        raise InfraError(f"manifest.schema must be {SCHEMA_VERSION}")
    if expected_gate is not None and manifest.get("gate") != expected_gate:
        raise InfraError(f"bundle gate is not {expected_gate}")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or any(not isinstance(name, str) for name in artifacts):
        raise InfraError("manifest.artifacts must be a string array")
    if artifacts != sorted(set(artifacts)):
        raise InfraError("manifest.artifacts must be sorted and unique")
    if any(Path(name).name != name or name in {"manifest.json", "sha256sums.json"} for name in artifacts):
        raise InfraError("manifest contains an unsafe or reserved artifact name")
    expected_files = set(artifacts) | {"manifest.json", "sha256sums.json"}
    try:
        actual_files = {path.name for path in bundle.iterdir() if path.is_file() or path.is_symlink()}
    except OSError as exc:
        raise InfraError(f"bundle directory is unreadable: {exc}") from exc
    if actual_files != expected_files:
        raise InfraError(
            f"bundle artifact set mismatch; missing={sorted(expected_files - actual_files)}, "
            f"unexpected={sorted(actual_files - expected_files)}"
        )
    expected_hashes = set(artifacts) | {"manifest.json"}
    if set(hashes) != expected_hashes:
        raise InfraError("bundle hash set does not match manifest")
    for name in sorted(expected_hashes):
        path = bundle / name
        digest = hashes.get(name)
        if path.is_symlink() or not path.is_file():
            raise InfraError(f"bundle artifact is missing or is a symlink: {name}")
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise InfraError(f"invalid SHA-256 digest for {name}")
        if sha256(path) != digest:
            raise InfraError(f"SHA-256 mismatch for {name}")
    return manifest


def _write_metadata(
    bundle: Path, manifest: Mapping[str, Any], status: str, reasons: Sequence[str],
    metrics: Mapping[str, Any], claims: Mapping[str, str],
) -> None:
    # A single run is evidence input, not a public claim.  Only the closed
    # five-run policy bundle may enable IG-P60-CADENCE / IG-P60-LATENCY.
    is_claim_policy = manifest.get("gate") == CLAIM_GATE
    claim_enabled = {
        name: is_claim_policy and value == "PASS"
        for name, value in claims.items()
    }
    write(bundle / "metrics.json", canonical_json(metrics))
    write(bundle / "result.json", canonical_json({
        "schema": SCHEMA_VERSION,
        "status": status,
        "reasons": list(reasons),
        "claims": dict(claims),
        "claim_enabled": claim_enabled,
    }))
    artifacts = sorted(
        path.name for path in bundle.iterdir()
        if path.is_file() and path.name not in {"manifest.json", "sha256sums.json"}
    )
    value = dict(manifest)
    value["artifacts"] = artifacts
    write(bundle / "manifest.json", canonical_json(value))
    hashes = {name: sha256(bundle / name) for name in sorted(artifacts + ["manifest.json"])}
    write(bundle / "sha256sums.json", canonical_json(hashes))


def _parse_document(text: str) -> dict[str, Any]:
    if not text.strip():
        raise InfraError("telemetry stdout is empty")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InfraError(f"telemetry stdout is not exactly one JSON document: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise InfraError("telemetry document must be an object")
    return value


def run_bundle(output: Path, command: str, timeout: float) -> tuple[str, Path]:
    """Execute one telemetry producer and retain raw output in a closed bundle."""
    started = dt.datetime.now(dt.timezone.utc)
    provenance = collect_provenance(REPOSITORY)
    bundle = output.resolve() / f"performance-run-{started.strftime('%Y%m%dT%H%M%S.%fZ')}"
    bundle.mkdir(parents=True, exist_ok=False)
    write(bundle / "provenance.json", canonical_json(provenance))
    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "gate": RUN_GATE,
        "started_utc": started.isoformat(),
        "telemetry_command": command,
        "timeout_seconds": timeout,
        "artifacts": [],
    }
    status = "INFRA_ERROR"
    reasons: list[str] = []
    metrics: Mapping[str, Any] = {}
    claims = {"IG-P60-CADENCE": "INFRA_ERROR", "IG-P60-LATENCY": "INFRA_ERROR"}
    before = time.monotonic()
    try:
        if not provenance_is_reproducible(provenance):
            raise InfraError(
                "evidence source is not a clean reproducible commit: "
                + "; ".join(provenance.get("integrity_errors", []))
            )
        env = os.environ.copy()
        env.update({
            "INFINIGPU_GATE_DURATION_SECONDS": str(FIXED_DURATION_SECONDS),
            "INFINIGPU_GATE_WIDTH": str(EXPECTED_WIDTH),
            "INFINIGPU_GATE_HEIGHT": str(EXPECTED_HEIGHT),
            "INFINIGPU_GATE_REFRESH_HZ": str(REFRESH_HZ),
        })
        try:
            result = subprocess.run(
                ["/bin/sh", "-c", command], cwd=REPOSITORY, env=env, text=True,
                capture_output=True, timeout=timeout, check=False,
            )
            stdout, stderr, returncode, timed_out = result.stdout, result.stderr, result.returncode, False
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            returncode, timed_out = None, True
        write(bundle / "telemetry.stdout.json", stdout.encode())
        write(bundle / "telemetry.stderr.log", stderr.encode())
        run_record = {
            "command": command,
            "duration_seconds": time.monotonic() - before,
            "returncode": returncode,
            "timed_out": timed_out,
        }
        write(bundle / "telemetry.run.json", canonical_json(run_record))
        manifest["telemetry_run"] = run_record
        if timed_out:
            raise InfraError(f"telemetry command timed out after {timeout}s")
        if returncode != 0:
            raise InfraError(f"telemetry command exited {returncode}")
        verdict = evaluate_run(_parse_document(stdout))
        status, reasons, metrics, claims = (
            verdict.status, list(verdict.reasons), verdict.metrics, dict(verdict.claims)
        )
    except (InfraError, OSError) as exc:
        reasons = [str(exc)]
    finished = dt.datetime.now(dt.timezone.utc)
    manifest["finished_utc"] = finished.isoformat()
    manifest["wall_elapsed_seconds"] = (finished - started).total_seconds()
    _write_metadata(bundle, manifest, status, reasons, metrics, claims)
    try:
        verify_bundle(bundle, RUN_GATE)
    except InfraError as exc:
        status = "INFRA_ERROR"
        reasons = [f"bundle self-verification failed: {exc}"]
        claims = {name: "INFRA_ERROR" for name in claims}
        _write_metadata(bundle, manifest, status, reasons, {}, claims)
        verify_bundle(bundle, RUN_GATE)
    return status, bundle


def _load_json(path: Path, description: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise InfraError(f"{description} is unreadable: {exc}") from exc
    if not isinstance(value, Mapping):
        raise InfraError(f"{description} must be an object")
    return value


def _bundle_identity(bundle: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    result = _load_json(bundle / "result.json", "run result")
    metrics = _load_json(bundle / "metrics.json", "run metrics")
    provenance = _load_json(bundle / "provenance.json", "run provenance")
    if result.get("schema") != SCHEMA_VERSION or metrics.get("schema") != SCHEMA_VERSION:
        raise InfraError("run result/metrics schema is invalid")
    repository = provenance.get("repository")
    host = provenance.get("host")
    if not isinstance(repository, Mapping) or not isinstance(host, Mapping):
        raise InfraError("run provenance is missing repository or host identity")
    if not provenance_is_reproducible(provenance):
        raise InfraError("run provenance does not identify a clean reproducible source")
    profile = metrics.get("profile")
    if not isinstance(profile, Mapping):
        raise InfraError("run metrics do not identify the fixed performance profile")
    normalized_profile = _validate_profile({"profile": profile})
    if dict(profile) != normalized_profile:
        raise InfraError("run metrics profile is not the canonical fixed performance profile")
    qemu_identity = host.get("qemu")
    driver_identity = host.get("driver")
    if not isinstance(qemu_identity, str) or "10.1.5" not in qemu_identity:
        raise InfraError("run provenance does not identify QEMU 10.1.5")
    if not isinstance(driver_identity, str) or "a5000" not in driver_identity.lower():
        raise InfraError("run provenance does not identify the NVIDIA RTX A5000 driver")
    run_id = _required_string(metrics, "run_id", "run metrics")
    started = _required_string(manifest, "started_utc", "manifest")
    claims = result.get("claims")
    if not isinstance(claims, Mapping) or set(claims) != {"IG-P60-CADENCE", "IG-P60-LATENCY"}:
        raise InfraError("run result has an invalid claim set")
    if any(value not in {"PASS", "FAIL", "INFRA_ERROR"} for value in claims.values()):
        raise InfraError("run result has an unknown claim status")
    result_status = result.get("status")
    expected_status = (
        "INFRA_ERROR" if "INFRA_ERROR" in claims.values()
        else "FAIL" if "FAIL" in claims.values()
        else "PASS"
    )
    if result_status != expected_status:
        raise InfraError("run result status is inconsistent with its claims")
    fingerprint_value = {
        "profile": profile,
        "repository": {
            "head_sha": repository.get("head_sha"),
            "cargo_lock_sha256": repository.get("cargo_lock_sha256"),
        },
        "host": host,
    }
    fingerprint = hashlib.sha256(canonical_json(fingerprint_value)).hexdigest()
    return {
        "path": str(bundle.resolve()),
        "run_id": run_id,
        "started_utc": started,
        "manifest_sha256": sha256(bundle / "manifest.json"),
        "fingerprint": fingerprint,
        "claims": dict(claims),
        "status": result_status,
        "head_sha": repository.get("head_sha"),
        "cargo_lock_sha256": repository.get("cargo_lock_sha256"),
    }


def evaluate_claim_bundles(bundles: Sequence[Path]) -> Verdict:
    """Verify exactly five independent run bundles and evaluate both public claims."""
    if len(bundles) != REQUIRED_RUNS:
        raise InfraError(f"claim policy requires exactly {REQUIRED_RUNS} bundles, got {len(bundles)}")
    records: list[dict[str, Any]] = []
    for index, bundle in enumerate(bundles):
        try:
            manifest = verify_bundle(bundle, RUN_GATE)
            records.append(_bundle_identity(bundle, manifest))
        except InfraError as exc:
            raise InfraError(f"run bundle {index + 1} is invalid: {exc}") from exc
    run_ids = [record["run_id"] for record in records]
    if len(set(run_ids)) != REQUIRED_RUNS:
        raise InfraError("five independent run_id values are required; duplicate run bundle detected")
    starts = [record["started_utc"] for record in records]
    if len(set(starts)) != REQUIRED_RUNS:
        raise InfraError("five independent started_utc values are required")
    fingerprints = {record["fingerprint"] for record in records}
    if len(fingerprints) != 1:
        raise InfraError("the five bundles do not share one immutable source/host/profile fingerprint")

    claim_statuses: dict[str, str] = {}
    reasons: list[str] = []
    for claim in ("IG-P60-CADENCE", "IG-P60-LATENCY"):
        values = [record["claims"][claim] for record in records]
        if "INFRA_ERROR" in values:
            status = "INFRA_ERROR"
        elif "FAIL" in values:
            status = "FAIL"
        else:
            status = "PASS"
        claim_statuses[claim] = status
        if status != "PASS":
            reasons.append(f"{claim}: five PASS runs required, observed {values}")
    overall = (
        "INFRA_ERROR" if "INFRA_ERROR" in claim_statuses.values()
        else "FAIL" if "FAIL" in claim_statuses.values()
        else "PASS"
    )
    metrics = {
        "schema": SCHEMA_VERSION,
        "required_runs": REQUIRED_RUNS,
        "verified_runs": len(records),
        "profile_id": PROFILE_ID,
        "profile_fingerprint": records[0]["fingerprint"],
        "source_head_sha": records[0]["head_sha"],
        "cargo_lock_sha256": records[0]["cargo_lock_sha256"],
        "runs": records,
    }
    return Verdict(overall, tuple(reasons), metrics, claim_statuses)


def claim_bundle(output: Path, bundles: Sequence[Path]) -> tuple[str, Path]:
    """Create a closed claim index; invalid inputs produce a fail-closed INFRA bundle."""
    started = dt.datetime.now(dt.timezone.utc)
    destination = output.resolve() / f"performance-claim-{started.strftime('%Y%m%dT%H%M%S.%fZ')}"
    destination.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "gate": CLAIM_GATE,
        "started_utc": started.isoformat(),
        "input_bundles": [str(path.resolve()) for path in bundles],
        "required_runs": REQUIRED_RUNS,
        "artifacts": [],
    }
    status = "INFRA_ERROR"
    reasons: list[str] = []
    metrics: Mapping[str, Any] = {}
    claims = {"IG-P60-CADENCE": "INFRA_ERROR", "IG-P60-LATENCY": "INFRA_ERROR"}
    try:
        verdict = evaluate_claim_bundles(bundles)
        status, reasons, metrics, claims = (
            verdict.status, list(verdict.reasons), verdict.metrics, dict(verdict.claims)
        )
    except (InfraError, OSError) as exc:
        reasons = [str(exc)]
    finished = dt.datetime.now(dt.timezone.utc)
    manifest["finished_utc"] = finished.isoformat()
    manifest["wall_elapsed_seconds"] = (finished - started).total_seconds()
    write(destination / "claim-index.json", canonical_json({
        "schema": SCHEMA_VERSION,
        "claims": claims,
        "claim_enabled": {name: value == "PASS" for name, value in claims.items()},
        "source_bundles": metrics.get("runs", []) if isinstance(metrics, Mapping) else [],
    }))
    _write_metadata(destination, manifest, status, reasons, metrics, claims)
    verify_bundle(destination, CLAIM_GATE)
    return status, destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    run_parser = subparsers.add_parser("run", help="execute one fixed-profile causal telemetry run")
    run_parser.add_argument("--telemetry-command", required=True)
    run_parser.add_argument("--timeout", type=float, default=FIXED_DURATION_SECONDS + 120.0)
    run_parser.add_argument("--output", type=Path, default=Path("performance-evidence"))
    claim_parser = subparsers.add_parser("claim", help="verify five runs and create a claim index")
    claim_parser.add_argument("--bundle", action="append", type=Path, default=[])
    claim_parser.add_argument("--output", type=Path, default=Path("performance-evidence"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.operation == "run":
        if args.timeout <= 0:
            parser.error("--timeout must be positive")
        status, bundle = run_bundle(args.output, args.telemetry_command, args.timeout)
    else:
        status, bundle = claim_bundle(args.output, args.bundle)
    print(json.dumps({"status": status, "bundle": str(bundle)}, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "INFRA_ERROR": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
