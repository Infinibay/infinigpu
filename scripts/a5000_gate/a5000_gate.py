#!/usr/bin/env python3
"""Fail-closed A5000 1920x1080@60 qualification evidence runner.

The telemetry command must observe the *real presentation path* and emit JSONL on
stdout.  Synthetic benchmark timings are intentionally not accepted.  Protocol:

  {"type":"run","schema":1,
   "gpu":{"vendor":"NVIDIA","model":"RTX A5000","uuid":"GPU-...",
          "renderer":"NVIDIA RTX A5000"},
   "mode":{"width":1920,"height":1080,"refresh_hz":60},
   "run_kind":"qualification"}
  {"type":"vblank","sequence":123,"timestamp_ns":...}
  {"type":"present","frame_id":7,"vblank_sequence":123,"correct":true}
  {"type":"error","class":"Xid","message":"..."}       # optional, fails run
  {"type":"end","reason":"completed","elapsed_ns":1800000000000}

There must be exactly one record for every vblank sequence in the observation
window.  A vblank without exactly one correct presented frame is a miss.  This
makes the denominator auditable and prevents sparse sampling from manufacturing
a good percentage.  The telemetry producer is platform-specific (for example a
KMS page-flip/vblank tracer plus infinigpu present instrumentation); this runner
owns validation, orchestration and the immutable evidence bundle.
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
import time
from typing import Any, Iterable, Mapping, Sequence

from scripts.gate_provenance import collect_provenance, provenance_is_reproducible

SCHEMA_VERSION = 1
QUALIFICATION_SECONDS = 30 * 60
SOAK_SECONDS = 8 * 60 * 60
MAX_MISS_RATE = 0.001
MAX_CONSECUTIVE_MISSES = 1
MAX_REFRESH_ERROR_HZ = 0.5
MIN_VBLANK_INTERVAL_RATIO = 0.5
MAX_VBLANK_INTERVAL_RATIO = 1.5
REQUIRED_HEALTH_CATEGORIES = frozenset({"kernel", "validation", "application"})
SOFTWARE_RENDERERS = ("llvmpipe", "softpipe", "lavapipe", "kms_swrast", "swrast")
FATAL_PATTERNS = {
    "crash": re.compile(r"\b(?:segfault|segmentation fault|core dumped|panic(?:ked)?|fatal signal)\b", re.I),
    "reset": re.compile(r"\b(?:gpu reset|resetting gpu|fallen off the bus)\b", re.I),
    "xid": re.compile(r"\bNVRM:\s*Xid\b|\bXid\s*[:(]", re.I),
    "device_lost": re.compile(r"\b(?:VK_ERROR_DEVICE_LOST|DEVICE_LOST)\b", re.I),
    "validation": re.compile(r"\b(?:validation error|VUID-[A-Za-z0-9_-]+)\b", re.I),
    "incorrect_frame": re.compile(r"\b(?:incorrect frame|frame mismatch|pixel mismatch)\b", re.I),
}


class InfraError(Exception):
    """The lab did not produce sufficient trustworthy evidence."""


@dataclasses.dataclass(frozen=True)
class Verdict:
    status: str
    reasons: tuple[str, ...]
    metrics: Mapping[str, Any]


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def parse_jsonl(text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InfraError(f"telemetry line {line_no} is not valid JSON: {exc.msg}") from exc
        if not isinstance(value, dict) or not isinstance(value.get("type"), str):
            raise InfraError(f"telemetry line {line_no} is not an object with a string type")
        records.append(value)
    if not records:
        raise InfraError("telemetry stream is empty")
    return records


def _require_int(obj: Mapping[str, Any], key: str, context: str, minimum: int = 0) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise InfraError(f"{context}.{key} must be an integer >= {minimum}")
    return value


def _validate_header(header: Mapping[str, Any], run_kind: str) -> tuple[int, float, str]:
    if header.get("type") != "run" or header.get("schema") != SCHEMA_VERSION:
        raise InfraError(f"first record must be a run header with schema {SCHEMA_VERSION}")
    if header.get("run_kind") != run_kind:
        raise InfraError("telemetry run_kind does not match requested run kind")
    gpu = header.get("gpu")
    mode = header.get("mode")
    if not isinstance(gpu, dict) or not isinstance(mode, dict):
        raise InfraError("run header must contain gpu and mode objects")
    vendor = str(gpu.get("vendor", ""))
    model = str(gpu.get("model", ""))
    uuid = str(gpu.get("uuid", ""))
    renderer = str(gpu.get("renderer", ""))
    identity = " ".join((vendor, model, renderer)).lower()
    if not uuid or not vendor or not model or not renderer:
        raise InfraError("GPU identity is incomplete (vendor/model/uuid/renderer required)")
    if "nvidia" not in identity or "a5000" not in identity:
        raise InfraError(f"required NVIDIA RTX A5000 is absent (reported {vendor} {model})")
    if any(token in identity for token in SOFTWARE_RENDERERS):
        raise InfraError(f"software renderer is forbidden: {renderer}")
    width = _require_int(mode, "width", "mode", 1)
    height = _require_int(mode, "height", "mode", 1)
    refresh = mode.get("refresh_hz")
    if isinstance(refresh, bool) or not isinstance(refresh, (int, float)) or refresh <= 0:
        raise InfraError("mode.refresh_hz must be positive")
    if (width, height) != (1920, 1080) or not math.isclose(float(refresh), 60.0, abs_tol=0.01):
        raise InfraError(f"required mode is 1920x1080@60, reported {width}x{height}@{refresh}")
    return width * height, float(refresh), uuid


def scan_health_logs(logs: Mapping[str, str]) -> list[str]:
    missing = REQUIRED_HEALTH_CATEGORIES - logs.keys()
    if missing:
        raise InfraError("missing required health logs: " + ", ".join(sorted(missing)))
    reasons: list[str] = []
    for category, text in sorted(logs.items()):
        if not isinstance(text, str):
            raise InfraError(f"health log {category} is not text")
        for name, pattern in FATAL_PATTERNS.items():
            if pattern.search(text):
                reasons.append(f"{name} detected in {category} health log")
    return reasons


def evaluate(records: Sequence[Mapping[str, Any]], health_logs: Mapping[str, str], *,
             requested_seconds: int, run_kind: str) -> Verdict:
    """Evaluate complete real-presentation telemetry without reading the filesystem."""
    if not records:
        raise InfraError("telemetry stream is empty")
    _, refresh_hz, gpu_uuid = _validate_header(records[0], run_kind)
    if requested_seconds <= 0:
        raise InfraError("requested duration must be positive")
    required = SOAK_SECONDS if run_kind == "soak" else QUALIFICATION_SECONDS
    if requested_seconds < required:
        raise InfraError(f"{run_kind} requires at least {required} seconds")

    if records[-1].get("type") != "end":
        raise InfraError("completed end record must be the final telemetry record")

    vblanks: dict[int, int] = {}
    presents: dict[int, list[Mapping[str, Any]]] = {}
    explicit_errors: list[str] = []
    end: Mapping[str, Any] | None = None
    known_types = {"run", "vblank", "present", "error", "end"}
    last_vblank_sequence: int | None = None
    last_vblank_timestamp: int | None = None
    for index, record in enumerate(records):
        kind = record.get("type")
        if kind not in known_types:
            raise InfraError(f"unknown telemetry record type at index {index}: {kind!r}")
        if index and kind == "run":
            raise InfraError("telemetry contains more than one run header")
        if kind == "vblank":
            sequence = _require_int(record, "sequence", "vblank", 0)
            timestamp = _require_int(record, "timestamp_ns", "vblank", 1)
            if sequence in vblanks:
                raise InfraError(f"duplicate vblank sequence {sequence}")
            if last_vblank_sequence is not None and sequence != last_vblank_sequence + 1:
                raise InfraError("vblank records are not contiguous and ordered in telemetry")
            if last_vblank_timestamp is not None and timestamp <= last_vblank_timestamp:
                raise InfraError("vblank timestamps are not strictly increasing in telemetry order")
            vblanks[sequence] = timestamp
            last_vblank_sequence = sequence
            last_vblank_timestamp = timestamp
        elif kind == "present":
            sequence = _require_int(record, "vblank_sequence", "present", 0)
            _require_int(record, "frame_id", "present", 0)
            if not isinstance(record.get("correct"), bool):
                raise InfraError("present.correct must be boolean")
            presents.setdefault(sequence, []).append(record)
        elif kind == "error":
            error_class = str(record.get("class", "unspecified"))
            message = str(record.get("message", ""))
            explicit_errors.append(f"telemetry error {error_class}: {message}".rstrip())
        elif kind == "end":
            if end is not None:
                raise InfraError("telemetry contains more than one end record")
            end = record

    if end is None or end.get("reason") != "completed":
        raise InfraError("telemetry has no completed end record")
    elapsed_ns = _require_int(end, "elapsed_ns", "end", 1)
    if elapsed_ns < requested_seconds * 1_000_000_000:
        raise InfraError(
            f"telemetry duration is incomplete: {elapsed_ns / 1e9:.3f}s < {requested_seconds}s"
        )
    if not vblanks:
        raise InfraError("telemetry contains no vblank records")

    sequences = sorted(vblanks)
    expected_sequences = list(range(sequences[0], sequences[-1] + 1))
    if sequences != expected_sequences:
        missing = len(expected_sequences) - len(sequences)
        raise InfraError(f"vblank telemetry is sparse: {missing} sequence record(s) missing")
    timestamps = [vblanks[seq] for seq in sequences]
    if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise InfraError("vblank timestamps are not strictly increasing")

    denominator = len(sequences)
    observed_seconds = elapsed_ns / 1_000_000_000
    minimum_denominator = math.floor(observed_seconds * refresh_hz)
    if denominator < minimum_denominator:
        raise InfraError(
            "vblank denominator incomplete for reported elapsed time: "
            f"{denominator} < {minimum_denominator} expected"
        )
    if denominator < 2:
        raise InfraError("at least two vblank records are required to validate cadence")
    intervals = [later - earlier for earlier, later in zip(timestamps, timestamps[1:])]
    nominal_interval_ns = 1_000_000_000 / refresh_hz
    shortest_allowed = nominal_interval_ns * MIN_VBLANK_INTERVAL_RATIO
    longest_allowed = nominal_interval_ns * MAX_VBLANK_INTERVAL_RATIO
    if min(intervals) < shortest_allowed or max(intervals) > longest_allowed:
        raise InfraError(
            "vblank cadence is physically implausible: interval range "
            f"{min(intervals)}..{max(intervals)}ns"
        )
    timestamp_span_ns = timestamps[-1] - timestamps[0]
    observed_refresh_hz = (denominator - 1) * 1_000_000_000 / timestamp_span_ns
    if not math.isclose(observed_refresh_hz, refresh_hz, abs_tol=MAX_REFRESH_ERROR_HZ):
        raise InfraError(
            f"vblank timestamp cadence {observed_refresh_hz:.3f}Hz does not match {refresh_hz:.3f}Hz"
        )

    unknown_present_sequences = sorted(set(presents) - set(vblanks))
    if unknown_present_sequences:
        raise InfraError(
            f"present references unobserved vblank sequence {unknown_present_sequences[0]}"
        )

    misses = 0
    incorrect_frames = 0
    duplicate_presents = 0
    max_streak = 0
    streak = 0
    presented_frames = 0
    frame_ids: set[int] = set()
    for sequence in sequences:
        at_vblank = presents.get(sequence, [])
        valid = len(at_vblank) == 1 and at_vblank[0]["correct"] is True
        if len(at_vblank) > 1:
            duplicate_presents += len(at_vblank) - 1
        for present in at_vblank:
            frame_id = int(present["frame_id"])
            if frame_id in frame_ids:
                duplicate_presents += 1
            frame_ids.add(frame_id)
            presented_frames += 1
            if not present["correct"]:
                incorrect_frames += 1
        if valid:
            streak = 0
        else:
            misses += 1
            streak += 1
            max_streak = max(max_streak, streak)

    miss_rate = misses / denominator
    health_reasons = scan_health_logs(health_logs)
    reasons = list(health_reasons)
    reasons.extend(explicit_errors)
    if incorrect_frames:
        reasons.append(f"{incorrect_frames} incorrect frame(s)")
    if duplicate_presents:
        reasons.append(f"{duplicate_presents} duplicate frame/present record(s)")
    if miss_rate > MAX_MISS_RATE:
        reasons.append(f"missed-vblank rate {miss_rate:.6%} exceeds {MAX_MISS_RATE:.3%}")
    if max_streak > MAX_CONSECUTIVE_MISSES:
        reasons.append(
            f"maximum consecutive missed-vblank streak {max_streak} exceeds {MAX_CONSECUTIVE_MISSES}"
        )

    metrics = {
        "schema": SCHEMA_VERSION,
        "run_kind": run_kind,
        "gpu_uuid": gpu_uuid,
        "requested_seconds": requested_seconds,
        "elapsed_ns": elapsed_ns,
        "refresh_hz": refresh_hz,
        "first_vblank_sequence": sequences[0],
        "last_vblank_sequence": sequences[-1],
        "vblank_denominator": denominator,
        "present_records": presented_frames,
        "missed_vblanks": misses,
        "missed_vblank_rate": miss_rate,
        "max_consecutive_misses": max_streak,
        "incorrect_frames": incorrect_frames,
        "duplicate_presents": duplicate_presents,
        "explicit_errors": len(explicit_errors),
        "health_error_count": len(health_reasons),
        "thresholds": {
            "max_missed_vblank_rate": MAX_MISS_RATE,
            "max_consecutive_misses": MAX_CONSECUTIVE_MISSES,
            "required_error_count": 0,
        },
    }
    return Verdict("FAIL" if reasons else "PASS", tuple(reasons), metrics)


def _parse_health_commands(values: Iterable[str]) -> dict[str, str]:
    commands: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise InfraError("--health-command must be CATEGORY=COMMAND")
        category, command = value.split("=", 1)
        category = category.strip()
        if not category or not command.strip() or category in commands:
            raise InfraError(f"invalid or duplicate health command category: {category!r}")
        commands[category] = command
    missing = REQUIRED_HEALTH_CATEGORIES - commands.keys()
    if missing:
        raise InfraError("missing health commands: " + ", ".join(sorted(missing)))
    return commands


def _run_command(command: str, timeout: float, env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/sh", "-c", command],
        text=True,
        capture_output=True,
        timeout=timeout,
        env=dict(env),
        check=False,
    )


def _write(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timeout_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def verify_bundle(bundle: Path) -> None:
    """Verify the closed artifact set and every digest in an evidence bundle."""
    try:
        manifest_value = json.loads((bundle / "manifest.json").read_text())
        hashes_value = json.loads((bundle / "sha256sums.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise InfraError(f"bundle metadata is unreadable: {exc}") from exc
    if not isinstance(manifest_value, dict) or not isinstance(hashes_value, dict):
        raise InfraError("bundle manifest and hash set must be JSON objects")
    artifacts = manifest_value.get("artifacts")
    if not isinstance(artifacts, list) or any(not isinstance(name, str) for name in artifacts):
        raise InfraError("manifest.artifacts must be a string array")
    if len(artifacts) != len(set(artifacts)) or artifacts != sorted(artifacts):
        raise InfraError("manifest.artifacts must be unique and sorted")
    if any(Path(name).name != name or name in {"manifest.json", "sha256sums.json"} for name in artifacts):
        raise InfraError("manifest contains an unsafe or reserved artifact name")

    expected_files = set(artifacts) | {"manifest.json", "sha256sums.json"}
    try:
        actual_files = {path.name for path in bundle.iterdir() if path.is_file() or path.is_symlink()}
    except OSError as exc:
        raise InfraError(f"bundle directory is unreadable: {exc}") from exc
    if actual_files != expected_files:
        raise InfraError(
            "bundle artifact set mismatch; "
            f"missing={sorted(expected_files - actual_files)}, "
            f"unexpected={sorted(actual_files - expected_files)}"
        )

    expected_hash_names = set(artifacts) | {"manifest.json"}
    if set(hashes_value) != expected_hash_names:
        raise InfraError(
            "bundle hash set mismatch; "
            f"missing={sorted(expected_hash_names - set(hashes_value))}, "
            f"unexpected={sorted(set(hashes_value) - expected_hash_names)}"
        )
    for name in sorted(expected_hash_names):
        digest = hashes_value.get(name)
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise InfraError(f"bundle artifact is missing or is a symlink: {name}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise InfraError(f"invalid SHA-256 digest for bundle artifact {name}")
        if _sha256(path) != digest:
            raise InfraError(f"SHA-256 mismatch for bundle artifact {name}")


def _write_bundle_metadata(
    bundle: Path, manifest: Mapping[str, Any], status: str,
    reasons: Sequence[str], metrics: Mapping[str, Any],
) -> None:
    _write(bundle / "metrics.json", canonical_json(metrics))
    _write(bundle / "result.json", canonical_json({
        "schema": SCHEMA_VERSION, "status": status, "reasons": list(reasons),
    }))
    artifact_names = sorted(
        path.name for path in bundle.iterdir()
        if path.is_file() and path.name not in {"manifest.json", "sha256sums.json"}
    )
    manifest_doc = dict(manifest)
    manifest_doc["artifacts"] = artifact_names
    _write(bundle / "manifest.json", canonical_json(manifest_doc))
    hashes = {
        name: _sha256(bundle / name)
        for name in sorted(artifact_names + ["manifest.json"])
    }
    _write(bundle / "sha256sums.json", canonical_json(hashes))


def run_bundle(args: argparse.Namespace) -> tuple[str, Path]:
    started = dt.datetime.now(dt.timezone.utc)
    stamp = started.strftime("%Y%m%dT%H%M%S.%fZ")
    repository = Path(__file__).resolve().parents[2]
    provenance = collect_provenance(repository)
    bundle = Path(args.output).resolve() / f"a5000-{args.run_kind}-{stamp}"
    bundle.mkdir(parents=True, exist_ok=False)
    _write(bundle / "provenance.json", canonical_json(provenance))

    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "gate": "a5000-1080p60",
        "run_kind": args.run_kind,
        "started_utc": started.isoformat(),
        "requested_seconds": args.duration,
        "telemetry_command": args.telemetry_command,
        "health_commands": {},
        "thresholds": {
            "max_missed_vblank_rate": MAX_MISS_RATE,
            "max_consecutive_misses": MAX_CONSECUTIVE_MISSES,
            "required_resolution": [1920, 1080],
            "required_refresh_hz": 60,
            "required_errors": 0,
        },
        "artifacts": [],
    }
    status = "INFRA_ERROR"
    reasons: list[str] = []
    metrics: Mapping[str, Any] = {}

    try:
        if not provenance_is_reproducible(provenance):
            raise InfraError(
                "evidence source is not a clean reproducible commit: "
                + "; ".join(provenance["integrity_errors"])
            )
        health_commands = _parse_health_commands(args.health_command)
        manifest["health_commands"] = health_commands
        env = os.environ.copy()
        env.update({
            "INFINIGPU_GATE_DURATION_SECONDS": str(args.duration),
            "INFINIGPU_GATE_RUN_KIND": args.run_kind,
            "INFINIGPU_GATE_WIDTH": "1920",
            "INFINIGPU_GATE_HEIGHT": "1080",
            "INFINIGPU_GATE_REFRESH_HZ": "60",
        })
        try:
            telemetry = _run_command(args.telemetry_command, args.timeout, env)
        except subprocess.TimeoutExpired as exc:
            stdout = _timeout_text(exc.stdout)
            stderr = _timeout_text(exc.stderr)
            _write(bundle / "telemetry.jsonl", stdout.encode())
            _write(bundle / "telemetry.stderr.log", stderr.encode())
            raise InfraError(f"telemetry command timed out after {args.timeout}s") from exc

        _write(bundle / "telemetry.jsonl", telemetry.stdout.encode())
        _write(bundle / "telemetry.stderr.log", telemetry.stderr.encode())
        if telemetry.returncode != 0:
            raise InfraError(f"telemetry command exited {telemetry.returncode}")

        health_logs: dict[str, str] = {}
        for category, command in health_commands.items():
            try:
                result = _run_command(command, args.health_timeout, env)
            except subprocess.TimeoutExpired as exc:
                stdout = _timeout_text(exc.stdout)
                stderr = _timeout_text(exc.stderr)
                _write(bundle / f"health-{category}.stdout.log", stdout.encode())
                _write(bundle / f"health-{category}.stderr.log", stderr.encode())
                raise InfraError(
                    f"health command {category} timed out after {args.health_timeout}s"
                ) from exc
            _write(bundle / f"health-{category}.stdout.log", result.stdout.encode())
            _write(bundle / f"health-{category}.stderr.log", result.stderr.encode())
            if result.returncode != 0:
                raise InfraError(f"health command {category} exited {result.returncode}")
            health_logs[category] = result.stdout + "\n" + result.stderr

        verdict = evaluate(
            parse_jsonl(telemetry.stdout), health_logs,
            requested_seconds=args.duration, run_kind=args.run_kind,
        )
        status = verdict.status
        reasons = list(verdict.reasons)
        metrics = verdict.metrics
    except (InfraError, OSError) as exc:
        reasons = [str(exc)]

    finished = dt.datetime.now(dt.timezone.utc)
    manifest["finished_utc"] = finished.isoformat()
    manifest["wall_elapsed_seconds"] = (finished - started).total_seconds()

    _write_bundle_metadata(bundle, manifest, status, reasons, metrics)
    try:
        verify_bundle(bundle)
    except InfraError as exc:
        # Rebuild all metadata after changing the result: mutating result.json alone
        # would invalidate its digest and leave an internally inconsistent bundle.
        status = "INFRA_ERROR"
        reasons = [f"bundle self-verification failed: {exc}"]
        metrics = {}
        _write_bundle_metadata(bundle, manifest, status, reasons, metrics)
        try:
            verify_bundle(bundle)
        except InfraError as final_exc:
            # There is no trustworthy bundle to advertise.  Returning
            # INFRA_ERROR is still fail-closed; the directory is retained for
            # forensic inspection of the filesystem or I/O failure.
            reasons = [f"bundle metadata rebuild failed verification: {final_exc}"]

    return status, bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry-command", required=True,
                        help="real presentation tracer command; emits the documented JSONL protocol")
    parser.add_argument("--health-command", action="append", default=[], metavar="CATEGORY=COMMAND",
                        help="required categories: kernel, validation, application")
    parser.add_argument("--run-kind", choices=("qualification", "soak"), default="qualification")
    parser.add_argument("--duration", type=int, default=None,
                        help="seconds; minimum 1800 qualification or 28800 soak")
    parser.add_argument("--timeout", type=float, default=None,
                        help="telemetry timeout; defaults to duration + 120 seconds")
    parser.add_argument("--health-timeout", type=float, default=30.0)
    parser.add_argument("--output", default="a5000-evidence")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    minimum = SOAK_SECONDS if args.run_kind == "soak" else QUALIFICATION_SECONDS
    if args.duration is None:
        args.duration = minimum
    if args.timeout is None:
        args.timeout = args.duration + 120.0
    if args.duration < minimum:
        parser.error(f"{args.run_kind} duration must be at least {minimum} seconds")
    if args.timeout <= 0 or args.health_timeout <= 0:
        parser.error("timeouts must be positive")

    status, bundle = run_bundle(args)
    print(json.dumps({"status": status, "bundle": str(bundle)}, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "INFRA_ERROR": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
