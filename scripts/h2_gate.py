#!/usr/bin/env python3
"""Fail-closed two-VM shared-GPU evidence gate (IG-H2-SHARED).

The command under test must launch/observe two simultaneous guests using the
production multi-socket supervisor and emit exactly one JSON document on stdout.
The document carries immutable broker/ledger/scheduler IDs, per-VM admission and
quota observations, weighted service totals, and an ordered trace proving that a
failed VM did not prevent its peer from making progress for two seconds.

Malformed, incomplete, timed-out, non-reproducible, or unverifiable evidence is
``INFRA_ERROR``.  Complete evidence of incorrect sharing is ``FAIL``.  Only a
closed, SHA-256-verifiable ``PASS`` bundle enables the H2 claim.  This gate makes
no physical-isolation SLA: H2 remains a best-effort sharing claim.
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
GATE_ID = "IG-H2-SHARED"
VM_COUNT = 2
MAX_FAILURE_IMPACT_NS = 2_000_000_000
MAX_NORMALIZED_SERVICE_SKEW = 0.10
INSTANCE_KEYS = ("broker_id", "ledger_id", "scheduler_id")
TRACE_KINDS = frozenset({"admitted", "work", "failure", "peer_progress"})
SAFE_ARTIFACT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


class InfraError(Exception):
    """The H2 lab did not produce complete, trustworthy evidence."""


@dataclasses.dataclass(frozen=True)
class Verdict:
    status: str
    reasons: tuple[str, ...]
    metrics: Mapping[str, Any]


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode()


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


def _string(value: Mapping[str, Any], key: str, context: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise InfraError(f"{context}.{key} must be a non-empty string")
    return item.strip()


def _int(value: Mapping[str, Any], key: str, context: str, minimum: int = 0) -> int:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
        raise InfraError(f"{context}.{key} must be an integer >= {minimum}")
    return item


def parse_document(stdout: str) -> dict[str, Any]:
    if not stdout.strip():
        raise InfraError("H2 command produced empty stdout")
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise InfraError(f"H2 stdout is not exactly one JSON document: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise InfraError("H2 document must be a JSON object")
    return value


def _validate_header(document: Mapping[str, Any]) -> str:
    if document.get("schema") != SCHEMA_VERSION:
        raise InfraError(f"document.schema must be {SCHEMA_VERSION}")
    if document.get("type") != "h2-shared-run":
        raise InfraError("document.type must be h2-shared-run")
    if document.get("completed") is not True:
        raise InfraError("H2 run did not report completed=true")
    return _string(document, "run_id", "document")


def evaluate(document: Mapping[str, Any]) -> Verdict:
    """Classify a complete H2 observation without executing external commands."""
    run_id = _validate_header(document)
    shared = document.get("shared_instances")
    raw_vms = document.get("vms")
    raw_trace = document.get("trace")
    if not isinstance(shared, Mapping):
        raise InfraError("shared_instances must be an object")
    if not isinstance(raw_vms, list) or len(raw_vms) != VM_COUNT:
        raise InfraError(f"vms must contain exactly {VM_COUNT} VM observations")
    if not isinstance(raw_trace, list) or not raw_trace:
        raise InfraError("trace must be a non-empty array")

    shared_ids = {key: _string(shared, key, "shared_instances") for key in INSTANCE_KEYS}
    if len(set(shared_ids.values())) != len(shared_ids):
        raise InfraError("broker, ledger, and scheduler IDs must identify distinct instance types")

    reasons: list[str] = []
    vms: dict[str, dict[str, Any]] = {}
    normalized_service: dict[str, float] = {}
    for index, raw_vm in enumerate(raw_vms):
        context = f"vms[{index}]"
        if not isinstance(raw_vm, Mapping):
            raise InfraError(f"{context} must be an object")
        vm_id = _string(raw_vm, "vm_id", context)
        if vm_id in vms:
            raise InfraError(f"duplicate VM identity: {vm_id}")
        instance_ids = {key: _string(raw_vm, key, context) for key in INSTANCE_KEYS}
        for key, observed in instance_ids.items():
            if observed != shared_ids[key]:
                reasons.append(
                    f"{vm_id} {key} {observed!r} does not match shared {shared_ids[key]!r}"
                )
        admitted = raw_vm.get("admitted")
        if not isinstance(admitted, bool):
            raise InfraError(f"{context}.admitted must be boolean")
        quota_bytes = _int(raw_vm, "quota_bytes", context, 1)
        peak_bytes = _int(raw_vm, "peak_bytes", context)
        weight = _int(raw_vm, "weight", context, 1)
        service_units = _int(raw_vm, "service_units", context, 1)
        active_start_ns = _int(raw_vm, "active_start_ns", context, 1)
        active_end_ns = _int(raw_vm, "active_end_ns", context, active_start_ns + 1)
        if not admitted:
            reasons.append(f"{vm_id} was not admitted")
        if peak_bytes > quota_bytes:
            reasons.append(f"{vm_id} exceeded quota: {peak_bytes} > {quota_bytes} bytes")
        normalized_service[vm_id] = service_units / weight
        vms[vm_id] = {
            "admitted": admitted,
            "quota_bytes": quota_bytes,
            "peak_bytes": peak_bytes,
            "weight": weight,
            "service_units": service_units,
            "active_start_ns": active_start_ns,
            "active_end_ns": active_end_ns,
            **instance_ids,
        }

    vm_ids = set(vms)
    overlap_start = max(vm["active_start_ns"] for vm in vms.values())
    overlap_end = min(vm["active_end_ns"] for vm in vms.values())
    overlap_ns = max(0, overlap_end - overlap_start)
    if overlap_ns == 0:
        reasons.append("the two VM activity windows did not overlap")

    low = min(normalized_service.values())
    high = max(normalized_service.values())
    if low <= 0 or not math.isfinite(low) or not math.isfinite(high):
        raise InfraError("normalized scheduler service is not finite and positive")
    service_skew = high / low - 1.0
    if service_skew > MAX_NORMALIZED_SERVICE_SKEW:
        reasons.append(
            "weighted fairness skew "
            f"{service_skew:.6f} exceeds {MAX_NORMALIZED_SERVICE_SKEW:.6f}"
        )

    trace: list[dict[str, Any]] = []
    last_timestamp: int | None = None
    seen_event_ids: set[str] = set()
    by_kind: dict[str, list[dict[str, Any]]] = {kind: [] for kind in TRACE_KINDS}
    for index, raw_event in enumerate(raw_trace):
        context = f"trace[{index}]"
        if not isinstance(raw_event, Mapping):
            raise InfraError(f"{context} must be an object")
        event_id = _string(raw_event, "event_id", context)
        if event_id in seen_event_ids:
            raise InfraError(f"duplicate trace event_id: {event_id}")
        seen_event_ids.add(event_id)
        timestamp_ns = _int(raw_event, "timestamp_ns", context, 1)
        if last_timestamp is not None and timestamp_ns <= last_timestamp:
            raise InfraError("trace timestamps must be strictly increasing in observation order")
        last_timestamp = timestamp_ns
        vm_id = _string(raw_event, "vm_id", context)
        if vm_id not in vm_ids:
            raise InfraError(f"{context}.vm_id references unknown VM {vm_id!r}")
        kind = _string(raw_event, "kind", context)
        if kind not in TRACE_KINDS:
            raise InfraError(f"{context}.kind has unknown value: {kind}")
        event = {
            "event_id": event_id,
            "timestamp_ns": timestamp_ns,
            "vm_id": vm_id,
            "kind": kind,
        }
        trace.append(event)
        by_kind[kind].append(event)

    admitted_ids = {event["vm_id"] for event in by_kind["admitted"]}
    work_ids = {event["vm_id"] for event in by_kind["work"]}
    if admitted_ids != vm_ids:
        raise InfraError("trace must contain an admission event for each VM")
    if work_ids != vm_ids:
        raise InfraError("trace must contain a work event for each VM")
    failures = by_kind["failure"]
    if len(failures) != 1:
        raise InfraError("trace must contain exactly one failed-VM event")
    failure = failures[0]
    peer_ids = vm_ids - {failure["vm_id"]}
    assert len(peer_ids) == 1
    peer_id = next(iter(peer_ids))
    progress = [
        event for event in by_kind["peer_progress"]
        if event["vm_id"] == peer_id and event["timestamp_ns"] > failure["timestamp_ns"]
    ]
    if not progress:
        reasons.append(f"{peer_id} made no traced progress after {failure['vm_id']} failed")
        failure_impact_ns: int | None = None
    else:
        failure_impact_ns = progress[0]["timestamp_ns"] - failure["timestamp_ns"]
        if failure_impact_ns >= MAX_FAILURE_IMPACT_NS:
            reasons.append(
                f"failed-VM impact {failure_impact_ns}ns is not below {MAX_FAILURE_IMPACT_NS}ns"
            )

    metrics = {
        "schema": SCHEMA_VERSION,
        "run_id": run_id,
        "shared_instances": shared_ids,
        "vm_count": len(vms),
        "vms": vms,
        "simultaneous_overlap_ns": overlap_ns,
        "normalized_service": normalized_service,
        "normalized_service_skew": service_skew,
        "failed_vm_id": failure["vm_id"],
        "surviving_vm_id": peer_id,
        "failure_impact_ns": failure_impact_ns,
        "trace_event_count": len(trace),
        "thresholds": {
            "max_normalized_service_skew": MAX_NORMALIZED_SERVICE_SKEW,
            "max_failure_impact_ns_exclusive": MAX_FAILURE_IMPACT_NS,
            "required_vm_count": VM_COUNT,
        },
    }
    return Verdict("FAIL" if reasons else "PASS", tuple(reasons), metrics)


def verify_bundle(bundle: Path) -> None:
    """Reject open, unsafe, symlinked, malformed, or digest-mismatched bundles."""
    try:
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        hashes = json.loads((bundle / "sha256sums.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InfraError(f"bundle metadata is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(hashes, dict):
        raise InfraError("bundle manifest and hashes must be JSON objects")
    if manifest.get("gate_id") != GATE_ID or manifest.get("schema") != SCHEMA_VERSION:
        raise InfraError("bundle manifest does not identify the H2 gate schema")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or any(not isinstance(name, str) for name in artifacts):
        raise InfraError("manifest.artifacts must be a string array")
    if artifacts != sorted(set(artifacts)):
        raise InfraError("manifest.artifacts must be unique and sorted")
    if any(
        not SAFE_ARTIFACT.fullmatch(name)
        or Path(name).name != name
        or name in {"manifest.json", "sha256sums.json"}
        for name in artifacts
    ):
        raise InfraError("manifest contains an unsafe or reserved artifact name")
    expected_files = set(artifacts) | {"manifest.json", "sha256sums.json"}
    try:
        actual_files = {
            path.name for path in bundle.iterdir() if path.is_file() or path.is_symlink()
        }
    except OSError as exc:
        raise InfraError(f"bundle directory is unreadable: {exc}") from exc
    if actual_files != expected_files:
        raise InfraError(
            "bundle artifact set mismatch; "
            f"missing={sorted(expected_files - actual_files)}, "
            f"unexpected={sorted(actual_files - expected_files)}"
        )
    expected_hashes = set(artifacts) | {"manifest.json"}
    if set(hashes) != expected_hashes:
        raise InfraError("bundle hash set does not match manifest")
    for name in sorted(expected_hashes):
        digest = hashes.get(name)
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise InfraError(f"bundle artifact is missing or is a symlink: {name}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise InfraError(f"invalid SHA-256 digest for {name}")
        if sha256(path) != digest:
            raise InfraError(f"SHA-256 mismatch for {name}")


def _write_metadata(
    bundle: Path,
    manifest: Mapping[str, Any],
    status: str,
    reasons: Sequence[str],
    metrics: Mapping[str, Any],
) -> None:
    write(bundle / "metrics.json", canonical_json(metrics))
    write(bundle / "result.json", canonical_json({
        "schema": SCHEMA_VERSION,
        "gate_id": GATE_ID,
        "status": status,
        "reasons": list(reasons),
        "claim_enabled": status == "PASS",
    }))
    artifacts = sorted(
        path.name for path in bundle.iterdir()
        if path.is_file() and path.name not in {"manifest.json", "sha256sums.json"}
    )
    value = dict(manifest)
    value["artifacts"] = artifacts
    write(bundle / "manifest.json", canonical_json(value))
    hashes = {
        name: sha256(bundle / name) for name in sorted(artifacts + ["manifest.json"])
    }
    write(bundle / "sha256sums.json", canonical_json(hashes))


def _timeout_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def run_bundle(output: Path, command: str, timeout: float) -> tuple[str, Path]:
    """Run one H2 observer command and retain all raw and classified evidence."""
    started = dt.datetime.now(dt.timezone.utc)
    provenance = collect_provenance(REPOSITORY)
    bundle = output.resolve() / f"h2-{started.strftime('%Y%m%dT%H%M%S.%fZ')}"
    bundle.mkdir(parents=True, exist_ok=False)
    write(bundle / "provenance.json", canonical_json(provenance))
    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "gate_id": GATE_ID,
        "started_utc": started.isoformat(),
        "command": command,
        "timeout_seconds": timeout,
        "run": None,
        "artifacts": [],
    }
    status = "INFRA_ERROR"
    reasons: list[str] = []
    metrics: Mapping[str, Any] = {}
    before = time.monotonic()
    try:
        if not provenance_is_reproducible(provenance):
            raise InfraError(
                "evidence source is not a clean reproducible commit: "
                + "; ".join(provenance.get("integrity_errors", []))
            )
        env = os.environ.copy()
        env.update({"INFINIGPU_H2_GATE": "1", "LC_ALL": "C"})
        try:
            result = subprocess.run(
                ["/bin/sh", "-c", command],
                cwd=REPOSITORY,
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            returncode = result.returncode
            timed_out = False
            stdout = result.stdout
            stderr = result.stderr
        except subprocess.TimeoutExpired as exc:
            returncode = None
            timed_out = True
            stdout = _timeout_text(exc.stdout)
            stderr = _timeout_text(exc.stderr)
        run_record = {
            "command": command,
            "duration_seconds": time.monotonic() - before,
            "returncode": returncode,
            "timed_out": timed_out,
        }
        manifest["run"] = run_record
        write(bundle / "observer.run.json", canonical_json(run_record))
        write(bundle / "observer.stdout.json", stdout.encode())
        write(bundle / "observer.stderr.log", stderr.encode())
        if timed_out:
            raise InfraError(f"H2 command timed out after {timeout}s")
        if returncode != 0:
            raise InfraError(f"H2 command exited {returncode}")
        verdict = evaluate(parse_document(stdout))
        status = verdict.status
        reasons = list(verdict.reasons)
        metrics = verdict.metrics
    except (InfraError, OSError) as exc:
        reasons = [str(exc)]

    finished = dt.datetime.now(dt.timezone.utc)
    manifest["finished_utc"] = finished.isoformat()
    manifest["wall_elapsed_seconds"] = (finished - started).total_seconds()
    _write_metadata(bundle, manifest, status, reasons, metrics)
    try:
        verify_bundle(bundle)
    except InfraError as exc:
        status = "INFRA_ERROR"
        reasons = [f"bundle self-verification failed: {exc}"]
        metrics = {}
        _write_metadata(bundle, manifest, status, reasons, metrics)
        verify_bundle(bundle)
    return status, bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", required=True, help="two-VM observer; emits one H2 JSON document")
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--output", type=Path, default=Path("h2-evidence"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    status, bundle = run_bundle(args.output, args.command, args.timeout)
    print(json.dumps({"status": status, "bundle": str(bundle)}, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "INFRA_ERROR": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
