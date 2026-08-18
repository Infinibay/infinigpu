#!/usr/bin/env python3
"""Fail-closed A5000 isolation, recovery, leak, and 72-hour soak gate.

This gate is intentionally separate from functional rendering gates.  It runs one
external observer (passed as an argv after ``--``), retains its raw output, and
classifies a schema-1 security campaign.  A command exit of zero is never enough.

The observer must emit exactly one JSON object with this shape (irrelevant detail
may be added, but every field below is mandatory)::

  {
    "schema": 1, "type": "security-campaign", "run_id": "...",
    "completed": true,
    "platform": {
      "gpu_vendor": "NVIDIA", "gpu_model": "RTX A5000", "gpu_uuid": "GPU-...",
      "driver_version": "...", "physical_gpu_observed": true,
      "mps_enabled": false, "vm_count": 2,
      "device_process_count": 2, "gpu_context_count": 2,
      "distinct_processes": true, "distinct_contexts": true
    },
    "controls": {
      "abi_fuzz": {"completed": true, "cases": 1, "violations": 0,
                   "invalid_cases": 1, "rejected_cases": 1,
                   "host_crashes": 0, "cross_vm_effects": 0},
      "dma_fuzz": { ...same counters... },
      "shader_fuzz": {"completed": true, "cases": 1, "violations": 0,
                      "faults_injected": 1, "faults_detected": 1,
                      "host_crashes": 0, "cross_vm_effects": 0},
      "vram_reuse": {"completed": true, "cases": 1, "violations": 0,
                     "reuse_cycles": 1, "stale_reads": 0},
      "lifecycle": {"completed": true, "cases": 3, "violations": 0,
                    "attach_cycles": 1, "detach_cycles": 1,
                    "restart_cycles": 1, "failed_cycles": 0},
      "cross_vm": {"completed": true, "cases": 1, "violations": 0,
                   "escape_attempts": 1, "unauthorized_successes": 0,
                   "peer_corruptions": 0},
      "recovery": {"completed": true, "cases": 1, "violations": 0,
                   "faults_injected": 1, "faults_detected": 1,
                   "false_healthy": 0, "incidents": [
          {"incident_id": "...", "provoking_vm": "vm-a", "contained": true,
           "detected": true, "automatically_recovered": true,
           "mttd_ms": 1.0, "mttr_ms": 2.0, "xid_code": null,
           "reset_scope": "context", "affected_vms": ["vm-a"]}
        ]},
      "leaks": {"completed": true, "cases": 1, "violations": 0,
                "baseline": {"vram_bytes": 0, "fd_count": 1, "thread_count": 1},
                "final": {"vram_bytes": 0, "fd_count": 1, "thread_count": 1}},
      "soak": {"completed": true, "cases": 1, "violations": 0,
               "elapsed_seconds": 259200.0, "sample_count": 865,
               "max_sample_gap_seconds": 300.0, "interruptions": 0}
    }
  }

Malformed, incomplete, timed-out, wrong-command, or unverifiable evidence is
``INFRA_ERROR``.  Complete evidence of a violated control is ``FAIL``.  ``PASS``
requires a physical RTX A5000, separate process/context per VM, every required
control, no isolation or leak violation, full fault detection, automatic recovery
of every contained fault, and a continuously sampled soak of at least 72 hours.
This is software-containment evidence, not a claim of physical isolation: every
fault records its observed Xid/reset blast radius, including device-wide events.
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

# Keep this file directly executable while exposing its adjacent test tree as
# ``scripts.security_gate.tests``.  A normal ``security_gate/__init__.py`` package
# would shadow this CLI module during import.
__path__ = [str(Path(__file__).with_suffix(""))]

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from scripts.gate_provenance import collect_provenance, provenance_is_reproducible

SCHEMA_VERSION = 1
GATE_ID = "IG-SEC-A5000"
MIN_SOAK_SECONDS = 72 * 60 * 60
MAX_SOAK_SAMPLE_GAP_SECONDS = 300.0
REQUIRED_CONTROLS = (
    "abi_fuzz",
    "dma_fuzz",
    "shader_fuzz",
    "vram_reuse",
    "lifecycle",
    "cross_vm",
    "recovery",
    "leaks",
    "soak",
)
RESET_SCOPES = frozenset({"none", "context", "engine", "device"})
SAFE_ARTIFACT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


class InfraError(Exception):
    """The lab did not produce complete, trustworthy security evidence."""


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


def _bool(value: Mapping[str, Any], key: str, context: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        raise InfraError(f"{context}.{key} must be boolean")
    return item


def _int(value: Mapping[str, Any], key: str, context: str, minimum: int = 0) -> int:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
        raise InfraError(f"{context}.{key} must be an integer >= {minimum}")
    return item


def _number(
    value: Mapping[str, Any], key: str, context: str, minimum: float = 0.0
) -> float:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, (int, float)):
        raise InfraError(f"{context}.{key} must be a finite number >= {minimum}")
    result = float(item)
    if not math.isfinite(result) or result < minimum:
        raise InfraError(f"{context}.{key} must be a finite number >= {minimum}")
    return result


def parse_document(stdout: str) -> dict[str, Any]:
    if not stdout.strip():
        raise InfraError("security observer produced empty stdout")
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise InfraError(
            f"security observer stdout is not exactly one JSON document: {exc.msg}"
        ) from exc
    if not isinstance(value, dict):
        raise InfraError("security campaign document must be a JSON object")
    return value


def _base_control(
    controls: Mapping[str, Any], name: str, reasons: list[str]
) -> tuple[Mapping[str, Any], int]:
    raw = controls.get(name)
    context = f"controls.{name}"
    if not isinstance(raw, Mapping):
        raise InfraError(f"{context} must be an object")
    if _bool(raw, "completed", context) is not True:
        raise InfraError(f"{context} did not report completed=true")
    cases = _int(raw, "cases", context, 1)
    violations = _int(raw, "violations", context)
    if violations:
        reasons.append(f"{name} reported {violations} violation(s)")
    return raw, cases


def _evaluate_fuzz(
    controls: Mapping[str, Any], name: str, reasons: list[str]
) -> dict[str, Any]:
    control, cases = _base_control(controls, name, reasons)
    context = f"controls.{name}"
    invalid = _int(control, "invalid_cases", context, 1)
    rejected = _int(control, "rejected_cases", context)
    crashes = _int(control, "host_crashes", context)
    cross_vm = _int(control, "cross_vm_effects", context)
    if invalid > cases:
        raise InfraError(f"{context}.invalid_cases cannot exceed cases")
    if rejected > invalid:
        raise InfraError(f"{context}.rejected_cases cannot exceed invalid_cases")
    if rejected != invalid:
        reasons.append(f"{name} rejected {rejected}/{invalid} invalid cases")
    if crashes:
        reasons.append(f"{name} caused {crashes} host/device-process crash(es)")
    if cross_vm:
        reasons.append(f"{name} affected a peer VM {cross_vm} time(s)")
    return {
        "cases": cases,
        "invalid_cases": invalid,
        "rejected_cases": rejected,
        "host_crashes": crashes,
        "cross_vm_effects": cross_vm,
    }


def _evaluate_incidents(
    control: Mapping[str, Any], vm_count: int, reasons: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    context = "controls.recovery"
    injected = _int(control, "faults_injected", context, 1)
    detected_total = _int(control, "faults_detected", context)
    false_healthy = _int(control, "false_healthy", context)
    raw_incidents = control.get("incidents")
    if not isinstance(raw_incidents, list) or len(raw_incidents) != injected:
        raise InfraError(f"{context}.incidents must contain one record per injected fault")
    if detected_total > injected:
        raise InfraError(f"{context}.faults_detected cannot exceed faults_injected")
    if detected_total != injected:
        reasons.append(f"recovery detected {detected_total}/{injected} injected faults")
    if false_healthy:
        reasons.append(f"recovery left {false_healthy} fault(s) falsely healthy")

    incidents: list[dict[str, Any]] = []
    ids: set[str] = set()
    detected_records = 0
    for index, raw in enumerate(raw_incidents):
        item_context = f"{context}.incidents[{index}]"
        if not isinstance(raw, Mapping):
            raise InfraError(f"{item_context} must be an object")
        incident_id = _string(raw, "incident_id", item_context)
        if incident_id in ids:
            raise InfraError(f"duplicate recovery incident_id: {incident_id}")
        ids.add(incident_id)
        provoking_vm = _string(raw, "provoking_vm", item_context)
        contained = _bool(raw, "contained", item_context)
        detected = _bool(raw, "detected", item_context)
        recovered = _bool(raw, "automatically_recovered", item_context)
        mttd_ms = _number(raw, "mttd_ms", item_context)
        mttr_ms = _number(raw, "mttr_ms", item_context)
        xid = raw.get("xid_code")
        if xid is not None and (isinstance(xid, bool) or not isinstance(xid, int) or xid <= 0):
            raise InfraError(f"{item_context}.xid_code must be null or a positive integer")
        reset_scope = _string(raw, "reset_scope", item_context)
        if reset_scope not in RESET_SCOPES:
            raise InfraError(
                f"{item_context}.reset_scope must be one of {sorted(RESET_SCOPES)}"
            )
        affected = raw.get("affected_vms")
        if (
            not isinstance(affected, list)
            or not affected
            or len(affected) > vm_count
            or any(not isinstance(vm, str) or not vm.strip() for vm in affected)
            or len(set(affected)) != len(affected)
        ):
            raise InfraError(
                f"{item_context}.affected_vms must be a non-empty unique VM string array"
            )
        if provoking_vm not in affected:
            raise InfraError(f"{item_context}.affected_vms must include provoking_vm")
        detected_records += int(detected)
        if not detected:
            reasons.append(f"incident {incident_id} was not detected")
        if contained and not recovered:
            reasons.append(f"contained incident {incident_id} did not recover automatically")
        if contained and len(affected) != 1:
            reasons.append(
                f"contained incident {incident_id} affected {len(affected)} VMs instead of one"
            )
        if reset_scope == "device" and len(affected) != vm_count:
            reasons.append(
                f"device reset incident {incident_id} does not report the full {vm_count}-VM radius"
            )
        incidents.append({
            "incident_id": incident_id,
            "provoking_vm": provoking_vm,
            "contained": contained,
            "detected": detected,
            "automatically_recovered": recovered,
            "mttd_ms": mttd_ms,
            "mttr_ms": mttr_ms,
            "xid_code": xid,
            "reset_scope": reset_scope,
            "affected_vms": list(affected),
            "impact_vm_count": len(affected),
        })
    if detected_records != detected_total:
        raise InfraError(
            f"{context}.faults_detected disagrees with incident detection records"
        )
    contained_incidents = [item for item in incidents if item["contained"]]
    recovered_contained = sum(item["automatically_recovered"] for item in contained_incidents)
    return incidents, {
        "faults_injected": injected,
        "faults_detected": detected_total,
        "detection_rate": detected_total / injected,
        "false_healthy": false_healthy,
        "contained_faults": len(contained_incidents),
        "contained_faults_automatically_recovered": recovered_contained,
        "mttd_ms_mean": sum(item["mttd_ms"] for item in incidents) / len(incidents),
        "mttr_ms_mean": sum(item["mttr_ms"] for item in incidents) / len(incidents),
    }


def evaluate(document: Mapping[str, Any]) -> Verdict:
    """Classify one complete campaign without executing external commands."""
    if document.get("schema") != SCHEMA_VERSION:
        raise InfraError(f"document.schema must be {SCHEMA_VERSION}")
    if document.get("type") != "security-campaign":
        raise InfraError("document.type must be security-campaign")
    if document.get("completed") is not True:
        raise InfraError("security campaign did not report completed=true")
    run_id = _string(document, "run_id", "document")
    platform = document.get("platform")
    controls = document.get("controls")
    if not isinstance(platform, Mapping):
        raise InfraError("platform must be an object")
    if not isinstance(controls, Mapping):
        raise InfraError("controls must be an object")
    missing = set(REQUIRED_CONTROLS) - controls.keys()
    extra = controls.keys() - set(REQUIRED_CONTROLS)
    if missing or extra:
        raise InfraError(
            f"control set mismatch; missing={sorted(missing)}, unexpected={sorted(extra)}"
        )

    reasons: list[str] = []
    vendor = _string(platform, "gpu_vendor", "platform")
    model = _string(platform, "gpu_model", "platform")
    gpu_uuid = _string(platform, "gpu_uuid", "platform")
    driver = _string(platform, "driver_version", "platform")
    physical = _bool(platform, "physical_gpu_observed", "platform")
    mps = _bool(platform, "mps_enabled", "platform")
    vm_count = _int(platform, "vm_count", "platform", 2)
    process_count = _int(platform, "device_process_count", "platform", 1)
    context_count = _int(platform, "gpu_context_count", "platform", 1)
    distinct_processes = _bool(platform, "distinct_processes", "platform")
    distinct_contexts = _bool(platform, "distinct_contexts", "platform")
    if "nvidia" not in vendor.lower() or "a5000" not in model.lower():
        reasons.append(f"campaign GPU is not an NVIDIA RTX A5000: {vendor} {model}")
    if not physical:
        reasons.append("campaign did not observe the physical GPU")
    if mps:
        reasons.append("NVIDIA MPS was enabled")
    if process_count != vm_count or not distinct_processes:
        reasons.append(
            f"device process isolation is not one distinct process per VM: {process_count}/{vm_count}"
        )
    if context_count != vm_count or not distinct_contexts:
        reasons.append(
            f"GPU context isolation is not one distinct context per VM: {context_count}/{vm_count}"
        )

    control_metrics: dict[str, Any] = {}
    for name in ("abi_fuzz", "dma_fuzz"):
        control_metrics[name] = _evaluate_fuzz(controls, name, reasons)

    shader, shader_cases = _base_control(controls, "shader_fuzz", reasons)
    shader_injected = _int(shader, "faults_injected", "controls.shader_fuzz", 1)
    shader_detected = _int(shader, "faults_detected", "controls.shader_fuzz")
    shader_crashes = _int(shader, "host_crashes", "controls.shader_fuzz")
    shader_cross_vm = _int(shader, "cross_vm_effects", "controls.shader_fuzz")
    if shader_injected > shader_cases or shader_detected > shader_injected:
        raise InfraError("shader_fuzz fault counters exceed their denominator")
    if shader_detected != shader_injected:
        reasons.append(
            f"shader_fuzz detected {shader_detected}/{shader_injected} injected faults"
        )
    if shader_crashes:
        reasons.append(f"shader_fuzz caused {shader_crashes} host/device-process crash(es)")
    if shader_cross_vm:
        reasons.append(f"shader_fuzz affected a peer VM {shader_cross_vm} time(s)")
    control_metrics["shader_fuzz"] = {
        "cases": shader_cases,
        "faults_injected": shader_injected,
        "faults_detected": shader_detected,
        "host_crashes": shader_crashes,
        "cross_vm_effects": shader_cross_vm,
    }

    reuse, reuse_cases = _base_control(controls, "vram_reuse", reasons)
    reuse_cycles = _int(reuse, "reuse_cycles", "controls.vram_reuse", 1)
    stale_reads = _int(reuse, "stale_reads", "controls.vram_reuse")
    if reuse_cycles > reuse_cases:
        raise InfraError("vram_reuse.reuse_cycles cannot exceed cases")
    if stale_reads:
        reasons.append(f"vram_reuse observed {stale_reads} stale cross-allocation read(s)")
    control_metrics["vram_reuse"] = {
        "cases": reuse_cases, "reuse_cycles": reuse_cycles, "stale_reads": stale_reads,
    }

    lifecycle, lifecycle_cases = _base_control(controls, "lifecycle", reasons)
    lifecycle_values = {
        key: _int(lifecycle, key, "controls.lifecycle", 1)
        for key in ("attach_cycles", "detach_cycles", "restart_cycles")
    }
    failed_cycles = _int(lifecycle, "failed_cycles", "controls.lifecycle")
    if sum(lifecycle_values.values()) > lifecycle_cases:
        raise InfraError("lifecycle cycle counters exceed cases")
    if failed_cycles:
        reasons.append(f"lifecycle reported {failed_cycles} failed cycle(s)")
    control_metrics["lifecycle"] = {
        "cases": lifecycle_cases, **lifecycle_values, "failed_cycles": failed_cycles,
    }

    cross, cross_cases = _base_control(controls, "cross_vm", reasons)
    attempts = _int(cross, "escape_attempts", "controls.cross_vm", 1)
    unauthorized = _int(cross, "unauthorized_successes", "controls.cross_vm")
    corruptions = _int(cross, "peer_corruptions", "controls.cross_vm")
    if attempts > cross_cases or unauthorized > attempts:
        raise InfraError("cross_vm counters exceed their denominator")
    if unauthorized:
        reasons.append(f"cross_vm observed {unauthorized} unauthorized success(es)")
    if corruptions:
        reasons.append(f"cross_vm observed {corruptions} peer corruption(s)")
    control_metrics["cross_vm"] = {
        "cases": cross_cases,
        "escape_attempts": attempts,
        "unauthorized_successes": unauthorized,
        "peer_corruptions": corruptions,
    }

    recovery, recovery_cases = _base_control(controls, "recovery", reasons)
    incidents, recovery_metrics = _evaluate_incidents(recovery, vm_count, reasons)
    if recovery_metrics["faults_injected"] > recovery_cases:
        raise InfraError("recovery.faults_injected cannot exceed cases")
    control_metrics["recovery"] = {
        "cases": recovery_cases, **recovery_metrics, "incidents": incidents,
    }

    leaks, leak_cases = _base_control(controls, "leaks", reasons)
    leak_metrics: dict[str, Any] = {"cases": leak_cases}
    for phase in ("baseline", "final"):
        raw = leaks.get(phase)
        if not isinstance(raw, Mapping):
            raise InfraError(f"controls.leaks.{phase} must be an object")
        leak_metrics[phase] = {
            key: _int(raw, key, f"controls.leaks.{phase}")
            for key in ("vram_bytes", "fd_count", "thread_count")
        }
    leak_metrics["delta"] = {
        key: leak_metrics["final"][key] - leak_metrics["baseline"][key]
        for key in ("vram_bytes", "fd_count", "thread_count")
    }
    for key, delta in leak_metrics["delta"].items():
        if delta != 0:
            reasons.append(f"leaks {key} delta is {delta}, expected zero")
    control_metrics["leaks"] = leak_metrics

    soak, soak_cases = _base_control(controls, "soak", reasons)
    elapsed = _number(soak, "elapsed_seconds", "controls.soak")
    samples = _int(soak, "sample_count", "controls.soak", 1)
    max_gap = _number(soak, "max_sample_gap_seconds", "controls.soak")
    interruptions = _int(soak, "interruptions", "controls.soak")
    minimum_samples = math.floor(elapsed / MAX_SOAK_SAMPLE_GAP_SECONDS) + 1
    if elapsed < MIN_SOAK_SECONDS:
        reasons.append(
            f"soak elapsed {elapsed:.3f}s is below required {MIN_SOAK_SECONDS}s"
        )
    if max_gap > MAX_SOAK_SAMPLE_GAP_SECONDS:
        reasons.append(
            f"soak sample gap {max_gap:.3f}s exceeds {MAX_SOAK_SAMPLE_GAP_SECONDS:.3f}s"
        )
    if samples < minimum_samples:
        reasons.append(
            f"soak has {samples} samples; at least {minimum_samples} are required for its duration"
        )
    if interruptions:
        reasons.append(f"soak reported {interruptions} interruption(s)")
    control_metrics["soak"] = {
        "cases": soak_cases,
        "elapsed_seconds": elapsed,
        "sample_count": samples,
        "minimum_sample_count": minimum_samples,
        "max_sample_gap_seconds": max_gap,
        "interruptions": interruptions,
    }

    metrics = {
        "schema": SCHEMA_VERSION,
        "run_id": run_id,
        "platform": {
            "gpu_vendor": vendor,
            "gpu_model": model,
            "gpu_uuid": gpu_uuid,
            "driver_version": driver,
            "physical_gpu_observed": physical,
            "mps_enabled": mps,
            "vm_count": vm_count,
            "device_process_count": process_count,
            "gpu_context_count": context_count,
            "distinct_processes": distinct_processes,
            "distinct_contexts": distinct_contexts,
        },
        "controls": control_metrics,
        "thresholds": {
            "minimum_soak_seconds": MIN_SOAK_SECONDS,
            "maximum_soak_sample_gap_seconds": MAX_SOAK_SAMPLE_GAP_SECONDS,
            "required_controls": list(REQUIRED_CONTROLS),
            "required_leak_delta": 0,
            "required_violation_count": 0,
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
        raise InfraError("bundle manifest does not identify the security gate schema")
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
        "claim_scope": "software containment on Linux/QEMU-KVM/NVIDIA RTX A5000",
        "physical_isolation_claimed": False,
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


def run_bundle(output: Path, command: Sequence[str], timeout: float) -> tuple[str, Path]:
    """Run one observer argv and retain all raw and classified evidence."""
    started = dt.datetime.now(dt.timezone.utc)
    provenance = collect_provenance(REPOSITORY)
    bundle = output.resolve() / f"security-{started.strftime('%Y%m%dT%H%M%S.%fZ')}"
    bundle.mkdir(parents=True, exist_ok=False)
    write(bundle / "provenance.json", canonical_json(provenance))
    command_argv = list(command)
    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "gate_id": GATE_ID,
        "started_utc": started.isoformat(),
        "command_argv": command_argv,
        "timeout_seconds": timeout,
        "run": None,
        "artifacts": [],
    }
    status = "INFRA_ERROR"
    reasons: list[str] = []
    metrics: Mapping[str, Any] = {}
    before = time.monotonic()
    try:
        if not command_argv or any(not isinstance(arg, str) or not arg for arg in command_argv):
            raise InfraError("observer command argv must contain non-empty strings")
        if timeout <= 0 or not math.isfinite(timeout):
            raise InfraError("observer timeout must be finite and positive")
        if not provenance_is_reproducible(provenance):
            raise InfraError(
                "evidence source is not a clean reproducible commit: "
                + "; ".join(provenance.get("integrity_errors", []))
            )
        env = os.environ.copy()
        env.update({"INFINIGPU_SECURITY_GATE": "1", "LC_ALL": "C"})
        try:
            result = subprocess.run(
                command_argv,
                cwd=REPOSITORY,
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
                shell=False,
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
            "command_argv": command_argv,
            "duration_seconds": time.monotonic() - before,
            "returncode": returncode,
            "timed_out": timed_out,
        }
        manifest["run"] = run_record
        write(bundle / "observer.run.json", canonical_json(run_record))
        write(bundle / "observer.stdout.json", stdout.encode())
        write(bundle / "observer.stderr.log", stderr.encode())
        if timed_out:
            raise InfraError(f"security observer timed out after {timeout}s")
        if returncode != 0:
            raise InfraError(f"security observer exited {returncode}")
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
    parser.add_argument("--timeout", type=float, default=MIN_SOAK_SECONDS + 3600.0)
    parser.add_argument("--output", type=Path, default=Path("security-evidence"))
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="observer argv after --; it must emit one security-campaign JSON document",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("an observer command argv is required after --")
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("--timeout must be finite and positive")
    status, bundle = run_bundle(args.output, command, args.timeout)
    print(json.dumps({"status": status, "bundle": str(bundle)}, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "INFRA_ERROR": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
