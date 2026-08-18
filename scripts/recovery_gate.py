#!/usr/bin/env python3
"""Fail-closed physical recovery campaign gate for Infinigpu.

The external observer (passed as an argv after ``--``) must emit exactly one
schema-2 JSON document.  The document predeclares every injected fault and
contains one correlated observation per fault, including raw generation,
quarantine, stale-event, resource-release, identity-reuse and fresh-frame
records.  This gate derives detection
rate, MTTD, MTTR, and blast radius from timestamps and VM identities; it does
not trust observer-supplied aggregate metrics.

Incomplete or internally inconsistent evidence is ``INFRA_ERROR``.  A complete
campaign with missed detection, a false-healthy interval, failed containment,
or a contained fault without automatic recovery is ``FAIL``.  Only ``PASS``
produces an enabled claim in a closed, SHA-256-verifiable bundle.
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

SCHEMA_VERSION = 2
GATE_ID = "IG-RECOVERY-A5000"
DOCUMENT_TYPE = "recovery-campaign"
SAFE_ARTIFACT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
HEALTH_STATES = frozenset({"healthy", "unhealthy", "recovering"})
REQUIRED_FAULT_TYPES = frozenset({"device-reset", "qemu-mid-protocol-death", "reconnect"})
STALE_EVENT_KINDS = frozenset({"mapping", "handle", "submit", "fence", "irq", "completion"})
RELEASED_RESOURCE_KINDS = ("tickets", "vram_bytes", "contexts", "scanouts", "targets")
NON_REUSED_IDENTITIES = ("handle", "mapping", "iova")


class InfraError(Exception):
    """The lab did not produce complete, trustworthy recovery evidence."""


@dataclasses.dataclass(frozen=True)
class Verdict:
    """Classification and independently derived campaign metrics."""

    status: str
    reasons: tuple[str, ...]
    metrics: Mapping[str, Any]


def canonical_json(value: Any) -> bytes:
    """Serialize deterministic JSON suitable for hashing."""
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode()


def write(path: Path, data: bytes) -> None:
    """Write and flush one evidence artifact."""
    path.write_bytes(data)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def sha256(path: Path) -> str:
    """Return the lowercase SHA-256 digest of a file."""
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


def _optional_int(
    value: Mapping[str, Any], key: str, context: str, minimum: int = 0
) -> int | None:
    item = value.get(key)
    if item is None:
        return None
    if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
        raise InfraError(f"{context}.{key} must be null or an integer >= {minimum}")
    return item


def _string_array(
    value: Mapping[str, Any], key: str, context: str, *, allow_empty: bool = False
) -> list[str]:
    raw = value.get(key)
    if (
        not isinstance(raw, list)
        or (not allow_empty and not raw)
        or any(not isinstance(item, str) or not item.strip() for item in raw)
    ):
        qualifier = "possibly empty" if allow_empty else "non-empty"
        raise InfraError(f"{context}.{key} must be a {qualifier} string array")
    result = [item.strip() for item in raw]
    if len(result) != len(set(result)):
        raise InfraError(f"{context}.{key} must contain unique values")
    return result


def parse_document(stdout: str) -> dict[str, Any]:
    """Parse exactly one observer JSON object."""
    if not stdout.strip():
        raise InfraError("recovery observer produced empty stdout")
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise InfraError(
            f"recovery observer stdout is not exactly one JSON document: {exc.msg}"
        ) from exc
    if not isinstance(value, dict):
        raise InfraError("recovery campaign document must be a JSON object")
    return value


def _validate_platform(platform: Mapping[str, Any], reasons: list[str]) -> list[str]:
    vendor = _string(platform, "gpu_vendor", "platform")
    model = _string(platform, "gpu_model", "platform")
    _string(platform, "gpu_uuid", "platform")
    _string(platform, "driver_version", "platform")
    operating_system = _string(platform, "operating_system", "platform")
    hypervisor = _string(platform, "hypervisor", "platform")
    physical = _bool(platform, "physical_gpu_observed", "platform")
    vm_ids = _string_array(platform, "vm_ids", "platform")
    if len(vm_ids) < 2:
        raise InfraError("platform.vm_ids must identify at least two VMs")
    if "nvidia" not in vendor.lower() or "a5000" not in model.lower():
        reasons.append(f"campaign GPU is not an NVIDIA RTX A5000: {vendor} {model}")
    if "linux" not in operating_system.lower():
        reasons.append(f"campaign operating system is not Linux: {operating_system}")
    normalized_hypervisor = hypervisor.lower().replace("_", "-")
    if "qemu" not in normalized_hypervisor or "kvm" not in normalized_hypervisor:
        reasons.append(f"campaign hypervisor is not QEMU/KVM: {hypervisor}")
    if not physical:
        reasons.append("campaign did not observe the physical GPU")
    return vm_ids


def _validate_catalog(
    raw_catalog: Any, vm_ids: set[str]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if not isinstance(raw_catalog, list) or not raw_catalog:
        raise InfraError("fault_catalog must be a non-empty array")
    catalog: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(raw_catalog):
        context = f"fault_catalog[{index}]"
        if not isinstance(raw, Mapping):
            raise InfraError(f"{context} must be an object")
        fault_id = _string(raw, "fault_id", context)
        if fault_id in by_id:
            raise InfraError(f"duplicate fault_catalog fault_id: {fault_id}")
        target_vm = _string(raw, "target_vm", context)
        if target_vm not in vm_ids:
            raise InfraError(f"{context}.target_vm references unknown VM {target_vm!r}")
        fault_type = _string(raw, "fault_type", context)
        expected_contained = _bool(raw, "expected_contained", context)
        item = {
            "fault_id": fault_id,
            "target_vm": target_vm,
            "fault_type": fault_type,
            "expected_contained": expected_contained,
        }
        catalog.append(item)
        by_id[fault_id] = item
    return catalog, by_id


def _validate_health_trace(
    raw_trace: Any,
    context: str,
    injection_ns: int,
    detection_ns: int | None,
    recovery_ns: int | None,
) -> tuple[list[dict[str, Any]], bool, bool, bool]:
    if not isinstance(raw_trace, list) or not raw_trace:
        raise InfraError(f"{context}.health_trace must be a non-empty array")
    trace: list[dict[str, Any]] = []
    last_timestamp: int | None = None
    for index, raw in enumerate(raw_trace):
        item_context = f"{context}.health_trace[{index}]"
        if not isinstance(raw, Mapping):
            raise InfraError(f"{item_context} must be an object")
        timestamp_ns = _int(raw, "timestamp_ns", item_context, 1)
        state = _string(raw, "state", item_context)
        if state not in HEALTH_STATES:
            raise InfraError(
                f"{item_context}.state must be one of {sorted(HEALTH_STATES)}"
            )
        if last_timestamp is not None and timestamp_ns <= last_timestamp:
            raise InfraError(f"{context}.health_trace timestamps must strictly increase")
        last_timestamp = timestamp_ns
        trace.append({"timestamp_ns": timestamp_ns, "state": state})

    before = [item for item in trace if item["timestamp_ns"] < injection_ns]
    if not before:
        raise InfraError(f"{context}.health_trace lacks a pre-injection sample")
    health_before = before[-1]["state"] == "healthy"

    if detection_ns is None:
        false_healthy = any(
            item["timestamp_ns"] >= injection_ns and item["state"] == "healthy"
            for item in trace
        )
        unhealthy_during = any(
            item["timestamp_ns"] >= injection_ns and item["state"] == "unhealthy"
            for item in trace
        )
    else:
        false_healthy = any(
            injection_ns <= item["timestamp_ns"] < detection_ns
            and item["state"] == "healthy"
            for item in trace
        )
        unhealthy_during = any(
            injection_ns <= item["timestamp_ns"] <= detection_ns
            and item["state"] == "unhealthy"
            for item in trace
        )

    health_after = False
    if recovery_ns is not None:
        health_after = any(
            item["timestamp_ns"] >= recovery_ns and item["state"] == "healthy"
            for item in trace
        )
    return trace, health_before, unhealthy_during, false_healthy or not health_after


def _validate_negative_evidence(
    raw: Any, context: str, reasons: list[str]
) -> dict[str, Any]:
    """Validate raw reset-boundary observations; bad behavior is FAIL, absence is infra."""
    if not isinstance(raw, Mapping):
        raise InfraError(f"{context}.negative_evidence must be an object (schema 2 required)")

    generation = raw.get("generation")
    if not isinstance(generation, Mapping):
        raise InfraError(f"{context}.negative_evidence.generation must be an object")
    old_generation = _int(generation, "before", f"{context}.negative_evidence.generation")
    new_generation = _int(generation, "after", f"{context}.negative_evidence.generation")
    if new_generation <= old_generation:
        reasons.append(f"{context} did not advance the recovery generation")

    quarantine = raw.get("quarantine")
    if not isinstance(quarantine, Mapping):
        raise InfraError(f"{context}.negative_evidence.quarantine must be an object")
    submit_attempted = _bool(quarantine, "submit_attempted", f"{context}.negative_evidence.quarantine")
    submit_accepted = _bool(quarantine, "submit_accepted", f"{context}.negative_evidence.quarantine")
    ready_ns = _int(quarantine, "ready_ns", f"{context}.negative_evidence.quarantine", 1)
    if not submit_attempted:
        reasons.append(f"{context} did not attempt a submit during quarantine")
    if submit_accepted:
        reasons.append(f"{context} accepted a submit during quarantine")

    raw_attempts = raw.get("stale_attempts")
    if not isinstance(raw_attempts, list):
        raise InfraError(f"{context}.negative_evidence.stale_attempts must be an array")
    attempts: list[dict[str, Any]] = []
    seen_kinds: set[str] = set()
    for index, attempt in enumerate(raw_attempts):
        item_context = f"{context}.negative_evidence.stale_attempts[{index}]"
        if not isinstance(attempt, Mapping):
            raise InfraError(f"{item_context} must be an object")
        kind = _string(attempt, "kind", item_context)
        if kind not in STALE_EVENT_KINDS or kind in seen_kinds:
            raise InfraError(f"{item_context}.kind must uniquely cover {sorted(STALE_EVENT_KINDS)}")
        seen_kinds.add(kind)
        event_generation = _int(attempt, "generation", item_context)
        accepted = _bool(attempt, "accepted", item_context)
        if event_generation != old_generation:
            raise InfraError(f"{item_context}.generation must equal the pre-fault generation")
        if accepted:
            reasons.append(f"{context} accepted stale {kind} evidence")
        attempts.append({"kind": kind, "generation": event_generation, "accepted": accepted})
    if seen_kinds != STALE_EVENT_KINDS:
        raise InfraError(
            f"{context}.negative_evidence.stale_attempts does not cover all stale event kinds"
        )

    resources = raw.get("resources_after_reset")
    if not isinstance(resources, Mapping):
        raise InfraError(f"{context}.negative_evidence.resources_after_reset must be an object")
    resource_counts: dict[str, int] = {}
    for kind in RELEASED_RESOURCE_KINDS:
        count = _int(resources, kind, f"{context}.negative_evidence.resources_after_reset")
        resource_counts[kind] = count
        if count != 0:
            reasons.append(f"{context} retained {kind} after recovery")

    identities = raw.get("identity_pairs")
    if not isinstance(identities, Mapping):
        raise InfraError(f"{context}.negative_evidence.identity_pairs must be an object")
    identity_pairs: dict[str, dict[str, str]] = {}
    for kind in NON_REUSED_IDENTITIES:
        pair = identities.get(kind)
        pair_context = f"{context}.negative_evidence.identity_pairs.{kind}"
        if not isinstance(pair, Mapping):
            raise InfraError(f"{pair_context} must be an object")
        old_value = _string(pair, "before", pair_context)
        new_value = _string(pair, "after", pair_context)
        if old_value == new_value:
            reasons.append(f"{context} reused {kind} across recovery generations")
        identity_pairs[kind] = {"before": old_value, "after": new_value}

    frame = raw.get("first_frame")
    if not isinstance(frame, Mapping):
        raise InfraError(f"{context}.negative_evidence.first_frame must be an object")
    frame_generation = _int(frame, "generation", f"{context}.negative_evidence.first_frame")
    frame_timestamp_ns = _int(frame, "timestamp_ns", f"{context}.negative_evidence.first_frame", 1)
    frame_complete = _bool(frame, "complete", f"{context}.negative_evidence.first_frame")
    frame_fresh = _bool(frame, "fresh", f"{context}.negative_evidence.first_frame")
    if frame_generation != new_generation:
        reasons.append(f"{context} first frame belongs to the wrong generation")
    if not frame_complete:
        reasons.append(f"{context} first post-recovery frame was incomplete")
    if not frame_fresh:
        reasons.append(f"{context} first post-recovery frame was stale")
    if ready_ns <= frame_timestamp_ns:
        reasons.append(f"{context} became ready before the first complete fresh frame")

    return {
        "generation": {"before": old_generation, "after": new_generation},
        "quarantine": {
            "submit_attempted": submit_attempted,
            "submit_accepted": submit_accepted,
            "ready_ns": ready_ns,
        },
        "stale_attempts": attempts,
        "resources_after_reset": resource_counts,
        "identity_pairs": identity_pairs,
        "first_frame": {
            "generation": frame_generation,
            "timestamp_ns": frame_timestamp_ns,
            "complete": frame_complete,
            "fresh": frame_fresh,
        },
    }


def evaluate(document: Mapping[str, Any]) -> Verdict:
    """Classify a complete campaign and derive all recovery metrics."""
    if document.get("schema") != SCHEMA_VERSION:
        raise InfraError(f"document.schema must be {SCHEMA_VERSION}")
    if document.get("type") != DOCUMENT_TYPE:
        raise InfraError(f"document.type must be {DOCUMENT_TYPE}")
    if document.get("completed") is not True:
        raise InfraError("recovery campaign did not report completed=true")
    run_id = _string(document, "run_id", "document")
    platform = document.get("platform")
    if not isinstance(platform, Mapping):
        raise InfraError("platform must be an object")

    reasons: list[str] = []
    vm_ids_list = _validate_platform(platform, reasons)
    vm_ids = set(vm_ids_list)
    catalog, catalog_by_id = _validate_catalog(document.get("fault_catalog"), vm_ids)
    campaign_fault_types = {item["fault_type"] for item in catalog}
    if not REQUIRED_FAULT_TYPES <= campaign_fault_types:
        raise InfraError(
            "fault_catalog must cover reset, QEMU mid-protocol death, and reconnect; "
            f"missing={sorted(REQUIRED_FAULT_TYPES - campaign_fault_types)}"
        )
    raw_observations = document.get("observations")
    if not isinstance(raw_observations, list):
        raise InfraError("observations must be an array")
    if len(raw_observations) != len(catalog):
        raise InfraError("observations must contain exactly one record per catalog fault")

    observations: list[dict[str, Any]] = []
    observed_ids: set[str] = set()
    detected_count = 0
    false_healthy_count = 0
    contained_count = 0
    recovered_contained_count = 0
    mttd_values: list[float] = []
    mttr_values: list[float] = []
    maximum_impact = 0

    for index, raw in enumerate(raw_observations):
        context = f"observations[{index}]"
        if not isinstance(raw, Mapping):
            raise InfraError(f"{context} must be an object")
        fault_id = _string(raw, "fault_id", context)
        if fault_id not in catalog_by_id:
            raise InfraError(f"{context}.fault_id references an undeclared fault")
        if fault_id in observed_ids:
            raise InfraError(f"duplicate observation fault_id: {fault_id}")
        observed_ids.add(fault_id)
        declared = catalog_by_id[fault_id]
        if _string(raw, "run_id", context) != run_id:
            raise InfraError(f"{context}.run_id does not match the campaign")
        if _string(raw, "target_vm", context) != declared["target_vm"]:
            raise InfraError(f"{context}.target_vm does not match fault_catalog")
        if _string(raw, "fault_type", context) != declared["fault_type"]:
            raise InfraError(f"{context}.fault_type does not match fault_catalog")
        if _bool(raw, "executed", context) is not True:
            raise InfraError(f"{context} did not report executed=true")

        injection_ns = _int(raw, "injection_ns", context, 1)
        detected = _bool(raw, "detected", context)
        detection_ns = _optional_int(raw, "detection_ns", context, injection_ns + 1)
        detector = raw.get("detector")
        if detected:
            if detection_ns is None:
                raise InfraError(f"{context}.detection_ns is required when detected=true")
            if not isinstance(detector, str) or not detector.strip():
                raise InfraError(f"{context}.detector is required when detected=true")
        elif detection_ns is not None or detector is not None:
            raise InfraError(
                f"{context} cannot report detection evidence when detected=false"
            )

        contained = _bool(raw, "contained", context)
        automatically_recovered = _bool(raw, "automatically_recovered", context)
        recovery_ns = _optional_int(raw, "recovery_ns", context, injection_ns + 1)
        if automatically_recovered and recovery_ns is None:
            raise InfraError(
                f"{context}.recovery_ns is required for automatic recovery"
            )
        if recovery_ns is not None and detection_ns is None:
            raise InfraError(f"{context} cannot recover before a recorded detection")
        if recovery_ns is not None and detection_ns is not None and recovery_ns <= detection_ns:
            raise InfraError(f"{context}.recovery_ns must be after detection_ns")

        affected_vms = _string_array(raw, "affected_vms", context)
        recovered_vms = _string_array(
            raw, "recovered_vms", context, allow_empty=True
        )
        if not set(affected_vms) <= vm_ids:
            raise InfraError(f"{context}.affected_vms references unknown VMs")
        if not set(recovered_vms) <= set(affected_vms):
            raise InfraError(f"{context}.recovered_vms must be a subset of affected_vms")
        if declared["target_vm"] not in affected_vms:
            raise InfraError(f"{context}.affected_vms must include target_vm")
        if automatically_recovered and set(recovered_vms) != set(affected_vms):
            raise InfraError(
                f"{context}.recovered_vms must cover affected_vms after automatic recovery"
            )

        trace, health_before, unhealthy_during, unhealthy_after = _validate_health_trace(
            raw.get("health_trace"), context, injection_ns, detection_ns, recovery_ns
        )
        negative_evidence = _validate_negative_evidence(
            raw.get("negative_evidence"), context, reasons
        )
        false_healthy = False
        if detection_ns is not None:
            false_healthy = any(
                injection_ns <= item["timestamp_ns"] < detection_ns
                and item["state"] == "healthy"
                for item in trace
            )
        if not health_before:
            reasons.append(f"fault {fault_id} did not start from a healthy state")
        if not unhealthy_during:
            reasons.append(f"fault {fault_id} has no unhealthy sample before detection")
        if false_healthy:
            reasons.append(f"fault {fault_id} was falsely healthy before detection")
            false_healthy_count += 1
        if recovery_ns is not None and unhealthy_after:
            reasons.append(f"fault {fault_id} has no healthy sample after recovery")

        impact_count = len(affected_vms)
        maximum_impact = max(maximum_impact, impact_count)
        if not detected:
            reasons.append(f"fault {fault_id} was not detected")
        else:
            detected_count += 1
            assert detection_ns is not None
            mttd_values.append((detection_ns - injection_ns) / 1_000_000)
        if contained:
            contained_count += 1
            if impact_count != 1 or affected_vms != [declared["target_vm"]]:
                reasons.append(
                    f"contained fault {fault_id} affected {impact_count} VMs instead of only its target"
                )
            if not automatically_recovered:
                reasons.append(f"contained fault {fault_id} did not recover automatically")
            else:
                recovered_contained_count += 1
        if contained != declared["expected_contained"]:
            reasons.append(
                f"fault {fault_id} containment outcome disagrees with its catalog expectation"
            )
        if recovery_ns is not None and detection_ns is not None:
            mttr_values.append((recovery_ns - detection_ns) / 1_000_000)

        observations.append({
            "fault_id": fault_id,
            "target_vm": declared["target_vm"],
            "fault_type": declared["fault_type"],
            "detected": detected,
            "contained": contained,
            "automatically_recovered": automatically_recovered,
            "injection_ns": injection_ns,
            "detection_ns": detection_ns,
            "recovery_ns": recovery_ns,
            "mttd_ms": (
                (detection_ns - injection_ns) / 1_000_000
                if detection_ns is not None else None
            ),
            "mttr_ms": (
                (recovery_ns - detection_ns) / 1_000_000
                if recovery_ns is not None and detection_ns is not None else None
            ),
            "affected_vms": affected_vms,
            "recovered_vms": recovered_vms,
            "blast_radius_vm_count": impact_count,
            "false_healthy": false_healthy,
            "health_trace": trace,
            "negative_evidence": negative_evidence,
        })

    if observed_ids != set(catalog_by_id):
        raise InfraError("observation fault IDs do not exactly cover fault_catalog")
    injected_count = len(catalog)
    if detected_count != injected_count:
        reasons.append(
            f"campaign detected {detected_count}/{injected_count} injected faults"
        )
    if recovered_contained_count != contained_count:
        reasons.append(
            "campaign automatically recovered "
            f"{recovered_contained_count}/{contained_count} contained faults"
        )

    isolation_assessment = "GO"
    if maximum_impact > 1:
        isolation_assessment = "NO-GO"
        reasons.append(
            "NO-GO for strong isolation: reset/Xid recovery affected neighboring VMs"
        )

    metrics = {
        "schema": SCHEMA_VERSION,
        "run_id": run_id,
        "platform": dict(platform),
        "fault_catalog": catalog,
        "observations": observations,
        "summary": {
            "faults_injected": injected_count,
            "faults_detected": detected_count,
            "detection_rate": detected_count / injected_count,
            "false_healthy_count": false_healthy_count,
            "contained_faults": contained_count,
            "contained_faults_automatically_recovered": recovered_contained_count,
            "automatic_recovery_rate_contained": (
                recovered_contained_count / contained_count
                if contained_count else 1.0
            ),
            "mttd_ms_mean": (
                sum(mttd_values) / len(mttd_values) if mttd_values else None
            ),
            "mttd_ms_max": max(mttd_values) if mttd_values else None,
            "mttr_ms_mean": (
                sum(mttr_values) / len(mttr_values) if mttr_values else None
            ),
            "mttr_ms_max": max(mttr_values) if mttr_values else None,
            "maximum_blast_radius_vm_count": maximum_impact,
            "maximum_blast_radius_fraction": maximum_impact / len(vm_ids),
            "strong_isolation_assessment": isolation_assessment,
        },
        "definitions": {
            "mttd_ms": "(detection_ns - injection_ns) / 1e6",
            "mttr_ms": "(recovery_ns - detection_ns) / 1e6",
            "blast_radius": "count of unique affected_vms reported per injected fault",
        },
    }
    return Verdict("FAIL" if reasons else "PASS", tuple(reasons), metrics)


def verify_bundle(bundle: Path) -> None:
    """Reject open, unsafe, symlinked, malformed, or digest-mismatched bundles."""
    if bundle.is_symlink() or not bundle.is_dir():
        raise InfraError("bundle must be a real directory, not a symlink")
    try:
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        hashes = json.loads((bundle / "sha256sums.json").read_text(encoding="utf-8"))
        result = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InfraError(f"bundle metadata is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(hashes, dict) or not isinstance(result, dict):
        raise InfraError("bundle metadata documents must be JSON objects")
    if manifest.get("gate_id") != GATE_ID or manifest.get("schema") != SCHEMA_VERSION:
        raise InfraError("bundle manifest does not identify the recovery gate schema")
    if result.get("gate_id") != GATE_ID or result.get("schema") != SCHEMA_VERSION:
        raise InfraError("bundle result does not identify the recovery gate schema")
    status = result.get("status")
    if status not in {"PASS", "FAIL", "INFRA_ERROR"}:
        raise InfraError("bundle result has an unknown status")
    if result.get("claim_enabled") is not (status == "PASS"):
        raise InfraError("bundle result claim_enabled is inconsistent with status")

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
        "claim_scope": "recovery on Linux/QEMU-KVM/NVIDIA RTX A5000",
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
    """Execute one observer argv and retain raw plus independently derived evidence."""
    started = dt.datetime.now(dt.timezone.utc)
    provenance = collect_provenance(REPOSITORY)
    bundle = output.resolve() / f"recovery-{started.strftime('%Y%m%dT%H%M%S.%fZ')}"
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
            errors = provenance.get("integrity_errors", [])
            detail = "; ".join(str(item) for item in errors)
            raise InfraError(
                "evidence source is not a clean reproducible commit: " + detail
            )
        env = os.environ.copy()
        env.update({"INFINIGPU_RECOVERY_GATE": "1", "LC_ALL": "C"})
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
            raise InfraError(f"recovery observer timed out after {timeout}s")
        if returncode != 0:
            raise InfraError(f"recovery observer exited {returncode}")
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
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--output", type=Path, default=Path("recovery-evidence"))
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="observer argv after --; it must emit one recovery-campaign JSON object",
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
