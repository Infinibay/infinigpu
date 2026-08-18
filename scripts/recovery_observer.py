#!/usr/bin/env python3
"""Measure automatic recovery of two supervised Infinigpu VM device processes.

The observer never restarts a device process itself.  It launches two explicitly
configured VM supervisors, verifies that each supervisor owns a live child from a
PID file, kills one child at a time, and requires the corresponding supervisor to
publish a different live child PID and restore its health command.  Process
liveness, health transitions, peer impact, and all timestamps are read from the
running system with a monotonic clock.

On success stdout contains exactly one schema-1 ``recovery-campaign`` JSON object
accepted by :mod:`scripts.recovery_gate`.  Missing physical probes, unsafe PID
ownership, an unavailable supervisor, missed detection, or absent automatic
restart is an observer error: no campaign is emitted and the process exits
non-zero.  In particular, this script does not turn a process it restarted itself
into evidence of automatic recovery.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
import json
import math
import os
from pathlib import Path
import platform as host_platform
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

SCHEMA_VERSION = 1
DOCUMENT_TYPE = "recovery-campaign"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_POLL_SECONDS = 0.02


class ObserverError(Exception):
    """The physical laboratory could not produce trustworthy recovery evidence."""


def _string(value: Mapping[str, Any], key: str, context: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise ObserverError(f"{context}.{key} must be a non-empty string")
    return item.strip()


def _bool(value: Mapping[str, Any], key: str, context: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        raise ObserverError(f"{context}.{key} must be boolean")
    return item


def _argv(value: Mapping[str, Any], key: str, context: str) -> list[str]:
    raw = value.get(key)
    if (
        not isinstance(raw, list)
        or not raw
        or any(not isinstance(item, str) or not item for item in raw)
    ):
        raise ObserverError(f"{context}.{key} must be a non-empty argv string array")
    return list(raw)


def load_config(path: Path) -> dict[str, Any]:
    """Load and minimally type-check one observer configuration."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ObserverError(f"recovery observer config is unreadable: {exc}") from exc
    if not isinstance(value, dict):
        raise ObserverError("recovery observer config must be a JSON object")
    if value.get("schema") != SCHEMA_VERSION:
        raise ObserverError(f"config.schema must be {SCHEMA_VERSION}")
    return value


def _run_probe(argv: Sequence[str], timeout: float, description: str) -> str:
    try:
        result = subprocess.run(
            list(argv),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ObserverError(f"{description} probe unavailable: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no diagnostic"
        raise ObserverError(
            f"{description} probe exited {result.returncode}: {detail}"
        )
    if not result.stdout.strip():
        raise ObserverError(f"{description} probe returned empty output")
    return result.stdout.strip()


def collect_physical_platform(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read the qualified GPU, Linux, QEMU, and KVM identity from this host."""
    nvidia_smi = _string(config, "nvidia_smi_binary", "config")
    qemu = _string(config, "qemu_binary", "config")
    gpu_index = config.get("gpu_index", 0)
    if isinstance(gpu_index, bool) or not isinstance(gpu_index, int) or gpu_index < 0:
        raise ObserverError("config.gpu_index must be an integer >= 0")

    gpu_output = _run_probe(
        [
            nvidia_smi,
            f"--id={gpu_index}",
            "--query-gpu=name,uuid,driver_version",
            "--format=csv,noheader,nounits",
        ],
        5.0,
        "NVIDIA GPU identity",
    )
    rows = [line.strip() for line in gpu_output.splitlines() if line.strip()]
    if len(rows) != 1:
        raise ObserverError("NVIDIA GPU identity probe must return exactly one GPU")
    fields = [field.strip() for field in rows[0].split(",")]
    if len(fields) != 3 or any(not field for field in fields):
        raise ObserverError("NVIDIA GPU identity probe returned malformed CSV")
    gpu_model, gpu_uuid, driver_version = fields

    qemu_output = _run_probe([qemu, "--version"], 5.0, "QEMU version")
    qemu_version = qemu_output.splitlines()[0].strip()
    if "qemu" not in qemu_version.lower():
        raise ObserverError(f"QEMU version probe did not identify QEMU: {qemu_version}")
    kvm = Path("/dev/kvm")
    if not kvm.is_char_device() or not os.access(kvm, os.R_OK | os.W_OK):
        raise ObserverError(
            "physical two-VM supervisor is unavailable: /dev/kvm is not a usable KVM device"
        )
    if host_platform.system() != "Linux":
        raise ObserverError("physical recovery qualification requires a Linux host")

    return {
        "gpu_vendor": "NVIDIA Corporation",
        "gpu_model": gpu_model,
        "gpu_uuid": gpu_uuid,
        "driver_version": driver_version,
        "operating_system": f"Linux {host_platform.release()}",
        "hypervisor": f"{qemu_version} / KVM",
        "physical_gpu_observed": True,
    }


def _proc_state_and_parent(pid: int) -> tuple[str, int] | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return None
    except OSError as exc:
        raise ObserverError(f"cannot inspect process {pid}: {exc}") from exc
    close = text.rfind(")")
    fields = text[close + 2 :].split() if close >= 0 else []
    if len(fields) < 2:
        raise ObserverError(f"process {pid} has malformed /proc stat data")
    try:
        return fields[0], int(fields[1])
    except ValueError as exc:
        raise ObserverError(f"process {pid} has malformed parent PID") from exc


def _pid_running(pid: int) -> bool:
    record = _proc_state_and_parent(pid)
    return record is not None and record[0] != "Z"


def _is_descendant(pid: int, ancestor: int) -> bool:
    """Return whether ``pid`` is a live descendant of the launched supervisor."""
    seen: set[int] = set()
    current = pid
    while current > 1 and current not in seen:
        if current == ancestor:
            return True
        seen.add(current)
        record = _proc_state_and_parent(current)
        if record is None:
            return False
        current = record[1]
    return current == ancestor


def _read_owned_pid(path: Path, supervisor_pid: int, context: str) -> int:
    if path.is_symlink() or not path.is_file():
        raise ObserverError(f"{context} device PID file is missing or is a symlink: {path}")
    try:
        raw = path.read_text(encoding="ascii").strip()
        pid = int(raw)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ObserverError(f"{context} device PID file is unreadable: {exc}") from exc
    if pid <= 1 or pid == supervisor_pid:
        raise ObserverError(f"{context} device PID must identify a supervisor child")
    if not _pid_running(pid):
        raise ObserverError(f"{context} device PID {pid} is not live")
    if not _is_descendant(pid, supervisor_pid):
        raise ObserverError(
            f"{context} refuses unsafe PID {pid}: it is not owned by supervisor {supervisor_pid}"
        )
    return pid


def _health_ok(argv: Sequence[str], timeout: float) -> bool:
    try:
        result = subprocess.run(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _stamp_after(previous: int) -> int:
    return max(time.monotonic_ns(), previous + 1)


def _parse_vms(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_vms = config.get("vms")
    if not isinstance(raw_vms, list) or len(raw_vms) != 2:
        raise ObserverError("config.vms must contain exactly two VM supervisors")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_vms):
        context = f"config.vms[{index}]"
        if not isinstance(raw, Mapping):
            raise ObserverError(f"{context} must be an object")
        vm_id = _string(raw, "vm_id", context)
        if vm_id in seen:
            raise ObserverError(f"duplicate VM identity: {vm_id}")
        seen.add(vm_id)
        result.append(
            {
                "vm_id": vm_id,
                "supervisor_argv": _argv(raw, "supervisor_argv", context),
                "health_argv": _argv(raw, "health_argv", context),
                "device_pid_file": Path(_string(raw, "device_pid_file", context)),
            }
        )
    return result


def _parse_catalog(config: Mapping[str, Any], vm_ids: set[str]) -> list[dict[str, Any]]:
    raw_catalog = config.get("fault_catalog")
    if not isinstance(raw_catalog, list) or not raw_catalog:
        raise ObserverError("config.fault_catalog must be a non-empty array")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    targets: set[str] = set()
    for index, raw in enumerate(raw_catalog):
        context = f"config.fault_catalog[{index}]"
        if not isinstance(raw, Mapping):
            raise ObserverError(f"{context} must be an object")
        fault_id = _string(raw, "fault_id", context)
        target_vm = _string(raw, "target_vm", context)
        fault_type = _string(raw, "fault_type", context)
        expected_contained = _bool(raw, "expected_contained", context)
        if fault_id in seen:
            raise ObserverError(f"duplicate fault identity: {fault_id}")
        if target_vm not in vm_ids:
            raise ObserverError(f"{context}.target_vm references unknown VM {target_vm!r}")
        if target_vm in targets:
            raise ObserverError("fault_catalog may inject each VM device process only once")
        if fault_type != "device-process-kill":
            raise ObserverError(
                f"{context}.fault_type must be device-process-kill for this observer"
            )
        if not expected_contained:
            raise ObserverError(
                f"{context}.expected_contained must be true for a per-VM process kill"
            )
        seen.add(fault_id)
        targets.add(target_vm)
        result.append(
            {
                "fault_id": fault_id,
                "target_vm": target_vm,
                "fault_type": fault_type,
                "expected_contained": expected_contained,
            }
        )
    if targets != vm_ids:
        raise ObserverError("fault_catalog must predeclare one process-kill fault per VM")
    return result


def _terminate_supervisor(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=2.0)


def _wait_initial(runtime: dict[str, Any], deadline: float, poll: float) -> int:
    vm = runtime["config"]
    process = runtime["process"]
    last_error = "device PID was not published"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ObserverError(
                f"physical supervisor for {vm['vm_id']} exited {process.returncode} before health"
            )
        try:
            pid = _read_owned_pid(vm["device_pid_file"], process.pid, vm["vm_id"])
        except ObserverError as exc:
            last_error = str(exc)
        else:
            if _health_ok(vm["health_argv"], min(1.0, max(poll, 0.01) * 5)):
                return pid
            last_error = f"health command for {vm['vm_id']} did not become healthy"
        time.sleep(poll)
    raise ObserverError(
        f"physical two-VM supervisor is unavailable for {vm['vm_id']}: {last_error}"
    )


def _runtime_healthy(runtime: Mapping[str, Any], health_timeout: float) -> bool:
    process = runtime["process"]
    vm = runtime["config"]
    pid = runtime["device_pid"]
    return (
        process.poll() is None
        and _pid_running(pid)
        and _is_descendant(pid, process.pid)
        and _health_ok(vm["health_argv"], health_timeout)
    )


def _observe_one_fault(
    fault: Mapping[str, Any],
    runtimes: Mapping[str, dict[str, Any]],
    run_id: str,
    timeout: float,
    poll: float,
) -> dict[str, Any]:
    target_id = str(fault["target_vm"])
    target = runtimes[target_id]
    peer_id = next(vm_id for vm_id in runtimes if vm_id != target_id)
    peer = runtimes[peer_id]
    old_pid = int(target["device_pid"])
    health_timeout = min(1.0, max(0.05, poll * 5))
    if not _runtime_healthy(target, health_timeout):
        raise ObserverError(f"{target_id} is not healthy immediately before injection")
    if not _runtime_healthy(peer, health_timeout):
        raise ObserverError(f"{peer_id} is not healthy immediately before peer injection")

    before_ns = time.monotonic_ns()
    health_trace: list[dict[str, Any]] = [
        {"timestamp_ns": before_ns, "state": "healthy"}
    ]
    injection_ns = _stamp_after(before_ns)
    try:
        os.kill(old_pid, signal.SIGKILL)
    except ProcessLookupError as exc:
        raise ObserverError(
            f"fault {fault['fault_id']} target process {old_pid} vanished before injection"
        ) from exc
    detection_ns: int | None = None
    peer_impacted = False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if target["process"].poll() is not None:
            raise ObserverError(
                f"physical supervisor for {target_id} exited instead of restarting its device"
            )
        if not _runtime_healthy(peer, health_timeout):
            peer_impacted = True
        if not _pid_running(old_pid):
            detection_ns = _stamp_after(injection_ns)
            health_trace.append({"timestamp_ns": detection_ns, "state": "unhealthy"})
            break
        time.sleep(poll)
    if detection_ns is None:
        raise ObserverError(
            f"fault {fault['fault_id']} was not detected: killed PID {old_pid} remained live"
        )

    recovering_ns = _stamp_after(detection_ns)
    health_trace.append({"timestamp_ns": recovering_ns, "state": "recovering"})
    new_pid: int | None = None
    last_error = "supervisor did not publish a replacement PID"
    while time.monotonic() < deadline:
        if target["process"].poll() is not None:
            raise ObserverError(
                f"physical supervisor for {target_id} exited instead of restarting its device"
            )
        if not _runtime_healthy(peer, health_timeout):
            peer_impacted = True
        try:
            candidate = _read_owned_pid(
                target["config"]["device_pid_file"],
                target["process"].pid,
                target_id,
            )
        except ObserverError as exc:
            last_error = str(exc)
        else:
            if candidate == old_pid:
                last_error = f"supervisor still publishes killed PID {old_pid}"
            elif _health_ok(target["config"]["health_argv"], health_timeout):
                new_pid = candidate
                break
            else:
                last_error = f"replacement PID {candidate} has not restored health"
        time.sleep(poll)
    if new_pid is None:
        raise ObserverError(
            f"automatic restart mechanism unavailable for {target_id}: {last_error}"
        )

    recovery_ns = _stamp_after(recovering_ns)
    health_trace.append({"timestamp_ns": recovery_ns, "state": "healthy"})
    target["device_pid"] = new_pid
    affected_vms = [target_id]
    if peer_impacted:
        affected_vms.append(peer_id)
    affected_vms.sort()
    contained = not peer_impacted
    return {
        "run_id": run_id,
        "fault_id": fault["fault_id"],
        "target_vm": target_id,
        "fault_type": fault["fault_type"],
        "executed": True,
        "injection_ns": injection_ns,
        "detected": True,
        "detection_ns": detection_ns,
        "detector": "device-process-liveness",
        "contained": contained,
        "automatically_recovered": True,
        "recovery_ns": recovery_ns,
        "affected_vms": affected_vms,
        "recovered_vms": affected_vms,
        "health_trace": health_trace,
    }


def run_campaign(
    config: Mapping[str, Any],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    poll: float = DEFAULT_POLL_SECONDS,
    platform_collector: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Launch, inject, observe, and return one measured recovery campaign."""
    if timeout <= 0 or not math.isfinite(timeout):
        raise ObserverError("timeout must be finite and positive")
    if poll <= 0 or not math.isfinite(poll) or poll >= timeout:
        raise ObserverError("poll interval must be finite, positive, and below timeout")
    run_id = _string(config, "run_id", "config")
    vms = _parse_vms(config)
    vm_ids = {str(vm["vm_id"]) for vm in vms}
    catalog = _parse_catalog(config, vm_ids)
    collect_platform = platform_collector or collect_physical_platform
    physical = dict(collect_platform(config))
    physical["vm_ids"] = [str(vm["vm_id"]) for vm in vms]

    runtimes: dict[str, dict[str, Any]] = {}
    processes: list[subprocess.Popen[bytes]] = []
    try:
        for vm in vms:
            pid_file = vm["device_pid_file"]
            if pid_file.is_symlink():
                raise ObserverError(
                    f"refusing symlink device PID file for {vm['vm_id']}: {pid_file}"
                )
            with suppress(FileNotFoundError):
                pid_file.unlink()
            try:
                process = subprocess.Popen(
                    vm["supervisor_argv"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=None,
                    start_new_session=True,
                    shell=False,
                )
            except OSError as exc:
                raise ObserverError(
                    f"physical two-VM supervisor is unavailable for {vm['vm_id']}: {exc}"
                ) from exc
            processes.append(process)
            runtimes[str(vm["vm_id"])] = {"config": vm, "process": process}

        startup_deadline = time.monotonic() + timeout
        for runtime in runtimes.values():
            runtime["device_pid"] = _wait_initial(
                runtime, startup_deadline, poll
            )

        observations = [
            _observe_one_fault(fault, runtimes, run_id, timeout, poll)
            for fault in catalog
        ]
        return {
            "schema": SCHEMA_VERSION,
            "type": DOCUMENT_TYPE,
            "run_id": run_id,
            "completed": True,
            "platform": physical,
            "fault_catalog": catalog,
            "observations": observations,
        }
    finally:
        for process in reversed(processes):
            _terminate_supervisor(process)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="JSON with two supervisor argv arrays, health argv arrays, PID files, and fault catalog",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--poll", type=float, default=DEFAULT_POLL_SECONDS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        document = run_campaign(config, timeout=args.timeout, poll=args.poll)
    except ObserverError as exc:
        print(f"recovery-observer: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(document, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
