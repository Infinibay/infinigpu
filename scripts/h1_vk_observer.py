#!/usr/bin/env python3
"""Produce closed physical Vulkan/Wayland evidence for the H1 gate.

The observer launches one explicitly configured guest workload without a shell and
samples three independent laboratory probes for the requested duration: guest WSI
and renderer readiness, NVIDIA physical-GPU activity, and a remote-client frame
capture driven by a fresh challenge.  The workload must remain alive, every sample
must belong to the same run, every client challenge must be returned correctly, and
at least one NVIDIA sample must show non-zero GPU utilization.  ``scene3d`` also
requires evidence for every H1 scene feature.

A successful run writes exactly one closed bundle accepted by
:mod:`scripts.h1_vk_probe`.  Errors leave no completed bundle and emit no capability
document.  Runs of 3600 seconds or longer are refused unless a previously completed
short-trial bundle for the same workload passes this observer's checks and the H1
Vulkan adapter.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from scripts import h1_vk_probe
from scripts.kms_oracle import H1_REQUIRED_SCENE_FEATURES, H1_SCHEMA_VERSION, ppm_pixels

SCHEMA_VERSION = H1_SCHEMA_VERSION
BUNDLE_GATE = h1_vk_probe.BUNDLE_GATE
OBSERVATION_ARTIFACT = h1_vk_probe.OBSERVATION_ARTIFACT
OBSERVATION_TYPE = h1_vk_probe.OBSERVATION_TYPE
WORKLOADS = h1_vk_probe.WORKLOADS
SOFTWARE_RENDERERS = h1_vk_probe.SOFTWARE_RENDERERS
LONG_CAMPAIGN_SECONDS = 3600.0
MINIMUM_SAMPLES = 2
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class VkObserverError(Exception):
    """The physical laboratory did not produce trustworthy Vulkan evidence."""


def _load_object(path: Path, context: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VkObserverError(f"{context} is unreadable or invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise VkObserverError(f"{context} must be a JSON object")
    return value


def load_config(path: Path) -> dict[str, Any]:
    """Load one schema-1 observer configuration."""
    value = _load_object(path, "observer config")
    if value.get("schema") != SCHEMA_VERSION:
        raise VkObserverError(f"config.schema must be {SCHEMA_VERSION}")
    return value


def _string(value: Mapping[str, Any], key: str, context: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise VkObserverError(f"{context}.{key} must be a non-empty string")
    return item.strip()


def _bool(value: Mapping[str, Any], key: str, context: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        raise VkObserverError(f"{context}.{key} must be boolean")
    return item


def _number(
    value: Mapping[str, Any], key: str, context: str, *, minimum: float = 0.0
) -> float:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, (int, float)):
        raise VkObserverError(f"{context}.{key} must be numeric")
    result = float(item)
    if not math.isfinite(result) or result < minimum:
        raise VkObserverError(f"{context}.{key} must be finite and >= {minimum}")
    return result


def _positive_config_number(
    config: Mapping[str, Any], key: str, default: float
) -> float:
    if key not in config:
        return default
    result = _number(config, key, "config")
    if result <= 0:
        raise VkObserverError(f"config.{key} must be positive")
    return result


def _argv(value: Mapping[str, Any], key: str, context: str) -> list[str]:
    item = value.get(key)
    if (
        not isinstance(item, list)
        or not item
        or any(not isinstance(part, str) or not part for part in item)
    ):
        raise VkObserverError(f"{context}.{key} must be a non-empty argv string array")
    return list(item)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _run_json(
    argv: Sequence[str], env: Mapping[str, str], timeout: float, description: str
) -> dict[str, Any]:
    try:
        result = subprocess.run(
            list(argv),
            cwd=REPOSITORY,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VkObserverError(f"{description} probe unavailable: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "no diagnostic"
        raise VkObserverError(
            f"{description} probe exited {result.returncode}: {detail}"
        )
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise VkObserverError(
            f"{description} probe stdout is not exactly one JSON object: {exc.msg}"
        ) from exc
    if not isinstance(value, dict):
        raise VkObserverError(f"{description} probe document must be an object")
    return value


def _same_run(document: Mapping[str, Any], run_id: str, context: str) -> None:
    if _string(document, "run_id", context) != run_id:
        raise VkObserverError(f"{context} evidence belongs to a different run")


def _verify_ready(
    document: Mapping[str, Any], run_id: str, workload: str
) -> tuple[str, list[str]]:
    context = "readiness"
    if document.get("schema") != SCHEMA_VERSION or document.get("type") != "h1-vk-ready":
        raise VkObserverError("readiness probe has the wrong schema or type")
    _same_run(document, run_id, context)
    if document.get("workload") != workload:
        raise VkObserverError("readiness workload does not match the campaign")
    if not _bool(document, "in_vm", context):
        raise VkObserverError("readiness does not prove execution inside a VM")
    if _string(document, "api", context).lower() != "vulkan":
        raise VkObserverError("readiness does not prove Vulkan WSI")
    if _string(document, "window_system", context).lower() != "wayland":
        raise VkObserverError("readiness does not prove Wayland WSI")
    renderer = _string(document, "renderer", context)
    renderer_class = _string(document, "renderer_class", context)
    if renderer_class != "hardware" or any(
        token in renderer.lower() for token in SOFTWARE_RENDERERS
    ):
        raise VkObserverError("readiness does not identify a hardware renderer")

    features: list[str] = []
    if workload == "scene3d":
        raw = document.get("features")
        if not isinstance(raw, list) or any(
            not isinstance(feature, str) or not feature for feature in raw
        ):
            raise VkObserverError("readiness.features must be a string array")
        if len(raw) != len(set(raw)):
            raise VkObserverError("readiness.features must not contain duplicates")
        missing = H1_REQUIRED_SCENE_FEATURES - set(raw)
        if missing:
            raise VkObserverError(
                "scene3d readiness lacks required features: " + ", ".join(sorted(missing))
            )
        features = sorted(H1_REQUIRED_SCENE_FEATURES)
    return renderer, features


def _verify_telemetry(
    document: Mapping[str, Any], run_id: str, expected_gpu_uuid: str | None
) -> tuple[str, str, str, float]:
    context = "telemetry"
    if document.get("schema") != SCHEMA_VERSION or document.get("type") != "h1-vk-nvidia-sample":
        raise VkObserverError("telemetry probe has the wrong schema or type")
    _same_run(document, run_id, context)
    if not _bool(document, "physical_gpu_observed", context):
        raise VkObserverError("telemetry does not prove a physical GPU")
    vendor = _string(document, "gpu_vendor", context)
    model = _string(document, "gpu_model", context)
    gpu_uuid = _string(document, "gpu_uuid", context)
    driver = _string(document, "driver_version", context)
    if "nvidia" not in vendor.lower() or "a5000" not in model.lower():
        raise VkObserverError("telemetry does not identify the qualified NVIDIA A5000")
    if expected_gpu_uuid is not None and gpu_uuid != expected_gpu_uuid:
        raise VkObserverError("telemetry changed physical GPU identity during the campaign")
    utilization = _number(document, "utilization_percent", context)
    if utilization > 100:
        raise VkObserverError("telemetry.utilization_percent must be <= 100")
    return model, gpu_uuid, driver, utilization


def _verify_capture(
    document: Mapping[str, Any],
    run_id: str,
    challenge_id: str,
    frame_path: Path,
) -> tuple[int, int, str]:
    context = "client capture"
    if document.get("schema") != SCHEMA_VERSION or document.get("type") != "h1-vk-client-frame":
        raise VkObserverError("client capture has the wrong schema or type")
    _same_run(document, run_id, context)
    if _string(document, "challenge_id", context) != challenge_id:
        raise VkObserverError("client capture returned a stale or foreign challenge")
    if not _bool(document, "received", context):
        raise VkObserverError("remote client did not receive a frame")
    if not _bool(document, "fresh", context):
        raise VkObserverError("remote client frame is not causally fresh")
    if not _bool(document, "correct", context):
        raise VkObserverError("remote client graphical oracle rejected the frame")
    content_id = _string(document, "content_id", context)
    expected_content_id = _string(document, "expected_content_id", context)
    if content_id != challenge_id or expected_content_id != challenge_id:
        raise VkObserverError("remote frame content does not match the active challenge")
    declared_digest = _string(document, "sha256", context)
    if not SHA256_PATTERN.fullmatch(declared_digest):
        raise VkObserverError("client capture sha256 must be a lowercase digest")
    if frame_path.is_symlink() or not frame_path.is_file():
        raise VkObserverError("client capture did not create a real PPM frame")
    actual_digest = _sha256(frame_path)
    if declared_digest != actual_digest:
        raise VkObserverError("client capture digest does not match the retained frame")
    try:
        width, height, _ = ppm_pixels(frame_path)
    except (OSError, ValueError) as exc:
        raise VkObserverError(f"client capture is not a valid PPM frame: {exc}") from exc
    if document.get("width") != width or document.get("height") != height:
        raise VkObserverError("client capture geometry does not match the retained frame")
    return width, height, actual_digest


def _terminate_workload(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=2.0)


def _validate_short_trial(bundle: Path, workload: str) -> None:
    """Require a closed, adapter-valid, continuously sampled short trial."""
    try:
        h1_vk_probe.adapt_bundle(bundle.resolve(), workload)
        observation = _load_object(bundle / OBSERVATION_ARTIFACT, OBSERVATION_ARTIFACT)
    except (h1_vk_probe.VkProbeError, VkObserverError) as exc:
        raise VkObserverError(f"long campaign prerequisite is invalid: {exc}") from exc
    if observation.get("observer") != "h1_vk_observer":
        raise VkObserverError("long campaign prerequisite was not produced by this observer")
    continuity = observation.get("continuity")
    if not isinstance(continuity, Mapping):
        raise VkObserverError("long campaign prerequisite lacks continuity evidence")
    elapsed = _number(continuity, "elapsed_seconds", "observation.continuity")
    samples = continuity.get("samples_completed")
    if elapsed <= 0 or isinstance(samples, bool) or not isinstance(samples, int) or samples < MINIMUM_SAMPLES:
        raise VkObserverError("long campaign prerequisite is not a completed short trial")
    if continuity.get("all_samples_presented") is not True:
        raise VkObserverError("long campaign prerequisite did not sustain client presentation")


def _parse_config(config: Mapping[str, Any]) -> dict[str, Any]:
    workload = _string(config, "workload", "config")
    if workload not in WORKLOADS:
        raise VkObserverError(f"config.workload must be one of {WORKLOADS}")
    duration = _positive_config_number(config, "duration_seconds", 10.0)
    interval = _positive_config_number(config, "sample_interval_seconds", 1.0)
    if interval >= duration:
        raise VkObserverError("sample interval must be below campaign duration")
    max_gap = _positive_config_number(config, "max_sample_gap_seconds", interval * 3.0)
    if max_gap < interval:
        raise VkObserverError("maximum sample gap must be >= sample interval")
    timeout = _positive_config_number(config, "probe_timeout_seconds", 10.0)
    return {
        "run_id": _string(config, "run_id", "config"),
        "workload": workload,
        "duration": duration,
        "interval": interval,
        "max_gap": max_gap,
        "timeout": timeout,
        "workload_argv": _argv(config, "workload_argv", "config"),
        "readiness_argv": _argv(config, "readiness_argv", "config"),
        "telemetry_argv": _argv(config, "telemetry_argv", "config"),
        "capture_argv": _argv(config, "capture_argv", "config"),
    }


def run_observer(
    config: Mapping[str, Any],
    output: Path,
    *,
    prerequisite_bundle: Path | None = None,
) -> Path:
    """Run one physical campaign and atomically publish its closed bundle."""
    parsed = _parse_config(config)
    run_id = parsed["run_id"]
    workload = parsed["workload"]
    duration = parsed["duration"]
    if duration >= LONG_CAMPAIGN_SECONDS:
        if prerequisite_bundle is None:
            raise VkObserverError(
                "campaigns of 3600 seconds or longer require --prerequisite-bundle from a passing short trial"
            )
        _validate_short_trial(prerequisite_bundle, workload)

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    safe_run = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)
    destination = output / f"{workload}-{safe_run}"
    if destination.exists() or destination.is_symlink():
        raise VkObserverError(f"output bundle already exists: {destination}")

    stage_path = Path(tempfile.mkdtemp(prefix=f".{workload}-{safe_run}-", dir=output))
    workload_process: subprocess.Popen[str] | None = None
    try:
        env = os.environ.copy()
        env.update(
            {
                "INFINIGPU_RUN_ID": run_id,
                "INFINIGPU_WORKLOAD": workload,
                "INFINIGPU_OBSERVER_DIR": str(stage_path),
            }
        )
        stdout_path = stage_path / "workload.stdout.log"
        stderr_path = stage_path / "workload.stderr.log"
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr:
            try:
                workload_process = subprocess.Popen(
                    parsed["workload_argv"],
                    cwd=REPOSITORY,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    text=True,
                    start_new_session=True,
                    shell=False,
                )
            except OSError as exc:
                raise VkObserverError(f"guest Vulkan workload unavailable: {exc}") from exc

            ready = _run_json(
                parsed["readiness_argv"], env, parsed["timeout"], "guest readiness"
            )
            if workload_process.poll() is not None:
                raise VkObserverError(
                    f"guest Vulkan workload exited {workload_process.returncode} before readiness"
                )
            renderer, features = _verify_ready(ready, run_id, workload)
            _write_json(stage_path / "readiness.json", ready)

            started_ns = time.monotonic_ns()
            sample_records: list[dict[str, Any]] = []
            expected_gpu_uuid: str | None = None
            gpu_model = ""
            driver_version = ""
            activity_seen = False
            previous_sample_ns: int | None = None
            final_frame: tuple[Path, int, int, str, str] | None = None

            while True:
                if workload_process.poll() is not None:
                    raise VkObserverError(
                        f"guest Vulkan workload exited {workload_process.returncode} during observation"
                    )
                index = len(sample_records)
                challenge_id = f"{run_id}-{index}-{secrets.token_hex(8)}"
                frame_name = f"client-frame-{index:06d}.ppm"
                frame_path = stage_path / frame_name
                sample_env = dict(env)
                sample_env.update(
                    {
                        "INFINIGPU_CHALLENGE_ID": challenge_id,
                        "INFINIGPU_FRAME_PATH": str(frame_path),
                        "INFINIGPU_SAMPLE_INDEX": str(index),
                    }
                )
                telemetry = _run_json(
                    parsed["telemetry_argv"],
                    sample_env,
                    parsed["timeout"],
                    "NVIDIA telemetry",
                )
                model, gpu_uuid, driver, utilization = _verify_telemetry(
                    telemetry, run_id, expected_gpu_uuid
                )
                expected_gpu_uuid = gpu_uuid
                gpu_model = model
                driver_version = driver
                activity_seen = activity_seen or utilization > 0

                capture = _run_json(
                    parsed["capture_argv"],
                    sample_env,
                    parsed["timeout"],
                    "remote client capture",
                )
                width, height, digest = _verify_capture(
                    capture, run_id, challenge_id, frame_path
                )
                sampled_ns = time.monotonic_ns()
                if previous_sample_ns is not None:
                    gap = (sampled_ns - previous_sample_ns) / 1_000_000_000
                    if gap > parsed["max_gap"]:
                        raise VkObserverError(
                            f"continuous presentation sample gap {gap:.6f}s exceeds {parsed['max_gap']:.6f}s"
                        )
                previous_sample_ns = sampled_ns
                elapsed = (sampled_ns - started_ns) / 1_000_000_000
                record = {
                    "index": index,
                    "timestamp_ns": sampled_ns,
                    "elapsed_seconds": elapsed,
                    "challenge_id": challenge_id,
                    "frame_artifact": frame_name,
                    "frame_sha256": digest,
                    "gpu_utilization_percent": utilization,
                }
                sample_records.append(record)
                _write_json(stage_path / f"telemetry-{index:06d}.json", telemetry)
                _write_json(stage_path / f"capture-{index:06d}.json", capture)
                final_frame = (frame_path, width, height, digest, challenge_id)

                if elapsed >= duration and len(sample_records) >= MINIMUM_SAMPLES:
                    break
                remaining = max(0.0, duration - elapsed)
                time.sleep(min(parsed["interval"], remaining))

            if workload_process.poll() is not None:
                raise VkObserverError("guest Vulkan workload exited before final continuity check")
            if not activity_seen:
                raise VkObserverError(
                    "NVIDIA telemetry observed no non-zero GPU activity during the campaign"
                )
            assert final_frame is not None
            final_path, width, height, frame_digest, content_id = final_frame
            shutil.copyfile(final_path, stage_path / "decoded.ppm")
            finished_ns = time.monotonic_ns()
            elapsed_seconds = (finished_ns - started_ns) / 1_000_000_000

        _terminate_workload(workload_process)
        workload_process = None
        feature_evidence = {
            feature: {"exercised": True, "run_id": run_id}
            for feature in features
        }
        observation: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "type": OBSERVATION_TYPE,
            "observer": "h1_vk_observer",
            "workload": workload,
            "completed": True,
            "run_id": run_id,
            "vm": {"in_vm": True, "run_id": run_id},
            "wsi": {"api": "Vulkan", "window_system": "Wayland", "run_id": run_id},
            "renderer": {
                "name": renderer,
                "class": "hardware",
                "gpu_activity": True,
                "activity_run_id": run_id,
                "gpu_model": gpu_model,
                "gpu_uuid": expected_gpu_uuid,
                "driver_version": driver_version,
            },
            "client": {"received": True, "run_id": run_id},
            "frame": {
                "artifact": "decoded.ppm",
                "run_id": run_id,
                "fresh": True,
                "correct": True,
                "width": width,
                "height": height,
                "content_id": content_id,
                "expected_content_id": content_id,
                "sha256": frame_digest,
                "expected_sha256": frame_digest,
            },
            "continuity": {
                "started_monotonic_ns": started_ns,
                "finished_monotonic_ns": finished_ns,
                "requested_seconds": duration,
                "elapsed_seconds": elapsed_seconds,
                "sample_interval_seconds": parsed["interval"],
                "maximum_sample_gap_seconds": parsed["max_gap"],
                "samples_completed": len(sample_records),
                "all_samples_presented": True,
                "samples": sample_records,
            },
        }
        if workload == "scene3d":
            observation["features"] = features
            observation["feature_evidence"] = feature_evidence
        _write_json(stage_path / OBSERVATION_ARTIFACT, observation)

        artifacts = sorted(
            path.relative_to(stage_path).as_posix()
            for path in stage_path.rglob("*")
            if path.is_file()
        )
        manifest = {
            "schema": SCHEMA_VERSION,
            "gate": BUNDLE_GATE,
            "workload": workload,
            "run_id": run_id,
            "attempts_total": 1,
            "attempts_completed": 1,
            "artifacts": artifacts,
            "sha256": {name: _sha256(stage_path / name) for name in artifacts},
        }
        _write_json(stage_path / "manifest.json", manifest)
        try:
            h1_vk_probe.adapt_bundle(stage_path, workload)
        except h1_vk_probe.VkProbeError as exc:
            raise VkObserverError(f"completed bundle failed H1 adapter verification: {exc}") from exc
        stage_path.rename(destination)
        return destination
    finally:
        if workload_process is not None:
            _terminate_workload(workload_process)
        if stage_path.exists():
            shutil.rmtree(stage_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prerequisite-bundle",
        type=Path,
        help="required adapter-valid short trial for campaigns lasting at least 3600 seconds",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        bundle = run_observer(
            config,
            args.output,
            prerequisite_bundle=args.prerequisite_bundle,
        )
    except VkObserverError as exc:
        print(f"H1 Vulkan observer failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": "PASS", "bundle": str(bundle)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
