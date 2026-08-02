#!/usr/bin/env python3
"""Fail-closed Mesa/Zink OpenGL 3.1 desktop capability evidence runner.

The runner is intended to execute *inside the guest VM*.  It does not infer a
capability from package presence or a headless pbuffer: every required command
must emit one JSON object on stdout and exercise the real guest stack.

Required probe protocols (schema 1):

identity:
  {"type":"identity","schema":1,"in_vm":true,
   "gpu":{"vendor":"NVIDIA","model":"RTX A5000","uuid":"..."},
   "icd":{"name":"infinigpu","path":"/usr/share/vulkan/icd.d/infinigpu.json",
          "api_version":"1.3.0"}}
egl:
  {"type":"egl","schema":1,"drm_device_match":"PASS",
   "gles2_control":"PASS","gles3_control":"PASS","robust_context":"PASS",
   "context_sweep_completed":true,"renderer_class":"hardware-zink",
   "render_readback":true,"completed":true}
gl:
  {"type":"gl","schema":1,"api":"OpenGL","version":"3.1 Mesa ...",
   "renderer":"zink Vulkan 1.3(infinigpu ...)","window_system":"wayland"}
deqp / cts:
  {"type":"conformance","schema":1,"suite":"dEQP-GL31",
   "total":100,"passed":100,"failed":0,"crashed":0,"timed_out":0,
   "not_supported":0,"completed":true}
gtk / qt:
  {"type":"toolkit","schema":1,"toolkit":"gtk4","backend":"wayland",
   "renderer":"zink ...","window_mapped":true,"frames":120,
   "correct_frames":120,"completed":true}

A zero probe exit is necessary but never sufficient.  Missing GPU/VM/ICD,
timeouts, malformed or incomplete evidence, and incomplete artifact sets are
INFRA_ERROR.  Complete evidence that demonstrates an unsupported capability is
FAIL.  PASS requires all six probes.  Every result is retained in a closed,
SHA-256 verified evidence bundle.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Mapping, Sequence

from scripts.gate_provenance import collect_provenance, provenance_is_reproducible

SCHEMA_VERSION = 1
REQUIRED_PROBES = ("identity", "egl", "gl", "deqp", "cts", "gtk", "qt")
SOFTWARE_RENDERERS = (
    "llvmpipe", "softpipe", "lavapipe", "kms_swrast", "swrast",
    "software rasterizer",
)
SAFE_PROBE_NAME = re.compile(r"[a-z][a-z0-9_-]*\Z")


class InfraError(Exception):
    """The lab did not produce complete, trustworthy evidence."""


@dataclasses.dataclass(frozen=True)
class ProbeResult:
    name: str
    command: str
    returncode: int | None
    duration_seconds: float
    timed_out: bool
    stdout: str
    stderr: str


@dataclasses.dataclass(frozen=True)
class Verdict:
    status: str
    reasons: tuple[str, ...]
    metrics: Mapping[str, Any]


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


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


def parse_commands(values: Sequence[str]) -> dict[str, str]:
    commands: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise InfraError("--command must be NAME=COMMAND")
        name, command = value.split("=", 1)
        name = name.strip()
        command = command.strip()
        if not SAFE_PROBE_NAME.fullmatch(name) or not command or name in commands:
            raise InfraError(f"invalid or duplicate probe command: {name!r}")
        commands[name] = command
    missing = set(REQUIRED_PROBES) - commands.keys()
    extra = commands.keys() - set(REQUIRED_PROBES)
    if missing or extra:
        raise InfraError(
            f"probe command set mismatch; missing={sorted(missing)}, unexpected={sorted(extra)}"
        )
    return commands


def run_command(name: str, command: str, timeout: float,
                env: Mapping[str, str]) -> ProbeResult:
    started = time.monotonic()
    try:
        result = subprocess.run(
            ["/bin/sh", "-c", command],
            text=True,
            capture_output=True,
            timeout=timeout,
            env=dict(env),
            check=False,
        )
        return ProbeResult(
            name, command, result.returncode, time.monotonic() - started,
            False, result.stdout, result.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        return ProbeResult(
            name, command, None, time.monotonic() - started,
            True, _timeout_text(exc.stdout), _timeout_text(exc.stderr),
        )


def parse_probe_document(name: str, stdout: str) -> dict[str, Any]:
    if not stdout.strip():
        raise InfraError(f"probe {name} produced empty stdout")
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise InfraError(f"probe {name} stdout is not one JSON document: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise InfraError(f"probe {name} document must be a JSON object")
    if value.get("schema") != SCHEMA_VERSION:
        raise InfraError(f"probe {name} must use schema {SCHEMA_VERSION}")
    return value


def _required_string(obj: Mapping[str, Any], key: str, context: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InfraError(f"{context}.{key} must be a non-empty string")
    return value.strip()


def _required_int(obj: Mapping[str, Any], key: str, context: str,
                  minimum: int = 0) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise InfraError(f"{context}.{key} must be an integer >= {minimum}")
    return value


def _parse_version(text: str, context: str) -> tuple[int, int]:
    match = re.search(r"(?<!\d)(\d+)\.(\d+)(?!\d)", text)
    if not match:
        raise InfraError(f"{context} does not contain a major.minor version")
    return int(match.group(1)), int(match.group(2))


def _renderer_reasons(renderer: str, context: str) -> list[str]:
    lowered = renderer.lower()
    reasons: list[str] = []
    if "zink" not in lowered:
        reasons.append(f"{context} renderer is not Zink: {renderer}")
    software = next((token for token in SOFTWARE_RENDERERS if token in lowered), None)
    if software:
        reasons.append(f"{context} software renderer is forbidden: {renderer}")
    return reasons


def evaluate(documents: Mapping[str, Mapping[str, Any]], *,
             expected_icd: str = "infinigpu") -> Verdict:
    """Validate complete probe documents without executing commands."""
    if set(documents) != set(REQUIRED_PROBES):
        raise InfraError(
            "probe document set mismatch; "
            f"missing={sorted(set(REQUIRED_PROBES) - documents.keys())}, "
            f"unexpected={sorted(documents.keys() - set(REQUIRED_PROBES))}"
        )

    reasons: list[str] = []
    identity = documents["identity"]
    if identity.get("type") != "identity":
        raise InfraError("identity.type must be identity")
    if identity.get("in_vm") is not True:
        raise InfraError("identity probe did not prove execution inside the guest VM")
    gpu = identity.get("gpu")
    icd = identity.get("icd")
    if not isinstance(gpu, dict) or not isinstance(icd, dict):
        raise InfraError("identity.gpu and identity.icd must be objects")
    gpu_vendor = _required_string(gpu, "vendor", "identity.gpu")
    gpu_model = _required_string(gpu, "model", "identity.gpu")
    gpu_uuid = _required_string(gpu, "uuid", "identity.gpu")
    icd_name = _required_string(icd, "name", "identity.icd")
    icd_path = _required_string(icd, "path", "identity.icd")
    icd_api = _required_string(icd, "api_version", "identity.icd")
    _parse_version(icd_api, "identity.icd.api_version")
    if expected_icd.lower() not in (icd_name + " " + icd_path).lower():
        reasons.append(f"active ICD is not expected {expected_icd}: {icd_name} ({icd_path})")

    egl = documents["egl"]
    if egl.get("type") != "egl":
        raise InfraError("egl.type must be egl")
    egl_drm_match = _required_string(egl, "drm_device_match", "egl")
    gles2_control = _required_string(egl, "gles2_control", "egl")
    gles3_control = _required_string(egl, "gles3_control", "egl")
    robust_context = _required_string(egl, "robust_context", "egl")
    renderer_class = _required_string(egl, "renderer_class", "egl")
    valid_outcomes = {"PASS", "EGL_BAD_MATCH", "FAIL", "INFRA"}
    for field, value in (
        ("gles2_control", gles2_control),
        ("gles3_control", gles3_control),
        ("robust_context", robust_context),
    ):
        if value not in valid_outcomes:
            raise InfraError(f"egl.{field} has unknown outcome: {value}")
    for field in ("context_sweep_completed", "render_readback", "completed"):
        if not isinstance(egl.get(field), bool):
            raise InfraError(f"egl.{field} must be a boolean")

    if egl_drm_match != "PASS":
        if egl_drm_match == "INFRA":
            raise InfraError("EGL probe did not establish the DRM device match")
        raise InfraError(f"egl.drm_device_match has unknown outcome: {egl_drm_match}")
    if gles2_control == "INFRA" or gles3_control == "INFRA":
        raise InfraError("EGL positive controls were not executable in this environment")
    if gles2_control != "PASS":
        reasons.append(f"EGL GLES2 positive control failed: {gles2_control}")
    if gles3_control != "PASS":
        reasons.append(f"EGL GLES3 positive control failed: {gles3_control}")
    if robust_context == "INFRA":
        raise InfraError("EGL robust-context request was not observed")
    if robust_context != "PASS":
        reasons.append(f"EGL robust-context request failed: {robust_context}")
    if not egl["context_sweep_completed"]:
        if robust_context == "PASS":
            raise InfraError("EGL context sweep did not complete")
        reasons.append("EGL context sweep stopped at the demonstrated failing request")
    if renderer_class == "software":
        reasons.append("EGL software renderer is forbidden")
    elif renderer_class == "non-zink":
        reasons.append("EGL renderer is not Zink")
    elif renderer_class == "unobserved":
        if robust_context == "PASS":
            raise InfraError("EGL renderer identity was not observed")
    elif renderer_class != "hardware-zink":
        raise InfraError(f"egl.renderer_class has unknown value: {renderer_class}")
    if renderer_class == "hardware-zink" and not egl["render_readback"]:
        reasons.append("EGL/Zink render readback did not pass")
    if not egl["completed"] and not reasons:
        raise InfraError("EGL probe did not reach a classifiable terminal result")

    gl = documents["gl"]
    if gl.get("type") != "gl":
        raise InfraError("gl.type must be gl")
    if _required_string(gl, "api", "gl").lower() != "opengl":
        reasons.append("GL probe did not create a desktop OpenGL context")
    gl_version_text = _required_string(gl, "version", "gl")
    gl_major, gl_minor = _parse_version(gl_version_text, "gl.version")
    gl_renderer = _required_string(gl, "renderer", "gl")
    gl_window_system = _required_string(gl, "window_system", "gl")
    if (gl_major, gl_minor) < (3, 1):
        reasons.append(f"OpenGL version {gl_major}.{gl_minor} is below 3.1")
    reasons.extend(_renderer_reasons(gl_renderer, "GL"))
    if gl_window_system.lower() != "wayland":
        reasons.append(f"GL window system is not Wayland: {gl_window_system}")

    conformance_metrics: dict[str, Any] = {}
    for name in ("deqp", "cts"):
        doc = documents[name]
        if doc.get("type") != "conformance":
            raise InfraError(f"{name}.type must be conformance")
        suite = _required_string(doc, "suite", name)
        if name not in suite.lower() and not (name == "cts" and "conformance" in suite.lower()):
            raise InfraError(f"{name}.suite does not identify the required suite")
        if doc.get("completed") is not True:
            raise InfraError(f"{name} did not report a completed run")
        total = _required_int(doc, "total", name, 1)
        passed = _required_int(doc, "passed", name)
        failed = _required_int(doc, "failed", name)
        crashed = _required_int(doc, "crashed", name)
        timed_out = _required_int(doc, "timed_out", name)
        not_supported = _required_int(doc, "not_supported", name)
        denominator = passed + failed + crashed + timed_out + not_supported
        if denominator != total:
            raise InfraError(
                f"{name} denominator is incomplete: outcomes={denominator}, total={total}"
            )
        if failed or crashed or timed_out or not_supported or passed != total:
            reasons.append(
                f"{name} did not pass completely: passed={passed}/{total}, failed={failed}, "
                f"crashed={crashed}, timed_out={timed_out}, not_supported={not_supported}"
            )
        conformance_metrics[name] = {
            "suite": suite, "total": total, "passed": passed, "failed": failed,
            "crashed": crashed, "timed_out": timed_out,
            "not_supported": not_supported,
        }

    toolkit_metrics: dict[str, Any] = {}
    for name in ("gtk", "qt"):
        doc = documents[name]
        if doc.get("type") != "toolkit":
            raise InfraError(f"{name}.type must be toolkit")
        toolkit = _required_string(doc, "toolkit", name)
        if name not in toolkit.lower():
            raise InfraError(f"{name}.toolkit does not identify {name}")
        backend = _required_string(doc, "backend", name)
        renderer = _required_string(doc, "renderer", name)
        if doc.get("completed") is not True:
            raise InfraError(f"{name} smoke test did not complete")
        if doc.get("window_mapped") is not True:
            reasons.append(f"{name} did not map a real window")
        frames = _required_int(doc, "frames", name, 1)
        correct_frames = _required_int(doc, "correct_frames", name)
        if correct_frames > frames:
            raise InfraError(f"{name}.correct_frames exceeds frames")
        if correct_frames != frames:
            reasons.append(f"{name} frame correctness {correct_frames}/{frames}")
        if backend.lower() != "wayland":
            reasons.append(f"{name} backend is not Wayland: {backend}")
        reasons.extend(_renderer_reasons(renderer, name.upper()))
        toolkit_metrics[name] = {
            "toolkit": toolkit, "backend": backend, "frames": frames,
            "correct_frames": correct_frames,
        }

    metrics = {
        "schema": SCHEMA_VERSION,
        "gpu": {"vendor": gpu_vendor, "model": gpu_model, "uuid": gpu_uuid},
        "icd": {"name": icd_name, "path": icd_path, "api_version": icd_api},
        "egl": {
            "drm_device_match": egl_drm_match,
            "gles2_control": gles2_control,
            "gles3_control": gles3_control,
            "robust_context": robust_context,
            "context_sweep_completed": egl["context_sweep_completed"],
            "renderer_class": renderer_class,
            "render_readback": egl["render_readback"],
            "completed": egl["completed"],
        },
        "gl": {
            "version": gl_version_text, "major": gl_major, "minor": gl_minor,
            "renderer": gl_renderer, "window_system": gl_window_system,
        },
        "conformance": conformance_metrics,
        "toolkits": toolkit_metrics,
    }
    return Verdict("FAIL" if reasons else "PASS", tuple(reasons), metrics)


def verify_bundle(bundle: Path) -> None:
    """Verify the closed artifact set and each digest in a bundle."""
    try:
        manifest = json.loads((bundle / "manifest.json").read_text())
        hashes = json.loads((bundle / "sha256sums.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise InfraError(f"bundle metadata is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(hashes, dict):
        raise InfraError("bundle manifest and hash set must be JSON objects")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or any(not isinstance(item, str) for item in artifacts):
        raise InfraError("manifest.artifacts must be a string array")
    if artifacts != sorted(set(artifacts)):
        raise InfraError("manifest.artifacts must be unique and sorted")
    if any(Path(name).name != name or name in {"manifest.json", "sha256sums.json"}
           for name in artifacts):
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
        digest = hashes.get(name)
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise InfraError(f"bundle artifact is missing or is a symlink: {name}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise InfraError(f"invalid SHA-256 digest for {name}")
        if _sha256(path) != digest:
            raise InfraError(f"SHA-256 mismatch for {name}")


def _write_metadata(bundle: Path, manifest: Mapping[str, Any], status: str,
                    reasons: Sequence[str], metrics: Mapping[str, Any]) -> None:
    _write(bundle / "metrics.json", canonical_json(metrics))
    _write(bundle / "result.json", canonical_json({
        "schema": SCHEMA_VERSION, "status": status, "reasons": list(reasons),
    }))
    artifacts = sorted(
        path.name for path in bundle.iterdir()
        if path.is_file() and path.name not in {"manifest.json", "sha256sums.json"}
    )
    manifest_doc = dict(manifest)
    manifest_doc["artifacts"] = artifacts
    _write(bundle / "manifest.json", canonical_json(manifest_doc))
    hashes = {name: _sha256(bundle / name) for name in sorted(artifacts + ["manifest.json"])}
    _write(bundle / "sha256sums.json", canonical_json(hashes))


def run_bundle(args: argparse.Namespace) -> tuple[str, Path]:
    started = dt.datetime.now(dt.timezone.utc)
    stamp = started.strftime("%Y%m%dT%H%M%S.%fZ")
    repository = Path(__file__).resolve().parents[2]
    provenance = collect_provenance(repository)
    bundle = Path(args.output).resolve() / f"capability-{stamp}"
    bundle.mkdir(parents=True, exist_ok=False)
    _write(bundle / "provenance.json", canonical_json(provenance))
    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "gate": "mesa-zink-opengl31-desktop",
        "started_utc": started.isoformat(),
        "expected_icd": args.expected_icd,
        "probe_timeout_seconds": args.timeout,
        "commands": {},
        "probe_runs": {},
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
        commands = parse_commands(args.command)
        manifest["commands"] = commands
        env = os.environ.copy()
        # The gate does not force Zink.  The probe must observe the guest's selected
        # renderer; an accidental or externally forced software fallback is rejected.
        env["INFINIGPU_CAPABILITY_GATE"] = "1"
        documents: dict[str, Mapping[str, Any]] = {}
        for name in REQUIRED_PROBES:
            result = run_command(name, commands[name], args.timeout, env)
            _write(bundle / f"{name}.stdout.json", result.stdout.encode())
            _write(bundle / f"{name}.stderr.log", result.stderr.encode())
            run_record = {
                "command": result.command,
                "returncode": result.returncode,
                "duration_seconds": result.duration_seconds,
                "timed_out": result.timed_out,
            }
            manifest["probe_runs"][name] = run_record
            _write(bundle / f"{name}.run.json", canonical_json(run_record))
            if result.timed_out:
                raise InfraError(f"probe {name} timed out after {args.timeout}s")
            if result.returncode != 0:
                raise InfraError(f"probe {name} exited {result.returncode}")
            documents[name] = parse_probe_document(name, result.stdout)
        verdict = evaluate(documents, expected_icd=args.expected_icd)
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
    parser.add_argument(
        "--command", action="append", default=[], metavar="NAME=COMMAND",
        help="required names: identity, egl, gl, deqp, cts, gtk, qt",
    )
    parser.add_argument("--expected-icd", default="infinigpu")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--output", default="capability-evidence")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    status, bundle = run_bundle(args)
    print(json.dumps({"status": status, "bundle": str(bundle)}, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "INFRA_ERROR": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
