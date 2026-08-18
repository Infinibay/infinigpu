#!/usr/bin/env python3
"""Run the complete H1 guest graphics gate and emit a closed evidence bundle.

Exactly four platform-specific probe commands are required: ``kms2d``,
``vkcube``, ``scene3d`` and ``wire``. Each command must emit one schema-1 JSON
object matching :func:`scripts.kms_oracle.evaluate_h1`. Raw stdout, stderr and
execution metadata are retained even when a probe times out or exits non-zero.

Malformed, missing or interrupted evidence and non-reproducible source are
``INFRA_ERROR`` and never enable the H1 claim. Complete evidence of incorrect
behavior is ``FAIL``. Only complete correct evidence is ``PASS``.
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
import sys
import time
from typing import Any, Mapping, Sequence

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from scripts.gate_provenance import collect_provenance, provenance_is_reproducible
from scripts.kms_oracle import H1InfraError, H1_SCHEMA_VERSION, H1_WORKLOADS, evaluate_h1

GATE_ID = "IG-H1-GRAPHICS"
SAFE_WORKLOAD = re.compile(r"[a-z][a-z0-9_-]*\Z")


@dataclasses.dataclass(frozen=True)
class ProbeRun:
    name: str
    command: str
    returncode: int | None
    duration_seconds: float
    timed_out: bool
    stdout: str
    stderr: str


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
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


def timeout_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def parse_commands(values: Sequence[str]) -> dict[str, str]:
    commands: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise H1InfraError("--command must be WORKLOAD=COMMAND")
        name, command = value.split("=", 1)
        name = name.strip()
        command = command.strip()
        if not SAFE_WORKLOAD.fullmatch(name) or not command or name in commands:
            raise H1InfraError(f"invalid or duplicate H1 command: {name!r}")
        commands[name] = command
    missing = set(H1_WORKLOADS) - commands.keys()
    unexpected = commands.keys() - set(H1_WORKLOADS)
    if missing or unexpected:
        raise H1InfraError(
            "H1 command set mismatch; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    return commands


def parse_probe_document(name: str, stdout: str) -> dict[str, Any]:
    if not stdout.strip():
        raise H1InfraError(f"{name} probe produced empty stdout")
    try:
        document = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise H1InfraError(
            f"{name} probe stdout is not exactly one JSON document: {exc.msg}"
        ) from exc
    if not isinstance(document, dict):
        raise H1InfraError(f"{name} probe document must be an object")
    return document


def run_command(name: str, command: str, timeout: float, env: Mapping[str, str]) -> ProbeRun:
    started = time.monotonic()
    try:
        result = subprocess.run(
            ["/bin/sh", "-c", command],
            cwd=REPOSITORY,
            env=dict(env),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return ProbeRun(
            name=name,
            command=command,
            returncode=result.returncode,
            duration_seconds=time.monotonic() - started,
            timed_out=False,
            stdout=result.stdout,
            stderr=result.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        return ProbeRun(
            name=name,
            command=command,
            returncode=None,
            duration_seconds=time.monotonic() - started,
            timed_out=True,
            stdout=timeout_text(exc.stdout),
            stderr=timeout_text(exc.stderr),
        )


def write_metadata(
    bundle: Path,
    manifest: Mapping[str, Any],
    status: str,
    reasons: Sequence[str],
    metrics: Mapping[str, Any],
) -> None:
    write(bundle / "metrics.json", canonical_json(metrics))
    write(
        bundle / "result.json",
        canonical_json(
            {
                "schema": H1_SCHEMA_VERSION,
                "gate_id": GATE_ID,
                "status": status,
                "reasons": list(reasons),
                "claim_enabled": status == "PASS",
            }
        ),
    )
    artifacts = sorted(
        path.name
        for path in bundle.iterdir()
        if path.is_file() and path.name not in {"manifest.json", "sha256sums.json"}
    )
    manifest_document = dict(manifest)
    manifest_document["artifacts"] = artifacts
    write(bundle / "manifest.json", canonical_json(manifest_document))
    hashes = {
        name: sha256(bundle / name)
        for name in sorted(artifacts + ["manifest.json"])
    }
    write(bundle / "sha256sums.json", canonical_json(hashes))


def verify_bundle(bundle: Path) -> None:
    """Reject open, unsafe, malformed or digest-inconsistent H1 bundles."""
    try:
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        hashes = json.loads((bundle / "sha256sums.json").read_text(encoding="utf-8"))
        result = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise H1InfraError(f"H1 bundle metadata is unreadable: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(hashes, dict) or not isinstance(result, dict):
        raise H1InfraError("H1 bundle metadata documents must be objects")
    if manifest.get("schema") != H1_SCHEMA_VERSION or manifest.get("gate_id") != GATE_ID:
        raise H1InfraError("H1 manifest has the wrong schema or gate ID")
    if result.get("schema") != H1_SCHEMA_VERSION or result.get("gate_id") != GATE_ID:
        raise H1InfraError("H1 result has the wrong schema or gate ID")
    status = result.get("status")
    if status not in {"PASS", "FAIL", "INFRA_ERROR"}:
        raise H1InfraError("H1 result has an unknown status")
    if result.get("claim_enabled") is not (status == "PASS"):
        raise H1InfraError("H1 claim_enabled is inconsistent with result status")

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or any(not isinstance(name, str) for name in artifacts):
        raise H1InfraError("manifest.artifacts must be a string array")
    if artifacts != sorted(set(artifacts)):
        raise H1InfraError("manifest.artifacts must be unique and sorted")
    if any(
        Path(name).name != name or name in {"manifest.json", "sha256sums.json"}
        for name in artifacts
    ):
        raise H1InfraError("manifest contains an unsafe or reserved artifact name")
    expected_files = set(artifacts) | {"manifest.json", "sha256sums.json"}
    try:
        actual_files = {
            path.name for path in bundle.iterdir() if path.is_file() or path.is_symlink()
        }
    except OSError as exc:
        raise H1InfraError(f"H1 bundle directory is unreadable: {exc}") from exc
    if actual_files != expected_files:
        raise H1InfraError(
            "H1 bundle artifact set mismatch; "
            f"missing={sorted(expected_files - actual_files)}, "
            f"unexpected={sorted(actual_files - expected_files)}"
        )
    expected_hashes = set(artifacts) | {"manifest.json"}
    if set(hashes) != expected_hashes:
        raise H1InfraError("H1 bundle hash set does not match the manifest")
    for name in sorted(expected_hashes):
        path = bundle / name
        digest = hashes.get(name)
        if path.is_symlink() or not path.is_file():
            raise H1InfraError(f"H1 bundle artifact is missing or is a symlink: {name}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise H1InfraError(f"invalid SHA-256 digest for H1 artifact {name}")
        if sha256(path) != digest:
            raise H1InfraError(f"SHA-256 mismatch for H1 artifact {name}")


def run_bundle(args: argparse.Namespace) -> tuple[str, Path]:
    started = dt.datetime.now(dt.timezone.utc)
    provenance = collect_provenance(REPOSITORY)
    stamp = started.strftime("%Y%m%dT%H%M%S.%fZ")
    bundle = Path(args.output).resolve() / f"h1-{stamp}"
    bundle.mkdir(parents=True, exist_ok=False)
    write(bundle / "provenance.json", canonical_json(provenance))

    manifest: dict[str, Any] = {
        "schema": H1_SCHEMA_VERSION,
        "gate_id": GATE_ID,
        "started_utc": started.isoformat(),
        "timeout_seconds_per_probe": args.timeout,
        "commands": {},
        "probe_runs": {},
        "artifacts": [],
    }
    status = "INFRA_ERROR"
    reasons: list[str] = []
    metrics: Mapping[str, Any] = {}
    try:
        if not provenance_is_reproducible(provenance):
            errors = provenance.get("integrity_errors")
            detail = (
                "; ".join(str(item) for item in errors)
                if isinstance(errors, list)
                else "unknown provenance error"
            )
            raise H1InfraError(f"H1 source is not a clean reproducible commit: {detail}")
        commands = parse_commands(args.command)
        manifest["commands"] = commands
        env = os.environ.copy()
        env.update({
            "INFINIGPU_CAPABILITY_GATE": "1",
            "INFINIGPU_GATE_ID": GATE_ID,
        })
        documents: dict[str, Mapping[str, Any]] = {}
        for name in H1_WORKLOADS:
            probe = run_command(name, commands[name], args.timeout, env)
            write(bundle / f"{name}.stdout.json", probe.stdout.encode())
            write(bundle / f"{name}.stderr.log", probe.stderr.encode())
            record = {
                "command": probe.command,
                "duration_seconds": probe.duration_seconds,
                "returncode": probe.returncode,
                "timed_out": probe.timed_out,
            }
            manifest["probe_runs"][name] = record
            write(bundle / f"{name}.run.json", canonical_json(record))
            if probe.timed_out:
                raise H1InfraError(f"{name} probe timed out after {args.timeout}s")
            if probe.returncode != 0:
                raise H1InfraError(f"{name} probe exited {probe.returncode}")
            documents[name] = parse_probe_document(name, probe.stdout)
        verdict = evaluate_h1(documents)
        status = verdict.status
        reasons = list(verdict.reasons)
        metrics = verdict.metrics
    except (H1InfraError, OSError) as exc:
        reasons = [str(exc)]

    finished = dt.datetime.now(dt.timezone.utc)
    manifest["finished_utc"] = finished.isoformat()
    manifest["wall_elapsed_seconds"] = (finished - started).total_seconds()
    write_metadata(bundle, manifest, status, reasons, metrics)
    try:
        verify_bundle(bundle)
    except H1InfraError as exc:
        status = "INFRA_ERROR"
        reasons = [f"H1 bundle self-verification failed: {exc}"]
        metrics = {}
        write_metadata(bundle, manifest, status, reasons, metrics)
        verify_bundle(bundle)
    return status, bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--command",
        action="append",
        default=[],
        metavar="WORKLOAD=COMMAND",
        help="required workloads: kms2d, vkcube, scene3d, wire",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output", default="h1-evidence")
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
