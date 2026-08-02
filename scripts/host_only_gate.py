#!/usr/bin/env python3
"""Produce a closed host-only evidence bundle for gate IG-G0-REPRO."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from scripts.gate_provenance import collect_provenance, provenance_is_reproducible

SCHEMA_VERSION = 1
COMMANDS = (
    ("capability-tests", (sys.executable, "-m", "unittest", "discover", "-s", "scripts/capability_gate/tests", "-v")),
    ("a5000-tests", (sys.executable, "-m", "unittest", "discover", "-s", "scripts/a5000_gate/tests", "-v")),
    ("rust-workspace", ("cargo", "test", "--workspace", "--all-targets", "--locked")),
)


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


def write_metadata(bundle: Path, manifest: Mapping[str, Any], status: str, reasons: Sequence[str]) -> None:
    write(bundle / "result.json", canonical_json({
        "schema": SCHEMA_VERSION,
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
    hashes = {name: sha256(bundle / name) for name in sorted(artifacts + ["manifest.json"])}
    write(bundle / "sha256sums.json", canonical_json(hashes))


def verify_bundle(bundle: Path) -> None:
    manifest = json.loads((bundle / "manifest.json").read_text())
    hashes = json.loads((bundle / "sha256sums.json").read_text())
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or artifacts != sorted(set(artifacts)):
        raise ValueError("manifest artifacts are not a sorted unique list")
    expected = set(artifacts) | {"manifest.json", "sha256sums.json"}
    actual = {path.name for path in bundle.iterdir() if path.is_file() or path.is_symlink()}
    if actual != expected:
        raise ValueError("bundle artifact set mismatch")
    if set(hashes) != set(artifacts) | {"manifest.json"}:
        raise ValueError("bundle hash set mismatch")
    for name, digest in hashes.items():
        path = bundle / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"bundle artifact failed verification: {name}")


def run_bundle(output: Path, timeout: float) -> tuple[str, Path]:
    repository = REPOSITORY
    started = dt.datetime.now(dt.timezone.utc)
    provenance = collect_provenance(repository)
    bundle = output.resolve() / f"host-only-{started.strftime('%Y%m%dT%H%M%S.%fZ')}"
    bundle.mkdir(parents=True, exist_ok=False)
    write(bundle / "provenance.json", canonical_json(provenance))
    runs: dict[str, Any] = {}
    reasons: list[str] = []
    status = "PASS"
    if not provenance_is_reproducible(provenance):
        status = "INFRA_ERROR"
        reasons.extend(provenance["integrity_errors"])
    else:
        env = os.environ.copy()
        env.update({"LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"})
        for name, command in COMMANDS:
            before = time.monotonic()
            try:
                result = subprocess.run(command, cwd=repository, env=env, text=True,
                                        capture_output=True, timeout=timeout, check=False)
                timed_out = False
                returncode = result.returncode
                stdout = result.stdout
                stderr = result.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                returncode = None
                stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            record = {
                "command": list(command),
                "duration_seconds": time.monotonic() - before,
                "returncode": returncode,
                "timed_out": timed_out,
            }
            runs[name] = record
            write(bundle / f"{name}.run.json", canonical_json(record))
            write(bundle / f"{name}.stdout.log", stdout.encode())
            write(bundle / f"{name}.stderr.log", stderr.encode())
            if timed_out:
                status = "INFRA_ERROR"
                reasons.append(f"{name} timed out")
                break
            if returncode != 0:
                status = "FAIL"
                reasons.append(f"{name} exited {returncode}")
                break
    finished = dt.datetime.now(dt.timezone.utc)
    manifest = {
        "schema": SCHEMA_VERSION,
        "gate_id": "IG-G0-REPRO",
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "wall_elapsed_seconds": (finished - started).total_seconds(),
        "timeout_seconds_per_command": timeout,
        "runs": runs,
        "artifacts": [],
    }
    write_metadata(bundle, manifest, status, reasons)
    try:
        verify_bundle(bundle)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        status = "INFRA_ERROR"
        reasons = [f"bundle self-verification failed: {exc}"]
        write_metadata(bundle, manifest, status, reasons)
        verify_bundle(bundle)
    return status, bundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("host-only-evidence"))
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    status, bundle = run_bundle(args.output, args.timeout)
    print(json.dumps({"status": status, "bundle": str(bundle)}, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "INFRA_ERROR": 2}[status]


if __name__ == "__main__":
    raise SystemExit(main())
