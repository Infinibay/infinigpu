#!/usr/bin/env python3
"""Reproducible, fail-closed provenance shared by infinigpu evidence gates."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

PROVENANCE_SCHEMA = 1
RELEVANT_ENVIRONMENT = (
    "CI",
    "GITHUB_ACTIONS",
    "GITHUB_REF",
    "GITHUB_RUN_ID",
    "GITHUB_SHA",
    "INFINIGPU_ABI_VERSION",
    "INFINIGPU_CAPABILITY_GATE",
    "INFINIGPU_GATE_DURATION_SECONDS",
    "INFINIGPU_GATE_HEIGHT",
    "INFINIGPU_GATE_REFRESH_HZ",
    "INFINIGPU_GATE_RUN_KIND",
    "INFINIGPU_GATE_WIDTH",
    "INFINIGPU_GPU",
    "INFINIGPU_ICD_PATH",
    "INFINIGPU_REPLAY_BUILD_ID",
    "INFINIGPU_VK_DRIVER_FILES",
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: Sequence[str], repository: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            cwd=repository,
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        return {
            "command": list(command),
            "exit_code": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "command": list(command),
            "exit_code": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
        }


def _first_line(record: Mapping[str, Any]) -> str | None:
    if record.get("exit_code") != 0:
        return None
    lines = str(record.get("stdout", "")).strip().splitlines()
    return lines[0] if lines else None


def collect_provenance(repository: Path, environment: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Capture the immutable source identity and raw host tool outputs.

    Unknown or unavailable host tools remain explicit in ``raw_commands``; callers
    decide whether a particular gate profile requires them. A dirty repository is
    always returned as an integrity error because no commit SHA identifies it.
    """
    repository = repository.resolve()
    env = os.environ if environment is None else environment
    commands = {
        "git_head": _run(("git", "rev-parse", "HEAD"), repository),
        "git_status": _run(("git", "status", "--porcelain=v1", "--untracked-files=all"), repository),
        "kernel": _run(("uname", "-a"), repository),
        "qemu": _run(("qemu-system-x86_64", "--version"), repository),
        "driver": _run((
            "nvidia-smi",
            "--query-gpu=uuid,name,driver_version,vbios_version",
            "--format=csv,noheader,nounits",
        ), repository),
    }
    head = _first_line(commands["git_head"])
    status = commands["git_status"]
    dirty = status.get("exit_code") != 0 or bool(str(status.get("stdout", "")).strip())
    integrity_errors: list[str] = []
    if head is None or len(head) != 40:
        integrity_errors.append("repository HEAD is unavailable or malformed")
    if dirty:
        integrity_errors.append("repository has tracked or untracked changes")

    firmware_paths = {
        "bios_vendor": Path("/sys/class/dmi/id/bios_vendor"),
        "bios_version": Path("/sys/class/dmi/id/bios_version"),
        "bios_date": Path("/sys/class/dmi/id/bios_date"),
    }
    firmware: dict[str, str | None] = {}
    for name, path in firmware_paths.items():
        try:
            firmware[name] = path.read_text(encoding="utf-8").strip()
        except OSError:
            firmware[name] = None

    return {
        "schema": PROVENANCE_SCHEMA,
        "repository": {
            "head_sha": head,
            "clean": not dirty,
            "cargo_lock_sha256": _sha256(repository / "Cargo.lock"),
        },
        "host": {
            "kernel": _first_line(commands["kernel"]),
            "qemu": _first_line(commands["qemu"]),
            "driver": str(commands["driver"].get("stdout", "")).strip() or None,
            "firmware": firmware,
        },
        "environment": {name: env[name] for name in RELEVANT_ENVIRONMENT if name in env},
        "raw_commands": commands,
        "integrity_errors": integrity_errors,
    }


def provenance_is_reproducible(provenance: Mapping[str, Any]) -> bool:
    repository = provenance.get("repository")
    errors = provenance.get("integrity_errors")
    return (
        provenance.get("schema") == PROVENANCE_SCHEMA
        and isinstance(repository, Mapping)
        and repository.get("clean") is True
        and isinstance(repository.get("head_sha"), str)
        and len(repository["head_sha"]) == 40
        and isinstance(repository.get("cargo_lock_sha256"), str)
        and len(repository["cargo_lock_sha256"]) == 64
        and errors == []
    )
