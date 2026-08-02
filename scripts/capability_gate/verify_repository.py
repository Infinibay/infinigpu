#!/usr/bin/env python3
"""Run capability-gate regressions and write normalized repository evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Sequence

EXPECTED_TESTS = 26
TEST_COMMAND = (
    sys.executable,
    "-m",
    "unittest",
    "discover",
    "-s",
    "scripts/capability_gate/tests",
    "-v",
)
DIFF_COMMAND = ("git", "diff", "--check")


def run(
    command: Sequence[str],
    repository: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=repository,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def cache_directories(repository: Path) -> list[str]:
    """Return repository-relative Python bytecode cache directories."""
    found: list[str] = []
    for root, directories, _files in os.walk(repository):
        directories[:] = sorted(name for name in directories if name != ".git")
        if "__pycache__" in directories:
            found.append(str((Path(root) / "__pycache__").relative_to(repository)))
    return sorted(found)


def test_evidence(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    combined = result.stdout + result.stderr
    passed_tests = sorted(re.findall(r"^(.+?) \.\.\. ok$", combined, re.MULTILINE))
    summary = re.search(r"^Ran (\d+) tests? in [^\n]+$", combined, re.MULTILINE)
    reported_count = int(summary.group(1)) if summary else None
    passed = (
        result.returncode == 0
        and reported_count == EXPECTED_TESTS
        and len(passed_tests) == EXPECTED_TESTS
        and re.search(r"^OK$", combined, re.MULTILINE) is not None
    )
    evidence: dict[str, Any] = {
        "command": list(TEST_COMMAND),
        "bytecode_disabled": True,
        "exit_code": result.returncode,
        "expected_count": EXPECTED_TESTS,
        "reported_count": reported_count,
        "passed_count": len(passed_tests),
        "passed_tests": passed_tests,
        "status": "PASS" if passed else "FAIL",
    }
    if not passed:
        evidence["stdout"] = result.stdout
        evidence["stderr"] = result.stderr
    return evidence


def build_evidence(repository: Path) -> dict[str, Any]:
    test_env = os.environ.copy()
    test_env.update({
        "LC_ALL": "C",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    })
    tests = test_evidence(run(TEST_COMMAND, repository, test_env))

    caches = cache_directories(repository)
    cache_check = {
        "command": ["find", ".", "-type", "d", "-name", "__pycache__"],
        "count": len(caches),
        "paths": caches,
        "status": "PASS" if not caches else "FAIL",
    }

    diff = run(DIFF_COMMAND, repository)
    diff_check = {
        "command": list(DIFF_COMMAND),
        "exit_code": diff.returncode,
        "stdout": diff.stdout,
        "stderr": diff.stderr,
        "status": "PASS" if diff.returncode == 0 else "FAIL",
    }

    checks = (tests, cache_check, diff_check)
    return {
        "schema": 1,
        "repository_verification": "capability-gate",
        "status": "PASS" if all(check["status"] == "PASS" for check in checks) else "FAIL",
        "checks": {
            "capability_gate_tests": tests,
            "python_cache_directories": cache_check,
            "git_diff_check": diff_check,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("verification.json"),
        help="normalized JSON evidence path",
    )
    args = parser.parse_args(argv)

    repository = Path(__file__).resolve().parents[2]
    evidence = build_evidence(repository)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"artifact": str(output), "status": evidence["status"]}, sort_keys=True))
    return 0 if evidence["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
