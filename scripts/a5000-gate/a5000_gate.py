#!/usr/bin/env python3
"""Compatibility entry point for the importable ``scripts.a5000_gate`` package."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "a5000_gate" / "a5000_gate.py"),
        run_name="__main__",
    )
