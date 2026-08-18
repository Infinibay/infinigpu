#!/usr/bin/env python3
"""Fail-closed pixel oracle for A113 terminal glyph/damage preservation.

The guest workload (`guest/diagnostics/a113_terminal_oracle.sh`) produces two frames with identical
logical terminal contents: one after paced scrolling and one after a clean repaint. This gate compares
the decoded remote-client PPMs inside the terminal viewport, tolerating only small codec quantization.
It writes a machine-readable result so a screenshot cannot be promoted to evidence by eye alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


class InfraError(Exception):
    """The captures or invocation cannot support a trustworthy verdict."""


def _sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _read_ppm(path: Path) -> tuple[int, int, bytes]:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise InfraError(f"cannot read {path}: {error}") from error
    pos = 0

    def token() -> bytes:
        nonlocal pos
        while pos < len(data):
            if data[pos] == ord("#"):
                end = data.find(b"\n", pos)
                pos = len(data) if end < 0 else end + 1
            elif data[pos] in b" \t\r\n":
                pos += 1
            else:
                break
        start = pos
        while pos < len(data) and data[pos] not in b" \t\r\n#":
            pos += 1
        if start == pos:
            raise InfraError(f"truncated PPM header: {path}")
        return data[start:pos]

    try:
        magic = token()
        width = int(token())
        height = int(token())
        maximum = int(token())
    except (ValueError, OverflowError) as error:
        raise InfraError(f"invalid PPM header: {path}") from error
    if magic != b"P6" or width <= 0 or height <= 0 or maximum != 255:
        raise InfraError(f"unsupported PPM geometry/encoding: {path}")
    # P6 permits every byte value in the raster. Consume the required header
    # separator, not an arbitrary whitespace run that could eat dark pixels.
    if pos >= len(data) or data[pos] not in b" \t\r\n":
        raise InfraError(f"missing PPM raster separator: {path}")
    if data[pos : pos + 2] == b"\r\n":
        pos += 2
    else:
        pos += 1
    pixels = data[pos:]
    expected = width * height * 3
    if len(pixels) != expected:
        raise InfraError(f"PPM payload length {len(pixels)} != {expected}: {path}")
    return width, height, pixels


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def _ratio(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be in [0,1]")
    return value


def evaluate(args: argparse.Namespace) -> tuple[str, list[str], dict[str, Any]]:
    scroll_path = Path(args.scroll)
    reference_path = Path(args.reference)
    sw, sh, scroll = _read_ppm(scroll_path)
    rw, rh, reference = _read_ppm(reference_path)
    if (sw, sh) != (rw, rh):
        raise InfraError(f"capture dimensions disagree: scroll={sw}x{sh}, reference={rw}x{rh}")

    x0 = args.left
    y0 = args.top
    x1 = sw - args.right
    y1 = sh - args.bottom
    if not (0 <= x0 < x1 <= sw and 0 <= y0 < y1 <= sh):
        raise InfraError(f"empty/out-of-bounds ROI {(x0, y0, x1, y1)} for {sw}x{sh}")

    tolerance = args.channel_tolerance
    bad_pixels = 0
    total_channel_delta = 0
    max_channel_delta = 0
    row_bad = [0] * (y1 - y0)
    bright_reference = 0
    dark_reference = 0
    reference_colors: set[bytes] = set()
    for y in range(y0, y1):
        for x in range(x0, x1):
            offset = (y * sw + x) * 3
            lhs = scroll[offset : offset + 3]
            rhs = reference[offset : offset + 3]
            deltas = tuple(abs(a - b) for a, b in zip(lhs, rhs))
            total_channel_delta += sum(deltas)
            pixel_delta = max(deltas)
            max_channel_delta = max(max_channel_delta, pixel_delta)
            if pixel_delta > tolerance:
                bad_pixels += 1
                row_bad[y - y0] += 1
            luminance = (77 * rhs[0] + 150 * rhs[1] + 29 * rhs[2]) >> 8
            bright_reference += luminance >= 140
            dark_reference += luminance <= 64
            # Bound memory while still rejecting a uniform/blank "reference" frame.
            if len(reference_colors) < 4096:
                reference_colors.add(rhs)

    roi_width = x1 - x0
    roi_height = y1 - y0
    roi_pixels = roi_width * roi_height
    bad_ratio = bad_pixels / roi_pixels
    worst_row_bad = max(row_bad, default=0)
    worst_row_ratio = worst_row_bad / roi_width
    mean_channel_delta = total_channel_delta / (roi_pixels * 3)
    bad_rows = sum(value > 0 for value in row_bad)

    reasons: list[str] = []
    if bright_reference < max(256, roi_pixels // 20_000):
        reasons.append("reference viewport has too few bright glyph pixels")
    if dark_reference < roi_pixels // 2:
        reasons.append("reference viewport does not contain the expected dark terminal background")
    if len(reference_colors) < 8:
        reasons.append("reference viewport is uniform or lacks anti-aliased glyph coverage")
    if bad_ratio > args.max_bad_ratio:
        reasons.append(
            f"scroll/reference mismatch ratio {bad_ratio:.8f} exceeds {args.max_bad_ratio:.8f}"
        )
    if worst_row_ratio > args.max_worst_row_ratio:
        reasons.append(
            f"worst damaged row ratio {worst_row_ratio:.8f} exceeds "
            f"{args.max_worst_row_ratio:.8f}"
        )

    metrics: dict[str, Any] = {
        "schema": 1,
        "captures": {
            "scroll": {"path": str(scroll_path), "sha256": _sha256(scroll_path)},
            "reference": {"path": str(reference_path), "sha256": _sha256(reference_path)},
        },
        "frame": {"width": sw, "height": sh},
        "roi": {"x": x0, "y": y0, "width": roi_width, "height": roi_height},
        "limits": {
            "channel_tolerance": tolerance,
            "max_bad_ratio": args.max_bad_ratio,
            "max_worst_row_ratio": args.max_worst_row_ratio,
        },
        "comparison": {
            "bad_pixels": bad_pixels,
            "bad_pixel_ratio": bad_ratio,
            "bad_rows": bad_rows,
            "worst_row_bad_pixels": worst_row_bad,
            "worst_row_bad_ratio": worst_row_ratio,
            "max_channel_delta": max_channel_delta,
            "mean_channel_delta": mean_channel_delta,
        },
        "reference_content": {
            "bright_pixels": bright_reference,
            "dark_pixels": dark_reference,
            "unique_rgb_at_least": len(reference_colors),
        },
    }
    return ("FAIL" if reasons else "PASS"), reasons, metrics


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scroll", required=True, help="P6 PPM after the paced scroll workload")
    parser.add_argument("--reference", required=True, help="P6 PPM after the clean repaint")
    parser.add_argument("--output", required=True, help="result JSON path")
    parser.add_argument("--left", type=_positive_int, default=0)
    parser.add_argument("--top", type=_positive_int, default=46)
    parser.add_argument("--right", type=_positive_int, default=10)
    parser.add_argument("--bottom", type=_positive_int, default=10)
    parser.add_argument("--channel-tolerance", type=_positive_int, default=12)
    parser.add_argument("--max-bad-ratio", type=_ratio, default=0.0005)
    parser.add_argument("--max-worst-row-ratio", type=_ratio, default=0.01)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        status, reasons, metrics = evaluate(args)
    except InfraError as error:
        status, reasons, metrics = "INFRA_ERROR", [str(error)], {"schema": 1}
    document = {"status": status, "reasons": reasons, "metrics": metrics}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps(document, sort_keys=True))
    return {"PASS": 0, "FAIL": 1, "INFRA_ERROR": 2}[status]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
