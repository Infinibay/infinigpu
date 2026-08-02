#!/usr/bin/env python3
"""Fail-closed oracle for the two physical guest DRM/KMS tests.

The launcher owns process timeouts and stores raw logs in one immutable per-run
bundle.  This program evaluates those artifacts and always writes result.json
and manifest.json, including the attempted-run denominator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any

SOFTWARE_RENDERERS = re.compile(
    r"\b(?:llvmpipe|softpipe|lavapipe|swrast|kms_swrast|software rasterizer)\b", re.I
)
CARD0 = re.compile(r"(?:/dev/dri/card0|registered\s+(?:device\s+)?(?:as\s+)?/dev/dri/card0)", re.I)
KMS_PASS = re.compile(r"INFINIGPU-KMS:\s*PASS", re.I)
PRESENT = re.compile(r"present:.*(?:non-blank|frame)", re.I)
CAPTURE = re.compile(r"OK\s+frames=(\d+)\s+keyframes=(\d+)\s+dims=(\d+)x(\d+)")


def read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def ppm_pixels(path: Path) -> tuple[int, int, bytes]:
    """Read a binary P6 PPM without trusting dimensions or truncated payloads."""
    data = path.read_bytes()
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
            raise ValueError("truncated PPM header")
        return data[start:pos]

    if token() != b"P6":
        raise ValueError("frame is not a binary P6 PPM")
    width, height, maximum = (int(token()), int(token()), int(token()))
    if width <= 0 or height <= 0 or maximum != 255:
        raise ValueError("invalid PPM geometry or channel range")
    while pos < len(data) and data[pos] in b" \t\r\n":
        pos += 1
    expected = width * height * 3
    pixels = data[pos:]
    if len(pixels) != expected:
        raise ValueError(f"truncated/oversized PPM payload: {len(pixels)} != {expected}")
    return width, height, pixels


def validate_frame(path: Path, expected_dims: tuple[int, int] | None = None) -> dict[str, Any]:
    width, height, pixels = ppm_pixels(path)
    if expected_dims is not None and (width, height) != expected_dims:
        raise ValueError(
            f"decoded frame dimensions {width}x{height} do not match stream "
            f"{expected_dims[0]}x{expected_dims[1]}"
        )
    # Sample at most ~64k RGB pixels. A console frame must contain both a dark
    # background and visibly different glyph pixels; average alone lets a solid
    # grey/white corruption pass, while max alone lets one damaged pixel pass.
    pixel_count = width * height
    stride = max(1, pixel_count // 65_536)
    rgb = [pixels[i * 3 : i * 3 + 3] for i in range(0, pixel_count, stride)]
    luminances = [(77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8 for p in rgb]
    bright = sum(value >= 24 for value in luminances)
    dark = sum(value <= 12 for value in luminances)
    unique = len(set(rgb))
    sampled = len(rgb)
    if bright < max(8, sampled // 10_000):
        raise ValueError("frame is black or has no observable foreground pixels")
    if dark == 0 or unique < 3 or max(luminances) - min(luminances) < 16:
        raise ValueError("frame is uniform/incorrect rather than a rendered console")
    return {
        "width": width,
        "height": height,
        "sampled_pixels": sampled,
        "bright_samples": bright,
        "dark_samples": dark,
        "unique_sampled_rgb": unique,
        "luma_range": [min(luminances), max(luminances)],
    }


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def evaluate(args: argparse.Namespace) -> tuple[str, list[str], dict[str, Any]]:
    bundle = Path(args.bundle)
    serial = read(bundle / "serial.log")
    device = read(bundle / "dev.log")
    qemu = read(bundle / "qemu.log")
    capture = read(bundle / "capture.log")
    combined = "\n".join((serial, device, qemu, capture))
    reasons: list[str] = []
    metrics: dict[str, Any] = {
        "attempts_total": 1,
        "attempts_completed": 1,
        "qemu_exit_status": args.qemu_status,
    }

    if args.qemu_status == 124:
        reasons.append("QEMU timed out")
    elif args.qemu_status != 0:
        reasons.append(f"QEMU terminated abnormally with status {args.qemu_status}")
    if not CARD0.search(serial):
        reasons.append("guest /dev/dri/card0 was not observed")
    if not KMS_PASS.search(serial):
        reasons.append("guest KMS self-test PASS was not observed")
    software = SOFTWARE_RENDERERS.search(combined)
    if software:
        reasons.append(f"software renderer/fallback observed: {software.group(0)}")
    presents = len(PRESENT.findall(device))
    metrics["present_records"] = presents
    if presents < 1:
        reasons.append("no host presentation record was observed")

    if args.mode == "kms":
        frame = bundle / "frames" / "latest.ppm"
        try:
            metrics["frame"] = validate_frame(frame)
        except (OSError, ValueError) as exc:
            reasons.append(f"presented frame invalid: {exc}")
    else:
        metrics["capture_exit_status"] = args.capture_status
        if args.capture_status == 124:
            reasons.append("stream capture timed out")
        elif args.capture_status != 0:
            reasons.append(f"stream capture terminated abnormally with status {args.capture_status}")
        match = CAPTURE.search(capture)
        if not match:
            reasons.append("capture did not report a complete infiniPixel stream")
        else:
            frames, keyframes, width, height = map(int, match.groups())
            metrics.update(
                captured_frames=frames,
                captured_keyframes=keyframes,
                stream_dimensions=[width, height],
            )
            if frames < 1 or keyframes < 1:
                reasons.append("capture contains no frame or no keyframe")
            try:
                metrics["decoded_frame"] = validate_frame(
                    bundle / "decoded.ppm", (width, height)
                )
            except (OSError, ValueError) as exc:
                reasons.append(f"decoded stream frame invalid: {exc}")

    return ("PASS" if not reasons else "FAIL"), reasons, metrics


def write_evidence(bundle: Path, mode: str, status: str, reasons: list[str], metrics: dict[str, Any]) -> None:
    result = {"schema": 1, "gate": f"guest-{mode}", "status": status, "reasons": reasons, "metrics": metrics}
    (bundle / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    artifacts = sorted(
        path.relative_to(bundle).as_posix()
        for path in bundle.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    )
    manifest = {
        "schema": 1,
        "gate": f"guest-{mode}",
        "attempts_total": 1,
        "attempts_completed": 1,
        "artifacts": artifacts,
        "sha256": {name: digest(bundle / name) for name in artifacts},
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("kms", "kms-pixel"), required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--qemu-status", type=int, required=True)
    parser.add_argument("--capture-status", type=int, default=0)
    args = parser.parse_args()
    bundle = Path(args.bundle)
    status, reasons, metrics = evaluate(args)
    write_evidence(bundle, args.mode, status, reasons, metrics)
    print(json.dumps({"status": status, "bundle": str(bundle), "reasons": reasons}, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
