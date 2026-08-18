#!/usr/bin/env python3
"""Adapt a closed physical guest-KMS bundle into one H1 ``kms2d`` document.

This adapter does not infer missing H1 facts from a successful legacy oracle.  In
addition to a valid ``guest-kms-pixel`` result, the bundle must contain a hashed
``h1-kms2d-observation.json`` produced by the same run.  That observation must
explicitly identify the hardware renderer, physical GPU activity, DRM/KMS
operations, remote-client delivery, and a fresh frame whose digest is checked
against the retained decoded frame.

Invalid, incomplete, open, symlinked, or digest-inconsistent bundles are rejected
with exit status 2 and no H1 document on stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from scripts.kms_oracle import H1_SCHEMA_VERSION, ppm_pixels

LEGACY_GATE = "guest-kms-pixel"
OBSERVATION_ARTIFACT = "h1-kms2d-observation.json"
OBSERVATION_TYPE = "h1-kms2d-physical-observation"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
SOFTWARE_RENDERERS = (
    "llvmpipe",
    "softpipe",
    "lavapipe",
    "swrast",
    "kms_swrast",
    "software rasterizer",
)


class Kms2dProbeError(Exception):
    """The retained run cannot support a trustworthy H1 KMS2D document."""


def _sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _load_object(path: Path, context: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Kms2dProbeError(f"{context} is unreadable or invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise Kms2dProbeError(f"{context} must be a JSON object")
    return value


def _string(value: Mapping[str, Any], key: str, context: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise Kms2dProbeError(f"{context}.{key} must be a non-empty string")
    return item.strip()


def _bool(value: Mapping[str, Any], key: str, context: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        raise Kms2dProbeError(f"{context}.{key} must be boolean")
    return item


def _int(value: Mapping[str, Any], key: str, context: str, minimum: int = 0) -> int:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
        raise Kms2dProbeError(f"{context}.{key} must be an integer >= {minimum}")
    return item


def _digest(value: Mapping[str, Any], key: str, context: str) -> str:
    item = _string(value, key, context)
    if not SHA256_PATTERN.fullmatch(item):
        raise Kms2dProbeError(f"{context}.{key} must be a lowercase SHA-256 digest")
    return item


def _child(value: Mapping[str, Any], key: str, context: str) -> Mapping[str, Any]:
    item = value.get(key)
    if not isinstance(item, Mapping):
        raise Kms2dProbeError(f"{context}.{key} must be an object")
    return item


def verify_legacy_bundle(bundle: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the closed artifact set and all hashes in a legacy physical bundle."""
    if bundle.is_symlink() or not bundle.is_dir():
        raise Kms2dProbeError("bundle must be a real directory, not a symlink")
    manifest = _load_object(bundle / "manifest.json", "manifest.json")
    if manifest.get("schema") != 1 or manifest.get("gate") != LEGACY_GATE:
        raise Kms2dProbeError(f"manifest must identify schema-1 {LEGACY_GATE}")
    if manifest.get("attempts_total") != 1 or manifest.get("attempts_completed") != 1:
        raise Kms2dProbeError("manifest must describe one completed physical attempt")

    artifacts = manifest.get("artifacts")
    hashes = manifest.get("sha256")
    if not isinstance(artifacts, list) or any(not isinstance(item, str) for item in artifacts):
        raise Kms2dProbeError("manifest.artifacts must be a string array")
    if artifacts != sorted(set(artifacts)):
        raise Kms2dProbeError("manifest.artifacts must be unique and sorted")
    if not isinstance(hashes, dict) or set(hashes) != set(artifacts):
        raise Kms2dProbeError("manifest.sha256 must exactly cover every artifact")
    if OBSERVATION_ARTIFACT not in artifacts:
        raise Kms2dProbeError(f"bundle lacks required {OBSERVATION_ARTIFACT}")

    expected = set(artifacts) | {"manifest.json"}
    actual: set[str] = set()
    try:
        for path in bundle.rglob("*"):
            relative = path.relative_to(bundle).as_posix()
            if path.is_symlink():
                raise Kms2dProbeError(f"bundle contains a symlink: {relative}")
            if path.is_file():
                actual.add(relative)
    except OSError as exc:
        raise Kms2dProbeError(f"bundle artifact tree is unreadable: {exc}") from exc
    if actual != expected:
        raise Kms2dProbeError(
            "bundle artifact set mismatch; "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )

    for name in artifacts:
        path = bundle / name
        try:
            if path.resolve().parent == bundle.resolve() or bundle.resolve() in path.resolve().parents:
                pass
            else:
                raise Kms2dProbeError(f"artifact escapes bundle: {name}")
        except OSError as exc:
            raise Kms2dProbeError(f"cannot resolve artifact {name}: {exc}") from exc
        digest = hashes.get(name)
        if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
            raise Kms2dProbeError(f"invalid manifest SHA-256 for {name}")
        if not path.is_file() or _sha256(path) != digest:
            raise Kms2dProbeError(f"SHA-256 mismatch for bundle artifact {name}")

    result = _load_object(bundle / "result.json", "result.json")
    if result.get("schema") != 1 or result.get("gate") != LEGACY_GATE:
        raise Kms2dProbeError(f"result.json must identify schema-1 {LEGACY_GATE}")
    if result.get("status") != "PASS":
        raise Kms2dProbeError("legacy physical oracle did not report PASS")
    metrics = _child(result, "metrics", "result")
    if metrics.get("attempts_total") != 1 or metrics.get("attempts_completed") != 1:
        raise Kms2dProbeError("result metrics do not prove one completed attempt")
    if metrics.get("qemu_exit_status") != 0 or metrics.get("capture_exit_status") != 0:
        raise Kms2dProbeError("QEMU and remote capture must both exit successfully")
    if _int(metrics, "present_records", "result.metrics", 1) < 1:
        raise Kms2dProbeError("legacy result contains no host presentation record")
    if _int(metrics, "captured_frames", "result.metrics", 1) < 1:
        raise Kms2dProbeError("legacy result contains no remotely captured frame")
    if _int(metrics, "captured_keyframes", "result.metrics", 1) < 1:
        raise Kms2dProbeError("legacy result contains no remotely captured keyframe")
    return manifest, result


def adapt_bundle(bundle: Path) -> dict[str, Any]:
    """Return an H1 KMS2D probe document only for complete same-run evidence."""
    _, result = verify_legacy_bundle(bundle)
    observation = _load_object(bundle / OBSERVATION_ARTIFACT, OBSERVATION_ARTIFACT)
    if observation.get("schema") != H1_SCHEMA_VERSION:
        raise Kms2dProbeError(f"observation.schema must be {H1_SCHEMA_VERSION}")
    if observation.get("type") != OBSERVATION_TYPE:
        raise Kms2dProbeError(f"observation.type must be {OBSERVATION_TYPE}")
    if observation.get("completed") is not True:
        raise Kms2dProbeError("physical KMS2D observation is incomplete")
    run_id = _string(observation, "run_id", "observation")

    renderer = _child(observation, "renderer", "observation")
    renderer_name = _string(renderer, "name", "observation.renderer")
    renderer_class = _string(renderer, "class", "observation.renderer")
    if renderer_class != "hardware" or any(
        token in renderer_name.lower() for token in SOFTWARE_RENDERERS
    ):
        raise Kms2dProbeError("observation does not identify a hardware renderer")
    if not _bool(renderer, "gpu_activity", "observation.renderer"):
        raise Kms2dProbeError("observation does not prove physical GPU activity")
    activity_run_id = _string(renderer, "activity_run_id", "observation.renderer")
    if activity_run_id != run_id:
        raise Kms2dProbeError("GPU activity evidence belongs to a different run")

    display = _child(observation, "display", "observation")
    if _string(display, "api", "observation.display").lower() != "drm/kms":
        raise Kms2dProbeError("observation does not prove the DRM/KMS display path")
    if not _bool(display, "atomic_modeset", "observation.display"):
        raise Kms2dProbeError("observation does not prove an atomic modeset")
    if not _bool(display, "page_flip", "observation.display"):
        raise Kms2dProbeError("observation does not prove a page flip")
    if _string(display, "run_id", "observation.display") != run_id:
        raise Kms2dProbeError("DRM/KMS evidence belongs to a different run")

    client = _child(observation, "client", "observation")
    if not _bool(client, "received", "observation.client"):
        raise Kms2dProbeError("observation does not prove delivery to the remote client")
    if _string(client, "run_id", "observation.client") != run_id:
        raise Kms2dProbeError("client evidence belongs to a different run")

    frame = _child(observation, "frame", "observation")
    if _string(frame, "run_id", "observation.frame") != run_id:
        raise Kms2dProbeError("frame evidence belongs to a different run")
    if not _bool(frame, "fresh", "observation.frame"):
        raise Kms2dProbeError("observation does not prove a causally fresh frame")
    if not _bool(frame, "correct", "observation.frame"):
        raise Kms2dProbeError("observation graphical oracle did not accept the frame")
    content_id = _string(frame, "content_id", "observation.frame")
    expected_content_id = _string(frame, "expected_content_id", "observation.frame")
    if content_id != expected_content_id:
        raise Kms2dProbeError("observed frame content identity does not match the challenge")
    frame_digest = _digest(frame, "sha256", "observation.frame")
    expected_digest = _digest(frame, "expected_sha256", "observation.frame")
    if frame_digest != expected_digest:
        raise Kms2dProbeError("observed frame digest does not match the graphical oracle")

    artifact_name = _string(frame, "artifact", "observation.frame")
    if artifact_name != "decoded.ppm":
        raise Kms2dProbeError("KMS2D frame must bind to the remotely decoded decoded.ppm")
    frame_path = bundle / artifact_name
    if _sha256(frame_path) != frame_digest:
        raise Kms2dProbeError("retained decoded frame does not match observation SHA-256")
    try:
        width, height, _ = ppm_pixels(frame_path)
    except (OSError, ValueError) as exc:
        raise Kms2dProbeError(f"decoded frame is invalid: {exc}") from exc
    observed_width = _int(frame, "width", "observation.frame", 1)
    observed_height = _int(frame, "height", "observation.frame", 1)
    if (width, height) != (observed_width, observed_height):
        raise Kms2dProbeError("decoded frame geometry does not match the observation")

    metrics = _child(result, "metrics", "result")
    stream_dimensions = metrics.get("stream_dimensions")
    if stream_dimensions != [width, height]:
        raise Kms2dProbeError("decoded frame geometry does not match the captured stream")

    return {
        "schema": H1_SCHEMA_VERSION,
        "type": "display-workload",
        "workload": "kms2d",
        "completed": True,
        "in_vm": True,
        "renderer": {
            "name": renderer_name,
            "class": "hardware",
            "gpu_activity": True,
        },
        "client_received": True,
        "frame": {
            "fresh": True,
            "correct": True,
            "width": width,
            "height": height,
            "content_id": content_id,
            "expected_content_id": expected_content_id,
            "sha256": frame_digest,
            "expected_sha256": expected_digest,
        },
        "display_api": "DRM/KMS",
        "atomic_modeset": True,
        "page_flip": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        document = adapt_bundle(args.bundle.resolve())
    except Kms2dProbeError as exc:
        print(f"H1 KMS2D evidence rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(document, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
