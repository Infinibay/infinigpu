#!/usr/bin/env python3
"""Adapt closed physical Vulkan/Wayland bundles into H1 display documents.

A bundle is accepted only when its closed, SHA-256-verifiable artifact set contains
an explicit same-run observation for either ``vkcube`` or ``scene3d``.  The
observation must bind guest execution, Vulkan/Wayland WSI, hardware renderer and
physical GPU activity, remote-client delivery, and a fresh decoded frame.  The
owned ``scene3d`` workload must additionally prove every H1-required 3D feature.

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

from scripts.kms_oracle import (
    H1_REQUIRED_SCENE_FEATURES,
    H1_SCHEMA_VERSION,
    ppm_pixels,
)

BUNDLE_GATE = "h1-vulkan-wayland"
OBSERVATION_ARTIFACT = "h1-vk-observation.json"
OBSERVATION_TYPE = "h1-vulkan-wayland-physical-observation"
WORKLOADS = ("vkcube", "scene3d")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
SOFTWARE_RENDERERS = (
    "llvmpipe",
    "softpipe",
    "lavapipe",
    "swrast",
    "kms_swrast",
    "software rasterizer",
)


class VkProbeError(Exception):
    """The retained run cannot support a trustworthy H1 Vulkan document."""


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
        raise VkProbeError(f"{context} is unreadable or invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise VkProbeError(f"{context} must be a JSON object")
    return value


def _string(value: Mapping[str, Any], key: str, context: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise VkProbeError(f"{context}.{key} must be a non-empty string")
    return item.strip()


def _bool(value: Mapping[str, Any], key: str, context: str) -> bool:
    item = value.get(key)
    if not isinstance(item, bool):
        raise VkProbeError(f"{context}.{key} must be boolean")
    return item


def _int(value: Mapping[str, Any], key: str, context: str, minimum: int = 0) -> int:
    item = value.get(key)
    if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
        raise VkProbeError(f"{context}.{key} must be an integer >= {minimum}")
    return item


def _digest(value: Mapping[str, Any], key: str, context: str) -> str:
    item = _string(value, key, context)
    if not SHA256_PATTERN.fullmatch(item):
        raise VkProbeError(f"{context}.{key} must be a lowercase SHA-256 digest")
    return item


def _child(value: Mapping[str, Any], key: str, context: str) -> Mapping[str, Any]:
    item = value.get(key)
    if not isinstance(item, Mapping):
        raise VkProbeError(f"{context}.{key} must be an object")
    return item


def verify_bundle(bundle: Path, workload: str) -> dict[str, Any]:
    """Verify a closed physical bundle and return its hashed observation."""
    if workload not in WORKLOADS:
        raise VkProbeError(f"unsupported Vulkan workload: {workload}")
    if bundle.is_symlink() or not bundle.is_dir():
        raise VkProbeError("bundle must be a real directory, not a symlink")

    manifest = _load_object(bundle / "manifest.json", "manifest.json")
    if manifest.get("schema") != H1_SCHEMA_VERSION or manifest.get("gate") != BUNDLE_GATE:
        raise VkProbeError(f"manifest must identify schema-1 {BUNDLE_GATE}")
    if manifest.get("workload") != workload:
        raise VkProbeError("manifest workload does not match the requested workload")
    if manifest.get("attempts_total") != 1 or manifest.get("attempts_completed") != 1:
        raise VkProbeError("manifest must describe one completed physical attempt")

    artifacts = manifest.get("artifacts")
    hashes = manifest.get("sha256")
    if not isinstance(artifacts, list) or any(not isinstance(item, str) for item in artifacts):
        raise VkProbeError("manifest.artifacts must be a string array")
    if artifacts != sorted(set(artifacts)):
        raise VkProbeError("manifest.artifacts must be unique and sorted")
    if not isinstance(hashes, dict) or set(hashes) != set(artifacts):
        raise VkProbeError("manifest.sha256 must exactly cover every artifact")
    if OBSERVATION_ARTIFACT not in artifacts:
        raise VkProbeError(f"bundle lacks required {OBSERVATION_ARTIFACT}")

    expected = set(artifacts) | {"manifest.json"}
    actual: set[str] = set()
    try:
        for path in bundle.rglob("*"):
            relative = path.relative_to(bundle).as_posix()
            if path.is_symlink():
                raise VkProbeError(f"bundle contains a symlink: {relative}")
            if path.is_file():
                actual.add(relative)
    except OSError as exc:
        raise VkProbeError(f"bundle artifact tree is unreadable: {exc}") from exc
    if actual != expected:
        raise VkProbeError(
            "bundle artifact set mismatch; "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )

    resolved_bundle = bundle.resolve()
    for name in artifacts:
        path = bundle / name
        try:
            resolved_path = path.resolve()
        except OSError as exc:
            raise VkProbeError(f"cannot resolve artifact {name}: {exc}") from exc
        if resolved_bundle not in resolved_path.parents:
            raise VkProbeError(f"artifact escapes bundle: {name}")
        digest = hashes.get(name)
        if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
            raise VkProbeError(f"invalid manifest SHA-256 for {name}")
        if not path.is_file() or _sha256(path) != digest:
            raise VkProbeError(f"SHA-256 mismatch for bundle artifact {name}")

    return _load_object(bundle / OBSERVATION_ARTIFACT, OBSERVATION_ARTIFACT)


def _verify_same_run(value: Mapping[str, Any], run_id: str, context: str) -> None:
    if _string(value, "run_id", context) != run_id:
        raise VkProbeError(f"{context} evidence belongs to a different run")


def _verify_scene_features(observation: Mapping[str, Any], run_id: str) -> list[str]:
    raw_features = observation.get("features")
    if not isinstance(raw_features, list) or any(
        not isinstance(feature, str) or not feature for feature in raw_features
    ):
        raise VkProbeError("observation.features must be a string array")
    if len(raw_features) != len(set(raw_features)):
        raise VkProbeError("observation.features must not contain duplicates")
    missing = H1_REQUIRED_SCENE_FEATURES - set(raw_features)
    if missing:
        raise VkProbeError("scene3d does not declare required features: " + ", ".join(sorted(missing)))

    evidence = _child(observation, "feature_evidence", "observation")
    if set(evidence) != H1_REQUIRED_SCENE_FEATURES:
        missing_evidence = H1_REQUIRED_SCENE_FEATURES - set(evidence)
        unexpected = set(evidence) - H1_REQUIRED_SCENE_FEATURES
        raise VkProbeError(
            "scene3d feature evidence set mismatch; "
            f"missing={sorted(missing_evidence)}, unexpected={sorted(unexpected)}"
        )
    for feature in sorted(H1_REQUIRED_SCENE_FEATURES):
        proof = evidence[feature]
        if not isinstance(proof, Mapping):
            raise VkProbeError(f"observation.feature_evidence.{feature} must be an object")
        context = f"observation.feature_evidence.{feature}"
        if not _bool(proof, "exercised", context):
            raise VkProbeError(f"scene3d does not prove feature execution: {feature}")
        _verify_same_run(proof, run_id, context)
    return raw_features


def adapt_bundle(bundle: Path, workload: str) -> dict[str, Any]:
    """Return one H1 Vulkan document only for complete same-run evidence."""
    observation = verify_bundle(bundle, workload)
    if observation.get("schema") != H1_SCHEMA_VERSION:
        raise VkProbeError(f"observation.schema must be {H1_SCHEMA_VERSION}")
    if observation.get("type") != OBSERVATION_TYPE:
        raise VkProbeError(f"observation.type must be {OBSERVATION_TYPE}")
    if observation.get("workload") != workload:
        raise VkProbeError("observation workload does not match the requested workload")
    if observation.get("completed") is not True:
        raise VkProbeError("physical Vulkan observation is incomplete")
    run_id = _string(observation, "run_id", "observation")

    vm = _child(observation, "vm", "observation")
    if not _bool(vm, "in_vm", "observation.vm"):
        raise VkProbeError("observation does not prove execution inside the guest VM")
    _verify_same_run(vm, run_id, "observation.vm")

    wsi = _child(observation, "wsi", "observation")
    if _string(wsi, "api", "observation.wsi").lower() != "vulkan":
        raise VkProbeError("observation does not prove Vulkan execution")
    if _string(wsi, "window_system", "observation.wsi").lower() != "wayland":
        raise VkProbeError("observation does not prove the Wayland window system")
    _verify_same_run(wsi, run_id, "observation.wsi")

    renderer = _child(observation, "renderer", "observation")
    renderer_name = _string(renderer, "name", "observation.renderer")
    renderer_class = _string(renderer, "class", "observation.renderer")
    if renderer_class != "hardware" or any(
        token in renderer_name.lower() for token in SOFTWARE_RENDERERS
    ):
        raise VkProbeError("observation does not identify a hardware renderer")
    if not _bool(renderer, "gpu_activity", "observation.renderer"):
        raise VkProbeError("observation does not prove physical GPU activity")
    if _string(renderer, "activity_run_id", "observation.renderer") != run_id:
        raise VkProbeError("GPU activity evidence belongs to a different run")

    client = _child(observation, "client", "observation")
    if not _bool(client, "received", "observation.client"):
        raise VkProbeError("observation does not prove delivery to the remote client")
    _verify_same_run(client, run_id, "observation.client")

    frame = _child(observation, "frame", "observation")
    _verify_same_run(frame, run_id, "observation.frame")
    if not _bool(frame, "fresh", "observation.frame"):
        raise VkProbeError("observation does not prove a causally fresh frame")
    if not _bool(frame, "correct", "observation.frame"):
        raise VkProbeError("observation graphical oracle did not accept the frame")
    content_id = _string(frame, "content_id", "observation.frame")
    expected_content_id = _string(frame, "expected_content_id", "observation.frame")
    if content_id != expected_content_id:
        raise VkProbeError("observed frame content identity does not match the challenge")
    frame_digest = _digest(frame, "sha256", "observation.frame")
    expected_digest = _digest(frame, "expected_sha256", "observation.frame")
    if frame_digest != expected_digest:
        raise VkProbeError("observed frame digest does not match the graphical oracle")

    artifact_name = _string(frame, "artifact", "observation.frame")
    if artifact_name != "decoded.ppm":
        raise VkProbeError("Vulkan frame must bind to the remotely decoded decoded.ppm")
    frame_path = bundle / artifact_name
    if _sha256(frame_path) != frame_digest:
        raise VkProbeError("retained decoded frame does not match observation SHA-256")
    try:
        width, height, _ = ppm_pixels(frame_path)
    except (OSError, ValueError) as exc:
        raise VkProbeError(f"decoded frame is invalid: {exc}") from exc
    if (width, height) != (
        _int(frame, "width", "observation.frame", 1),
        _int(frame, "height", "observation.frame", 1),
    ):
        raise VkProbeError("decoded frame geometry does not match the observation")

    document: dict[str, Any] = {
        "schema": H1_SCHEMA_VERSION,
        "type": "display-workload",
        "workload": workload,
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
        "api": "Vulkan",
        "window_system": "Wayland",
    }
    if workload == "scene3d":
        document["features"] = _verify_scene_features(observation, run_id)
    return document


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        document = adapt_bundle(args.bundle.resolve(), args.workload)
    except VkProbeError as exc:
        print(f"H1 Vulkan evidence rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(document, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
