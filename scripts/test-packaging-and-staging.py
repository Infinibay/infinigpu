#!/usr/bin/env python3
"""Automated regression tests for InfiniGPU staging scripts, packaging, Dockerfile.host, and release workflows."""

import json
import os
import plistlib
import subprocess
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
INFINIGPU_ROOT = REPO_ROOT / "infinigpu"


def test_stage_nvidia_egl_cleans_stale_sos_records_version_and_emits_jsons():
    script = INFINIGPU_ROOT / "scripts" / "stage-nvidia-egl.sh"
    assert script.is_file(), f"missing {script}"

    with tempfile.TemporaryDirectory(prefix="infinigpu-stage-test-") as tmp:
        tmp_path = Path(tmp)
        out_dir = tmp_path / "nvidia-egl"
        (out_dir / "gbm").mkdir(parents=True)

        # Seed stale versioned .so* files from an older NVIDIA driver release.
        stale_top = out_dir / "libnvidia-eglcore.so.550.00.00"
        stale_gbm = out_dir / "gbm" / "stale-old.so.1"
        stale_top.write_bytes(b"stale")
        stale_gbm.write_bytes(b"stale")

        fake_ver = tmp_path / "nvidia_version"
        fake_ver.write_text("570.124.04\n", encoding="utf-8")

        fake_vk_icd = tmp_path / "nvidia_icd.json"
        fake_vk_icd.write_text(
            json.dumps(
                {
                    "file_format_version": "1.0.1",
                    "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.4.303"},
                }
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["INFINIGPU_NVIDIA_STAGE_DIR"] = str(out_dir)
        env["INFINIGPU_NVIDIA_VERSION_FILE"] = str(fake_ver)
        env["INFINIGPU_HOST_VK_ICD"] = str(fake_vk_icd)

        subprocess.run(["bash", str(script)], check=True, env=env, capture_output=True, text=True)

        assert not stale_top.exists(), "stale .so.* in OUT_DIR was not cleaned before staging"
        assert not stale_gbm.exists(), "stale .so.* in OUT_DIR/gbm was not cleaned before staging"

        ver_file = out_dir / ".driver_version"
        assert ver_file.is_file(), ".driver_version must be written"
        assert ver_file.read_text(encoding="utf-8").strip() == "570.124.04"

        vk_icd = json.loads((out_dir / "nvidia_icd.json").read_text(encoding="utf-8"))
        assert vk_icd["ICD"]["library_path"] == "/usr/local/lib/nvidia-egl/libGLX_nvidia.so.0"
        assert vk_icd["ICD"]["api_version"] == "1.4.303"

        egl_vendor = json.loads((out_dir / "10_nvidia.json").read_text(encoding="utf-8"))
        assert egl_vendor["ICD"]["library_path"] == "/usr/local/lib/nvidia-egl/libEGL_nvidia.so.0"

        gbm_plat = json.loads((out_dir / "15_nvidia_gbm.json").read_text(encoding="utf-8"))
        assert gbm_plat["ICD"]["library_path"] == "/usr/local/lib/nvidia-egl/libnvidia-egl-gbm.so.1"


def test_dockerfile_host_installs_intel_media_va_driver():
    dockerfile = (INFINIGPU_ROOT / "Dockerfile.host").read_text(encoding="utf-8")
    assert "mesa-va-drivers" in dockerfile
    assert "intel-media-va-driver" in dockerfile
    assert "amd64" in dockerfile


def test_deb_depends_and_appimage_library_bundling():
    required_deb_deps = [
        "libasound2t64 | libasound2",
        "libxkbcommon0",
        "libxkbcommon-x11-0",
        "libxcb1",
        "libxcb-xkb1",
        "libusbredirhost1t64 | libusbredirhost1",
    ]
    cargo_toml = (INFINIGPU_ROOT / "crates" / "infinigpu-client" / "Cargo.toml").read_text(
        encoding="utf-8"
    )
    build_sh = (INFINIGPU_ROOT / "scripts" / "build-packages.sh").read_text(encoding="utf-8")

    for dep in required_deb_deps:
        assert dep in cargo_toml, f"missing '{dep}' in Cargo.toml [package.metadata.deb]"
        assert dep in build_sh, f"missing '{dep}' in build-packages.sh .deb Depends"

    required_appimage_libs = [
        "libusbredirhost.so.1",
        "libusbredirparser.so.1",
        "libusb-1.0.so.0",
        "libxkbcommon-x11.so.0",
        "libxkbcommon.so.0",
        "libxcb-xkb.so.1",
    ]
    for lib in required_appimage_libs:
        assert lib in build_sh, f"missing AppImage bundled lib '{lib}' in build-packages.sh"

    assert "--entitlements" in build_sh, "build_dmg() must pass --entitlements to codesign"


def test_macos_entitlements_plist():
    ent_path = INFINIGPU_ROOT / "packaging" / "macos" / "entitlements.plist"
    assert ent_path.is_file(), f"missing {ent_path}"
    with ent_path.open("rb") as f:
        data = plistlib.load(f)
    assert data.get("com.apple.security.device.audio-input") is True


def test_release_client_workflows_valid_and_compliant():
    workflows = [
        REPO_ROOT / ".github" / "workflows" / "release-client.yml",
        INFINIGPU_ROOT / ".github" / "workflows" / "release-client.yml",
    ]
    for wf_path in workflows:
        text = wf_path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(text)
        assert isinstance(parsed, dict) and "jobs" in parsed, f"invalid YAML in {wf_path}"
        assert "pip install" not in text, f"PEP 668 forbidden 'pip install' found in {wf_path}"
        assert "python3-boto3" in text, f"missing python3-boto3 apt install in {wf_path}"
        assert "downloads/client/latest/SHA256SUMS.txt" in text, f"missing canonical latest SHA256SUMS.txt in {wf_path}"
        assert "latest-SHA256SUMS.txt" in text, f"missing canonical SHA256SUMS generator in {wf_path}"
        assert ".minisig" in text, f"missing .minisig upload handling in {wf_path}"

    root_wf = workflows[0].read_text(encoding="utf-8")
    assert "--entitlements infinigpu/packaging/macos/entitlements.plist" in root_wf


def main():
    tests = [
        test_stage_nvidia_egl_cleans_stale_sos_records_version_and_emits_jsons,
        test_dockerfile_host_installs_intel_media_va_driver,
        test_deb_depends_and_appimage_library_bundling,
        test_macos_entitlements_plist,
        test_release_client_workflows_valid_and_compliant,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} packaging/staging/workflow checks passed.")


if __name__ == "__main__":
    main()
