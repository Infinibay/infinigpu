from pathlib import Path
import re
import unittest


INSTALL = Path(__file__).resolve().parents[1] / "install.sh"
ROOT = Path(__file__).resolve().parents[3]


def _heredoc(script: str, marker: str) -> str:
    match = re.search(
        rf"<<['\"]?{marker}['\"]?\n(?P<body>.*?)\n{marker}$",
        script,
        re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f"missing {marker} heredoc"
    return match.group("body")


class InstallContractTests(unittest.TestCase):
    def test_installs_native_and_snap_visible_icd_copies(self) -> None:
        script = INSTALL.read_text()

        self.assertIn('ICDDIR="/usr/share/vulkan/icd.d"', script)
        self.assertIn('SNAPVK="/var/lib/snapd/lib/vulkan/icd.d"', script)
        self.assertIn('SNAPGL="/var/lib/snapd/lib/gl"', script)
        self.assertIn(
            '"library_path": "libvulkan_infinigpu.so"',
            _heredoc(script, "SNAPICD"),
        )

    def test_session_environment_does_not_override_vulkan_discovery(self) -> None:
        script = INSTALL.read_text()
        environment = _heredoc(script, "ENVCONF")
        profile = _heredoc(script, "PROFCONF")

        for generated_config in (environment, profile):
            self.assertIn("MESA_LOADER_DRIVER_OVERRIDE=zink", generated_config)
            self.assertIn("GALLIUM_DRIVER=zink", generated_config)
            self.assertNotIn("VK_DRIVER_FILES", generated_config)
            self.assertNotIn("VK_ICD_FILENAMES", generated_config)


class PciIdentityContractTests(unittest.TestCase):
    def test_rust_device_and_guest_use_one_experimental_identity(self) -> None:
        ids = (ROOT / "crates/infinigpu-abi/src/ids.rs").read_text()
        kmd = (ROOT / "guest/linux/infinigpu.c").read_text()
        loopback = (ROOT / "crates/infinigpu-device/tests/loopback.rs").read_text()

        rust_vendor = int(
            re.search(r"PCI_VENDOR_ID: u16 = 0x([0-9A-Fa-f]+)", ids).group(1), 16
        )
        rust_device = int(
            re.search(r"PCI_DEVICE_ID: u16 = 0x([0-9A-Fa-f]+)", ids).group(1), 16
        )
        guest_vendor = int(
            re.search(r"#define IGPU_VENDOR 0x([0-9A-Fa-f]+)", kmd).group(1), 16
        )
        guest_device = int(
            re.search(r"#define IGPU_DEVICE 0x([0-9A-Fa-f]+)", kmd).group(1), 16
        )

        self.assertEqual((0x1AF4, 0x10F0), (rust_vendor, rust_device))
        self.assertEqual((rust_vendor, rust_device), (guest_vendor, guest_device))
        self.assertIn("0x1AF4", loopback)
        self.assertIn("0x10F0", loopback)

    def test_ga_build_propagates_the_hard_reservation_gate(self) -> None:
        ids = (ROOT / "crates/infinigpu-abi/src/ids.rs").read_text()
        device_manifest = (ROOT / "crates/infinigpu-device/Cargo.toml").read_text()
        deploy = (ROOT / "deploy/build-into.sh").read_text()

        self.assertIn('#[cfg(feature = "ga")]', ids)
        self.assertIn("compile_error!", ids)
        self.assertIn('ga = ["infinigpu-abi/ga"]', device_manifest)
        self.assertIn("INFINIGPU_GA_BUILD", deploy)
        self.assertIn("DEVICE_FEATURES=(--features ga)", deploy)
