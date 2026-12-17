#!/usr/bin/env bash
set -euo pipefail

# Installs a udev rule granting the active desktop session user (via systemd-logind uaccess)
# permission to redirect USB devices (gamepads, USB headsets/mics, flash drives, webcams)
# through infinigpu-client without running it as root.

RULE_PATH="/etc/udev/rules.d/99-infinigpu-usb.rules"

echo "Installing InfiniGPU USB redirection udev rule to ${RULE_PATH}..."
sudo tee "${RULE_PATH}" >/dev/null <<'EOF'
# Allow the active local desktop user to open USB devices for InfiniGPU USB redirection
SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", MODE="0660", TAG+="uaccess"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb --action=change

echo "Done! USB redirection permissions are active (no reboot required)."
