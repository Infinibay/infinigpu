#!/usr/bin/env bash
set -euo pipefail

# Installs a udev rule granting the active desktop session user (via systemd-logind uaccess)
# permission to redirect USB devices (gamepads, USB headsets/mics, flash drives, webcams)
# through infinigpu-client without running it as root.

# Note: Must be numbered BEFORE 73-seat-late.rules so systemd-logind applies the uaccess ACL!
RULE_PATH="/etc/udev/rules.d/70-infinigpu-usb.rules"
OLD_RULE_PATH="/etc/udev/rules.d/99-infinigpu-usb.rules"

echo "Installing InfiniGPU USB redirection udev rule to ${RULE_PATH}..."
if [[ -f "${OLD_RULE_PATH}" ]]; then
  sudo rm -f "${OLD_RULE_PATH}"
fi
sudo tee "${RULE_PATH}" >/dev/null <<'EOF'
# Allow the active local desktop user to open USB devices for InfiniGPU USB redirection
# Numbered 70- so it runs before systemd's 73-seat-late.rules (required for TAG+="uaccess").
SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", MODE="0660", TAG+="uaccess"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb --action=change
sudo udevadm settle

echo "Done! USB redirection permissions are active (no reboot required)."
