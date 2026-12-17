#!/usr/bin/env bash
set -euo pipefail

# Registers the `infinigpu://` URI scheme on Linux desktops (Wayland/Niri/X11)
# so clicking "Launch InfiniGPU Client" in the browser opens `infinigpu-client` directly.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CLIENT_BIN="$ROOT_DIR/target/release/infinigpu-client"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP_FILE="$APP_DIR/infinigpu-client.desktop"

if [[ ! -x "$CLIENT_BIN" ]]; then
  echo "ERROR: $CLIENT_BIN not found. Build it first: cd infinigpu && cargo build --release -p infinigpu-client" >&2
  exit 1
fi

mkdir -p "$APP_DIR"
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Name=InfiniGPU Client
Comment=Low-latency GPU-accelerated desktop viewer for Infinibay
Exec=$CLIENT_BIN --uri %u
Terminal=false
Type=Application
MimeType=x-scheme-handler/infinigpu;
Categories=Network;RemoteAccess;
EOF

if command -v xdg-mime >/dev/null 2>&1; then
  xdg-mime default infinigpu-client.desktop x-scheme-handler/infinigpu
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APP_DIR" 2>/dev/null || true
fi

echo "Registered infinigpu:// URI handler -> $CLIENT_BIN ($DESKTOP_FILE)"

if [[ ! -f /etc/udev/rules.d/99-infinigpu-usb.rules ]] && [[ -x "$SCRIPT_DIR/install-usb-udev-rules.sh" ]]; then
  echo ""
  echo "Note: To redirect USB devices (gamepads, USB headsets/mics, flash drives) without root,"
  echo "install the one-time udev rule (requires sudo):"
  echo "  $SCRIPT_DIR/install-usb-udev-rules.sh"
  if [[ -t 0 ]]; then
    read -r -p "Install USB redirection udev rule now? [Y/n] " reply
    reply="${reply:-Y}"
    if [[ "$reply" =~ ^[Yy]$ ]]; then
      "$SCRIPT_DIR/install-usb-udev-rules.sh"
    fi
  fi
fi
