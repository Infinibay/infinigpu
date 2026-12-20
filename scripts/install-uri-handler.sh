#!/usr/bin/env bash
set -euo pipefail

# Registers the `infinibay://` (and legacy `infinigpu://`) URI schemes and `.infinibay`
# connection files on Linux desktops (Wayland/Niri/X11), plus installs the standalone
# desktop launcher entry so opening "Infinibay Client" launches the Login & VM Picker.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CLIENT_BIN="${CLIENT_BIN:-$ROOT_DIR/target/release/infinigpu-client}"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
MIME_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/mime"
DESKTOP_FILE="$APP_DIR/infinibay-client.desktop"

if [[ ! -x "$CLIENT_BIN" ]]; then
  echo "ERROR: $CLIENT_BIN not found. Build it first: cd infinigpu && cargo build --release -p infinigpu-client" >&2
  exit 1
fi

mkdir -p "$APP_DIR" "$MIME_DIR/packages"
cat > "$MIME_DIR/packages/infinibay-connection.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
  <mime-type type="application/x-infinibay-connection">
    <comment>Infinibay Connection File</comment>
    <glob pattern="*.infinibay"/>
  </mime-type>
</mime-info>
EOF

# Only quote CLIENT_BIN if it contains whitespace: xdg-open 1.2.1's `first_word()`
# leaves literal quotes attached and fails `command -v`, falling back to the browser.
if [[ "$CLIENT_BIN" == *[[:space:]]* ]]; then
  EXEC_BIN="\"$CLIENT_BIN\""
else
  EXEC_BIN="$CLIENT_BIN"
fi

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Name=Infinibay Client
Comment=Infinibay Client (powered by InfiniGPU) — low-latency GPU-accelerated desktop viewer
Exec=$EXEC_BIN -- %u
Terminal=false
Type=Application
MimeType=x-scheme-handler/infinibay;x-scheme-handler/infinigpu;application/x-infinibay-connection;
Categories=Network;RemoteAccess;
StartupWMClass=infinibay-client
EOF

if command -v xdg-mime >/dev/null 2>&1; then
  xdg-mime default infinibay-client.desktop x-scheme-handler/infinibay
  xdg-mime default infinibay-client.desktop x-scheme-handler/infinigpu
  xdg-mime default infinibay-client.desktop application/x-infinibay-connection
fi
if command -v update-mime-database >/dev/null 2>&1; then
  update-mime-database "$MIME_DIR" 2>/dev/null || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APP_DIR" 2>/dev/null || true
fi

echo "Registered infinibay://, infinigpu://, and .infinibay handler -> $CLIENT_BIN ($DESKTOP_FILE)"

if [[ ! -f /etc/udev/rules.d/70-infinigpu-usb.rules ]] && [[ -x "$SCRIPT_DIR/install-usb-udev-rules.sh" ]]; then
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
