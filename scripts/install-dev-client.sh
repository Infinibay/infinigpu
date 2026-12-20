#!/usr/bin/env bash
set -euo pipefail

# Builds and installs Infinibay Client (`infinigpu-client`) for local Linux development:
# - Compiles release (default) or debug binary
# - Links it into ~/.local/bin/infinigpu-client and ~/.local/bin/infinibay-client (or copies with --copy)
# - Registers infinibay://, infinigpu://, .infinibay MIME type, and desktop entry
# - Optionally installs USB redirection udev rules (--with-udev, prompts sudo)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
LINK_PATH="${BIN_DIR}/infinigpu-client"
ALIAS_PATH="${BIN_DIR}/infinibay-client"

PROFILE="release"
SKIP_BUILD=false
COPY_BIN=false
WITH_UDEV=false

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --debug        Build/install debug profile instead of release
  --skip-build   Skip cargo build and install the existing binary
  --copy         Copy binary into ~/.local/bin instead of symlinking
  --with-udev    Install /etc/udev/rules.d/70-infinigpu-usb.rules (requires sudo)
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --debug) PROFILE="debug" ;;
    --skip-build) SKIP_BUILD=true ;;
    --copy) COPY_BIN=true ;;
    --with-udev) WITH_UDEV=true ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ "$SKIP_BUILD" == "false" ]]; then
  echo "==> Building infinigpu-client (${PROFILE})..."
  if [[ "$PROFILE" == "release" ]]; then
    cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" -p infinigpu-client
  else
    cargo build --manifest-path "${ROOT_DIR}/Cargo.toml" -p infinigpu-client
  fi
fi

CLIENT_BIN="${ROOT_DIR}/target/${PROFILE}/infinigpu-client"
if [[ ! -x "$CLIENT_BIN" ]]; then
  echo "ERROR: Binary not found at ${CLIENT_BIN}. Run without --skip-build first." >&2
  exit 1
fi

mkdir -p "$BIN_DIR"
if [[ "$COPY_BIN" == "true" ]]; then
  install -m 0755 "$CLIENT_BIN" "$LINK_PATH"
  ln -sfn infinigpu-client "$ALIAS_PATH"
  echo "==> Copied binary to ${LINK_PATH} and symlinked ${ALIAS_PATH}"
else
  ln -sfn "$CLIENT_BIN" "$LINK_PATH"
  ln -sfn infinigpu-client "$ALIAS_PATH"
  echo "==> Symlinked ${LINK_PATH} -> ${CLIENT_BIN} (and ${ALIAS_PATH})"
fi

echo "==> Registering desktop entry, URI schemes, and .infinibay MIME handler..."
CLIENT_BIN="$CLIENT_BIN" "${SCRIPT_DIR}/install-uri-handler.sh" < /dev/null

if [[ "$WITH_UDEV" == "true" ]]; then
  "${SCRIPT_DIR}/install-usb-udev-rules.sh"
elif [[ ! -f /etc/udev/rules.d/70-infinigpu-usb.rules ]]; then
  echo "Note: USB redirection udev rule not installed. Run with --with-udev (or ./infinigpu/scripts/install-usb-udev-rules.sh) once if needed."
fi

if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
  echo "Note: ${BIN_DIR} is not in your PATH. Add: export PATH=\"\$HOME/.local/bin:\$PATH\""
fi

echo ""
echo "Ready! You can now:"
echo "  - Launch standalone (login + VM picker): infinibay-client  (or infinigpu-client)"
echo "  - Local loopback without TLS cert:       infinibay-client --insecure-allow-plaintext <uri>"
echo "  - Open from your app launcher:           Infinibay Client"
