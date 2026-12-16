#!/usr/bin/env bash
set -euo pipefail

# InfiniGPU Linux Guest Driver Installer
# Installs libinfinigpu_vk_icd.so, registers the Khronos Vulkan ICD manifest,
# configures /etc/environment, and optionally enables Mesa Zink (OpenGL over Vulkan)
# and DXVK guidance (DirectX 9/10/11 over Vulkan).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFINIGPU_HOST_VAL="${INFINIGPU_HOST:-127.0.0.1:9443}"
INFINIGPU_TICKET_VAL="${INFINIGPU_TICKET:-}"
INFINIGPU_VM_ID_VAL="${INFINIGPU_VM_ID:-$(hostname 2>/dev/null || echo infinigpu-linux-guest)}"
LIB_SOURCE=""
ENABLE_ZINK=0
INSTALL_DXVK=0
UNINSTALL=0

LIB_DEST="/usr/local/lib/libinfinigpu_vk_icd.so"
ICD_DIR="/etc/vulkan/icd.d"
ICD_DEST="${ICD_DIR}/infinigpu_icd.json"
ENV_FILE="/etc/environment"

usage() {
  cat <<EOF
Usage: sudo $0 [OPTIONS]

Options:
  --host <host:port>      InfiniGPU host RPC endpoint (default: ${INFINIGPU_HOST_VAL})
  --ticket <token>        Optional signed session ticket (sets INFINIGPU_TICKET)
  --vm-id <id>            Guest VM identifier (default: ${INFINIGPU_VM_ID_VAL})
  --lib <path>            Path to libinfinigpu_vk_icd.so (auto-detected if omitted)
  --enable-zink           Configure Mesa Zink (MESA_LOADER_DRIVER_OVERRIDE=zink)
                          for OpenGL acceleration on top of the InfiniGPU Vulkan ICD
  --install-dxvk          Install/configure DXVK packages for DirectX 9/10/11 over Vulkan
  --uninstall             Remove InfiniGPU ICD and environment entries
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      INFINIGPU_HOST_VAL="$2"
      shift 2
      ;;
    --ticket)
      INFINIGPU_TICKET_VAL="$2"
      shift 2
      ;;
    --vm-id)
      INFINIGPU_VM_ID_VAL="$2"
      shift 2
      ;;
    --lib)
      LIB_SOURCE="$2"
      shift 2
      ;;
    --enable-zink)
      ENABLE_ZINK=1
      shift
      ;;
    --install-dxvk)
      INSTALL_DXVK=1
      shift
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

require_root() {
  if [[ "${EUID}" -ne 0 ]]; then
    echo "Error: please run as root (e.g., sudo $0 ...)" >&2
    exit 1
  fi
}

set_env_var() {
  local key="$1"
  local val="$2"
  touch "${ENV_FILE}"
  if grep -qE "^${key}=" "${ENV_FILE}"; then
    sed -i "s|^${key}=.*|${key}=${val}|" "${ENV_FILE}"
  else
    printf '%s=%s\n' "${key}" "${val}" >> "${ENV_FILE}"
  fi
}

unset_env_var() {
  local key="$1"
  if [[ -f "${ENV_FILE}" ]]; then
    sed -i "/^${key}=/d" "${ENV_FILE}"
  fi
}

if [[ "${UNINSTALL}" -eq 1 ]]; then
  require_root
  echo "[InfiniGPU] Uninstalling Linux Vulkan ICD..."
  rm -f "${LIB_DEST}" "${ICD_DEST}"
  unset_env_var "INFINIGPU_HOST"
  unset_env_var "INFINIGPU_TICKET"
  unset_env_var "INFINIGPU_VM_ID"
  unset_env_var "MESA_LOADER_DRIVER_OVERRIDE"
  unset_env_var "GALLIUM_DRIVER"
  ldconfig || true
  echo "[InfiniGPU] Uninstall complete."
  exit 0
fi

require_root

if [[ -z "${LIB_SOURCE}" ]]; then
  for candidate in \
    "${SCRIPT_DIR}/libinfinigpu_vk_icd.so" \
    "${SCRIPT_DIR}/../../target/release/libinfinigpu_vk_icd.so" \
    "${SCRIPT_DIR}/../../target/x86_64-unknown-linux-gnu/release/libinfinigpu_vk_icd.so"; do
    if [[ -f "${candidate}" ]]; then
      LIB_SOURCE="${candidate}"
      break
    fi
  done
fi

if [[ -z "${LIB_SOURCE}" || ! -f "${LIB_SOURCE}" ]]; then
  echo "Error: libinfinigpu_vk_icd.so not found. Build it with:" >&2
  echo "  cargo build --release -p infinigpu-vk-icd" >&2
  echo "or pass --lib /path/to/libinfinigpu_vk_icd.so" >&2
  exit 1
fi

echo "[InfiniGPU] Installing ${LIB_SOURCE} -> ${LIB_DEST}"
install -d -m 0755 /usr/local/lib "${ICD_DIR}"
install -m 0755 "${LIB_SOURCE}" "${LIB_DEST}"

# Ensure /usr/local/lib is indexed by the dynamic linker
if [[ -d /etc/ld.so.conf.d ]]; then
  echo "/usr/local/lib" > /etc/ld.so.conf.d/infinigpu.conf
fi
ldconfig

echo "[InfiniGPU] Registering Khronos Vulkan ICD manifest -> ${ICD_DEST}"
install -m 0644 "${SCRIPT_DIR}/infinigpu_icd.json" "${ICD_DEST}"

echo "[InfiniGPU] Configuring ${ENV_FILE}"
set_env_var "INFINIGPU_HOST" "${INFINIGPU_HOST_VAL}"
set_env_var "INFINIGPU_VM_ID" "${INFINIGPU_VM_ID_VAL}"
if [[ -n "${INFINIGPU_TICKET_VAL}" ]]; then
  set_env_var "INFINIGPU_TICKET" "${INFINIGPU_TICKET_VAL}"
fi

# Install PCI hwdb branding override so GNOME Resources, Settings, and lspci show "Infinibay / InfiniGPU"
if [[ -f "${SCRIPT_DIR}/99-infinigpu.hwdb" ]]; then
  echo "[InfiniGPU] Installing udev hwdb branding override (Infinibay InfiniGPU)..."
  mkdir -p /etc/udev/hwdb.d
  install -m 0644 "${SCRIPT_DIR}/99-infinigpu.hwdb" /etc/udev/hwdb.d/99-infinigpu.hwdb
  systemd-hwdb update 2>/dev/null || udevadm hwdb --update 2>/dev/null || true
  udevadm trigger --subsystem-match=pci 2>/dev/null || true
fi

# Install infinigpu-smi live telemetry CLI
if [[ -f "${SCRIPT_DIR}/infinigpu-smi" ]]; then
  echo "[InfiniGPU] Installing infinigpu-smi CLI to /usr/local/bin/infinigpu-smi..."
  install -m 0755 "${SCRIPT_DIR}/infinigpu-smi" /usr/local/bin/infinigpu-smi
fi

# Optional DKMS kernel hwmon bridge + telemetry sync service
if [[ -d "${SCRIPT_DIR}/infinigpu-hwmon" && -f "${SCRIPT_DIR}/infinigpu-telemetryd" ]]; then
  install -m 0755 "${SCRIPT_DIR}/infinigpu-telemetryd" /usr/local/bin/infinigpu-telemetryd
  if command -v dkms >/dev/null 2>&1 && [[ -d "/lib/modules/$(uname -r)/build" ]]; then
    echo "[InfiniGPU] Installing infinigpu-hwmon DKMS kernel telemetry module..."
    rm -rf /usr/src/infinigpu-hwmon-0.1.0
    cp -r "${SCRIPT_DIR}/infinigpu-hwmon" /usr/src/infinigpu-hwmon-0.1.0
    dkms remove infinigpu-hwmon/0.1.0 --all >/dev/null 2>&1 || true
    dkms add -m infinigpu-hwmon -v 0.1.0 >/dev/null 2>&1 || true
    dkms build -m infinigpu-hwmon -v 0.1.0 && dkms install -m infinigpu-hwmon -v 0.1.0 || true
    modprobe infinigpu_hwmon 2>/dev/null || true
  fi
  if [[ -f "${SCRIPT_DIR}/infinigpu-telemetry.service" ]] && command -v systemctl >/dev/null 2>&1; then
    install -m 0644 "${SCRIPT_DIR}/infinigpu-telemetry.service" /etc/systemd/system/infinigpu-telemetry.service
    systemctl daemon-reload 2>/dev/null || true
    systemctl enable --now infinigpu-telemetry.service 2>/dev/null || true
  fi
fi

# Install spice-vdagent for bidirectional host <-> guest clipboard sync over QEMU vdagent
if ! command -v spice-vdagent >/dev/null 2>&1; then
  echo "[InfiniGPU] Installing spice-vdagent for bidirectional clipboard sync..."
  if command -v apt-get >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y spice-vdagent || true
  elif command -v dnf >/dev/null 2>&1; then
    dnf install -y spice-vdagent || true
  elif command -v pacman >/dev/null 2>&1; then
    pacman -S --noconfirm --needed spice-vdagent || true
  fi
fi
if command -v systemctl >/dev/null 2>&1; then
  systemctl enable --now spice-vdagentd.socket 2>/dev/null || systemctl enable --now spice-vdagent 2>/dev/null || true
fi

# Mesa Zink: OpenGL 4.6 over Vulkan via InfiniGPU ICD
if [[ "${ENABLE_ZINK}" -eq 1 ]]; then
  echo "[InfiniGPU] Enabling Mesa Zink (OpenGL over Vulkan)..."
  set_env_var "MESA_LOADER_DRIVER_OVERRIDE" "zink"
  set_env_var "GALLIUM_DRIVER" "zink"
  set_env_var "LIBGL_ALWAYS_SOFTWARE" "0"
fi

# DXVK: DirectX 9/10/11 over Vulkan (for Wine/Proton on Linux guests)
if [[ "${INSTALL_DXVK}" -eq 1 ]]; then
  echo "[InfiniGPU] Installing DXVK packages (if available via system package manager)..."
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y dxvk mesa-vulkan-drivers vulkan-tools || true
  elif command -v dnf >/dev/null 2>&1; then
    dnf install -y wine-dxvk mesa-vulkan-drivers vulkan-tools || true
  elif command -v pacman >/dev/null 2>&1; then
    pacman -S --noconfirm --needed vulkan-tools mesa || true
  else
    echo "[InfiniGPU] Package manager not recognized; install DXVK manually from https://github.com/doitsujin/dxvk/releases"
  fi
fi

cat <<EOF

[InfiniGPU] Linux Vulkan ICD installed successfully!
  ICD library : ${LIB_DEST}
  ICD manifest: ${ICD_DEST}
  Host RPC    : ${INFINIGPU_HOST_VAL}
  VM ID       : ${INFINIGPU_VM_ID_VAL}

Next steps:
  1. Log out and back in (or run: export INFINIGPU_HOST=${INFINIGPU_HOST_VAL})
  2. Verify Vulkan device enumeration:
       vulkaninfo --summary
  3. Enable OpenGL over Vulkan (Mesa Zink) for any app:
       MESA_LOADER_DRIVER_OVERRIDE=zink GALLIUM_DRIVER=zink glxinfo -B
     (or re-run this script with --enable-zink to enable globally)
  4. For DirectX 9/10/11 workloads on Linux (Wine/Proton), install DXVK
     (https://github.com/doitsujin/dxvk) into your Wine prefix so DirectX
     calls translate directly to the InfiniGPU Vulkan ICD.
EOF
