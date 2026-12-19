#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB_NAME="libinfinigpu_cuda.so"
INSTALL_DIR="${DESTDIR:-}/usr/local/lib/infinigpu"
LD_CONF_DIR="${DESTDIR:-}/etc/ld.so.conf.d"
LD_CONF_FILE="${LD_CONF_DIR}/infinigpu-cuda.conf"

if [[ "${1:-}" == "--uninstall" ]]; then
    if [[ "$(id -u)" -ne 0 && -z "${DESTDIR:-}" ]]; then
        echo "Error: uninstalling from system directories requires root privileges." >&2
        exit 1
    fi
    rm -f \
        "${INSTALL_DIR}/libcuda.so" \
        "${INSTALL_DIR}/libcuda.so.1" \
        "${INSTALL_DIR}/${LIB_NAME}" \
        "${LD_CONF_FILE}"
    rmdir "${INSTALL_DIR}" 2>/dev/null || true
    if [[ -z "${DESTDIR:-}" ]] && command -v ldconfig >/dev/null 2>&1; then
        ldconfig
    fi
    echo "Removed ${LIB_NAME} and libcuda.so symlinks from ${INSTALL_DIR}."
    exit 0
fi

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: $0 [/path/to/${LIB_NAME}]"
    echo "       $0 --uninstall"
    echo ""
    echo "Installs ${LIB_NAME} into /usr/local/lib/infinigpu/ with libcuda.so.1"
    echo "and libcuda.so symlinks. Set DESTDIR for staged installs."
    exit 0
fi

LIB_SRC="${1:-${SCRIPT_DIR}/${LIB_NAME}}"

if [[ ! -f "${LIB_SRC}" ]]; then
    echo "Error: ${LIB_NAME} not found at '${LIB_SRC}'." >&2
    echo "Usage: $0 [/path/to/${LIB_NAME}]" >&2
    echo "       $0 --uninstall" >&2
    exit 1
fi

if [[ "$(id -u)" -ne 0 && -z "${DESTDIR:-}" ]]; then
    echo "Error: installing to /usr/local/lib/infinigpu requires root privileges." >&2
    exit 1
fi

install -d -m 0755 "${INSTALL_DIR}"
install -m 0755 "${LIB_SRC}" "${INSTALL_DIR}/${LIB_NAME}"
ln -sfn "${LIB_NAME}" "${INSTALL_DIR}/libcuda.so.1"
ln -sfn "libcuda.so.1" "${INSTALL_DIR}/libcuda.so"

install -d -m 0755 "${LD_CONF_DIR}"
printf '%s\n' '/usr/local/lib/infinigpu' > "${LD_CONF_FILE}"
chmod 0644 "${LD_CONF_FILE}"

if [[ -z "${DESTDIR:-}" ]] && command -v ldconfig >/dev/null 2>&1; then
    ldconfig
fi

echo "Installed ${INSTALL_DIR}/${LIB_NAME}"
echo "Symlinked ${INSTALL_DIR}/libcuda.so.1 -> ${LIB_NAME}"
echo "Symlinked ${INSTALL_DIR}/libcuda.so -> libcuda.so.1"
