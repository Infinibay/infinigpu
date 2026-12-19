#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB_NAME="libinfinigpu_vk_icd.so"
MANIFEST_NAME="infinigpu_icd.json"
LIB_DIR="${DESTDIR:-}/usr/lib"
ICD_DIR="${DESTDIR:-}/usr/share/vulkan/icd.d"

if [[ "${1:-}" == "--uninstall" ]]; then
    if [[ "$(id -u)" -ne 0 && -z "${DESTDIR:-}" ]]; then
        echo "Error: uninstalling from system directories requires root privileges." >&2
        exit 1
    fi
    rm -f "${LIB_DIR}/${LIB_NAME}" "${ICD_DIR}/${MANIFEST_NAME}"
    echo "Removed ${LIB_NAME} and ${MANIFEST_NAME}."
    exit 0
fi

LIB_SRC="${1:-${SCRIPT_DIR}/${LIB_NAME}}"
MANIFEST_SRC="${SCRIPT_DIR}/${MANIFEST_NAME}"

if [[ ! -f "${LIB_SRC}" ]]; then
    echo "Error: ${LIB_NAME} not found at '${LIB_SRC}'." >&2
    echo "Usage: $0 [/path/to/${LIB_NAME}]" >&2
    echo "       $0 --uninstall" >&2
    exit 1
fi

if [[ ! -f "${MANIFEST_SRC}" ]]; then
    echo "Error: ${MANIFEST_NAME} not found at '${MANIFEST_SRC}'." >&2
    exit 1
fi

if [[ "$(id -u)" -ne 0 && -z "${DESTDIR:-}" ]]; then
    echo "Error: installing to /usr/lib and /usr/share/vulkan/icd.d requires root privileges." >&2
    exit 1
fi

install -d -m 0755 "${LIB_DIR}" "${ICD_DIR}"
install -m 0755 "${LIB_SRC}" "${LIB_DIR}/${LIB_NAME}"
install -m 0644 "${MANIFEST_SRC}" "${ICD_DIR}/${MANIFEST_NAME}"

echo "Installed ${LIB_DIR}/${LIB_NAME}"
echo "Installed ${ICD_DIR}/${MANIFEST_NAME}"
