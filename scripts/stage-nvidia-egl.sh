#!/usr/bin/env bash
# Stages the host's NVIDIA EGL + GBM userspace libraries into
# infinigpu/runtime/nvidia-egl so Dockerized QEMU (virtio-vga-gl + egl-headless)
# renders on the real hardware NVIDIA GPU instead of falling back to LLVMPIPE.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="$ROOT_DIR/infinigpu/runtime/nvidia-egl"
mkdir -p "$OUT_DIR/gbm"

# Locate host library directory (Arch/CachyOS vs Debian/Ubuntu/Fedora)
LIB_DIRS=("/usr/lib" "/usr/lib/x86_64-linux-gnu" "/usr/lib64")

copy_lib() {
  local pattern="$1"
  local dest="$2"
  for dir in "${LIB_DIRS[@]}"; do
    for match in "$dir"/$pattern; do
      if [ -e "$match" ]; then
        cp -fL "$match" "$dest/$(basename "$match")"
      fi
    done
  done
}

copy_lib "libEGL_nvidia.so.0" "$OUT_DIR"
copy_lib "libGLESv2_nvidia.so.2" "$OUT_DIR"
copy_lib "libGLX_nvidia.so.0" "$OUT_DIR"
copy_lib "libnvidia-egl-gbm.so.1" "$OUT_DIR"
copy_lib "libnvidia-allocator.so.1" "$OUT_DIR"
copy_lib "libnvidia-eglcore.so.*" "$OUT_DIR"
copy_lib "libnvidia-glsi.so.*" "$OUT_DIR"
copy_lib "libnvidia-gpucomp.so.*" "$OUT_DIR"
copy_lib "libnvidia-glcore.so.*" "$OUT_DIR"
copy_lib "libnvidia-glvkspirv.so.*" "$OUT_DIR"
copy_lib "libnvidia-tls.so.*" "$OUT_DIR"

for dir in "${LIB_DIRS[@]}"; do
  if [ -e "$dir/gbm/nvidia-drm_gbm.so" ]; then
    cp -fL "$dir/gbm/nvidia-drm_gbm.so" "$OUT_DIR/gbm/nvidia-drm_gbm.so"
    break
  fi
done

echo "Staged NVIDIA EGL/GBM libraries in $OUT_DIR:"
ls -lh "$OUT_DIR" "$OUT_DIR/gbm"
