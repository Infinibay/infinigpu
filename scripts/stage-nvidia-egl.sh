#!/usr/bin/env bash
# Stages the host's NVIDIA EGL + GBM userspace libraries into
# infinigpu/runtime/nvidia-egl so Dockerized QEMU (virtio-vga-gl + egl-headless)
# renders on the real hardware NVIDIA GPU instead of falling back to LLVMPIPE.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${INFINIGPU_NVIDIA_STAGE_DIR:-$ROOT_DIR/infinigpu/runtime/nvidia-egl}"
mkdir -p "$OUT_DIR/gbm"

# Clean stale versioned .so* files from previous driver releases before staging.
rm -f "$OUT_DIR"/*.so "$OUT_DIR"/*.so.* "$OUT_DIR/gbm"/*.so "$OUT_DIR/gbm"/*.so.*

# Locate host library directory (Arch/CachyOS vs Debian/Ubuntu/Fedora)
LIB_DIRS=("/usr/lib" "/usr/lib/x86_64-linux-gnu" "/usr/lib64")

copy_lib() {
  local pattern="$1"
  local dest="$2"
  for dir in "${LIB_DIRS[@]}"; do
    for match in "$dir"/$pattern; do
      if [ -e "$match" ]; then
        cp --remove-destination -L "$match" "$dest/$(basename "$match")"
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
# CUDA / NVENC / NVML userspace libraries for containerized infinigpu-host
copy_lib "libcuda.so.1" "$OUT_DIR"
copy_lib "libnvcuvid.so.1" "$OUT_DIR"
copy_lib "libnvidia-encode.so.1" "$OUT_DIR"
copy_lib "libnvidia-ml.so.1" "$OUT_DIR"
copy_lib "libnvidia-ptxjitcompiler.so.1" "$OUT_DIR"
# Vulkan Ray Tracing (VK_KHR_acceleration_structure / VK_KHR_ray_tracing_pipeline) & OptiX
copy_lib "libnvidia-rtcore.so.*" "$OUT_DIR"
copy_lib "libnvoptix.so.1" "$OUT_DIR"

mkdir -p "$OUT_DIR/bin"
if command -v nvidia-smi >/dev/null 2>&1; then
  cp --remove-destination -L "$(command -v nvidia-smi)" "$OUT_DIR/bin/nvidia-smi"
fi

for dir in "${LIB_DIRS[@]}"; do
  if [ -e "$dir/gbm/nvidia-drm_gbm.so" ]; then
    cp --remove-destination -L "$dir/gbm/nvidia-drm_gbm.so" "$OUT_DIR/gbm/nvidia-drm_gbm.so"
    break
  fi
done

# Record host NVIDIA kernel driver version for drift detection across upgrades.
NVIDIA_VERSION_FILE="${INFINIGPU_NVIDIA_VERSION_FILE:-/sys/module/nvidia/version}"
if [ -r "$NVIDIA_VERSION_FILE" ]; then
  tr -d '[:space:]' < "$NVIDIA_VERSION_FILE" > "$OUT_DIR/.driver_version"
  printf '\n' >> "$OUT_DIR/.driver_version"
elif command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d '[:space:]' > "$OUT_DIR/.driver_version"
  printf '\n' >> "$OUT_DIR/.driver_version"
fi

# Emit container-side Vulkan ICD, GLVND EGL vendor, and GBM external platform JSONs
# pointing directly at /usr/local/lib/nvidia-egl/... so containers never rely on
# distro-specific host library paths.
VK_API_VERSION="1.3.280"
HOST_VK_ICD="${INFINIGPU_HOST_VK_ICD:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
if [ -r "$HOST_VK_ICD" ]; then
  PARSED_API="$(sed -nE 's/.*"api_version"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/p' "$HOST_VK_ICD" | head -n1)"
  if [ -n "$PARSED_API" ]; then
    VK_API_VERSION="$PARSED_API"
  fi
fi

cat > "$OUT_DIR/nvidia_icd.json" <<EOF
{
    "file_format_version": "1.0.1",
    "ICD": {
        "library_path": "/usr/local/lib/nvidia-egl/libGLX_nvidia.so.0",
        "api_version": "${VK_API_VERSION}"
    }
}
EOF

cat > "$OUT_DIR/10_nvidia.json" <<'EOF'
{
    "file_format_version": "1.0.0",
    "ICD": {
        "library_path": "/usr/local/lib/nvidia-egl/libEGL_nvidia.so.0"
    }
}
EOF

cat > "$OUT_DIR/15_nvidia_gbm.json" <<'EOF'
{
    "file_format_version": "1.0.0",
    "ICD": {
        "library_path": "/usr/local/lib/nvidia-egl/libnvidia-egl-gbm.so.1"
    }
}
EOF

echo "Staged NVIDIA EGL/GBM libraries in $OUT_DIR:"
ls -lh "$OUT_DIR" "$OUT_DIR/gbm"
