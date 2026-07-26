#!/usr/bin/env bash
# Build the infinigpu Vulkan ICD (Phase 0) — docs/adr/GUEST-ICD-IMPLEMENTATION.md.
#
# Mesa's Vulkan runtime is static-only / never installed, so there is NO out-of-tree
# build. This injects our driver source (this dir) into a pinned Mesa checkout as
# src/infinigpu/vulkan/, registers -Dvulkan-drivers=infinigpu, and builds
# libvulkan_infinigpu.so + its ICD manifest. Our source lives HERE; Mesa is a build
# substrate cloned into ~/.cache/infinigpu/mesa.
#
#   env knobs:
#     MESA_SRC   pinned Mesa checkout (default ~/.cache/infinigpu/mesa, tag mesa-25.0.7)
#     PKG_CONFIG_PATH  must resolve libdrm (apt install libdrm-dev, or extract the deb)
#   after a successful build, smoke-test on the host (no infinigpu DRM node here):
#     VK_DRIVER_FILES=$MESA_SRC/build/src/infinigpu/vulkan/infinigpu_devenv_icd.*.json \
#     INFINIGPU_SMOKE_ANY_NODE=1 vulkaninfo | grep -E 'driverName|deviceName'
set -euo pipefail

ICD_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MESA_SRC="${MESA_SRC:-$HOME/.cache/infinigpu/mesa}"
MESA_TAG="mesa-25.0.7"
DST="$MESA_SRC/src/infinigpu"

# Wayland WSI (-Dplatforms=wayland, for the windowed dmabuf present path) needs wayland-client +
# wayland-scanner + wayland-protocols at build time. If no system dev packages are installed, a
# local prefix of EXTRACTED debs works (mirrors the libdrm note above). provision-wayland-deps.sh
# automates that whole apt-get download + dpkg-deb -x + .pc prefix-rewrite dance (no sudo), so a clean
# machine builds the Wayland-enabled ICD with no manual steps (roadmap item 12). Best-effort: if it
# can't run (no apt-get / no network / a sandbox) we fall through to the headless build + warning below.
# Opt out with INFINIGPU_NO_PROVISION=1 (e.g. a deliberately headless build).
if [ "${INFINIGPU_NO_PROVISION:-0}" != "1" ]; then
  bash "$ICD_SRC/provision-wayland-deps.sh" || echo "!! dep provisioning skipped/failed — see warning below if Wayland is missing" >&2
fi
# Auto-prepend the extracted prefix here if present so `stage-icd.sh` / `iby gpu build` need no manual env.
WL_DEPS="${INFINIGPU_WAYLAND_PREFIX:-$HOME/.cache/infinigpu/waylanddeps/root}"
if [ -d "$WL_DEPS/usr/lib/x86_64-linux-gnu/pkgconfig" ]; then
  export PKG_CONFIG_PATH="$WL_DEPS/usr/lib/x86_64-linux-gnu/pkgconfig:$WL_DEPS/usr/share/pkgconfig:${PKG_CONFIG_PATH:-}"
  export PATH="$WL_DEPS/usr/bin:$PATH"
  echo ">> using local wayland build deps at $WL_DEPS"
fi
# Same for the X11/xcb prefix (the x11 WSI platform — see the PLATFORMS note further down).
X11_DEPS="${INFINIGPU_X11_PREFIX:-$HOME/.cache/infinigpu/x11deps/root}"
if [ -d "$X11_DEPS/usr/lib/x86_64-linux-gnu/pkgconfig" ]; then
  export PKG_CONFIG_PATH="$X11_DEPS/usr/lib/x86_64-linux-gnu/pkgconfig:$X11_DEPS/usr/share/pkgconfig:${PKG_CONFIG_PATH:-}"
  echo ">> using local X11 build deps at $X11_DEPS"
fi
# Local extracted libdrm prefix (the "extract the deb" path from the header note).
DRM_DEPS="${INFINIGPU_LIBDRM_PREFIX:-$HOME/.cache/infinigpu/deps/drm-prefix}"
if [ -d "$DRM_DEPS/usr/lib/x86_64-linux-gnu/pkgconfig" ]; then
  export PKG_CONFIG_PATH="$DRM_DEPS/usr/lib/x86_64-linux-gnu/pkgconfig:${PKG_CONFIG_PATH:-}"
  echo ">> using local libdrm build deps at $DRM_DEPS"
fi

die() { echo "!! $*" >&2; exit 1; }
[ -d "$MESA_SRC/.git" ] || die "Mesa checkout not at $MESA_SRC — clone tag $MESA_TAG first (see README)"

echo ">> injecting driver source into $DST/vulkan"
mkdir -p "$DST/vulkan"
cp "$ICD_SRC"/infinigpu_*.c "$ICD_SRC"/infinigpu_*.h "$ICD_SRC/meson.build" "$DST/vulkan/"
cp "$ICD_SRC/meson.wrapper.build" "$DST/meson.build"
# The shared guest headers the ICD consumes: the wire ABI (infinigpu_abi.h — used by the forwarded
# encoder) and the render-node uAPI (infinigpu_drm.h — the SUBMIT_FORWARDED ioctl + dumb-buffer path).
# They live in guest/include; copy them alongside the driver so `#include "infinigpu_abi.h"` resolves.
cp "$ICD_SRC/../include/infinigpu_abi.h" "$ICD_SRC/../include/infinigpu_drm.h" "$DST/vulkan/"

# --- idempotent registration edits into the Mesa tree ---------------------------------
opts="$MESA_SRC/meson_options.txt"
top="$MESA_SRC/meson.build"
srcm="$MESA_SRC/src/meson.build"

if ! grep -q "'infinigpu'" "$opts"; then
  echo ">> meson_options.txt: add infinigpu to vulkan-drivers choices"
  # The vulkan-drivers choices line ending in `'gfxstream',` is unique to that
  # option (gallium-drivers has no gfxstream); the top meson.build list ends in
  # `'gfxstream']` (no comma), so this anchor is unambiguous.
  sed -i "s/'nouveau', 'asahi', 'gfxstream',\$/'nouveau', 'asahi', 'gfxstream', 'infinigpu',/" "$opts"
  grep -q "'infinigpu'" "$opts" || die "meson_options.txt vulkan-drivers edit failed"
fi

if ! grep -q "with_infinigpu_vk" "$top"; then
  echo ">> meson.build: add infinigpu to _vulkan_drivers 'all' + with_infinigpu_vk"
  sed -i "s/'nouveau', 'asahi', 'gfxstream'\]/'nouveau', 'asahi', 'gfxstream', 'infinigpu']/" "$top"
  sed -i "s/^with_virtio_vk = _vulkan_drivers.contains('virtio')/&\nwith_infinigpu_vk = _vulkan_drivers.contains('infinigpu')/" "$top"
fi

if ! grep -q "subdir('infinigpu')" "$srcm"; then
  echo ">> src/meson.build: subdir('infinigpu') gate"
  # append the gate after the virtio subdir block
  printf "\nif with_infinigpu_vk\n  subdir('infinigpu')\nendif\n" >> "$srcm"
fi

# --- configure + build ----------------------------------------------------------------
# Wayland WSI (vkCreateWaylandSurfaceKHR — the windowed-present gate) needs wayland-client at build
# time. Enable -Dplatforms=wayland only when it resolves (system pkg or the extracted-deb prefix
# above); otherwise fall back to a headless/display-only build with a loud warning so a fresh
# checkout without the deps still builds (it just can't do windowed GPU present).
PLATFORMS=""
if pkg-config --exists wayland-client 2>/dev/null; then
  PLATFORMS="wayland"
else
  echo "!! WARNING: wayland-client not found — building WITHOUT the Wayland WSI platform." >&2
  echo "!!          Windowed GPU present will fall back to swrast/wl_shm. Install libwayland-dev" >&2
  echo "!!          + wayland-protocols (or extract the debs, see the header note) to enable it." >&2
fi
# X11 WSI. Not a nice-to-have: zink's kopper winsys calls VKSCR(CreateXcbSurfaceKHR) unconditionally
# for any X11 drawable (zink_kopper.c:103), so an ICD built without this platform leaves that
# dispatch slot NULL and EVERY GLX client jumps to address 0 — glxinfo segfaults and Firefox
# reports "your browser does not support WebGL" because it never gets a context. Under a GNOME
# session that is every X11 app, since they all arrive through Xwayland.
if pkg-config --exists xcb x11-xcb xcb-dri3 xcb-present xcb-sync xcb-shm xshmfence xcb-xfixes xcb-randr 2>/dev/null; then
  PLATFORMS="${PLATFORMS:+$PLATFORMS,}x11"
else
  echo "!! WARNING: X11/xcb dev packages not found — building WITHOUT the x11 WSI platform." >&2
  echo "!!          GLX clients (Firefox, anything on Xwayland) will CRASH on a NULL" >&2
  echo "!!          vkCreateXcbSurfaceKHR. Run provision-wayland-deps.sh, or install" >&2
  echo "!!          libxcb1-dev libx11-dev libxcb-{dri3,present,sync,shm0,xfixes0,randr0}-dev" >&2
  echo "!!          libxshmfence-dev." >&2
fi
BUILD="$MESA_SRC/build-infinigpu"
# The platform set is derived above from what pkg-config can see, so it CHANGES the moment deps are
# installed or provisioned — and an ICD configured without x11 has a NULL vkCreateXcbSurfaceKHR,
# which crashes every GLX client. Reusing the old build dir then hands back the same broken driver
# with no diagnostic, which is exactly how this went unnoticed. `meson configure` cannot rescue it
# either: meson snapshots the environment at SETUP time, so a PKG_CONFIG_PATH that only now points at
# the X11 prefix is invisible to a reconfigure. A changed platform set means a clean setup.
PLATSTAMP="$BUILD/.infinigpu-platforms"
if [ -d "$BUILD" ] && [ "$(cat "$PLATSTAMP" 2>/dev/null)" != "$PLATFORMS" ]; then
  echo ">> platforms changed ([$(cat "$PLATSTAMP" 2>/dev/null)] -> [${PLATFORMS:-none}]) — reconfiguring from scratch"
  rm -rf "$BUILD"
fi
if [ ! -d "$BUILD" ]; then
  echo ">> meson setup (minimal, vulkan-only; platforms=[${PLATFORMS:-none}])"
  meson setup "$BUILD" "$MESA_SRC" \
    -Dvulkan-drivers=infinigpu \
    -Dgallium-drivers= \
    -Dplatforms="$PLATFORMS" \
    -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false \
    -Dxlib-lease=disabled \
    -Dllvm=disabled \
    -Dvulkan-layers= \
    -Dvideo-codecs= \
    -Dbuildtype=debugoptimized
else
  echo ">> reusing $BUILD (platforms=[${PLATFORMS:-none}])"
fi
printf '%s' "$PLATFORMS" > "$PLATSTAMP"

echo ">> ninja (driver .so + ICD manifests)"
ninja -C "$BUILD" \
  src/infinigpu/vulkan/libvulkan_infinigpu.so \
  "src/infinigpu/vulkan/infinigpu_devenv_icd.$(uname -m).json" \
  "src/infinigpu/vulkan/infinigpu_icd.$(uname -m).json"

echo
echo ">> built:"
ls -la "$BUILD"/src/infinigpu/vulkan/libvulkan_infinigpu.so "$BUILD"/src/infinigpu/vulkan/infinigpu_*icd*.json 2>/dev/null || true
echo
echo ">> host smoke (renderD128 is NOT infinigpu here → needs INFINIGPU_SMOKE_ANY_NODE=1):"
echo "   VK_DRIVER_FILES=$BUILD/src/infinigpu/vulkan/infinigpu_devenv_icd.$(uname -m).json \\"
echo "   INFINIGPU_SMOKE_ANY_NODE=1 vulkaninfo | grep -E 'driverName|deviceName|driverID'"
