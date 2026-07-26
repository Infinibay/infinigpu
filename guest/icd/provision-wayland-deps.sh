#!/usr/bin/env bash
# Copyright 2026 Infinibay
# SPDX-License-Identifier: MIT
#
# Provision the Wayland (+ libdrm) BUILD dependencies for the infinigpu ICD into local extracted-deb
# prefixes, WITHOUT root and WITHOUT installing anything system-wide. This closes roadmap item 12: the
# Wayland WSI platform (the windowed GPU-present path — vkCreateWaylandSurfaceKHR) needs wayland-client
# + wayland-scanner + wayland-protocols at build time, and build.sh silently drops the platform (falls
# back to swrast/wl_shm present) when they're absent. A clean machine used to need the manual
# `apt-get download` + `dpkg-deb -x` + `.pc` prefix-rewrite dance from build.sh's header; this automates
# exactly that so `guest/icd/build.sh` (hence `stage-icd.sh` / `iby gpu build`) just works.
#
# Idempotent: does nothing when the system -dev packages already resolve, or when the local prefixes
# are already populated. Best-effort by design — build.sh calls it with `|| true` and still builds a
# headless ICD (with a loud warning) if provisioning can't run (no apt-get, no network, a sandbox).
#
#   env knobs (shared with build.sh):
#     INFINIGPU_WAYLAND_PREFIX   wayland prefix   (default ~/.cache/infinigpu/waylanddeps/root)
#     INFINIGPU_LIBDRM_PREFIX    libdrm  prefix   (default ~/.cache/infinigpu/deps/drm-prefix)
#     INFINIGPU_X11_PREFIX       X11/xcb prefix   (default ~/.cache/infinigpu/x11deps/root)
set -euo pipefail

ARCH_TRIPLET="${INFINIGPU_ARCH_TRIPLET:-x86_64-linux-gnu}"
WL_PREFIX="${INFINIGPU_WAYLAND_PREFIX:-$HOME/.cache/infinigpu/waylanddeps/root}"
DRM_PREFIX="${INFINIGPU_LIBDRM_PREFIX:-$HOME/.cache/infinigpu/deps/drm-prefix}"
X11_PREFIX="${INFINIGPU_X11_PREFIX:-$HOME/.cache/infinigpu/x11deps/root}"

have() { command -v "$1" >/dev/null 2>&1; }

# A single scratch dir for all downloads, cleaned on exit (one trap — no clobbering).
TMP=""
cleanup() { [ -n "$TMP" ] && rm -rf "$TMP"; return 0; }
trap cleanup EXIT

# Download the named debs into $TMP, extract each into $1 (the prefix root), then rewrite every
# extracted `*.pc` file's `prefix=/usr` to the prefix so pkg-config resolves cflags/libs/vars against
# the extracted tree instead of the (absent) system one. All un-privileged: apt-get download +
# dpkg-deb -x + sed never touch system paths.
extract_into() {
  local prefix="$1"; shift
  [ -z "$TMP" ] && TMP="$(mktemp -d)"
  local dl="$TMP/$(basename "$prefix")"
  mkdir -p "$dl" "$prefix"
  ( cd "$dl" && apt-get download "$@" )
  local deb
  for deb in "$dl"/*.deb; do dpkg-deb -x "$deb" "$prefix"; done
  # `prefix=/usr` (Debian .pc convention) → the extracted-tree prefix. `${prefix}`-relative libdir /
  # includedir / datadir lines then cascade automatically. Match the whole line to avoid partial hits.
  find "$prefix" -name '*.pc' -exec sed -i "s|^prefix=/usr$|prefix=${prefix}/usr|" {} +
}

# --- Wayland ---------------------------------------------------------------------------
if pkg-config --exists wayland-client wayland-scanner wayland-protocols 2>/dev/null; then
  echo ">> system Wayland dev packages present — no provisioning needed"
elif [ -f "$WL_PREFIX/usr/lib/$ARCH_TRIPLET/pkgconfig/wayland-client.pc" ] \
  && [ -f "$WL_PREFIX/usr/share/pkgconfig/wayland-scanner.pc" ]; then
  echo ">> local Wayland prefix already populated at $WL_PREFIX"
else
  echo ">> provisioning Wayland build deps into $WL_PREFIX (extracted debs, no sudo)"
  have apt-get  || { echo "!! apt-get not available — install libwayland-dev + wayland-protocols, or extract them manually (see build.sh header)" >&2; exit 1; }
  have dpkg-deb || { echo "!! dpkg-deb not available" >&2; exit 1; }
  # -dev: headers + the -lwayland-* link symlinks + the .pc files. -bin: wayland-scanner (a build tool).
  # the runtime .so.N packages back the -dev link symlinks. wayland-protocols: the XML the wsi_wl
  # backend scans. libffi-dev: wayland-client.pc's Requires.private.
  extract_into "$WL_PREFIX" \
    libwayland-dev libwayland-bin libwayland-client0 libwayland-server0 \
    libwayland-egl1 libwayland-cursor0 wayland-protocols libffi-dev
  echo ">> Wayland deps provisioned into $WL_PREFIX"
fi

# --- X11 / xcb -------------------------------------------------------------------------
# The x11 WSI platform, and it is NOT optional the way Wayland's windowed-present path is: zink's
# kopper winsys calls VKSCR(CreateXcbSurfaceKHR) unconditionally for any X11 drawable
# (zink_kopper.c:103). Built without this platform, Mesa's common WSI never defines that entrypoint,
# the dispatch slot stays NULL, and EVERY GLX client on the guest jumps to address 0 — glxinfo
# segfaults, and Firefox reports "your browser does not support WebGL" because it cannot get a
# context at all. On a GNOME session that is every X11 app, since they all go through Xwayland.
#
# Package list mirrors what src/vulkan/wsi/meson.build requires for `with_platform_x11`, plus the
# transitive headers apt-get download will not pull on its own — apt-get download takes the packages
# you name and nothing else. Two are easy to miss: x11-xcb.pc lives in its OWN package
# (libx11-xcb-dev), not in libx11-dev, and xcb-render is a Requires of xcb-present/xfixes/randr.
if pkg-config --exists xcb x11-xcb xcb-dri3 xcb-present xcb-sync xcb-shm xshmfence xcb-xfixes xcb-randr 2>/dev/null; then
  echo ">> system X11/xcb dev packages present — no provisioning needed"
elif [ -f "$X11_PREFIX/usr/lib/$ARCH_TRIPLET/pkgconfig/xcb-dri3.pc" ] \
  && [ -f "$X11_PREFIX/usr/lib/$ARCH_TRIPLET/pkgconfig/x11-xcb.pc" ]; then
  echo ">> local X11 prefix already populated at $X11_PREFIX"
else
  echo ">> provisioning X11/xcb build deps into $X11_PREFIX (extracted debs, no sudo)"
  have apt-get  || { echo "!! apt-get not available — install libxcb1-dev libx11-dev libxcb-dri3-dev libxcb-present-dev libxcb-sync-dev libxcb-shm0-dev libxshmfence-dev libxcb-xfixes0-dev libxcb-randr0-dev" >&2; exit 1; }
  have dpkg-deb || { echo "!! dpkg-deb not available" >&2; exit 1; }
  extract_into "$X11_PREFIX" \
    libxcb1-dev libxcb1 libxau-dev libxau6 libxdmcp-dev libxdmcp6 \
    libx11-dev libx11-6 libx11-xcb-dev libx11-xcb1 x11proto-dev xtrans-dev \
    libxcb-dri3-dev libxcb-dri3-0 libxcb-present-dev libxcb-present0 \
    libxcb-sync-dev libxcb-sync1 libxcb-shm0-dev libxcb-shm0 \
    libxcb-xfixes0-dev libxcb-xfixes0 libxcb-randr0-dev libxcb-randr0 \
    libxcb-render0-dev libxcb-render0 libxcb-shape0-dev libxcb-shape0 \
    libxshmfence-dev libxshmfence1
  echo ">> X11 deps provisioned into $X11_PREFIX"
fi

# --- libdrm ----------------------------------------------------------------------------
if pkg-config --exists libdrm 2>/dev/null; then
  echo ">> system libdrm present — no provisioning needed"
elif [ -f "$DRM_PREFIX/usr/lib/$ARCH_TRIPLET/pkgconfig/libdrm.pc" ]; then
  echo ">> local libdrm prefix already populated at $DRM_PREFIX"
else
  echo ">> provisioning libdrm build deps into $DRM_PREFIX"
  have apt-get  || { echo "!! apt-get not available — install libdrm-dev, or extract it manually" >&2; exit 1; }
  have dpkg-deb || { echo "!! dpkg-deb not available" >&2; exit 1; }
  extract_into "$DRM_PREFIX" libdrm-dev libdrm2
  echo ">> libdrm deps provisioned into $DRM_PREFIX"
fi

echo ">> dependency provisioning complete"
