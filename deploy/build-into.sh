#!/usr/bin/env bash
# Runs inside the infinigpu-builder container. Builds the device server from the
# mounted source (/src) and publishes it + the baked vfio-user QEMU into the shared
# /out volume that the backend mounts read-only at /opt/qemu-vfio-user.
#
# QEMU dynamically links glib/pixman/slirp/zlib, which the backend image
# (node:20-bookworm) does NOT ship. Rather than modify the backend image, we bundle
# that shared-lib closure (EXCLUDING glibc — the container's own must be used) into
# /out/lib and rpath-patch the binaries to $ORIGIN/../lib, so they are fully
# self-contained with no LD_LIBRARY_PATH leaking into other backend child processes.
set -euo pipefail

SRC=/src
OUT=/out
QEMU_PREFIX=/opt/qemu-vfio-user

mkdir -p "${OUT}/bin" "${OUT}/lib"

# Publish QEMU + its non-glibc shared-lib closure when the VERSION changes — not merely when the
# binary is absent.
#
# The old condition was `[ ! -x ${OUT}/bin/qemu-system-x86_64 ]`, which meant bumping QEMU_VER in
# Dockerfile.builder and rebuilding the image changed NOTHING at runtime: the file still existed, the
# branch was skipped forever, and every host silently kept running the old QEMU while the log claimed
# the normal device-only path. The escape hatch was a documented "delete the file by hand".
#
# The reason that skip existed is real — `Text file busy` (ETXTBSY): a running GPU VM has the QEMU
# binary executing and its libraries mmap'd, and neither can be overwritten in place. That is solved
# the same way the device binary 30 lines below already solves it: write a temp name, patch it, then
# `mv -f`. Rename hands the live process its old inode and the next spawn the new one.
QEMU_STAMP="${OUT}/bin/.qemu-version"
QEMU_HAVE="$( [ -f "${QEMU_STAMP}" ] && cat "${QEMU_STAMP}" || echo none )"
if [ ! -x "${OUT}/bin/qemu-system-x86_64" ] || [ "${QEMU_HAVE}" != "${QEMU_VER}" ]; then
  echo ">> publishing vfio-user QEMU ${QEMU_VER} → ${OUT} (have: ${QEMU_HAVE})"
  # Everything outside bin/ is data (share/, libexec/…): nothing there is executing or mmap'd by a
  # running VM, so it can be copied in place.
  ( cd "${QEMU_PREFIX}" && tar cf - --exclude=./bin . ) | ( cd "${OUT}" && tar xf - )
  echo ">> bundling non-glibc shared-lib closure → ${OUT}/lib"
  { ldd "${QEMU_PREFIX}/bin/qemu-system-x86_64" || true; } \
    | awk '/=> \//{print $3}' | sort -u | while read -r so; do
      case "${so}" in
        # glibc + the runtime loader: always resolve from the container, never bundle.
        */libc.so.*|*/libm.so.*|*/libpthread.so.*|*/libdl.so.*|*/librt.so.*|*/libresolv.so.*|*/ld-linux*) : ;;
        # Atomic per-library rename for the same reason as the binaries: a running VM has these
        # mmap'd, and `cp` over an mmap'd library is ETXTBSY (or worse, a torn library).
        *) base="$(basename "${so}")"
           install -m0644 -T "${so}" "${OUT}/lib/.${base}.new"
           mv -f "${OUT}/lib/.${base}.new" "${OUT}/lib/${base}"
           echo "   lib ${base}" ;;
      esac
    done
  for exe in "${QEMU_PREFIX}"/bin/*; do
    base="$(basename "${exe}")"
    install -m0755 -T "${exe}" "${OUT}/bin/.${base}.new"
    patchelf --set-rpath '$ORIGIN/../lib' "${OUT}/bin/.${base}.new"
    mv -f "${OUT}/bin/.${base}.new" "${OUT}/bin/${base}"
  done
  # Written LAST, so an interrupted publish re-runs next time instead of claiming success.
  printf '%s\n' "${QEMU_VER}" > "${QEMU_STAMP}"
else
  echo ">> vfio-user QEMU ${QEMU_VER} already published — skipping (device-only rebuild)"
fi

echo ">> building infinigpu-device (release, bookworm ABI)…"
cd "${SRC}"
export CARGO_TARGET_DIR=/target
cargo build --release -p infinigpu-device

# Publish the device via a temp file + atomic rename so a running device server (which has
# the old binary mmap'd) is never overwritten in place — rename gives the live process its
# old inode and the next spawn the new one. Bundle any NEW non-glibc dep the device grows.
echo ">> bundling device shared-lib closure → ${OUT}/lib"
ldd /target/release/infinigpu-device | awk '/=> \//{print $3}' | sort -u | while read -r so; do
  case "${so}" in
    */libc.so.*|*/libm.so.*|*/libpthread.so.*|*/libdl.so.*|*/librt.so.*|*/libresolv.so.*|*/ld-linux*) : ;;
    *) [ -e "${OUT}/lib/$(basename "${so}")" ] || cp -Lv "${so}" "${OUT}/lib/" ;;
  esac
done
install -m0755 /target/release/infinigpu-device "${OUT}/bin/.infinigpu-device.new"
patchelf --set-rpath '$ORIGIN/../lib' "${OUT}/bin/.infinigpu-device.new"
mv -f "${OUT}/bin/.infinigpu-device.new" "${OUT}/bin/infinigpu-device"

test -x "${OUT}/bin/qemu-system-x86_64" || { echo "!! QEMU missing in output"; exit 1; }
test -x "${OUT}/bin/infinigpu-device"   || { echo "!! device binary missing in output"; exit 1; }
# EXISTENCE IS NOT ENOUGH. Both binaries above were published even when their dependency copy or
# their rpath patch had failed (every one of those steps ended in `|| true`), so a build that could
# not resolve its own libraries still "succeeded" — and the failure surfaced later as a device server
# that would not start, with the build log claiming it was fine. `ldd` names an unresolved dependency
# now, where the fix is one line up rather than an hour away.
for b in "${OUT}/bin/qemu-system-x86_64" "${OUT}/bin/infinigpu-device"; do
  if ldd "${b}" 2>/dev/null | grep -q 'not found'; then
    echo "!! ${b} has unresolved shared libraries:"
    ldd "${b}" | grep 'not found'
    exit 1
  fi
done
echo ">> done: $("${OUT}/bin/qemu-system-x86_64" --version | head -1)"
echo ">> device binary published → ${OUT}/bin/infinigpu-device"

# Stage the Linux guest DRM driver for the backend to serve to GPU VMs during OS
# install (GET /gpu-driver/linux/source). The guest builds it in-guest via DKMS, so
# we ship SOURCE (kernel-version-independent), not a prebuilt .ko. Only runs when the
# shared infinibay_base volume is mounted (INFINIBAY_BASE_DIR layout).
GD_BASE="${INFINIBAY_BASE_DIR:-/opt/infinibay}/gpu-driver/linux"
VW_BASE="${INFINIBAY_BASE_DIR:-/opt/infinibay}/gpu-viewer/linux"
if [ -d "${INFINIBAY_BASE_DIR:-/opt/infinibay}" ]; then
  # THE HOST ARTIFACTS ARE REQUIRED, NOT OPTIONAL.
  #
  # Two of the things staged here are built on the HOST, not in this container, and this script only
  # publishes them: the Vulkan ICD (a compiled Mesa-tree artifact — see the roadmap's item 12 ruling
  # that provisioning belongs at the host build, not in Dockerfile.builder) and the native viewer
  # (links the desktop's own windowing/GL stack). `guest/icd/build.sh` + `stage-icd.sh` and
  # `cargo build --release -p infinigpu-viewer` produce them; `iby gpu build` runs both before
  # invoking this script, so on the supported path they are always present.
  #
  # Both used to be MISSING-IS-FINE: a note on stdout and the bundle shipped anyway. That published a
  # guest bundle with a kernel module and no Vulkan driver — i.e. a "GPU VM" with no GPU — and the
  # failure surfaced in-guest hours later with nothing pointing back here. Absence is now fatal
  # BEFORE anything is written, because an operator who has to be told twice has already deployed.
  need=()
  [ -f "${SRC}/target/icd/libvulkan_infinigpu.so" ] || need+=("target/icd/libvulkan_infinigpu.so")
  [ -f "${SRC}/target/icd/infinigpu_icd.json" ]     || need+=("target/icd/infinigpu_icd.json")
  [ -f "${SRC}/guest/icd/infinigpu_tri_test.c" ]    || need+=("guest/icd/infinigpu_tri_test.c")
  [ -f "${SRC}/guest/icd/infinigpu_suballoc_test.c" ] || need+=("guest/icd/infinigpu_suballoc_test.c")
  [ -f "${SRC}/guest/icd/infinigpu_tri_spv.h" ]     || need+=("guest/icd/infinigpu_tri_spv.h")
  [ -x "${SRC}/target/release/infinigpu-viewer" ]   || need+=("target/release/infinigpu-viewer")
  if [ "${#need[@]}" -ne 0 ]; then
    echo "!! host-built artifacts missing from the mounted source tree — refusing to publish a partial bundle:"
    for f in "${need[@]}"; do echo "   - ${f}"; done
    echo "!! produce them on the host, then re-run:"
    echo "     bash guest/icd/stage-icd.sh                     # ICD + manifest"
    echo "     cargo build --release -p infinigpu-viewer       # desktop viewer"
    echo "!! or run \`iby gpu build\`, which performs both steps for you."
    exit 1
  fi

  mkdir -p "${GD_BASE}" "${VW_BASE}"
  # Assemble the guest bundle: the DKMS kernel-module SOURCE (built in-guest on first
  # boot) PLUS the prebuilt Vulkan ICD (libvulkan_infinigpu.so + manifest) and the
  # validation app.
  STAGE="$(mktemp -d)"
  trap 'rm -rf "${STAGE}"' EXIT
  cp "${SRC}/guest/linux/infinigpu.c" "${SRC}/guest/linux/Makefile" \
     "${SRC}/guest/linux/dkms.conf" "${SRC}/guest/linux/install.sh" "${STAGE}/"
  # The render-node uAPI header infinigpu.c includes ("infinigpu_drm.h") lives in
  # guest/include; DKMS builds from a FLAT source dir, so ship the header alongside the
  # .c (the quote-include then resolves it locally). Without it the in-guest DKMS build
  # fails `fatal error: infinigpu_drm.h: No such file or directory` and the .ko never loads.
  cp "${SRC}/guest/include/infinigpu_drm.h" "${STAGE}/"
  cp "${SRC}/target/icd/libvulkan_infinigpu.so" "${SRC}/target/icd/infinigpu_icd.json" "${STAGE}/"
  cp "${SRC}/guest/icd/infinigpu_tri_test.c" "${SRC}/guest/icd/infinigpu_tri_spv.h" \
     "${SRC}/guest/icd/infinigpu_suballoc_test.c" "${STAGE}/"
  echo ">> including prebuilt Vulkan ICD (+ validation apps) in the guest bundle"

  # PUBLISH ATOMICALLY. ${GD_BASE} is a SERVE path: the backend streams it to a booting GPU VM at
  # GET /gpu-driver/linux/source. Writing the tarball in place means a guest that starts downloading
  # mid-build gets a truncated archive and fails `tar xzf` with no useful error. The temp file lives
  # in the destination directory so the rename is same-filesystem, hence atomic (a /tmp staging file
  # would make `mv` a copy, reintroducing the torn read).
  tar -czf "${GD_BASE}/.source.tar.gz.new" -C "${STAGE}" .
  mv -f "${GD_BASE}/.source.tar.gz.new" "${GD_BASE}/source.tar.gz"
  echo ">> staged Linux guest bundle → ${GD_BASE}/source.tar.gz"

  # The native viewer (desktop client) for the Settings download — same serve path, same rule.
  install -m0755 -T "${SRC}/target/release/infinigpu-viewer" "${VW_BASE}/.infinigpu-viewer.new"
  mv -f "${VW_BASE}/.infinigpu-viewer.new" "${VW_BASE}/infinigpu-viewer"
  echo ">> staged Linux viewer (host build) → ${VW_BASE}/infinigpu-viewer"
else
  echo ">> (infinibay_base not mounted; skipped staging the guest driver + viewer)"
fi
