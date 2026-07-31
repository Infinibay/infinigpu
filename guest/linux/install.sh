#!/usr/bin/env bash
# infinigpu guest DRM driver installer — Fedora/RHEL + Ubuntu/Debian.
#
# Bundled with the driver source (infinigpu.c, Makefile, dkms.conf) into the tarball
# the backend serves at GET /gpu-driver/linux/source. The OS auto-install
# (kickstart %post / cloud-init late-commands) fetches the tarball, extracts it, and
# runs this script inside the freshly-installed system.
#
# IMPORTANT: it runs under the INSTALLER's kernel (chroot into the target), which is
# NOT the kernel that will boot. So we do NOT build here — we register the module
# with DKMS and let DKMS build it on FIRST BOOT against the real running kernel
# (AUTOINSTALL=yes + the dkms service). Idempotent; safe to re-run.
set -uo pipefail

VERSION="0.1.0"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
DEST="/usr/src/infinigpu-${VERSION}"
LOG="/var/log/infinigpu-driver-install.log"
log() { echo "[infinigpu-driver] $*" | tee -a "$LOG" 2>/dev/null || echo "[infinigpu-driver] $*"; }

log "=== infinigpu guest driver install (v${VERSION}) ==="

# 1. package manager / distro family
if command -v dnf >/dev/null 2>&1; then PM=dnf
elif command -v apt-get >/dev/null 2>&1; then PM=apt
else log "ERROR: no dnf/apt found — unsupported distro"; exit 0; fi

# 2. build prerequisites: DKMS + a kernel-headers METAPACKAGE (tracks the installed
#    kernel, unlike uname -r which is the installer's kernel) + a toolchain.
if [ "$PM" = dnf ]; then
  dnf install -y dkms kernel-devel kernel-headers gcc make 2>&1 | tee -a "$LOG" || \
    log "[WARN] dnf dep install had errors (see log)"
else
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -y 2>&1 | tee -a "$LOG" || true
  apt-get install -y dkms linux-headers-generic build-essential 2>&1 | tee -a "$LOG" || \
    log "[WARN] apt dep install had errors (see log)"
fi

# 3. register the module source with DKMS (build happens on first boot).
if command -v dkms >/dev/null 2>&1; then
  rm -rf "$DEST"; mkdir -p "$DEST"
  # infinigpu.c does #include "infinigpu_drm.h"; the Makefile's -I../include does NOT resolve
  # in the flat DKMS build dir, so ship the header FLAT next to the .c — the quote-include then
  # finds it locally. Omitting it is the classic `fatal error: infinigpu_drm.h` build failure.
  cp -f "$SRC_DIR/infinigpu.c" "$SRC_DIR/Makefile" "$SRC_DIR/dkms.conf" "$DEST/" 2>&1 | tee -a "$LOG"
  if [ -f "$SRC_DIR/infinigpu_drm.h" ]; then
    cp -f "$SRC_DIR/infinigpu_drm.h" "$DEST/" 2>&1 | tee -a "$LOG"
  else
    log "[WARN] infinigpu_drm.h missing from bundle — the DKMS build will fail; re-stage with a fixed build-into.sh"
  fi
  dkms remove -m infinigpu -v "$VERSION" --all 2>/dev/null || true
  if dkms add -m infinigpu -v "$VERSION" 2>&1 | tee -a "$LOG"; then
    # Best-effort build now (only succeeds if headers for the running kernel exist);
    # AUTOINSTALL=yes + the dkms service guarantees a build on first boot regardless.
    dkms autoinstall 2>&1 | tee -a "$LOG" || log "[INFO] deferred DKMS build to first boot"
    systemctl enable dkms.service 2>/dev/null || true
    # Verify the build actually produced a loadable module — DKMS 'added' but a failed compile
    # (e.g. a missing header) leaves NO .ko and the guest silently boots with no /dev/dri.
    if dkms status -m infinigpu -v "$VERSION" 2>/dev/null | grep -qiE "installed|built"; then
      log "[OK] DKMS built + installed infinigpu.ko"
    else
      log "[WARN] DKMS registered but NOT yet built (deferred to first boot, or the build failed)."
      log "       Check: dkms status; and /var/lib/dkms/infinigpu/$VERSION/build/make.log"
    fi
    log "[OK] registered with DKMS (builds against the installed kernel on first boot)"
  else
    log "[WARN] dkms add failed — see $LOG"
  fi
else
  log "[WARN] dkms not available; the driver will not auto-build. Install dkms + headers, then: dkms add/build/install in $DEST"
fi

# 4. autoload on every boot. infinigpu depends on drm_dma_helper (loaded first).
mkdir -p /etc/modules-load.d
printf 'drm_dma_helper\ninfinigpu\n' > /etc/modules-load.d/infinigpu.conf
log "[OK] /etc/modules-load.d/infinigpu.conf written"

# 4b. No `options infinigpu ring_drainer=1` any more — and an older install's copy is REMOVED.
#
# The real ring drainer (and with it the 3D forwarded-submit ioctl, i.e. the whole Vulkan render
# path) is negotiated from the device's DEV_CAPS bit CAP_POLL_SUBMIT, exactly as the 2D damage path
# and the cursor plane already were. A modprobe.d line forcing it on would now OVERRIDE that
# negotiation, which is worse than useless: on a host that does not advertise the drainer it would
# force the guest onto a submission path the host is not draining.
mkdir -p /etc/modprobe.d
if [ -f /etc/modprobe.d/infinigpu.conf ]; then
  rm -f /etc/modprobe.d/infinigpu.conf
  log "[OK] removed the stale /etc/modprobe.d/infinigpu.conf (the drainer is negotiated now)"
fi

# 4b'. Reserve a CMA pool so the KMD can allocate LARGE contiguous scanout framebuffers.
# The infinigpu KMD backs dumb/scanout buffers with GEM-DMA (physically-contiguous
# dma_alloc_coherent). With no CMA reservation the kernel caps a single contiguous
# allocation at MAX_ORDER (~4 MiB), so any framebuffer past ~1024x768 (1920x1080 = 8 MiB,
# 4K = 33 MiB) fails DRM_IOCTL_MODE_CREATE_DUMB with -ENOMEM. gnome-shell then can't lock
# a front buffer ("gbm_surface_lock_front_buffer failed") and the GPU console is BLACK at
# any real resolution. cma=512M comfortably covers multi-buffered 4K. CMA is reserved at
# boot, so this takes effect on the next boot (the GPU cold-boot after setup).
if [ -f /etc/default/grub ] && command -v update-grub >/dev/null 2>&1; then
  if grep -q 'cma=' /etc/default/grub; then
    log "[OK] cma= already present in GRUB cmdline"
  else
    if grep -q '^GRUB_CMDLINE_LINUX_DEFAULT=' /etc/default/grub; then
      sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 cma=512M"/' /etc/default/grub
    else
      echo 'GRUB_CMDLINE_LINUX_DEFAULT="cma=512M"' >> /etc/default/grub
    fi
    # normalise a leading space left when the prior value was empty ("" → " cma=512M")
    sed -i 's/GRUB_CMDLINE_LINUX_DEFAULT=" cma=/GRUB_CMDLINE_LINUX_DEFAULT="cma=/' /etc/default/grub
    if update-grub 2>&1 | tee -a "$LOG"; then
      log "[OK] reserved cma=512M for large scanout framebuffers (effective next boot)"
    else
      log "[WARN] update-grub failed — large framebuffers may -ENOMEM; set cma=512M manually"
    fi
  fi
else
  log "[INFO] no GRUB/update-grub — ensure the kernel gets cma=512M for large framebuffers"
fi

# 4c. Load the module AFTER DKMS has built it — closes a first-boot race.
# On the FIRST boot into the DKMS-target kernel (the guest apt/dnf-upgrades the kernel
# during install, so the GPU cold-boot lands on a kernel DKMS hasn't built for yet),
# systemd-modules-load.service runs EARLY — before dkms.service compiles the .ko — so the
# modules-load.d entry above silently no-ops and the guest boots with NO /dev/dri (blank
# GPU console + a manual `modprobe` needed). This oneshot orders After=dkms.service, so the
# .ko is guaranteed present, then modprobes it (the drainer is negotiated from DEV_CAPS).
# Idempotent: a no-op on later boots where modules-load.d already loaded it.
if command -v systemctl >/dev/null 2>&1; then
  cat > /etc/systemd/system/infinigpu-load.service <<'UNIT'
[Unit]
Description=Load the infinigpu KMD (after DKMS builds it on first boot)
After=dkms.service systemd-modules-load.service
Wants=dkms.service
ConditionPathExists=/sys/bus/pci/devices

[Service]
Type=oneshot
RemainAfterExit=yes
# ExitCode is intentionally ignored (|| true): if the PCI device is absent (a non-GPU
# boot) modprobe still succeeds; a genuine build failure surfaces via dkms status.
ExecStart=/sbin/modprobe infinigpu

[Install]
WantedBy=multi-user.target
UNIT
  systemctl enable infinigpu-load.service 2>/dev/null || true
  log "[OK] infinigpu-load.service enabled (modprobe After=dkms.service — first-boot race fix)"

  # Order the display manager AFTER the module is loaded, else gdm/Wayland comes up
  # before /dev/dri/card0 exists and the whole GPU console is BLACK until a manual
  # modprobe + DM restart (there is no `dkms.service` on Ubuntu — DKMS builds via kernel
  # hooks — so infinigpu-load's `After=dkms.service` is a dangling no-op and the module
  # can otherwise land after gdm has already picked its renderer). A *weak* Wants means a
  # non-GPU boot where the module can't bind never blocks the display manager.
  mkdir -p /etc/systemd/system/display-manager.service.d
  cat > /etc/systemd/system/display-manager.service.d/10-infinigpu.conf <<'DROPIN'
[Unit]
After=infinigpu-load.service
Wants=infinigpu-load.service
DROPIN
  log "[OK] display-manager ordered after infinigpu-load (no black GPU console on boot)"
fi

# Replace a shared library that may be MAPPED BY RUNNING PROCESSES right now.
#
# `install`/`cp` open the destination and write through it, so the new bytes land in the very page
# cache pages live processes are executing from — the old code and the new disagree mid-function and
# the process dies with a garbage instruction pointer. This is not theoretical: re-running the
# installer on a live desktop killed gnome-shell twice, and it looked exactly like a driver crash.
# rename(2) is atomic and swaps the directory entry only: whoever already mapped the old inode keeps
# a coherent copy of it until they exit, and only processes started afterwards get the new one.
install_so_atomic() {
  local src="$1" dst="$2"
  cp "$src" "$dst.incoming"
  chmod 0644 "$dst.incoming"
  mv -f "$dst.incoming" "$dst"   # atomic; readers keep the old inode
}

# 5. Vulkan ICD (userspace driver): unlike the DKMS kernel module, the ICD is a
#    compiled Mesa-tree artifact shipped PREBUILT in this bundle. Install the .so where
#    the manifest's library_path points and drop the manifest in the loader search path.
if [ -f "$SRC_DIR/libvulkan_infinigpu.so" ] && [ -f "$SRC_DIR/infinigpu_icd.json" ]; then
  LIBDIR="/usr/local/lib/x86_64-linux-gnu"   # == the manifest library_path
  ICDDIR="/usr/share/vulkan/icd.d"
  mkdir -p "$LIBDIR" "$ICDDIR"
  install_so_atomic "$SRC_DIR/libvulkan_infinigpu.so" "$LIBDIR/libvulkan_infinigpu.so"
  install -m0644 "$SRC_DIR/infinigpu_icd.json" "$ICDDIR/infinigpu_icd.x86_64.json"
  ldconfig 2>/dev/null || true

  # 5b. The SNAP view of the same driver. A confined snap sees neither of the paths above:
  #     /usr/local/lib is excluded from its mount namespace outright, and its /usr/share/vulkan
  #     comes from the gpu-2404 content snap, not from the host. So Firefox — a snap on Ubuntu —
  #     found no Vulkan driver at all and fell back to trying the guest's real PCI device
  #     (1b36:0110, the QXL stub), which is how "your browser does not support WebGL" happens even
  #     with a perfectly good driver installed.
  #
  #     snapd already bind-mounts /var/lib/snapd/lib/gl (it is first on every snap's
  #     LD_LIBRARY_PATH) and /var/lib/snapd/lib/vulkan into the sandbox. Putting the library in the
  #     former and a manifest whose library_path is the BARE SONAME in the latter makes the loader
  #     resolve it inside confinement. Verified: the snap's GL_RENDERER becomes
  #     "zink Vulkan 1.3(infinigpu (A5000 remote))".
  #
  #     A copy rather than a symlink, because a symlink into /usr/local would point at a path the
  #     sandbox cannot follow — the exact thing being worked around.
  #
  #     Being VISIBLE inside confinement is only half of it: the snap also brings its own, older
  #     runtime libraries (mesa-2404 ships libwayland 1.22 while the guest system is on 1.24), and
  #     they come FIRST on the snap's LD_LIBRARY_PATH. An ICD built against the newer one therefore
  #     fails to load here — "undefined symbol: wl_display_create_queue_with_name" — the GPU process
  #     exits and the app silently renders on llvmpipe while still reporting itself accelerated.
  #     guest/icd/build.sh forces Mesa's portable wayland fallbacks in and asserts on the built
  #     artefact so that can't ship; see the portability gate there before changing the build flags.
  if [ -d /var/lib/snapd ]; then
    SNAPGL="/var/lib/snapd/lib/gl"
    SNAPVK="/var/lib/snapd/lib/vulkan/icd.d"
    mkdir -p "$SNAPGL" "$SNAPVK"
    install_so_atomic "$SRC_DIR/libvulkan_infinigpu.so" "$SNAPGL/libvulkan_infinigpu.so"
    cat > "$SNAPVK/infinigpu_icd.x86_64.json" <<'SNAPICD'
{
    "ICD": {
        "api_version": "1.3.305",
        "library_path": "libvulkan_infinigpu.so"
    },
    "file_format_version": "1.0.0"
}
SNAPICD
    log "[OK] ICD exposed to snap confinement ($SNAPGL + $SNAPVK)"
  fi
  # Vulkan loader + libdrm at runtime; headers/tools for the validation app (best-effort).
  # NOTE: deliberately NOT installing mesa-vulkan-drivers — its lavapipe/llvmpipe ICD is a
  # competing software fallback that an app would silently pick when the infinigpu ICD isn't
  # enumerating, masking a real failure as a (CPU-rendered) pass. The infinigpu ICD is the
  # only Vulkan driver a GPU VM should have.
  if [ "$PM" = apt ]; then
    apt-get install -y libvulkan1 libdrm2 vulkan-tools libvulkan-dev 2>&1 | tee -a "$LOG" || true
  else
    dnf install -y vulkan-loader libdrm vulkan-tools vulkan-headers 2>&1 | tee -a "$LOG" || true
  fi
  log "[OK] installed Vulkan ICD → $ICDDIR/infinigpu_icd.x86_64.json (lib in $LIBDIR)"

  # 5b. Make zink→infinigpu the DEFAULT OpenGL driver for the whole session (gnome-shell + apps).
  #     Mesa has no native GL gallium driver for the infinigpu DRM node, so it otherwise auto-selects
  #     the SOFTWARE path (kms_swrast/llvmpipe) → all OpenGL, including the desktop compositor, runs on
  #     the CPU. Routing GL through zink (GL-on-Vulkan) onto the infinigpu ICD puts it on the real
  #     A5000. Written to /etc/environment.d (systemd user sessions, incl. gnome-shell/mutter) AND
  #     /etc/profile.d (login shells). VK_ICD_FILENAMES/VK_DRIVER_FILES pin the infinigpu ICD so zink
  #     BOTH manifest paths are listed, colon-separated, and one of the two is always missing: the
  #     /usr/share one outside confinement, the /var/lib/snapd one inside it. The Vulkan loader skips
  #     a manifest it cannot open, so one setting is correct in both worlds and there is no separate
  #     snap-only environment to keep in sync.
  #     — and every Vulkan app — targets the A5000 and never a competing SOFTWARE ICD (lavapipe/llvmpipe)
  #     that ships in the base desktop image and would otherwise be pickable by extension order.
  ENVD=/etc/environment.d; mkdir -p "$ENVD"
  cat > "$ENVD/90-infinigpu-zink.conf" <<ENVCONF
# infinigpu: OpenGL via zink onto the infinigpu virtual GPU (the A5000), not llvmpipe.
MESA_LOADER_DRIVER_OVERRIDE=zink
GALLIUM_DRIVER=zink
__GLX_VENDOR_LIBRARY_NAME=mesa
VK_ICD_FILENAMES=$ICDDIR/infinigpu_icd.x86_64.json:$SNAPVK/infinigpu_icd.x86_64.json
VK_DRIVER_FILES=$ICDDIR/infinigpu_icd.x86_64.json:$SNAPVK/infinigpu_icd.x86_64.json
ENVCONF

  # 5c. THE COMPOSITOR'S Cogl BACKEND IS NO LONGER PINNED — gnome-shell now runs on Cogl's gl3 driver.
  #
  #     Cogl does not ask which backend is best; it walks an ORDERED list and takes the first that
  #     initializes (mutter-50.1 cogl/cogl/cogl-renderer.c:57-65,
  #     `_cogl_drivers[] = { GL3, GLES2, NOP }`, walked by foreach_driver_description), and
  #     cogl-driver-gl3.c check_gl_version() requires desktop GL >= 3.1. So the GL VERSION WE ADVERTISE
  #     SILENTLY CHOOSES MUTTER'S RENDERER: at desktop GL 2.1 the gl3 probe fails and Cogl falls back to
  #     GLES2; at 3.1 gnome-shell migrates onto gl3.
  #
  #     That migration used to render the desktop BLACK, so this section pinned COGL_DRIVER=gles2. It
  #     no longer does. Re-measured on 2026-07-26 with COGL_DRIVER=gl3 FORCED (not merely
  #     auto-selected, so the result cannot be a silent fallback), using the same whole-frame metric
  #     the old bisect used, on a captured scanout frame:
  #
  #       gles2 reference (was "correct")   mean 71.8 / 17161 colours
  #       gl3 THEN         (was "black")    mean 16.8 /   199 colours
  #       gl3 NOW                           mean 70.0 /  7953 colours   <- and visually correct:
  #                                                                        wallpaper, dock, icons,
  #                                                                        top bar, clock all present
  #     (The colour count is lower than the reference only because that frame had windows open and
  #     this one is a bare desktop; brightness is the comparable figure and it matches.)
  #
  #     What changed in between: the routing gate that sent textured draws down the flat-clear path,
  #     the vertex-attribute size defect (a format missing from the wire tag table was sized as
  #     RGBA32F, which made the fail-closed stream check refuse valid draws and lose the device), the
  #     KMD's hardcoded 4-bytes-per-pixel target check, and the MSAA attachment refusal. Each of those
  #     produced "renders nothing" rather than an error, which is exactly the shape of the old black
  #     desktop.
  #
  #     If a future change regresses this, the symptom will again be a rendering RESULT and not a
  #     crash — every log stays clean and every submit-level statistic looks healthy while it happens.
  #     Diagnose it by LOOKING at a captured frame, and bisect by forcing COGL_DRIVER either way.
  cat > /etc/profile.d/90-infinigpu-zink.sh <<PROFCONF
# infinigpu: route OpenGL through zink→infinigpu (the A5000) for login-shell GL apps.
export MESA_LOADER_DRIVER_OVERRIDE=zink GALLIUM_DRIVER=zink __GLX_VENDOR_LIBRARY_NAME=mesa
export VK_ICD_FILENAMES=$ICDDIR/infinigpu_icd.x86_64.json:$SNAPVK/infinigpu_icd.x86_64.json
export VK_DRIVER_FILES=$ICDDIR/infinigpu_icd.x86_64.json:$SNAPVK/infinigpu_icd.x86_64.json
PROFCONF
  chmod 0644 "$ENVD/90-infinigpu-zink.conf" /etc/profile.d/90-infinigpu-zink.sh
  # The COGL_DRIVER=gles2 pin is gone (see the comment above). Remove any copy an earlier version of
  # this script left behind: the file is read on every login, so a machine provisioned before the pin
  # was dropped would keep forcing mutter onto gles2 forever — and this script is documented as safe
  # to re-run, which is worth nothing if re-running does not undo what it used to write.
  rm -f "$ENVD/95-infinigpu-cogl-driver.conf"
  # LEAVE THE GUEST IN A NON-DEBUG STATE.
  #
  # INFINIGPU_DEBUG and INFINIGPU_ICD_PERF are diagnostic opt-ins the ICD reads from the environment.
  # A live-debugging session drops them into /etc/environment.d, where systemd picks them up for
  # EVERY user session — so they outlive the investigation, silently, and the next person sees a
  # desktop where every GL app floods its stderr. That is not only noise: IGPU_TRACE's own comment
  # measures it as a frame-rate tax (a 1080p GNOME frame is ~20 passes of several draws, one fprintf
  # each, all into the session journal), and infinigpu_perf flushes a histogram block every N submits
  # on top of that. An install must therefore CLEAR them, for the same reason it clears the old
  # COGL_DRIVER pin: this script is documented as safe to re-run, and a re-run that leaves a
  # hand-placed debug flag in place has not restored a known state.
  #
  # To re-enable deliberately, write the flag where it belongs to ONE investigation — the shell you
  # are testing from (`INFINIGPU_DEBUG=1 INFINIGPU_ICD_PERF=1 <app>`), not the whole machine.
  for stale_dbg in 91-infinigpu-debug 92-infinigpu-debug 96-infinigpu-icd-perf; do
    [ -e "$ENVD/$stale_dbg.conf" ] && log "[OK] cleared leftover debug drop-in $stale_dbg.conf (was taxing every GL app)"
    rm -f "$ENVD/$stale_dbg.conf"
  done
  log "[OK] OpenGL default → zink→infinigpu (A5000); llvmpipe is no longer the default GL path"
  log "[OK] Cogl backend auto-selected (gl3 at GL >= 3.1); no COGL_DRIVER pin is written"

  # Ship + best-effort build the end-to-end validation app (run it after the GPU attaches).
  if [ -f "$SRC_DIR/infinigpu_tri_test.c" ]; then
    SHARE=/usr/local/share/infinigpu; mkdir -p "$SHARE"
    cp -f "$SRC_DIR/infinigpu_tri_test.c" "$SRC_DIR/infinigpu_tri_spv.h" "$SHARE/" 2>/dev/null || true
    if command -v cc >/dev/null 2>&1 && \
       cc -O2 -o /usr/local/bin/infinigpu-tri-test "$SHARE/infinigpu_tri_test.c" -I"$SHARE" -lvulkan 2>>"$LOG"; then
      log "[OK] built validation app — after the GPU attaches, run: infinigpu-tri-test"
    else
      log "[INFO] validation app source in $SHARE (build: cc -O2 -o tri $SHARE/infinigpu_tri_test.c -I$SHARE -lvulkan)"
    fi
  fi

  # The A089 regression app: a colour image bound at a NON-ZERO offset inside a shared
  # VkDeviceMemory must render into its own pixels and leave its neighbour alone. It ships as a
  # separate binary rather than folded into the tri test because it answers a different question
  # (WHERE the write-back lands, not whether the GPU drew) and because it is the one check that
  # catches an ICD paired with a kernel module too old to honour SUBMIT_FORWARDED's bo_offset —
  # a pairing this very install can produce, since DKMS rebuilds in-guest and the ICD arrives prebuilt.
  if [ -f "$SRC_DIR/infinigpu_suballoc_test.c" ]; then
    SHARE=/usr/local/share/infinigpu; mkdir -p "$SHARE"
    cp -f "$SRC_DIR/infinigpu_suballoc_test.c" "$SHARE/" 2>/dev/null || true
    if command -v cc >/dev/null 2>&1 && \
       cc -O2 -o /usr/local/bin/infinigpu-suballoc-test "$SHARE/infinigpu_suballoc_test.c" -I"$SHARE" -lvulkan 2>>"$LOG"; then
      log "[OK] built sub-allocation regression app — after the GPU attaches, run: infinigpu-suballoc-test"
    else
      log "[INFO] sub-allocation app source in $SHARE (build: cc -O2 -o sub $SHARE/infinigpu_suballoc_test.c -I$SHARE -lvulkan)"
    fi
  fi
else
  # NOT a supported configuration. deploy/build-into.sh refuses to publish a bundle without the ICD
  # (it exits 1 naming the missing files), so reaching here means the bundle was hand-assembled or
  # truncated in transit. Saying "[INFO] DRM display only" made a broken deploy read like a mode —
  # the VM came up with a display and no GPU, and the log gave no reason to look at the bundle.
  log "[WARN] no Vulkan ICD in this bundle — the guest gets a DRM display and NO GPU."
  log "[WARN] the bundle is incomplete: re-run \`iby gpu build\` on the host and reinstall."
fi

log "=== done (module builds + loads on next boot as the guest's DRM display) ==="
exit 0
