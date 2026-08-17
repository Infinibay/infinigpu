#!/usr/bin/env bash
# The full stack in one shot: a real Linux guest renders its console through our
# DRM/KMS driver → the host device presents each framebuffer → NVENC encodes it →
# infiniPixel streams it over WebSocket → a client decodes it. This ties DRM/KMS
# (guest display) + infiniPixel (remote protocol): the guest's actual console
# becomes a browser-decodable H.264 stream.
set -euo pipefail
cd "$(dirname "$0")/.."

# Deterministic oracle-only entry point used by regression tests and to re-evaluate
# a retained physical-run bundle without booting another guest.
if [[ "${1:-}" == "--evaluate-bundle" ]]; then
    [[ $# -eq 4 ]] || { echo "usage: $0 --evaluate-bundle BUNDLE QEMU_STATUS CAPTURE_STATUS" >&2; exit 2; }
    exec python3 scripts/kms_oracle.py --mode kms-pixel --bundle "$2" \
        --qemu-status "$3" --capture-status "$4"
fi

QEMU="${QEMU:-/opt/qemu-vfio-user/bin/qemu-system-x86_64}"
KREL="$(uname -r)"
BUSYBOX="$(command -v busybox)"
KCOPY="${KERNEL:-$HOME/.cache/infinigpu/vmlinuz}"
PIXEL_PORT="${PIXEL_PORT:-8092}"
if [[ -r "/boot/vmlinuz-${KREL}" ]]; then VMLINUZ="/boot/vmlinuz-${KREL}"
elif [[ -r "$KCOPY" ]]; then VMLINUZ="$KCOPY"
else echo "!! No readable kernel (see guest-kms-test.sh)"; exit 1; fi
for t in "$QEMU" "$BUSYBOX"; do [[ -x "$t" ]] || { echo "!! missing $t"; exit 1; }; done
command -v ffmpeg >/dev/null || { echo "!! ffmpeg required"; exit 1; }
command -v node   >/dev/null || { echo "!! node (>=21) required"; exit 1; }

DMA_KO_SRC="$(modinfo -n drm_dma_helper 2>/dev/null || true)"
[[ -n "$DMA_KO_SRC" ]] || { echo "!! drm_dma_helper not found"; exit 1; }

make -C guest/linux >/dev/null
cargo build -q -p infinigpu-device
DEV=target/debug/infinigpu-device
KO=guest/linux/infinigpu.ko

WORK="$(mktemp -d /tmp/infinigpu-kmspix-work-XXXXXX)"
SOCK="$(mktemp -u /tmp/infinigpu-kmspix-XXXXXX.sock)"
EVIDENCE_ROOT="${INFINIGPU_EVIDENCE_DIR:-$PWD/kms-evidence}"
mkdir -p "$EVIDENCE_ROOT"
BUNDLE="$(mktemp -d "$EVIDENCE_ROOT/guest-kms-pixel-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
printf 'gate=guest-kms-pixel\nstarted_utc=%s\n' "$(date -u +%FT%TZ)" >"$BUNDLE/run.env"
cleanup() {
    for pid in "${DEVPID:-}" "${NODEPID:-}"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    rm -rf "$WORK" "$SOCK"
}
trap cleanup EXIT
printf '>> evidence bundle: %s\n' "$BUNDLE"

# Build the gate-side DRM/KMS committer as a small dynamic-linked binary.
# Replaces the previous /dev/kmsg-only fbcon trick (which TRACK-A audit
# cddba3f found silent because the KMD rejected the fbdev shim with
# ret=-12 and there was no userspace DRM client to exercise igpu_flush_resource).
gcc -O2 -o "$WORK/guest-kms-commit" guest/linux/guest-kms-commit.c \
    $(pkg-config --libs libdrm) \
    || { echo "!! guest-kms-commit build failed (need libdrm-dev)"; exit 1; }
GUEST_KMS_COMMIT="$WORK/guest-kms-commit"

# ---- initramfs (busybox + drm_dma_helper + our module) ----
IR="$WORK/ir"; mkdir -p "$IR"/{bin,proc,sys,dev}
cp "$BUSYBOX" "$IR/bin/busybox"; cp "$KO" "$IR/infinigpu.ko"
# Bring the gate's DRM committer + its libdrm runtime into the initramfs so
# /dev/dri/card0 can be driven from the guest user-space.
cp "$GUEST_KMS_COMMIT" "$IR/bin/guest-kms-commit"
LIBDRM_SO="$(pkg-config --variable=libdir libdrm)/libdrm.so.2"
if [[ -r "$LIBDRM_SO" ]]; then cp "$LIBDRM_SO" "$IR/bin/libdrm.so.2"; fi
if [[ "$DMA_KO_SRC" == *.zst ]]; then zstd -q -d -o "$IR/drm_dma_helper.ko" "$DMA_KO_SRC"; else cp "$DMA_KO_SRC" "$IR/drm_dma_helper.ko"; fi
cat >"$IR/init" <<'INIT'
#!/bin/busybox sh
/bin/busybox --install -s /bin
export PATH=/bin
# guest-kms-commit is dynamically linked against libdrm.so.2, which lives in /bin
# alongside the committer itself so the loader can find it.
export LD_LIBRARY_PATH=/bin
mount -t proc none /proc; mount -t sysfs none /sys; mount -t devtmpfs none /dev
insmod /drm_dma_helper.ko; insmod /infinigpu.ko
dmesg | grep -iE 'infinigpu|drm' | tail -5
ls -l /dev/dri 2>&1 || echo "  (no /dev/dri)"
if [ -c /dev/dri/card0 ] && readlink /sys/class/drm/card0/device/driver 2>/dev/null | grep -qi infinigpu; then
  echo "INFINIGPU-KMS: PASS (/dev/dri/card0 is bound to infinigpu)"
else
  echo "INFINIGPU-KMS: FAIL (missing card0 or wrong driver)"
fi
# Drive content onto the framebuffer via a REAL DRM/KMS commit loop
# (/dev/dri/card0 → drmModeSetCrtc) so the host ring-drainer enters
# igpu_flush_resource on every frame. The previous /dev/kmsg → console →
# fbcon path was silent at gate-run time (TRACK-A audit, cddba3f).
# Falls back to the kernel log on failure so serial.log still shows the
# iteration index for forensic comparison.
guest-kms-commit || {
  rc=$?
  echo "INFINIGPU-KMS: DRM committer exited rc=$rc; falling back to kmsg only"
  i=1; while [ $i -le 16 ]; do
    echo "infiniPixel over DRM/KMS -- fallback frame $i" > /dev/kmsg 2>/dev/null || true
    sleep 1
    i=$((i+1))
  done
}
poweroff -f
INIT
chmod +x "$IR/init"
( cd "$IR" && find . | cpio -o -H newc 2>/dev/null | gzip ) > "$WORK/initramfs.cpio.gz"

# ---- Node capture client: retry-connect, collect access units, write Annex-B ----
cat >"$WORK/capture.mjs" <<'JS'
import fs from 'node:fs';
const [port, want, out] = [process.argv[2], parseInt(process.argv[3]), process.argv[4]];
const MAGIC = 0x49504958; const chunks = []; let got = 0, kf = 0, w = 0, h = 0, ended = false;
const deadline = Date.now() + 30000;
function finish() {
  if (ended) return; ended = true;
  if (got >= 1) {
    fs.writeFileSync(out, Buffer.concat(chunks));
    console.log(`OK frames=${got} keyframes=${kf} dims=${w}x${h}`);
    process.exit(0);
  }
  console.error('no frames captured'); process.exit(5);
}
setTimeout(finish, 30000);
function connect() {
  if (Date.now() > deadline) return finish();
  const ws = new WebSocket(`ws://127.0.0.1:${port}`);
  ws.binaryType = 'arraybuffer';
  ws.onerror = () => setTimeout(connect, 300);                 // streamer not up yet → retry
  ws.onclose = () => { if (!ended) (got >= 1 ? finish() : setTimeout(connect, 300)); };
  ws.onmessage = (ev) => {
    const dv = new DataView(ev.data), u8 = new Uint8Array(ev.data);
    if (dv.getUint32(0, true) !== MAGIC) return;
    if (u8[5] & 1) kf++;
    w = dv.getUint16(12, true); h = dv.getUint16(14, true);
    const plen = dv.getUint32(24, true);
    chunks.push(Buffer.from(u8.subarray(32, 32 + plen)));
    if (++got >= want) finish();
  };
}
connect();
JS

# ---- device server WITH infiniPixel streaming ----
INFINIGPU_PIXEL_PORT="$PIXEL_PORT" RUST_LOG=info "$DEV" --socket "$SOCK" --vm-id guest 2>"$BUNDLE/dev.log" &
DEVPID=$!
for _ in $(seq 1 50); do [[ -S "$SOCK" ]] && break; sleep 0.1; done

# ---- start the capture client (retries until the streamer starts on first present) ----
node "$WORK/capture.mjs" "$PIXEL_PORT" 10 "$BUNDLE/guest-stream.h264" >"$BUNDLE/capture.log" 2>&1 &
NODEPID=$!

# ---- boot the guest; retain the real timeout/exit status ----
DEVICE_JSON="$(printf '{"driver":"vfio-user-pci","socket":{"path":"%s","type":"unix"},"x-pci-class-code":229376,"x-no-posted-writes":true}' "$SOCK")"
echo ">> booting guest ${KREL} (DRM/KMS + live infiniPixel on :$PIXEL_PORT)…"
set +e
timeout 60 "$QEMU" \
    -machine q35,accel=kvm,memory-backend=mem0 \
    -object memory-backend-memfd,id=mem0,share=on,size=1G \
    -m 1G -display none -vga none -no-reboot \
    -kernel "$VMLINUZ" -initrd "$WORK/initramfs.cpio.gz" \
    -append "console=tty0 console=ttyS0 rdinit=/init panic=1 loglevel=7" \
    -device "$DEVICE_JSON" -nographic >"$BUNDLE/serial.log" 2>"$BUNDLE/qemu.log"
QEMU_STATUS=$?
set -e
printf '%s\n' "$QEMU_STATUS" >"$BUNDLE/qemu.status"

# ---- wait for capture and retain its real status (the JS client has a 30 s deadline) ----
set +e
wait "$NODEPID"
CAPTURE_STATUS=$?
set -e
NODEPID=""
printf '%s\n' "$CAPTURE_STATUS" >"$BUNDLE/capture.status"
CAP="$(cat "$BUNDLE/capture.log" 2>/dev/null || true)"

echo ">> capture: $CAP"
echo ">> presents: $(grep -c 'present: frame' "$BUNDLE/dev.log" || true) total"

# Decode into the bundle.  The oracle validates geometry and pixels; ffmpeg success
# alone is deliberately not a pass condition.
if [[ -s "$BUNDLE/guest-stream.h264" ]]; then
    ffmpeg -hide_banner -loglevel error -f h264 -i "$BUNDLE/guest-stream.h264" \
        -frames:v 1 -f image2 -y "$BUNDLE/decoded.ppm" 2>"$BUNDLE/decode.log" || true
else
    printf '%s\n' 'stream artifact is missing or empty' >"$BUNDLE/decode.log"
fi

echo
if python3 scripts/kms_oracle.py --mode kms-pixel --bundle "$BUNDLE" \
    --qemu-status "$QEMU_STATUS" --capture-status "$CAPTURE_STATUS"; then
    echo "PASS: guest DRM/KMS was encoded and streamed with valid decoded pixels."
    echo "      Evidence bundle: $BUNDLE"
else
    ORACLE_STATUS=$?
    echo "FAIL: guest KMS/infiniPixel evidence rejected (bundle retained at $BUNDLE)." >&2
    echo "----- capture log -----"; tail -20 "$BUNDLE/capture.log" || true
    echo "----- device log -----"; grep -iE 'infiniPixel|present|error' "$BUNDLE/dev.log" | tail -20 || true
    echo "----- qemu stderr -----"; tail -20 "$BUNDLE/qemu.log" || true
    exit "$ORACLE_STATUS"
fi
