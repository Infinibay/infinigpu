# 32 — Track-A Kernel-Hook Audit: Why `igpu_flush_resource` Is Never Called

> **Scope.** Code-grounded audit of the five hypotheses `INSPECTION-LOG.md` §2026-08-08
> §4 enumerated as the disambiguation tree for the 16-second silence between
> `admit` (L45) and `reap` (L47) in `kms-evidence/guest-kms-pixel-20260805T214214Z-GA4PID/`
> (and the identical window in the `N55SdB` post-`ring_drainer=1` re-run). The audit
> reads `guest/linux/infinigpu.c` at HEAD (`5205480`) and `scripts/guest-kms-pixel-test.sh`
> at HEAD; line numbers are the current file's, not the snapshot `INSPECTION-LOG.md` cites
> (which has drifted by ±5 lines per the §5 caveat in `CONTINUE.md`).

> **Finding up front.** Hypothesis (1) — *the KMD's `igpu_flush_resource` is never called
> because the gate harness does not drive a real DRM commit* — is the most likely root
> cause. The KMD-side flush path is correct, gated on `ring_drainer`, and reachable; the
> gate harness relies on `/dev/kmsg → fbcon → DRM` which is broken because the KMD refused
> the fbdev shim at probe. Hypotheses (2)-(5) are downstream of (1) — they all sit inside
> the call graph rooted at `igpu_flush_resource`, so none of them can trip until (1) is fixed.

---

## 1. Re-anchoring the five hypotheses against HEAD

`INSPECTION-LOG.md` §2026-08-08 §4 enumerates five disambiguation sites. This section maps
each to the *current* source — the file grew from 1909 lines (when the inspection was
written) to **2257 lines** at HEAD — and corrects the line numbers cited in the inspection
log so a developer can re-open each call site without grepping.

### 1a. (1) `igpu_flush_resource` is never called

The call graph is:

| Caller | File:line | Calls |
|---|---|---|
| `igpu_plane_atomic_flush` | `infinigpu.c:1548` | `igpu_flush(to_igpu(pipe->crtc.dev), plane_state)` |
| `infinigpu_plane_atomic_update` (full frame branch) | `infinigpu.c:1569` | `igpu_flush(idev, pipe->plane.state)` |
| `infinigpu_plane_atomic_update` (dirty branch) | `infinigpu.c:1627` | `igpu_flush_damaged(idev, old, new)` |
| `igpu_flush` (ring_drainer branch) | `infinigpu.c:1390-1394` | `igpu_flush_resource(...)` |
| `igpu_flush_damaged` (ring_drainer branches, full + damaged) | `infinigpu.c:1420-1422`, `1446-1448` | `igpu_flush_resource(...)` |
| `igpu_resource_register` (inside `igpu_flush_resource`) | `infinigpu.c:1282-1349` | `igpu_ring2_push(MSG_RESOURCE_CREATE_BLOB)` at `1300`, `MSG_RESOURCE_ATTACH_BACKING` at `1306`, `MSG_SET_SCANOUT_BLOB` at `1319` |
| `igpu_flush_resource` (per-flip rebind + flush) | `infinigpu.c:1353-1380` | `igpu_ring2_push(MSG_SET_SCANOUT_BLOB)` at `1371`, `MSG_RESOURCE_FLUSH` at `1375` |

The chain the inspection log was chasing — `MSG_RESOURCE_CREATE_BLOB → MSG_RESOURCE_ATTACH_BACKING
→ MSG_SET_SCANOUT_BLOB → MSG_RESOURCE_FLUSH` — is *correct in the code*. Every push site is
present at the cited line (modulo the small line drift above) and every push is gated on
`idev->ring_drainer` (lines `1390`, `1420`, `1446`; the `if (!idev->ring_drainer) return`
short-circuits at `945` and `1191`/`1227` keep the legacy `igpu_submit_scanout` path
isolated to the non-ring-drainer mode). `INSPECTION-LOG.md` cites L1063/1078/1380/1381 for
the four messages; HEAD has them at L1054/1058/1319/1375 (the message IDs are unchanged; only
the function offsets moved).

### 1b. (2) `ring_drainer` branch not selected

`infinigpu.c:2053-2054` sets `idev->ring_drainer = ring_drainer_param >= 0 ? !!ring_drainer_param
: !!(caps & CAP_POLL_SUBMIT)`. Both branches are reachable, and the log line at
`infinigpu.c:2055-2058` records the actual decision (`"FORCED ON" / "FORCED OFF" / DEV_CAPS
says supported / unsupported`). The inspection log's `N55SdB` run saw the message
`ring drainer FORCED ON by module parameter (DEV_CAPS says supported)` at serial L396 —
**eliminated**. The branch IS selected; the descriptors are simply never produced because
`igpu_flush_resource` is never entered.

### 1c. (3) ring not initialized OR resource handle is 0

`infinigpu.c:2059-2068` allocates the index page (`ring2_idx`, `ring2_idx_dma`) and the ring
buffer (`ring2`, `ring2_dma`) with `dmam_alloc_coherent`, bails out with `-ENOMEM` if either
fails, and zeroes the index page. `infinigpu.c:2069-2072` resets `next_res_id = 0`,
`scanout_res_id = 0`, `fbcache_next = 0`. `infinigpu.c:2074-2078` programs the four BAR0
registers (`REG_CMD_RING_BASE_LO/HI`, `REG_CMD_RING_SIZE`, `REG_CMD_RING_INDEX_LO/HI`). The
serial log for `N55SdB` shows `infinigpu: PR4 ring drainer enabled (cap=16)` at L397 — the
ring is initialized. **Eliminated** as a primary cause.

The "resource handle is 0" sub-hypothesis is also **eliminated**: `igpu_resource_register`
at `infinigpu.c:1297` increments `idev->next_res_id` *before* any push, so the first push
carries `res_id = 1` (the freshly-incremented value), which is a valid handle. `next_res_id`
is initialised to 0 in `infinigpu.c:2070` and `++idev->next_res_id` at L1051 / L1297 yields
the first call's res_id as 1.

### 1d. (4) descriptors pushed but doorbell write at L685 never fires

The relevant `REG_DOORBELL_CMD0` writes are at:

| File:line | Path |
|---|---|
| `infinigpu.c:417` | `igpu_init_ring2` (one-shot) — *after* `ring_drainer` allocation, this writes the ring base; legacy-mode init also has a doorbell |
| `infinigpu.c:498` | Legacy `igpu_submit_cursor` (NOT the ring-drainer path; gated on `!idev->ring_drainer`) |
| `infinigpu.c:560` | **`igpu_ring2_push` itself** — every push rings this doorbell |
| `infinigpu.c:644` | Legacy `igpu_submit_3d` (NOT the ring-drainer path) |
| `infinigpu.c:685` | `igpu_submit_3d` retry (legacy) |
| `infinigpu.c:766` | `igpu_submit_3d` ring-full retry (legacy) |

The inspection log cited `L685` as the unique "for flush" doorbell write. That is *wrong*
for the ring-drainer path: the only `REG_DOORBELL_CMD0` write that fires on the
ring-drainer path is **L560**, inside `igpu_ring2_push` at `infinigpu.c:523-562` (which is
called from `igpu_resource_register` at L1300/1306/1319 and from `igpu_flush_resource` at
L1371/1375). `L685` belongs to the legacy `igpu_submit_3d` path, which the inspection log
acknowledges is "independent of `dispatch::execute_resource`" — i.e. the doorbell write
that the host's `pending_contexts` gate at `crates/infinigpu-device/src/async_backend.rs:334-340`
watches is **L560**, not L685. The fix at L685 the inspection log contemplated would
not have fired in any case.

This corrects the inspection log: hypothesis (4) cannot be a primary cause because (a)
`igpu_ring2_push` *always* writes `REG_DOORBELL_CMD0` on its success path at L560, and
(b) `igpu_ring2_push` is *never called* for the resource messages in this run (because
`igpu_flush_resource` is never entered). If the doorbell write is missing in some future
run, the failure mode would be a different one — descriptors in the ring, no doorbell,
host idle — and the fix would be inside `igpu_ring2_push` itself, not at L685.

### 1e. (5) doorbell fires but host's `pending_contexts` not advanced

`async_backend.rs:73` holds `pending_contexts: Arc<AtomicU64>`. The only writer is
`async_backend.rs:334-340` (the doorbell handler). The reader is `run_worker` at
`async_backend.rs:514-609` (gated on the `wake.recv()` token). The inspection log already
established: **0 `bar0_write_u32` lines in `dev.log` between L45 and L46**, which means
**0 doorbell writes were ever received by the host in this window**. The host's
`pending_contexts` is *correctly idle*, not stuck. **Eliminated** as a primary cause.

---

## 2. The most likely root cause — hypothesis (1) — code-grounded

The KMD-side flush path is correct and reachable. The gate harness does not drive it.

`scripts/guest-kms-pixel-test.sh:73-81` (the initramfs `/init`) reads:

```bash
# Drive content onto the framebuffer console via the KERNEL log (/dev/kmsg → console
# → fbcon renders it), which is what actually paints our fb — writes to /dev/tty0 do
# not. One line per second so fbcon's deferred-io flushes each as its own content-rich
# present. Kept alive long enough for the client to capture many content frames.
i=1; while [ $i -le 16 ]; do
  echo "infiniPixel over DRM/KMS -- live guest console frame $i -- the quick brown fox 0123456789" > /dev/kmsg 2>/dev/null || true
  sleep 1
  i=$((i+1))
done
```

The comment asserts the chain `/dev/kmsg → console → fbcon → deferred-io → DRM atomic_flush`.
That chain is **broken** in this driver:

1. **No fbdev shim.** The serial log at L398 records `[drm] *ERROR* fbdev: Failed to setup
   emulation (ret=-12)`. The KMD refuses to attach a kernel fbdev shim over its own
   framebuffer — the same `DRIVER_RENDER` decision the inspection log cites at
   `infinigpu.c:1882-1894` (`DRIVER_RENDER` was set specifically to prevent fbdev from
   shadowing the device). Without the fbdev shim there is **no `fbcon` device** for the
   console layer to render onto.
2. **No console attached.** With no fbdev shim, the kernel's console subsystem has no
   framebuffer to map `/dev/kmsg` writes onto. The text the gate writes to `/dev/kmsg`
   appears in the kernel ring buffer (and gets echoed to the serial console via
   `console=ttyS0`) but is **never rendered to a framebuffer**, and therefore **never
   triggers `fbcon`'s `drm_fb_helper_dirty_work_func`**, which is what would call
   `infinigpu_plane_atomic_flush` (`infinigpu.c:1548`).
3. **No userspace compositor.** The initramfs contains busybox + the KMD + drm_dma_helper;
   there is no mutter, kwin, weston, or any DRM client that would issue a
   `drmModeAtomicCommit` ioctl. Even if the kernel had an fbdev shim, no userspace is
   driving a commit cycle.

Net effect: `igpu_plane_atomic_flush` is **never invoked** in the run; therefore
`igpu_flush` is never invoked; therefore `igpu_flush_resource` is never invoked;
therefore `MSG_RESOURCE_CREATE_BLOB` is never pushed; therefore the host's
`pending_contexts` is never advanced; therefore the host device has nothing to present;
therefore `present_resource_flush` (at `crates/infinigpu-device/src/lib.rs:3648`) is never
called; therefore `infiniPixel` has nothing to stream; therefore the capture consumer
sees "no frames captured" and exits 5.

The 16 printk() lines in `serial.log` (L409-L424 in `GA4PID`, L410-L425 in `N55SdB`) are
**not host-presented frames** — they are the kernel's own echo of the strings the gate
wrote to `/dev/kmsg`, surfaced on the serial console via `console=ttyS0`. They have no
DRM-side counterpart.

### Confidence

- **Hypothesis (1): HIGH.** The gate relies on `/dev/kmsg → fbcon → DRM`, the KMD has no
  fbdev shim, and the initramfs has no userspace DRM client. All three conditions are
  visible in HEAD source + `INSPECTION-LOG.md` §3 (serial L398) + §4 (no fbcon path
  enumerated).
- **Hypotheses (2)-(5): LOW as primary causes.** Each is a downstream effect of (1)
  rather than an independent failure: sites (2) is `igpu_ring2_push`'s branch selector,
  (3) is the ring init, (4) is the doorbell write at L560 inside `igpu_ring2_push`, (5)
  is the host's `pending_contexts` consumer — none of these are entered when (1) trips.
  They remain *secondary* disambiguators: once (1) is fixed, the next run could still
  trip one of (2)-(5), and the host-side `pending_contexts` instrumentation at
  `async_backend.rs:334-340` will then name which.

---

## 3. The smallest bounded fix — gate-side, not KMD-side

The fix is **not** in `guest/linux/infinigpu.c`. The fix is in `scripts/guest-kms-pixel-test.sh:73-81`,
which must replace the `/dev/kmsg → fbcon` chain with a real DRM commit cycle.

Three concrete shapes, ordered by reversibility:

1. **Tiny static C tool, statically linked with musl-libc.** A 50-100 line program that
   opens `/dev/dri/card0`, creates a dumb buffer via `drmIoctl(DRM_IOCTL_MODE_CREATE_DUMB)`,
   maps it, fills it with a recognisable pattern, creates a framebuffer via
   `drmModeAddFB` (the *real* `drmModeAddFB`, called through libdrm → `DRM_IOCTL_MODE_ADDFB2`),
   and commits it via `drmModeSetCrtc` in a loop. Adds the binary to the initramfs (already
   ~30 KiB; the tool is ~30 KiB statically linked). No new kernel dependencies.
2. **`modetest` from libdrm-tests.** Adds `apt-get install libdrm-tests` to the harness's
   dependency check (line 26-28 of the test script already enumerates binary deps) and
   uses `modetest -M infinigpu -s <connector>@<crtc>:1920x1080 -P <plane>@<crtc>:1920x1080`
   in place of the `/dev/kmsg` loop. Larger external dep but smaller code surface.
3. **Restore the fbdev shim** by removing the `DRIVER_RENDER` flag from `igpu_drm_driver`
   at `infinigpu.c:1896-1909`. **Rejected**: the inspection log and the `DRIVER_RENDER`
   defence block at `infinigpu.c:1882-1894` are explicit that this is load-bearing for
   the compositor's render-node allocation; removing it would black-screen the desktop
   compositor and contradict the road-map's "zink on infinigpu" direction.

The smallest reversible choice is (1). A 50-line static C tool, added to the
initramfs, replacing the `/dev/kmsg` loop with a `drmModeSetCrtc` loop, produces a real
commit cycle that drives `igpu_plane_atomic_flush` → `igpu_flush` → `igpu_flush_resource`
→ the four `MSG_RESOURCE_*` pushes → the host's `pending_contexts` → `present_resource_flush`
→ `infiniPixel` stream. The next `guest-kms-pixel` run after (1) lands will, with high
confidence, exercise the full PR4 ring-drainer pipeline end-to-end, and any residual
silence will be localised to one of (2)-(5) with the same host-side instrumentation
already in place.

---

## 4. What this audit does NOT claim

- It does **not** claim the gate PASSes after the fix lands — the host-side
  `present_resource_flush` glue at `crates/infinigpu-device/src/lib.rs:3648` and the
  `infiniPixel` encoder wiring (`crates/infinigpu-pixel/src/lib.rs:1275` server bind)
  have not been audited for the "frame-received, encode-and-stream" half. That audit is
  a separate, gate-side question.
- It does **not** re-validate the four message types' wire formats. The ABI is fixed
  at `crates/infinigpu-abi/src/wire.rs`; the `MSG_RESOURCE_*` constants at
  `infinigpu.c:128-132` (`0x0020`, `0x0021`, `0x0040`, `0x0041`) match the host
  decoder at `crates/infinigpu-device/src/dispatch.rs:30-46`. A byte-level re-validation
  belongs in `crates/infinigpu-guest-conformance`.
- It does **not** address the WebSocket/infiniPixel half of the gate — only the
  DRM-side "produces a present" pre-condition. The `N55SdB` run's `capture.log =
  "no frames captured"` is a downstream consequence of the upstream silence, not a
  separate capture-consumer bug. The `INSPECTION-LOG.md` §2026-08-08 capture-consumer
  trace already exonerates the host `infiniPixel` server.
- It does **not** touch the TRACK-C direction (infiniPixel v1 = WebTransport + GDR +
  damage-hybrid + WebGL composite + perceptual). That baseline is in
  `docs/TRACK-C-BASELINE.md` and is the orthogonal research track.

---

## 5. Next-step experiment (bounded)

1. Add `crates/infinigpu-tools/src/bin/guest-kms-commit.c` — a 50-line static C tool that
   drives a real DRM commit cycle. Build it with `musl-gcc -static` (host has musl; the
   test script already runs in a musl-friendly initramfs).
2. Modify `scripts/guest-kms-pixel-test.sh:58` to `cp "$WORK/guest-kms-commit" "$IR/bin/"`
   and `:73-81` to invoke it in place of the `/dev/kmsg` loop.
3. Re-run the gate. Expect `capture.log` to contain at least one frame and `result.json`
   to record `present_records >= 1`. If it still fails with `present_records = 0`, the
   silence is in hypotheses (2)-(5) and the existing host-side instrumentation at
   `crates/infinigpu-device/src/async_backend.rs:334-340` will name which.

This is the smallest bounded change that converts the inspection log's "we don't know
which of (1)-(5) trips" into a one-hypothesis-per-run diagnostic tree, with each run
narrowing the search by exactly one branch.

---

## 6. Sources

- `INSPECTION-LOG.md` §2026-08-08 capture-consumer trace (the original exoneration list).
- `INSPECTION-LOG.md` §2026-08-08 device-side silence trace §4 (the five-hypothesis
  disambiguation tree this audit reads).
- `docs/TRACK-A-BASELINE.md` §1, §2 (the literal exit condition and the
  `drmModeAddFB`-as-diagnostic-not-call reframing).
- `docs/research/24-qemu-device-implementation-spec.md` §"completion" (the register-level
  restatement of MSI-X-as-edge-not-message; grounds why the KMD-side descriptor push
  is the only signal the host has to drain).
- `docs/research/25-device-mechanics-book-grounding.md` §D (the MSI-X-no-payload
  evidence base; the seqno slot in shared memory is what `MSG_RESOURCE_FLUSH` populates).
- File:line citations in this doc are against `guest/linux/infinigpu.c` at HEAD
  (`5205480`), 2257 lines.
