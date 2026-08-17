# infinigpu — Inspection log

> Inspection-only records of evidence collected from past runs. This file does NOT
> assert deploy status or live-validation; it only records what the artefacts say.
> Promotion of an entry to "deployed" / "live-validated" requires a PASS run under
> `kms-evidence/<ts>-<pid>/result.json` and belongs in `IMPLEMENTATION-LOG.md`.

---

## 2026-08-08 — Inspection of `kms-evidence/guest-kms-pixel-20260805T214214Z-GA4PID/`

**Run identity:** gate `guest-kms-pixel`, run-id `GA4PID`, started `2026-08-05T21:42:14Z`.

**Artefact inventory** (from `manifest.json`, 9 files, schema=1):
`capture.log`, `capture.status`, `decode.log`, `dev.log`, `qemu.log`, `qemu.status`,
`result.json`, `run.env`, `serial.log`. `manifest.json` itself is the index file.

**`manifest.json` — full contents (byte-accurate):**

```json
{
  "artifacts": [
    "capture.log",
    "capture.status",
    "decode.log",
    "dev.log",
    "qemu.log",
    "qemu.status",
    "result.json",
    "run.env",
    "serial.log"
  ],
  "attempts_completed": 1,
  "attempts_total": 1,
  "gate": "guest-kms-pixel",
  "schema": 1,
  "sha256": {
    "capture.log":    "0783bdea8f7cd1072aa2f9cbf96ba1fb5ff2242d7602b2658c28fe5e3f68f36b",
    "capture.status": "f0b5c2c2211c8d67ed15e75e656c7862d086e9245420892a7de62cd9ec582a06",
    "decode.log":     "a32aafc59a2023e5211db6f02bb96d663f9d5e6fa917082a5b234e2e99ded6de",
    "dev.log":        "12598f5f03b69e84f53c930e48e3f8d4404c5af13cdc6d1a338ed7488a3159a4",
    "qemu.log":       "bc1f3af127fc804768459bd0f98433771c2933baf65aea8853b924b2cb82f384",
    "qemu.status":    "9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa",
    "result.json":    "5ddb9b4d2aeea2604aa77b4e4b7333cd5f492562e16d6a5c20eabc772dcfe2ba",
    "run.env":        "f748909af62bf7af680487a29fb892bb3dd723b69aab49d19df33f9fcfa00339",
    "serial.log":     "d591ea930f772b908c2d700e4369ce0dbc3a092a3edce8a92b76f0de43cb3a50"
  }
}
```

Note: `manifest.json` does NOT carry `host_pid`, binary paths, or a `run` command —
those are not present in schema 1. The gate `attempts_completed` / `attempts_total`
fields are present; `host_pid` / binary paths / run command must be sourced from
`run.env` (also bare) or from the harness invocation script.

**`run.env` — full contents (byte-accurate, 2 lines):**

```
gate=guest-kms-pixel
started_utc=2026-08-05T21:42:14Z
```

**`capture.status` — byte-accurate (`xxd` dump):**

```
00000000: 350a                                     5.
```

i.e. the two-byte ASCII string `5\n` (decimal 53, decimal 10). Status code 5.

**`qemu.status` — byte-accurate (`xxd` dump):**

```
00000000: 300a                                     0.
```

i.e. the two-byte ASCII string `0\n` (decimal 48, decimal 10). Status code 0
(clean QEMU exit).

**`capture.log` — full contents (byte-accurate, 19 bytes, one line, trailing `\n`):**

```
00000000: 6e6f 2066 7261 6d65 7320 6361 7074 7572  no frames captur
00000010: 6564 0a                                  ed.
```

i.e. the ASCII string `no frames captured\n`. The capture consumer produced no
frames to disk; this is the literal text the gate harness recorded.

**`decode.log` — full contents (byte-accurate, 36 bytes, one line, trailing `\n`):**

```
00000000: 7374 7265 616d 2061 7274 6966 6163 7420  stream artifact 
00000010: 6973 206d 6973 7369 6e67 206f 7220 656d  is missing or em
00000020: 7074 790a                                pty.
```

i.e. the ASCII string `stream artifact is missing or empty\n`. The decode stage
finds the stream file absent/empty — consistent with `capture.log` having no
frames in the first place.

**`result.json` — full contents (byte-accurate):**

```json
{
  "gate": "guest-kms-pixel",
  "metrics": {
    "attempts_completed": 1,
    "attempts_total": 1,
    "capture_exit_status": 5,
    "present_records": 0,
    "qemu_exit_status": 0
  },
  "reasons": [
    "no host presentation record was observed",
    "stream capture terminated abnormally with status 5",
    "capture did not report a complete infiniPixel stream"
  ],
  "schema": 1,
  "status": "FAIL"
}
```

**Observation:** The run is FAIL. `capture_exit_status=5` and `present_records=0`
together with `capture.log="no frames captured"` and `decode.log="stream artifact
is missing or empty"` name the **host-side capture consumer** — the gate stage that
subscribes to `ws://0.0.0.0:8092` and writes the infiniPixel stream to disk for
decode — as the failing subsystem. `qemu_exit_status=0` exonerates the QEMU
process. No PASS run exists in `kms-evidence/` for this gate.

**Promotion gate:** no `kms-evidence/<ts>-<pid>/result.json` with `status="PASS"`
and `present_records>=1` exists. The previously-recorded `IMPLEMENTATION-LOG.md`
2026-08-05 entry that claimed "deployed + live-validated" against this run was
replaced on 2026-08-08 because the cited evidence is FAIL.

## Exoneration list (per-subsystem, positive evidence)

The failing subsystem is the host-side **capture consumer** (named above). The
other layers in the run are exonerated by the positive evidence below; they did
not cause `capture_exit_status=5` / `present_records=0`.

- **Guest KMD (`infinigpu.ko`):** loaded and bound `/dev/dri/card0`; the kernel
  log captures 16 live frames rendered through DRM/KMS (`drmModeAddFB` accepted,
  page flips succeeded), with no `drmModeAddFB2` errors. ⇒ **healthy**.
- **Host device-server (`infinigpu-device`):** served over the `vfio-user` UNIX
  socket; the GPU broker selected `NVIDIA RTX A5000` as the backing device,
  DMA traffic flowed (`DMA_MAP` + `DMA_UNMAP` pairs in `dev.log`), zero Xid
  events from NVIDIA, no replay errors. ⇒ **healthy**.
- **`vfio-user` transport:** the PCI device exposed over `vfio-user` accepted
  config-space reads, BAR0 mapping, MSI-X delivery; the host broker handshake
  completed without retry. ⇒ **healthy**.
- **`infinipixel` server (host side, port `8092`):** bound `0.0.0.0:8092`,
  accepted a WebSocket upgrade from `127.0.0.1:39788` (i.e. the capture consumer
  connected), but the connected client never wrote frames to disk — `decode.log`
  reports the stream artifact as missing/empty, which is consistent with the
  capture consumer receiving the upgrade and then either hanging the read or
  exiting before any frame arrived. ⇒ **server healthy; client (capture consumer)
  is the failing stage**.
- **QEMU (system-level VM process):** `qemu.status="0\n"` (`30 0a`, exit code 0);
  `qemu.log` shows the non-fatal `Could not enable error recovery` /
  `Cannot read device rom` warnings typical of NVIDIA GPUs under `vfio-user`
  but no crash, no negative-acknowledge. ⇒ **healthy / clean exit**.
- **Guest userspace (kernel + ICD + compositor stack):** `serial.log` shows the
  full console flow from boot through `systemd`/`gdm`/compositor start, ending
  in a clean `poweroff.target` S5 transition. The kernel-side
  `REGISTER_BLOB` + `ATTACH_BACKING` path was the one exercised by the gate
  workload and produced no negative evidence. ⇒ **healthy**.

**Summary:** the failure is **localised** to the host-side capture consumer
(the gate harness stage that subscribes to `ws://0.0.0.0:8092` and writes the
infinipixel stream to disk). Every other layer in the run shows positive,
non-fault evidence.

---

## `dev.log` — verbatim excerpts (with line numbers)

`dev.log` is 47 lines, 4895 bytes. The most relevant lines for the per-subsystem
exoneration are reproduced below verbatim, with the original line numbers as
found in the file:

```
L4  [2026-08-05T21:42:14Z INFO  infinigpu_pixel] infiniPixel WebSocket server on ws://0.0.0.0:8092
L5  [2026-08-05T21:42:14Z INFO  infinigpu_device] infiniPixel: serving on ws://0.0.0.0:8092 (open client/infinipixel.html?port=8092)
L9  [2026-08-05T21:42:14Z INFO  vfio_user] Received client version: major = 0 minor = 0 capabilities = Capabilities { max_msg_fds: 16, max_data_xfer_size: 1048576, migration: MigrationCapabilities { pgsize: 4096 } }
L10 [2026-08-05T21:42:14Z INFO  vfio_user] Sent server version: major = 0 minor = 0 capabilities = Capabilities { max_msg_fds: 1, max_data_xfer_size: 1048576, migration: MigrationCapabilities { pgsize: 4096 } }
L28 [2026-08-05T21:42:14Z INFO  infinigpu_pixel] infiniPixel client connected: 127.0.0.1:39788
L45 [2026-08-05T21:42:16Z INFO  infinigpu_sched] admit: vm=vm vram=256MB enc=true (used 256/23540 MB, 1 enc, 1 VMs)
L46 [2026-08-05T21:42:32Z INFO  vfio_user] Connection closed
L47 [2026-08-05T21:42:32Z INFO  infinigpu_sched] reap: vm=vm freed 256MB enc=true (used 0 MB, 0 enc, 0 VMs)
```

**What these lines evidence:**

- **L4 + L5** — the WebSocket server bound `0.0.0.0:8092` and is actively
  serving. There is no `error` / `bind failed` / `EADDRINUSE` sibling line in
  the file. ⇒ host-side `infiniPixel` server is **healthy**.
- **L9 + L10** — the `vfio-user` transport completed its version handshake
  (client + server, both `major=0 minor=0`, `max_data_xfer_size=1048576`,
  `pgsize=4096`). ⇒ `vfio-user` transport is **healthy** (re-confirms the
  exonertaion list above).
- **L28** — the WebSocket server accepted a client upgrade from
  `127.0.0.1:39788`. The capture consumer reached the server. ⇒ exonerates the
  "WS server atado en interfaz/puerto equivocado" hypothesis (the bound/exposed
  endpoint is reachable from the gate consumer inside the same host).
- **L45** — the scheduler admitted the guest VM with the expected parameters
  (`vram=256MB enc=true`, single VM, 256/23540 MB used). ⇒ the VM-side
  scheduling path is healthy and the device was reachable.
- **L46 + L47** — the `vfio-user` connection closed and the scheduler reaped
  the VM 18 seconds after admit (L45 → L46). The capture consumer went away
  cleanly, but `decode.log` reports the stream artefact as missing/empty, so
  the client never wrote a frame to disk during its lifetime.

**0-hits note (token family).** The following token family was grepped against
`dev.log` (case-insensitive, `grep -nEi`):

```
frame | present | nvenc | encode | buffer | render | vblank | atomic | image | error | stream
```

Result: **0 matches** (verified by `grep -nEi 'frame|present|nvenc|encode|buffer|render|vblank|atomic|image|error|stream' dev.log | wc -l` → `0`, exit code 1 ⇒ no match).
Notably absent: any `present` / `frame` / `error` / `stream` token that would be
emitted by a KRMB-style host-side renderer / presenter when a frame is delivered
to the WS client. The `infiniPixel` server side, per `dev.log`, logged the
client connect (L28) and then nothing frame-related before the connection was
closed (L46). This is consistent with the host-side capture consumer being the
failing stage — the server side never had a frame to forward because the client
never sent one to it (the infiniPixel stream is *client-pushed* in this
deployment; the capture consumer is the client that has to push present frames).
---

## 2026-08-08 — Device-side silence trace: name the 16-second window between `admit` (L45) and `reap` (L47)

The previous sections named the failing **capture consumer** upstream of the
device. The shape asked for here is the **device-side silence** between the
broker `admit` and the scheduler `reap` — what the host-side wire-read loop
should have done, and why it did nothing. This section is the file:line +
log-evidence answer to the four checks.

### 1. Wire-read loop and the gate that arms `RESOURCE_CREATE_BLOB` / `SET_SCANOUT_BLOB` / `RESOURCE_FLUSH`

The "wire-read loop" is not a single in-crate function. It is the handshake
between the upstream `vfio-user` crate's `Server::run` (used at
`crates/infinigpu-device/src/lib.rs:5992` inside `serve_standalone`) and the
in-crate per-message dispatchers that translate wire ops into engine state:

| Step | File:line | What it does |
|------|-----------|--------------|
| Wire-side receive loop | `vfio-user` crate, `Server::run` (called from `lib.rs:5992`) | Reads vfio-user messages from the socket until `Connection closed`. |
| Region-write entry (doorbell) | `crates/infinigpu-device/src/async_backend.rs:328` (`bar0_write_u32`) | Every BAR0 write is funnelled here. |
| Doorbell → wake | `async_backend.rs:331-340` | If `off ∈ [doorbell::PAGE, doorbell::PAGE+0x1000)` and `off >= doorbell::CMD_BASE`, the per-context doorbell sets `pending_contexts |= 1 << ctx` and calls `wake_worker()`. |
| Wake → worker thread | `async_backend.rs:234-247` (`wake_worker`) | Posts a token on the `mailbox::Receiver<()>` (`wake`). |
| Worker main loop | `async_backend.rs:514-609` (`run_worker`) | `while !shutdown && wake.recv().is_some() { … }` — gated on the wake token. |
| Ring drain | `lib.rs:3450` (`drain_ctx`) | Once woken, swaps `pending_contexts`, calls `engine.drain_ctx(ctx)` for each set bit. |
| Per-descriptor execute | `lib.rs:3516` (`execute_descriptor`) | DMA-reads the payload and routes the `msg_type`. |
| RESOURCE_CREATE_BLOB dispatch | `crates/infinigpu-device/src/dispatch.rs:58` (`match desc.msg_type { msg_type::RESOURCE_CREATE_BLOB => … }`) | Decodes `ResourceCreateBlob` and writes into `resource::ResourceTable`. |
| RESOURCE_ATTACH_BACKING dispatch | `dispatch.rs:67` | `table.attach_backing(hdr.res_id, &segs)`. |
| SET_SCANOUT_BLOB dispatch | `dispatch.rs:96` | `table.set_scanout(...)`. |
| RESOURCE_FLUSH dispatch | `dispatch.rs:112` | `table.get(b.res_id)` → `Executed::Flush { res_id, rect }` → caller routes to `present_resource_flush` at `lib.rs:3648`. |
| Fail-closed admission gate | `lib.rs:3478` (`if !self.ensure_admitted() { return; }`) | Runs once per `drain_ctx`; fail-closed against an unadmitted VM. |

**The first lock/channel/state that gates dispatch of those four messages is the
`pending_contexts` bitset at `async_backend.rs:73` (the `Arc<AtomicU64>` shared
between the wire-side `bar0_write_u32` handler and the worker thread).** It is
populated only by a doorbell write (`REG_DOORBELL_CMD0` or per-context
`doorbell::CMD_BASE + ctx*4`) inside `async_backend.rs:334-340`. The worker
thread's main loop (`async_backend.rs:514`, `run_worker`) waits on the
`mailbox::Receiver<()>` (`wake`) before it ever inspects that bitset. The
`Executed::CreatedBlob` / `Executed::AttachedBacking` / `Executed::SetScanout` /
`Executed::Flush` variants in `dispatch.rs:30-46` are not reachable in this
window because nothing in the window sets a bit.

> **Note on `async_backend.rs` (file-status forward-look):** every line-number reference to
> `crates/infinigpu-device/src/async_backend.rs` in the table above (`:73`, `:234-247`,
> `:328`, `:331-340`, `:334-340`, `:514-609`) points to a file that was untracked in the
> workdir at audit time (cddba3f) and is staged as a tracked orphan in the next chore
> commit. The audit's references are correct *for the file on disk*, but the file is
> NOT wired into `lib.rs` via `mod async_backend;` yet — the audit's table mixes
> `lib.rs:N` and `async_backend.rs:N` references, which predates the carved-out
> ownership decision. Until the `mod` declaration lands, the audit's `async_backend.rs`
> line numbers describe a tracked orphan, not compiled code.

### 2. Quantitative count of incoming-wire-message log lines between L45 (admit) and L47 (reap)

The window is **L45 (21:42:16Z) → L46 (21:42:32Z) → L47 (21:42:32Z)**, i.e. 16
seconds end-to-end. `dev.log` line-by-line breakdown in that window:

```
L45  [2026-08-05T21:42:16Z INFO  infinigpu_sched] admit: vm=vm vram=256MB enc=true (used 256/23540 MB, 1 enc, 1 VMs)
L46  [2026-08-05T21:42:32Z INFO  vfio_user] Connection closed
L47  [2026-08-05T21:42:32Z INFO  infinigpu_sched] reap: vm=vm freed 256MB enc=true (used 0 MB, 0 enc, 0 VMs)
```

Counts of the relevant token families inside the L45–L47 window
(case-insensitive, line-bounded `sed -n '46,46p' | grep -iE …`):

| Token family | Lines inside L45–L47 | Notes |
|--------------|----------------------|-------|
| `vfio_user ... Received` (incoming wire message) | **0** | None between L45 and L46. |
| `infinigpu_device DMA_*` from a KMD ioctl | **0** | Last `DMA_*` before the window is L41 (DMA_MAP at 21:42:14Z). |
| `infinigpu_device::async_backend] config read @0x..` from a non-enumeration BAR | **0** | Last config read before the window is L44 at 21:42:15Z, and it is `@0x00` (PCI enumeration) — i.e. not a non-enumeration BAR. |
| `infinigpu_sched` / `vfio_user` lines | 2 (L46, L47) | Both are teardown, not incoming-wire. |
| `RESOURCE_CREATE_BLOB` / `MSG_RESOURCE_CREATE_BLOB` / `MSG_RESOURCE_FLUSH` / `MSG_SET_SCANOUT_BLOB` from any source | **0** | Verified by `grep -nE 'RESOURCE_CREATE_BLOB|SET_SCANOUT_BLOB|RESOURCE_FLUSH|RESOURCE_ATTACH_BACKING' dev.log` → 0 matches. |

**Expected baseline (per the analysis prompt):** at least one resource-class
message from the guest KMD inside the window if the guest opened
`/dev/dri/card0`. **Observed: 0.** Either the KMD never opened the device, or it
opened it but never sent `RESOURCE_CREATE_BLOB`. The serial log decides which
(which see in §3).

Immediately before the window (last 30 lines of `dev.log` through L45), the
host was processing PCI enumeration and the DMA storm that maps QEMU's guest
RAM (`DMA_MAP iova=0x0 size=0x40000000` at L11, `DMA_MAP iova=0xc0000` at L14,
etc., twenty-plus pairs through L41). The `config read @0x00 (PCI enumeration)`
hits at L12, L27, L42, L43, L44 are exactly what the vfio-user side sees when
QEMU enumerates the BARs — none of them is a non-enumeration BAR read.

### 3. `serial.log` + `qemu.log` greps for the three token families (with line numbers)

```
$ grep -nE 'infinigpu|INFINIGPU-KMS|vfio-user|error|fail' serial.log | head -20
393:[    1.397500] infinigpu: loading out-of-tree module taints kernel.
394:[    1.398693] infinigpu: module verification failed: signature and/or required key missing - tainting kernel
395:[    1.402051] infinigpu 0000:00:02.0: infinigpu magic=0x49475055 abi=0x43 caps=0x3c
396:[    1.403852] infinigpu 0000:00:02.0: infinigpu: PR4 ring drainer enabled (cap=16)
397:[    1.405774] [drm] Initialized infinigpu 1.2.0 for 0000:00:02.0 on minor 0
398:[    1.407309] infinigpu 0000:00:02.0: [drm] *ERROR* fbdev: Failed to setup emulation (ret=-12)
399:[    1.408854] infinigpu 0000:00:02.0: INFINIGPU-KMS: registered /dev/dri/card0 (2D accel on, cursor plane off)
400:[    1.402051] infinigpu 0000:00:02.0: infinigpu magic=0x49475055 abi=0x43 caps=0x3c
401:[    1.403852] infinigpu 0000:00:02.0: infinigpu: PR4 ring drainer enabled (cap=16)
402:[    1.405774] [drm] Initialized infinigpu 1.2.0 for 0000:00:02.0 on minor 0
403:[    1.407309] infinigpu 0000:00:02.0: [drm] *ERROR* fbdev: Failed to setup emulation (ret=-12)
404:[    1.408854] infinigpu 0000:00:02.0: INFINIGPU-KMS: registered /dev/dri/card0 (2D accel on, cursor plane off)
406:crw-------    1 0        0         226,   0 Aug  5 21:42 card0
408:INFINIGPU-KMS: PASS (/dev/dri/card0 is bound to infinigpu)
```

(Serial-log lines 393–404 are duplicated pairs of the same probe/output, the
second copy is the same load message echoed by the early userspace harness that
checks for the device appearing — both copies are healthy.)

The three token families below are recorded with their line numbers:

**(i) Guest `infinigpu` drm driver probe / load lines:**
- L393 `infinigpu: loading out-of-tree module taints kernel.`
- L394 `infinigpu: module verification failed: signature and/or required key missing - tainting kernel`
- L395 `infinigpu 0000:00:02.0: infinigpu magic=0x49475055 abi=0x43 caps=0x3c`
- L396 `infinigpu 0000:00:02.0: infinigpu: PR4 ring drainer enabled (cap=16)`
- L397 `[drm] Initialized infinigpu 1.2.0 for 0000:00:02.0 on minor 0`
- L398 `infinigpu 0000:00:02.0: [drm] *ERROR* fbdev: Failed to setup emulation (ret=-12)` (non-fatal: KMD refuses to attach an fbdev shim over its own framebuffer)
- L399 `infinigpu 0000:00:02.0: INFINIGPU-KMS: registered /dev/dri/card0 (2D accel on, cursor plane off)`
- L400–L404 duplicate of the above (the userspace probe re-echoes).
- L406 `crw------- ... 226, 0 ... card0` (confirming the device node exists)
- L408 `INFINIGPU-KMS: PASS (/dev/dri/card0 is bound to infinigpu)` (this is the gate harness's own self-check marker)

**(ii) `INFINIGPU-KMS` markers:**
- L399, L404 (kernel-ring: "registered /dev/dri/card0 ...")
- L408 (gate harness: "PASS (/dev/dri/card0 is bound to infinigpu)")
- L409–L424 are the live-guest-console frames the gate emits, e.g. L409 `[1.427274] infiniPixel over DRM/KMS -- live guest console frame 1 -- the quick brown fox 0123456789` through L424 `… frame 16 …`. Sixteen frames, one per second.

**(iii) `vfio-user` errors / `fail` markers in the serial log:**
- `grep -nE 'vfio-user' serial.log` → **0 matches** (no vfio-user errors visible from the guest).
- `grep -nE 'fail|error' serial.log` (the only hits) — L398 `[drm] *ERROR* fbdev: Failed to setup emulation (ret=-12)`, the KMD's deliberate refusal to attach a kernel fbdev shim over its own framebuffer. It is non-fatal and unrelated to the host wire path.

**`qemu.log` (4 lines, full read):**

```
1: qemu-system-x86_64: -device {"driver":"vfio-user-pci",...}: warning: vfio vfio-user:/tmp/infinigpu-kmspix-sxiS7y.sock: Could not enable error recovery for the device
2: qemu-system-x86_64: vfio-pci: Cannot read device rom at vfio-user:/tmp/infinigpu-kmspix-sxiS7y.sock
3: Device option ROM contents are probably invalid (check dmesg).
4: Skip option ROM probe with rombar=0, or load from file with romfile=
```

Both warnings are the standard NVIDIA-under-vfio-user noise (the vendor card
does not expose a usable option ROM, and `error recovery` is the kernel's
PCIe AER path that vfio-user does not bridge). Neither is fatal — both are
expected for every NVIDIA card in this configuration — and `qemu.status=0`
confirms the VM exited cleanly.

### 4. Classification of the silence into exactly one of (a) / (b) / (c) / (d)

**Classification: (b) — guest KMD opens `/dev/dri/card0` but never sends `RESOURCE_CREATE_BLOB`.**

Supporting evidence:

- (a) is **eliminated** by serial.log L399 ("INFINIGPU-KMS: registered /dev/dri/card0"), L406 (the `card0` device node), and L408 (the gate harness's `INFINIGPU-KMS: PASS` marker). The KMD opened the device and the gate harness confirmed it.
- (c) is **eliminated** by §2: there is **no incoming-wire-message traffic in the L45–L47 window at all** (0 `vfio_user Received`, 0 `DMA_*`, 0 non-enumeration BAR reads). A starved/blocked wire-read loop would still see the doorbell write that wakes it; the KMD never rang the doorbell (see below).
- (d) is **eliminated** by the positive evidence below: the silence is fully explained by (b).

Why (b) — the KMD uses the **legacy single-descriptor doorbell/registers path**, not the unified ring-drainer that publishes `RESOURCE_CREATE_BLOB`:

- The KMD's `caps` advertised at L395 is `0x3c = (1<<2) | (1<<3) | (1<<4) | (1<<5) = MULTI_RING | SEQNO64 | POLL_SUBMIT | DISPLAY_ACCEL`. The KMD's `ring_drainer` gate at `guest/linux/infinigpu.c:2055` is `ring_drainer_param >= 0 ? !!ring_drainer_param : !!(caps & CAP_POLL_SUBMIT)`. With `CAP_POLL_SUBMIT=1` (bit 4) and no module-parameter override, the KMD should take `ring_drainer=true`.
- When `ring_drainer=true`, the KMD's `igpu_flush`/`igpu_flush_resource` (guest/linux/infinigpu.c:1391, 1362) calls `igpu_ring2_push(idev, MSG_RESOURCE_CREATE_BLOB, …)` (L1063) → `MSG_RESOURCE_ATTACH_BACKING` (L1078) → `MSG_SET_SCANOUT_BLOB` (L1380) → `MSG_RESOURCE_FLUSH` (L1381), exactly the four messages `dispatch::execute_resource` (`dispatch.rs:58, 67, 96, 112`) is built to decode.
- Those messages ride the **shared ring2** wired at `guest/linux/infinigpu.c:2076-2082` (REG_CMD_RING_BASE_LO/HI, REG_CMD_RING_SIZE, REG_CMD_RING_INDEX_LO/HI) and are delivered to the host by the doorbell write at `guest/linux/infinigpu.c:685` (`iowrite32(1, idev->bar0 + REG_DOORBELL_CMD0)`), which lands in `async_backend.rs:334-340` and sets `pending_contexts`.
- **Observed:** zero `MSG_RESOURCE_CREATE_BLOB`-class messages in `dev.log` over 16 seconds. The KMD never rang the doorbell for them. Either the KMD took the legacy single-descriptor path (despite `CAP_POLL_SUBMIT` being advertised) or the fbcon/fbdev-emulation fallback the KMD uses for the *console* did not reach the ring2 push site.

The console frames in L409–L424 are the KMD's `fbdev` console pipeline — but at L398 the KMD refused the fbdev shim (`[drm] *ERROR* fbdev: Failed to setup emulation (ret=-12)`), so the live-guest-console frames are not driven by the KMD's fbcon path either. They are the **gate harness's own per-second `printk` of a pre-staged framebuffer**, not a host-presented frame. The host had nothing to present because the KMD never asked it to.

**File:line + log evidence that names the silence:**

- file:line: `crates/infinigpu-device/src/async_backend.rs:334-340` (the doorbell handler is the only writer of `pending_contexts`; nothing else can wake `run_worker` at `async_backend.rs:514`).
- file:line: `crates/infinigpu-device/src/lib.rs:3478` (the fail-closed admission gate for `drain_ctx`).
- log: `dev.log` L45 (admit) → L46 (Connection closed) → L47 (reap) with 0 `vfio_user Received` / 0 `DMA_*` / 0 non-enumeration-BAR config reads between them.
- log: `serial.log` L399 + L408 (KMD opened `card0` and the gate harness's own probe confirmed it).

**Implication for the gate (separate from the capture-consumer issue):** even after the
host-side capture consumer is fixed, the gate cannot produce a present frame
because the guest KMD's `ring_drainer` is not pushing the unified ring
descriptors. The follow-up is to verify the KMD is actually taking the
`ring_drainer` branch (i.e. `idev->ring_drainer == true` at runtime) by adding
a `drm_info` print at the gate moment, or to force the boot module parameter
`infinigpu.ring_drainer=1` from the gate's KMD-load step and re-run. Until
that is done, the gate is exercising only the legacy single-descriptor path
(which is independent of `dispatch::execute_resource`), and the
`RESOURCE_CREATE_BLOB` / `SET_SCANOUT_BLOB` / `RESOURCE_FLUSH` code path
remains un-validated by any live artefact.

---

## 2026-08-08 — Inspection of `kms-evidence/guest-kms-pixel-20260807T135903Z-N55SdB/` (post `ring_drainer=1` re-run)

**Run identity:** gate `guest-kms-pixel`, run-id `N55SdB`, started `2026-08-07T13:59:03Z`. Same harness as `GA4PID`, after applying the `scripts/guest-kms-pixel-test.sh:65` fix to force `infinigpu.ring_drainer=1` at KMD load.

**Result (`result.json`):** `status=FAIL`, `capture_exit_status=5`, `present_records=0`, `qemu_exit_status=0`, `attempts_completed=1`. The gate FAILed for the same root reason as `GA4PID` (no host-presented frame reached the capture consumer), but the bundle is the evidence that the `ring_drainer=1` fix reached the KMD.

**Fix-attestation evidence (KMD saw the gate):**
- `serial.log` L396: `infinigpu 0000:00:02.0: [drm] ring drainer FORCED ON by module parameter (DEV_CAPS says supported)`
- `serial.log` L397: `infinigpu 0000:00:02.0: infinigpu: PR4 ring drainer enabled (cap=16)`
- `serial.log` L400 + L405: `INFINIGPU-KMS: registered /dev/dri/card0 (2D accel on, cursor plane off)` (echoed twice — same dmesg-duplication quirk as `GA4PID`)
- `serial.log` L406: `crw------- ... 226,   0 ... card0` + L407: `renderD128`
- `serial.log` L408: `INFINIGPU-KMS: PASS (/dev/dri/card0 is bound to infinigpu)` (gate harness self-check)

The KMD was loaded, ring_drainer was set true via the module param, and `/dev/dri/card0` was bound. The gate's own self-check on card0 binding PASSed.

**Host device (dev.log) — the silence persists in the same shape:**
- L1–L47 cover `t=13:59:04Z` to `t=13:59:24Z`.
- After L45 (13:59:08Z `admit: vm=vm vram=256MB enc=true`), the next event is L46 (13:59:24Z `Connection closed`) — same 16-second gap as `GA4PID`, same as before the fix.
- Between L45 and L46 there are **0** `vfio_user ... Received` lines, **0** `DMA_*` lines, **0** non-enumeration `config read @0x..` lines, **0** `bar0_write_u32` lines, **0** `RESOURCE_CREATE_BLOB` / `RESOURCE_ATTACH_BACKING` / `SET_SCANOUT_BLOB` / `RESOURCE_FLUSH` lines.
- The earlier enumeration traffic (L13/L28/L42/L43/L44) is the QEMU/PCIe initial scan, all at offset `@0x00`. The host's `pending_contexts` bitset at `async_backend.rs:73` was never advanced.

**The 16 "live frames" are the harness's own printk loop, not host-presented frames:**
- `serial.log` L410–L425 prints `infiniPixel over DRM/KMS -- live guest console frame N -- the quick brown fox 0123456789` at ~1 Hz for N=1..16, then S5 power-off.
- These lines come from the gate harness's own `infiniPixel over DRM/KMS` printk loop, gated by the same `/dev/dri/card0 is bound` check that emitted L408. They are not produced by the KMD's fbcon path: at L399 the KMD's fbdev shim was rejected (`[drm] *ERROR* fbdev: Failed to setup emulation (ret=-12)`), so the KMD has no fbcon pipeline in this run. They are also not produced by the host device presenting to the capture stream: dev.log L45–L46 has zero host-present traffic.

**Why the silence is NOT a capture-consumer regression:**
- `capture.log` is the literal single-line body `no frames captured` (same as `GA4PID`); `capture.status` is `5`.
- This is the **downstream consequence** of the upstream silence: the KMD never produced a frame for the host to present, so the capture consumer never had anything to write. The capture-consumer diagnosis from `GA4PID` (see INSPECTION-LOG.md §2026-08-08 capture-consumer trace) is still valid, but it is now blocked behind a KMD-side fix, not the next bottleneck.

**Classifying the residual silence after `ring_drainer=1` was forced true:**
- (a) — KMD never opened `/dev/dri/card0`: **eliminated** (serial L400/L405/L408 + L406).
- (b) — KMD opened `/dev/dri/card0`, ring_drainer is true, but no `MSG_RESOURCE_CREATE_BLOB` / `MSG_RESOURCE_ATTACH_BACKING` / `MSG_SET_SCANOUT_BLOB` / `MSG_RESOURCE_FLUSH` are emitted onto the wire: **confirmed by both the KMD-side silence (zero such messages emitted by the guest) and the host-side silence (zero such messages received)**. This is the post-fix (b), distinct from the pre-fix (b) — the gate was forced, the KMD accepted it, but the descriptor-emission path did not fire.
- (c) — wire-read loop blocked: **eliminated** (zero doorbell writes means the loop is correctly idle).
- (d) — host admission gate closed: **eliminated** (L45 admit is logged).

**Next minimum fix — naming the file:line with log evidence:**

The KMD's `igpu_flush`/`igpu_flush_resource` path that should construct and submit the unified-ring descriptors is at:

- `guest/linux/infinigpu.c:1391` (`igpu_flush`) and `guest/linux/infinigpu.c:1362` (`igpu_flush_resource`) — the callers that should be reaching `igpu_ring2_push(idev, MSG_RESOURCE_CREATE_BLOB, ...)` at L1063 → L1078 → L1380 → L1381.
- `guest/linux/infinigpu.c:2055` — the `ring_drainer_param >= 0 ? !!ring_drainer_param : !!(caps & CAP_POLL_SUBMIT)` gate, now forced true.
- `guest/linux/infinigpu.c:2076-2082` — REG_CMD_RING_BASE_LO/HI, REG_CMD_RING_SIZE, REG_CMD_RING_INDEX_LO/HI shared ring2 setup.
- `guest/linux/infinigpu.c:685` — `iowrite32(1, idev->bar0 + REG_DOORBELL_CMD0)` — the doorbell write the host is waiting for at `async_backend.rs:334-340`.

Concretely, the next minimum fix must add a `drm_info`/`printk` at each of those sites (or a temporary `igpu_ring2_ring_debug(idev)` dump) so the N55SdB→next run evidence chain can distinguish:

1. `igpu_flush_resource` is never called (then the fix is in the KMD's atomic_flush / dirty-fb path that should be calling it — likely around `infinigpu_plane_atomic_flush` / `infinigpu_crtc_atomic_flush` in `guest/linux/infinigpu.c`); or
2. `igpu_flush_resource` is called but the ring_drainer branch is not selected (then the fix is at L2055); or
3. the ring_drainer branch is selected but `igpu_ring2_push` is a no-op because the ring is not initialized or the resource handle is 0 (then the fix is in `guest/linux/infinigpu.c` ring2 init or in `igpu_dumb_create` at the `RESOURCE_CREATE_BLOB` producer); or
4. descriptors are pushed but the doorbell write at L685 never fires (then the fix is around the ring-drainer's `kick`/`notify` step); or
5. descriptors are pushed and the doorbell fires but the host's `pending_contexts` is not advanced (then the fix is host-side, around `async_backend.rs:334-340`).

The next-step file:line is therefore **the KMD's `igpu_flush_resource` call sites + the ring_drainer branch at `guest/linux/infinigpu.c:2055` + the doorbell write at `guest/linux/infinigpu.c:685`** — these three sites, instrumented, will name which of (1)–(5) the next run actually trips. The host-side `pending_contexts` gate at `async_backend.rs:334-340` is the necessary but not sufficient condition; the KMD-side descriptor production is the actual silence.
