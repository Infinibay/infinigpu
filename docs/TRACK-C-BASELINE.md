# Track C — Baseline Inspection (infiniPixel v1 = NVENC + infiniPixel protocol)

> **Stage:** Establish baselines for the two parallel tracks (A: zink/KMS scanout;
> C: infinigpu-pixel v1). This file covers Track C only. Track A lives in
> `docs/TRACK-A-BASELINE.md`.
>
> **Outcome of this baseline:** Track C has an observed scaffold and a v1 scope
> grounded in research / ADR for the next Stage.
>
> **Scope source:** infiniPixel is **not** one of the 13 numbered items in
> `docs/DESKTOP-ACCELERATION-ROADMAP.md`. The exit condition for v1 comes from
> ADR 0009 (`docs/decisions/0009-infinipixel-remote-protocol.md`, status
> **accepted** 2026-07-16) and research doc 18
> (`docs/research/18-remote-protocol-display-datapath.md`).

---

## 1. ADR 0009 / research doc 18 — what v1 demands (quoted)

From `docs/decisions/0009-infinipixel-remote-protocol.md` ("Decision" block,
L17–19):

> **Build "infiniPixel" — a purpose-built, perceptually-driven, low-latency
> display datapath that replaces SPICE's GPU display path** (SPICE retained as
> a fallback rung and, short-term, for peripheral channels). Target
> **~14–22 ms LAN motion-to-photon** (vs SPICE's readback + CPU-encode + TCP).

From the same ADR ("Codec & encode", L21–29):

> **NVENC HEVC primary, H.264 universal fallback.** **GA102/Ampere cannot
> encode AV1** (Ada+ only) — so codec is **negotiated per session**;
> AV1 where the host GPU supports it (Ada NVENC, or RADV Vulkan-Video).
> Cross-vendor path = **Vulkan Video** (ADR 0008).
> **Ultra-low-latency config:** infinite GOP / IPPPP / no B-frames /
> no look-ahead / delay=0; **intra-refresh (GDR)** instead of periodic IDR
> (no keyframe bitrate spikes — the top VDI knob); single-frame-VBV CBR;
> **slice-based** (reportSliceOffsets) to pipeline packetization and bound
> loss to one slice. Feed `VkImage → cuImportExternalMemory → NVENC`
> (or Vulkan Video, same VkDevice) — the frame never leaves the GPU.
> ~1–3 ms encode on Ampere.

From the same ADR ("Damage-aware hybrid", L31–38) and ("Transport &
client", L60–70):

> **WebTransport (HTTP/3/QUIC)** — ships in 2026 browsers; unreliable
> **datagrams** (video slices + RTT-adaptive Reed-Solomon FEC on Wi-Fi/WAN,
> deadline-bounded selective retransmit on LAN) + reliable **streams**
> (UI tiles / input / control, no cross-stream HoL). **Mandatory
> WebSocket/TCP fallback** (WebTransport is still a WG draft; also for
> HTTP/3-blocking proxies).
> **Client:** browser **WebCodecs** (`optimizeForLatency`, HW decode,
> 1-in-1-out) → WebGL; composites the tile-cache layer + cropped video +
> local cursor sprite; low-latency **Opus** audio.

Research doc 18 verdict (`docs/research/18-remote-protocol-display-datapath.md`,
L14–23) restates the budget and pins the AV1 correction:

> Build **infiniPixel**: NVENC **HEVC** (H.264 fallback) in an infinite-GOP,
> intra-refresh, slice-pipelined ULL configuration, wrapped in a
> **damage-aware hybrid** that sends static UI as reliable near-lossless
> tiles and dynamic regions as a video stream, over **WebTransport
> (HTTP/3/QUIC)** — unreliable datagrams for video slices, reliable streams
> for tiles/input/control — decoded in the browser with **WebCodecs** and
> composited on a WebGL canvas. This lands a **~14–22 ms LAN motion-to-photon**
> display-datapath budget versus SPICE's readback+CPU-encode+TCP path, and
> drops an **idle desktop from megabits to near-zero**.
> AV1 is *not* on the table for encode on our hardware — GA102 Ampere NVENC
> does **H.264 and HEVC only**.

The v1 wire envelope (datagram frame = `{vm_id, frame_seq, slice_idx,
slice_count, fec_group_id, flags(refresh|region_id), pts_us}` + HEVC/H.264
slice NAL; tile reliable stream = `{region_id, rect(x,y,w,h),
codec(raw|deflate|intra), seq, pts_us}` + payload; K data + M parity FEC)
is documented in ADR §"Codec & encode" and doc 18 §3 ("Datagram framing").

> **Note:** the v1 envelope above is **specification only**. The transport
> currently shipping is **not** that envelope — the shipped envelope is the
> v0 32-byte frame header at `crates/infinigpu-pixel/src/lib.rs:46–52`
> (`MAGIC=0x49504958`, `HEADER_LEN=32`, `VERSION=1`), with a 36-byte
> `XIPL` plane-sideband header (`MAGIC=0x4C504958`) for cursor routing. The
> v1 transport and framing are the **gap**, not the v0 transport; the rest of
> this baseline identifies where that gap sits in the code.

---

## 2. Where the infiniPixel code skeleton lives today (host + client)

### 2a. Host side — `crates/infinigpu-pixel/`

| File | Role | Stub / Implemented |
|---|---|---|
| `crates/infinigpu-pixel/src/lib.rs` (146,847 B) | v0 crate root: own framing (`proto::MAGIC = 0x4950_4958` at L49, `HEADER_LEN = 32` at L51, `VERSION = 1` at L52), `proto::codec::H264 = 1` / `HEVC = 2` / `AV1 = 3` (reserved, **not wired**, L54–64), `AuSplitter` for Annex-B NAL framing, `Encoder` struct (L453), `EncoderConfig` with `intra_refresh: bool` knob (L506–532), WebSocket server (`infiniPixel client connected` at L1275, L1307), `INFINIPIXEL_CLIENT_QUEUE` / `INFINIPIXEL_IDR_SECS` knobs (L863–890). | Implemented (v0 round-trip) |
| `crates/infinigpu-pixel/src/nvenc.rs` (21,619 B) | Linux-only `DirectNvencEncoder` (no `#[cfg(target_os = "linux")]` literal gate at top, but the file imports `moq_nvenc::sys::nvEncodeAPI` which is the NVENC FFI binding — **non-Linux build will not compile this module**); `INPUT_QUEUE_DEPTH = 2` (L30), `OUTPUT_QUEUE_DEPTH = 4` (L33), `cudarc::driver::CudaContext` (L16), `moq_nvenc::{EncodePictureParams, Encoder, EncoderInitParams, ErrorKind}` (L23), `InvalidInput` rejection of intra-refresh (L56). | Implemented (H.264/HEVC NVENC only) |
| `crates/infinigpu-pixel/src/bin/pixel_demo.rs` (3,958 B) | Stand-alone demo: encode animated test pattern → frame in owned protocol → serve over WebSocket. CLI flag `--width/--height/--fps/--port` + log line `infiniPixel: {w}x{h} @ {fps}fps, {bitrate} kbps {codec_name}` (L63). | Implemented (v0 demo) |

### 2b. Host side — `crates/infinigpu-hal/`

| File | Role | Stub / Implemented |
|---|---|---|
| `crates/infinigpu-hal/src/lib.rs` (11,586 B) | Vendor-agnostic HAL. **`MediaEncoder` trait at L150** (`caps`, `submit_bgra`, `poll_access_unit`, `request_keyframe` — the four ops that "carry the operations" so a second vendor can plug in as a backend). `impl MediaEncoder for VaapiLike` at L200. **Not** used by `infinigpu-pixel` today (the pixel crate reaches NVENC directly via `moq_nvenc`, not via the trait). | Trait PRESENT, second-backend ABSE NT (pixel crate bypasses it) |

### 2c. Client side — `client/`

| File | Role | Stub / Implemented |
|---|---|---|
| `client/infinipixel.html` (14,601 B, 311 lines) | The **only** file under `infinigpu/client/`. v0 browser viewer: WebSocket → own 32-byte frame header → WebCodecs H.264 decode → 2D canvas, with the 36-byte `XIPL` plane sideband routed to a separate cursor overlay (L60–67, L143–162). `MAX_DECODE_QUEUE = 6`, decoder-resync on `frame_seq` going backwards, intra-refresh / GDR not modelled (the client just trusts `flags & 1` for keyframes). | Implemented (v0 H.264/WebCodecs/WebSocket only) |

> **Absent in this repo:** `infinigpu-viewer` (the native viewer referenced
> by the pixel demo's log line at `pixel_demo.rs:66` and by the ADR §"Transport
> & client") is **not present** in `infinigpu/client/`. The browser viewer
> `client/infinipixel.html` is the only shipping client.

---

## 3. Where the v1 work lands — touchpoints

The v1 delta over the v0 round-trip is concentrated in four code regions. The
table below maps each v1 surface to the file/function that has to change, and
states whether today's code is *trait/backbone present*, *implemented*, or
*absent*.

| v1 surface (from ADR 0009) | Touchpoint | Present? | Status |
|---|---|---|---|
| **Encoder trait / second backend** | `crates/infinigpu-hal/src/lib.rs:150` `MediaEncoder` trait | **PRESENT** | Trait exists with the four ops; `impl MediaEncoder for VaapiLike` at L200 is a stub for the cross-vendor goal. **`infinigpu-pixel` does NOT use this trait today** — it talks to NVENC directly via `moq_nvenc`. |
| **NVENC HW backend (H.264 / HEVC)** | `crates/infinigpu-pixel/src/nvenc.rs:1–33` (`DirectNvencEncoder`, `INPUT_QUEUE_DEPTH=2`, `OUTPUT_QUEUE_DEPTH=4`) | **PRESENT (Linux only)** | `cudarc::CudaContext` + `moq_nvenc::Encoder`; `EncoderInitParams` / `EncodePictureParams` cover HEVC + H.264 NVENC. Builds only on Linux because the FFI is the NVENC binding. |
| **NVENC GDR (intra-refresh)** | `crates/infinigpu-pixel/src/lib.rs:485-532` (`EncoderConfig::intra_refresh: bool`, default `false` at L511); `crates/infinigpu-pixel/src/nvenc.rs:54-58` (rejection, **unreachable at HEAD** — see footnote<sup>[†](#gdr-footnote)</sup>) | **PRESENT-AND-SHIPPED (ffmpeg path)** + **ASPIRATIONAL (DirectNvencEncoder, not in build)** | The shipping encoder is the ffmpeg-child fallback at `Encoder::spawn` (lib.rs:517) — `ffmpeg_args` at lib.rs:566 / 609-614 already appends `-intra-refresh 1 -g <gop>` to argv when `cfg.intra_refresh` is on; the CLI flag `--intra-refresh` is already wired at `bin/pixel_demo.rs:17,36,47`. The hardware NVENC backend (`DirectNvencEncoder` at `crates/infinigpu-pixel/src/nvenc.rs`, with `apply_low_latency_config` at nvenc.rs:373, hardcoded `set_enableIntraRefresh(0)` at nvenc.rs:416/429) is **not in the build**: see footnote. v0 keeps `INFINIPIXEL_IDR_SECS` (lib.rs:890) as a no-op fallback that the ffmpeg path ignores when intra-refresh is on. |
| **AV1 codec** | `crates/infinigpu-pixel/src/lib.rs:54–64` `proto::codec::AV1 = 3` (reserved) | **RESERVED-BLOCKED** | Codec id reserved (L57); the doc-comment names the two blockers — OBU framing (not Annex-B / not the existing `AuSplitter`) and Ada+ NVENC. **The A5000 is Ampere decode-only for AV1**, so this can't be HW-validated on the project GPU. v1 stays HEVC/H.264. |
| **Damage-aware hybrid (UI tile lane + video lane)** | host: `crates/infinigpu-device/src/lib.rs:4983`, `5356`, `5633` (the device-side "Feed one presented frame to the infiniPixel stream" glue); client: `client/infinipixel.html:53` (a single canvas, no separate tile layer / no WebGL composite / no crop-and-overlay) | **ABSENT** | The device-side damage map exists (ADR 0007, research doc 17), but `infinigpu-pixel` does not split UI tiles vs dynamic regions today. The viewer has no tile cache. The "near-lossless dirty-rect tiles" reliable stream and the cropped dynamic-region video datagrams are both absent. |
| **WebTransport / QUIC transport** | (no workspace location) | **ABSENT** | `rg -e 'web_transport\|quinn\|quic'` against the repo returns **zero** hits in `Cargo.toml` / source. `moq-nvenc` is the **NVENC FFI binding** (the name suggests MoQ but the crate is the NVENC wrapper, not a transport). The shipped transport is plain WebSocket (`crates/infinigpu-device/src/lib.rs:2910`, `2930`). |
| **WebCodecs → WebGL composite** | `client/infinipixel.html:73–74` (2D `canvas.getContext('2d')`) | **ABSENT** | Decode path is correct (WebCodecs `optimizeForLatency`, hardware-accelerated, 1-in-1-out), but the composite is a **2D** `drawImage`, not a WebGL shader. The local-HW-cursor sprite, foveal-first refine, and tile-layer blits are not there. |
| **Client-side input forwarding** | (no workspace location) | **ABSENT** | The viewer header explicitly calls itself a "VIEW-ONLY client (it never forwards input)" (`infinipixel.html:82–86`). The virtio-input / infiniservice channel that the ADR §"Peripheral channels" calls for is **not** in `client/infinipixel.html` and **not** referenced anywhere else in `infinigpu/client/`. |
| **Perceptual layer (saliency field, QP-map, foveation)** | (no workspace location) | **ABSENT** | No GPU-resident saliency field, no `NV_ENC_QP_MAP_DELTA`, no `qpMapMode`. ADR 0009 §"Perceptual / HVS layer" items 3–4 are unimplemented. |
| **Per-session codec negotiation + HEVC HW-decoder probe** | (no workspace location) | **ABSENT** | The browser advertises HEVC support in WebCodecs (`VideoDecoder.isConfigSupported`) but no negotiation handshake exists — the demo hard-codes H.264 (`pixel_demo.rs:63` log line shows `codec_name` but the wiring is a single codec). |
| **Adaptive control loop (network + host-capacity + persona)** | (no workspace location) | **ABSENT** | No RTT measurement, no `qpMap` delta writer, no `ADR-0007` capacity-ledger feedback. The PID-style join the ADR §"Adaptive control loop" describes is unwritten. |

> **v0 portable fallback (NOT in scope for v1 but worth flagging):** the
> `Encoder` struct in `crates/infinigpu-pixel/src/lib.rs:444–452` is the
> ffmpeg-child backend (`h264_nvenc` / `hevc_nvenc`) that does not need the
> `moq_nvenc` FFI. It is kept as the non-Linux / no-`moq_nvenc`-build path.
> ADR 0009 §"Peripheral channels" calls this out as the
> `infiniPixel(HW) → software-x264 → SPICE` fallback ladder.

<sup id="gdr-footnote">†</sup> **Why `nvenc.rs` is dead code at HEAD.** The file
`crates/infinigpu-pixel/src/nvenc.rs` (536 lines, contains `DirectNvencEncoder`)
exists in the workspace but **is not compiled**: `crates/infinigpu-pixel/src/lib.rs`
does not declare `mod nvenc;`, does not reference `DirectNvencEncoder`, and
`crates/infinigpu-pixel/Cargo.toml` has zero `cudarc` / `moq-nvenc` deps
(`grep -E 'cudarc|moq.nvenc|nvenc' Cargo.toml` returns empty). The
"EXPOSED-BUT-REJECTED" tag this row carried in the previous version of
this baseline was a **phantom**: the `InvalidInput` rejection at `nvenc.rs:56`
is unreachable because the function that carries it is not linked into the
crate. `git log --all -- crates/infinigpu-pixel/src/nvenc.rs` returns no
commits — the file has never been tracked. The shipping v0 encoder is
`Encoder::spawn` (the ffmpeg-child fallback at lib.rs:517), which already
supports intra-refresh end-to-end via lib.rs:609-614. The row's previous
"rejected by `DirectNvencEncoder::spawn` at nvenc.rs:56" summary was correct
**as of the file's content**, but the rejection cannot fire because the file
is not in the build. See `docs/research/33-tracker-c-v1-gdr-audit.md` for
the full evidence base and the Option Y follow-up audit (~50 lines) that
would wire `DirectNvencEncoder` into the build behind a
`feature = "hardware-nvenc"` flag — currently out of scope because the
ffmpeg path already ships intra-refresh.

---

## 4. Current disabling mechanism — what keeps v1 off

There is **no build flag** and **no environment switch** in the workspace
that disables the v1 surfaces. v1 is simply **not implemented**: the v0
round-trip is what ships, and v1 (WebTransport / GDR / damage-hybrid /
WebGL composite / perceptual layer / adaptive loop) is an empty set of code
regions as enumerated in §3.

Concretely:

- The pixel crate compiles the v0 envelope and the v0 WebSocket transport.
  There is no `cfg(feature = "v1")` or `--features transport-webtransport`
  toggle. v1 code has to be **added**, not uncommented.
- The `client/infinipixel.html` viewer is the only file under
  `infinigpu/client/`. There is no separate v1 viewer, no feature flag, and
  no alternate HTML to swap in. v1 viewing surfaces (WebGL composite, tile
  cache, input forwarding) are net-new work in this single file (or its
  replacement).
- `crates/infinigpu-pixel/src/bin/pixel_demo.rs` runs the v0 loop
  (`cargo run -p infinigpu-pixel --bin infinigpu-pixel-demo`). It does not
  accept a transport or codec-mode flag that would gate v1.

The "disable mechanism" is therefore **organisational, not technical**: v1
work is gated by the absence of code, not by an `.off` switch in the guest
or a build flag in the pixel crate. The next Stage that pursues v1 starts by
**adding** code into the touchpoints in §3, not by re-enabling something.

---

## 5. End-to-end harness — `scripts/infinipixel-test.sh`

| Field | Value |
|---|---|
| Path | `infinigpu/scripts/infinipixel-test.sh` (4,124 B, 80 lines, mtime 2025-06-13) |
| Build step | `cargo build -q -p infinigpu-pixel` → `target/debug/infinigpu-pixel-demo` |
| Run step | `infinigpu-pixel-demo --width 960 --height 540 --fps 30 --port 8091` (defaults overridable via `W`/`H`/`FPS`/`PORT`) |
| Client step | A small **Node.js** (≥ 21, for global `WebSocket`) client is generated in a `mktemp -d` workspace; it parses the v0 32-byte frame header (`MAGIC = 0x49504958`, header dims, keyframe flag, NAL body at offset 32) and writes N access units to a `.h264` file (L31–53). |
| Verification step | `ffprobe -v error -select_streams v:0 -show_entries stream=width,height` on the collected stream → checks dims match `W×H`. `ffmpeg -f h264 -i stream.h264 -vf 'select=eq(n\,20)' -frames:v 1 /tmp/infinipixel-frame.png` → writes a viewable PNG (L63–65). |
| PASS gate | `DIMS == W×H && CLIENT_KF >= 1 && NF >= 1 && CLIENT_DIMS == W×H` → prints `PASS: infiniPixel streamed valid H.264 over its own protocol/WebSocket.` |
| Headless? | **Yes.** No browser, no GPU display; `node` + `ffmpeg` are the only runtime deps (L14–15). |

> **Scope honesty:** today `infinipixel-test.sh` validates **v0 only**.
> It proves: (a) NVENC H.264 encodes at the requested dims + fps; (b) the
> owned 32-byte frame header parses correctly off a real WebSocket;
> (c) the collected NAL stream is a valid, decodable H.264 stream; (d)
> ffmpeg can decode a frame from the captured bytes. It does **not** validate
> WebTransport, the damage-aware hybrid, HEVC, GDR, the tile-cache lane,
> the WebGL composite, or input forwarding — those are all post-v0 surfaces.
> Renaming this script as the v1 gate without extending its assertions would
> create a false-positive; the next Stage must add v1 checks **before**
> re-purposing it as the v1 harness, or it must add a parallel
> `infinipixel-v1-test.sh` that exercises WebTransport + HEVC + tile-cache.

---

## 6. Summary — starting point for the next Stage

- **What v1 demands (per ADR 0009 / doc 18):** WebTransport (HTTP/3/QUIC)
  with unreliable datagrams for video slices + reliable streams for UI tiles
  / input / control; damage-aware hybrid (UI tiles vs dynamic regions);
  NVENC HEVC primary / H.264 fallback with infinite-GOP / IPPPP / GDR
  intra-refresh / single-frame-VBV CBR / slice-pipelined; per-block QP
  maps; on-GPU feed (`VkImage → cuImportExternalMemory → NVENC`, zero
  readback); browser WebCodecs → WebGL composite + local HW-cursor sprite +
  Opus audio; ~14–22 ms LAN motion-to-photon target; idle desktop ⇒
  near-zero bandwidth.
- **What is already in the repo (the v0 round-trip):**
  - Host encoder trait at `crates/infinigpu-hal/src/lib.rs:150` (`MediaEncoder`,
    `VaapiLike` stub at L200) — PRESENT but **bypassed** by `infinigpu-pixel`
    (the pixel crate talks NVENC via `moq_nvenc` directly).
  - `DirectNvencEncoder` at `crates/infinigpu-pixel/src/nvenc.rs`
    (Linux-only, `cudarc::CudaContext`, `INPUT_QUEUE_DEPTH=2`,
    `OUTPUT_QUEUE_DEPTH=4`) — PRESENT.
  - `EncoderConfig::intra_refresh: bool` at `crates/infinigpu-pixel/src/lib.rs:499`
    (default `false` at L511) — **PRESENT-AND-SHIPPED on the ffmpeg path**
    (lib.rs:609-614 appends `-intra-refresh 1 -g <gop>` when on). The
    hardware NVENC backend `DirectNvencEncoder::spawn` at
    `crates/infinigpu-pixel/src/nvenc.rs:54-58` rejects the flag with
    `io::ErrorKind::InvalidInput`, but **that rejection is unreachable at
    HEAD** — `nvenc.rs` is not declared `mod` in `lib.rs` and
    `Cargo.toml` has zero `cudarc` / `moq-nvenc` deps; the file lives in
    the workspace as dead code. v0 falls back to periodic IDRs
    (`INFINIPIXEL_IDR_SECS`, lib.rs:890) when the ffmpeg intra-refresh
    flag is off.
  - v0 wire envelope at `crates/infinigpu-pixel/src/lib.rs:46–52`
    (`MAGIC=0x4950_4958`, `HEADER_LEN=32`, `VERSION=1`) + `proto::codec`
    (`H264=1`, `HEVC=2`, `AV1=3` **reserved at L57, blocked by OBU framing
    + Ada+ NVENC**).
  - v0 client `client/infinipixel.html` (WebSocket → WebCodecs H.264 → 2D
    canvas, with the 36-byte `XIPL` plane-sideband cursor overlay).
  - v0 ffmpeg-child fallback at `crates/infinigpu-pixel/src/lib.rs:444–452`.
- **What is absent (the v1 gap):**
  WebTransport transport (zero `web_transport`/`quinn`/`quic` deps in
  `Cargo.toml`); damage-aware hybrid (no tile-cache lane in
  `infinigpu-pixel`, no tile layer in `infinipixel.html`); WebCodecs → WebGL
  composite (`infinipixel.html:73–74` uses 2D `drawImage`); GDR
  intra-refresh (config knob present, NVENC wiring rejected); client-side
  input forwarding (the viewer is view-only, `infinipixel.html:82–86`);
  perceptual layer (no saliency field, no QP-map, no foveation);
  per-session codec negotiation; adaptive control loop. Note: **GDR
  intra-refresh is no longer in the absent list** — the ffmpeg path at
  `lib.rs:609-614` already ships it end-to-end (see §3 row + footnote).
  The absent piece is the *hardware* NVENC wiring
  (`DirectNvencEncoder`), which is currently out of scope.
- **Disabling mechanism:** there is none. v1 surfaces are simply
  unimplemented; the v0 round-trip is what compiles and runs.
- **End-to-end harness:** `scripts/infinipixel-test.sh` (80 lines,
  `cargo build` → demo → Node client → `ffprobe`/`ffmpeg` decode → PNG).
  Currently validates v0 only — repurposing it as the v1 gate requires
  adding v1-specific assertions (WebTransport handshake, HEVC, GDR,
  damage-hybrid lanes, WebGL composite) or adding a parallel
  `infinipixel-v1-test.sh` rather than overloading this one.

**Concrete next-Stage starting point:** pick one of the four v1 surfaces
with a clear "absent today" cell in §3 and **add the code into the
touchpoint named in the same row** (e.g. add a WebTransport transport into
the pixel crate's server alongside the existing WebSocket at
`crates/infinigpu-device/src/lib.rs:2910–2930`, with a `#[cfg(feature =
"transport-webtransport")]` gate and a `web-transport` / `quinn` /
`wtransport` dependency added to `crates/infinigpu-pixel/Cargo.toml`),
then extend `scripts/infinipixel-test.sh` (or add
`scripts/infinipixel-v1-test.sh`) to assert the new surface end-to-end.
AV1 is **out of scope** until the project has an Ada+ host GPU.
