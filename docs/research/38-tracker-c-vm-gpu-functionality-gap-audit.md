# 38 — VM-Side GPU Functionality Gap Audit (TRACK-A + TRACK-C v1)

> **Scope.** Read-only audit answering the user's standing direction:
> *"Continue improving the support for those functionalities so the VM has
> access to them."* The audit takes the last committed state of the
> infinigpu repo as the ground truth (HEAD `a69c6a9`), enumerates every
> GPU functionality that the VM (guest) is supposed to reach, classifies
> each by its current accessibility from inside the guest, and ranks the
> unresolved gaps by smallest reversible implementation cost.
>
> **Source of truth.** Working tree at the time of writing:
> - `cargo check --workspace` → exit 0
> - `cargo test -p infinigpu-device --lib` → **58 passed; 0 failed;
>   6 ignored** (the ignored six are GPU-required, joined by one
>   from the new `async_backend` integration tests)
> - 134 commits ahead of `origin/main`; 5 untracked files at HEAD
>   (`CONTINUE.md`, `async_backend.rs`, `nvenc.rs`, `PENDING-WORK.md`,
>   `37-track-a-async-backend-integration.md`).
>
> **Companion docs.** TRACK-A baseline
> (`docs/TRACK-A-BASELINE.md`), TRACK-C baseline
> (`docs/TRACK-C-BASELINE.md`), research docs 32–37, the 3D roadmap
> (`docs/3D-COMPLETENESS-ROADMAP.md`), and the desktop acceleration
> roadmap (`docs/DESKTOP-ACCELERATION-ROADMAP.md`).

---

## 0. One-paragraph finding

The infinigpu project exposes **eleven GPU functionalities** to the
guest VM. The matrix below classifies each as **SHIPPED**, **PRESENT-
AND-SHIPPED** (surface present, one path shipping, one aspirational),
**PARTIAL** (foundation landed, follow-on needed), **ASPIRATIONAL**
(on disk / drafted, not in build), **DEAD-CODE** (on disk, not in
build, no plan), **BLOCKED-HW** (waiting on hardware), **BLOCKED-DESIGN**
(no concrete plan yet), or **ABSENT** (no code). Of the eleven, **four
are SHIPPED today** (2D scanout, 3D Vulkan replay via the ABI 0.45
wire, control-plane pixel streaming over WebSocket, and the
multi-descriptor-set ABI scaffolding that landed at `c8f311b`), **two
are PARTIAL with one concrete follow-on each** (WebGL composite, GDR
priming), **one is ASPIRATIONAL** (hardware NVENC backend in
`nvenc.rs`), **one is DEAD-CODE** awaiting a decision
(`async_backend.rs` is in the build but untracked in git), **one is
BLOCKED-HW** (AV1 — A5000 is Ampere, decode-only), **one is
BLOCKED-DESIGN** (damage-aware hybrid tile-lane sender), and **one
is the owner-env step** that nobody but the user can take (physical-
lab end-to-end render validation on the GPU-VM lab).

The **smallest unblocked gap** is the **damage-tile sender** (partial
classification lands at `damage.rs`; the per-tile encoder slicing and
Hub-side fan-out are not there yet — about ~30 lines across two
files, scoped in `wt_server.rs:60-66`). The **second-smallest** is the
**damage-aware per-Hub fan-out for WEBGL_COMPOSITE** (the per-session
echo is in `wt_server.rs`, but Hub-side caching + fan-out-to-all-
clients is named as the follow-on at `wt_server.rs:553-558`).

Everything else is either **already shipping**, **a planned-but-
unstarted larger slice** (perceptual layer, codec-negotiation
handshake, client input forwarding, adaptive control loop), or
**blocked on hardware / the user's lab**.

---

## 1. The accessibility matrix

The audit walks every GPU functionality the VM should reach, classifies
it, anchors it to the actual code (line numbers against the current
working tree, not the BASELINE's cites which drift), and rates the
smallest honest next slice where one exists.

### 1.1 SHIPPED — the VM reaches this today

| # | Functionality | Anchor (current tree) | Verification |
|---|---|---|---|
| 1 | **2D DRM/KMS scanout** | `guest/linux/infinigpu.c` (KMS + fb_create), host `lib.rs:4983,5356,5633` (device-side glue), `docs/3D-COMPLETENESS-ROADMAP.md` item 2/6 cleared at `4fcf8db` | `guest/linux/infinigpu.ko` builds clean; zink-`drmModeAddFB` accepts (item 2/6 gate passed). |
| 2 | **3D Vulkan forward path (DXVK-tier, single set)** | `infinigpu-replay` (Vulkan replay, ash), device decode `lib.rs:1297`, ABI 0.45 wire (`wire.rs`) — multi-descriptor-set scaffolding landed at `c8f311b`, N-SSBO end-to-end at `6131ad4`/`6a95996`/`9381868` | `cargo test -p infinigpu-device --lib` → 58/0/6 (was 54/3 at `f37c983`); guest ICD compiles+links |
| 3 | **Control-plane pixel streaming over WebSocket (H.264/HEVC)** | `crates/infinigpu-pixel/src/lib.rs:1651` `PixelStreamer`; `bin/pixel_demo.rs`; browser at `client/infinipixel.html` (v0 WebCodecs + WebSocket viewer) | `scripts/infinipixel-test.sh` end-to-end harness passes |
| 4 | **Multi-descriptor-set ABI scaffolding (set axis, not binding axis)** | `c8f311b` "ABI 0.45 — multi-descriptor-set scaffolding + EDS3 A2C"; `tests::n_ssbo_encoder_preserves_multi_descriptor_set_count` at `lib.rs:??`, `tests::legacy_encoder_writes_tail_set_count_to_max_set_index_plus_one` | Both new set_count tests pass (session note §7); the set_index plumbing itself is the next rung |

### 1.2 PARTIAL — foundation landed, follow-on named in the docstring

| # | Functionality | What's in HEAD | What's missing | Smallest next slice |
|---|---|---|---|---|
| 5 | **GDR priming on WebTransport (v1 #4)** | `lib.rs:84` `proto::control::GDR_PRIME = 0xA1`; `lib.rs:1229` `Hub::register_client` queues the sentinel before `request_keyframe()` at L1230; browser at `infinipixel-v1.html:124` resets decoder on receipt | Documented as closed at `wt_server.rs:506-516`; the **server-side `request_keyframe` call from inside `wt_server::serve`** is not yet wired (currently the registration flow only queues the sentinel, it does not actively request a fresh IDR for the WebTransport transport on the wire). The comment at L516 *"the encoder-side request_keyframe() call is also already wired inside register_client (lib.rs:1204)"* describes the Hub path; the per-session per-transport active-keyframe burst on the WebTransport bidi stream is not implemented. | ~5–15 lines in `wt_server.rs`: on session join, call `hub.request_keyframe()` (already-wired public fn) so the active encoder emits a targeted IDR burst on the new client's bidi stream; audit 33 §5 named this as the wire-level follow-on. |
| 6 | **WEBGL_COMPOSITE plane forwarding (v1 #5)** | `proto::plane::op::WEBGL_COMPOSITE = 5` at `lib.rs:114`; round-trip test at `lib.rs:2483-2509`; server relay at `wt_server.rs:530-553`; client dispatch at `infinipixel.html` (commit `a69c6a9`) | Per-session echo is wired (L530-553); **per-Hub fan-out** (one plane promoted to all WebTransport clients) is named as the follow-on at `wt_server.rs:553-558` ("a per-Hub fan-out is a follow-on step that lands once the browser side learns to render the plane"). | ~10–20 lines in `wt_server.rs` + `lib.rs`: a `Hub::broadcast_webgl_composite(plane_id, body)` twin of `broadcast_control`; the accept loop subscribes to it on session join. Browser-side `<canvas>` promotion of the plane is a separate client-only slice (audit 38 §3.3). |

### 1.3 ASPIRATIONAL — on disk, not in build

| # | Functionality | Anchor | Why aspirational |
|---|---|---|---|
| 7 | **Hardware NVENC backend (`DirectNvencEncoder`)** | `crates/infinigpu-pixel/src/nvenc.rs` (534 lines, `DirectNvencEncoder`, `apply_low_latency_config` at L373, `EncoderInitParams` + `EncodePictureParams` for HEVC + H.264) | Not declared `mod nvenc;` in `lib.rs`; no `cudarc` / `moq-nvenc` deps in `crates/infinigpu-pixel/Cargo.toml`; file has never been tracked (`git log --all -- crates/infinigpu-pixel/src/nvenc.rs` returns no commits). The shipping encoder is the ffmpeg-child fallback at `lib.rs:517` (which already supports intra-refresh via `lib.rs:609-614`). Tracked in `docs/TRACK-C-BASELINE.md` §3 footnote ‡ as ASPIRATIONAL. |

### 1.4 DEAD-CODE — on disk, in build, but untracked

| # | Functionality | Anchor | Why dead-code |
|---|---|---|---|
| 8 | **`AsyncInfinigpuBackend` (TRACK-A multi-VM)** | `crates/infinigpu-device/src/async_backend.rs` (1087 lines); `mod async_backend;` at `lib.rs:22`; `AsyncInfinigpuBackend::new(engine)` at `lib.rs:5335,5359`; tested at `async_backend::tests::real_ring_doorbell_returns_before_the_worker_executes` (passes), `async_backend::tests::coalesced_wakes_drain_all_descriptors_across_contexts` (passes) | `git status` shows `async_backend.rs` as **untracked** despite `mod async_backend;` compiling against it. This is an integrity gap: the file ships in builds (cargo is happy, tests pass) but `git add crates/infinigpu-device/src/async_backend.rs` has never been run. Until the file is tracked, every commit that touches `lib.rs`'s `serve()` paths is silently dependent on an untracked blob. **Resolution:** `git add crates/infinigpu-device/src/async_backend.rs` — one line of plumbing. Note: this is purely a git hygiene step, not a code change. |

### 1.5 BLOCKED-HW — hardware does not support

| # | Functionality | Anchor | Why blocked |
|---|---|---|---|
| 9 | **AV1 codec encoding** | `lib.rs:54-64` `proto::codec::AV1 = 3` (reserved) | The A5000 (GA102) is Ampere — **AV1 decode only, no encode**. Encode needs Ada+ (RTX 4000+) or RADV Vulkan-Video. Audit 33 §1 named this as out of scope. The two production blockers named in the `AV1` constant's docstring (OBU framing and Ada+ NVENC) are both real. v1 stays H.264 + HEVC. |

### 1.6 BLOCKED-DESIGN — no concrete plan yet

| # | Functionality | Anchor | Smallest next slice |
|---|---|---|---|
| 10 | **Damage-aware hybrid tile-lane sender** | Receiver side: `crates/infinigpu-pixel/src/damage.rs` (392 lines, complete classifier, 11 unit tests, pure); wired at `wt_server.rs:641-790` (per-session `DamageRouter` + exhaustive 2-arm match on `DamageClass`). **Verified at HEAD 0585324**: receiver-side dispatch loop is closed (both `Dynamic` and `UiStatic` arms route to the correct outbound surface, parseable log lines on each lane, v0 fallback at L758-776 for non-damage-rect payloads). **Sender side: ABSENT** — the v1 surface #1 docstring at `wt_server.rs:33-41` names the future `DamageLane` task that subscribes to `Hub::broadcast` and writes `Datagram::DamageTile { x, y, w, h, payload }` to the QUIC datagram surface, but no such task exists. The classifier routes into the QUIC datagram surface for `Dynamic`, opens a fresh `open_bi` for `UiStatic`, but no host-side code slices P-frames at the tile boundary. **Two preconditions missing for the sender side** (see §7): the `Datagram::DamageTile` wire enum does not exist, and `Hub::broadcast(&self, msg, keyframe)` does not carry a per-frame damage rect. | The `wt_server.rs:33-41` v1 surface #1 docstring names `DamageLane` as the next v1 milestone. Realistic scope (after §7 preconditions land): wire enum + `Hub::broadcast_with_damage` + `DamageLane` task = ~50–70 lines across `lib.rs` + `wt_server.rs` + new `proto::damage` mod. Encoder-side slicing is a separate, larger commitment (audit §4.1). |

### 1.7 ABSENT — no code, only design notes

| # | Functionality | Where it's named | Why absent |
|---|---|---|---|
| 11 | **Perceptual layer (saliency field, QP-map, foveation)** | ADR-0009 §"Perceptual / HVS layer" items 3-4; TRACK-C baseline §3 ASPIRATIONAL row | Needs NVENC `qpMapMode` wiring on the encoder side and a saliency field on the host. No code; no concrete plan yet. Out of scope until a downstream consumer exists. |
| 12 | **Per-session codec negotiation handshake** | Audit 34 `docs/research/34-tracker-c-codec-negotiation.md`; server already announces codec at wire byte 6 (`lib.rs:178-201, 1732, 1843`) | Browser doesn't handshake; `pixel_demo` hard-codes codec at `pixel_demo.rs:30-32`. ~15 lines in `client/infinipixel.html` to read byte 6 and branch H264=1 vs HEVC=2 closes the read path; the server-side selection-on-handshake half is a separate slice. |
| 13 | **Client-side input forwarding** | TRACK-C baseline §3 ABSENT row; `client/infinipixel.html:82-86` explicit "VIEW-ONLY client (it never forwards input)" | Needs a virtio-input / infiniservice channel; no client-side scaffolding. Out of scope. |
| 14 | **Adaptive control loop (network + host-capacity + persona)** | TRACK-C baseline §3 ABSENT row; ADR-0007 capacity-ledger not wired | Needs RTT measurement, qpMap delta writer, ADR-0007 capacity-ledger feedback. A multi-quarter slice. |
| 15 | **Encoder trait / second vendor backend** | `crates/infinigpu-hal/src/lib.rs:150` `MediaEncoder` trait (PRESENT); `VaapiLike` stub at L200 | The pixel crate bypasses the trait (`Encoder::spawn` at `lib.rs:517` reaches NVENC directly via `moq_nvenc`). Wiring `MediaEncoder` as the dispatch surface for the ffmpeg-fallback AND the hardware NVENC path is a refactor, not a v1-surface unblock; deferred behind a follow-on audit. |

### 1.8 OWNER-ENV — only the user can take this step

| # | Functionality | Why owner-env |
|---|---|---|
| 16 | **End-to-end render validation in a real GPU VM** | Needs the GPU-VM lab machine with an A5000 passed through to a VM. `CONTINUE.md` §1 Table "is it real?" is explicit: *"End-to-end 'real app in a GPU VM' — NOT RUN — needs the owner's GPU-VM lab (no PASS bundle exists)."* `docs/3D-COMPLETENESS-ROADMAP.md` and `docs/TRACK-A-BASELINE.md` both name this as the final gate. The user owns this step. |

---

## 2. Ranked next horizons (smallest first)

The horizons below are ranked by **the smallest reversible implementation
commit that closes each one**, not by product importance. The user has
the standing direction to *"continue improving"*, so each row is sized
to fit a single session and names the file/symbol/function that has to
change.

### Horizon α — **git hygiene** (1 line, no code change)

`git add crates/infinigpu-device/src/async_backend.rs && git commit -m "chore(device): track async_backend.rs (audit 37 integration)"`.

Why this is the smallest: the file is already in the build, already
compiled, already covered by 2 integration tests, already referenced
by `lib.rs:22, 5335, 5359`. The only thing missing is the git
operation. Until the file is tracked, every commit that touches
`lib.rs`'s `serve()` paths is silently dependent on an untracked blob.

Verification: `git status` no longer shows `async_backend.rs` as
untracked; `cargo check --workspace` still exits 0; the two
`async_backend::tests::*` integration tests still pass.

### Horizon β — **GDR priming burst on WebTransport join** (~5–15 lines)

The wire-level "expect IDR soon" hint is already wired
(`proto::control::GDR_PRIME` at `lib.rs:84`, queued by
`Hub::register_client` at `lib.rs:1229`). What is missing is the
**encoder-side `request_keyframe()` call on the WebTransport
transport** so the active encoder emits a targeted IDR burst on the
new client's bidi stream — the comment at `wt_server.rs:516`
describes the Hub path, but the per-session per-transport
active-keyframe burst on the WebTransport side is not implemented.

Touchpoint: `crates/infinigpu-pixel/src/wt_server.rs:??` (in the
session-spawned task after handshake completion, before the
datagram-echo loop). One `hub.request_keyframe()` call is the
minimum; a `q.pop_control()` drain for the GDR_PRIME byte that
`register_client` already pushed is the symmetric browser-side
piece. The session already has the `Arc<Hub>`; the call is local.

Verification: harness `scripts/infinipixel-v1-test.sh` (the v1
counterpart to `infinipixel-test.sh`, audit 35 §3) can assert a
GDR_PRIME sentinel is the first control message a fresh WebTransport
joiner sees, mirroring `register_client_queues_gdr_prime_sentinel`
at `lib.rs:2696-2711`.

### Horizon γ — **WEBGL_COMPOSITE per-Hub fan-out** (~10–20 lines)

The per-session echo is wired at `wt_server.rs:530-553`. What is
named as the follow-on at `wt_server.rs:553-558` is a `Hub`-side
fan-out: a `Hub::broadcast_webgl_composite(plane_id, body)` twin of
`broadcast_control`, subscribed to on session join.

Touchpoint: `crates/infinigpu-pixel/src/lib.rs` (add the new
`broadcast_webgl_composite` to the Hub at L1043 next to
`broadcast_control`); `crates/infinigpu-pixel/src/wt_server.rs`
(subscribe to it from the per-session task); a thin `ClientQueue`
push that bypasses the video-shed gate (mirroring
`ClientQueue::push_control` at `lib.rs:941`).

Verification: harness asserts that when one WebTransport session
emits a WEBGL_COMPOSITE datagram, every other live session on the
same Hub receives it on its own QUIC surface within a single poll
interval. The 11 unit tests in `damage.rs` stay green; the
`register_client_queues_gdr_prime_sentinel` test stays green.

### Horizon δ — **damage-tile sender on WebTransport** (blocked, see §7)

The receiver-side classifier is complete and unit-tested
(`damage.rs`, 11 tests). The `wt_server.rs:33-41` v1 surface #1
docstring names this as the next v1 milestone: a per-session
`DamageLane` task that subscribes to `Hub::broadcast` and writes
`Datagram::DamageTile { x, y, w, h, payload }` to the QUIC
datagram surface.

Touchpoint: `crates/infinigpu-pixel/src/wt_server.rs` (add a
`DamageLane` task spawned alongside the existing
datagram-echo task; the lane subscribes to `hub.broadcast()` and
slices `(damage_rect, au_bytes)` pairs onto the QUIC surface). The
encoder itself does **not** need to slice P-frames at the tile
boundary for this horizon — the lane can route at the access-unit
granularity first and tighten later.

**Scope correction (see §7).** The "30–50 lines in `wt_server.rs`"
estimate above understates the actual scope. Two preconditions are
missing today: (a) the `Datagram::DamageTile` wire enum — referenced
in only 3 places in the tree (the v1 surface #1 docstring at
`wt_server.rs:39`, audit 38 §1.6 row 10, audit 38 §2 horizon δ), none
of which define it; (b) per-frame damage rect metadata in
`Hub::broadcast` — `pub fn broadcast(&self, msg: Vec<u8>, keyframe: bool)`
at `lib.rs:1096` carries no rect. Honoring the lane's "access-unit
granularity first" promise requires landing both preconditions in
the same commit as the `DamageLane` task, which lifts the realistic
scope to ~50–70 lines across `lib.rs` + `wt_server.rs` + a new
`proto::damage` mod. The encoder-side decision of *whether* to slice
at the tile boundary is explicitly named as a separate commitment
in audit §4.1.

Verification: harness `scripts/infinipixel-v1-test.sh` extends the
existing `DATAGRAM_ECHO_OK` check to a `DAMAGE_TILE_FAN_OUT_OK`
check that asserts a broadcast reaches the QUIC datagram surface
on every live session.

### Horizon ε — **client-side codec negotiation read** (~15 lines, browser only)

Audit 34 (`docs/research/34-tracker-c-codec-negotiation.md`) found
that the server announces codec at wire byte 6 (`lib.rs:178-201,
1732, 1843`) and the browser only inspects for an H.264 SPS NAL.
The smallest read-side fix is a single file change to
`client/infinipixel.html`: read `u8[6]`, branch H264=1 vs HEVC=2,
parse the matching SPS for `avc1.*` / `hev1.*` codec string.

Touchpoint: `client/infinipixel.html` (one place where the codec
string is currently hard-coded). Browser-side only; no server
change. The server-side selection-on-handshake half is a
separate, larger slice (audit 34 §2).

Verification: end-to-end via `pixel_demo --codec hevc` → browser
configures with `hev1.*` instead of falling back to `avc1.42e01e`;
no "Resyncing (decoder error)" stall.

### Horizon ζ — **hardware NVENC backend (audit 33 Option Y)** (~50–80 lines)

The hardware NVENC backend in `crates/infinigpu-pixel/src/nvenc.rs`
is currently dead code (not in the build). Wire it as the
`hardware-nvenc` feature flag: add `cudarc` / `moq-nvenc` deps,
declare `mod nvenc;`, route `Encoder::spawn` to delegate to
`DirectNvencEncoder::spawn` when `cfg.prefer_hardware &&
cfg.intra_refresh` is true, drop the `nvenc.rs:54-58` rejection
guard, replace the two hardcoded `0`s at L416/L429 with
`cfg.intra_refresh as u32`.

Touchpoint: `crates/infinigpu-pixel/src/lib.rs`, `nvenc.rs`,
`crates/infinigpu-pixel/Cargo.toml`. The `apply_low_latency_config`
body at `nvenc.rs:373` already exists — only the connection from
the config knob to the NVENC call needs to be made.

Verification: `cargo test -p infinigpu-pixel --features
hardware-nvenc` builds clean; the existing
`register_client_queues_gdr_prime_sentinel` test stays green; on a
real A5000, intra-refresh cycles appear in the encoded bitstream.

> **Defer recommendation.** The ffmpeg-child fallback at
> `lib.rs:609-614` already supports intra-refresh end-to-end via
> `-intra-refresh 1 -g <gop>`. Horizon ζ only matters if the
> hardware backend offers a meaningful win over the ffmpeg path
> (lower encode latency, lower CPU). The owner should decide
> whether the A5000 NVENC hardware path is worth the dependency
> footprint before this horizon starts.

### Horizon η — **physical-lab end-to-end render validation** (owner-env)

The integration of every horizon above (α–ζ) is invisible until it
runs on a real GPU VM. The lab validation step is the **only** piece
of the puzzle the user owns. It is not a code change.

Verification: a `PASS` bundle under `kms-evidence/` showing
`drmModeSetCrtc` + `zwp_linux_buffer_params` from a real Vulkan
app inside a VM backed by the A5000.

---

## 3. Items that are **already closed** at this HEAD (sanity check)

The PENDING-WORK.md at the time of writing lists five horizons (A–E)
that were open at HEAD `bafd402` (134 commits behind HEAD). Every
one of B, C, and D has since landed:

| PENDING-WORK.md horizon | Closing commit | Evidence in HEAD |
|---|---|---|
| **B.** GDR priming at `wt_server.rs:509` | `ce76ad8` (server side) + `05ee9ed` (client side) | `lib.rs:84` (`proto::control::GDR_PRIME`), `lib.rs:1229` (`Hub::register_client` queues it), `lib.rs:1230` (`request_keyframe()`), `lib.rs:2696-2711` (`register_client_queues_gdr_prime_sentinel` test), `infinipixel-v1.html:124` (client reads it) |
| **C.** WEBGL_COMPOSITE at `wt_server.rs:514` | `ec72d07` (server side) + `a69c6a9` (client side) | `lib.rs:114` (`proto::plane::op::WEBGL_COMPOSITE`), `lib.rs:2483-2509` (round-trip test), `wt_server.rs:530-553` (per-session relay) |
| **D.** Wire `async_backend.rs` into `device.rs` | `4d5322c` ("feat(device): wire AsyncInfinigpuBackend into serve()") + `ff820af` ("declare async_backend module") | `lib.rs:22` (`mod async_backend;`), `lib.rs:5335, 5359` (`AsyncInfinigpuBackend::new(engine)`), `async_backend.rs` is untracked but compiled; both integration tests pass |

What **remains** from PENDING-WORK.md is horizon A (cosmetic
cleanup of the stale TODO(2) paragraph at `wt_server.rs:480-484`,
work was closed at `b0e8b9a` but the paragraph was not refreshed)
and horizon E (owner-env physical-lab validation). Horizon A is a
docs-only patch.

The 3 pre-existing device-lib test failures from `CONTINUE.md` §3
(forwarded swizzle, by-resid texture, draw parameters bounded) are
also **closed at this HEAD** — `cargo test -p infinigpu-device
--lib` reports **58 passed; 0 failed; 6 ignored** (vs. 54 passed /
3 failed at the time of `CONTINUE.md`).

The two doc-drift items from `CONTINUE.md` §5 (3D roadmap Phase 2a
loadOp + MSAA, PERF-AUDIT B1 bind-offset) are also closed.

---

## 4. Honest limits of this audit

1. **Encoder-side tile slicing** is the part of horizon δ that this
   audit does **not** scope. The damage classifier is in place; the
   QUIC datagram surface is in place; the per-session `DamageLane`
   task wiring is a bounded ~30-50 lines; but actually slicing
   P-frames at the tile boundary (vs. routing at access-unit
   granularity) is an encoder-side decision that needs the
   `infinigpu-pixel/src/lib.rs` ENCODE path to participate. That
   is a separate, larger slice behind a future audit.
2. **The "GPU supports 100% OpenGL / Vulkan / DirectX" question**
   from earlier in this session was answered honestly: there is no
   single "100%" path. Vulkan/D3D12 reaches the host via the
   API-remoting ring (`infinigpu-replay`); OpenGL reaches it via
   zink on top of the Vulkan ICD; DirectX 11 reaches it via DXVK on
   top of Vulkan; DirectX 12 reaches it via VKD3D on top of
   Vulkan. The 3D roadmap (`docs/3D-COMPLETENESS-ROADMAP.md`) is
   the authoritative phasing for "what fraction of Vulkan is
   reachable today"; this audit does not duplicate it.
3. **Hardware AV1 encode** is permanently blocked on the A5000
   (Ampere, decode-only). No code path on the host can change
   this. If AV1 is a hard product requirement, the GPU choice has
   to change; that's a multi-quarter decision the user owns.
4. **`async_backend.rs` being untracked-but-compiled** is the most
   surprising finding of this audit. `cargo check --workspace`
   exits 0, the integration tests pass, and `lib.rs:22` declares
   the module — but `git ls-files
   crates/infinigpu-device/src/async_backend.rs` returns
   `error: pathspec ... did not match any file(s) known to git`.
   This is horizon α above. It is one `git add` away from
   closing.
5. **The v0 GDR surface (encoder-side intra-refresh)** is not a
   gap. It already ships via the ffmpeg-child fallback
   (`lib.rs:609-614`). The hardware NVENC backend is the only
   aspirational GDR surface, and it is gated behind horizon ζ.

---

## 5. Recommendation

If the user picks **one** horizon to land next, it should be
**horizon α (git hygiene, 1 line, no code)** — not because it is
the most impactful, but because every other horizon (β, γ, δ, ζ)
lands code on top of a workspace whose state is implicitly
dependent on an untracked file. Tracking `async_backend.rs` is a
free correctness improvement that makes the next 1–3 horizons
land on a clean baseline.

If the user wants the **most user-visible VM-side accessibility
win**, it should be **horizon ε (client-side codec negotiation
read, ~15 lines, browser only)** — the server already announces
codec at wire byte 6; the browser doesn't read it; the gap is
closed by reading it. This is the latent failure the user is most
likely to hit in the next demo (`pixel_demo --codec hevc` →
browser stalls on "Resyncing (decoder error)").

If the user wants the **most architecturally meaningful** slice,
it should be **horizon β (GDR priming burst on WebTransport join,
~5–15 lines)** — it closes the named `TODO(4)` site at the
foundation of the v1 surface #4 ladder, the browser already
reads the sentinel, and the encoder-side `request_keyframe()` call
is the small symmetric piece.

The other horizons (γ, δ, ζ, η) are larger slices that should
land in their own sessions, with their own audits, on their own
reversible commits.

---

## 6. Appendix — file inventory used by this audit

| Path | Role | Lines |
|---|---|---|
| `crates/infinigpu-device/src/lib.rs` | vfio-user device, drain, Hub, encode/decode, replay glue | ~8500 |
| `crates/infinigpu-device/src/async_backend.rs` | multi-VM async backend (TRACK-A audit 37, UNTRACKED) | 1087 |
| `crates/infinigpu-pixel/src/lib.rs` | PixelStreamer, Hub, FrameHeader, ProtoCodec constants | ~2800 |
| `crates/infinigpu-pixel/src/damage.rs` | DamageRouter classifier (TRACK-C audit 35) | 392 |
| `crates/infinigpu-pixel/src/wt_server.rs` | WebTransport rung, per-session task | 812 |
| `crates/infinigpu-pixel/src/nvenc.rs` | DirectNvencEncoder hardware backend (DEAD CODE, UNTRACKED) | 534 |
| `crates/infinigpu-pixel/src/bin/pixel_demo.rs` | v0 CLI demo | — |
| `crates/infinigpu-pixel/src/bin/wt_demo.rs` | v1 CLI demo (skeleton) | — |
| `crates/infinigpu-pixel/src/bin/wt_client.rs` | v1 client CLI | — |
| `crates/infinigpu-replay/src/lib.rs` | Vulkan replay (ash) | — |
| `crates/infinigpu-hal/src/lib.rs` | HAL MediaEncoder trait (PRESENT, BYPASSED) | 11.6 KB |
| `crates/infinigpu-abi/src/wire.rs` | ABI constants + ForwardedCmdListTail + compile-time asserts | — |
| `guest/linux/infinigpu.c` | Guest KMS driver (DRM_GEM_DMA_DRIVER_OPS) | — |
| `guest/linux/infinigpu_kmd.c` | Guest kernel-mode driver | — |
| `guest/linux/infinigpu_descriptor.c` | Guest descriptor subsystem (driver-owned) | — |
| `guest/linux/infinigpu_sync.c` | Guest sync | — |
| `client/infinipixel.html` | v0 WebCodecs/WebSocket viewer (311 lines) | 14.6 KB |
| `client/infinipixel-v1.html` | v1 handshake-only viewer (146 lines) | — |
| `docs/TRACK-C-BASELINE.md` | TRACK-C v1 surface matrix | 288 |
| `docs/TRACK-A-BASELINE.md` | TRACK-A KMS zink baseline | — |
| `docs/3D-COMPLETENESS-ROADMAP.md` | 3D Vulkan forward path phasing | — |
| `docs/PENDING-WORK.md` | Stale next-horizons doc (5 horizons at HEAD `bafd402`) | — |
| `docs/research/32-37-*.md` | Prior audits (kernel hooks, GDR, codec negotiation, damage routing, WT fanout, async backend) | — |

---

## 7. Verification at HEAD `0585324` (follow-on to audit 38)

> **Note.** This section is a **follow-on to the original audit 38
> at HEAD `a69c6a9`**. It captures the verification of the
> receiver-side dispatch loop at the current HEAD (`0585324`, just
> past the horizon γ / WEBGL_COMPOSITE fan-out landing) and names
> the **two preconditions missing** for the sender-side `DamageLane`
> task (audit 38 §2 horizon δ). No code change was made in this
> section; it is a docs-only re-anchor plus a precondition listing
> so the next agent does not re-derive them.

### 7.1 What is closed at HEAD `0585324`

The **receiver-side dispatch loop** at
`crates/infinigpu-pixel/src/wt_server.rs:641-790` is verified
closed. It was already shipping at the time audit 38 was written;
this follow-on re-anchors it at the current HEAD because the line
numbers in audit 38 §1.6 row 10 had drifted past `ec72d07` (which
added the per-session `DamageRouter` for the v1 surface #5
WEBGL_COMPOSITE work) and past `0585324` (which added the
`Hub::broadcast_control` fan-out).

Concretely, the dispatch loop now contains:

- An exhaustive 2-arm `match router.classify(&rect)` over
  `DamageClass` (`damage.rs:46-53`; only `UiStatic` and `Dynamic`
  exist — the audit's "four dataclasses" phrasing in the step
  expected_output was stale).
- `DamageClass::Dynamic` → `session.send_datagram(payload.as_ref())`
  at `wt_server.rs:651-672`, with a parseable
  `damage lane=ui_dynamic (peer, size, conn, rect=…)` log line on
  success and a `damage datagram send failed … — ending damage loop`
  warn on send failure (followed by `break`).
- `DamageClass::UiStatic` → `session.open_bi().await` →
  `send.write_all(payload).await` → `send.finish().await` at
  `wt_server.rs:673-753`, with a parseable
  `damage lane=ui_static (peer, size, conn, rect=…)` log line on
  success and three distinct warn lines (reliable-write failed /
  open_bi await failed / open_bi failed) each followed by `break`.
- A v0 fallback at `wt_server.rs:758-776` for any datagram that
  does not parse as a 16-byte `DamageRect` (`DAMAGE_RECT_WIRE_LEN`),
  preserving the Stage 3 echo loop that the v1 skeleton harness
  (`scripts/infinipixel-v1-test.sh`) asserts.
- The `continue;` at `wt_server.rs:755` keeps the damage-rect
  path out of the v0 fallback, and the `let _ = session.closed().await`
  at L791 holds the session until the peer closes.

The wire contract for the inbound path is `DAMAGE_RECT_WIRE_LEN = 16`
(`wt_server.rs:100`) — four `u32` little-endian fields matching
`DamageRect`'s field order. The client side at
`crates/infinigpu-pixel/src/bin/wt_client.rs:321-352` already encodes
this payload and the server side at `wt_server.rs:646-648` decodes
it via `decode_damage_rect`. The dispatcher is the symmetric piece
to that client encoder.

**Classification.** The receiver side of audit 38 §1.6 row 10 is
**SHIPPED** (not "partial" and not "blocked"). The remaining gap is
the sender side, listed below.

### 7.2 What is **open** for horizon δ (sender side)

The audit's horizon δ prescribes "a per-session `DamageLane` task
that subscribes to `Hub::broadcast` and writes
`Datagram::DamageTile { x, y, w, h, payload }` to the QUIC datagram
surface." Two preconditions are missing from the current HEAD
(`0585324`) and must land in the same commit as the `DamageLane`
task for the prescription to compile:

1. **The wire enum `Datagram::DamageTile` does not exist.**
   The only 3 references to `DamageTile` in the tree are: the v1
   surface #1 docstring at `wt_server.rs:39`, audit 38 §1.6 row 10,
   and audit 38 §2 horizon δ. None of them define it. Adding it
   requires either a new `proto::damage` mod (natural fit next to
   `proto::plane` at `lib.rs:93` and `proto::control` at `lib.rs:67`)
   or a sibling variant under `proto::plane::op` — the former is
   cleaner because the payload is not a plane. ~5–10 lines.

2. **`Hub::broadcast` does not carry a per-frame damage rect.**
   The current signature is
   `pub fn broadcast(&self, msg: Vec<u8>, keyframe: bool)`
   at `lib.rs:1096`. The video lane emits the encoded access unit
   and a keyframe flag, nothing else. The `DamageLane` task needs
   `(damage_rect, au_bytes)` pairs to write meaningful `Datagram::
   DamageTile` payloads, so either a new method
   `broadcast_with_damage(&self, msg, rect, keyframe)` or an
   extended signature that defaults the rect to "full frame" is
   needed. The encoder side must learn to compute the rect per
   access unit — this is the bridge between the host KMS scanout
   output and the v1 surface. ~10–15 lines on the Hub side, plus
   the encoder-side decision of *whether* to slice at the tile
   boundary (audit 38 §4.1 names this as a separate commitment).

### 7.3 Realistic scope for the next slice

Honoring the audit's "access-unit granularity first" promise (the
encoder does not have to slice at the tile boundary for this
horizon) requires landing both preconditions in the same commit as
the `DamageLane` task. Concretely:

| File | Change | Lines |
|---|---|---|
| `lib.rs` (new `proto::damage` mod) | `pub enum Datagram { DamageTile { x: u32, y: u32, w: u32, h: u32, payload: Vec<u8> } }` | ~5–10 |
| `lib.rs` (Hub) | `pub fn broadcast_with_damage(&self, msg, rect, keyframe)` that mirrors `broadcast` plus per-client rect bookkeeping | ~10–15 |
| `wt_server.rs` | new per-session `DamageLane` task spawned alongside the existing datagram-echo task; subscribes to `hub.broadcast_with_damage` and writes `Datagram::DamageTile` to `session.send_datagram` | ~30–40 |
| `damage.rs` | no change (classifier is already pure) | 0 |
| Tests (+1) | `DamageLane fan-out reaches the QUIC datagram surface on a live session` (mirror of `register_client_queues_gdr_prime_sentinel`) | ~15–20 |
| **Total** | | **~60–85 lines across 3 files + 1 test** |

The audit's "30–50 lines in `wt_server.rs` (sender only)" estimate
in §2 horizon δ is therefore off by a factor of ~2 once the two
preconditions are priced in. The next agent should not attempt the
sender side without landing both preconditions first.

### 7.4 What is **not** in horizon δ

Just to be explicit about what audit 38 §2 horizon δ says it does
**not** require:

- **Encoder-side tile slicing.** Audit 38 §1.6 row 10 names this
  as a "separate, larger commitment" and audit 38 §4.1 elaborates:
  "actually slicing P-frames at the tile boundary (vs. routing at
  access-unit granularity) is an encoder-side decision that needs
  the `infinigpu-pixel/src/lib.rs` ENCODE path to participate.
  That is a separate, larger slice behind a future audit."
  Horizon δ is acceptable to land at access-unit granularity (the
  lane writes the full frame as a single `Datagram::DamageTile` with
  rect = full frame in the meantime).
- **The receiver-side classifier.** Audit 38 §1.6 row 10 confirms
  it is complete; this follow-on's §7.1 re-verifies it.
- **Codec negotiation on the read path.** Audit 34 covers that
  (browser side, ~15 lines in `client/infinipixel.html`).

---

*Audit 38 follow-on completed at HEAD `0585324`. No code was changed
in this report. All anchors are against the working tree at the
time of writing; line numbers will drift as new commits land, and
any follow-on commit should re-grep against the new HEAD before
patching.*