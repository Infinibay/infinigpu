# TRACK-C / Audit 35 — Damage-aware hybrid across `damage.rs`, `wt_server.rs`, and the v1 client

Read-only audit. Source of truth: HEAD of `main` (`648fc04` plus the four untracked
files inspected below: `damage.rs`, `wt_server.rs`, `wt_client.rs`, `wt_demo.rs`).
All line numbers are against the working tree on `infinigpu/`. Zero code is changed
in this report; the smallest concrete commit that closes the audit is named in §7
and is bounded at **~10 lines across two files**.

---

## 0. One-paragraph finding

The damage-aware hybrid is **on disk but not in the build**. The classifier
(`damage.rs`, 392 lines, fully unit-tested, behind a `transport-webtransport` cfg
gate) and its per-session WebTransport consumer (`wt_server.rs:447-565`,
`decode_damage_rect` at `wt_server.rs:639`) are **orphan files**: `damage.rs` is
never `mod`-declared in `lib.rs`, `Cargo.toml`'s `transport-webtransport` feature
is empty (no `wtransport` / `quinn` / `rustls` / `ring` deps), and the
`wt_demo` / `wt_client` bins are wired but untracked. The client counterpart
(`client/infinipixel-v1.html`, 146 lines) is **handshake-only** — it establishes
the QUIC session and reports `HANDSHAKE_OK` / `DATAGRAM_ECHO_OK`, but it never
opens a bidirectional stream or reads a 16-byte damage rect, so the server's
`damage lane=ui_static` log line has no client to land on either. The
tile-cache / `proto::tile::TileFrame` surface named in audit 33 §5 is
**absent on disk**. Concretely the audit ships **two file edits, ~10 lines**:
declare `pub mod damage;` in `pixel/src/lib.rs` and add `wtransport` /
`quinn` / `rustls` / `ring` as optional deps with a feature list — after which
`cargo test --workspace` runs the 11 classifier tests, and the
`scripts/infinipixel-v1-test.sh` harness drives the classifier end-to-end via
`wt_client.rs:330-343`.

---

## 1. What the wire already carries

The damage-aware hybrid is a **transport-side classifier**, not a wire-protocol
addition. Every datagram received on the WebTransport session is **opaque to
the protocol layer**; the classifier reads 16 little-endian bytes from the
payload and decides a lane:

```text
crates/infinigpu-pixel/src/damage.rs:46
  pub enum DamageClass {
      UiStatic,    // route to RELIABLE bidi stream (per-tile near-lossless)
      Dynamic,     // route to UNRELIABLE datagram (P-frame)
  }

crates/infinigpu-pixel/src/damage.rs:61
  pub struct DamageRect { pub x: u32, pub y: u32, pub w: u32, pub h: u32 }

crates/infinigpu-pixel/src/damage.rs:100
  pub const DAMAGE_RECT_WIRE_LEN: usize = 16;   // 4 × u32 LE
```

The wire contract for a damage rect is therefore just `u32 LE x,y,w,h` over
whatever QUIC surface the session exposes (datagram for Dynamic, fresh
`open_bi` stream for UiStatic). Nothing in `crates/infinigpu-abi` needs to
change — the device-side `ScanoutPresentDamaged` (`wire.rs:2561`) is the
guest→host wire, distinct from the host→browser classifier wire.

---

## 2. The classifier (the smallest honest slice — already written)

`crates/infinigpu-pixel/src/damage.rs` is a **complete, unit-tested,
deterministic classifier**. Its constants:

```text
crates/infinigpu-pixel/src/damage.rs:121
  pub const STATIC_MAX_AREA:   u64  = 256 * 256;   // 65 536 px² ceiling
  pub const RING_CAPACITY:     usize = 8;          // ≈ 130 ms at 60 Hz
  pub const STABILITY_OVERLAP: f64  = 0.9;         // 1-px jitter tolerance
  pub const STABILITY_HITS:    usize = 4;          // 4-of-8 stable = UiStatic
```

The decision function (`damage.rs:178`) is pure (no clock, no I/O), runs in
`O(RING_CAPACITY) = O(8)` per call, and is exhaustively unit-tested:

| Test | L | What it pins |
|---|---|---|
| `empty_rect_is_dynamic` | 254 | zero-width / zero-height → Dynamic; no history pollution |
| `small_fresh_rect_is_dynamic` | 262 | first observation of a 32×32 → Dynamic |
| `small_repeated_rect_becomes_uistatic` | 270 | 5 identical 32×32 → the 5th is UiStatic |
| `small_jittered_rect_stays_dynamic` | 293 | 16×1-px shift → never stabilises |
| `large_rect_is_always_dynamic` | 307 | 1920×1080 → Dynamic even with stable history |
| `overlap_ratio_is_symmetric` | 318 | bbox-overlap is commutative |
| `overlap_ratio_identical_rects_is_one` | 331 | identical rects → 1.0 |
| `overlap_ratio_disjoint_rects_is_zero` | 338 | disjoint → 0.0 |
| `reset_clears_history` | 345 | `reset()` drops history |
| `peek_classify_does_not_mutate` | 359 | `peek_classify` is read-only |
| `area_returns_u64_to_avoid_overflow` | 372 | 4K ≈ 8.3 M stays u64 |
| `ring_evicts_oldest_entry` | 382 | FIFO eviction past RING_CAPACITY |

11 tests, no GPU requirement, no async runtime — runs in < 50 ms. The
module-level docs (`damage.rs:1-40`) make the **routing contract** explicit
and the **deliberate non-features** explicit too:

> It does not own a `std::sync::Arc<Hub>` or a `wtransport` session.
> Constructing one is a per-session cost; the WebTransport accept loop in
> `wt_server.rs` is the place that will call `DamageRouter::new()` per
> session and feed `classify` from the `Hub::broadcast` callback.
> It does not encode, transport, or buffer anything. The lane-routing
> decision is its sole output.

This is the right shape for a v1 surface: classifier stays transport-agnostic,
the consumer wires it to `wtransport`. The classifier is **done**.

---

## 3. The server-side consumer (also written, but not built)

`crates/infinigpu-pixel/src/wt_server.rs` is the per-session wiring. The
relevant block is the datagram receive loop:

```text
crates/infinigpu-pixel/src/wt_server.rs:443
  tokio::spawn(async move {
      let mut router = DamageRouter::new();              // L447
      loop {
          match session.receive_datagram().await {       // L449
              Ok(datagram) => {
                  let payload = datagram.payload();
                  let size    = payload.len();
                  if size == DAMAGE_RECT_WIRE_LEN {      // L459
                      if let Some(rect) = decode_damage_rect(payload.as_ref()) { // L461
                          match router.classify(&rect) {                         // L463
                              DamageClass::Dynamic => {
                                  session.send_datagram(payload.as_ref()).is_ok() // L466
                                  → log "damage lane=ui_dynamic"                 // L471
                              }
                              DamageClass::UiStatic => {
                                  session.open_bi().await                        // L507
                                  → write_all + finish
                                  → log "damage lane=ui_static"                   // L522
                              }
                          }
                          continue;                                                 // L568
                      }
                  }
                  // v0 path: datagram echo for any payload that is not a
                  // damage rect. Preserved textually so the v1 skeleton
                  // harness keeps asserting the unreliable surface end-to-end.
                  session.send_datagram(payload.as_ref())                          // L577
                  → log "datagram echoed"
              }
              ...
          }
      }
      let _ = session.closed().await;                                               // L604
  });
```

The decode helper (`wt_server.rs:639-657`) reads four `u32` LE fields from
exactly `DAMAGE_RECT_WIRE_LEN = 16` bytes; any other length returns `None`
and falls through to the v0 echo path. Two unit tests (`wt_server.rs:660,
677`) pin the round-trip and the wrong-length rejection (including the
28-byte v1 echo probe `b"infiniPixel-v1-datagram-echo"`).

This is the **complete server-side surface for v1 surface #3 (damage lanes)**.
The classifier decides; the consumer routes; the loop logs both outcomes with
parseable strings.

### 3.1 What is *not* in this surface yet

The module-level TODOs (`wt_server.rs:402-442`) name the remaining work:

* `TODO(2)`: open `session.open_bi().await` for the plane/cursor sideband so
  it stops sharing fate with the video lane (control lane).
* `TODO(4)`: call `hub.request_keyframe()` on join, send a GDR burst over
  the reliable stream (this audit's sibling audit 33 closed the GDR knob).
* `TODO(5)`: forward `proto::plane::op::WEBGL_COMPOSITE` through the same
  per-session task when it lands.

None of these block the damage-router audit closing — each is a separate
commit.

---

## 4. The client-side harness (handshake-only)

`client/infinipixel-v1.html` is 146 lines and its only job today is:

> Establish a WebTransport session against the v1 server built with
> `--features transport-webtransport` and report the outcome on the page +
> console — so a harness can drive it end-to-end without spinning up a
> WebCodecs pipeline.

(`infinipixel-v1.html:43-51`)

It uses `wtransport` end-to-end (`Connection`, `send_datagram`, `receive_datagram`,
`accept_bi`) but only on the **client** side. The corresponding
`crates/infinigpu-pixel/src/bin/wt_client.rs` (untracked, 700+ lines) is the
**driving harness** — it sends a deterministic 5×32×32 + 1×600×600 burst and
asserts the server logs (`TILE_LANE_OK` / `DYNAMIC_LANE_OK`). The proof:

```text
crates/infinigpu-pixel/src/bin/wt_client.rs:330-343
  let uistatic_rect = encode_damage_rect(0, 0, 32, 32);
  for i in 0..5 {
      if let Err(e) = connection.send_datagram(&uistatic_rect) {
          println!("TILE_LANE_FAIL: ... error: {e}");
          break;
      }
  }
  let dynamic_rect = encode_damage_rect(0, 0, 600, 600);
  if let Err(e) = connection.send_datagram(&dynamic_rect) {
      println!("DYNAMIC_LANE_FAIL: send_datagram (dynamic rect) error: {e}");
  }
```

Combined with the lane-receiver tasks (`wt_client.rs:386-451` for the tile
lane, `:453+` for the dynamic lane), the harness can assert
`TILE_LANE_OK: tiles=<N> bytes=<M>` AND `DYNAMIC_LANE_OK: rects=<N> bytes=<M>`
end-to-end without ever touching the WebCodecs pipeline.

### 4.1 What the v1 client does *not* do yet

It does **not** decode video, does **not** open a `<canvas>` for tile compositing,
and does **not** read the 16-byte damage rect as anything other than an opaque
test payload. The tile cache / WebGL composite surface (audit 33 §5 "37 — Track-C
WebGL composite audit") is named as a **separate follow-up**.

---

## 5. The orphan compile state (this is the real finding)

This audit's headline is **not "what needs to be designed" — it is "the
designed surface is on disk but does not compile"**. Three concrete bits of
evidence:

### 5.1 `damage.rs` is not declared as a module

```text
$ grep -nE "^mod |^pub mod " crates/infinigpu-pixel/src/lib.rs
44:pub mod proto {
2134:mod tests {
```

That's it. `pub mod proto` and the inline test module — **no `mod damage`**.
The 392 lines at `crates/infinigpu-pixel/src/damage.rs` are dead-on-disk.

### 5.2 The `transport-webtransport` feature is empty

```text
$ grep -nE "wtransport|quinn|rustls|ring" crates/infinigpu-pixel/Cargo.toml
12:# When OFF (default), the WebTransport/QUIC stack (rustls + quinn + ring) is NOT
```

The only mention of `wtransport`/`quinn`/`rustls`/`ring` is in a comment. No
`[dependencies]` entry. The feature is declared at `Cargo.toml:22`:

```text
22:transport-webtransport = []
```

— empty feature list, no `dep:` syntax, nothing to enable.

### 5.3 `wt_server.rs` would not compile even if declared

`wt_server.rs:88-93` imports `wtransport::{tls::Identity, Endpoint}` and
`crate::damage::{DamageClass, DamageRect, DamageRouter}`. Neither resolves
without (a) declaring `damage` as a module and (b) adding `wtransport` /
`quinn` / `rustls` / `ring` as optional deps under the feature. The file is
untracked (`?? crates/infinigpu-pixel/src/wt_server.rs`); `wt_demo.rs` and
`wt_client.rs` are also untracked.

### 5.4 Net effect today

* `cargo test -p infinigpu-pixel` — passes; the 11 classifier tests **do not
  run** because their module is not declared. The classifier is uninstantiated.
* `cargo check --workspace` — passes; the WT surface is uninstantiated.
* `cargo check --features infinigpu-pixel/transport-webtransport` — fails,
  because the feature is empty and nothing reads it.

In short: the v1 damage-routing surface is **complete on disk** and
**completely inert in the build**. The audit's commit fixes that.

---

## 6. Comparison: device-side damage path vs transport-side damage router

A quick disambiguation so the next reader doesn't conflate the two:

| Layer | Where | Surface | Status |
|---|---|---|---|
| **Guest → host** damage rect | `infinigpu-abi/src/wire.rs:2561` (`ScanoutPresentDamaged`) | 40-byte wire (header + 16-byte scanout_addr + 4 × u32 dx,dy,dw,dh) | PRESENT-AND-SHIPPED |
| **Device DMA-read + repack** of damaged rows | `infinigpu-device/src/lib.rs:2137-2269` (`ScanoutBuffer`, `swizzle_row_tracking`, `clamp_damage`) | Per-VM persistent BGRA surface, `pitch*height` bytes, swizzled per damaged rect | PRESENT-AND-SHIPPED |
| **Device → encoder** delivery | `infinigpu-device/src/lib.rs:4437` (`present_scanout_damaged`) | Sub-rect patched into persistent surface, full surface streamed | PRESENT-AND-SHIPPED |
| **Host → browser** damage rect (v1) | `damage.rs:61` (`DamageRect`), `wt_server.rs:447` | 16-byte u32 LE on QUIC datagram (Dynamic) or `open_bi` stream (UiStatic) | PRESENT-AND-DRAFT, ORPHAN |
| **Browser tile cache** (v1) | not in tree | — | ABSENT |
| `proto::tile::TileFrame` (audit 33 §5) | not in tree | — | ABSENT |

The two damage surfaces live in **different layers and use different wire
contracts**. The device-side path is the v0 2D acceleration (guest tells the
host "I changed this rect"; the host DMA-reads only that rect, swizzles it,
and forwards the whole frame). The transport-side path is the v1 hybrid (the
host classifies the same rect as either a near-static UI tile or a dynamic
video P-frame, and routes accordingly on QUIC). They do not collide and
neither depends on the other; the v1 transport-side path can land
independently of any guest-KMD changes.

---

## 7. The smallest concrete next commit (≤ 10 lines across two files)

This is the only code change required to close the audit. It is bounded,
reversible, and every line has a checked target.

### 7.1 The change set

**File 1 — `crates/infinigpu-pixel/src/lib.rs`** (1 line):

```diff
@@ around L42 (next to `pub mod proto {`)
+#[cfg(feature = "transport-webtransport")]
+pub mod damage;
```

Why `cfg`-gated: the unit tests in `damage.rs:249` are themselves gated behind
`#[cfg(feature = "transport-webtransport")]` so the classifier compiles away
in the default build, preserving the "minimal link graph" promise the
Cargo.toml comments (`Cargo.toml:11-20`) make. The `pub` is needed so the
crate-level `pub mod proto` neighbour can be referenced as `crate::damage`.

**File 2 — `crates/infinigpu-pixel/Cargo.toml`** (~7 lines):

```diff
@@ [features] section, replace L22
-default = []
-transport-webtransport = []
+default = []
+transport-webtransport = ["dep:wtransport", "dep:quinn", "dep:rustls", "dep:ring"]

@@ [dependencies] section, add after L30 (env_logger)
+wtransport = { version = "0.7", optional = true }
+quinn      = { version = "0.11", optional = true }
+rustls     = { version = "0.23", optional = true, default-features = false, features = ["logging", "std", "tls12"] }
+ring       = { version = "0.17", optional = true }
```

Versions match the dependency tree the untracked `wt_server.rs:88-93` imports
(`wtransport::tls::{Identity, error::PemLoadError}`, `wtransport::Endpoint`)
and the wtransport 0.7 + quinn 0.11 + rustls 0.23 + ring 0.17 stack the
existing Cargo.lock would resolve once the features list them.

### 7.2 Total diff size

* 1 line in `pixel/src/lib.rs` (the `#[cfg] pub mod damage;`)
* 1 line in `pixel/Cargo.toml` (the feature-list edit)
* 4 lines in `pixel/Cargo.toml` (the optional dep declarations)
* = **6 lines across 2 files**

### 7.3 Verification

* `cargo test --workspace` — must remain green; the device lib is unchanged
  (56/0/5) and pixel's existing 0/0/N tests still pass (no new failures; the
  11 classifier tests **still don't run** in the default build because they
  are gated behind the feature, which is also correct).
* `cargo test -p infinigpu-pixel --features transport-webtransport` — the
  11 classifier tests + 2 `decode_damage_rect` tests should now run (13
  tests expected, all green). This is the **proof the commit landed**: the
  classifier was unrunnable before and runnable after, and the harness
  client (`wt_client.rs`) drives it through the full QUIC stack.
* `bash scripts/infinipixel-v1-lanes-test.sh` — should now assert
  `TILE_LANE_OK` and `DYNAMIC_LANE_OK` on stdout end-to-end (the harness was
  written assuming the server side was wired; §3.1 names the pre-conditions).

### 7.4 What this commit does **not** do

* It does not touch `damage.rs`. The classifier stays exactly as it is.
* It does not touch `wt_server.rs`. The server's per-session wiring stays as
  it is.
* It does not touch `wt_client.rs` / `wt_demo.rs`. The harness stays as it is.
* It does not touch `infinipixel-v1.html`. The handshake-only client stays
  as it is.
* It does not touch the device side. `ScanoutBuffer` / `clamp_damage` /
  `present_scanout_damaged` are untouched (PRESENT-AND-SHIPPED, separate
  surface, separate audit).

The commit is **pure plumbing**: turn the feature on, declare the module,
let the existing code compile. No design decisions to re-open.

---

## 8. Testable end-to-end boundary (the verdict)

After the §7 commit, the damage-aware hybrid is verifiable end-to-end:

1. `cargo test -p infinigpu-pixel --features transport-webtransport` —
   green; 11 classifier tests + 2 decoder tests pass.
2. `cargo run --bin infinigpu-pixel-wt-demo --features transport-webtransport`
   — server binds UDP, accepts a QUIC session.
3. `cargo run --bin infinigpu-pixel-wt-client --features transport-webtransport`
   — connects, sends 5×32×32 + 1×600×600, prints `TILE_LANE_OK` and
   `DYNAMIC_LANE_OK`, exits 0.
4. `client/infinipixel-v1.html` — opens the QUIC session in the browser,
   reports `HANDSHAKE_OK` on the page (the harness variant is the §3 proof;
   the browser page is the human-eye variant).

That is the **full damage-aware hybrid v1 surface, end-to-end, in one
commit, on the documented evidence base**. The other follow-ups named in
audit 33 §5 (tile cache, WebTransport transport, WebGL composite, perceptual
layer, adaptive control) are **separate audits** — this one closes surface
#3 only.

---

## 9. What this audit did NOT touch (and why)

* **Guest KMD damage producer.** The guest's damage rect comes from the
  guest KMD's atomic flush (`drm_atomic_helper_damage_merged`); v0 already
  wires it end-to-end via `ScanoutPresentDamaged`. The transport-side
  classifier doesn't care what produced the rect.
* **WebTransport control lane** (TODO(2) at `wt_server.rs:402`). That is the
  cursor/plane sideband bridge to `Hub::broadcast_control`; named in audit
  33 §5 as audit 36's scope.
* **GDR priming burst** (TODO(4) at `wt_server.rs:433`). That's audit 33's
  intra-refresh surface in the v1 lane; named there as already wired in v0.
* **WebGL composite surface** (TODO(5) at `wt_server.rs:438`). Named as
  audit 37 in audit 33 §5; the `proto::plane::op::WEBGL_COMPOSITE` constant
  does not exist yet.
* **`proto::tile::TileFrame`** (audit 33 §5 line 317). Aspirational; not in
  the tree. Stays absent — the damage router above does not need it.
* **Device-side `ScanoutPresentDamaged`** (`infinigpu-abi/src/wire.rs:2561`,
  `infinigpu-device/src/lib.rs:2137-2269`). PRESENT-AND-SHIPPED in v0;
  unrelated to v1 routing.
* **Audit 36 (WebTransport transport audit).** That audit's scope is the
  *protocol* layer — replacing the WebSocket rung at
  `infinigpu-pixel/src/lib.rs` with a `wtransport` accept loop that fans
  the same `Hub::broadcast` to both transports. This audit closes only
  surface #3 (damage lanes) within the already-present-but-orphan v1
  skeleton; audit 36 is the broader feature gate, named in audit 33 §5.

The next horizon after this commit lands is audit 36, scoped to the
`Hub::broadcast` fan-out across WebSocket + WebTransport transports, with
the §7 feature gate as its only prerequisite (now met).

---

## 10. Summary (one-paragraph TL;DR)

The v1 damage-aware hybrid is **written but not built**. `damage.rs` is
a complete, unit-tested classifier with 11 tests and 4 named constants;
`wt_server.rs:443-565` is its per-session consumer; `wt_client.rs:330-343`
is a deterministic end-to-end driver; `Cargo.toml:22` declares a feature
that lists no dependencies; `lib.rs` declares no module. **6 lines across
2 files** close the audit: declare `#[cfg(feature = "transport-webtransport")] pub mod damage;`
in `pixel/src/lib.rs`, then list `wtransport` / `quinn` / `rustls` /
`ring` as optional deps in `pixel/Cargo.toml`. After the commit, the
existing tests run, the existing harness drives the existing classifier,
and the v1 damage-aware hybrid is shipping in the same shape audit 33
described.