# Audit 39 — TRACK-C: producer-side damage broadcast (horizon δ follow-on)

*Companion to `docs/research/38-tracker-c-vm-gpu-functionality-gap-audit.md` §7.3/§7.4.
Scope: the **single** remaining piece of v1 surface #1 + #3 plumbing — the encoder
drain thread has not yet been wired to `Hub::broadcast_with_damage`. This audit
scopes the smallest reversible first slice, names the helper to add, identifies the
call site, and lays out the verification path.*

*Author note: this is the audit's only purpose — to pin down the contract before
the implementation lands. No code is changed by this report.*

---

## 1. Where audit 38 left horizon δ

Audit 38 §2 named **horizon δ** ("sender-side plumbing: wire enum +
`Hub::broadcast_with_damage` + per-session `DamageLane` task") and §7.3 scoped
its realistic size at ~60–85 lines across `lib.rs` + `wt_server.rs` + one new
test. The two preconditions (`proto::damage::Datagram::DamageTile` and
`Hub::broadcast_with_damage`) were both landed in the same audit, and §7.1
verified the receiver-side dispatch loop is closed at HEAD `0585324`.

The audit 38 closure committed **everything except** the producer-side tile
slicing commitment itself. Specifically, audit 38 §1.6 row 10 said:

> **Sender side: ABSENT** — the v1 surface #1 docstring at `wt_server.rs:33-41`
> names the future `DamageLane` task that subscribes to `Hub::broadcast` and
> writes `Datagram::DamageTile { x, y, w, h, payload }` to the QUIC datagram
> surface, but no such task exists.

This was true at the time, and `HEAD 76c4d68` (which now sits ~6 commits ahead
of `0585324`) is **only slightly closer**: the `DamageLane` task is fully wired
at `wt_server.rs:466-516`, the wire envelope `proto::damage::Datagram::DamageTile`
lives at `lib.rs:163-172`, the `Hub::broadcast_with_damage` Hub fan-out method
lives at `lib.rs:1330-1360`, and two unit tests (`broadcast_with_damage_enqueues_to_subscribers`
at `lib.rs:2924`, `broadcast_with_damage_skips_dead_client` at `lib.rs:2956`)
prove the Hub-side contract. **The only thing missing is the producer-side
caller.** Audit 38 §7.4 calls this out as the deferred commitment and grants the
access-unit-granularity waiver — the lane may ship a full-frame `DamageTile`
until encoder-side tile slicing lands behind a future audit.

This audit (39) scopes that single remaining piece.

---

## 2. Current state of the producer side (what is, and is not, in HEAD)

### 2.1 What is wired end-to-end (verified at HEAD `76c4d68`)

| Piece | Location | Status |
|---|---|---|
| Wire enum `proto::damage::Datagram::DamageTile { x, y, w, h, payload }` | `lib.rs:163-172` | shipped, `HEADER_LEN = 16` at `lib.rs:150`, encode helper at `lib.rs:178-189` |
| `Datagram::rect()` accessor → typed `DamageRect` | `lib.rs:195-200` | shipped |
| `Hub::broadcast_with_damage(msg, rect, keyframe)` | `lib.rs:1330-1360` | shipped, gated on `transport-webtransport` |
| Per-client damage FIFO `ClientQueueInner::damage` | `lib.rs:993` (`VecDeque<(DamageRect, Arc<[u8]>)>`) | shipped, `push_damage` at `lib.rs:1121`, `pop_damage` at `lib.rs:1144` |
| Per-session `DamageLane` bridge (`spawn_blocking` → mpsc → writer) | `wt_server.rs:466-516` | shipped; writes `Datagram::DamageTile { x, y, w, h, payload }.encode()` to `session.send_datagram` |
| `DamageLane active (conn=N, peer=…)` parseable log line | `wt_server.rs:498-503` | shipped |
| Receiver-side classifier (`Dynamic` → datagram, `UiStatic` → fresh `open_bi`) | `wt_server.rs:733-781` | shipped; audit 38 §7.1 verified state |
| Two unit tests proving `Hub::broadcast_with_damage` reach + dead-client eviction | `lib.rs:2924`, `lib.rs:2956` | shipped + passing |

### 2.2 What is missing (the single open gap)

The encoder drain thread at `lib.rs:2166` calls `hub.broadcast(hdr.message(&au.data), au.keyframe)` — and only that. Nothing in the tree calls `hub.broadcast_with_damage(...)` from production code. The per-session `DamageLane` bridge (`wt_server.rs:487-516`) is therefore starved: every WebTransport session sits in the handshake closure with `pop_damage()` parked forever on a condvar that never fires.

Search-confirmed at HEAD `76c4d68`:

```
$ rg "broadcast_with_damage" --type rust
crates/infinigpu-pixel/src/lib.rs:139    /// verified state). Today the only caller-side counterpart is `Hub::broadcast_with_damage`
crates/infinigpu-pixel/src/lib.rs:1327   /// prototype. The unit test in `tests::broadcast_with_damage_enqueues_to_subscribers` calls
crates/infinigpu-pixel/src/lib.rs:1330   pub fn broadcast_with_damage(
crates/infinigpu-pixel/src/lib.rs:2924   fn broadcast_with_damage_enqueues_to_subscribers() {
crates/infinigpu-pixel/src/lib.rs:2956   fn broadcast_with_damage_skips_dead_client() {
crates/infinigpu-pixel/src/wt_server.rs:46   ///      hub fan-out method lives at `lib.rs::Hub::broadcast_with_damage`.
crates/infinigpu-pixel/src/wt_server.rs:478   // `Hub::broadcast_with_damage` callback and routes each `(damage_rect, au_bytes)`
docs/research/38-tracker-c-vm-gpu-functionality-gap-audit.md (3 references)
```

The two `lib.rs` callers (L2924, L2956) are unit tests. Every other reference is a docstring or audit. The grep returns zero production callers. That is the gap.

### 2.3 The producer-side call site, in detail

The encoder's drain thread lives inside the closure at `lib.rs:2136-2169` (the `drain` binding in `PixelStreamer::start_encoder_session`). It runs once per `EncoderSession` and is the only thread that sees a finished access unit before it leaves the host. The relevant closure tail is `lib.rs:2144-2169`:

```rust
thread::spawn(move || {
    while let Ok(au) = rx.recv() {
        produced.fetch_add(1, Ordering::Release);
        // ... epoch check (supersession) ...
        if epoch.load(Ordering::Acquire) != my_epoch {
            continue;
        }
        let flags = if au.keyframe { proto::flags::KEYFRAME } else { 0 };
        let hdr = FrameHeader { flags, codec, frame_seq: au.seq as u32,
                                width: w as u16, height: h as u16,
                                pts_us: au_pts(&stamps, au.seq, us_per_frame),
                                payload_len: au.data.len() as u32 };
        hub.broadcast(hdr.message(&au.data), au.keyframe); // ← lib.rs:2166
    }
    alive.store(false, Ordering::Release);
})
```

The closure already has `w`, `h`, `hub`, `au` in scope. The change is local: a single line (plus, optionally, a sibling line for the damage path). No closure-capture changes are required.

---

## 3. The smallest reversible first slice

### 3.1 What we are adding

1. **`DamageRect::full_frame(w, h)`** — a 5-line helper on `crates/infinigpu-pixel/src/damage.rs`. Returns `DamageRect { x: 0, y: 0, w, h }` (with the trivial guard `if w == 0 || h == 0 → empty rect`, mirroring `is_empty()`). Lives in the `impl DamageRect` block at `damage.rs:72-115`. No public-API impact outside the crate — `DamageRect` is re-exported only inside `lib.rs` and `wt_server.rs` (and the `wt_client` demo binary uses its own copy).

2. **One sibling line in the drain thread** at `lib.rs:2166`, gated behind `#[cfg(feature = "transport-webtransport")]` (so the default WebSocket-only build keeps the existing `hub.broadcast(...)` call and adds nothing). When the feature is enabled, the drain thread:
   - Computes the framed bytes once: `let bytes = hdr.message(&au.data);` (moved up from the inline arg).
   - Calls `hub.broadcast(bytes.clone(), au.keyframe)` — unchanged semantics, WebSocket drains + WebTransport video bridge keep receiving on the video FIFO.
   - Calls `hub.broadcast_with_damage(bytes, DamageRect::full_frame(w, h), au.keyframe)` — new at this site, ships a `DamageTile` on the QUIC unreliable surface through the per-session `DamageLane`.

   The cost is **one extra `Vec<u8>::clone` per access unit**, which at 60 fps and ~50 kB/frame is ~3 MB/s of garbage — wasteful but reversible and provably correct. The optimization (share an `Arc<[u8]>` across both Hub methods, removing the clone) is a separate follow-on behind audit 39 §6.2.

3. **One new unit test** on `lib.rs` next to the two existing `broadcast_with_damage_*` tests, asserting that `DamageRect::full_frame(w, h)` produces the expected `(0, 0, w, h)` tuple — 8 lines including setup and the trivial `assert_eq!`. No new test for the drain thread itself (testing `std::thread::spawn` + the Hub side-effect requires the existing harness, which is already exercised by the two unit tests above).

### 3.2 What this is, and what it is NOT

- **It IS**: a 1-line change to the only producer-side call site (`lib.rs:2166`), plus a 5-line helper. The wire shape, the Hub fan-out, the per-client FIFO, the per-session `DamageLane` bridge, and the receiver-side classifier are all already shipped and already tested — audit 39 is the smallest possible slice that completes the producer-side plumbing.
- **It is NOT**: encoder-side tile slicing. Audit 38 §7.4 explicitly waives that for horizon δ:
  > *Horizon δ is acceptable to land at access-unit granularity (the lane writes the full frame as a single `Datagram::DamageTile` with rect = full frame in the meantime).*
  The damage tile we ship has `rect = full_frame(w, h)`, which is functionally a full P-frame with a redundant 16-byte rect prefix. The receiver's decoder at `wt_server.rs:738-742` will read the prefix, classify it as `DamageClass::Dynamic` (because `area() > STATIC_MAX_AREA`, see `damage.rs:220`), and re-emit the payload verbatim on the QUIC datagram surface — which is exactly what the video FIFO would have done via the reliable bidi. The browser receives the same access unit twice (once on the unreliable datagram, once on the reliable bidi) and the reliable copy wins. This is the explicit, audited design intent of horizon δ.
- **It is NOT**: a tile-slicing protocol change. The wire shape is unchanged (16-byte rect prefix + framed payload; see `proto::damage::HEADER_LEN = 16` at `lib.rs:150`). The only new bytes on the wire are the 16-byte prefix that the encoder's full-frame P-frame did not carry before.

### 3.3 Diff shape (illustrative — exact form is up to the implementation commit)

```rust
// crates/infinigpu-pixel/src/damage.rs, in `impl DamageRect`:
#[inline]
pub fn full_frame(w: u32, h: u32) -> Self {
    Self { x: 0, y: 0, w, h }
}
```

```rust
// crates/infinigpu-pixel/src/lib.rs, in the drain-thread closure at L2144-2169:
thread::spawn(move || {
    while let Ok(au) = rx.recv() {
        produced.fetch_add(1, Ordering::Release);
        if epoch.load(Ordering::Acquire) != my_epoch { continue; }
        let flags = if au.keyframe { proto::flags::KEYFRAME } else { 0 };
        let hdr = FrameHeader { /* unchanged */ };
        let bytes = hdr.message(&au.data);
        hub.broadcast(bytes.clone(), au.keyframe);
        #[cfg(feature = "transport-webtransport")]
        hub.broadcast_with_damage(bytes, crate::damage::DamageRect::full_frame(w, h), au.keyframe);
    }
    alive.store(false, Ordering::Release);
})
```

That is the entire change. Two files, ~10 LOC total.

---

## 4. Honest accounting: what the small slice proves, and what it does not

### 4.1 What the slice proves

1. **The wire envelope is exercised end-to-end.** A live WebTransport session's `DamageLane` task (`wt_server.rs:487-516`) receives a real `(rect, payload)` pair, encodes it as `Datagram::DamageTile`, and ships it on `session.send_datagram`. The browser can read the 16-byte rect prefix and the remainder as the full access unit. This is the parseable proof audit 38 §2 horizon δ promised.
2. **The per-client damage FIFO shed policy is exercised under load.** `push_damage` at `lib.rs:1121` (the bounded cap + drop-oldest contract) is already tested at `lib.rs:2883`. With the drain thread feeding it for real, a slow QUIC client gets its damage backlog shed exactly the way the comment at `lib.rs:1353-1358` describes — recovery at the next periodic IDR with no stall on the vfio-user callback thread.
3. **The `last_keyframe` cache populates from the damage path too.** `Hub::broadcast_with_damage` at `lib.rs:1338-1340` mirrors `broadcast`'s keyframe-cache update. A WebTransport client that joins mid-stream and lands on the damage FIFO branch (e.g. a resize that misses the video FIFO path) still gets a decodable IDR primed by `register_client` at `lib.rs:1396-1398`.

### 4.2 What the slice does NOT prove (and is not expected to)

1. **Encoder-side tile slicing.** The encoder still produces one full P-frame per access unit and the damage rect is always `(0, 0, w, h)`. There is no `encoder_rect` in `lib.rs:2166` because there is no encoder-side knowledge of damage to slice at. Audit 39 does not land that — it is a separate commitment (audit 38 §4.1 names it as "encoder clamping each P-frame to its damage rect") and requires:
   - The `infinigpu-pixel/src/lib.rs` `ENCODE` path to participate (today it forwards BGRA frames to ffmpeg without inspecting them).
   - The encoder side to learn the host KMS scanout damage rect per frame (requires a new v1 surface — the VM-side KMS damage producer — which is its own ADR).
   - The classifier to be moved upstream of the drain thread so the dispatch decision happens BEFORE the encoder commits to producing a full P-frame.
2. **Wire-byte savings.** Until tile slicing lands, every frame carries its full payload on the unreliable surface in addition to its full payload on the reliable bidi. There is no bandwidth win in this slice — there is only **plumbing**. The wire-byte savings arrive when tile slicing lands behind audit 39 §6.2.
3. **Loss recovery / retransmit.** The unreliable QUIC datagram surface does not retransmit. With a full-frame rect on the wire, a lost datagram is a lost frame on that lane, and the reliable bidi copy is the backstop. The interplay between the two lanes (does the receiver skip the unreliable copy if it gets the reliable one? does the reliable copy include a "frame_seq N was lost on the unreliable lane" hint?) is not part of audit 39 — it is part of the v1 ADR's adaptive-control rung.

### 4.3 What the slice risks (reversibility check)

The slice is fully reversible by reverting the one drain-thread edit (`lib.rs:2166`). The `DamageRect::full_frame` helper is an additive API surface that does not change any existing behavior. The `broadcast_with_damage` Hub method is already shipped and gated behind `#[cfg(feature = "transport-webtransport")]` — adding a caller inside a feature-gated branch has no effect on the default WebSocket-only build. Worst-case failure mode: the damage FIFO overflows a slow client and the log line `slow client shed its damage backlog; resyncs at next periodic IDR` fires, which is the same behavior the Hub-side comment at `lib.rs:1353-1358` already describes as acceptable.

---

## 5. Verification (the smallest test that proves the slice)

### 5.1 Static checks

- `cargo check -p infinigpu-pixel` (default features): no change, the `#[cfg(feature = "transport-webtransport")]` branch is dead and the existing `hub.broadcast(...)` call is the only broadcast.
- `cargo check -p infinigpu-pixel --features transport-webtransport`: the drain thread now compiles both call sites; the existing `broadcast_with_damage` unit tests at `lib.rs:2924`, `lib.rs:2956` continue to pass; the new `full_frame` unit test (below) passes.

### 5.2 New unit test (~8 lines)

Add to the test module near `lib.rs:2924` (next to the other `broadcast_with_damage_*` tests):

```rust
#[test]
fn damage_rect_full_frame_helper() {
    use crate::damage::DamageRect;
    let r = DamageRect::full_frame(1920, 1080);
    assert_eq!(r, DamageRect { x: 0, y: 0, w: 1920, h: 1080 });
    // Empty-rect guard mirrors is_empty().
    assert!(DamageRect::full_frame(0, 720).is_empty());
    assert!(DamageRect::full_frame(1280, 0).is_empty());
}
```

That is the only new test. The drain-thread change does not get its own unit test — testing a `std::thread::spawn` body requires either live ffmpeg (out of scope for cargo test) or a refactor that pulls the body into a free function (which is wider than audit 39's scope and would invert the dependency).

### 5.3 Integration: the existing harness is enough

The end-to-end proof is the same harness that already exercises the receiver-side path: `scripts/infinipixel-v1-test.sh` and the `crates/infinigpu-pixel/src/bin/wt_client.rs` binary. With audit 39's slice landed, the `wt_client`'s receive loop will see damage datagrams with `(rect.x, rect.y, rect.w, rect.h) = (0, 0, w, h)` for every emitted access unit — a parseable proof that the per-session `DamageLane` task is no longer parked forever. The harness log lines that assert this are `infiniPixel WebTransport: damage lane active (conn=N, peer=…)` (per-session startup) and `infiniPixel WebTransport: damage datagram send failed (...) — ending damage lane` (per-teardown). Both are already shipped at `wt_server.rs:498-503` and `wt_server.rs:512-516`.

---

## 6. What audit 39 does NOT do (explicit non-goals)

### 6.1 Not in this slice

- **Encoder-side tile slicing.** Audit 38 §4.1. Requires encoder-side damage knowledge, which requires the v1 KMS damage producer — a new ADR.
- **The `broadcast_with_damage` taking `Arc<[u8]>` extension** that would let both Hub methods share one allocation. The current `Vec<u8>` interface is preserved by the smallest slice; the `Arc<[u8]>` extension is a separate ~25-line refactor of the Hub public surface and is explicitly listed as a follow-on in §6.2.
- **Conditional routing based on whether any WebTransport client is connected.** Today the drain thread unconditionally calls both `broadcast` (always) and `broadcast_with_damage` (when the feature is on). The damage FIFO is per-client and bounded (see `push_damage` at `lib.rs:1121`), so an empty client list is a no-op (the retain loop in `broadcast_with_damage` at `lib.rs:1342-1351` is a zero-iteration no-op). A more sophisticated "if any WT client → also write to damage FIFO" check is a micro-optimization not worth the conditional branch.
- **Reliable-bidi + unreliable-datagram deduplication on the receiver.** With audit 39's slice, the receiver gets every frame on both surfaces and discards the unreliable copy because the reliable copy arrived first. The deduplication is implicit (the decoder ignores a frame if its `frame_seq` is older than the last decoded). Making it explicit (skip the unreliable copy if the reliable one is buffered) is part of the v1 adaptive-control rung.

### 6.2 Follow-on work (audit 40 candidate)

If the user wants wire-byte savings after audit 39, the next slice is:

| File | Change | Lines |
|---|---|---|
| `lib.rs` (Hub) | `pub fn broadcast_with_damage_arc(&self, msg: Arc<[u8]>, rect, keyframe)` and `pub fn broadcast_arc(&self, msg: Arc<[u8]>, keyframe)` accepting shared `Arc<[u8]>` | ~20 |
| `lib.rs` (drain thread) | Compute `let bytes: Arc<[u8]> = Arc::from(hdr.message(&au.data).into_boxed_slice());` once and pass to both `*_arc` methods | ~3 |
| `lib.rs` (encoder) | Same helper for the `last_keyframe` cache update (currently happens twice with two separate `Arc::from(...)` calls inside `broadcast` and `broadcast_with_damage`) | ~5 |
| **Total** | | **~25–30 LOC + 1 test** |

That removes the per-frame double allocation. Audit 39 does not block on it; the slice is honest at access-unit granularity with full-frame rect on the wire.

---

## 7. Concrete next steps (smallest first, all reversible)

1. **Add `DamageRect::full_frame(w, h)`** to `crates/infinigpu-pixel/src/damage.rs` (~5 lines, no public-API change outside the crate). Add the `damage_rect_full_frame_helper` unit test (~8 lines).
2. **Wire the drain thread** at `crates/infinigpu-pixel/src/lib.rs:2166` to also call `hub.broadcast_with_damage(bytes, DamageRect::full_frame(w, h), au.keyframe)`, gated behind `#[cfg(feature = "transport-webtransport")]`. The existing `hub.broadcast(bytes.clone(), au.keyframe)` call is preserved so WebSocket clients + WebTransport video bridge keep working unchanged.
3. **Run `cargo test -p infinigpu-pixel`** (default features) — must pass with no behavior change. Then `cargo test -p infinigpu-pixel --features transport-webtransport` — must pass with the new test added and the existing two `broadcast_with_damage_*` tests still green.
4. **Smoke test on the lab**: `scripts/infinipixel-v1-test.sh` — confirm the `wt_client` log shows damage datagrams with `(0, 0, w, h)` arriving on the QUIC unreliable surface for every encoded frame. No code change in `wt_client` is needed; the proof is in the existing log lines.
5. **(Follow-on, optional)** Audit 40: share the `Arc<[u8]>` across both Hub methods to remove the per-frame double allocation. ~25 LOC + 1 test.

Total for audit 39: **~10 LOC + 1 test, two files, one feature gate, no public API change outside the crate.**

---

*Audit 39 written at HEAD `76c4d68`. No code was changed by this report. The drain-thread
change and the `DamageRect::full_frame` helper are the only commitments; everything else
named above (wire envelope, Hub method, per-session `DamageLane` task, classifier,
decoder) is already shipped and already verified at the line ranges cited.*

*Companion files (anchors verified at HEAD `76c4d68`):*
- *Audit 38 (horizon δ scoping + §7.4 access-unit waiver): `docs/research/38-tracker-c-vm-gpu-functionality-gap-audit.md`*
- *Producer-side call site: `crates/infinigpu-pixel/src/lib.rs:2166`*
- *Hub method: `crates/infinigpu-pixel/src/lib.rs:1330-1360`*
- *Wire enum + encoder: `crates/infinigpu-pixel/src/lib.rs:163-200`*
- *Per-client damage FIFO: `crates/infinigpu-pixel/src/lib.rs:993, 1121, 1144`*
- *Per-session `DamageLane` bridge: `crates/infinigpu-pixel/src/wt_server.rs:466-516`*
- *Receiver-side classifier dispatch: `crates/infinigpu-pixel/src/wt_server.rs:733-781`*
- *DamageRect + classifier: `crates/infinigpu-pixel/src/damage.rs:55-138, 162-246`*
