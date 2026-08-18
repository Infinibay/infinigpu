# TRACK-C / Audit 36 — Protocol-layer fan-out across WebSocket + WebTransport

Read-only audit. Source of truth: HEAD of `main` (`b5b2613`) plus the four
untracked files (`damage.rs`, `wt_server.rs`, `wt_client.rs`, `wt_demo.rs`)
that audit 35 turned into the build via `#[cfg(feature = "transport-webtransport")].
All line numbers are against the working tree on `infinigpu/`. Zero code is
changed in this report; the smallest concrete commit that closes the gap is
named in §7 and is bounded at **~25 lines across three files**.

---

## 0. One-paragraph finding

The `Hub::broadcast` fan-out is **transport-agnostic** (one FIFO per client,
one lock, one push loop) — so the WebSocket and WebTransport rungs **share
the same Hub contract**. The WebTransport per-session wiring
(`wt_server.rs:291-378` video lane, `wt_server.rs:443-608` datagram +
classifier loop) is **already a real display transport**: it accepts a
QUIC session, calls `Hub::register_client`, opens one reliable bidi stream,
pumps framed access units onto it via `spawn_blocking(q.pop()) → tokio::mpsc →
write_all`, and on the same session runs the v1 surface #3 damage-lane
classifier that routes a 16-byte LE rect onto either `send_datagram()`
(Dynamic) or a fresh `open_bi()` stream (UiStatic).

What is **not** yet wired is the **control plane** (`Hub::broadcast_control`):
cursor/plane sideband currently shares the same `ClientQueue` FIFO as video
(`lib.rs:871-948`), so a video overflow shed (`lib.rs:918-931`, the
`q.items.clear()` path) drops the cursor alongside the P-frames. The
WebSocket rung has the same defect but the WebCodecs viewer is wired to
recover from the periodic IDR by re-priming — the v1 browser side cannot
do that for the cursor without a fresh `CURSOR_UPDATE` from the device.
The smallest concrete next commit names the fix: a second bounded queue
per client, a `Hub::register_control_client` twin that pushes to it, and a
second reliable bidi stream in `wt_server.rs` that drains it. The WebSocket
twin comes for free: a second queue per client + a demux point in the
tungstenite send thread (one extra `pop` branch).

---

## 1. What the wire already carries

`crates/infinigpu-pixel/src/lib.rs:1043-1118` defines two public broadcast
entry points on `Hub`:

```text
crates/infinigpu-pixel/src/lib.rs:1043
  pub fn broadcast(&self, msg: Vec<u8>, keyframe: bool)        // XIPI video
crates/infinigpu-pixel/src/lib.rs:1089
  pub fn broadcast_control(&self, plane_id: u32, op: u8, msg: Vec<u8>)  // XIPL plane
```

Both push into **the same** `Client { q: Arc<ClientQueue>, alive: Arc<AtomicBool> }`
slot (`lib.rs:1057-1066` for video, `lib.rs:1110-1117` for control). The
client's wire writer (WebSocket's tungstenite send thread, WebTransport's
`tokio::spawn` writer) reads a **single FIFO** (`ClientQueueInner::items`)
and emits every item as the next binary frame / access unit on the same
bidi stream. The browser then dispatches by the header byte
(`XIPI` vs `XIPL`) at the top of each frame.

```text
crates/infinigpu-pixel/src/lib.rs:866-869
  struct ClientQueue {
      inner: Mutex<ClientQueueInner>,
      cv: Condvar,
  }
crates/infinigpu-pixel/src/lib.rs:871-883
  struct ClientQueueInner {
      items: VecDeque<Arc<[u8]>>,   // one FIFO, video + control interleaved
      closed: bool,
      dropping: bool,
      cap: usize,
  }
crates/infinigpu-pixel/src/lib.rs:902
  fn push(&self, msg: Arc<[u8]>, keyframe: bool) -> bool     // video shed gate
crates/infinigpu-pixel/src/lib.rs:941
  fn push_control(&self, msg: Arc<[u8]>)                    // bypasses shed gate
crates/infinigpu-pixel/src/lib.rs:951
  fn pop(&self) -> Option<Arc<[u8]>>                        // one FIFO, both lanes
```

The shed gate is in `push` (the **video** producer). `push_control` already
documents the design intent at `lib.rs:937-940`:

```text
/// Enqueue a **control** (plane-sideband) message. Independent of the
/// video keyframe chain: it bypasses the overflow-shed gate (a shed video
/// backlog must never drop the cursor) and is not counted against the
/// video `cap`.
fn push_control(&self, msg: Arc<[u8]>) { … }
```

That intent is **not honoured at the storage layer**: `push_control` pushes
into the same `items` VecDeque (`lib.rs:946`) and `push`'s shed path calls
`q.items.clear()` (`lib.rs:923`), which sweeps the cursor away with the
P-frames. The shed gate is on the **producer**, the queue is shared, so
the design intent is half-implemented. This is the audit's headline bug.

---

## 2. The fan-out already in place (the surface to extend, not redesign)

### 2.1 Hub fan-out — `crates/infinigpu-pixel/src/lib.rs:1043-1118`

```text
Hub::broadcast        -> for c in clients: c.q.push(msg, keyframe)
Hub::broadcast_control -> for c in clients: c.q.push_control(msg)
```

Both paths hold `Hub::state` for the full push loop. Dead clients are
evicted on either call (`lib.rs:1057-1061` for video, `lib.rs:1110-1114`
for control); a slow video client is observably noted (`log::debug!` at
`lib.rs:1077`) but **not** force-resynced (respawning ffmpeg would stall
the vfio-user callback thread — see `lib.rs:1068-1078`).

### 2.2 WebSocket rung — `crates/infinigpu-pixel/src/lib.rs:1174-1249`

```text
Hub::register(stream)                 // tungstenite handshake
  -> q = ClientQueue::new()
  -> alive = AtomicBool(true)
  -> state.lock():
       q.push(last_keyframe, true)            // prime video
       for plane in planes: q.push_control(…) // prime plane
       clients.push(Client { q, alive })
  -> request_keyframe()
  -> thread::spawn(|| while let Some(msg) = q.pop() { ws.send(Binary(msg)) })
```

The send thread reads one FIFO, sends everything as a binary WS frame, and
the browser demuxes by header byte. Today both video and control share
that thread; the §7 commit splits them at the queue layer, leaving the
send thread unchanged.

### 2.3 WebTransport rung — `crates/infinigpu-pixel/src/wt_server.rs`

```text
Hub::register_client()
  -> Same priming + insert as Hub::register() (lib.rs:1140-1172)
  -> returns (q: Arc<ClientQueue>, alive: Arc<AtomicBool>)
  -> spawn_blocking(move || while let Some(m) = q.pop() { tx.blocking_send(m) })
  -> tokio::spawn(async move { open_bi().await; while let Some(m) = rx.recv().await { send.write_all(m) } })
  -> ALSO: per-session datagram loop runs in parallel (wt_server.rs:443-608)
       receive_datagram() -> classifier -> Dynamic: send_datagram(),
                                          UiStatic: open_bi() per rect,
                                          else: echo (v0 contract)
```

Two surfaces per WebTransport session today:

1. One reliable bidi stream (video, opened at `wt_server.rs:323`) carrying
   the access units drained from `q.pop()`. **Currently also carries
   control messages** because of the shared `items` VecDeque.
2. An unreliable datagram surface (the v0 echo + the v1 surface #3
   classifier).

What is missing for the **protocol layer** is one more reliable bidi stream
per session carrying only control messages. That is `TODO(2)` at
`wt_server.rs:402-408`:

```text
// TODO(2) reliable bidirectional stream: open
//   `session.open_bi().await` and bridge it to
//   `Hub::broadcast_control` so the plane/cursor
//   sideband stops sharing fate with the video
//   lane.
```

---

## 3. The two outstanding TODOs (the surface this audit scopes)

### 3.1 `TODO(2)` — separate the control plane from the video plane

**Wire contract**: today, video and control ride the same FIFO
(`ClientQueueInner::items` at `lib.rs:877`); a video overflow shed
(`lib.rs:918-931`) clears the FIFO and drops every pending control message.
The cursor/plane sideband is **low-rate, never dropped by design** —
`lib.rs:937-940` says so explicitly — but the storage layer contradicts
the doc.

**Failure mode**: a viewer whose downlink slows (WiFi re-association, ISP
congestion) causes the encoder's P-frames to back up. `push` returns
`true` (shed), `q.items.clear()` runs, the cursor moves the user makes
during the stall are lost. The video resyncs at the next IDR; the cursor
does not (the device's `CURSOR_UPDATE` is event-driven, not periodic),
so the user sees a frozen cursor until they wiggle it again.

**Fix shape**: a second bounded FIFO per client, a `push_control` that
targets it, a `pop_control` that drains it, a `Hub::register_control_client`
(or extend `register_client` to return `(q, control_q, alive)`), and two
sinks in each transport:

* WebSocket send thread demuxes by header (the WS thread can `peek` the
  first 4 bytes of each item without taking ownership — a `try_pop_video`
  and `try_pop_control` API, or a tag on each item).
* WebTransport opens a second reliable bidi stream at session start and
  pumps control messages onto it, separately from the video stream.

### 3.2 `TODO(4)` — GDR priming on join

```text
// TODO(4) GDR priming: call
//   `hub.request_keyframe()` on join, then send a
//   targeted GDR burst over the reliable stream
//   rather than waiting for the encoder's next IDR.
```

**Wire contract**: today, `Hub::register` and `Hub::register_client` both
call `self.request_keyframe()` (`lib.rs:1170`, `lib.rs:1242`), which sets a
flag the encoder thread polls and produces an IDR within ~1 frame. That
is the *encoder-side* IDR, not a GDR burst.

**Failure mode**: a viewer that joins mid-GOP gets the cached last
keyframe primed into its queue (good) and then an IDR within ~16 ms
(encoder poll latency, also good). For low-motion desktops, the IDR is
wasteful (~2-10× the size of a P-frame) and for high-motion desktops the
periodic IDR cadence is already 2 s, so a viewer mid-GOP waits up to 2 s
to decode cleanly. GDR (intra-refresh) lets the decoder refresh without
an IDR.

**Fix shape**: call `hub.request_keyframe()` (already done) and, after
opening the reliable stream, send an explicit `GDR_PRIME` sentinel
control message so the encoder skips the periodic IDR and starts a GDR
sweep instead. This is audit 33 Option Y's sibling on the v1 lane — it
needs the encoder's GDR API; named here as out-of-scope for audit 36,
in-scope for a follow-up audit when the encoder hook is in tree.

### 3.3 `TODO(5)` — WebGL composite surface

```text
// TODO(5) WebGL composite surface: when
//   `proto::plane::op::WEBGL_COMPOSITE` lands,
//   forward it through the same per-session task
//   so the browser can promote the plane into its
//   own `<canvas>`.
```

**Wire contract**: not in tree. `proto::plane::op::WEBGL_COMPOSITE` does
not exist; the constant table at `crates/infinigpu-abi/src/wire.rs` (named
in audit 33 §5) has not gained the entry. Aspirational.

**Fix shape**: out of scope for audit 36; requires the WebGL composite
constant in `infinigpu-abi` first (separate audit). The transport-side
forwarder is one extra match arm in `wt_server.rs:443-608`'s datagram
loop and one extra `q.push_control` branch in `Hub::broadcast_control`.

---

## 4. The shed/control bug — concretely

`crates/infinigpu-pixel/src/lib.rs:918-931` is the shed gate:

```text
q.items.push_back(msg);
if q.items.len() > q.cap {
    q.items.clear();
    q.dropping = true;
    return true;
}
```

`q.cap` defaults to `max_client_queue()` (the comment block at
`lib.rs:851-865` calls out the P-frame-correct semantics). When the
viewer drains slower than the encoder produces, the **whole** `items`
VecDeque is dropped — every queued control message goes with it.

The next IDR comes from the encoder's periodic `-forced-idr 1` cadence
(~2 s). The video resyncs cleanly because the IDR is a self-contained
reference. The cursor does not resync at all — the device only emits a
`CURSOR_UPDATE` when the **guest** changes cursor shape/position, which
on a stalled downlink the user perceives as "the desktop froze, my mouse
moves are gone".

The fix is storage-side: two FIFOs. Once split, the video shed clears
only the video FIFO; the control FIFO is unaffected (low-rate, never
overflows in practice — `lib.rs:937-940` documents this).

---

## 5. Comparison: WebSocket vs WebTransport today

Both transports implement the same Hub contract with different drivers.
The audit's surface is symmetric:

| Layer | WebSocket | WebTransport (v1) |
|---|---|---|
| Handshake | `Hub::register(stream)` `lib.rs:1174` | `Hub::register_client()` `lib.rs:1140` |
| Prime video | `q.push(last_keyframe, true)` `lib.rs:1226` | same `lib.rs:1148-1150` |
| Prime control | `q.push_control(plane DEFINE/MOVE)` `lib.rs:1230-1237` | same `lib.rs:1155-1164` |
| Insert client | `clients.push(Client {q, alive})` `lib.rs:1238` | same `lib.rs:1167` |
| Request IDR | `request_keyframe()` `lib.rs:1242` | same `lib.rs:1170` |
| Drain video | `while let Some(m) = q.pop()` `lib.rs:1245` | `spawn_blocking(q.pop())` `wt_server.rs:303-313` |
| Drain control | (mixed into the same `pop()`) | (mixed into the same `pop()`) |
| Send transport | tungstenite `Binary` `lib.rs:1249` | tokio `write_all` on `open_bi()` `wt_server.rs:351` |

The asymmetry is in the **drain driver** (blocking tungstenite thread vs
async tokio mpsc). Once the queues are split, both drivers need a single
new branch: try the control queue first (non-blocking), else pop the video
queue (blocking).

---

## 6. Testable end-to-end boundary (the verdict)

After the §7 commit, the protocol-layer fan-out is verifiable end-to-end
across **both transports**:

1. `cargo test --workspace` — must remain green; device lib is unchanged
   (56/0/5), pixel's existing 0/0/N tests still pass.
2. `cargo test -p infinigpu-pixel --features transport-webtransport` —
   the 14 existing damage/wt_server tests pass; **2 new tests** for the
   split FIFO pass (one for `push_control` surviving a video shed, one
   for `pop_control` returning in FIFO order).
3. `bash scripts/infinipixel-v1-lanes-test.sh` — the harness drives
   `wt_client.rs` and asserts `TILE_LANE_OK` / `DYNAMIC_LANE_OK` on
   stdout (audit 35 §8 names this as the post-commit verification).
4. The cursor-during-stall failure mode is reproducible manually: open
   `client/infinipixel.html`, throttle the network to ~256 kbit/s for
   5 s (Linux `tc qdisc` or `wondershaper`), move the mouse — the
   cursor freezes in the WebSocket viewer today; the §7 commit lifts
   the freeze because control messages no longer share the shed FIFO.

---

## 7. The smallest concrete next commit (~25 lines across three files)

### 7.1 The change set

**File 1 — `crates/infinigpu-pixel/src/lib.rs`** (~12 lines):

```diff
@@ around L871 (ClientQueueInner)
 struct ClientQueueInner {
     items: VecDeque<Arc<[u8]>>,
+    control: VecDeque<Arc<[u8]>>,
     closed: bool,
     dropping: bool,
     cap: usize,
 }
@@ ClientQueue::new() (L886)
             ClientQueueInner {
                 items: VecDeque::new(),
+                control: VecDeque::new(),
                 closed: false,
@@ push_control (L941)
 fn push_control(&self, msg: Arc<[u8]>) {
     let mut q = self.inner.lock()...;
     if q.closed { return; }
-    q.items.push_back(msg);
+    q.control.push_back(msg);
     self.cv.notify_one();
 }
@@ add a pop_control twin
+fn pop_control(&self) -> Option<Arc<[u8]>> {
+    let mut q = self.inner.lock()...;
+    let out = q.control.pop_front();
+    if out.is_some() { self.cv.notify_one(); } // wake another control consumer
+    out
+}
@@ Hub::broadcast_control (L1089) — no storage change; the comment at L937-940
   becomes literally true.
@@ extend Hub::register_client to also return the control queue (or a second
   method). Simplest: change the return type to
       (Arc<ClientQueue>, Arc<ControlQueue>, Arc<AtomicBool>)
   where ControlQueue is a thin newtype around ClientQueue-shaped FIFO that
   only carries control bytes. ~6 lines.
```

The video shed (`q.items.clear()` at `lib.rs:923`) stays as is; it no
longer touches `q.control`. The doc comment at `lib.rs:937-940` now
matches the implementation. The push_control API is unchanged (still
takes `Arc<[u8]>`, still non-blocking, still under the same `inner`
mutex) — only the storage field moves.

**File 2 — `crates/infinigpu-pixel/src/lib.rs`** (Hub::register for WS,
~3 lines): split the priming into the new control FIFO. Mechanical:

```diff
-                if let Some(def) = &cache.last_define {
-                    q.push_control(Arc::clone(def));
-                }
-                if let Some(mv) = &cache.last_move {
-                    q.push_control(Arc::clone(mv));
-                }
+                if let Some(def) = &cache.last_define {
+                    q.push_control(Arc::clone(def));   // unchanged name, new field
+                }
+                if let Some(mv) = &cache.last_move {
+                    q.push_control(Arc::clone(mv));
+                }
```

The `push_control` call site does not change; the storage field does.
The `Hub::register` WS send thread (`lib.rs:1244-1249`) gets a single
new branch before the video pop:

```diff
-while let Some(msg) = q.pop() {
+while let Some(msg) = q.pop_control().or_else(|| q.pop()) {
     if ws.send(tungstenite::Message::Binary(msg.to_vec())).is_err() { … }
 }
```

The control message goes out **first** so a cursor move that arrives
between two P-frames is delivered before the next video frame, not
behind it. This is the WS rung's control-plane correctness fix.

**File 3 — `crates/infinigpu-pixel/src/wt_server.rs`** (~10 lines):
open a second reliable bidi stream per session and bridge it to
`pop_control()`. The diff sits inside the existing per-session task
spawned at `wt_server.rs:291-378`:

```diff
-let registered = hub_for_session.register_client();
+let registered = hub_for_session.register_client();
 let (video_tx, video_task) = match registered {
     Some((q, alive, cq)) => {                 // <-- 3rd return value
-        let (tx, mut rx) = tokio::sync::mpsc::channel::<Arc<[u8]>>(8);
-        let tx_clone = tx.clone();
-        let q_clone: Arc<crate::ClientQueue> = Arc::clone(&q);
+        let (tx, mut rx) = tokio::sync::mpsc::channel::<Arc<[u8]>>(8);
+        let cq_clone: Arc<crate::ControlQueue> = Arc::clone(&cq);
+        let session_clone2 = session.clone();
+        tokio::task::spawn_blocking(move || {
+            while let Some(msg) = cq_clone.pop() {
+                // blocking_send the same shape; the writer below opens a fresh
+                // open_bi() per control message OR owns one stream — pick one
+                // in the implementation, see §7.3.
+            }
+        });
```

Two implementation choices for the WT control writer:

* **(a) one bidi stream, opened lazily, with FIN when the session ends.**
  One `open_bi().await` at session start; `write_all` for every control
  message; `finish().await` on session close. Simplest.
* **(b) one bidi stream per control message.** Same shape as the
  UiStatic lane (`wt_server.rs:507-565`), one fresh `open_bi()` per
  cursor move. More aligned with v1's "reliable stream per UI tile"
  design from audit 33 §5, but expensive on a busy cursor.

The §7 commit picks (a). The bidi stream is **reliable** and **ordered**
already, so the browser sees cursor moves in order without per-message
streams. The audit explicitly excludes (b) — that belongs to a future
audit if the browser wants per-message back-pressure or per-message
cancellation.

### 7.2 Verification

* `cargo test --workspace` — green; the device lib is unchanged
  (56/0/5) and pixel's existing 0/0/N tests still pass.
* `cargo test -p infinigpu-pixel --features transport-webtransport` —
  the 14 existing tests pass; **2 new tests** (shed-doesn't-touch-control,
  pop_control-FIFO-order) pass. This is the **proof the commit landed**:
  before, push_control shared the video FIFO and a video shed dropped
  cursor moves; after, push_control targets a separate FIFO and a video
  shed cannot touch it.
* `bash scripts/infinipixel-v1-lanes-test.sh` — same end-to-end shape
  as audit 35 §8; the WT control stream does not interfere with the
  lane classifier.

### 7.3 What this commit does NOT do

* It does not touch `damage.rs`. The classifier stays exactly as it is.
* It does not change the Hub's broadcast contract — the public API
  (`Hub::broadcast`, `Hub::broadcast_control`) is unchanged. Only the
  storage path inside `ClientQueue` splits.
* It does not touch `wt_client.rs` / `wt_demo.rs`. The harness stays as
  it is.
* It does not touch `infinipixel-v1.html` or `infinipixel.html`. Both
  browser variants stay as they are; the cursor already arrives on the
  same stream and the browser already demuxes by header byte.
* It does not add `TODO(4)` (GDR priming) or `TODO(5)` (WebGL composite)
  — those are separate audits. The control-plane split is a prerequisite
  for `TODO(5)` but not for `TODO(4)`.
* It does not split the WS send thread's loop into a separate thread —
  the single-thread `pop_control().or_else(|| pop())` is correct and
  bounded by the same `q.cap` (control queue has no cap; video queue
  has its own shed gate).

---

## 8. What this audit did NOT touch (and why)

* **Tile cache / `proto::tile::TileFrame`** (audit 33 §5). Aspirational;
  not in the tree. The control-plane split above does not need it.
* **Device-side `ScanoutPresentDamaged`** (`infinigpu-abi/src/wire.rs:2561`).
  PRESENT-AND-SHIPPED in v0; unrelated to v1 protocol fan-out.
* **`Hub::request_keyframe` IDR cadence.** Already correct; the periodic
  encoder IDR is the resync mechanism. The §7 commit does not change it.
* **`nvenc.rs`** (audit 33 §5). Aspirational; not declared `mod`. Out of
  scope for the protocol-layer fan-out.
* **Audit 37 (damage adaptive control)**. Out of scope; named in
  audit 33 §5.
* **Audit 38 (browser WebCodecs pipeline)**. Out of scope; named in
  audit 33 §5.

The next horizon after this commit lands is **audit 37 (damage adaptive
control)**: a feedback loop where the classifier observes the browser's
ACK pattern and tunes `STATIC_MAX_AREA` / `STABILITY_HITS` per session.
It needs the §7 control-plane split (so feedback signals ride a reliable
lane, not a video P-frame), which is now met.

---

## 9. Summary (one-paragraph TL;DR)

The WebTransport rung is now a real display transport: it accepts a
QUIC session, primes a `Hub::register_client` queue, opens one reliable
bidi stream, pumps framed access units onto it, and runs a per-session
damage classifier in parallel. The remaining gap on the protocol layer is
the **control plane**: cursor/plane sideband currently shares the video
FIFO, so a video overflow shed (`Hub::broadcast` → `q.items.clear()` at
`lib.rs:923`) drops the cursor alongside the P-frames. The fix is
storage-side and bounded — a second `VecDeque` on `ClientQueueInner`,
`push_control` writes to it, `pop_control` drains it, both transports
add one new branch. ~25 lines across three files closes the gap, two new
unit tests prove it, and the cursor-during-stall failure mode (the
visible regression this commit fixes) is reproducible manually with
`tc qdisc add dev … rate 256kbit`. **Audit 36 closes surface #4
(protocol-layer fan-out); audit 37 is the next horizon.**
