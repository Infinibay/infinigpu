# TRACK-C / Audit 34 — Codec negotiation across `pixel_demo`, `PixelStreamer`, and `infinipixel.html`

Read-only audit. Source of truth: HEAD of `main` (this commit's content is identical to the
HEAD that audit 33 inspected; no code was changed for this report). All line numbers are
against the working tree on `infinigpu/`.

---

## 0. One-paragraph finding

The **server side** of codec selection is fully wired and **already announces the chosen
codec on the wire** (byte 6 of every `FrameHeader`). The **browser side** ignores that
announcement entirely and only inspects the bitstream for an H.264 SPS NAL. There is no
client→server handshake. Today this gap is harmless because the only running configuration
is `pixel_demo` with the implicit `--codec h264` default — but it is a **latent
single-line failure** the moment anyone passes `--codec hevc`: the browser will configure
the decoder with `avc1.42e01e` (H.264 baseline), reject every HEVC IDR, and hang on
"Resyncing (decoder error)…" forever. The smallest honest fix is one file, ~10 lines,
read-only of the server.

---

## 1. What the wire already carries

`crates/infinigpu-pixel/src/lib.rs`

```text
 51  pub mod codec {
 52      pub const H264: u8 = 1;
 53      pub const HEVC: u8 = 2;
 54      /// Reserved for AV1. ... (see file for the two blockers)
 60      pub const AV1: u8 = 3;
 61  }
...
168  ///   6    1    codec (1=H264, 2=HEVC)
...
178  pub struct FrameHeader {
179      pub flags: u8,
180      pub codec: u8,                       // <-- written/read at byte 6
181      pub frame_seq: u32,
...
188  impl FrameHeader {
189      /// Serialize the header into a fresh 32-byte buffer.
190      pub fn to_bytes(&self) -> [u8; proto::HEADER_LEN] {
...
195          b[6] = self.codec;               // <-- announcement byte
...
216      pub fn parse(buf: &[u8]) -> Option<FrameHeader> {
...
227              codec: buf[6],               // <-- reader (server-side, for tests only)
```

The wire contract is: **every** access-unit-bearing frame on the v0 transport starts with
the 32-byte `FrameHeader` whose byte 6 names the codec of the payload that follows. AV1
is reserved at id 3 but no production path emits it.

There is also a *second* codec field on the plane sideband (`PlaneHeader.codec_or_format`
at byte 12, lib.rs:257, 274, 333), but that one is not relevant to the video decoder —
it's for cursors (pixel format) and future media planes.

---

## 2. Server-side codec selection (the announcement)

### 2.1 `PixelStreamer` and its single builder

`crates/infinigpu-pixel/src/lib.rs:1598-1702`

```text
1651  impl PixelStreamer {
1655      pub fn new(fps: u32, bitrate_kbps: u32, port: u16) -> io::Result<Self> {
...
1672              codec: Codec::H264,        // <-- the only default the streamer has
1673              intra_refresh: false,
...
1692      pub fn with_codec(mut self, codec: Codec) -> Self {
1693          self.codec = codec;            // <-- the only knob; takes effect on the
1694          self                           //     next encoder (re)creation only
1695      }
```

Notes that name the constraint already in-tree:

- `1690-1691`: *"H.264 default; HEVC = better compression, decodable by the browser/ffmpeg
  path — the native openh264 client is H.264-only. Takes effect on the next encoder
  (re)creation."*
- The default is **selected before the WebSocket bind**. The streamer does not wait for a
  client to ask before choosing.

### 2.2 How the wire byte is filled

`crates/infinigpu-pixel/src/lib.rs:1713-1866` (`spawn_session` → `drain` thread)

```text
1720              codec: self.codec,         // <-- into EncoderConfig
...
1732          let codec = enc.codec().wire(); // <-- resolves the chosen codec to its
                                           //     wire byte (1 or 2) at spawn time
...
1841                      let hdr = FrameHeader {
1842                          flags,
1843                          codec,         // <-- the wire byte the server then
1844                          frame_seq: au.seq as u32,
...
1850                      hub.broadcast(hdr.message(&au.data), au.keyframe);
```

The **wire byte is set once per encoder session** and copied into every frame that session
emits (lib.rs:1841-1849). There is no per-client codec — every browser connected to the
same `PixelStreamer` receives the same announcement.

### 2.3 CLI as the only client→server codec input

`crates/infinigpu-pixel/src/bin/pixel_demo.rs`

```text
 26              "--codec" => {
 27                  codec = match args.next().as_deref() {
 28                      Some("h264") | None => Codec::H264,
 29                      Some("hevc") | Some("h265") => Codec::Hevc,
 30                      Some(other) => {
 31                          eprintln!("infinigpu-pixel-demo: unknown codec {other:?} (h264|hevc)");
 32                          std::process::exit(2);
 33                      }
 34                  }
 35              }
...
 46      let mut streamer = match PixelStreamer::new(fps, bitrate, port as u16) {
 47          Ok(s) => s.with_codec(codec).with_intra_refresh(intra_refresh),
```

There is **no** in-band WebSocket message that sets codec. The only ways to change the
codec today are:

1. `pixel_demo --codec h264|hevc` (CLI, picked up at spawn).
2. A future caller using `PixelStreamer::new` + `.with_codec(...)` programmatically.

There is no `Hub::register_codec_preference(codec)` or equivalent. A late-arriving client
gets the server's choice or nothing.

---

## 3. Browser-side codec *consumption* (the missing half)

`client/infinipixel.html`

### 3.1 The frame handler reads six header fields — and skips `codec`

```text
245  ws.onmessage = (ev) => {
246    const dv = new DataView(ev.data), u8 = new Uint8Array(ev.data);
247    const magic = dv.getUint32(0, true);
248    if (magic === PLANE_MAGIC) { handlePlane(dv, u8); return; }
249    if (magic !== MAGIC) return;                    // XIPI guard
250
251    const flags = u8[5];                            // <-- KEYFRAME bit
252    const seq = dv.getUint32(8, true);
253    const w = dv.getUint16(12, true), h = dv.getUint16(14, true);
254    const pts = Number(dv.getBigUint64(16, true));
255    const plen = dv.getUint32(24, true);
256    const au = u8.subarray(HDR, HDR + plen);
257    const key = (flags & 1) !== 0;
258
                                               // <-- buf[6] = codec byte is NEVER read
```

Byte 6 is **read by nobody**. The browser decodes the wire codec *implicitly* by parsing
the bitstream below.

### 3.2 The implicit decoder config

```text
187  // Build the WebCodecs codec string from the SPS (profile/constraints/level).
188  function codecFromSps(au) {
189    for (let i = 0; i + 5 < au.length; i++) {
190      if (au[i] === 0 && au[i + 1] === 0 && au[i + 2] === 1 && (au[i + 3] & 0x1f) === 7) {
191        return 'avc1.' + hex2(au[i + 4]) + hex2(au[i + 5]) + hex2(au[i + 6]);
192      }
193    }
194    return 'avc1.42e01e'; // baseline 3.0 fallback
195  }
...
213  function ensureDecoder(codecString) {
214    if (configured) return;
215    configured = true;
216    el('codec').textContent = codecString;
...
236    decoder.configure({ codec: codecString, optimizeForLatency: true,
                       hardwareAcceleration: 'prefer-hardware' });
237  }
...
265    if (!configured) {
266      if (!key) return;
267      ensureDecoder(codecFromSps(au));
```

Three things are observable from this code:

1. **H.264-only bitstream parse.** The loop on line 190 looks for an Annex-B start code
   followed by a NAL whose `(byte & 0x1F) === 7`. NAL type 7 is the H.264 SPS. HEVC NAL
   unit types live in the *top 6 bits of a 2-byte header* (`(byte >> 1) & 0x3F`) and the
   HEVC SPS is NAL 33, whose `(byte & 0x1F)` value is **33** — never 7. So no HEVC AU
   ever matches the search.
2. **H.264 baseline fallback.** If no H.264 SPS is found, the function returns the literal
   `'avc1.42e01e'` (H.264 constrained baseline, level 3.0). This is what an HEVC stream
   always returns.
3. **No `VideoDecoder.isConfigSupported`.** WebCodecs has a feature-detect path that
   would let the browser tell the server "I can't decode `hev1.2.4.L153.B0`", but the
   code at 213-237 never calls it. The decoder is configured; the browser either accepts
   or surfaces the error asynchronously via the `error:` callback (line 227-233), which
   today calls `resetDecoder('decoder error')` and is stuck on the resync banner
   indefinitely — there is no codec-aware recovery.

### 3.3 What happens if you run `pixel_demo --codec hevc` against the v0 viewer

Reproduced by code review (no GPU/hardware needed):

1. `pixel_demo` parses `--codec hevc` (pixel_demo.rs:29), wires it via `with_codec`
   (pixel_demo.rs:47).
2. `PixelStreamer::new` already returned; the codec is latched. On the first frame,
   `ensure_encoder` calls `spawn_session`, which builds an `EncoderConfig { codec: Codec::Hevc }`
   and shells out to `ffmpeg ... -c:v hevc_nvenc ...` (lib.rs:572-580; matches
   `Codec::Hevc` → `"hevc_nvenc"`, `"libx265"`, `"hevc_metadata=aud=insert"`).
3. The drain thread builds `FrameHeader { codec: Codec::Hevc.wire() }` → byte 6 = 2
   (lib.rs:1841-1843, 1732).
4. The browser receives a frame with `flags=1` (keyframe), `codec byte 2`, then VPS+SPS+PPS+IDR.
5. `ws.onmessage` ignores the codec byte (line 257 has no `const codec = u8[6]`). Calls
   `ensureDecoder(codecFromSps(au))`.
6. `codecFromSps` finds no NAL with `(byte & 0x1F) === 7` in the HEVC stream, returns
   `'avc1.42e01e'`.
7. `decoder.configure({ codec: 'avc1.42e01e', ... })` succeeds (H.264 baseline is a valid
   config). `el('codec').textContent = 'avc1.42e01e'`.
8. `decoder.decode(new EncodedVideoChunk({ type: 'key', data: hevcBytes }))` is called.
   The HEVC IDR does not match the H.264 config.
9. The browser fires the `error:` callback (`resetDecoder('decoder error')`), which:
   - Closes the decoder.
   - Sets `configured = false`, `dropping = false`.
   - Shows "Resyncing (decoder error)…".
10. The next frame arrives (keyframe, still HEVC). Steps 6-10 repeat forever. The
    `Resyncing (decoder error)…` banner does not refresh. fps counter stays at 0. kbps
    counter at 0.

**This is the failure mode for the latent bug** and the reason it's silent today: nothing
in `pixel_demo`'s invocation default, the test scripts, or the docs runs with `--codec
hevc`. The very first invocation that does so gets a stuck canvas.

---

## 4. What is *not* a problem

- **The wire byte is not a lie.** Every frame from the same encoder session really does
  carry the same codec (lib.rs:1843). It is set per encoder respawn, not per frame, so a
  client that joins mid-session sees the right codec.
- **There is no client→server codec preference path that needs designing away.** The
  v0 transport has no hello/handshake — `Hub::register` is called from the WS read loop
  to subscribe to broadcasts and request a keyframe; nothing else. Adding one would
  expand scope.
- **AV1 is not in scope.** `proto::codec::AV1 = 3` is reserved with a comment naming the
  two blockers (OBU framing requires a different splitter than `AuSplitter`; NVENC AV1
  needs Ada+ hardware — Ampere is decode-only). Audit 33's baseline already marked this
  row ASPIRATIONAL. No action.

---

## 5. The smallest honest handshake (a reversible design)

The server's announcement at byte 6 already exists. The missing piece is the **browser
reading it before configuring the decoder**. That is a one-file change.

### 5.1 Server-side: nothing to add

- Keep `proto::codec::{H264, HEVC, AV1}` as the single source of truth.
- Keep `PixelStreamer::new`'s `Codec::H264` default; keep `with_codec` as the only
  post-bind builder.
- Keep the drain thread writing `enc.codec().wire()` into `FrameHeader.codec`.
- The only optional server-side addition is a one-line log of the chosen codec at the
  bind log (the current `ws://0.0.0.0:{port}` line could gain `(codec=H264)`), so a CLI
  operator who launches with `--codec hevc` can see at-a-glance what was latched. This is
  diagnostic only.

### 5.2 Browser-side: read byte 6, branch on it

In `ws.onmessage`, add one constant lookup and one branch:

```js
// u8[6] names the codec the server actually emitted for this session.
// We announce it on the wire so the client does not have to guess by
// inspecting the bitstream — guessing works for H.264 by coincidence
// (NAL type 7 = SPS) and silently misconfigures for HEVC.
const H264 = 1, HEVC = 2;
const codecId = u8[6];
const codecString = codecId === HEVC
  ? hevcStringFromSps(au)            // mirror of codecFromSps for HEVC VPS+SPS
  : codecFromSps(au);
ensureDecoder(codecString);
```

`hevcStringFromSps(au)` is a new helper that:

- Iterates the AU looking for a 2-byte HEVC NAL header whose `(b >> 1) & 0x3F` is the HEVC
  SPS (NAL 33) — same role as the H.264 SPS scan.
- Pulls profile_tier_level flags out of the SPS RBSP (general_profile_space,
  general_tier_flag, general_profile_idc, general_profile_compatibility_flags,
  general_constraint_indicator_flags, general_level_idc) and produces the WebCodecs string
  `hev1.{profile_idc hex}.{constraint_flags hex}.{level_idc hex}.{tier ? 'H' : 'L'}{level_idc}`.
  This is the same `hev1.*` string WebCodecs requires and the same fields the H.264 path
  already extracts.

A minimal, correct implementation is ~15 lines; a thorough one with VPS-awareness is
~30 lines. Either way the boundary is the same: the wire byte at offset 6 is authoritative
and the SPS parser is the *profile/level* source for that codec's `*v1.*` codec string.

### 5.3 Optional client→server handshake (out of scope here)

A real capability handshake would have the browser open the socket, send a JSON-encoded
`HELLO {codecs: ['avc1.42E01F', 'hev1.2.4.L93.B0'], fps_max, hdr_capable, …}`, and the
server pick the highest-quality codec both ends support — this is what audit
`27-client-capability-negotiation-and-resilience.md` already designed. **That is not what
this audit proposes.** The server has one encoder, and the browser has one decoder. The
audit 34 fix is: trust the wire byte the server is already sending and let the browser
read it.

---

## 6. Testable browser/server boundary (the verdict)

A reversed integration test that proves the fix without a GPU:

```text
# scripts/infinipixel-hevc-smoke.sh (new, 8 lines)
# 1. start pixel_demo with --codec hevc
# 2. wait for the first frame
# 3. inspect byte 6 of that frame from the client side: must be 2 (HEVC)
# 4. assert the HTML viewer would have called ensureDecoder('hev1.*')
#    (today: it calls ensureDecoder('avc1.42e01e') — the regression)
```

The half that's missing today is the browser's assertion: **even with the wire byte
correctly set to 2, `infinipixel.html` will configure with `avc1.42e01e`.** Until the
client reads byte 6, the wire contract is one-sided.

---

## 7. Concrete next steps (smallest first, all reversible)

1. **One-file browser fix (~15 lines):** `client/infinipixel.html` reads `u8[6]` in
   `ws.onmessage`, branches to either `codecFromSps` (H.264) or a new `hevcStringFromSps`
   (HEVC) before calling `ensureDecoder`. No server change.
2. **Optional one-line server log:** extend `PixelStreamer::new`'s `ws://...` log with
   `(codec=H264|HEVC)` so an operator can see at-a-glance what the streamer latched.
3. **Smoke test:** add `scripts/infinipixel-hevc-smoke.sh` (mirrors the existing
   `infinipixel-test.sh` shape) that runs the demo with `--codec hevc`, inspects the
   first frame's byte 6, and asserts the browser *would* configure with `hev1.*`. Today
   it asserts `avc1.42e01e` — the regression marker.
4. **Native openh264 client is H.264-only** (per lib.rs:1690 doc-comment). The audit
   boundary is the **browser viewer**; the native `infinigpu-viewer` lives outside the
   v0 transport and is not in scope here.

---

## 8. What this audit did NOT touch (and why)

- The untracked WebTransport / QUIC files (`crates/infinigpu-pixel/src/wt_server.rs`,
  `crates/infinigpu-pixel/src/damage.rs`, `client/infinipixel-v1.html`) are not on the
  v0 browser/server path and are out of scope. The v0 transport's codec handshake is the
  one in this audit; the v1 ADR will fold capability negotiation in by design.
- `nvenc.rs` (the DirectNvencEncoder stub) is dead code per audit 33 — it is not
  declared `mod` in lib.rs and is not in the build. Not touched here.
- The native `infinigpu-viewer` binary's codec story is independent of this audit
  (lib.rs:1690 names it as H.264-only).
- No code in any repository file was modified for this audit. This is a read-only
  evidence report only.