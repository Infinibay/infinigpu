//! infiniPixel network + decode: connect to the server's WebSocket, parse the owned
//! [`FrameHeader`] contract, and decode each H.264 access unit to BGRA with openh264.
//!
//! One WebSocket **binary message = one full frame** (header + one Annex-B access unit),
//! exactly as the server sends it (`FrameHeader::message`) — so there is no reassembly:
//! parse the 32-byte header, feed the rest to the decoder. A newly-connected client is
//! primed by the server with the last keyframe (SPS/PPS + IDR), so the decoder
//! initialises on the first message.

use infinigpu_pixel::{
    parse_cursor_message, parse_webgl_composite_message, proto, FrameHeader, PlaneHeader,
};
use openh264::formats::YUVSource; // brings `dimensions()` into scope for DecodedYUV
use std::error::Error;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tungstenite::stream::MaybeTlsStream;
use tungstenite::Message;

/// A decoded frame ready to upload to the GPU. `bgra` is tightly packed `width*height*4` in
/// B8G8R8A8 order — **the swapchain's order**, not openh264's.
///
/// It used to be RGBA, openh264's `write_rgba8` output, and the renderer then walked the whole
/// surface a second time swapping R and B. Both passes read and write every pixel of an 8 MiB
/// buffer at up to 60 Hz, and the second one existed only to undo a channel order chosen one
/// function earlier. [`write_bgra8`] does the same colour conversion and stores the channels in the
/// order the GPU wants, so the swizzle costs nothing and the pass is gone.
pub struct DecodedFrame {
    pub bgra: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub seq: u32,
    pub keyframe: bool,
}

/// Parse one complete video message and return its declared access unit.
///
/// [`FrameHeader::parse`] intentionally parses only the fixed header so callers can inspect it,
/// but a decoder boundary must additionally require exact framing. Accepting a short body would
/// feed a truncated Annex-B unit to openh264; accepting trailing bytes would silently merge
/// undeclared data into that unit. Both cases fail closed here before decoder state can change.
fn parse_video_message(data: &[u8]) -> Option<(FrameHeader, &[u8])> {
    let header = FrameHeader::parse(data)?;
    let payload_len = usize::try_from(header.payload_len).ok()?;
    let message_len = proto::HEADER_LEN.checked_add(payload_len)?;
    if data.len() != message_len {
        return None;
    }
    Some((header, &data[proto::HEADER_LEN..]))
}

/// Parse one complete plane-sideband message and return its declared body.
///
/// The WebSocket boundary is one message per plane update. Requiring exact consumption prevents a
/// truncated body or undeclared trailing bytes from changing cursor state.
fn parse_plane_message(data: &[u8]) -> Option<(PlaneHeader, &[u8])> {
    let header = PlaneHeader::parse(data)?;
    let payload_len = usize::try_from(header.payload_len).ok()?;
    let message_len = proto::plane::HEADER_LEN.checked_add(payload_len)?;
    if data.len() != message_len {
        return None;
    }
    Some((header, &data[proto::plane::HEADER_LEN..]))
}

/// Convert a validated RGBA8 composite into the viewer's BGRA staging format.
///
/// Canvas and the native renderer both display straight-alpha colour. A producer may supply the
/// GPU-native premultiplied representation, so undo that multiplication while swapping R/B.
fn write_composite_bgra(rgba: &[u8], premultiplied: bool, bgra: &mut [u8]) {
    debug_assert_eq!(rgba.len(), bgra.len());
    for (src, dst) in rgba.chunks_exact(4).zip(bgra.chunks_exact_mut(4)) {
        let alpha = u32::from(src[3]);
        let straight = |channel: u8| -> u8 {
            if !premultiplied || alpha == 255 {
                channel
            } else if alpha == 0 {
                0
            } else {
                ((u32::from(channel) * 255 + alpha / 2) / alpha).min(255) as u8
            }
        };
        dst.copy_from_slice(&[straight(src[2]), straight(src[1]), straight(src[0]), src[3]]);
    }
}

/// YUV (I420) → **BGRA**, tightly packed, alpha forced opaque.
///
/// This is openh264's own `DecodedYUV::write_rgba8` with the store order changed, deliberately kept
/// arithmetically identical — the same BT.601 coefficients, the same `mul_add`, the same truncating
/// `as u8` — so switching to it cannot shift a single pixel value. Only which byte each component
/// lands in differs. It lives here rather than being asked of the upstream crate because upstream
/// offers RGB8 and RGBA8 and nothing else, and the alternative was to keep paying a full-frame pass
/// per frame for the reorder.
///
/// The alpha channel is written as 255 rather than carried: H.264 has no alpha, and the swapchain
/// image is opaque.
fn write_bgra8(yuv: &openh264::decoder::DecodedYUV<'_>, target: &mut [u8]) {
    let (w, h) = yuv.dimensions();
    let (sy, su, sv) = yuv.strides();
    let (py, pu, pv) = (yuv.y(), yuv.u(), yuv.v());
    debug_assert_eq!(target.len(), w * h * 4, "BGRA target must be exactly w*h*4");
    for row in 0..h {
        for col in 0..w {
            let t = (row * w + col) * 4;
            let y: f32 = py[row * sy + col].into();
            let u: f32 = pu[(row / 2) * su + (col / 2)].into();
            let v: f32 = pv[(row / 2) * sv + (col / 2)].into();
            let px = &mut target[t..t + 4];
            px[0] = 1.772f32.mul_add(u - 128.0, y) as u8; // B
            px[1] = 0.714f32.mul_add(-(v - 128.0), 0.344f32.mul_add(-(u - 128.0), y)) as u8; // G
            px[2] = 1.402f32.mul_add(v - 128.0, y) as u8; // R
            px[3] = 255;
        }
    }
}

/// How many spare frame buffers the slot keeps. Two covers the steady state — one in flight to the
/// renderer, one being decoded into — and the third absorbs a hiccup without the pool thrashing.
/// Bounded on purpose: an unbounded pool is a leak with a friendlier name, and at 1080p each entry is
/// 8 MiB.
const MAX_FREE_FRAMES: usize = 3;

/// Latest-frame-wins hand-off from the network/decode thread to the render loop: the
/// producer overwrites, the consumer takes. Decode jitter never stalls presentation and
/// intermediate frames are dropped when the display can't keep up (display is lossy).
#[derive(Default)]
pub struct FrameSlot {
    inner: Mutex<Option<DecodedFrame>>,
    /// Spare frame allocations, handed back to the decode thread instead of freed.
    ///
    /// A 1080p frame is 8 MiB, and allocating one per decode means an 8 MiB map/fault/free cycle at up
    /// to 60 Hz. The SERVER side of this repo already went to lengths to eliminate exactly that
    /// (`Mailbox::take_buf`/`recycle`, whose test comment records that it was "the allocator churn —
    /// not the copy — that produced the tens-of-milliseconds outliers"); the client path never got the
    /// same treatment. This is that treatment: in steady state the decode thread reuses a buffer the
    /// renderer just finished with, and nothing is allocated at all.
    free: Mutex<Vec<Vec<u8>>>,
}

impl FrameSlot {
    pub fn new() -> Arc<Self> {
        Arc::new(FrameSlot::default())
    }
    /// Publish the newest decoded frame, dropping any not-yet-consumed one — and reclaiming that
    /// dropped frame's buffer, which is the whole point of dropping it here rather than letting it fall
    /// out of scope.
    pub fn put(&self, f: DecodedFrame) {
        let displaced = self.inner.lock().unwrap_or_else(|e| e.into_inner()).replace(f);
        if let Some(old) = displaced {
            self.recycle(old.bgra);
        }
    }
    /// Take the latest frame if one arrived since the last call.
    pub fn take(&self) -> Option<DecodedFrame> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
    /// A buffer of exactly `len` bytes, reusing a spare when one fits. The contents are NOT cleared:
    /// every caller overwrites the whole buffer from the decoder before publishing it, and zeroing
    /// 8 MiB per frame is the cost this pool exists to avoid.
    pub fn take_buf(&self, len: usize) -> Vec<u8> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        match free.pop() {
            Some(mut b) => {
                b.clear();
                b.resize(len, 0);
                b
            }
            None => vec![0u8; len],
        }
    }
    /// Hand a finished buffer back. Dropped once the pool is full, so a resolution change cannot leave
    /// the old, larger allocations parked forever.
    pub fn recycle(&self, buf: Vec<u8>) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < MAX_FREE_FRAMES {
            free.push(buf);
        }
    }
}

/// A client-side cursor sprite (BGRA, guest-pixel scale) plus its hotspot. Uploaded once per
/// shape change from an `XIPL` `DEFINE`; the viewer blends it at the **local** pointer position.
pub struct CursorShape {
    /// Tightly-packed BGRA, `w*h*4`.
    pub bgra: Vec<u8>,
    pub w: u16,
    pub h: u16,
    pub hot_x: u16,
    pub hot_y: u16,
    /// Whether the sprite's alpha is premultiplied (DRM default) — decides the blend equation.
    pub premultiplied: bool,
}

#[derive(Default)]
struct CursorInner {
    shape: Option<Arc<CursorShape>>,
    /// Bumped whenever `shape` changes, so the render loop re-uploads only on a new shape.
    version: u64,
    /// Whether the cursor should currently be drawn (a guest `VISIBLE=0` hides it).
    visible: bool,
    /// True once any cursor sideband arrived — the signal that the guest cursor plane is active
    /// and the viewer should switch to the client-drawn cursor (and hide the OS cursor).
    active: bool,
}

/// Latest-cursor-wins hand-off from the network thread to the render loop, parallel to
/// [`FrameSlot`]. The render loop reads a cheap snapshot each draw and re-uploads the sprite only
/// when the version changes.
#[derive(Default)]
pub struct CursorSlot {
    inner: Mutex<CursorInner>,
}

impl CursorSlot {
    pub fn new() -> Arc<Self> {
        Arc::new(CursorSlot::default())
    }
    /// Install a new cursor shape (from a `DEFINE`), marking the plane active + visible.
    pub fn define(&self, shape: CursorShape, visible: bool) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.shape = Some(Arc::new(shape));
        g.version = g.version.wrapping_add(1);
        g.visible = visible;
        g.active = true;
    }
    /// Update only visibility (from a `MOVE` / hide), marking the plane active.
    pub fn set_visible(&self, visible: bool) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.visible = visible;
        g.active = true;
    }
    /// `(active, visible, current shape, version)` — a cheap per-draw read (Arc clone only).
    pub fn snapshot(&self) -> (bool, bool, Option<Arc<CursorShape>>, u64) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.active, g.visible, g.shape.clone(), g.version)
    }
    /// Whether a shape has ever arrived — the viewer hides the OS cursor only then (never a
    /// "no cursor at all" window before the first `DEFINE`).
    pub fn has_shape(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).shape.is_some()
    }
}

/// Connect to `url` (e.g. `ws://127.0.0.1:8090`) and drive decoding, invoking `on_frame`
/// for every decoded frame. Blocks until the socket closes, `on_frame` returns `false`,
/// or an error occurs. Runs on the caller's thread (spawn it for a windowed client).
///
/// `input_rx`, if given, is the guest-input back-channel: JSON strings (the compact
/// infiniPixel input protocol — see the viewer's `input` module) pushed by the window
/// thread are forwarded to the server as **text** WebSocket messages, which the master
/// relay injects into the guest over QMP. Frames arrive as **binary**; the two directions
/// share this one socket. When `input_rx` is present the read is time-boxed so a static
/// screen (no incoming frames) never stalls outgoing input.
///
/// `on_cursor` is called after a cursor-sideband update lands in `cursor`. A render loop that parks
/// when idle (`ControlFlow::Wait`) has no other way to learn that the pointer's SHAPE or visibility
/// changed with no video frame attached, and would keep drawing the previous cursor until the next
/// frame happened to arrive. The headless path passes a no-op — it has no loop to wake.
pub fn run_stream(
    url: &str,
    input_rx: Option<Receiver<String>>,
    cursor: Option<Arc<CursorSlot>>,
    // Where each frame's RGBA allocation comes from. `Some` hands decoding the renderer's recycled
    // buffers (see `FrameSlot::take_buf`) so the steady state allocates nothing; `None` allocates per
    // frame, which is what the headless path — a handful of frames, then exit — actually wants.
    pool: Option<Arc<FrameSlot>>,
    mut on_frame: impl FnMut(DecodedFrame) -> bool,
    mut on_cursor: impl FnMut(),
) -> Result<(), Box<dyn Error>> {
    let (mut ws, _resp) = tungstenite::connect(url)?;
    log::info!("infiniPixel: connected to {url}");
    // TCP_NODELAY: disable Nagle so a small frame or an input event isn't held for
    // delayed-ACK coalescing (up to ~40ms of avoidable tail latency). Applies both ways.
    if let MaybeTlsStream::Plain(s) = ws.get_ref() {
        let _ = s.set_nodelay(true);
    }
    // Time-box reads so we can interleave outgoing input on the same socket. A tighter box
    // bounds input-send latency (input is flushed each loop turn); 4ms keeps the idle spin
    // cheap. Without a pending-input channel we leave the socket blocking (headless path).
    if input_rx.is_some() {
        if let MaybeTlsStream::Plain(s) = ws.get_ref() {
            let _ = s.set_read_timeout(Some(Duration::from_millis(4)));
        }
    }
    let mut decoder = openh264::decoder::Decoder::new()?;

    // Sync discipline: the server may prime a joining client with a cached keyframe that
    // is then followed by a *gap* (the P-frames between that keyframe and "now" were sent
    // before we connected). A P-frame that references a frame we never got makes a strict
    // decoder (openh264) lose its reference. So: only start decoding at a keyframe, and on
    // any decode error drop back to waiting for the next keyframe — which begins a run we
    // *do* receive contiguously. A late client thus resyncs at the next periodic IDR.
    let mut synced = false;

    loop {
        // Forward any pending guest input on the SAME socket first, so a static screen —
        // where the time-boxed reads below just keep timing out — still delivers mouse and
        // keyboard promptly (bounded ~16ms latency). Non-blocking drain; the window thread is
        // the producer. Frames are binary, input is text; the two directions share the socket.
        if let Some(rx) = &input_rx {
            while let Ok(js) = rx.try_recv() {
                if let Err(e) = ws.send(Message::Text(js)) {
                    log::debug!("infiniPixel: input send failed: {e}");
                }
            }
        }

        let msg = match ws.read() {
            Ok(m) => m,
            Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed) => break,
            // Time-boxed read (input interleaving) with no frame ready yet: NOT an error —
            // loop back to drain input + retry. tungstenite buffers any partial frame, so a
            // large keyframe split across several timeouts resumes cleanly. This arm only
            // fires when `input_rx` set the read timeout above (headless path stays blocking).
            Err(tungstenite::Error::Io(e))
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(e) => return Err(Box::new(e)),
        };
        let data = match msg {
            Message::Binary(b) => {
                log::debug!("recv binary message: {} bytes", b.len());
                b
            }
            Message::Ping(p) => {
                log::debug!("recv ping: {} bytes", p.len());
                let _ = ws.send(Message::Pong(p));
                continue;
            }
            Message::Close(c) => {
                log::debug!("recv close: {c:?}");
                break;
            }
            other => {
                log::debug!("recv non-frame message ({} bytes), ignoring", other.len());
                continue;
            }
        };
        // Demux by magic: a plane-sideband message (`XIPL`) is not a video frame — route it
        // away from the decoder so its bytes never reach openh264. The distinct magic means
        // even an un-updated build safe-drops it in `FrameHeader::parse` below; recognizing it
        // here keeps it out of the "bad header" warning and readies the PR-C4 overlay handler.
        if data.len() >= 4
            && u32::from_le_bytes([data[0], data[1], data[2], data[3]]) == proto::plane::MAGIC
        {
            if let Some((ph, _body)) = parse_plane_message(&data) {
                if ph.op == proto::plane::op::WEBGL_COMPOSITE {
                    if let Some((ph, rgba)) = parse_webgl_composite_message(&data) {
                        let mut bgra = match &pool {
                            Some(p) => p.take_buf(rgba.len()),
                            None => vec![0; rgba.len()],
                        };
                        write_composite_bgra(
                            rgba,
                            ph.flags & proto::plane::flags::PREMULTIPLIED != 0,
                            &mut bgra,
                        );
                        if !on_frame(DecodedFrame {
                            bgra,
                            width: u32::from(ph.width),
                            height: u32::from(ph.height),
                            seq: 0,
                            keyframe: true,
                        }) {
                            break;
                        }
                    }
                } else if let Some((ph, body)) = parse_cursor_message(&data) {
                    if let Some(cslot) = cursor.as_ref() {
                        let vis = ph.flags & proto::plane::flags::VISIBLE != 0;
                        match ph.op {
                            o if o == proto::plane::op::DEFINE => cslot.define(
                                CursorShape {
                                    bgra: body.to_vec(),
                                    w: ph.width,
                                    h: ph.height,
                                    hot_x: ph.hot_x,
                                    hot_y: ph.hot_y,
                                    premultiplied: ph.flags
                                        & proto::plane::flags::PREMULTIPLIED
                                        != 0,
                                },
                                vis,
                            ),
                            o if o == proto::plane::op::MOVE
                                || o == proto::plane::op::DESTROY =>
                            {
                                // The driving viewer draws the cursor at its own local pointer, so a
                                // MOVE only carries visibility here; DESTROY hides it.
                                cslot.set_visible(vis && ph.op == proto::plane::op::MOVE);
                            }
                            _ => unreachable!("the shared cursor parser accepts only cursor ops"),
                        }
                        on_cursor();
                    }
                }
            }
            continue;
        }
        let Some((hdr, au)) = parse_video_message(&data) else {
            log::warn!("dropped an infiniPixel frame with an invalid header or payload length");
            continue;
        };
        log::debug!(
            "frame hdr: seq={} keyframe={} au={} bytes",
            hdr.frame_seq,
            hdr.is_keyframe(),
            data.len().saturating_sub(proto::HEADER_LEN)
        );
        // Until we're synced, ignore everything but a keyframe (feeding a P-frame with no
        // reference just spams decode errors).
        if !synced && !hdr.is_keyframe() {
            continue;
        }
        // openh264 takes Annex-B; our AUs are AUD-delimited Annex-B — feed directly.
        match decoder.decode(au) {
            Ok(Some(yuv)) => {
                synced = true;
                let (w, h) = yuv.dimensions();
                log::debug!("decoded frame seq={} {w}x{h} key={}", hdr.frame_seq, hdr.is_keyframe());
                let mut bgra = match &pool {
                    Some(p) => p.take_buf(w * h * 4),
                    None => vec![0u8; w * h * 4],
                };
                write_bgra8(&yuv, &mut bgra);
                let frame = DecodedFrame {
                    bgra,
                    width: w as u32,
                    height: h as u32,
                    seq: hdr.frame_seq,
                    keyframe: hdr.is_keyframe(),
                };
                if !on_frame(frame) {
                    break;
                }
            }
            // The decoder buffered the NALs but has no complete picture yet — normal.
            Ok(None) => {}
            // Lost reference / missing param sets (typically the join gap described above):
            // drop back to waiting for the next keyframe rather than feeding more P-frames.
            Err(e) => {
                if synced {
                    log::debug!("decode lost sync (seq {}: {e}); waiting for next keyframe", hdr.frame_seq);
                }
                synced = false;
            }
        }
    }
    log::info!("infiniPixel: stream ended");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video_message(payload: &[u8]) -> Vec<u8> {
        FrameHeader {
            flags: proto::flags::KEYFRAME,
            codec: proto::codec::H264,
            frame_seq: 7,
            width: 64,
            height: 48,
            pts_us: 123,
            payload_len: payload.len() as u32,
        }
        .message(payload)
    }

    #[test]
    fn video_message_parser_requires_the_exact_declared_payload() {
        let payload = [0, 0, 0, 1, 0x65, 0xaa, 0xbb];
        let exact = video_message(&payload);
        let (header, parsed) = parse_video_message(&exact).expect("exactly framed video message");
        assert_eq!(header.payload_len, payload.len() as u32);
        assert_eq!(parsed, payload);

        assert!(parse_video_message(&exact[..exact.len() - 1]).is_none());

        let mut trailing = exact.clone();
        trailing.push(0xcc);
        assert!(parse_video_message(&trailing).is_none());
    }

    #[test]
    fn video_message_parser_rejects_declared_lengths_that_cannot_fit_the_message() {
        let mut message = video_message(&[]);
        message[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_video_message(&message).is_none());
    }

    #[test]
    fn video_message_parser_rejects_noncanonical_v1_headers() {
        let valid = video_message(&[0, 0, 1, 0x65]);
        assert!(parse_video_message(&valid).is_some());

        let mut unsupported_version = valid.clone();
        unsupported_version[4] = proto::VERSION.wrapping_add(1);
        assert!(parse_video_message(&unsupported_version).is_none());

        let mut unknown_flags = valid.clone();
        unknown_flags[5] = proto::flags::KNOWN | 0x80;
        assert!(parse_video_message(&unknown_flags).is_none());

        for supported_codec in [proto::codec::H264, proto::codec::HEVC] {
            let mut supported = valid.clone();
            supported[6] = supported_codec;
            assert_eq!(
                parse_video_message(&supported)
                    .expect("active v1 codec")
                    .0
                    .codec,
                supported_codec
            );
        }
        for unsupported_codec in [0, proto::codec::AV1, u8::MAX] {
            let mut unsupported = valid.clone();
            unsupported[6] = unsupported_codec;
            assert!(parse_video_message(&unsupported).is_none());
        }

        for reserved_offset in [7, 28, 29, 30, 31] {
            let mut noncanonical = valid.clone();
            noncanonical[reserved_offset] = 1;
            assert!(parse_video_message(&noncanonical).is_none());
        }
    }

    fn composite_message(flags: u8) -> Vec<u8> {
        PlaneHeader {
            op: proto::plane::op::WEBGL_COMPOSITE,
            plane_kind: proto::plane::kind::VIDEO,
            flags,
            plane_id: 7,
            codec_or_format: proto::plane::webgl_composite::FORMAT_RGBA8,
            z_order: 3,
            width: 2,
            height: 1,
            hot_x: 0,
            hot_y: 0,
            pos_x: 0,
            pos_y: 0,
            payload_len: 8,
        }
        .message(&[100, 50, 25, 128, 4, 5, 6, 255])
    }

    #[test]
    fn webgl_composite_accepts_only_canonical_metadata_before_conversion() {
        for flags in [0, proto::plane::flags::PREMULTIPLIED] {
            let message = composite_message(flags);
            let (header, body) = parse_plane_message(&message).expect("framed composite");
            assert_eq!(parse_webgl_composite_message(&message), Some((header, body)));
        }

        let mutations: &[(usize, &[u8])] = &[
            (6, &[proto::plane::kind::CURSOR]),
            (7, &[proto::plane::flags::VISIBLE]),
            (12, &[2]),
            (16, &0u16.to_le_bytes()),
            (16, &4097u16.to_le_bytes()),
            (20, &1u16.to_le_bytes()),
            (22, &1u16.to_le_bytes()),
            (24, &1i32.to_le_bytes()),
            (28, &1i32.to_le_bytes()),
        ];
        for &(offset, replacement) in mutations {
            let mut message = composite_message(0);
            message[offset..offset + replacement.len()].copy_from_slice(replacement);
            assert!(parse_plane_message(&message).is_some(), "generic plane framing");
            assert!(parse_webgl_composite_message(&message).is_none());
        }

        let mut wrong_pixel_len = composite_message(0);
        wrong_pixel_len.pop();
        wrong_pixel_len[32..36].copy_from_slice(&7u32.to_le_bytes());
        assert!(
            parse_plane_message(&wrong_pixel_len).is_some(),
            "short but exact generic plane"
        );
        assert!(parse_webgl_composite_message(&wrong_pixel_len).is_none());
    }

    #[test]
    fn webgl_composite_converts_rgba_and_unpremultiplies_when_marked() {
        let rgba = [50, 25, 100, 128, 4, 5, 6, 255, 9, 8, 7, 0];
        let mut straight = [0; 12];
        write_composite_bgra(&rgba, false, &mut straight);
        assert_eq!(straight, [100, 25, 50, 128, 6, 5, 4, 255, 7, 8, 9, 0]);

        let mut premultiplied = [0; 12];
        write_composite_bgra(&rgba, true, &mut premultiplied);
        assert_eq!(premultiplied, [199, 50, 100, 128, 6, 5, 4, 255, 0, 0, 0, 0]);
    }

    #[test]
    fn plane_message_parser_requires_the_exact_declared_payload() {
        let payload = [0x10, 0x20, 0x30, 0xff];
        let header = PlaneHeader {
            op: proto::plane::op::DEFINE,
            plane_kind: proto::plane::kind::CURSOR,
            flags: proto::plane::flags::VISIBLE,
            plane_id: 0,
            codec_or_format: 0,
            z_order: 0,
            width: 1,
            height: 1,
            hot_x: 0,
            hot_y: 0,
            pos_x: 3,
            pos_y: 4,
            payload_len: payload.len() as u32,
        };
        let exact = header.message(&payload);
        let (parsed_header, parsed_body) =
            parse_plane_message(&exact).expect("exactly framed plane message");
        assert_eq!(parsed_header, header);
        assert_eq!(parsed_body, payload);

        assert!(parse_plane_message(&exact[..exact.len() - 1]).is_none());

        let mut trailing = exact.clone();
        trailing.push(0xee);
        assert!(parse_plane_message(&trailing).is_none());

        let mut impossible = header.message(&[]);
        impossible[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_plane_message(&impossible).is_none());

        let mut unsupported_version = exact.clone();
        unsupported_version[4] = proto::plane::VERSION.wrapping_add(1);
        assert!(parse_plane_message(&unsupported_version).is_none());

        let mut unknown_flags = exact.clone();
        unknown_flags[7] = proto::plane::flags::KNOWN | 0x80;
        assert!(parse_plane_message(&unknown_flags).is_none());

        for reserved_offset in [14, 15] {
            let mut noncanonical = exact.clone();
            noncanonical[reserved_offset] = 1;
            assert!(parse_plane_message(&noncanonical).is_none());
        }
    }

    /// [`write_bgra8`] must be openh264's own `write_rgba8` with the channels reordered and NOTHING
    /// else — same coefficients, same rounding, same alpha.
    ///
    /// This is the whole safety of folding the swizzle into the conversion. The old code produced
    /// RGBA and then walked the surface again swapping R and B; the new code stores B, G, R directly.
    /// If the arithmetic drifted, every frame would be subtly off-colour and nothing would fail —
    /// video that is "a bit wrong" is exactly the kind of defect nobody traces back to a converter.
    /// So the reference is upstream's own output, on a REAL decoded picture (encoded here, then run
    /// through the same decoder the viewer uses) rather than on a synthetic YUV plane, because the
    /// strides of a decoder's output are padded and reading them wrongly is the likeliest mistake.
    #[test]
    fn bgra_conversion_matches_openh264_rgba_with_the_channels_swapped() {
        const W: usize = 64;
        const H: usize = 48;

        // A picture with real chroma in it: flat grey would pass even with the U/V terms deleted.
        let mut rgb = vec![0u8; W * H * 3];
        for y in 0..H {
            for x in 0..W {
                let p = (y * W + x) * 3;
                rgb[p] = (x * 4) as u8;
                rgb[p + 1] = (y * 5) as u8;
                rgb[p + 2] = ((x + y) * 2) as u8;
            }
        }
        let yuv_in = openh264::formats::YUVBuffer::from_rgb8_source(
            openh264::formats::RgbSliceU8::new(&rgb, (W, H)),
        );

        let mut enc = openh264::encoder::Encoder::new().expect("openh264 encoder");
        let bitstream = enc.encode(&yuv_in).expect("encode").to_vec();
        let mut dec = openh264::decoder::Decoder::new().expect("openh264 decoder");
        let decoded = dec.decode(&bitstream).expect("decode").expect("a picture");

        let (w, h) = decoded.dimensions();
        let mut reference = vec![0u8; w * h * 4];
        decoded.write_rgba8(&mut reference);
        let mut ours = vec![0u8; w * h * 4];
        write_bgra8(&decoded, &mut ours);

        for (i, (r, b)) in reference.chunks_exact(4).zip(ours.chunks_exact(4)).enumerate() {
            assert_eq!(
                [b[0], b[1], b[2], b[3]],
                [r[2], r[1], r[0], 255],
                "pixel {i}: BGRA {b:?} is not RGBA {r:?} with R and B swapped"
            );
        }
    }
}
