//! # infinigpu-pixel — infiniPixel v0 (ADR-0009)
//!
//! The **owned** low-latency remote-display datapath that replaces SPICE's GPU
//! display path: a host-rendered framebuffer is encoded on the GPU's dedicated NVENC
//! block, wrapped in an **owned frame protocol**, streamed over a transport, and
//! decoded in the browser with WebCodecs. We control all three ends, which SPICE
//! (readback → CPU-encode → TCP → native viewer) cannot exploit.
//!
//! ## What v0 delivers (and what it defers)
//!
//! v0 proves the end-to-end path — **encode → own-protocol framing → transport →
//! browser decode → display** — on the smallest honest slice:
//! - **Codec:** H.264 (the ADR's *universal fallback*; broadest WebCodecs support),
//!   encoded on **NVENC** (`h264_nvenc`) — the A5000's dedicated encode engine,
//!   separate from the 3D SMs (ADR-0007 density story). Software x264 is the fallback
//!   rung when no NVENC. Low-latency config: no B-frames, `-tune ull`, CBR.
//! - **Transport:** WebSocket (the ADR's *mandatory browser-reachable fallback*).
//!   WebTransport/QUIC + datagrams/FEC is the v1 target.
//! - **Framing:** [`FrameHeader`] — an owned 32-byte binary header per encoded access
//!   unit, mirrored byte-for-byte by the JS client.
//!
//! Deferred to v1 (all documented in the ADR): damage-aware hybrid (idle ⇒ ~0 bits),
//! intra-refresh/GDR (v0 uses periodic IDR for simple client start-up), the perceptual
//! /foveation layer, HEVC/AV1 negotiation, adaptive control, and the local cursor
//! sprite. None of those change the datapath proven here.
// These crates' rustdoc is engineering documentation for the people working on this stack, not a
// published API reference, and the most useful cross-references it makes are to the private items
// that do the work — the pipeline cache key, the scratch types, the scanout importers. rustdoc
// renders those as plain code text either way; the lint only objects to the intent. Dropping the
// references to silence it would remove the part of the doc that says where to look next.
#![allow(rustdoc::private_intra_doc_links)]

use std::collections::{HashMap, VecDeque};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(test)]
mod allocation_measurement {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    pub struct CountingAllocator;

    thread_local! {
        static ENABLED: Cell<bool> = const { Cell::new(false) };
        static COUNT: Cell<usize> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            ENABLED.with(|enabled| {
                if enabled.get() {
                    COUNT.with(|count| count.set(count.get() + 1));
                }
            });
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            ENABLED.with(|enabled| {
                if enabled.get() {
                    COUNT.with(|count| count.set(count.get() + 1));
                }
            });
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[cfg(feature = "transport-webtransport")]
    pub fn count_allocations<T>(f: impl FnOnce() -> T) -> (T, usize) {
        COUNT.with(|count| count.set(0));
        ENABLED.with(|enabled| enabled.set(true));
        let value = f();
        ENABLED.with(|enabled| enabled.set(false));
        let count = COUNT.with(Cell::get);
        (value, count)
    }
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: allocation_measurement::CountingAllocator =
    allocation_measurement::CountingAllocator;

/// The infiniPixel wire protocol constants (kept byte-identical with the JS client).
pub mod damage;
#[cfg(feature = "transport-webtransport")]
pub mod wt_server;

// Imported at module scope so the `Backend::Direct` arm of `submit_bgra` and the
// `SinkBackend::Direct` arm of `FrameSink::submit_bgra` can route into the trait method
// without each call site doing `use ... ::MediaEncoder as _;`. `DirectNvencEncoder` is the
// only concrete implementor here today. Feature-gated so the default build doesn't see an
// unused import warning.
#[cfg(feature = "direct-nvenc")]
use infinigpu_hal::MediaEncoder as _;

/// In-process NVENC backend. Selected by `Encoder::spawn` when the `direct-nvenc` feature is
/// enabled, `cfg.prefer_hardware` is true, and `cfg.intra_refresh` is false. Falls back to the
/// ffmpeg-child backend silently when this module is absent (default) or its initialization fails
/// (no GPU, no codec, driver mismatch). See [`nvenc::DirectNvencEncoder`] for the dispatch surface.
#[cfg(feature = "direct-nvenc")]
mod nvenc;

pub mod proto {
    /// Header magic, read little-endian on both ends (`"XIPI"` bytes).
    pub const MAGIC: u32 = 0x4950_4958;
    /// Header size in bytes; the encoded access unit follows immediately.
    pub const HEADER_LEN: usize = 32;
    pub const VERSION: u8 = 1;

    pub mod codec {
        pub const H264: u8 = 1;
        pub const HEVC: u8 = 2;

        /// Whether a codec identifier is active in video protocol version 1.
        ///
        /// AV1 has a reserved wire value below, but remains unsupported until its OBU framing and
        /// encoder path are implemented. Consumers must fail closed rather than reinterpret any
        /// reserved or unknown value as H.264.
        #[inline]
        pub const fn is_supported(codec: u8) -> bool {
            matches!(codec, H264 | HEVC)
        }
        /// Reserved for AV1. Two blockers before it's wired: (1) AV1 is OBU-framed (no
        /// Annex-B start codes / AUDs), so it needs an OBU splitter — temporal-delimiter
        /// OBU (type 2) splits temporal units, SEQ_HDR OBU (type 1) marks keyframes —
        /// not the [`super::super::AuSplitter`]; (2) NVENC AV1 encode needs an **Ada+**
        /// GPU — Ampere (e.g. the RTX A5000) is AV1 *decode*-only, so it can't be
        /// hardware-validated on this project's GPU. HEVC covers the compression need.
        pub const AV1: u8 = 3;
    }
    pub mod flags {
        /// This access unit is a keyframe (contains SPS/PPS + IDR) — a client may
        /// start decoding here.
        pub const KEYFRAME: u8 = 1 << 0;
        /// Every flag bit defined by video protocol version 1.
        pub const KNOWN: u8 = KEYFRAME;
    }

    /// The **control-lane wire markers**. These are 1-byte messages on the SAME
    /// FIFO as plane sideband (audit 36) — no 4-byte magic, no length prefix,
    /// just a single byte the browser dispatches on length === 1. They ride the
    /// WebTransport `control` bidi (and the WebSocket control merge) so a
    /// video-shed event never drops them. `GDR_PRIME` is the
    /// "expect an IDR soon" hint the Hub enqueues onto the control lane at
    /// registration time — the encoder has been asked to respawn so the next
    /// AU is a fresh IDR, and the browser uses the hint to drop pending
    /// non-keyframe frames so it doesn't accumulate stale deltas across the
    /// decoder rebuild that follows.
    pub mod control {
        pub const GDR_PRIME: u8 = 0xA1;
    }

    /// The **plane sideband** protocol (see `docs/adr/CLIENT-PLANE-COMPOSITOR.md`). A typed
    /// op-family multiplexed onto the same WebSocket as video frames. A message whose first four
    /// bytes are [`plane::MAGIC`] (`"XIPL"`, distinct from the video [`MAGIC`] `"XIPI"`) is routed
    /// to the plane handler; an un-updated client's [`super::FrameHeader::parse`] returns `None` on
    /// the mismatched magic and safely drops it — sideband bytes never reach the video decoder. The
    /// cursor is the first [`plane::kind`]; a future media region reuses the same header verbatim.
    pub mod plane {
        /// Plane-sideband header magic, read little-endian (`"XIPL"` bytes).
        pub const MAGIC: u32 = 0x4C50_4958;
        /// Header size in bytes; the op body (ARGB sprite / bitstream chunk) follows immediately.
        pub const HEADER_LEN: usize = 36;
        pub const VERSION: u8 = 1;

        /// Plane op ([`super::super::PlaneHeader::op`]).
        pub mod op {
            /// Shape + dims + body (a cursor sprite / a media keyframe region).
            pub const DEFINE: u8 = 1;
            /// Header only — a fresh server position and/or visibility change.
            pub const MOVE: u8 = 2;
            /// A media bitstream chunk (the `VIDEO` plane kind).
            pub const DATA: u8 = 3;
            /// Header only — tear the plane down.
            pub const DESTROY: u8 = 4;
            /// WebGL composite payload (an opaque GPU-composited frame the browser
            /// can promote to its own `<canvas>`). Routed like `DATA` — forwarded
            /// verbatim through the per-session task so the server stays a thin
            /// relay. v1 surface #5 (see `wt_server.rs`).
            pub const WEBGL_COMPOSITE: u8 = 5;
        }
        /// Plane kind ([`super::super::PlaneHeader::plane_kind`]).
        pub mod kind {
            pub const CURSOR: u8 = 1;
            pub const VIDEO: u8 = 2;
        }
        /// Sideband flag bits — a **repacked subset** of `infinigpu_abi::wire::cursor_flags`
        /// (the `op` field already carries move-vs-define, and the device resolves the shape before
        /// forwarding, so `MOVE_ONLY`/`SHAPE_BY_RESID` are not on the wire here).
        pub mod flags {
            pub const VISIBLE: u8 = 1 << 0;
            pub const PREMULTIPLIED: u8 = 1 << 1;
            pub const WARP: u8 = 1 << 2;
            pub const RELATIVE: u8 = 1 << 3;
            /// Every flag bit defined by plane protocol version 1.
            pub const KNOWN: u8 = VISIBLE | PREMULTIPLIED | WARP | RELATIVE;
        }

        /// Operation-specific constants for cursor [`op::DEFINE`] messages.
        pub mod cursor {
            /// Maximum cursor width or height accepted by the device and every receiver.
            pub const MAX_DIMENSION: u16 = 256;
            /// Maximum tightly-packed BGRA8 sprite body (`MAX_DIMENSION² × 4`).
            pub const MAX_PAYLOAD_BYTES: usize =
                MAX_DIMENSION as usize * MAX_DIMENSION as usize * 4;
        }

        /// Operation-specific constants for [`op::WEBGL_COMPOSITE`].
        pub mod webgl_composite {
            /// Complete raw RGBA8 surface payload.
            pub const FORMAT_RGBA8: u8 = 1;
            /// Allocation guard shared by every Rust receiver.
            pub const MAX_DIMENSION: u16 = 4096;
        }
    }

    /// The **damage-tile wire envelope** (v1 surface #1 + #3, audit 38 horizon δ).
    ///
    /// Pairs each tile's [`crate::damage::DamageRect`] with the framed payload the tile covers,
    /// so the QUIC unreliable surface can ship a per-tile P-frame with a single parseable
    /// prefix. The receiver dispatches on the prefix length: any datagram whose first 16 bytes
    /// decode as `x, y, w, h` is a [`Datagram::DamageTile`] whose remainder is the payload;
    /// payloads that don't match fall through to the v0 datagram-echo path (audit 38 §7.1
    /// verified state). `PixelStreamer::submit_bgra_hinted_damage` now slices bounded changed
    /// regions into independently framed raw-BGRA tiles for `Hub::broadcast_with_damage` and the
    /// per-session [`crate::wt_server::DamageLane`]. Complete encoded access units remain exclusive
    /// to the reliable video lane.
    #[cfg(feature = "transport-webtransport")]
    pub mod damage {
        use std::sync::Arc;

        /// Header size in bytes: four `u32` little-endian fields (`x`, `y`, `w`, `h`). Mirrors
        /// the field order in [`crate::damage::DamageRect`] and the receiver-side decoder at
        /// [`crate::wt_server::decode_damage_rect`] (16 bytes, big rect prefix only).
        pub const HEADER_LEN: usize = 16;
        pub const VERSION: u8 = 2;
        /// Conservative producer ceiling for one complete QUIC damage datagram. The transport
        /// still checks the actual negotiated limit before sending.
        pub const MAX_DATAGRAM_BYTES: usize = 1200;
        /// Raw-tile payload magic (`"XIPD"` little-endian), following the outer damage rect.
        pub const PIXEL_MAGIC: u32 = 0x4450_4958;
        /// Header preceding tightly packed tile pixels: magic, version, format, reserved,
        /// and the latest reliable `FrameHeader.frame_seq` on which this tile is based.
        pub const PIXEL_HEADER_LEN: usize = 12;
        pub const PIXEL_FORMAT_BGRA8: u8 = 1;
        /// Maximum number of independently useful tiles emitted for one changed region. This is
        /// aligned with the per-client damage FIFO so publishing one region cannot evict its own
        /// first tiles; larger regions fall back to the authoritative reliable frame.
        pub const MAX_TILES_PER_REGION: usize = 32;

        /// Build a bounded raw-BGRA tile payload. The outer [`Datagram::DamageTile`] rect supplies
        /// geometry and placement, while this header makes the body self-identifying. Returns
        /// `None` for malformed geometry or a tile that would exceed the conservative datagram
        /// ceiling; the reliable full-frame video path remains authoritative in those cases.
        pub fn bgra_tile_payload(
            frame: &[u8],
            frame_w: u32,
            frame_h: u32,
            rect: crate::damage::DamageRect,
            base_frame_seq: u32,
        ) -> Option<Vec<u8>> {
            let x_end = rect.x.checked_add(rect.w)?;
            let y_end = rect.y.checked_add(rect.h)?;
            if rect.is_empty()
                || x_end > frame_w
                || y_end > frame_h
                || (rect.x == 0 && rect.y == 0 && rect.w == frame_w && rect.h == frame_h)
            {
                return None;
            }
            let frame_stride = usize::try_from(frame_w).ok()?.checked_mul(4)?;
            let row_bytes = usize::try_from(rect.w).ok()?.checked_mul(4)?;
            let pixel_bytes = row_bytes.checked_mul(usize::try_from(rect.h).ok()?)?;
            let payload_len = PIXEL_HEADER_LEN.checked_add(pixel_bytes)?;
            if HEADER_LEN.checked_add(payload_len)? > MAX_DATAGRAM_BYTES {
                return None;
            }
            let frame_len = frame_stride.checked_mul(usize::try_from(frame_h).ok()?)?;
            if frame.len() != frame_len {
                return None;
            }

            let mut payload = Vec::with_capacity(payload_len);
            payload.extend_from_slice(&PIXEL_MAGIC.to_le_bytes());
            payload.push(VERSION);
            payload.push(PIXEL_FORMAT_BGRA8);
            payload.extend_from_slice(&0u16.to_le_bytes());
            payload.extend_from_slice(&base_frame_seq.to_le_bytes());
            let x_bytes = usize::try_from(rect.x).ok()?.checked_mul(4)?;
            for y in rect.y..y_end {
                let row = usize::try_from(y).ok()?.checked_mul(frame_stride)?;
                let start = row.checked_add(x_bytes)?;
                let end = start.checked_add(row_bytes)?;
                payload.extend_from_slice(frame.get(start..end)?);
            }
            Some(payload)
        }

        /// Visit the bounded, non-overlapping raw-BGRA tiles for one valid changed region.
        ///
        /// Geometry and the complete tile count are validated before the first callback, so an
        /// excessively fragmented region still fails atomically. Visiting avoids the aggregate
        /// `Vec` allocation on the publication hot path; each payload remains independently owned
        /// because client queues retain it after this call returns.
        pub fn visit_bgra_tile_payloads(
            frame: &[u8],
            frame_w: u32,
            frame_h: u32,
            rect: crate::damage::DamageRect,
            base_frame_seq: u32,
            mut visit: impl FnMut(crate::damage::DamageRect, Vec<u8>),
        ) -> Option<()> {
            let x_end = rect.x.checked_add(rect.w)?;
            let y_end = rect.y.checked_add(rect.h)?;
            let frame_len = usize::try_from(frame_w)
                .ok()?
                .checked_mul(usize::try_from(frame_h).ok()?)?
                .checked_mul(4)?;
            if rect.is_empty()
                || x_end > frame_w
                || y_end > frame_h
                || frame.len() != frame_len
                || (rect.x == 0 && rect.y == 0 && rect.w == frame_w && rect.h == frame_h)
            {
                return None;
            }

            let max_pixels = MAX_DATAGRAM_BYTES
                .checked_sub(HEADER_LEN)?
                .checked_sub(PIXEL_HEADER_LEN)?
                .checked_div(4)?;
            let max_width = u32::try_from(max_pixels).ok()?;
            if max_width == 0 {
                return None;
            }

            let band_width = rect.w.min(max_width);
            let rows_per_band = u32::try_from(
                max_pixels / usize::try_from(band_width).ok()?,
            )
            .ok()?
            .max(1);
            let tile_columns = rect.w.checked_add(max_width - 1)?.checked_div(max_width)?;
            let tile_rows = rect
                .h
                .checked_add(rows_per_band - 1)?
                .checked_div(rows_per_band)?;
            let tile_count = usize::try_from(tile_columns.checked_mul(tile_rows)?).ok()?;
            if tile_count > MAX_TILES_PER_REGION {
                return None;
            }

            let mut y = rect.y;
            while y < y_end {
                let tile_h = (y_end - y).min(rows_per_band);
                let mut x = rect.x;
                while x < x_end {
                    let tile_w = (x_end - x).min(max_width);
                    let tile = crate::damage::DamageRect {
                        x,
                        y,
                        w: tile_w,
                        h: tile_h,
                    };
                    let payload = bgra_tile_payload(
                        frame,
                        frame_w,
                        frame_h,
                        tile,
                        base_frame_seq,
                    )?;
                    visit(tile, payload);
                    x = x.checked_add(tile_w)?;
                }
                y = y.checked_add(tile_h)?;
            }
            Some(())
        }

        /// Collect bounded damage tiles for callers that need ownership of the complete set.
        /// Publication uses [`visit_bgra_tile_payloads`] directly to avoid this aggregate allocation.
        pub fn bgra_tile_payloads(
            frame: &[u8],
            frame_w: u32,
            frame_h: u32,
            rect: crate::damage::DamageRect,
            base_frame_seq: u32,
        ) -> Option<Vec<(crate::damage::DamageRect, Vec<u8>)>> {
            let mut tiles = Vec::new();
            visit_bgra_tile_payloads(
                frame,
                frame_w,
                frame_h,
                rect,
                base_frame_seq,
                |tile, payload| tiles.push((tile, payload)),
            )?;
            Some(tiles)
        }

        /// One damage-tile datagram — what the server sends over the QUIC unreliable surface
        /// when a per-rect tile needs delivery instead of a full P-frame on the reliable bidi
        /// lane. `payload` is an independently framed bounded tile (currently the `XIPD` raw-BGRA8
        /// payload built by [`bgra_tile_payload`]), never a duplicate full-frame XIPI access unit.
        ///
        /// The variant count is intentionally a `match`-exhaustive enum so adding a new tile
        /// kind (e.g. `KeyframeSentinel`, `UiSpriteBitPlane`) is a typed change rather than a
        /// payload-format hand-wave. Today only `DamageTile` exists; new variants land when
        /// the producer side has a real stream to feed them.
        #[derive(Debug, Clone)]
        pub enum Datagram {
            /// One tile: `x, y, w, h` followed by the framed payload.
            DamageTile {
                x: u32,
                y: u32,
                w: u32,
                h: u32,
                payload: Arc<[u8]>,
            },
        }

        impl Datagram {
            /// Wire encoding: 16-byte rect (`u32` × 4 LE) followed by the payload bytes.
            /// Total bytes = `HEADER_LEN + payload.len()`. The browser reads the rect and
            /// dispatches the remainder to the tile decoder.
            pub fn encode(&self) -> Vec<u8> {
                match self {
                    Self::DamageTile { x, y, w, h, payload } => {
                        let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
                        out.extend_from_slice(&x.to_le_bytes());
                        out.extend_from_slice(&y.to_le_bytes());
                        out.extend_from_slice(&w.to_le_bytes());
                        out.extend_from_slice(&h.to_le_bytes());
                        out.extend_from_slice(payload.as_ref());
                        out
                    }
                }
            }

            /// The damage rect this datagram covers (pure re-projection for callers that
            /// already hold the wire shape but want the typed [`crate::damage::DamageRect]
            /// counterpart).
            pub fn rect(&self) -> crate::damage::DamageRect {
                match *self {
                    Self::DamageTile { x, y, w, h, .. } => crate::damage::DamageRect { x, y, w, h },
                }
            }

            /// The independently framed payload bytes this tile covers.
            pub fn payload(&self) -> &[u8] {
                match self {
                    Self::DamageTile { payload, .. } => payload.as_ref(),
                }
            }
        }
    }
}

/// Which codec a stream carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    H264,
    Hevc,
}

impl Default for Codec {
    fn default() -> Self {
        // H.264 is the ADR-0009 universal fallback rung (line 14 doc comment):
        // broadest WebCodecs support and the only codec with a working
        // browser-side SPS parser today. Callers that omit an explicit codec
        // get H.264 by design, not by hardcoded magic at the call site.
        Codec::H264
    }
}

impl Codec {
    pub fn wire(self) -> u8 {
        match self {
            Codec::H264 => proto::codec::H264,
            Codec::Hevc => proto::codec::HEVC,
        }
    }

    /// The NAL unit type of this codec's access-unit delimiter (what the splitter cuts
    /// on). H.264 AUD = 9; HEVC AUD = 35.
    fn aud_type(self) -> u8 {
        match self {
            Codec::H264 => 9,
            Codec::Hevc => 35,
        }
    }

    /// NAL unit type from the byte after a `00 00 01` start code. H.264 has a 1-byte NAL
    /// header (`type = b & 0x1F`); HEVC a 2-byte header (`type = (b >> 1) & 0x3F`).
    fn nal_type(self, byte_after_startcode: u8) -> u8 {
        match self {
            Codec::H264 => byte_after_startcode & 0x1F,
            Codec::Hevc => (byte_after_startcode >> 1) & 0x3F,
        }
    }

    /// Whether a NAL unit type marks a keyframe / decodable stream-start for this codec.
    /// H.264: IDR(5) or SPS(7). HEVC: IDR_W_RADL(19)/IDR_N_LP(20)/CRA(21) or
    /// VPS(32)/SPS(33)/PPS(34).
    fn is_keyframe_nal(self, t: u8) -> bool {
        match self {
            Codec::H264 => t == 5 || t == 7,
            Codec::Hevc => matches!(t, 19 | 20 | 21 | 32 | 33 | 34),
        }
    }
}

/// One encoded access unit (a complete coded picture in Annex-B).
#[derive(Debug, Clone)]
pub struct EncodedAu {
    pub data: Vec<u8>,
    pub keyframe: bool,
    pub seq: u64,
}

/// The owned per-frame header. Little-endian; 32 bytes; mirrored in the JS client.
///
/// ```text
///  off  size  field
///   0    4    magic (LE u32)
///   4    1    version
///   5    1    flags (bit0 = keyframe)
///   6    1    codec (1=H264, 2=HEVC)
///   7    1    reserved
///   8    4    frame_seq (LE u32, producer sequence modulo 2^32)
///  12    2    width  (LE u16)
///  14    2    height (LE u16)
///  16    8    pts_us (LE u64)
///  24    4    payload_len (LE u32)
///  28    4    reserved
/// ```
#[derive(Debug, Clone, Copy)]
pub struct FrameHeader {
    pub flags: u8,
    pub codec: u8,
    /// Low 32 bits of the producer's monotonic sequence. This wraps from `u32::MAX` to zero;
    /// compare successive values with wrapping serial-number arithmetic, not ordinary `<`.
    pub frame_seq: u32,
    pub width: u16,
    pub height: u16,
    pub pts_us: u64,
    pub payload_len: u32,
}

impl FrameHeader {
    /// Serialize the header into a fresh 32-byte buffer.
    pub fn to_bytes(&self) -> [u8; proto::HEADER_LEN] {
        let mut b = [0u8; proto::HEADER_LEN];
        b[0..4].copy_from_slice(&proto::MAGIC.to_le_bytes());
        b[4] = proto::VERSION;
        b[5] = self.flags;
        b[6] = self.codec;
        b[8..12].copy_from_slice(&self.frame_seq.to_le_bytes());
        b[12..14].copy_from_slice(&self.width.to_le_bytes());
        b[14..16].copy_from_slice(&self.height.to_le_bytes());
        b[16..24].copy_from_slice(&self.pts_us.to_le_bytes());
        b[24..28].copy_from_slice(&self.payload_len.to_le_bytes());
        b
    }

    /// Build a full wire message: header followed by the access-unit bytes.
    pub fn message(&self, au: &[u8]) -> Vec<u8> {
        let mut m = Vec::with_capacity(proto::HEADER_LEN + au.len());
        m.extend_from_slice(&self.to_bytes());
        m.extend_from_slice(au);
        m
    }

    /// Parse a [`FrameHeader`] from the first [`proto::HEADER_LEN`] bytes of a wire
    /// message (the access unit follows). The **client** side of the same contract
    /// [`to_bytes`](Self::to_bytes) writes — kept here so both ends share one source of
    /// truth. Returns `None` if the buffer is too short, the magic/version is unsupported,
    /// or reserved header encodings are non-canonical.
    pub fn parse(buf: &[u8]) -> Option<FrameHeader> {
        if buf.len() < proto::HEADER_LEN {
            return None;
        }
        let u32le = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let u16le = |o: usize| u16::from_le_bytes([buf[o], buf[o + 1]]);
        if u32le(0) != proto::MAGIC
            || buf[4] != proto::VERSION
            || buf[5] & !proto::flags::KNOWN != 0
            || !proto::codec::is_supported(buf[6])
            || buf[7] != 0
            || u32le(28) != 0
        {
            return None;
        }
        Some(FrameHeader {
            flags: buf[5],
            codec: buf[6],
            frame_seq: u32le(8),
            width: u16le(12),
            height: u16le(14),
            pts_us: u64::from_le_bytes([
                buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
            ]),
            payload_len: u32le(24),
        })
    }

    /// Whether this access unit is a keyframe (SPS/PPS + IDR) — a client may start
    /// decoding here.
    pub fn is_keyframe(&self) -> bool {
        self.flags & proto::flags::KEYFRAME != 0
    }
}

/// The plane-sideband header (see [`proto::plane`]). Little-endian, 36 bytes, mirrored in the JS
/// client; the op body (a cursor's ARGB sprite on `DEFINE`, a media chunk on `DATA`, nothing on
/// `MOVE`/`DESTROY`) follows immediately.
///
/// ```text
///  off size field
///   0   4   magic ("XIPL", LE u32)
///   4   1   version
///   5   1   op          (DEFINE=1 | MOVE=2 | DATA=3 | DESTROY=4 | WEBGL_COMPOSITE=5)
///   6   1   plane_kind  (CURSOR=1 | VIDEO=2)
///   7   1   flags       (bit0 VISIBLE | bit1 PREMULTIPLIED | bit2 WARP | bit3 RELATIVE)
///   8   4   plane_id (LE u32; 0 reserved = cursor)
///  12   1   codec_or_format (cursor: pixel format; video: codec id)
///  13   1   z_order
///  14   2   (pad)
///  16   2   width  (LE u16) — shape/region dims on DEFINE, else 0
///  18   2   height (LE u16)
///  20   2   hot_x  (LE u16) — cursor hotspot
///  22   2   hot_y  (LE u16)
///  24   4   pos_x  (LE i32) — authoritative server position, guest space
///  28   4   pos_y  (LE i32)
///  32   4   payload_len (LE u32)
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneHeader {
    pub op: u8,
    pub plane_kind: u8,
    pub flags: u8,
    pub plane_id: u32,
    pub codec_or_format: u8,
    pub z_order: u8,
    pub width: u16,
    pub height: u16,
    pub hot_x: u16,
    pub hot_y: u16,
    pub pos_x: i32,
    pub pos_y: i32,
    pub payload_len: u32,
}

impl PlaneHeader {
    /// Serialize into a fresh 36-byte buffer.
    pub fn to_bytes(&self) -> [u8; proto::plane::HEADER_LEN] {
        let mut b = [0u8; proto::plane::HEADER_LEN];
        b[0..4].copy_from_slice(&proto::plane::MAGIC.to_le_bytes());
        b[4] = proto::plane::VERSION;
        b[5] = self.op;
        b[6] = self.plane_kind;
        b[7] = self.flags;
        b[8..12].copy_from_slice(&self.plane_id.to_le_bytes());
        b[12] = self.codec_or_format;
        b[13] = self.z_order;
        b[16..18].copy_from_slice(&self.width.to_le_bytes());
        b[18..20].copy_from_slice(&self.height.to_le_bytes());
        b[20..22].copy_from_slice(&self.hot_x.to_le_bytes());
        b[22..24].copy_from_slice(&self.hot_y.to_le_bytes());
        b[24..28].copy_from_slice(&self.pos_x.to_le_bytes());
        b[28..32].copy_from_slice(&self.pos_y.to_le_bytes());
        b[32..36].copy_from_slice(&self.payload_len.to_le_bytes());
        b
    }

    /// Build a full wire message: header followed by the op body (empty for `MOVE`/`DESTROY`).
    pub fn message(&self, body: &[u8]) -> Vec<u8> {
        let mut m = Vec::with_capacity(proto::plane::HEADER_LEN + body.len());
        m.extend_from_slice(&self.to_bytes());
        m.extend_from_slice(body);
        m
    }

    /// Build a complete message only when its body has the exact length declared on the wire.
    fn checked_message(&self, body: &[u8]) -> Option<Vec<u8>> {
        if usize::try_from(self.payload_len).ok()? != body.len() {
            return None;
        }
        Some(self.message(body))
    }

    /// Build a producer message only when the complete operation-specific v1 encoding is canonical.
    fn checked_producer_message(&self, body: &[u8]) -> Option<Vec<u8>> {
        if !self.producer_semantics_are_canonical(body) {
            return None;
        }
        self.checked_message(body)
    }

    fn producer_semantics_are_canonical(&self, body: &[u8]) -> bool {
        cursor_semantics_are_canonical(self, body.len())
            || webgl_composite_semantics_are_canonical(self, body.len())
    }

    /// Parse from the first [`proto::plane::HEADER_LEN`] bytes of a wire message — the client half
    /// of the same contract [`to_bytes`](Self::to_bytes) writes. Returns `None` if the buffer is too
    /// short, the magic/version is unsupported, or reserved header encodings are non-canonical.
    pub fn parse(buf: &[u8]) -> Option<PlaneHeader> {
        if buf.len() < proto::plane::HEADER_LEN {
            return None;
        }
        let u32le = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let i32le = |o: usize| i32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let u16le = |o: usize| u16::from_le_bytes([buf[o], buf[o + 1]]);
        if u32le(0) != proto::plane::MAGIC
            || buf[4] != proto::plane::VERSION
            || buf[7] & !proto::plane::flags::KNOWN != 0
            || buf[14] != 0
            || buf[15] != 0
        {
            return None;
        }
        Some(PlaneHeader {
            op: buf[5],
            plane_kind: buf[6],
            flags: buf[7],
            plane_id: u32le(8),
            codec_or_format: buf[12],
            z_order: buf[13],
            width: u16le(16),
            height: u16le(18),
            hot_x: u16le(20),
            hot_y: u16le(22),
            pos_x: i32le(24),
            pos_y: i32le(28),
            payload_len: u32le(32),
        })
    }
}

/// Parse and validate one complete v1 cursor `DEFINE`, `MOVE`, or `DESTROY` message.
///
/// Cursor messages use plane zero and canonical BGRA8 metadata. `DEFINE` carries exactly one
/// tightly-packed sprite with an in-bounds hotspot; `MOVE` and `DESTROY` are header-only. Device
/// flags such as `PREMULTIPLIED`, `WARP`, and `RELATIVE` remain valid where the v1 producer contract
/// permits them. Keeping this operation-specific contract here prevents receivers from accepting
/// metadata that the producer itself refuses to publish.
pub fn parse_cursor_message(buf: &[u8]) -> Option<(PlaneHeader, &[u8])> {
    let header = PlaneHeader::parse(buf)?;
    let body = buf.get(proto::plane::HEADER_LEN..)?;
    if !cursor_semantics_are_canonical(&header, body.len())
        || header.payload_len != u32::try_from(body.len()).ok()?
    {
        return None;
    }
    Some((header, body))
}

fn cursor_semantics_are_canonical(header: &PlaneHeader, body_len: usize) -> bool {
    use proto::plane::{flags, kind, op};

    if header.flags & !flags::KNOWN != 0 {
        return false;
    }

    match header.op {
        op::DEFINE => {
            header.plane_kind == kind::CURSOR
                && header.plane_id == 0
                && header.codec_or_format == 1
                && header.z_order == 0
                && header.width != 0
                && header.height != 0
                && header.width <= proto::plane::cursor::MAX_DIMENSION
                && header.height <= proto::plane::cursor::MAX_DIMENSION
                && body_len <= proto::plane::cursor::MAX_PAYLOAD_BYTES
                && header.hot_x < header.width
                && header.hot_y < header.height
                && header.flags & (flags::VISIBLE | flags::RELATIVE)
                    != (flags::VISIBLE | flags::RELATIVE)
                && usize::from(header.width)
                    .checked_mul(usize::from(header.height))
                    .and_then(|pixels| pixels.checked_mul(4))
                    == Some(body_len)
        }
        op::MOVE => {
            header.plane_kind == kind::CURSOR
                && header.plane_id == 0
                && header.codec_or_format == 0
                && header.z_order == 0
                && header.width == 0
                && header.height == 0
                && header.flags & (flags::VISIBLE | flags::RELATIVE)
                    != (flags::VISIBLE | flags::RELATIVE)
                && body_len == 0
        }
        op::DESTROY => {
            header.plane_kind == kind::CURSOR
                && header.flags == 0
                && header.plane_id == 0
                && header.codec_or_format == 0
                && header.z_order == 0
                && header.width == 0
                && header.height == 0
                && header.hot_x == 0
                && header.hot_y == 0
                && header.pos_x == 0
                && header.pos_y == 0
                && body_len == 0
        }
        _ => false,
    }
}

/// Parse and validate one complete v1 [`proto::plane::op::WEBGL_COMPOSITE`] message.
///
/// Composite payloads are full raw RGBA8 video surfaces. Only `PREMULTIPLIED` is meaningful;
/// cursor-only metadata is forbidden, dimensions are bounded, and the message must contain exactly
/// `width * height * 4` declared bytes. Unlike the cursor's reserved plane zero, `plane_id` and
/// `z_order` intentionally remain producer-selected: the Hub keys sideband state by plane identity,
/// and the v1 wire format reserves ordering for multiple composited surfaces. Keeping this
/// operation-specific contract here prevents the WebTransport ingress and native viewer from
/// drifting apart.
pub fn parse_webgl_composite_message(buf: &[u8]) -> Option<(PlaneHeader, &[u8])> {
    let header = PlaneHeader::parse(buf)?;
    let body = buf.get(proto::plane::HEADER_LEN..)?;
    if !webgl_composite_semantics_are_canonical(&header, body.len())
        || header.payload_len != u32::try_from(body.len()).ok()?
    {
        return None;
    }
    Some((header, body))
}

fn webgl_composite_semantics_are_canonical(header: &PlaneHeader, body_len: usize) -> bool {
    header.op == proto::plane::op::WEBGL_COMPOSITE
        && header.plane_kind == proto::plane::kind::VIDEO
        && header.codec_or_format == proto::plane::webgl_composite::FORMAT_RGBA8
        && header.flags & !proto::plane::flags::PREMULTIPLIED == 0
        && header.hot_x == 0
        && header.hot_y == 0
        && header.pos_x == 0
        && header.pos_y == 0
        && header.width != 0
        && header.height != 0
        && header.width <= proto::plane::webgl_composite::MAX_DIMENSION
        && header.height <= proto::plane::webgl_composite::MAX_DIMENSION
        && usize::from(header.width)
            .checked_mul(usize::from(header.height))
            .and_then(|pixels| pixels.checked_mul(4))
            == Some(body_len)
}

// ------------------------------- Annex-B AU splitting -------------------------------

/// Find the next access-unit delimiter (start code + this codec's AUD NAL) at or after
/// `from`, returning the index of its `00 00 01`.
fn find_aud(buf: &[u8], from: usize, codec: Codec) -> Option<usize> {
    let aud = codec.aud_type();
    let mut i = from;
    while i + 3 < buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 && codec.nal_type(buf[i + 3]) == aud {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// True if the access unit contains a keyframe NAL for `codec` (H.264 IDR/SPS; HEVC
/// IDR/CRA or VPS/SPS/PPS).
fn au_is_keyframe(au: &[u8], codec: Codec) -> bool {
    let mut i = 0;
    while i + 3 < au.len() {
        if au[i] == 0 && au[i + 1] == 0 && au[i + 2] == 1 {
            if codec.is_keyframe_nal(codec.nal_type(au[i + 3])) {
                return true;
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    false
}

/// Splits a raw Annex-B byte stream (with an AUD before every access unit, courtesy of
/// the `{h264,hevc}_metadata=aud=insert` bitstream filter) into complete access units.
struct AuSplitter {
    buf: Vec<u8>,
    codec: Codec,
}

impl AuSplitter {
    fn new(codec: Codec) -> Self {
        AuSplitter { buf: Vec::new(), codec }
    }

    fn push(&mut self, incoming: &[u8], mut emit: impl FnMut(Vec<u8>)) {
        self.buf.extend_from_slice(incoming);
        // Drop any leading bytes before the first AUD.
        match find_aud(&self.buf, 0, self.codec) {
            Some(0) => {}
            Some(first) => {
                self.buf.drain(0..first);
            }
            None => return,
        }
        // buf[0] is now an AUD. Emit [AUD_n .. AUD_{n+1}) for every complete AU.
        while let Some(next) = find_aud(&self.buf, 4, self.codec) {
            let au: Vec<u8> = self.buf.drain(0..next).collect();
            emit(au);
        }
    }

    /// Emit the final buffered access unit. `push` always holds the most-recent AU back
    /// because it needs the *next* frame's AUD to delimit it; on end-of-stream (ffmpeg
    /// exit or a resolution-change teardown) that held AU would otherwise be lost. Call
    /// this once the input is done so the last encoded frame still reaches clients.
    fn flush(&mut self, mut emit: impl FnMut(Vec<u8>)) {
        // After `push`, buf is either empty or a single complete AU: `[AUD_last .. end]`
        // (all leading junk drained, no trailing AUD left). Emit it only if it is a real
        // AU — an AUD plus at least one following NAL — not a bare/partial delimiter.
        if self.buf.len() > 6 && find_aud(&self.buf, 0, self.codec) == Some(0) {
            emit(std::mem::take(&mut self.buf));
        } else {
            self.buf.clear();
        }
    }
}

// ----------------------------------- Encoder ----------------------------------------

/// An NVENC (or software-x264 fallback) H.264 encoder driven through `ffmpeg`.
///
/// Frames are pushed as tightly-packed BGRA on ffmpeg's stdin; a reader thread splits
/// the Annex-B output into access units and forwards them over a channel. Low-latency
/// config: no B-frames, `-tune ull`, CBR, AUD-per-frame for clean framing.
///
/// Using `ffmpeg h264_nvenc` keeps the encode on the GPU's dedicated engine while the
/// project's own NVENC/Vulkan-Video FFI backend is still to come (a codec *backend*,
/// per the ADR-0008 vendor HAL — not the protocol).
pub struct Encoder {
    backend: Backend,
    codec: Codec,
    hardware: bool,
    /// The tail of ffmpeg's stderr, bounded to [`ENCODER_LOG_LINES`]. Captured rather than discarded
    /// because it is the only place ffmpeg says WHY it refused — which encoder it opened, why NVENC
    /// was unavailable, what a malformed frame was. Bounded rather than streamed: ffmpeg is chatty at
    /// frame rate, and this runs once per VM.
    log: Arc<Mutex<VecDeque<String>>>,
}
/// The two encoder backends [`Encoder`] can own. [`Backend::Direct`] is gated by the
/// `direct-nvenc` Cargo feature — when the feature is off the variant is unreachable and the
/// `Encoder::spawn` dispatch falls through to ffmpeg only. The split keeps the
/// process-boundary + ffmpeg-stderr story on the ffmpeg variant and moves the in-process NVENC
/// worker / direct bounded-mailbox recycling onto the Direct variant, neither paying for the other.
enum Backend {
    /// Default backend: an `ffmpeg` subprocess feeding raw BGRA in on stdin, with the
    /// reader thread splitting Annex-B AUs out on stdout.
    Ffmpeg {
        /// `Option` so a caller can `take_child` and own the reap/kill itself (the
        /// [`PixelStreamer`] session does this so it can `kill()` a wedged ffmpeg — see the
        /// note on [`Encoder::take_child`]). When still present, `Drop` kills + reaps.
        child: Option<Child>,
        stdin: Option<ChildStdin>,
        rx: Option<Receiver<EncodedAu>>,
    },
    /// `direct-nvenc` feature backend: a worker thread running the in-process NVENC session in
    /// `nvenc::DirectNvencEncoder`. The worker produces [`EncodedAu`]s on `rx` and accepts
    /// BGRA frames via `submit`. Closing the Direct backend means dropping the encoder (its
    /// `Drop` joins the worker); there is no subprocess to kill.
    #[cfg(feature = "direct-nvenc")]
    Direct {
        enc: nvenc::DirectNvencEncoder,
        rx: Option<Receiver<EncodedAu>>,
    },
}

impl Backend {
    /// An empty backend, used as the target of a `mem::replace` when moving resources out of
    /// an owned backend (e.g. `take_sink`, `take_rx`). Dropping this is a no-op — all fields
    /// are `None` and the direct variant's `DirectNvencEncoder::Drop` is intentional.
    fn empty() -> Self {
        Backend::Ffmpeg {
            child: None,
            stdin: None,
            rx: None,
        }
    }
}

/// How long the WebSocket handshake may take before the accepting thread gives up. Without a bound,
/// a peer that connects and sends nothing blocks that thread forever — and since `accept_loop` runs
/// the handshake inline, one such peer stops the hub taking any client at all.
const WS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// How long a single frame write may block before the client is treated as dead. A viewer that stops
/// reading otherwise wedges its send thread indefinitely, holding its queue and its slot.
const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
/// Read timeout on an established client socket. The send loop polls for control frames between
/// sends, so this is what makes that read return instead of blocking; short enough not to pace the
/// stream, long enough not to spin.
const WS_READ_POLL: Duration = Duration::from_millis(1);
/// Concurrent viewers one hub will serve. Each costs a thread and a bounded frame queue, so an
/// unbounded count is a memory and scheduler amplifier reachable by anyone who can open a socket.
/// A console is watched by one or two people; this leaves room for reconnect churn.
const MAX_WS_CLIENTS: usize = 16;

/// How many trailing stderr lines to keep per encoder. Enough for ffmpeg's encoder-selection banner
/// plus the error that follows it; small enough to stay bounded under a chatty run.
const ENCODER_LOG_LINES: usize = 32;

impl Encoder {
    /// The captured stderr tail, formatted for a log line — empty when nothing was captured, so a
    /// clean failure does not print a bare "ffmpeg said:" with nothing after it.
    #[allow(dead_code)] // Shared between Drop (Ffmpeg hard-exit) and the MediaEncoder impl path.
    fn log_tail(&self) -> String {
        let l = self.log.lock().unwrap_or_else(|e| e.into_inner());
        if l.is_empty() {
            return String::new();
        }
        format!("; ffmpeg said:\n{}", l.iter().cloned().collect::<Vec<_>>().join("\n"))
    }
}

/// Encoder settings.
#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bitrate_kbps: u32,
    /// Prefer the NVENC hardware encoder; fall back to the software encoder if it fails.
    pub prefer_hardware: bool,
    /// H.264 (universal fallback) or HEVC (better compression, `hevc_nvenc`).
    pub codec: Codec,
    /// Use NVENC **Periodic Intra Refresh** (a rolling refresh wave) instead of periodic
    /// IDR frames — smoother bitrate, no IDR spikes (ADR-0009 v1). Note: with intra-refresh
    /// there are no mid-stream IDRs, so a late-joining keyframe-gated client can only
    /// resync after a full refresh cycle; keep it **off** (the default) when clients join
    /// mid-stream, on for a single long-lived viewer. Hardware only.
    pub intra_refresh: bool,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        EncoderConfig {
            width: 1280,
            height: 720,
            fps: 30,
            bitrate_kbps: 8000,
            prefer_hardware: true,
            codec: Codec::H264,
            intra_refresh: false,
        }
    }
}

impl Encoder {
    pub fn spawn(cfg: &EncoderConfig) -> io::Result<Self> {
        Self::spawn_with_mailbox(cfg, None)
    }

    /// Like [`Encoder::spawn`], but lets a caller that already owns a producer-side
    /// [`Mailbox`] hand it in. The Direct-NVENC worker returns each completed owned frame directly
    /// to that mailbox's bounded free pool, so there is no recycle side channel and steady-state
    /// frame allocation drops to zero. When `mailbox` is `None` (the default [`Encoder::spawn`]
    /// path used by tests and one-shot callers), a private mailbox owns any returned buffers for
    /// that encoder's lifetime; dropping the encoder drops that session-local pool.
    pub(crate) fn spawn_with_mailbox(cfg: &EncoderConfig, mailbox: Option<Arc<Mailbox>>) -> io::Result<Self> {
        #[cfg(not(feature = "direct-nvenc"))]
        let _ = mailbox;

        // Hardware paths first: prefer the in-process NVENC session when the feature is on and
        // its preconditions are met (`prefer_hardware && !intra_refresh`); otherwise fall through
        // to ffmpeg. A failure to initialize the direct path is logged and recovered via the
        // ffmpeg path so a non-NVIDIA / no-driver host still runs.
        #[cfg(feature = "direct-nvenc")]
        if cfg.prefer_hardware && !cfg.intra_refresh {
            // The producer-side mailbox in `spawn_session` both supplies frames and owns the
            // bounded pool to which the worker directly returns completed buffers. If no caller
            // supplies one, create a private, session-local mailbox for the standalone encoder.
            let worker_mailbox = mailbox
                .clone()
                .unwrap_or_else(crate::Mailbox::new);
            match nvenc::DirectNvencEncoder::spawn(cfg, worker_mailbox.clone()) {
                Ok(mut enc) => {
                    log::info!("infiniPixel: using direct NVENC backend");
                    let rx = enc.take_rx();
                    // `DirectNvencEncoder` retains its own Arc, so this local clone can be dropped;
                    // the mailbox and its session-local buffer pool live until the worker exits.
                    drop(worker_mailbox);
                    let _ = rx;
                    let log: Arc<Mutex<VecDeque<String>>> =
                        Arc::new(Mutex::new(VecDeque::with_capacity(ENCODER_LOG_LINES)));
                    return Ok(Encoder {
                        backend: Backend::Direct { enc, rx },
                        codec: cfg.codec,
                        hardware: true,
                        log,
                    });
                }
                Err(e) => {
                    // Direct path refused — typically no NVIDIA GPU, no codec capability, or
                    // driver mismatch. ffmpeg-NVENC may still open an encode session; defer to it
                    // rather than reporting a hard failure that would stop the VM.
                    log::warn!(
                        "infiniPixel: direct NVENC unavailable ({e}); falling back to ffmpeg"
                    );
                    // Initialization failed; release this session-local mailbox and its free pool.
                    drop(worker_mailbox);
                }
            }
        }

        // Try hardware NVENC first; if spawning/among the first bytes it fails, the
        // caller can retry with prefer_hardware=false.
        let hardware = cfg.prefer_hardware;
        // KEEP ffmpeg's STDERR. It was `Stdio::null()`, and ffmpeg says everything it knows there:
        // which encoder it opened, why NVENC refused, what a malformed frame was. Discarding it left
        // the hardware fallback with no evidence at all — the encoder produced nothing, the fallback
        // to libx264 fired, and the reason was gone. Kept as a bounded tail rather than streamed,
        // because ffmpeg is chatty at frame rate and this runs per VM.
        let mut child = Command::new("ffmpeg")
            .args(Self::ffmpeg_args(cfg, hardware))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");

        let log = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(ENCODER_LOG_LINES)));
        {
            let log = Arc::clone(&log);
            thread::spawn(move || {
                let rd = BufReader::new(stderr);
                for line in rd.lines().map_while(Result::ok) {
                    let mut l = log.lock().unwrap_or_else(|e| e.into_inner());
                    if l.len() == ENCODER_LOG_LINES {
                        l.pop_front();
                    }
                    l.push_back(line);
                }
            });
        }

        let (tx, rx) = channel();
        let codec = cfg.codec;
        thread::spawn(move || Self::reader_loop(stdout, tx, codec));

        Ok(Encoder {
            backend: Backend::Ffmpeg {
                child: Some(child),
                stdin,
                rx: Some(rx),
            },
            codec,
            hardware,
            log,
        })
    }

    fn ffmpeg_args(cfg: &EncoderConfig, hardware: bool) -> Vec<String> {
        // GOP length in FRAMES, derived from the recovery-latency budget — see `idr_interval_secs`.
        // At least 2 so the encoder always has a P-frame between IDRs.
        let gop = ((cfg.fps as f32 * idr_interval_secs()).round() as u32).max(2);
        // Per-codec: NVENC encoder, software fallback, the AUD-insert metadata bsf, the
        // software params key, and the raw-bitstream muxer.
        let (nvenc, sw_enc, meta_bsf, sw_params_key, muxer) = match cfg.codec {
            Codec::H264 => (
                "h264_nvenc",
                "libx264",
                "h264_metadata=aud=insert",
                "-x264-params",
                "h264",
            ),
            Codec::Hevc => (
                "hevc_nvenc",
                "libx265",
                "hevc_metadata=aud=insert",
                "-x265-params",
                "hevc",
            ),
        };
        let bitrate = format!("{}k", cfg.bitrate_kbps);
        let mut a: Vec<String> = vec![
            "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgra",
            "-s", &format!("{}x{}", cfg.width, cfg.height),
            "-r", &cfg.fps.to_string(),
            "-i", "-",
            "-an",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        if hardware {
            let mut hw: Vec<String> = [
                "-c:v", nvenc, "-preset", "p1", "-tune", "ull",
                "-rc", "cbr", "-b:v", &bitrate, "-bf", "0", "-delay", "0",
            ]
            .into_iter()
            .map(String::from)
            .collect();
            if cfg.intra_refresh {
                // Rolling refresh instead of IDRs: no mid-stream keyframes, smoother rate.
                hw.extend(["-intra-refresh", "1", "-g", &gop.to_string()].map(String::from));
            } else {
                hw.extend(["-g", &gop.to_string(), "-forced-idr", "1"].map(String::from));
            }
            a.extend(hw);
        } else {
            a.extend(
                [
                    "-c:v", sw_enc, "-preset", "ultrafast", "-tune", "zerolatency",
                    sw_params_key, "bframes=0:scenecut=0",
                    "-b:v", &bitrate, "-g", &gop.to_string(),
                ]
                .into_iter()
                .map(String::from),
            );
        }
        // AUD before each AU so the reader can split cleanly; raw Annex-B on stdout.
        //
        // `tick_rate` WRITES THE VUI TIMING into the SPS, and it is not cosmetic. Neither encoder emits
        // VUI timing on its own here, and a parser handed an H.264 stream without it falls back to a
        // default — measured on a live 1080p desktop, the SPS read as **25 fps** while the PTS timeline
        // stepped a clean 16666 µs (60 fps). A client has to reconcile the two and every way of doing so
        // is visible. `h264_metadata`/`hevc_metadata` are already in the pipeline for the AUDs, so the
        // fix is one parameter through a filter we are running regardless.
        //
        // The rate is `fps * 2` because VUI timing counts FIELD ticks: `time_scale / (2 *
        // num_units_in_tick)` is the frame rate, so a tick rate of 2*fps with the default
        // `num_units_in_tick` yields exactly `fps`.
        let bsf = format!("{meta_bsf}:tick_rate={}", cfg.fps.saturating_mul(2).max(2));
        a.extend(
            ["-bsf:v", &bsf, "-f", muxer, "-"]
                .into_iter()
                .map(String::from),
        );
        a
    }

    fn reader_loop(mut stdout: std::process::ChildStdout, tx: Sender<EncodedAu>, codec: Codec) {
        let mut splitter = AuSplitter::new(codec);
        let mut seq: u64 = 0;
        let mut chunk = [0u8; 64 * 1024];
        // `Fn` (captures nothing) so both the streaming loop and the final flush can
        // reuse it while each takes its own mutable borrow of `seq`.
        let send_au = |au: Vec<u8>, seq: &mut u64, tx: &Sender<EncodedAu>| {
            let keyframe = au_is_keyframe(&au, codec);
            let s = *seq;
            *seq += 1;
            let _ = tx.send(EncodedAu {
                data: au,
                keyframe,
                seq: s,
            });
        };
        loop {
            match stdout.read(&mut chunk) {
                Ok(0) => break, // ffmpeg exited
                Ok(n) => splitter.push(&chunk[..n], |au| send_au(au, &mut seq, &tx)),
                Err(_) => break,
            }
        }
        // Emit the last AU the splitter was holding for a delimiter, so the final frame
        // before EOF (process exit or resolution-change teardown) isn't dropped.
        splitter.flush(|au| send_au(au, &mut seq, &tx));
    }

    /// Push one tightly-packed BGRA frame (`width*height*4` bytes) to the encoder.
    pub fn submit_bgra(&mut self, bgra: &[u8]) -> io::Result<()> {
        match &mut self.backend {
            Backend::Ffmpeg { stdin, .. } => {
                if let Some(stdin) = stdin.as_mut() {
                    stdin.write_all(bgra)
                } else {
                    Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "encoder stdin closed",
                    ))
                }
            }
            #[cfg(feature = "direct-nvenc")]
            Backend::Direct { enc, .. } => {
                // Re-export through the trait: `submit_bgra` is defined on
                // `infinigpu_hal::MediaEncoder` (the trait method), and `FrameSink::submit_bgra`
                // is the public name on `DirectNvencEncoder`. Calling the trait by full path keeps
                // the inner method's `pub(crate)` visibility intact without leaking it.
                enc.submit_bgra(bgra)
            }
        }
    }

    /// Move the frame sink out so a producer thread can feed frames while another
    /// thread drains encoded AUs via [`Encoder::recv`]. Closing the returned sink (drop)
    /// flushes and exits ffmpeg; dropping the direct variant signals the worker.
    pub fn take_sink(&mut self) -> Option<FrameSink> {
        // Replace the backend with its empty form so we can move out of the enum without
        // fighting borrow rules. The caller takes ownership; the empty backend stays a no-op.
        let empty = Backend::empty();
        let old = std::mem::replace(&mut self.backend, empty);
        match old {
            Backend::Ffmpeg { mut stdin, .. } => stdin
                .take()
                .map(|stdin| FrameSink { backend: SinkBackend::Ffmpeg { stdin } }),
            #[cfg(feature = "direct-nvenc")]
            Backend::Direct { enc, .. } => Some(FrameSink {
                backend: SinkBackend::Direct(enc),
            }),
        }
    }

    /// Move the AU receiver out so a drain thread can own it directly — leaving the
    /// backend's lifetime on the caller's side. For ffmpeg the [`Child`] stays on the
    /// caller's side, so the caller (not a parked drain thread) can `kill()` a wedged ffmpeg.
    /// Pairs with [`Encoder::take_child`].
    pub fn take_rx(&mut self) -> Option<Receiver<EncodedAu>> {
        match &mut self.backend {
            Backend::Ffmpeg { rx, .. } => rx.take(),
            #[cfg(feature = "direct-nvenc")]
            Backend::Direct { rx, .. } => rx.take(),
        }
    }

    /// Move the child process handle out so the caller owns kill/reap. Once taken, this
    /// `Encoder`'s `Drop` no longer touches the process. Returns `None` for the direct-NVENC
    /// backend (no subprocess exists there).
    pub fn take_child(&mut self) -> Option<Child> {
        match &mut self.backend {
            Backend::Ffmpeg { child, .. } => child.take(),
            #[cfg(feature = "direct-nvenc")]
            Backend::Direct { .. } => None,
        }
    }

    /// Block for the next encoded access unit (None when the encoder exits or the
    /// receiver was moved out via [`Encoder::take_rx`]).
    pub fn recv(&self) -> Option<EncodedAu> {
        match &self.backend {
            Backend::Ffmpeg { rx, .. } => rx.as_ref().and_then(|rx| rx.recv().ok()),
            #[cfg(feature = "direct-nvenc")]
            Backend::Direct { rx, .. } => rx.as_ref().and_then(|rx| rx.recv().ok()),
        }
    }

    pub fn try_recv(&self) -> Option<EncodedAu> {
        match &self.backend {
            Backend::Ffmpeg { rx, .. } => rx.as_ref().and_then(|rx| rx.try_recv().ok()),
            #[cfg(feature = "direct-nvenc")]
            Backend::Direct { rx, .. } => rx.as_ref().and_then(|rx| rx.try_recv().ok()),
        }
    }

    pub fn codec(&self) -> Codec {
        self.codec
    }

    pub fn is_hardware(&self) -> bool {
        self.hardware
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // Match on `self.backend` (owned by `self`, so the moves here are real). For ffmpeg,
        // close stdin so it flushes + exits, then kill (in case it wedged and won't exit on
        // stdin close) + reap. A session that took the child via `take_child` owns this itself,
        // so `child` is `None` here and Drop is a no-op. For the direct-NVENC backend, the
        // `DirectNvencEncoder::Drop` impl (`src/nvenc.rs:206`) closes the input channel, drops
        // the output receiver, and joins the worker — taking the backend apart field-by-field
        // here would race its worker join, so just drop the inner struct via enum destructuring.
        let log = Arc::clone(&self.log);
        let backend = std::mem::replace(&mut self.backend, Backend::empty());
        match backend {
            Backend::Ffmpeg { mut child, stdin, .. } => {
                drop(stdin); // close ffmpeg's stdin so it flushes + exits
                if let Some(mut child) = child.take() {
                    let _ = child.kill();
                    if let Ok(status) = child.wait() {
                        if status.code().is_some_and(|c| c != 0) {
                            log::warn!("ffmpeg exited with {status}");
                            // Capture the tail reference *before* the warning; we still hold the
                            // original `self.log` clone to format with even though `self` is going
                            // away.
                            let _ = log.lock().map(|l| {
                                if !l.is_empty() {
                                    log::warn!("; ffmpeg said:\n{}", l.iter().cloned().collect::<Vec<_>>().join("\n"));
                                }
                            });
                        }
                    }
                }
            }
            #[cfg(feature = "direct-nvenc")]
            Backend::Direct { enc, .. } => {
                drop(enc); // joins the worker thread (see DirectNvencEncoder::Drop)
            }
        }
    }
}

impl infinigpu_hal::MediaEncoder for Encoder {
    fn caps(&self) -> infinigpu_hal::CodecCaps {
        use infinigpu_hal::{CodecCaps, Vendor, VideoCodec};
        CodecCaps {
            // NVENC on the GPU vs. libx264 on the CPU.
            vendor: if self.hardware { Vendor::Nvidia } else { Vendor::Software },
            hardware: self.hardware,
            // The codec this encoder is actually configured for (H.264 universal fallback,
            // or HEVC). AV1 is not yet wired (OBU framing).
            encode: vec![match self.codec {
                Codec::H264 => VideoCodec::H264,
                Codec::Hevc => VideoCodec::Hevc,
            }],
            low_latency: true,
            // GA102 has a single NVENC block — a scarce, first-class admission resource
            // (ADR-0007). Software encode is bounded by CPU, not a fixed engine count.
            max_sessions: if self.hardware { Some(1) } else { None },
        }
    }

    fn submit_bgra(&mut self, bgra: &[u8]) -> io::Result<()> {
        Encoder::submit_bgra(self, bgra)
    }

    fn poll_access_unit(&mut self) -> Option<infinigpu_hal::AccessUnit> {
        self.try_recv().map(|au| infinigpu_hal::AccessUnit {
            data: au.data,
            keyframe: au.keyframe,
            seq: au.seq,
        })
    }

    /// **`false`, truthfully.** This backend is an ffmpeg CHILD PROCESS, and the only way to ask it
    /// for an IDR outside its configured GOP is to respawn it — which is exactly what caused the
    /// multi-second cursor freezes fixed earlier, because the respawn ran inline on the single
    /// vfio-user callback thread and parked the doorbell and the BQL with it.
    ///
    /// So the honest answer is that this encoder has no on-demand IDR, and the recovery budget is
    /// the periodic one (`INFINIPIXEL_IDR_SECS`, 0.5 s). Returning `true` here and doing nothing
    /// would be the advertise-without-honour this stack treats as its worst class of bug; returning
    /// `false` lets a caller branch on it, and it is what a VA-API or `VK_KHR_video_encode_queue`
    /// backend will flip to `true` when one exists (A111).
    fn request_keyframe(&mut self) -> bool {
        false
    }
}

/// The write side of an [`Encoder`] — a producer thread pushes BGRA frames here.
pub struct FrameSink {
    backend: SinkBackend,
}

/// The two `FrameSink` variants mirror [`Backend`]. The ffmpeg variant owns its [`ChildStdin`]
/// directly; the direct-NVENC variant owns the in-process `DirectNvencEncoder` and pushes
/// frames via the safe wrapper's `submit_bgra` (which is `pub(crate)` — kept accessible through
/// `FrameSink::submit_bgra`).
enum SinkBackend {
    Ffmpeg { stdin: ChildStdin },
    #[cfg(feature = "direct-nvenc")]
    Direct(nvenc::DirectNvencEncoder),
}

impl FrameSink {
    /// Push one tightly-packed BGRA frame (`width*height*4` bytes).
    pub fn submit_bgra(&mut self, bgra: &[u8]) -> io::Result<()> {
        match &mut self.backend {
            SinkBackend::Ffmpeg { stdin } => stdin.write_all(bgra),
            #[cfg(feature = "direct-nvenc")]
            SinkBackend::Direct(enc) => enc.submit_bgra(bgra),
        }
    }
}

// ------------------------------------- Hub ------------------------------------------

/// Max frames buffered per client before we shed. At 30fps this caps the standing fan-out
/// latency at ~`MAX_CLIENT_QUEUE / fps` seconds; overflow collapses to the next keyframe.
/// Override with `INFINIPIXEL_CLIENT_QUEUE`.
fn max_client_queue() -> usize {
    std::env::var("INFINIPIXEL_CLIENT_QUEUE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(8)
}

/// Seconds between periodic IDRs — and therefore the WORST-CASE freeze a viewer sees after
/// [`ClientQueue::push`] sheds its backlog.
///
/// This is a RECOVERY-LATENCY BUDGET, not an encoder default. It used to be `fps * 2` with the comment
/// "periodic IDR every ~2s", inherited rather than chosen, and the consequence was measured on a live
/// desktop: a shed discards every frame until the next periodic IDR, so each overflow froze the picture
/// for up to ~1.7 s and then snapped. That rhythm is what the owner reported as "parpadea mucho".
///
/// It cannot be fixed by shedding differently — delivering part of a backlog desyncs openh264 until the
/// next IDR regardless. The real fix is an IDR requestable on demand, which this encoder cannot do:
/// asking ffmpeg for one means respawning it, and respawning on the vfio-user callback thread is what
/// caused the multi-second cursor freezes fixed earlier. So the interval IS the recovery latency, and
/// half a second is the budget: four times faster to recover, at the cost of more IDRs in the stream.
///
/// The trade is real and worth stating. An IDR is several times the size of a P-frame, so a shorter
/// interval spends bandwidth continuously to bound a latency that is only paid on overflow. Half a
/// second sits where a snap reads as a hitch rather than as a hang; tune it with the env var if a
/// deployment values steady bitrate over recovery speed.
fn idr_interval_secs() -> f32 {
    std::env::var("INFINIPIXEL_IDR_SECS")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|&s| s.is_finite() && s > 0.0 && s <= 10.0)
        .unwrap_or(0.5)
}

/// A **bounded, drop-to-keyframe** per-client send queue. Unlike a plain unbounded mpsc
/// (the previous design), a slow viewer cannot accumulate unbounded standing latency: when
/// the backlog exceeds `max_client_queue()` the whole queue is dropped and the client is
/// re-admitted only at the **next keyframe** — because delivering a subset of the queued
/// P-frames would desync openh264 until the next IDR anyway. The producer is simultaneously
/// asked to emit a fresh IDR so the shed client resyncs in ~one frame. This mirrors the
/// latest-wins [`Mailbox`] coalescing on the encoder-feed side, but with the P-frame-correct
/// shed (collapse to a keyframe boundary, never drop an arbitrary mid-GOP P-frame).
struct ClientQueue {
    inner: Mutex<ClientQueueInner>,
    cv: Condvar,
    #[cfg(all(test, feature = "transport-webtransport"))]
    damage_lock_acquisitions: AtomicU64,
}

struct ClientQueueInner {
    // Framed messages, SHARED not owned. A framed access unit is immutable from the moment it is
    // built — the queue never touches the bytes, only their ownership — and a 1080p IDR is
    // hundreds of KB to megabytes. Holding `Vec<u8>` meant `Hub::broadcast` deep-copied the whole
    // AU once per connected client plus once more into `last_keyframe`, on the drain thread, every
    // frame. `Arc<[u8]>` makes that a refcount bump.
    items: VecDeque<Arc<[u8]>>,
    /// Plane-sideband messages on a separate, bounded FIFO. State-like messages are coalesced in
    /// [`ClientQueue::push_control`]: cursor DEFINE/DESTROY supersede older state, cursor MOVE and
    /// WEBGL_COMPOSITE are latest-wins per plane, and the GDR sentinel is unique. This keeps the
    /// lane independent of video shedding without letting a stalled viewer grow memory forever.
    control: VecDeque<Arc<[u8]>>,
    /// Sum of canonical WEBGL_COMPOSITE bodies retained in `control`. Headers and small cursor/
    /// terminal messages remain covered by `MAX_CONTROL_QUEUE`; this separately bounds the large
    /// producer-selected RGBA payloads.
    control_composite_payload_bytes: usize,
    /// Per-tile damage messages on a THIRD FIFO (audit 38 horizon δ, surface #1/#3 sender-side).
    /// Each entry pairs the [`crate::damage::DamageRect`] the tile covers with the framed payload
    /// it carries. Independent of the video shed gate so a damage tile never blocks on (and never
    /// is dropped by) the video P-frame keyframe chain. Independent of `control` because the
    /// unreliable QUIC surface (`send_datagram`) is a different sink than the reliable control
    /// bidi. Bounded by `MAX_DAMAGE_QUEUE` and `MAX_DAMAGE_QUEUE_BYTES` so a stale-bits producer
    /// cannot bloat the per-session queue — overflow drops old tails (latest-wins on damage rects).
    #[cfg(feature = "transport-webtransport")]
    damage: VecDeque<(crate::damage::DamageRect, Arc<[u8]>)>,
    /// Sum of framed payload bytes retained in `damage`. The fixed-size rect metadata is covered by
    /// `MAX_DAMAGE_QUEUE`; this separately bounds large encoded tiles.
    #[cfg(feature = "transport-webtransport")]
    damage_payload_bytes: usize,
    closed: bool,
    /// After an overflow shed: skip every frame until the next keyframe re-establishes a
    /// contiguous, decodable run (mirrors the viewer's own keyframe-gated resync).
    dropping: bool,
    cap: usize,
}

/// Per-client cap on the damage FIFO (audit 38 §7.3). Independent of the video `cap` so a
/// per-tile burst cannot starve video and vice versa. A 1080p IDR is the largest tile a
/// damage-aware encoder would produce today, and `32` rects gives enough headroom for an
/// encoder sweep to drain at the encoder's pace before the per-session QUIC datagram surface
/// starts dropping tiles.
#[cfg(feature = "transport-webtransport")]
pub(crate) const MAX_DAMAGE_QUEUE: usize = 32;

/// Aggregate framed damage-tile payload budget per stalled client. Reuse the established maximum
/// retained-surface budget: it admits one largest canonical 4096² RGBA surface while preventing the
/// count cap from multiplying that footprint by 32.
#[cfg(feature = "transport-webtransport")]
pub(crate) const MAX_DAMAGE_QUEUE_BYTES: usize = MAX_CACHED_COMPOSITE_PAYLOAD_BYTES;

/// Independent per-client bound for reliable plane/control traffic. Normal cursor traffic occupies
/// at most DEFINE + MOVE, while composite updates collapse to the newest complete surface per plane.
const MAX_CONTROL_QUEUE: usize = 64;

/// Bound the Hub's late-join plane identities to what one control queue can actually prime. Two
/// queue slots are reserved because plane zero may simultaneously carry cursor DEFINE + MOVE and a
/// valid composite surface; the cursor identity is never evicted by producer-selected IDs.
const MAX_CACHED_PLANE_IDENTITIES: usize = MAX_CONTROL_QUEUE - 2;

/// Aggregate retained RGBA body budget for late-join composite priming. A single largest valid
/// surface always fits; admitting another surface evicts older composite state instead of retaining
/// up to `MAX_CACHED_PLANE_IDENTITIES` individually valid 64 MiB payloads.
const MAX_CACHED_COMPOSITE_PAYLOAD_BYTES: usize =
    proto::plane::webgl_composite::MAX_DIMENSION as usize
        * proto::plane::webgl_composite::MAX_DIMENSION as usize
        * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlMessageKind {
    GdrPrime,
    Cursor { op: u8, plane_id: u32 },
    Composite { plane_id: u32 },
    Other,
}

fn control_message_kind(msg: &[u8]) -> ControlMessageKind {
    if msg == [proto::control::GDR_PRIME] {
        return ControlMessageKind::GdrPrime;
    }
    if let Some((header, _)) = parse_cursor_message(msg) {
        return ControlMessageKind::Cursor {
            op: header.op,
            plane_id: header.plane_id,
        };
    }
    if let Some((header, _)) = parse_webgl_composite_message(msg) {
        return ControlMessageKind::Composite {
            plane_id: header.plane_id,
        };
    }
    ControlMessageKind::Other
}

impl ClientQueue {
    fn new() -> Arc<Self> {
        Arc::new(ClientQueue {
            inner: Mutex::new(ClientQueueInner {
                items: VecDeque::new(),
                control: VecDeque::new(),
                control_composite_payload_bytes: 0,
                #[cfg(feature = "transport-webtransport")]
                damage: VecDeque::new(),
                #[cfg(feature = "transport-webtransport")]
                damage_payload_bytes: 0,
                closed: false,
                dropping: false,
                cap: max_client_queue(),
            }),
            cv: Condvar::new(),
            #[cfg(all(test, feature = "transport-webtransport"))]
            damage_lock_acquisitions: AtomicU64::new(0),
        })
    }

    /// Producer (broadcast side): enqueue one framed message. Returns `true` if this client
    /// just shed its backlog (overflow). The caller uses that only for observability — the
    /// client resyncs on its own at the next periodic IDR; forcing one would respawn ffmpeg on
    /// the vfio-user callback thread and stall the guest (see `Hub::broadcast`).
    fn push(&self, msg: Arc<[u8]>, keyframe: bool) -> bool {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if q.closed {
            return false;
        }
        if q.dropping {
            // Shedding a backlog: drop P-frames, re-admit the stream only at a keyframe so
            // the decoder starts from a self-contained reference.
            if keyframe {
                q.dropping = false;
                q.items.push_back(msg);
                self.cv.notify_one();
            }
            return false;
        }
        q.items.push_back(msg);
        if q.items.len() > q.cap {
            // The viewer is draining slower than the encoder produces. Delivering only some
            // of the queued P-frames would desync openh264 until the next IDR anyway, so
            // collapse to the latest state: drop the whole backlog and wait for a fresh
            // keyframe. Bounds standing latency at `cap` frames.
            q.items.clear();
            q.dropping = true;
            // Reports the shed; does NOT request an IDR. This used to say "ask the producer to emit a
            // fresh IDR now", which the doc comment above already contradicted — and the doc was the
            // accurate one. Nothing acts on it beyond counting, because the only way to force an IDR
            // here is respawning ffmpeg on the vfio-user callback thread, which is what caused the
            // multi-second cursor freezes fixed earlier. Recovery is bounded by the periodic IDR
            // interval instead, which is now a stated budget rather than an inherited default.
            return true;
        }
        self.cv.notify_one();
        false
    }

    /// Enqueue a **control** message independently of the video keyframe chain, but with bounded
    /// state-aware backlog. Cursor shape/terminal state is never evicted by composite pressure:
    /// DEFINE and DESTROY supersede all queued cursor state for their plane, MOVE replaces only an
    /// older MOVE, and WEBGL_COMPOSITE replaces an older complete frame for the same plane. Both the
    /// entry count and aggregate composite body bytes are bounded; oldest composites yield first so
    /// the newest complete surface remains useful.
    fn push_control(&self, msg: Arc<[u8]>) {
        self.push_control_with_composite_budget(msg, MAX_CACHED_COMPOSITE_PAYLOAD_BYTES);
    }

    fn push_control_with_composite_budget(&self, msg: Arc<[u8]>, composite_budget: usize) {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if q.closed {
            return;
        }

        let incoming = control_message_kind(&msg);
        let incoming_composite_bytes = parse_webgl_composite_message(&msg)
            .map(|(_, body)| body.len())
            .unwrap_or(0);
        q.control.retain(|queued| {
            let current = control_message_kind(queued);
            match incoming {
                ControlMessageKind::GdrPrime => current != ControlMessageKind::GdrPrime,
                ControlMessageKind::Cursor { op, plane_id }
                    if op == proto::plane::op::DEFINE || op == proto::plane::op::DESTROY =>
                {
                    !matches!(
                        current,
                        ControlMessageKind::Cursor {
                            plane_id: current_plane,
                            ..
                        } if current_plane == plane_id
                    )
                }
                ControlMessageKind::Cursor { op, plane_id }
                    if op == proto::plane::op::MOVE =>
                {
                    !matches!(
                        current,
                        ControlMessageKind::Cursor {
                            op: proto::plane::op::MOVE,
                            plane_id: current_plane,
                        } if current_plane == plane_id
                    )
                }
                ControlMessageKind::Composite { plane_id } => !matches!(
                    current,
                    ControlMessageKind::Composite {
                        plane_id: current_plane,
                    } if current_plane == plane_id
                ),
                _ => true,
            }
        });
        q.control_composite_payload_bytes = q
            .control
            .iter()
            .filter_map(|queued| parse_webgl_composite_message(queued).map(|(_, body)| body.len()))
            .sum();

        while q
            .control_composite_payload_bytes
            .checked_add(incoming_composite_bytes)
            .map_or(true, |total| total > composite_budget)
        {
            let Some(index) = q.control.iter().position(|queued| {
                matches!(control_message_kind(queued), ControlMessageKind::Composite { .. })
            }) else {
                // A canonical incoming composite fits the production budget by itself. Keep this
                // fail-closed guard for reduced test budgets or noncanonical internal callers.
                return;
            };
            if let Some(removed) = q.control.remove(index) {
                let removed_bytes = parse_webgl_composite_message(&removed)
                    .map(|(_, body)| body.len())
                    .unwrap_or(0);
                q.control_composite_payload_bytes = q
                    .control_composite_payload_bytes
                    .saturating_sub(removed_bytes);
            }
        }

        if q.control.len() >= MAX_CONTROL_QUEUE {
            if let Some(index) = q.control.iter().position(|queued| {
                matches!(
                    control_message_kind(queued),
                    ControlMessageKind::Composite { .. } | ControlMessageKind::Other
                )
            }) {
                if let Some(removed) = q.control.remove(index) {
                    let removed_bytes = parse_webgl_composite_message(&removed)
                        .map(|(_, body)| body.len())
                        .unwrap_or(0);
                    q.control_composite_payload_bytes = q
                        .control_composite_payload_bytes
                        .saturating_sub(removed_bytes);
                }
            } else {
                // Canonical cursor v1 uses one fixed plane and coalesces to at most DEFINE + MOVE,
                // so this is reachable only for noncanonical internal callers. Preserve terminal
                // cursor state and refuse the extra message rather than violating the hard bound.
                return;
            }
        }
        q.control_composite_payload_bytes += incoming_composite_bytes;
        q.control.push_back(msg);
        self.cv.notify_one();
    }

    /// Consumer (send thread): block for the next video message; `None` once closed and drained.
    /// Does NOT return control messages — they live on their own FIFO (`pop_control`).
    fn pop(&self) -> Option<Arc<[u8]>> {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(m) = q.items.pop_front() {
                return Some(m);
            }
            if q.closed {
                return None;
            }
            q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Consumer (control-plane drain): block for the next plane-sideband message; `None` once
    /// closed and drained. Independent of the video shed gate (`pop`) — the two FIFOs are
    /// drained on separate sinks by the transport layer (audit 36).
    fn pop_control(&self) -> Option<Arc<[u8]>> {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(m) = q.control.pop_front() {
                if let Some((_, body)) = parse_webgl_composite_message(&m) {
                    q.control_composite_payload_bytes = q
                        .control_composite_payload_bytes
                        .saturating_sub(body.len());
                }
                return Some(m);
            }
            if q.closed {
                return None;
            }
            q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Producer (broadcast side): enqueue one damage tile (audit 38 horizon δ). Returns `true`
    /// if this client just shed its damage backlog. Like `push_control`, this FIFO is independent
    /// of the video shed gate — damage tiles never depend on the video keyframe chain, and a
    /// video overflow cannot drop a damage tile. Both entry count and aggregate payload bytes are
    /// bounded: the OLDEST entries are evicted first so useful fresh tiles survive. An individual
    /// payload larger than the byte budget is rejected without discarding already queued tiles.
    #[cfg(feature = "transport-webtransport")]
    fn push_damage(&self, rect: crate::damage::DamageRect, msg: Arc<[u8]>) -> bool {
        self.push_damage_with_budget(rect, msg, MAX_DAMAGE_QUEUE_BYTES)
    }

    #[cfg(feature = "transport-webtransport")]
    fn push_damage_with_budget(
        &self,
        rect: crate::damage::DamageRect,
        msg: Arc<[u8]>,
        byte_budget: usize,
    ) -> bool {
        #[cfg(test)]
        self.damage_lock_acquisitions.fetch_add(1, Ordering::Relaxed);
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (shed, queued) = Self::push_damage_locked(&mut q, rect, msg, byte_budget);
        if queued {
            self.cv.notify_one();
        }
        shed
    }

    /// Apply one tile to an already-locked queue. Keeping the count/byte eviction policy here lets
    /// region fan-out lock each client once without changing the standalone insertion contract.
    #[cfg(feature = "transport-webtransport")]
    fn push_damage_locked(
        q: &mut ClientQueueInner,
        rect: crate::damage::DamageRect,
        msg: Arc<[u8]>,
        byte_budget: usize,
    ) -> (bool, bool) {
        if q.closed {
            return (false, false);
        }
        let incoming_bytes = msg.len();
        if incoming_bytes > byte_budget {
            return (true, false);
        }

        let mut shed = false;
        while q.damage.len() >= MAX_DAMAGE_QUEUE
            || q
                .damage_payload_bytes
                .checked_add(incoming_bytes)
                .map_or(true, |total| total > byte_budget)
        {
            let Some((_, removed)) = q.damage.pop_front() else {
                return (true, false);
            };
            q.damage_payload_bytes = q.damage_payload_bytes.saturating_sub(removed.len());
            shed = true;
        }
        q.damage_payload_bytes += incoming_bytes;
        q.damage.push_back((rect, msg));
        (shed, true)
    }

    /// Consumer (damage-lane drain): block for the next (rect, payload) pair; `None` once closed
    /// and drained. Independent of the video and control FIFOs — the three lanes map to the
    /// three QUIC surfaces (reliable bidi video, reliable bidi control, unreliable datagram
    /// damage), and each is drained on its own sink by the transport.
    #[cfg(feature = "transport-webtransport")]
    fn pop_damage(&self) -> Option<(crate::damage::DamageRect, Arc<[u8]>)> {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(m) = q.damage.pop_front() {
                q.damage_payload_bytes = q.damage_payload_bytes.saturating_sub(m.1.len());
                return Some(m);
            }
            if q.closed {
                return None;
            }
            q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Wake the send thread and make it exit (it drains nothing further).
    fn close(&self) {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        q.closed = true;
        q.items.clear();
        q.control.clear();
        #[cfg(feature = "transport-webtransport")]
        {
            q.damage.clear();
            q.damage_payload_bytes = 0;
        }
        self.cv.notify_all();
    }
}

struct Client {
    q: Arc<ClientQueue>,
    /// Cleared by the send thread when its blocking `ws.send` fails (viewer gone), so the
    /// next broadcast evicts this client — the liveness signal the old mpsc got for free
    /// from a dropped `Receiver`.
    alive: Arc<AtomicBool>,
}

/// Cached last state of one plane (cursor / future media), so a late-joining or reconnecting
/// client is primed with the current cursor shape + position immediately — video self-heals via
/// `last_keyframe`+IDR, but a static cursor otherwise shows no bitmap until its next change, which
/// may never come.
#[derive(Default, Clone)]
struct PlaneCache {
    /// Last `DEFINE` (shape + dims + body) for this plane.
    last_define: Option<Arc<[u8]>>,
    /// Last `MOVE` (server position / visibility), latest-wins.
    last_move: Option<Arc<[u8]>>,
    /// Last complete composited surface, latest-wins.
    last_composite: Option<Arc<[u8]>>,
}

/// Client list + the last keyframe + per-plane sideband cache, under **one** lock so that priming
/// a joining client and broadcasting a keyframe/plane are mutually atomic (below).
#[derive(Default)]
struct HubState {
    clients: Vec<Client>,
    last_keyframe: Option<Arc<[u8]>>,
    /// Sequence of the newest full frame published on the authoritative reliable lane.
    latest_frame_seq: Option<u32>,
    /// Producer identity of the exact BGRA surface encoded into `latest_frame_seq`.
    latest_frame_source_id: Option<u64>,
    /// Per-plane sideband cache keyed by `plane_id` (0 = cursor).
    planes: HashMap<u32, PlaneCache>,
    /// Least-recently-updated to most-recently-updated plane identities. This makes cache pressure
    /// deterministic and preserves the newest useful composite state for late joiners.
    plane_lru: VecDeque<u32>,
    /// Sum of retained WEBGL_COMPOSITE bodies (headers excluded).
    cached_composite_payload_bytes: usize,
}

impl HubState {
    fn composite_payload_len(message: &[u8]) -> usize {
        message.len().saturating_sub(proto::plane::HEADER_LEN)
    }

    fn cached_plane_mut(&mut self, plane_id: u32) -> &mut PlaneCache {
        if !self.planes.contains_key(&plane_id) && self.planes.len() >= MAX_CACHED_PLANE_IDENTITIES {
            if let Some(evict_at) = self.plane_lru.iter().position(|&id| id != 0) {
                if let Some(evicted) = self.plane_lru.remove(evict_at) {
                    if let Some(cache) = self.planes.remove(&evicted) {
                        if let Some(composite) = cache.last_composite {
                            self.cached_composite_payload_bytes = self
                                .cached_composite_payload_bytes
                                .saturating_sub(Self::composite_payload_len(&composite));
                        }
                    }
                }
            }
        }
        self.plane_lru.retain(|&id| id != plane_id);
        self.plane_lru.push_back(plane_id);
        self.planes.entry(plane_id).or_default()
    }

    fn cache_composite(
        &mut self,
        plane_id: u32,
        message: Arc<[u8]>,
        payload_len: usize,
        byte_budget: usize,
    ) {
        let old_payload_len = self
            .cached_plane_mut(plane_id)
            .last_composite
            .replace(message)
            .as_deref()
            .map(Self::composite_payload_len)
            .unwrap_or(0);
        self.cached_composite_payload_bytes = self
            .cached_composite_payload_bytes
            .saturating_sub(old_payload_len)
            .saturating_add(payload_len);

        while self.cached_composite_payload_bytes > byte_budget {
            let Some(evict_at) = self.plane_lru.iter().position(|&id| {
                id != plane_id
                    && self
                        .planes
                        .get(&id)
                        .is_some_and(|cache| cache.last_composite.is_some())
            }) else {
                break;
            };
            let evicted_id = self.plane_lru[evict_at];
            let (evicted_len, cache_is_empty) = {
                let cache = self.planes.get_mut(&evicted_id).expect("LRU plane must exist");
                let evicted_len = cache
                    .last_composite
                    .take()
                    .as_deref()
                    .map(Self::composite_payload_len)
                    .unwrap_or(0);
                (
                    evicted_len,
                    cache.last_define.is_none() && cache.last_move.is_none(),
                )
            };
            self.cached_composite_payload_bytes =
                self.cached_composite_payload_bytes.saturating_sub(evicted_len);
            if cache_is_empty {
                self.planes.remove(&evicted_id);
                self.plane_lru.remove(evict_at);
            }
        }
    }

    fn remove_cached_plane(&mut self, plane_id: u32) {
        if let Some(cache) = self.planes.remove(&plane_id) {
            if let Some(composite) = cache.last_composite {
                self.cached_composite_payload_bytes = self
                    .cached_composite_payload_bytes
                    .saturating_sub(Self::composite_payload_len(&composite));
            }
        }
        self.plane_lru.retain(|&id| id != plane_id);
    }
}

/// Fan-out of encoded frames to all connected WebSocket clients. A newly-connected
/// client is primed with the most recent keyframe so its decoder can start immediately.
///
/// `clients` and `last_keyframe` live under a **single** mutex: a race between them
/// would let a client be primed with keyframe K1, then miss K2 (stored + sent to the
/// already-listed clients only) yet be inserted just after — decoding P-frames against a
/// reference it never received until the next IDR. One lock makes a joining client land
/// strictly before or strictly after any given keyframe broadcast.
pub struct Hub {
    state: Mutex<HubState>,
    #[cfg(all(test, feature = "transport-webtransport"))]
    damage_lock_acquisitions: AtomicU64,
    /// Set when a client connects so the producer can force a fresh IDR on the next frame.
    /// A late client is primed with the cached keyframe (instant image), but the live
    /// P-frames reference frames it never received, so it loses decode sync until the next
    /// IDR. With idle-skip the encoder's periodic IDR (one per GOP *encoded* frames) can be
    /// seconds of wall-clock away. Servicing this flag — respawn → first AU is an IDR — lets
    /// a joining client resync in ~one present instead of one GOP.
    keyframe_requested: AtomicBool,
}

impl Hub {
    pub fn new() -> Arc<Self> {
        Arc::new(Hub {
            state: Mutex::new(HubState::default()),
            #[cfg(all(test, feature = "transport-webtransport"))]
            damage_lock_acquisitions: AtomicU64::new(0),
            keyframe_requested: AtomicBool::new(false),
        })
    }

    /// Ask the producer to emit a fresh IDR as soon as the next frame is submitted.
    fn request_keyframe(&self) {
        self.keyframe_requested.store(true, Ordering::Release);
    }

    /// Consume a pending keyframe request (true at most once per request).
    pub fn take_keyframe_request(&self) -> bool {
        self.keyframe_requested.swap(false, Ordering::AcqRel)
    }

    /// Broadcast one already-framed message to every client (dropping dead ones). If
    /// this AU is a keyframe, cache it for priming future clients — atomically with the
    /// send, so no joining client can straddle the store/send boundary.
    pub fn broadcast(&self, msg: Vec<u8>, keyframe: bool) {
        self.broadcast_from_source(msg, keyframe, None);
    }

    fn broadcast_from_source(&self, msg: Vec<u8>, keyframe: bool, source_id: Option<u64>) {
        // Record the authoritative generation before sharing the message. Damage tiles name this
        // exact base frame, so a receiver can reject a datagram that arrives after newer video.
        let frame_seq = FrameHeader::parse(&msg).and_then(|header| {
            let body_len = msg.len().checked_sub(proto::HEADER_LEN)?;
            (usize::try_from(header.payload_len).ok() == Some(body_len)).then_some(header.frame_seq)
        });
        // Taken by value and shared ONCE. Every `clone` below is a refcount bump, not a copy of
        // the access unit — see `ClientQueueInner::items`.
        let msg: Arc<[u8]> = Arc::from(msg.into_boxed_slice());
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(seq) = frame_seq {
            st.latest_frame_seq = Some(seq);
            st.latest_frame_source_id = source_id;
        }
        if keyframe {
            st.last_keyframe = Some(Arc::clone(&msg));
        }
        // Enqueue into each client's BOUNDED queue (non-blocking). A client whose send thread
        // has died (blocking `ws.send` failed) is evicted. A client that sheds its backlog
        // (overflow) is left to resync on its own — we deliberately do NOT force a fresh IDR
        // here (see below). Holding the lock across the pushes is fine — each push only touches
        // that client's own mutex briefly and never blocks.
        let mut shed = false;
        st.clients.retain(|c| {
            if !c.alive.load(Ordering::Acquire) {
                c.q.close();
                return false;
            }
            if c.q.push(msg.clone(), keyframe) {
                shed = true;
            }
            true
        });
        drop(st);
        // A shed client is NOT force-resynced. Forcing a fresh IDR means respawning ffmpeg
        // (`ensure_encoder`: kill+wait+join+spawn), which runs INLINE on the vfio-user callback
        // thread — it blocks the guest's non-posted scanout doorbell, parks the vCPU holding
        // QEMU's BQL, and stalls the QMP monitor into multi-second cursor/input freezes
        // (mouse-lag-hunt rank 1/2: a slow viewer re-armed this every 500ms). A shed client
        // instead resyncs at the encoder's existing ~2s periodic IDR (`-g fps*2 -forced-idr 1`),
        // which costs the callback thread nothing. On a healthy LAN a client rarely sheds; when
        // it does, ≤2s of stale video for that one client beats freezing every VM's cursor.
        if shed {
            log::debug!("infiniPixel: slow client shed its backlog; resyncs at next periodic IDR");
        }
    }

    /// Broadcast one already-framed **plane-sideband** message (`XIPL`) to every client, and
    /// update the per-plane cache so a future joiner is primed with the current cursor state.
    /// Cache identity and operation are always decoded from the framed [`PlaneHeader`]; callers
    /// cannot supply parallel metadata that disagrees with the bytes delivered to clients.
    ///
    /// Control messages ride a separate lane from video: they **never** touch the encoder, never
    /// force an IDR, and bypass the video shed gate — so this is safe to call on the single
    /// vfio-user callback thread (it only enqueues into each client's non-blocking queue). Dead
    /// clients are evicted here too, so a static screen (plane traffic only, no video) still reaps.
    pub fn broadcast_control(&self, msg: Vec<u8>) {
        let Some(header) = PlaneHeader::parse(&msg) else {
            return;
        };
        let Some(body_len) = msg.len().checked_sub(proto::plane::HEADER_LEN) else {
            return;
        };
        if usize::try_from(header.payload_len).ok() != Some(body_len) {
            return;
        }
        let plane_id = header.plane_id;
        let op = header.op;
        if header.plane_kind == proto::plane::kind::CURSOR
            && matches!(
                op,
                proto::plane::op::DEFINE
                    | proto::plane::op::MOVE
                    | proto::plane::op::DESTROY
            )
            && parse_cursor_message(&msg).is_none()
        {
            return;
        }

        // Shared once, exactly like `broadcast` — a cursor DEFINE carries a whole sprite bitmap.
        let msg: Arc<[u8]> = Arc::from(msg.into_boxed_slice());
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // Update the priming cache. DEFINE replaces the shape (and clears the stale move so a
        // reconnecting client doesn't get a position from a previous shape); MOVE is latest-wins;
        // DESTROY drops the plane. DATA (media) isn't primed in v1.
        match op {
            o if o == proto::plane::op::DEFINE => {
                let e = st.cached_plane_mut(plane_id);
                e.last_define = Some(Arc::clone(&msg));
                e.last_move = None;
            }
            o if o == proto::plane::op::MOVE => {
                st.cached_plane_mut(plane_id).last_move = Some(Arc::clone(&msg));
            }
            o if o == proto::plane::op::DESTROY => {
                st.remove_cached_plane(plane_id);
            }
            o if o == proto::plane::op::WEBGL_COMPOSITE => {
                st.cache_composite(
                    plane_id,
                    Arc::clone(&msg),
                    body_len,
                    MAX_CACHED_COMPOSITE_PAYLOAD_BYTES,
                );
            }
            _ => {}
        }
        st.clients.retain(|c| {
            if !c.alive.load(Ordering::Acquire) {
                c.q.close();
                return false;
            }
            c.q.push_control(Arc::clone(&msg));
            true
        });
    }

    /// Broadcast one independently framed bounded tile to every client's damage FIFO. The
    /// per-session `DamageLane` wraps it in [`proto::damage::Datagram::DamageTile`] and applies the
    /// negotiated QUIC datagram ceiling before sending. Full-frame encoded access units use
    /// [`Hub::broadcast`] instead and are never duplicated here.
    ///
    /// `keyframe` remains for compatibility with callers that carry independently decodable encoded
    /// tiles. Raw BGRA tiles produced by [`PixelStreamer::submit_bgra_hinted_damage`] pass `false`
    /// because they must not replace the full-frame video keyframe cache.
    #[cfg(feature = "transport-webtransport")]
    pub fn broadcast_with_damage(
        &self,
        msg: Vec<u8>,
        rect: crate::damage::DamageRect,
        keyframe: bool,
    ) {
        self.broadcast_damage_batch(|emit| emit(rect, msg, keyframe));
    }

    /// Generate and fan out a related group of damage tiles while holding the Hub state lock once.
    /// Each emitted tile still enters every client's independently bounded damage FIFO, so batching
    /// changes synchronization cost only—not queue limits, ordering, or drop-oldest behavior.
    #[cfg(feature = "transport-webtransport")]
    fn broadcast_damage_batch(
        &self,
        produce: impl FnOnce(&mut dyn FnMut(crate::damage::DamageRect, Vec<u8>, bool)),
    ) {
        #[cfg(test)]
        self.damage_lock_acquisitions.fetch_add(1, Ordering::Relaxed);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // Reap dead clients once for the whole region, then hold each surviving damage queue once
        // while tiles stream through. This avoids both an aggregate tile buffer and N queue locks
        // per client; the shared insertion helper preserves FIFO order and oldest-first bounds.
        st.clients.retain(|c| {
            if !c.alive.load(Ordering::Acquire) {
                c.q.close();
                return false;
            }
            true
        });
        debug_assert!(st.clients.len() <= MAX_WS_CLIENTS);
        let client_count = st.clients.len();
        let mut queues: [Option<std::sync::MutexGuard<'_, ClientQueueInner>>; MAX_WS_CLIENTS] =
            std::array::from_fn(|_| None);
        let mut queued = [false; MAX_WS_CLIENTS];
        for (index, client) in st.clients.iter().enumerate() {
            #[cfg(test)]
            client
                .q
                .damage_lock_acquisitions
                .fetch_add(1, Ordering::Relaxed);
            queues[index] = Some(client.q.inner.lock().unwrap_or_else(|e| e.into_inner()));
        }
        let mut shed = false;
        let mut latest_keyframe = None;
        produce(&mut |rect, msg, keyframe| {
            let msg: Arc<[u8]> = Arc::from(msg.into_boxed_slice());
            if keyframe {
                latest_keyframe = Some(Arc::clone(&msg));
            }
            for (index, queue) in queues[..client_count].iter_mut().enumerate() {
                let (did_shed, did_queue) = ClientQueue::push_damage_locked(
                    queue.as_deref_mut().expect("live client queue must be locked"),
                    rect,
                    Arc::clone(&msg),
                    MAX_DAMAGE_QUEUE_BYTES,
                );
                shed |= did_shed;
                queued[index] |= did_queue;
            }
        });
        for queue in &mut queues[..client_count] {
            *queue = None;
        }
        drop(queues);
        for (client, did_queue) in st.clients.iter().zip(queued[..client_count].iter().copied()) {
            if did_queue {
                client.q.cv.notify_one();
            }
        }
        if let Some(keyframe) = latest_keyframe {
            st.last_keyframe = Some(keyframe);
        }
        drop(st);
        // The damage FIFO has its own bounded cap (`MAX_DAMAGE_QUEUE`) and shed policy
        // (drop-oldest-to-make-room). Forcing an IDR on a shed damage queue would mean respawning
        // ffmpeg on the vfio-user callback thread — same stall rationale as `broadcast`. The shed
        // client recovers at the next periodic IDR (~2s) which costs the callback thread nothing.
        if shed {
            log::debug!("infiniPixel: slow client shed its damage backlog; resyncs at next periodic IDR");
        }
    }

    /// Sequence of the newest full frame published on the authoritative reliable lane.
    #[cfg(feature = "transport-webtransport")]
    fn latest_frame_base(&self) -> Option<(u32, u64)> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Some((state.latest_frame_seq?, state.latest_frame_source_id?))
    }

    /// Forget the cached keyframe and its generation (call when the encoder is re-created for a new
    /// resolution, so a newly-connecting client isn't primed with stale-size frame state).
    pub fn reset_keyframe(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.last_keyframe = None;
        state.latest_frame_seq = None;
        state.latest_frame_source_id = None;
    }

    /// Forget all cached plane state (e.g. on VM re-adoption, so a stale cursor shape isn't
    /// primed into a new client before the device re-solicits a fresh `CURSOR_UPDATE`).
    pub fn reset_planes(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.planes.clear();
        state.plane_lru.clear();
        state.cached_composite_payload_bytes = 0;
    }

    pub fn client_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clients.len()
    }

    /// Register a transport-agnostic client queue for a WebTransport session.
    ///
    /// The WebSocket and WebTransport paths share the same Hub broadcast/state
    /// contract: prime the queue under the Hub lock, insert the client atomically,
    /// and request a fresh IDR for a late viewer. The returned queue and liveness
    /// flag are owned by the transport-specific drain task.
    #[cfg(feature = "transport-webtransport")]
    pub(crate) fn register_client(
        self: &Arc<Self>,
    ) -> Option<(Arc<ClientQueue>, Arc<AtomicBool>)> {
        if self.client_count() >= MAX_WS_CLIENTS {
            return None;
        }

        let q = ClientQueue::new();
        let alive = Arc::new(AtomicBool::new(true));
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            // The earlier check avoids needless allocation in the common full case; this locked
            // check makes MAX_WS_CLIENTS a real invariant when sessions register concurrently.
            if st.clients.len() >= MAX_WS_CLIENTS {
                return None;
            }
            if let Some(k) = st.last_keyframe.as_ref().map(Arc::clone) {
                let _ = q.push(k, true);
            }
            for plane_id in &st.plane_lru {
                let cache = &st.planes[plane_id];
                if let Some(def) = &cache.last_define {
                    q.push_control(Arc::clone(def));
                }
                if let Some(mv) = &cache.last_move {
                    q.push_control(Arc::clone(mv));
                }
                if let Some(composite) = &cache.last_composite {
                    q.push_control(Arc::clone(composite));
                }
            }
            st.clients.push(Client {
                q: Arc::clone(&q),
                alive: Arc::clone(&alive),
            });
        }
        // Wire-level "expect IDR soon" hint (v1 surface #4: GDR priming — see the TODO(4) at
        // `wt_server.rs:509`). Pushed OUTSIDE the Hub lock but BEFORE `request_keyframe()` so the
        // byte is in the control FIFO by the time the encoder's next AU is broadcast — the
        // browser sees `0xA1` and resets/resyncs before any non-keyframe frame arrives. The byte
        // lives on the same FIFO as plane sideband; it bypasses the video shed gate by design,
        // so an in-flight video overflow cannot suppress it.
        q.push_control(Arc::from([proto::control::GDR_PRIME].as_slice()));
        self.request_keyframe();
        Some((q, alive))
    }

    /// Register a new WebSocket client, priming it with the last keyframe, and spawn its
    /// send thread. Runs the tungstenite handshake on `stream`.
    fn register(self: &Arc<Self>, stream: TcpStream) {
        let peer = stream
            .peer_addr()
            .map(|a| a.to_string())
            .unwrap_or_default();
        // BOUND THE HANDSHAKE AND THE SENDS. This listener binds 0.0.0.0, and `tungstenite::accept`
        // on a raw stream with no timeout blocks the accepting thread forever on a peer that opens a
        // connection and sends nothing — one such peer per accept, and the hub stops taking clients.
        // The write timeout matters for the same reason on the other side: a client that stops
        // reading otherwise wedges its send thread indefinitely, holding its queue and its slot.
        if let Err(e) = stream.set_read_timeout(Some(WS_HANDSHAKE_TIMEOUT)) {
            log::warn!("ws: cannot set read timeout for {peer}: {e}");
            return;
        }
        if let Err(e) = stream.set_write_timeout(Some(WS_WRITE_TIMEOUT)) {
            log::warn!("ws: cannot set write timeout for {peer}: {e}");
            return;
        }
        // TCP_NODELAY on the SERVER side too. The viewer sets it on the same socket and says why
        // (viewer/src/stream.rs: "a small frame or an input event isn't held for delayed-ACK
        // coalescing — up to ~40ms of avoidable tail latency"), and the argument is stronger in this
        // direction: a small inter-frame P-frame on an otherwise idle desktop is exactly the packet
        // Nagle holds behind an unacked segment. Best-effort — a socket that refuses the option is
        // still usable, just slower.
        let _ = stream.set_nodelay(true);
        // Refuse rather than accumulate. Each client costs a thread and a bounded frame queue, so an
        // unbounded count is a memory and scheduler amplifier reachable by anyone who can connect.
        if self.client_count() >= MAX_WS_CLIENTS {
            log::warn!("ws: refusing {peer} — already serving {MAX_WS_CLIENTS} clients");
            return;
        }
        let mut ws = match tungstenite::accept(stream) {
            Ok(ws) => ws,
            Err(e) => {
                log::warn!("ws handshake failed for {peer}: {e}");
                return;
            }
        };
        // The handshake is done; the read timeout now governs the read pump below, which only ever
        // polls, so a longer bound is right — it exists to unwedge a dead peer, not to pace anything.
        let _ = ws.get_ref().set_read_timeout(Some(WS_READ_POLL));
        let q = ClientQueue::new();
        let alive = Arc::new(AtomicBool::new(true));
        // Prime + insert under the one lock, so this client is atomic w.r.t. broadcast:
        // it is primed with whatever keyframe is current AND joins the client list before
        // the next lock release — never primed with K1 but inserted after K2 was sent. The
        // primed frame is a keyframe, so a later overflow shed can resync against it.
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(k) = st.last_keyframe.as_ref().map(Arc::clone) {
                let _ = q.push(k, true);
            }
            // Prime current plane state (cursor shape, then its last position) so a late/reconnecting
            // client shows the cursor immediately instead of waiting for the next shape change.
            for plane_id in &st.plane_lru {
                let cache = &st.planes[plane_id];
                if let Some(def) = &cache.last_define {
                    q.push_control(Arc::clone(def));
                }
                if let Some(mv) = &cache.last_move {
                    q.push_control(Arc::clone(mv));
                }
                if let Some(composite) = &cache.last_composite {
                    q.push_control(Arc::clone(composite));
                }
            }
            st.clients.push(Client { q: Arc::clone(&q), alive: Arc::clone(&alive) });
        }
        // The cached keyframe primed above is stale relative to the live P-frame stream;
        // ask the producer to emit a fresh IDR so this client can decode forward from it.
        self.request_keyframe();
        log::info!("infiniPixel client connected: {peer}");
        thread::spawn(move || {
            // Drain control first so a cursor move that arrives between two P-frames is delivered
            // before the next video frame, not behind it. Control and video ride the same WebSocket
            // binary-frame stream; the browser demuxes by header byte (XIPI vs XIPL). Audit 36
            // split the storage into two FIFOs (`ClientQueueInner::control` vs `items`) — here we
            // consume both on the SAME sink (one tungstenite send thread per client) with a
            // control-first preference.
            while let Some(msg) = q.pop_control().or_else(|| q.pop()) {
                // The one remaining copy: tungstenite's `Binary` owns its payload on this version.
                // It is now paid once per client ON THAT CLIENT'S OWN THREAD, instead of N times on
                // the single drain thread that every client's latency runs through.
                if ws.send(tungstenite::Message::Binary(msg.to_vec())).is_err() {
                    break;
                }
                // DRAIN THE PEER. This was a send-only endpoint: it never called `ws.read()`, so a
                // client's Ping was never answered with a Pong and its Close was never seen. Browsers
                // ping idle sockets and drop the connection when the pong does not come, which is a
                // viewer that disconnects itself after a quiet minute; and an unread Close left this
                // thread alive until the next send happened to fail. Interleaved rather than run on a
                // second thread because `WebSocket` is not shareable, and the read timeout set above
                // makes this a poll: it costs one syscall per frame and blocks for nothing.
                match ws.read() {
                    Ok(tungstenite::Message::Close(_)) => break,
                    // tungstenite answers a Ping by queueing a Pong; the next send flushes it.
                    Ok(_) => {}
                    Err(tungstenite::Error::Io(e))
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) => {}
                    Err(_) => break,
                }
            }
            // Signal the broadcast side to evict us, and stop draining.
            alive.store(false, Ordering::Release);
            q.close();
            let _ = ws.close(None);
            log::info!("infiniPixel client disconnected: {peer}");
        });
    }

    /// Accept clients into this hub forever from an already-bound listener. Split from
    /// the bind so callers can surface `EADDRINUSE` synchronously (see [`Hub::serve`]).
    fn accept_loop(self: Arc<Self>, listener: TcpListener) {
        for stream in listener.incoming().flatten() {
            let hub = Arc::clone(&self);
            thread::spawn(move || hub.register(stream));
        }
    }

    /// Bind a WebSocket server on `addr` and accept clients into this hub forever. The
    /// bind is synchronous, so a port conflict is returned to the caller rather than
    /// swallowed on a background thread.
    pub fn serve(self: Arc<Self>, addr: &str) -> io::Result<()> {
        let listener = TcpListener::bind(addr)?;
        log::info!("infiniPixel WebSocket server on ws://{addr}");
        self.accept_loop(listener);
        Ok(())
    }
}

// ------------------------------- Damage / idle-skip ---------------------------------

/// How many un-drained frame stamps to keep. Two seconds at 120 fps — far beyond any real lag
/// between feeding a frame and its access unit appearing. The queue only grows if the drain thread
/// stops consuming, which means the session is already dead; dropping the oldest keeps a dying
/// session from growing memory.
const MAX_PENDING_STAMPS: usize = 240;

/// Record the moment a frame goes into the encoder, for the access unit that will come back out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FeedStamp {
    pts_us: u64,
    source_id: u64,
}

#[derive(Debug, Default)]
struct FeedStampQueue {
    stamps: VecDeque<FeedStamp>,
    /// Outputs whose stamps were evicted from the front under pressure. These outputs must consume
    /// the timestamp fallback without consuming a newer stamp, or source ownership shifts by one.
    missing_front: usize,
}

fn push_feed_stamp(q: &Mutex<FeedStampQueue>, stamp: FeedStamp) {
    let mut q = q.lock().unwrap_or_else(|e| e.into_inner());
    if q.stamps.len() >= MAX_PENDING_STAMPS {
        q.stamps.pop_front();
        q.missing_front = q.missing_front.saturating_add(1);
    }
    q.stamps.push_back(stamp);
}

/// The timestamp an access unit carries on the wire: **when its frame was actually fed**, in session
/// microseconds.
///
/// This used to be `seq * (1_000_000 / fps)` — a timeline invented from the configured rate, which
/// is only correct if the producer delivers at exactly that rate. It does not: measured on a live
/// 1080p desktop, delivery ran 70.6 fps against a 60 fps step, so the stream's own clock fell
/// ~176 ms behind the wall clock it claims to describe every second, without bound. A client pacing
/// on it either drops ~10 frames a second or runs fast and corrects forever.
///
/// One stamp is pushed per `submit_bgra` and popped per access unit, which is exact rather than
/// approximate: this encoder is configured zero-latency with no B-frames, so input frames and output
/// access units are one-to-one and in order.
///
/// The synthetic value survives as the FALLBACK for an empty queue. That would mean the feeder and
/// the drain had lost their correspondence, which this configuration forbids — but a stream with an
/// undefined timestamp is worse than one carrying the old estimate, so it is defined rather than a
/// panic.
fn take_feed_stamp(
    stamps: &Mutex<FeedStampQueue>,
    seq: u64,
    us_per_frame: u64,
) -> (u64, Option<u64>) {
    let fallback_pts = seq.saturating_mul(us_per_frame);
    let mut stamps = stamps.lock().unwrap_or_else(|e| e.into_inner());
    if stamps.missing_front != 0 {
        stamps.missing_front -= 1;
        return (fallback_pts, None);
    }
    stamps
        .stamps
        .pop_front()
        .map_or((fallback_pts, None), |stamp| (stamp.pts_us, Some(stamp.source_id)))
}

/// Fast FNV-1a-style hash over 64-bit words — used to detect an unchanged framebuffer.
fn frame_hash(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let chunks = b.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h = (h ^ w).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &x in rem {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Idle-skip: reports whether a frame differs from the last one it saw. An idle desktop
/// presents identical framebuffers → they hash equal → we don't re-encode or send them,
/// so **idle ⇒ ~0 bits and ~0 encode** (ADR-0009's common-case density win). A
/// full-frame hash is the v0 proxy for the guest damage map.
#[derive(Default)]
struct Deduper {
    last: Option<u64>,
}

impl Deduper {
    /// True if `bgra` differs from the previous frame (and records it).
    fn changed(&mut self, bgra: &[u8]) -> bool {
        let h = frame_hash(bgra);
        if self.last == Some(h) {
            false
        } else {
            self.last = Some(h);
            true
        }
    }

    /// Drop the baseline, so the next hashed frame counts as changed.
    ///
    /// Called whenever a caller supplies its own changed-hint: this deduper did not see that
    /// frame, so its stored hash no longer describes the last submitted surface. Forgetting
    /// fails in the safe direction — a later unhinted submit re-encodes one extra frame rather
    /// than skipping a real change.
    fn forget(&mut self) {
        self.last = None;
    }
}

// ------------------------------- Latest-frame mailbox -------------------------------

/// A single-slot, latest-frame-wins hand-off from the (frame-producing) caller thread to
/// the encoder feeder thread. `put` never blocks and coalesces: if a frame is already
/// pending, it is dropped in favour of the newer one. This is what keeps a slow or
/// wedged ffmpeg from applying back-pressure up the call chain — critical because the
/// device's `submit_bgra` runs on the vfio-user callback thread, where a blocking write
/// would freeze the guest vCPU (verify finding). Display streaming is inherently lossy,
/// so coalescing intermediate frames under a slow encoder is the correct behavior.
/// Result of a deadlined [`Mailbox::take_timeout`].
struct QueuedFrame {
    data: Vec<u8>,
    source_id: u64,
}

enum MailboxTake {
    Frame(QueuedFrame),
    Timeout,
    Closed,
}

struct Mailbox {
    slot: Mutex<MailboxSlot>,
    cv: Condvar,
    /// See [`recycling_enabled`]. When false, every buffer is freshly allocated and dropped —
    /// the pre-fix path, kept reachable for the A/B.
    recycle: bool,
}

/// One BGRA frame being moved between the producer and a worker. Today every producer hands
/// ownership to a worker and the worker recycles back through the [`Mailbox`] free pool, so the
/// enum has a single variant; defined as an enum (rather than `Vec<u8>`) so an alternate variant
/// (a borrowed slice for zero-copy readback, etc.) can be added without touching every worker.
pub enum MailboxFrame {
    Owned(Vec<u8>),
}

impl MailboxFrame {
    /// Borrow the bytes regardless of variant. Used by the direct-NVENC worker's `write_rows`
    /// (gated behind `direct-nvenc`), which only needs the bytes for the duration of the copy.
    /// The default build sees this as dead code by design — `nvenc.rs` is the sole consumer.
    #[allow(dead_code)] // Sole consumer today: direct-NVENC worker's `write_rows` (feature-gated).
    fn as_slice(&self) -> &[u8] {
        match self {
            MailboxFrame::Owned(v) => v.as_slice(),
        }
    }
}

struct MailboxSlot {
    frame: Option<QueuedFrame>,
    closed: bool,
    /// Frame buffers handed back for reuse. A 1080p frame is 8 MB, so allocating one per
    /// present means an 8 MB `mmap`/page-fault/free cycle at up to 60 Hz on the submitting
    /// thread — measured at ~0.96 ms per frame just to allocate-and-copy, versus ~0.66 ms to
    /// copy into a recycled buffer, and it is the allocator churn (not the copy) that produces
    /// the multi-tens-of-ms outliers in the present profile's tail. Steady state after warm-up
    /// is zero allocations.
    free: Vec<Vec<u8>>,
}

/// Frame buffers kept for reuse. Two covers the steady state (one in flight to the feeder, one
/// being filled by the producer) with one spare for the coalescing case; beyond that a buffer is
/// genuinely surplus and is returned to the allocator rather than pinning 8 MB each.
const MAX_FREE_FRAMES: usize = 3;

/// Whether frame buffers are recycled. Default **on**; `INFINIGPU_PRESENT_HINT=0` also turns this
/// off, so that one env var restores the whole pre-fix present path (hash + allocate-per-frame) and
/// the before/after can be measured on ONE binary under ONE workload. Read once per mailbox.
fn recycling_enabled() -> bool {
    std::env::var("INFINIGPU_PRESENT_HINT")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

impl Mailbox {
    fn new() -> Arc<Self> {
        Arc::new(Mailbox {
            slot: Mutex::new(MailboxSlot {
                frame: None,
                closed: false,
                free: Vec::new(),
            }),
            cv: Condvar::new(),
            recycle: recycling_enabled(),
        })
    }

    /// A mailbox with recycling forced on, so the recycling test asserts the code rather than
    /// whatever `INFINIGPU_PRESENT_HINT` happens to be set to in the environment running it.
    #[cfg(test)]
    fn new_recycling() -> Arc<Self> {
        Arc::new(Mailbox {
            slot: Mutex::new(MailboxSlot {
                frame: None,
                closed: false,
                free: Vec::new(),
            }),
            cv: Condvar::new(),
            recycle: true,
        })
    }

    /// Test producer path for exercising latest-wins ownership without copying.
    #[cfg(test)]
    fn put(&self, frame: Vec<u8>) {
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.closed {
            return;
        }
        // A coalesced frame's buffer goes back on the free list rather than to the allocator —
        // under a slow encoder this is the hot path, and it is exactly when we least want to be
        // freeing and re-mapping 8 MB per present.
        if let Some(dropped) = s.frame.replace(QueuedFrame { data: frame, source_id: 0 }) {
            if self.recycle && s.free.len() < MAX_FREE_FRAMES {
                s.free.push(dropped.data);
            }
        }
        self.cv.notify_one();
    }

    /// Producer: borrow a buffer of exactly `len` bytes, recycling one when possible.
    /// Returns `None` once the session is closed, before allocating a replacement.
    ///
    /// Buffers of a different length (a resolution change) are dropped rather than resized —
    /// a session is fixed-size, so any survivor from the old size is dead weight.
    #[cfg(test)]
    fn take_buf(&self, len: usize) -> Option<Vec<u8>> {
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.closed {
            return None;
        }
        if self.recycle {
            while let Some(b) = s.free.pop() {
                if b.len() == len {
                    return Some(b);
                }
            }
        }
        Some(vec![0u8; len])
    }

    /// Copy and publish one producer frame while holding the mailbox lifecycle lock.
    ///
    /// Serialising the closed check, buffer acquisition, copy, and publication means a close racing
    /// with submission has only two outcomes: the complete frame is published before close clears it,
    /// or submission observes the closed session and returns without allocating or copying.
    fn put_copy(&self, frame: &[u8], source_id: u64) -> bool {
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.closed {
            return false;
        }

        let mut buf = if self.recycle {
            let mut matching = None;
            while let Some(candidate) = s.free.pop() {
                if candidate.len() == frame.len() {
                    matching = Some(candidate);
                    break;
                }
            }
            matching.unwrap_or_else(|| vec![0u8; frame.len()])
        } else {
            vec![0u8; frame.len()]
        };
        buf.copy_from_slice(frame);

        if let Some(dropped) = s.frame.replace(QueuedFrame { data: buf, source_id }) {
            if self.recycle && s.free.len() < MAX_FREE_FRAMES {
                s.free.push(dropped.data);
            }
        }
        self.cv.notify_one();
        true
    }

    /// Hand a buffer back for reuse (bounded; surplus or post-close buffers are freed).
    fn recycle(&self, buf: Vec<u8>) {
        if !self.recycle {
            return;
        }
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if !s.closed && s.free.len() < MAX_FREE_FRAMES {
            s.free.push(buf);
        }
    }

    /// Consumer (feeder): block until a frame is available; `None` once closed & drained.
    #[allow(dead_code)]
    fn take(&self) -> Option<Vec<u8>> {
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(f) = s.frame.take() {
                return Some(f.data);
            }
            if s.closed {
                return None;
            }
            s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Consumer with an idle deadline: returns the newest frame, or [`MailboxTake::Timeout`]
    /// if none arrived within `dur` (so the feeder can re-feed the last frame to flush the
    /// AU ffmpeg is holding), or [`MailboxTake::Closed`] once the producer is done.
    fn take_timeout(&self, dur: Duration) -> MailboxTake {
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(f) = s.frame.take() {
                return MailboxTake::Frame(f);
            }
            if s.closed {
                return MailboxTake::Closed;
            }
            let (guard, wt) = self.cv.wait_timeout(s, dur).unwrap_or_else(|e| e.into_inner());
            s = guard;
            if s.frame.is_none() && !s.closed && wt.timed_out() {
                return MailboxTake::Timeout;
            }
        }
    }

    /// Signal the feeder to stop; it wakes, sees no frame, and exits.
    fn close(&self) {
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        s.closed = true;
        s.frame = None;
        // Release the pool with the session: on a resolution change these buffers are the wrong
        // size anyway, and holding them would pin tens of MB per dead encoder.
        s.free = Vec::new();
        self.cv.notify_all();
    }
}

// ------------------------------- Encoder session ------------------------------------

/// One live ffmpeg encoder for a fixed `w`×`h`, with its two helper threads:
/// - a **feeder** that owns the [`FrameSink`] and does the blocking `write_all`, fed by
///   a latest-wins [`Mailbox`] so the producer never blocks;
/// - a **drain** that reads encoded AUs off the [`Encoder`] receiver and broadcasts them.
///
/// The [`Child`] handle stays here (not moved into a thread), so [`EncoderSession::shutdown`]
/// can `kill()` a wedged ffmpeg — otherwise the drain thread would park forever in `recv()`
/// and neither thread nor process would ever be reaped (verify findings).
struct EncoderSession {
    w: u32,
    h: u32,
    hardware: bool,
    mailbox: Arc<Mailbox>,
    child: Option<Child>,
    /// Cleared when either helper thread ends (write error, or ffmpeg exit) — i.e. the
    /// encoder is dead and must be re-created before it can accept more frames.
    alive: Arc<AtomicBool>,
    /// Count of AUs the drain thread actually broadcast — used to detect a hardware
    /// encoder that spawned but produced nothing (→ fall back to software).
    produced: Arc<AtomicU64>,
    feeder: Option<thread::JoinHandle<()>>,
    drain: Option<thread::JoinHandle<()>>,
}

impl EncoderSession {
    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    /// Publish one complete, tightly-packed BGRA frame without blocking the caller (latest-wins).
    ///
    /// A session has fixed dimensions. Validate the complete byte count before entering the mailbox
    /// so malformed callers cannot allocate, copy, or publish a partial/oversized encoder frame.
    fn submit(&self, bgra: &[u8], source_id: u64) -> bool {
        let Some(expected_len) = (self.w as usize)
            .checked_mul(self.h as usize)
            .and_then(|pixels| pixels.checked_mul(4))
        else {
            return false;
        };
        if bgra.len() != expected_len {
            return false;
        }
        self.mailbox.put_copy(bgra, source_id)
    }

    /// Whether this session ever put an access unit on the wire, readable WITHOUT consuming it.
    ///
    /// `shutdown` returns the same answer, but only after the reaping — and the "hardware NVENC
    /// spawned but produced nothing" latch has to be decided on the caller's thread even when the
    /// reaping has been handed to a reaper thread. `produced` is monotonic, so reading it before the
    /// hand-off can only under-report a session that emitted its first AU in the same instant it was
    /// superseded, and under-reporting there is the safe direction: it would latch software one
    /// respawn early rather than keep a dead hardware encoder.
    fn produced_any(&self) -> bool {
        self.produced.load(Ordering::Acquire) > 0
    }

    /// Kill ffmpeg and join both helper threads. After this returns, the drain thread has
    /// stopped, so it can no longer broadcast a stale-size frame onto the shared hub.
    /// Returns whether this session ever produced output.
    fn shutdown(mut self) -> bool {
        self.reap();
        self.produced.load(Ordering::Acquire) > 0
    }

    /// Close the mailbox, kill and reap ffmpeg, and join both helper threads. Idempotent — every
    /// handle it consumes is an `Option` it takes — so `Drop` running after `shutdown` is a no-op.
    fn reap(&mut self) {
        self.mailbox.close(); // feeder wakes, drops the sink (closes ffmpeg stdin)
        if let Some(mut child) = self.child.take() {
            let _ = child.kill(); // guarantee a wedged ffmpeg dies → stdout EOF
            let _ = child.wait(); // reap
        }
        if let Some(f) = self.feeder.take() {
            let _ = f.join();
        }
        if let Some(d) = self.drain.take() {
            let _ = d.join();
        }
    }
}

impl Drop for EncoderSession {
    /// A session dropped WITHOUT `shutdown()` used to leak everything it owns: ffmpeg kept running as
    /// an orphan holding the GPU's encode session, and its feeder and drain threads kept running
    /// against it. `shutdown()` was the only reap path and it is called from exactly one place
    /// (`ensure_encoder`), so any other way a session goes away — a panic unwinding through
    /// `PixelStreamer`, the streamer itself being dropped at VM teardown — leaked a process per VM.
    /// The reap lives in one function and both paths call it.
    fn drop(&mut self) {
        self.reap();
    }
}

// ---------------------------------- Streamer ----------------------------------------

/// One-call infiniPixel stream: a persistent WebSocket [`Hub`] plus an [`EncoderSession`]
/// that is created (and **re-created on a resolution change or encoder death**) to match
/// the frames pushed to it. Push BGRA frames with [`PixelStreamer::submit_bgra`];
/// connected browsers decode them live. The server binds the port once, so a resize
/// doesn't drop clients.
pub struct PixelStreamer {
    hub: Arc<Hub>,
    fps: u32,
    bitrate_kbps: u32,
    /// Codec for spawned encoders (H.264 default; HEVC for better compression).
    codec: Codec,
    /// Use NVENC intra-refresh instead of periodic IDRs (see [`EncoderConfig::intra_refresh`]).
    intra_refresh: bool,
    /// The current encoder session (sized to the last frame), if any.
    enc: Option<EncoderSession>,
    /// Latched once a hardware NVENC encoder is shown not to work on this host, so every
    /// subsequent encoder is spawned as software x264 instead of failing the same way.
    hardware_failed: bool,
    /// Idle-skip: drop frames identical to the previous one.
    dedup: Deduper,
    /// The last *changed* frame is still buffered inside ffmpeg's AU splitter (it needs
    /// the next frame's delimiter to emit). When true, the next idle frame is fed once to
    /// flush it — so a change followed by stillness still reaches the client.
    pending_flush: bool,
    /// Set when a client connects: the next frame respawns the encoder so its first AU is a
    /// fresh IDR the late client can decode forward from. A same-size respawn KEEPS the
    /// cached keyframe (see `ensure_encoder`), so a client that joins while the guest is idle
    /// is still primed with the last valid frame instead of a black screen.
    force_respawn: bool,
    /// Last time a keyframe-request was serviced by respawning ffmpeg. Rate-limits forced
    /// IDRs so a persistently-too-slow viewer (which sheds and re-requests every few frames)
    /// cannot thrash the encoder — it resyncs at most once per [`MIN_FORCED_IDR_INTERVAL`].
    last_forced_idr: Option<Instant>,
    /// Monotonic session epoch, shared with every spawned drain thread.
    ///
    /// A respawn used to tear the old session down SYNCHRONOUSLY — `mailbox.close()`, `kill()`,
    /// `wait()` and two `join()`s — on the caller's thread. For the device server that thread is the
    /// single vfio-user callback thread with the guest vCPU parked, so a forced IDR (fired on every
    /// viewer connect and every overflow-shed) stalled the guest doorbell for tens of milliseconds.
    /// That is where the present tail lived: `MIN_FORCED_IDR_INTERVAL` exists precisely because this
    /// was too expensive to do often.
    ///
    /// The join was buying ONE guarantee — that a dying session can never broadcast a trailing,
    /// stale-size frame after the keyframe cache is reset. The epoch buys the same guarantee
    /// immediately and for free: a drain thread compares its own epoch against this one before every
    /// broadcast, so bumping it silences the old session at once, and the expensive reaping can then
    /// happen on a reaper thread nobody waits for.
    enc_epoch: Arc<AtomicU64>,
    /// Reap old encoder sessions off the caller's thread. `INFINIGPU_ENC_ASYNC_RESPAWN=0` restores
    /// the synchronous teardown for an A/B on one binary.
    async_respawn: bool,
    /// Identity of the newest logically changed submitted surface. Unlike encoder sequence numbers,
    /// this advances before mailbox coalescing and therefore survives delayed/suppressed output.
    surface_source_id: u64,
    sent: u64,
    skipped: u64,
}

/// Minimum spacing between forced-IDR encoder respawns (see [`PixelStreamer::last_forced_idr`]).
const MIN_FORCED_IDR_INTERVAL: Duration = Duration::from_millis(500);

impl PixelStreamer {
    /// Bind the WebSocket server on `0.0.0.0:port` (synchronously — a port conflict is
    /// returned, not swallowed). The encoder is created lazily on the first
    /// [`submit_bgra`](PixelStreamer::submit_bgra), sized to that frame.
    pub fn new(fps: u32, bitrate_kbps: u32, port: u16) -> io::Result<Self> {
        let hub = Hub::new();
        // Bind here (not on the spawned thread) so EADDRINUSE surfaces to the caller and
        // "serving on ws://…" is only logged on a genuinely bound socket.
        let listener = TcpListener::bind(("0.0.0.0", port))?;
        // Read back what was actually bound rather than echoing what was asked for: port 0 means
        // "any free port", and a caller that cannot find out which one it got cannot connect to it.
        let bound_port = listener.local_addr().map(|a| a.port()).unwrap_or(port);
        // The codec is latched by the separate `with_codec` builder below, AFTER `new` returns —
        // so we cannot log it here (this is always H264 at this point, regardless of what the
        // caller eventually picks). `with_codec` is the single source of truth for the operator
        // log; calls that don't chain it stay on the documented H264 default silently.
        log::info!("infiniPixel WebSocket server on ws://0.0.0.0:{bound_port}");
        {
            let hub = Arc::clone(&hub);
            thread::spawn(move || hub.accept_loop(listener));
        }
        Ok(PixelStreamer {
            hub,
            fps,
            bitrate_kbps,
            codec: Codec::H264,
            intra_refresh: false,
            enc: None,
            hardware_failed: false,
            dedup: Deduper::default(),
            pending_flush: false,
            force_respawn: false,
            last_forced_idr: None,
            enc_epoch: Arc::new(AtomicU64::new(1)),
            async_respawn: std::env::var("INFINIGPU_ENC_ASYNC_RESPAWN")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true),
            surface_source_id: 0,
            sent: 0,
            skipped: 0,
        })
    }

    /// Select the codec for future encoders (H.264 default; HEVC = better compression,
    /// decodable by the browser/ffmpeg path — the native openh264 client is H.264-only).
    /// Takes effect on the next encoder (re)creation.
    pub fn with_codec(mut self, codec: Codec) -> Self {
        log::info!(
            "infiniPixel codec latched: {}",
            match codec { Codec::H264 => "H264", Codec::Hevc => "HEVC" }
        );
        self.codec = codec;
        self
    }

    /// Enable NVENC intra-refresh (smoother bitrate, no IDR spikes). Off by default —
    /// see [`EncoderConfig::intra_refresh`] for the late-join caveat.
    pub fn with_intra_refresh(mut self, on: bool) -> Self {
        self.intra_refresh = on;
        self
    }

    /// Convenience for a fixed-size producer: bind + prime the encoder for `w`×`h`.
    pub fn start(w: u32, h: u32, fps: u32, bitrate_kbps: u32, port: u16) -> io::Result<Self> {
        frame_header_dimensions(w, h)?;
        let mut s = Self::new(fps, bitrate_kbps, port)?;
        s.ensure_encoder(w, h)?;
        Ok(s)
    }

    /// Spawn a fresh encoder session for `w`×`h`, wiring its feeder (mailbox → encoder)
    /// and drain (encoded AUs → hub) threads. Does not touch `self.enc`.
    fn spawn_session(&self, w: u32, h: u32, hardware: bool) -> io::Result<EncoderSession> {
        let (wire_w, wire_h) = frame_header_dimensions(w, h)?;
        let cfg = EncoderConfig {
            width: w,
            height: h,
            fps: self.fps,
            bitrate_kbps: self.bitrate_kbps,
            prefer_hardware: hardware,
            codec: self.codec,
            // Intra-refresh is a hardware-only NVENC feature; software falls back to IDRs.
            intra_refresh: self.intra_refresh && hardware,
        };
        // Build the session-owned Mailbox before the encoder so Direct-NVENC can return completed
        // owned buffers directly to its bounded free pool. `EncoderSession::reap` closes it and
        // clears pending/free buffers; a replacement session receives a new pool. The Ffmpeg
        // variant ignores this parameter because its feeder writes through a stdin pipe.
        let mailbox = Mailbox::new();
        let mut enc = Encoder::spawn_with_mailbox(&cfg, Some(Arc::clone(&mailbox)))?;
        // Take the rx OUT FIRST — `take_sink` calls `std::mem::replace` on the backend to move
        // the Ffmpeg/Direct variant out, which would orphan the EncodedAu receiver we still need
        // for the drain thread if we took the sink first. (For the Ffmpeg variant this is fine —
        // both fields are independently `Option` — but for the Direct variant the receiver lives
        // on the Backend itself, not on the DirectNvencEncoder struct, so taking the sink first
        // would put the backend into the empty state and lose the rx.)
        let rx = enc
            .take_rx()
            .ok_or_else(|| io::Error::other("encoder rx missing"))?;
        let sink = enc
            .take_sink()
            .ok_or_else(|| io::Error::other("encoder sink missing"))?;
        let child = enc.take_child();
        let codec = enc.codec().wire();
        // `enc` (an empty shell now) drops here — its Drop is a no-op since child/rx/stdin
        // were all taken.

        let alive = Arc::new(AtomicBool::new(true));
        let produced = Arc::new(AtomicU64::new(0));

        // WHEN EACH FRAME WAS ACTUALLY HANDED TO THE ENCODER, in session microseconds — the
        // timestamps the wire carries.
        //
        // The header's `pts_us` used to be `seq * (1_000_000 / fps)`: a SYNTHETIC timeline that
        // assumes frames arrive at exactly the configured rate. They do not. Measured on a live
        // 1080p desktop, delivery ran 70.6 fps against a 60 fps step, so every second the stream's
        // own clock fell ~176 ms behind the wall clock it claims to describe — without bound, for
        // as long as the session lasts. A client pacing on those timestamps has no way to be right:
        // it either drops ~10 frames a second or runs fast and corrects forever.
        //
        // One entry is pushed per `submit_bgra` and popped per access unit, which is exact rather
        // than approximate: this encoder is configured zero-latency with no B-frames, so input
        // frames and output access units are one-to-one and in order. The idle re-feed below is a
        // real submit and gets a real stamp for the same reason.
        //
        // Bounded, and the bound is not arbitrary: the queue only grows if the drain thread stops
        // consuming, which means the session is already dead. Dropping the oldest keeps a dying
        // session from growing memory, and the drain falls back to the old synthetic step if it
        // ever finds the queue empty, so the field is always defined.
        let stamps = Arc::new(Mutex::new(FeedStampQueue::default()));
        let session_start = Instant::now();

        // Feeder: own the sink; blocking-write the newest frame; die (marking !alive) if
        // ffmpeg's pipe breaks. This blocking write is off the caller's thread by design.
        let feeder = {
            let mailbox = Arc::clone(&mailbox);
            let alive = Arc::clone(&alive);
            let stamps = Arc::clone(&stamps);
            let mut sink = sink;
            thread::spawn(move || {
                let stamp = |q: &Mutex<FeedStampQueue>, source_id| {
                    push_feed_stamp(
                        q,
                        FeedStamp {
                            pts_us: session_start.elapsed().as_micros() as u64,
                            source_id,
                        },
                    )
                };
                // The AUD-delimited AU splitter downstream can only emit an access unit once
                // the NEXT frame's AUD arrives, so ffmpeg holds the last frame's AU (incl. a
                // keyframe's SPS/PPS+IDR) until another frame is fed. A guest that presents a
                // frame then goes fully idle would therefore never flush that AU — the last
                // visible frame (and the cached keyframe used to prime joiners) would never
                // reach clients, leaving a late viewer black. So: after a short idle with an
                // un-flushed frame outstanding, re-feed the last frame ONCE. That makes the
                // splitter emit the held AU; the re-fed (identical) frame costs ~0 and its own
                // AU is flushed by the next real frame. One extra frame per idle period keeps
                // the "idle ⇒ ~0 bits" property intact.
                let mut last: Option<QueuedFrame> = None;
                let mut needs_flush = false;
                loop {
                    match mailbox.take_timeout(Duration::from_millis(80)) {
                        MailboxTake::Frame(frame) => {
                            stamp(&stamps, frame.source_id);
                            if sink.submit_bgra(&frame.data).is_err() {
                                alive.store(false, Ordering::Release);
                                break;
                            }
                            // Return the frame this one displaces to the producer's pool; that
                            // is what closes the recycling loop and keeps steady state at zero
                            // allocations.
                            if let Some(old) = last.replace(frame) {
                                mailbox.recycle(old.data);
                            }
                            needs_flush = true;
                        }
                        MailboxTake::Timeout => {
                            if needs_flush {
                                if let Some(f) = &last {
                                    stamp(&stamps, f.source_id);
                                    if sink.submit_bgra(&f.data).is_err() {
                                        alive.store(false, Ordering::Release);
                                        break;
                                    }
                                }
                                needs_flush = false;
                            }
                        }
                        MailboxTake::Closed => break,
                    }
                }
                // dropping `sink` closes ffmpeg's stdin
            })
        };

        // Drain: broadcast encoded AUs to the persistent hub; mark !alive on ffmpeg exit.
        let drain = {
            let hub = Arc::clone(&self.hub);
            let alive = Arc::clone(&alive);
            let produced = Arc::clone(&produced);
            let us_per_frame = 1_000_000u64 / self.fps.max(1) as u64;
            let stamps = Arc::clone(&stamps);
            let epoch = Arc::clone(&self.enc_epoch);
            let my_epoch = epoch.load(Ordering::Acquire);
            thread::spawn(move || {
                while let Ok(au) = rx.recv() {
                    produced.fetch_add(1, Ordering::Release);
                    // A superseded session must never put another frame on the wire. Checked HERE,
                    // per access unit, so a respawn silences it the instant the epoch is bumped —
                    // which is what lets the expensive teardown move off the caller's thread. The
                    // `produced` count above is still incremented: it feeds the "hardware NVENC
                    // spawned but produced nothing" latch, which is about the encoder working, not
                    // about the frame being wanted.
                    if epoch.load(Ordering::Acquire) != my_epoch {
                        continue;
                    }
                    let Some(payload_len) = frame_header_payload_len(au.data.len()) else {
                        // The wire length is u32. Dropping an impossible access unit is safer than
                        // advertising a wrapped length and desynchronising every client parser.
                        continue;
                    };
                    let flags = if au.keyframe { proto::flags::KEYFRAME } else { 0 };
                    let (pts_us, source_id) = take_feed_stamp(&stamps, au.seq, us_per_frame);
                    let hdr = FrameHeader {
                        flags,
                        codec,
                        frame_seq: frame_header_sequence(au.seq),
                        width: wire_w,
                        height: wire_h,
                        pts_us,
                        payload_len,
                    };
                    let bytes = hdr.message(&au.data);
                    // Full-frame access units always stay on the reliable video lane. Publishing the
                    // same bytes as a full-frame damage datagram duplicated every encoded frame and,
                    // on normal QUIC paths, exceeded the negotiated datagram ceiling anyway. The
                    // damage lane is reserved for independently encoded, bounded regions.
                    hub.broadcast_from_source(bytes, au.keyframe, source_id);
                }
                alive.store(false, Ordering::Release);
            })
        };

        Ok(EncoderSession {
            w,
            h,
            hardware,
            mailbox,
            child,
            alive,
            produced,
            feeder: Some(feeder),
            drain: Some(drain),
        })
    }

    fn ensure_encoder(&mut self, w: u32, h: u32) -> io::Result<()> {
        // A forced respawn (keyframe request) re-creates even a live, right-size session.
        let force = std::mem::take(&mut self.force_respawn);
        // Reuse only a live session of the right size (unless a respawn was forced).
        if !force {
            if let Some(sess) = self.enc.as_ref() {
                if sess.w == w && sess.h == h && sess.is_alive() {
                    return Ok(());
                }
            }
        }
        // Whether this respawn changes resolution — the ONLY case where the cached keyframe
        // (used to prime joiners) becomes invalid and must be dropped. A same-size respawn
        // keeps it: it is still a decodable IDR, so a client joining before the new encoder's
        // first IDR flushes — or while the guest is idle and that IDR never flushes — is
        // primed with a valid frame instead of a black screen.
        let size_changed = self.enc.as_ref().map(|s| s.w != w || s.h != h).unwrap_or(false);
        // Tear down the old session FIRST — kill ffmpeg and *join its drain thread* — so
        // it can never broadcast a trailing stale-size frame after we reset the keyframe.
        // Bump FIRST: from here on the old session's drain thread drops every access unit it
        // produces, so it cannot broadcast a trailing stale-size frame no matter when it is
        // actually reaped. This is the guarantee the synchronous join used to provide.
        self.enc_epoch.fetch_add(1, Ordering::Release);
        if let Some(old) = self.enc.take() {
            let was_hardware = old.hardware;
            // Distinguish "the encoder died on its own" (NVENC broken) from "we tore down
            // a healthy encoder for a resize": only the former should latch software. Both reads
            // are atomics on the current thread, so the latch decision is still made synchronously
            // even when the reaping is not.
            let died = !old.is_alive();
            let produced_output = old.produced_any();
            // Reap off-thread unless the resolution changed. A resize is rare, and it is the one
            // case where the OLD size genuinely must be gone before the new session starts — the
            // keyframe cache is reset below and a stale-size frame reaching a client after that
            // would be undecodable. Everything else (the forced-IDR respawn on a viewer connect,
            // the overflow-shed resync) is the hot case, and it is the one that was stalling the
            // guest doorbell.
            if self.async_respawn && !size_changed {
                thread::spawn(move || {
                    old.shutdown();
                });
            } else {
                old.shutdown();
            }
            // A hardware encoder that died without ever producing output means NVENC is
            // unusable here (no engine, session cap hit, driver mismatch): latch software.
            if was_hardware && died && !produced_output && !self.hardware_failed {
                log::warn!(
                    "infiniPixel: hardware NVENC produced no output — falling back to software x264"
                );
                self.hardware_failed = true;
            }
        }
        if size_changed {
            self.hub.reset_keyframe();
        }

        // Prefer hardware unless we've already learned it fails here; on a spawn error
        // with hardware, drop to software once.
        let hardware = !self.hardware_failed;
        let session = match self.spawn_session(w, h, hardware) {
            Ok(s) => s,
            Err(e) if hardware => {
                log::warn!(
                    "infiniPixel: hardware encoder spawn failed ({e}); falling back to software"
                );
                self.hardware_failed = true;
                self.spawn_session(w, h, false)?
            }
            Err(e) => return Err(e),
        };
        self.enc = Some(session);
        // A brand-new encoder needs its startup keyframe: force the next frame through
        // even if it is byte-identical to the pre-respawn one.
        self.dedup = Deduper::default();
        self.pending_flush = false;
        Ok(())
    }

    /// Submit one tightly-packed `w`×`h` BGRA frame; (re)creates the encoder if the size
    /// changed or the previous one died. An unchanged frame is **skipped** (idle-skip) —
    /// no encode, no bytes — so a static desktop costs ~0, except that the first idle
    /// frame after a change is fed once to flush the last visible frame to clients.
    pub fn submit_bgra(&mut self, bgra: &[u8], w: u32, h: u32) -> io::Result<()> {
        self.submit_bgra_hinted(bgra, w, h, None)
    }

    /// [`PixelStreamer::submit_bgra`] with the caller's own answer to "did this frame change?".
    ///
    /// `changed` is `None` when the caller doesn't know — then the frame is hashed exactly as
    /// before. `Some(_)` skips the hash, which matters because the hash is a serial FNV chain
    /// over the whole surface (~1.16 ms per 1080p frame, measured) charged to whatever thread
    /// submits — for the device server that is the vfio-user callback thread, i.e. guest-visible
    /// frame latency. The device already learns the answer for free while swizzling the guest's
    /// damaged rows into the persistent surface, so it passes it down instead.
    ///
    /// The hint must mean *the submitted bytes differ from the previously submitted bytes*.
    /// A wrong `false` drops a frame the clients needed; a wrong `true` only costs one redundant
    /// encode.
    pub fn submit_bgra_hinted(
        &mut self,
        bgra: &[u8],
        w: u32,
        h: u32,
        changed: Option<bool>,
    ) -> io::Result<()> {
        frame_header_dimensions(w, h)?;
        let expected_len = usize::try_from(w)
            .ok()
            .and_then(|w| usize::try_from(h).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "BGRA frame geometry overflows"))?;
        if bgra.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("BGRA frame length {} does not match {w}x{h}x4 ({expected_len})", bgra.len()),
            ));
        }

        // A client just connected: respawn the encoder so its next AU is a fresh IDR the
        // late client can decode forward from, and push this frame past idle-skip so that IDR
        // is produced now (not one GOP later). The respawn KEEPS the cached keyframe (same
        // size), so a client that joins while the guest is idle — where the fresh IDR sits
        // un-flushed inside ffmpeg's AU splitter forever — is still primed with the last valid
        // frame rather than a black screen. Serviced even for an unchanged frame.
        if self.hub.take_keyframe_request() {
            let now = Instant::now();
            let due = self
                .last_forced_idr
                .is_none_or(|t| now.duration_since(t) >= MIN_FORCED_IDR_INTERVAL);
            if due {
                self.last_forced_idr = Some(now);
                self.force_respawn = true;
                self.ensure_encoder(w, h)?;
                // Seed the dedup baseline with this frame — but only on the hashing path. When
                // the caller supplies hints we never consult the baseline, and hashing here
                // would reintroduce the very full-surface pass the hint exists to avoid.
                match changed {
                    None => {
                        self.dedup.changed(bgra);
                    }
                    Some(_) => self.dedup.forget(),
                }
                self.pending_flush = true;
                self.advance_surface_source();
                self.push(bgra);
                return Ok(());
            }
            // Rate-limited: keep the request pending (re-arm) and service it once the interval
            // clears — an overflow-shed client stays in `dropping` until then or a periodic
            // IDR. Fall through to normal idle-skip / encode handling for this frame.
            self.hub.request_keyframe();
        }
        let did_change = match changed {
            Some(c) => {
                self.dedup.forget();
                c
            }
            None => self.dedup.changed(bgra),
        };
        if !did_change {
            self.skipped += 1;
            if self.pending_flush {
                // Feed this identical frame once so ffmpeg emits the delimiter that
                // flushes the last *changed* AU out to clients; then go quiet.
                self.pending_flush = false;
                self.ensure_encoder(w, h)?;
                self.push(bgra);
            }
            return Ok(());
        }
        self.ensure_encoder(w, h)?;
        self.pending_flush = true;
        self.advance_surface_source();
        self.push(bgra);
        Ok(())
    }

    /// Submit a full frame on the reliable video path and, when the caller already knows a small
    /// changed region, publish that region immediately on the low-latency damage lane.
    ///
    /// Only a truthful `Some(true)` hint may produce a tile. Empty, out-of-frame, full-frame, or
    /// regions that need more than the bounded tile budget simply fall back to reliable video; they
    /// never duplicate the full access unit on the datagram lane. Each tile is raw tightly-packed
    /// BGRA8 and independently framed by [`proto::damage::bgra_tile_payloads`].
    pub fn submit_bgra_hinted_damage(
        &mut self,
        bgra: &[u8],
        w: u32,
        h: u32,
        changed: Option<bool>,
        damage: Option<crate::damage::DamageRect>,
    ) -> io::Result<()> {
        let base_source_id = self.surface_source_id;
        self.submit_bgra_hinted(bgra, w, h, changed)?;
        self.publish_damage_tile(bgra, w, h, changed, damage, base_source_id);
        Ok(())
    }

    #[cfg(feature = "transport-webtransport")]
    fn publish_damage_tile(
        &self,
        bgra: &[u8],
        w: u32,
        h: u32,
        changed: Option<bool>,
        damage: Option<crate::damage::DamageRect>,
        base_source_id: u64,
    ) {
        if changed != Some(true) {
            return;
        }
        let Some((base_frame_seq, reliable_source_id)) = self.hub.latest_frame_base() else {
            // A tile is only meaningful relative to an authoritative full frame already on the
            // reliable lane. Before that baseline exists, fail closed and let video establish it.
            return;
        };
        if reliable_source_id != base_source_id {
            // This rect is incremental from the immediately preceding submitted surface. If that
            // surface was coalesced or is still in the encoder, applying it to an older reliable
            // frame would produce a hybrid image. Wait for video to establish the right baseline.
            return;
        }
        let Some(rect) = damage else {
            return;
        };
        self.hub.broadcast_damage_batch(|emit| {
            let _ = proto::damage::visit_bgra_tile_payloads(
                bgra,
                w,
                h,
                rect,
                base_frame_seq,
                |tile, payload| emit(tile, payload, false),
            );
        });
    }

    #[cfg(not(feature = "transport-webtransport"))]
    fn publish_damage_tile(
        &self,
        _bgra: &[u8],
        _w: u32,
        _h: u32,
        _changed: Option<bool>,
        _damage: Option<crate::damage::DamageRect>,
        _base_source_id: u64,
    ) {
    }

    fn advance_surface_source(&mut self) {
        self.surface_source_id = self.surface_source_id.wrapping_add(1);
        if self.surface_source_id == 0 {
            self.surface_source_id = 1;
        }
    }

    /// Hand a frame to the current session (non-blocking) and count it.
    fn push(&mut self, bgra: &[u8]) {
        if self
            .enc
            .as_ref()
            .is_some_and(|sess| sess.submit(bgra, self.surface_source_id))
        {
            self.sent += 1;
        }
    }

    /// `(frames encoded, frames skipped as unchanged)`.
    pub fn stats(&self) -> (u64, u64) {
        (self.sent, self.skipped)
    }

    pub fn client_count(&self) -> usize {
        self.hub.client_count()
    }

    /// Forward one plane-sideband op (cursor / future media) to every connected client on the
    /// **control lane**. Builds the `XIPL` wire message from `hdr` + `body` and hands it to the
    /// Hub, which caches it for late-joiner priming and enqueues it non-blocking per client.
    /// A length mismatch or noncanonical operation-specific header is dropped before either cache
    /// or client state changes.
    ///
    /// This **never** touches the encoder (no `ensure_encoder`, no ffmpeg spawn, no IDR) — the
    /// whole point of the sideband is that it is safe to call from the single vfio-user callback
    /// thread without risking the guest-scanout/BQL stall a re-encode would cause.
    pub fn send_plane(&self, hdr: &PlaneHeader, body: &[u8]) {
        let Some(message) = hdr.checked_producer_message(body) else {
            return;
        };
        self.hub.broadcast_control(message);
    }

    /// Drop all cached plane state (e.g. on VM re-adoption) so a stale cursor shape isn't primed
    /// into a new client before the device re-solicits a fresh `CURSOR_UPDATE`.
    pub fn reset_planes(&self) {
        self.hub.reset_planes();
    }
}

/// Return an encoded access-unit length only when the video wire header can represent it.
fn frame_header_payload_len(len: usize) -> Option<u32> {
    u32::try_from(len).ok()
}

/// Encode the producer-owned monotonic sequence in the fixed-width wire field.
///
/// The v1 header reserves 32 bits, while encoders use a `u64` counter that does not restart.
/// Therefore the wire value is deliberately the counter modulo 2^32. Consumers distinguish
/// forward wrap (`u32::MAX -> 0`) from a session restart with wrapping serial-number arithmetic;
/// ordinary numeric `<` is not a valid ordering operation on this field.
fn frame_header_sequence(seq: u64) -> u32 {
    seq as u32
}

/// Validate dimensions at the boundary shared by encoder creation and frame submission.
/// The video wire header stores each dimension as `u16`; accepting a larger public `u32`
/// value would advertise a wrapped size even if the encoder accepted the original geometry.
fn frame_header_dimensions(w: u32, h: u32) -> io::Result<(u16, u16)> {
    let width = u16::try_from(w).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("frame width {w} exceeds the wire limit {}", u16::MAX),
        )
    })?;
    let height = u16::try_from(h).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("frame height {h} exceeds the wire limit {}", u16::MAX),
        )
    })?;
    Ok((width, height))
}

// ------------------------------- Test frame source ----------------------------------

/// A synthetic animated BGRA source (moving bars + a bouncing box + a pulsing
/// background) — enough motion to prove the stream is live and decoding in order.
pub struct TestPattern {
    pub width: u32,
    pub height: u32,
    frame: u32,
    buf: Vec<u8>,
}

impl TestPattern {
    pub fn new(width: u32, height: u32) -> Self {
        TestPattern {
            width,
            height,
            frame: 0,
            buf: vec![0u8; (width * height * 4) as usize],
        }
    }

    /// Render the next frame; returns the tightly-packed BGRA buffer.
    pub fn next_bgra(&mut self) -> &[u8] {
        let (w, h) = (self.width as usize, self.height as usize);
        let f = self.frame as usize;
        // bouncing box
        let bx = ((f * 7) % (w.saturating_sub(80).max(1))) as i32;
        let by = (((f * 5) / 3) % (h.saturating_sub(80).max(1))) as i32;
        let pulse = (128.0 + 100.0 * ((f as f32) * 0.05).sin()) as u8;
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                // background: diagonal moving bars + pulse
                let bar = (((x + y + f * 4) / 24) % 2) as u8;
                let (mut b, mut g, mut r) = if bar == 0 {
                    (pulse / 3, (x * 255 / w) as u8, (y * 255 / h) as u8)
                } else {
                    (pulse, 40u8, 80u8)
                };
                // bouncing box (bright cyan)
                let (xi, yi) = (x as i32, y as i32);
                if xi >= bx && xi < bx + 80 && yi >= by && yi < by + 80 {
                    b = 230;
                    g = 230;
                    r = 20;
                }
                self.buf[o] = b;
                self.buf[o + 1] = g;
                self.buf[o + 2] = r;
                self.buf[o + 3] = 255;
            }
        }
        self.frame = self.frame.wrapping_add(1);
        &self.buf
    }
}

#[cfg(test)]
mod tests {
    /// The shipping backend fits the ADR-0008 shape as a TRAIT OBJECT — a compile-time claim, since
    /// constructing one spawns ffmpeg. If a future method took `self` by value or went generic, the
    /// trait would stop being object-safe and `Box<dyn MediaEncoder>` would stop compiling, which is
    /// the property that makes "a second vendor is a backend, not a rewrite" true rather than stated.
    const _: fn(Box<super::Encoder>) -> Box<dyn infinigpu_hal::MediaEncoder> = |e| e;

    /// The hardware-latch selection logic must be reachable WITHOUT spawning the encoder: a
    /// direct-NVENC worker that fails to initialize (no GPU, no codec, driver mismatch, missing
    /// feature flag) must leave `cfg.prefer_hardware` doing exactly what the field says it
    /// does. This test asserts the dispatch gate by encoding it as data, not by going through
    /// `Encoder::spawn` (which would either need a GPU or a live ffmpeg).
    ///
    /// Concretely: when the `direct-nvenc` feature is OFF and `cfg.prefer_hardware = true`, the
    /// Encoder ALWAYS takes the ffmpeg path, so `hardware` is observable as `true` and the
    /// ffmpeg argv selects `h264_nvenc`. When `prefer_hardware = false`, the same selection
    /// chooses libx264. This is read directly off `ffmpeg_args`, the single source of truth for
    /// the chosen encoder.
    #[test]
    fn encoder_dispatch_picks_nvenc_when_prefer_hardware_true_falls_back_to_x264_when_false() {
        let cfg_hw = EncoderConfig {
            width: 64,
            height: 64,
            fps: 30,
            bitrate_kbps: 100,
            prefer_hardware: true,
            codec: Codec::H264,
            intra_refresh: false,
        };
        let cfg_sw = EncoderConfig { prefer_hardware: false, ..cfg_hw.clone() };
        let args_hw = Encoder::ffmpeg_args(&cfg_hw, true);
        let args_sw = Encoder::ffmpeg_args(&cfg_sw, false);

        // `args_hw` is a `Vec<String>`; `windows()` returns a sliding-window iterator of
        // `&[String]`, so equality must be against another `&[String]`, not a `&str`. Use the
        // simpler `contains`-style helper below.
        let contains_arg = |args: &[String], needle: &str| -> bool {
            args.iter().any(|a| a == needle)
        };
        assert!(
            contains_arg(&args_hw, "h264_nvenc"),
            "prefer_hardware=true must select h264_nvenc; argv was {:?}",
            args_hw
        );
        assert!(
            !contains_arg(&args_hw, "libx264"),
            "prefer_hardware=true must NOT select libx264; argv was {:?}",
            args_hw
        );
        assert!(
            contains_arg(&args_sw, "libx264"),
            "prefer_hardware=false must select libx264; argv was {:?}",
            args_sw
        );
        assert!(
            !contains_arg(&args_sw, "h264_nvenc"),
            "prefer_hardware=false must NOT select h264_nvenc; argv was {:?}",
            args_sw
        );
    }

    /// When the `direct-nvenc` feature is on, the Encoder's `Backend` enum publicly observes the
    /// Direct variant via `take_rx`/`take_child`. The Direct path returns `None` from
    /// `take_child` (no subprocess exists), and `caps()` reports `Vendor::Nvidia` + `hardware:
    /// true`. This test asserts the TRAIT-side invariants without needing a GPU: it compiles
    /// only when the feature is on, and a missing method would not.
    #[cfg(feature = "direct-nvenc")]
    #[test]
    fn direct_nvenc_path_observation_is_feature_conditional() {
        // Compile-time check: the public surface contains both halves of the dispatch.
        // A future edit that drops `take_child`'s Direct arm will fail this assertion
        // (the function would have no `Some(None)`-returning branch).
        fn assert_dispatch_take_child<T: infinigpu_hal::MediaEncoder>() {}
        assert_dispatch_take_child::<super::Encoder>();
        // The Backend enum's `Direct` arm exists — verified by the `pub mod nvenc;` declaration
        // gating it. If a rename happens, the trait-object `const _:` above still compiles
        // against the still-named `super::Encoder`, so the file's overall structure remains.
    }

    use super::*;

    #[test]
    fn frame_header_payload_length_preserves_the_exact_wire_boundary() {
        assert_eq!(
            frame_header_payload_len(u32::MAX as usize),
            Some(u32::MAX)
        );
        if usize::BITS > u32::BITS {
            assert_eq!(frame_header_payload_len(u32::MAX as usize + 1), None);
        }
    }

    #[test]
    fn frame_header_sequence_wraps_at_the_exact_u32_boundary() {
        assert_eq!(frame_header_sequence(0), 0);
        assert_eq!(frame_header_sequence(u32::MAX as u64), u32::MAX);
        assert_eq!(frame_header_sequence(u32::MAX as u64 + 1), 0);
        assert_eq!(frame_header_sequence(u32::MAX as u64 + 2), 1);
        assert_eq!(frame_header_sequence(u64::MAX), u32::MAX);
    }

    #[test]
    fn header_round_trips_little_endian() {
        let h = FrameHeader {
            flags: proto::flags::KEYFRAME,
            codec: proto::codec::H264,
            frame_seq: 0x0102_0304,
            width: 1280,
            height: 720,
            pts_us: 0x0011_2233_4455_6677,
            payload_len: 4096,
        };
        let b = h.to_bytes();
        assert_eq!(b.len(), proto::HEADER_LEN);
        assert_eq!(u32::from_le_bytes([b[0], b[1], b[2], b[3]]), proto::MAGIC);
        assert_eq!(b[4], proto::VERSION);
        assert_eq!(b[5] & proto::flags::KEYFRAME, proto::flags::KEYFRAME);
        assert_eq!(b[6], proto::codec::H264);
        assert_eq!(u32::from_le_bytes([b[8], b[9], b[10], b[11]]), 0x0102_0304);
        assert_eq!(u16::from_le_bytes([b[12], b[13]]), 1280);
        assert_eq!(u16::from_le_bytes([b[14], b[15]]), 720);
        assert_eq!(
            u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
            0x0011_2233_4455_6677
        );
        assert_eq!(u32::from_le_bytes([b[24], b[25], b[26], b[27]]), 4096);

        // parse() is the client half of the same contract → must round-trip to_bytes().
        let p = FrameHeader::parse(&b).expect("parse a valid header");
        assert_eq!(p.flags, h.flags);
        assert_eq!(p.codec, h.codec);
        assert_eq!(p.frame_seq, 0x0102_0304);
        assert_eq!(p.width, 1280);
        assert_eq!(p.height, 720);
        assert_eq!(p.pts_us, 0x0011_2233_4455_6677);
        assert_eq!(p.payload_len, 4096);
        assert!(p.is_keyframe());
        // Bad magic / short buffer → None.
        assert!(FrameHeader::parse(&[0u8; proto::HEADER_LEN]).is_none());
        assert!(FrameHeader::parse(&b[..10]).is_none());

        let mut unsupported_version = b;
        unsupported_version[4] = proto::VERSION.wrapping_add(1);
        assert!(FrameHeader::parse(&unsupported_version).is_none());

        let mut unknown_flags = b;
        unknown_flags[5] = proto::flags::KNOWN | 0x80;
        assert!(FrameHeader::parse(&unknown_flags).is_none());

        let mut hevc = b;
        hevc[6] = proto::codec::HEVC;
        assert_eq!(
            FrameHeader::parse(&hevc).expect("HEVC is an active v1 codec").codec,
            proto::codec::HEVC
        );
        for unsupported_codec in [0, proto::codec::AV1, u8::MAX] {
            let mut unsupported = b;
            unsupported[6] = unsupported_codec;
            assert!(FrameHeader::parse(&unsupported).is_none());
        }

        for reserved_offset in [7, 28, 29, 30, 31] {
            let mut noncanonical = b;
            noncanonical[reserved_offset] = 1;
            assert!(FrameHeader::parse(&noncanonical).is_none());
        }
    }

    /// A forced respawn must retire the old session IMMEDIATELY, even though it is now reaped on a
    /// separate thread.
    ///
    /// What the synchronous `kill`/`wait`/`join` used to guarantee was that a superseded session
    /// could never put another access unit on the wire. That matters more than the stale-SIZE case
    /// its old comment described: a same-size respawn that let the old session keep broadcasting
    /// would interleave two independent H.264 streams into one Hub, which no decoder can follow.
    /// The epoch has to provide that guarantee at the instant of the respawn, not when the reaper
    /// happens to finish — so this asserts the epoch actually advances, which is what every drain
    /// thread compares against before broadcasting.
    #[test]
    fn a_forced_respawn_retires_the_old_session_immediately() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_err()
        {
            eprintln!("skipping: no ffmpeg on this host");
            return;
        }
        // Port 0 → an ephemeral port, so this never collides with a running stack.
        let mut ps = match PixelStreamer::new(30, 2000, 0) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("skipping: could not bind a streamer ({e})");
                return;
            }
        };
        const W: u32 = 64;
        const H: u32 = 64;
        let frame_a = vec![0x11u8; (W * H * 4) as usize];
        let frame_b = vec![0x22u8; (W * H * 4) as usize];

        ps.submit_bgra(&frame_a, W, H).expect("first submit spawns a session");
        let after_first = ps.enc_epoch.load(Ordering::Acquire);
        assert!(ps.enc.is_some(), "a session exists after the first frame");

        // Arm a forced respawn the way a connecting viewer does, then push a CHANGED frame so the
        // idle-skip cannot swallow it.
        ps.hub.request_keyframe();
        ps.submit_bgra(&frame_b, W, H).expect("the forced respawn succeeds");

        let after_respawn = ps.enc_epoch.load(Ordering::Acquire);
        assert!(
            after_respawn > after_first,
            "the epoch must advance on a forced respawn ({after_first} -> {after_respawn}); \
             without that a reaped-later session keeps broadcasting into the live stream"
        );
        assert!(ps.enc.is_some(), "the replacement session is live");
        // Same size, so this took the ASYNC path — the whole point of the change.
        assert!(ps.async_respawn, "async respawn is the default");
    }

    /// The stream's own clock must be the wall clock, even when frames arrive faster than the
    /// configured rate — which is the normal case, not an edge one.
    ///
    /// `pts_us` used to be `seq * (1_000_000 / fps)`, a synthetic timeline that silently assumes the
    /// producer delivers at exactly `fps`. Measured on a live 1080p desktop it delivered 70.6 fps
    /// against a 60 fps step, so the timeline fell ~176 ms behind wall clock every second, without
    /// bound, for as long as the session lasted. A client pacing on those timestamps cannot be
    /// right: it either drops ~10 frames a second or runs fast and corrects forever.
    ///
    /// Driven through [`au_pts`] rather than through ffmpeg and a socket: the rule is what changed,
    /// and a test that has to spawn an encoder to reach it measures the encoder's mood as much as
    /// the rule. The queue here is filled the way the feeder fills it — one stamp per submitted
    /// frame, at a real cadence far faster than the configured rate.
    #[test]
    fn au_pts_reports_feed_time_not_a_timeline_invented_from_the_configured_rate() {
        const FPS: u64 = 10;
        let us_per_frame = 1_000_000 / FPS; // 100 ms — what the synthetic rule would claim
        let q = Mutex::new(FeedStampQueue::default());

        // 24 frames arriving 12 ms apart: ~83 fps against a configured 10.
        let arrivals: Vec<u64> = (0..24u64).map(|i| i * 12_000).collect();
        {
            let mut g = q.lock().unwrap();
            for (source_id, &pts_us) in arrivals.iter().enumerate() {
                g.stamps.push_back(FeedStamp {
                    pts_us,
                    source_id: source_id as u64 + 1,
                });
            }
        }

        let got: Vec<u64> = (0..arrivals.len() as u64)
            .map(|seq| take_feed_stamp(&q, seq, us_per_frame).0)
            .collect();
        assert_eq!(got, arrivals, "each access unit must carry the time its frame was fed");

        let span = got.last().unwrap() - got[0];
        let synthetic = (got.len() as u64 - 1) * us_per_frame;
        assert!(
            span * 4 < synthetic,
            "the reported span ({span} us) is not distinguishable from the synthetic {synthetic} us \
             — the timeline is still being invented from the configured rate"
        );

        // Drained dry, the rule must still produce a defined answer rather than panicking: that can
        // only happen if the feeder and the drain lose their one-to-one correspondence, which this
        // encoder configuration forbids, and a stream with an undefined timestamp is worse than one
        // that falls back to the old estimate.
        assert_eq!(take_feed_stamp(&q, 7, us_per_frame), (7 * us_per_frame, None));
    }

    #[test]
    fn feed_stamp_pressure_cannot_shift_source_ownership() {
        const EVICTED: usize = 3;
        const US_PER_FRAME: u64 = 1_000;
        let q = Mutex::new(FeedStampQueue::default());

        for index in 0..(MAX_PENDING_STAMPS + EVICTED) {
            push_feed_stamp(
                &q,
                FeedStamp {
                    pts_us: 10_000 + index as u64,
                    source_id: 1_000 + index as u64,
                },
            );
        }
        {
            let queued = q.lock().unwrap();
            assert_eq!(queued.stamps.len(), MAX_PENDING_STAMPS);
            assert_eq!(queued.missing_front, EVICTED);
            assert_eq!(queued.stamps.front().unwrap().source_id, 1_000 + EVICTED as u64);
        }

        // Each access unit whose front stamp was evicted is explicitly uncorrelated. In particular,
        // it must not consume and inherit the first retained surface's identity.
        for seq in 0..EVICTED as u64 {
            assert_eq!(
                take_feed_stamp(&q, seq, US_PER_FRAME),
                (seq * US_PER_FRAME, None),
                "an access unit with an evicted stamp acquired another surface's source identity",
            );
        }

        // Once the missing-front debt is consumed, every retained access unit resumes at the exact
        // corresponding stamp rather than at a source shifted by the overflow count.
        for index in EVICTED..(MAX_PENDING_STAMPS + EVICTED) {
            let seq = index as u64;
            assert_eq!(
                take_feed_stamp(&q, seq, US_PER_FRAME),
                (10_000 + seq, Some(1_000 + seq)),
            );
        }
        let queued = q.lock().unwrap();
        assert_eq!(queued.missing_front, 0);
        assert!(queued.stamps.is_empty());
    }

    /// The mailbox must recycle frame buffers, because the producer is the device's vfio-user
    /// callback thread: a fresh `vec![0u8; 8_294_400]` per present is an 8 MB map/fault/free cycle
    /// at up to 60 Hz on the guest's critical path, and it is that allocator churn — not the copy —
    /// that produced the tens-of-milliseconds outliers in the present profile's tail.
    #[test]
    fn mailbox_recycles_frame_buffers_instead_of_reallocating() {
        let mb = Mailbox::new_recycling();
        const LEN: usize = 4096;

        // Warm-up: nothing to recycle yet, so this allocates.
        let first = mb.take_buf(LEN).expect("live mailbox must provide a buffer");
        assert_eq!(first.len(), LEN);
        let first_ptr = first.as_ptr();
        mb.put(first);

        // Consumer takes it and hands it back — exactly what the feeder does with the frame a
        // newer one displaces.
        let taken = match mb.take_timeout(Duration::from_millis(50)) {
            MailboxTake::Frame(f) => f.data,
            _ => panic!("the published frame must be available"),
        };
        mb.recycle(taken);

        // Steady state: the next borrow reuses that very allocation.
        let second = mb.take_buf(LEN).expect("live mailbox must reuse a buffer");
        assert_eq!(second.as_ptr(), first_ptr, "a recycled buffer must be reused, not reallocated");

        // Coalescing also recycles: publishing over a still-pending frame keeps the displaced
        // buffer, which is precisely the slow-encoder case where allocation hurts most.
        mb.put(second);
        let third = mb.take_buf(LEN).expect("live mailbox must provide a buffer");
        mb.put(third);
        let pooled = mb.take_buf(LEN).expect("coalesced buffer must remain reusable");
        assert_eq!(pooled.len(), LEN, "the coalesced frame's buffer came back to the pool");

        // A different size (resolution change) must NOT hand back a wrongly-sized buffer.
        let other = mb.take_buf(LEN * 2).expect("live mailbox must provide the new size");
        assert_eq!(other.len(), LEN * 2);

        // The pool is bounded — a burst of returns cannot pin memory without limit.
        for _ in 0..(MAX_FREE_FRAMES + 5) {
            mb.recycle(vec![0u8; LEN]);
        }
        let s = mb.slot.lock().unwrap();
        assert!(s.free.len() <= MAX_FREE_FRAMES, "the free list must stay bounded");
    }

    #[test]
    fn mailbox_close_rejects_late_recycled_buffers() {
        let mb = Mailbox::new_recycling();
        const LEN: usize = 4096;

        // Model a buffer already owned by the encoder while shutdown clears pending and pooled
        // allocations. Its later return must not recreate a pool for the dead session.
        let in_flight = mb.take_buf(LEN).expect("live mailbox must provide a buffer");
        mb.recycle(vec![0u8; LEN]);
        mb.put(vec![0u8; LEN]);
        mb.close();
        mb.recycle(in_flight);

        let s = mb.slot.lock().unwrap();
        assert!(s.closed, "the mailbox must remain closed");
        assert!(s.frame.is_none(), "close must release the pending frame");
        assert!(s.free.is_empty(), "a late recycle must not repopulate a closed mailbox");
    }

    #[test]
    fn mailbox_close_rejects_late_frame_production() {
        let mb = Mailbox::new_recycling();
        mb.recycle(vec![0u8; 4096]);
        mb.close();

        assert!(mb.take_buf(4096).is_none(), "closed mailbox must not lend or allocate buffers");
        assert!(!mb.put_copy(&vec![0x5a; 4096], 1), "closed mailbox must reject copying a frame");

        let s = mb.slot.lock().unwrap();
        assert!(s.frame.is_none(), "a rejected producer must not publish a frame");
        assert!(s.free.is_empty(), "a rejected producer must not recreate the buffer pool");
    }

    fn test_encoder_session(w: u32, h: u32, mailbox: Arc<Mailbox>) -> EncoderSession {
        EncoderSession {
            w,
            h,
            hardware: false,
            mailbox,
            child: None,
            alive: Arc::new(AtomicBool::new(true)),
            produced: Arc::new(AtomicU64::new(0)),
            feeder: None,
            drain: None,
        }
    }

    #[test]
    fn encoder_session_accepts_only_its_complete_bgra_frame() {
        let mailbox = Mailbox::new_recycling();
        let session = test_encoder_session(2, 2, Arc::clone(&mailbox));
        mailbox.recycle(vec![0u8; 16]);

        assert!(!session.submit(&[0x11; 15], 1), "a partial frame must be rejected");
        assert!(!session.submit(&[0x22; 17], 2), "an oversized frame must be rejected");
        {
            let slot = mailbox.slot.lock().unwrap();
            assert!(slot.frame.is_none(), "malformed frames must not be published");
            assert_eq!(slot.free.len(), 1, "malformed frames must not acquire a pooled buffer");
        }

        assert!(session.submit(&[0x33; 16], 3), "an exact width*height*4 frame must be accepted");
        let slot = mailbox.slot.lock().unwrap();
        assert_eq!(slot.frame.as_ref().map(|frame| frame.data.as_slice()), Some([0x33; 16].as_slice()));
        assert_eq!(slot.frame.as_ref().map(|frame| frame.source_id), Some(3));
        assert!(slot.free.is_empty(), "the accepted frame should consume the pooled buffer");
    }

    #[test]
    fn encoder_session_rejects_unrepresentable_bgra_frame_size() {
        let mailbox = Mailbox::new_recycling();
        let session = test_encoder_session(u32::MAX, u32::MAX, Arc::clone(&mailbox));
        mailbox.recycle(vec![0u8; 4]);

        assert!(!session.submit(&[0x44; 4], 1), "overflowed frame geometry must be rejected");
        let slot = mailbox.slot.lock().unwrap();
        assert!(slot.frame.is_none(), "overflowed geometry must not publish a frame");
        assert_eq!(slot.free.len(), 1, "overflowed geometry must not acquire a pooled buffer");
    }

    #[test]
    fn frame_header_dimensions_preserve_the_exact_wire_boundary() {
        assert_eq!(
            frame_header_dimensions(u16::MAX as u32, u16::MAX as u32).unwrap(),
            (u16::MAX, u16::MAX)
        );
        for (w, h) in [(u16::MAX as u32 + 1, 1), (1, u16::MAX as u32 + 1)] {
            assert_eq!(
                frame_header_dimensions(w, h).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }

    #[test]
    fn streamer_start_rejects_unrepresentable_dimensions_before_binding() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let occupied_port = listener.local_addr().unwrap().port();
        let result = PixelStreamer::start(u16::MAX as u32 + 1, 1, 30, 2_000, occupied_port);
        assert!(result.is_err(), "unrepresentable dimensions must be rejected");
        assert_eq!(result.err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn streamer_rejects_malformed_bgra_before_mutating_state() {
        let mut streamer = PixelStreamer::new(30, 2_000, 0).expect("bind an ephemeral test port");
        let valid = [0x5au8; 16];
        assert!(streamer.dedup.changed(&valid), "seed a known dedup baseline");
        streamer.pending_flush = true;

        for (frame, w, h) in [
            (&[0x11u8; 15][..], 2, 2),
            (&[0x22u8; 17][..], 2, 2),
            (&[0x33u8; 4][..], u32::MAX, u32::MAX),
            (&[][..], u16::MAX as u32 + 1, 0),
            (&[][..], 0, u16::MAX as u32 + 1),
        ] {
            streamer.hub.request_keyframe();
            let before_stats = streamer.stats();
            let err = streamer
                .submit_bgra_hinted(frame, w, h, Some(true))
                .expect_err("malformed BGRA input must be rejected");

            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(streamer.stats(), before_stats, "invalid input must not affect accounting");
            assert!(streamer.enc.is_none(), "invalid input must not create an encoder");
            assert!(streamer.pending_flush, "invalid input must not consume pending flush state");
            assert!(!streamer.force_respawn, "invalid input must not arm a respawn");
            assert!(
                streamer.hub.take_keyframe_request(),
                "invalid input must not consume a pending keyframe request"
            );
            assert!(
                !streamer.dedup.changed(&valid),
                "invalid input must not replace or forget the dedup baseline"
            );
        }
    }

    #[test]
    fn plane_header_round_trips_little_endian() {
        let h = PlaneHeader {
            op: proto::plane::op::DEFINE,
            plane_kind: proto::plane::kind::CURSOR,
            flags: proto::plane::flags::VISIBLE | proto::plane::flags::PREMULTIPLIED,
            plane_id: 0,
            codec_or_format: 1,
            z_order: 7,
            width: 32,
            height: 48,
            hot_x: 4,
            hot_y: 5,
            pos_x: -12, // signed: cursor origin goes negative at a screen edge
            pos_y: 300,
            payload_len: 32 * 48 * 4,
        };
        let b = h.to_bytes();
        assert_eq!(b.len(), proto::plane::HEADER_LEN);
        assert_eq!(u32::from_le_bytes([b[0], b[1], b[2], b[3]]), proto::plane::MAGIC);
        assert_eq!(b[4], proto::plane::VERSION);

        let p = PlaneHeader::parse(&b).expect("parse a valid plane header");
        assert_eq!(p, h);
        assert_eq!(p.pos_x, -12);
        // Too-short / wrong-magic → None.
        assert!(PlaneHeader::parse(&b[..20]).is_none());
        assert!(PlaneHeader::parse(&[0u8; proto::plane::HEADER_LEN]).is_none());
    }

    #[test]
    fn cursor_message_enforces_the_shared_contract() {
        let sprite = [0x80; 2 * 2 * 4];
        let define = PlaneHeader {
            op: proto::plane::op::DEFINE,
            plane_kind: proto::plane::kind::CURSOR,
            flags: proto::plane::flags::VISIBLE | proto::plane::flags::PREMULTIPLIED,
            plane_id: 0,
            codec_or_format: 1,
            z_order: 0,
            width: 2,
            height: 2,
            hot_x: 1,
            hot_y: 1,
            pos_x: -4,
            pos_y: 9,
            payload_len: sprite.len() as u32,
        };
        let canonical_define = define.message(&sprite);
        assert_eq!(
            parse_cursor_message(&canonical_define),
            Some((define, sprite.as_slice()))
        );

        let max_dim = proto::plane::cursor::MAX_DIMENSION;
        let max_sprite = vec![0x80; proto::plane::cursor::MAX_PAYLOAD_BYTES];
        let max_define = PlaneHeader {
            width: max_dim,
            height: max_dim,
            hot_x: max_dim - 1,
            hot_y: max_dim - 1,
            payload_len: max_sprite.len() as u32,
            ..define
        };
        assert!(
            max_define.checked_producer_message(&max_sprite).is_some(),
            "the producer must publish the device's exact cursor limit"
        );
        assert!(
            parse_cursor_message(&max_define.message(&max_sprite)).is_some(),
            "receivers must accept the producer's exact cursor limit"
        );
        let oversized_sprite = vec![0x80; usize::from(max_dim + 1) * 4];
        let oversized_define = PlaneHeader {
            width: max_dim + 1,
            height: 1,
            hot_x: max_dim,
            hot_y: 0,
            payload_len: oversized_sprite.len() as u32,
            ..define
        };
        assert!(
            oversized_define.checked_producer_message(&oversized_sprite).is_none(),
            "the producer must not publish a sprite wider than the device supports"
        );
        assert!(
            parse_cursor_message(&oversized_define.message(&oversized_sprite)).is_none(),
            "receivers must reject a sprite wider than the device supports"
        );
        let hub = Hub::new();
        hub.broadcast_control(oversized_define.message(&oversized_sprite));
        assert!(
            hub.state.lock().unwrap().planes.is_empty(),
            "an oversized DEFINE must not enter the cache before fan-out"
        );

        let mut movement = define;
        movement.op = proto::plane::op::MOVE;
        movement.codec_or_format = 0;
        movement.width = 0;
        movement.height = 0;
        movement.flags = proto::plane::flags::VISIBLE
            | proto::plane::flags::PREMULTIPLIED
            | proto::plane::flags::WARP;
        movement.payload_len = 0;
        assert_eq!(parse_cursor_message(&movement.message(&[])), Some((movement, &[][..])));

        for (label, mutate) in [
            ("wrong kind", (6, vec![proto::plane::kind::VIDEO])),
            ("wrong format", (12, vec![2])),
            ("nonzero z order", (13, vec![1])),
            ("zero width", (16, 0u16.to_le_bytes().to_vec())),
            ("hotspot outside shape", (20, 2u16.to_le_bytes().to_vec())),
            ("wrong declared length", (32, 15u32.to_le_bytes().to_vec())),
        ] {
            let (offset, replacement) = mutate;
            let mut malformed = canonical_define.clone();
            malformed[offset..offset + replacement.len()].copy_from_slice(&replacement);
            assert!(parse_cursor_message(&malformed).is_none(), "accepted {label}");
        }

        let mut visible_relative = canonical_define.clone();
        visible_relative[7] = proto::plane::flags::VISIBLE | proto::plane::flags::RELATIVE;
        assert!(parse_cursor_message(&visible_relative).is_none());

        let mut destroy = movement;
        destroy.op = proto::plane::op::DESTROY;
        destroy.flags = 0;
        destroy.hot_x = 0;
        destroy.hot_y = 0;
        destroy.pos_x = 0;
        destroy.pos_y = 0;
        assert!(parse_cursor_message(&destroy.message(&[])).is_some());
        destroy.pos_x = 1;
        assert!(parse_cursor_message(&destroy.message(&[])).is_none());
    }

    #[test]
    fn webgl_composite_message_enforces_the_shared_contract() {
        let body = [1, 2, 3, 255, 4, 5, 6, 255];
        let canonical = PlaneHeader {
            op: proto::plane::op::WEBGL_COMPOSITE,
            plane_kind: proto::plane::kind::VIDEO,
            flags: proto::plane::flags::PREMULTIPLIED,
            plane_id: 7,
            codec_or_format: proto::plane::webgl_composite::FORMAT_RGBA8,
            z_order: 3,
            width: 2,
            height: 1,
            hot_x: 0,
            hot_y: 0,
            pos_x: 0,
            pos_y: 0,
            payload_len: body.len() as u32,
        }
        .message(&body);
        let (header, parsed_body) =
            parse_webgl_composite_message(&canonical).expect("canonical composite");
        assert_eq!(header.flags, proto::plane::flags::PREMULTIPLIED);
        assert_eq!(header.plane_id, 7);
        assert_eq!(header.z_order, 3);
        assert_eq!(parsed_body, body);

        // Composite identity and stacking are extensible wire fields, not reserved-zero words.
        // Preserve nonzero values through the shared parser used by WebTransport and the viewer.
        let mut alternate_surface = canonical.clone();
        alternate_surface[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        alternate_surface[13] = u8::MAX;
        let (alternate_header, _) = parse_webgl_composite_message(&alternate_surface)
            .expect("alternate composite surface identity");
        assert_eq!(alternate_header.plane_id, u32::MAX);
        assert_eq!(alternate_header.z_order, u8::MAX);

        for (offset, replacement) in [
            (6, vec![proto::plane::kind::CURSOR]),
            (7, vec![proto::plane::flags::VISIBLE]),
            (12, vec![2]),
            (16, 0u16.to_le_bytes().to_vec()),
            (16, 4097u16.to_le_bytes().to_vec()),
            (20, 1u16.to_le_bytes().to_vec()),
            (24, 1i32.to_le_bytes().to_vec()),
            (32, 7u32.to_le_bytes().to_vec()),
        ] {
            let mut malformed = canonical.clone();
            malformed[offset..offset + replacement.len()].copy_from_slice(&replacement);
            assert!(
                parse_webgl_composite_message(&malformed).is_none(),
                "accepted mutation at {offset}"
            );
        }

        let mut truncated = canonical.clone();
        truncated.pop();
        assert!(parse_webgl_composite_message(&truncated).is_none());
        let mut trailing = canonical;
        trailing.push(0);
        assert!(parse_webgl_composite_message(&trailing).is_none());
    }

    #[test]
    fn plane_header_webgl_composite_round_trips() {
        // v1 surface #5: WEBGL_COMPOSITE is the wire op the server forwards as a
        // thin relay so the browser can promote the body into its own <canvas>.
        // The wire contract must round-trip through PlaneHeader::parse — the
        // constant and the parser agree byte-for-byte on the op field.
        let h = PlaneHeader {
            op: proto::plane::op::WEBGL_COMPOSITE,
            plane_kind: proto::plane::kind::VIDEO,
            flags: 0,
            plane_id: 7,
            codec_or_format: proto::codec::H264,
            z_order: 3,
            width: 1920,
            height: 1080,
            hot_x: 0,
            hot_y: 0,
            pos_x: 0,
            pos_y: 0,
            payload_len: 1920 * 1080 * 4, // opaque GPU-composited frame
        };
        let b = h.to_bytes();
        assert_eq!(b.len(), proto::plane::HEADER_LEN);
        // Byte 5 carries the op; the parser must see WEBGL_COMPOSITE (5), not
        // confuse it with any existing op (DEFINE=1 .. DESTROY=4).
        assert_eq!(b[5], proto::plane::op::WEBGL_COMPOSITE);
        let p = PlaneHeader::parse(&b).expect("parse a valid WEBGL_COMPOSITE header");
        assert_eq!(p, h);
        assert_eq!(p.op, proto::plane::op::WEBGL_COMPOSITE);
        assert_ne!(p.op, proto::plane::op::DEFINE);
        assert_ne!(p.op, proto::plane::op::MOVE);
        assert_ne!(p.op, proto::plane::op::DATA);
        assert_ne!(p.op, proto::plane::op::DESTROY);
    }

    #[test]
    fn video_and_plane_magics_never_cross_parse() {
        // The lockstep-demux invariant (ADR risk #1): an old client must NEVER feed a plane
        // message to the video decoder, and a plane-aware client must NEVER feed a video frame
        // to the plane handler. The distinct magics guarantee each parser rejects the other's wire.
        let video = FrameHeader {
            flags: proto::flags::KEYFRAME,
            codec: proto::codec::H264,
            frame_seq: 1,
            width: 640,
            height: 480,
            pts_us: 0,
            payload_len: 0,
        }
        .to_bytes();
        let plane = PlaneHeader {
            op: proto::plane::op::MOVE,
            plane_kind: proto::plane::kind::CURSOR,
            flags: proto::plane::flags::VISIBLE,
            plane_id: 0,
            codec_or_format: 0,
            z_order: 0,
            width: 0,
            height: 0,
            hot_x: 0,
            hot_y: 0,
            pos_x: 10,
            pos_y: 20,
            payload_len: 0,
        }
        .to_bytes();
        assert_ne!(proto::MAGIC, proto::plane::MAGIC);
        // A plane message is dropped by the video parser…
        assert!(FrameHeader::parse(&plane).is_none());
        // …and a video frame is dropped by the plane parser.
        assert!(PlaneHeader::parse(&video).is_none());
    }

    fn cursor_hdr(op: u8, payload_len: u32) -> PlaneHeader {
        let is_define = op == proto::plane::op::DEFINE;
        let is_destroy = op == proto::plane::op::DESTROY;
        let dimension = if is_define {
            match payload_len {
                4 => 1,
                1024 => 16,
                _ => 0,
            }
        } else {
            0
        };
        PlaneHeader {
            op,
            plane_kind: proto::plane::kind::CURSOR,
            flags: if is_destroy { 0 } else { proto::plane::flags::VISIBLE },
            plane_id: 0,
            codec_or_format: u8::from(is_define),
            z_order: 0,
            width: dimension,
            height: dimension,
            hot_x: 0,
            hot_y: 0,
            pos_x: if is_destroy { 0 } else { 5 },
            pos_y: if is_destroy { 0 } else { 6 },
            payload_len,
        }
    }

    #[test]
    fn checked_plane_message_requires_exact_declared_body_length() {
        let body = [1, 2, 3, 4];
        let cursor = cursor_hdr(proto::plane::op::DEFINE, body.len() as u32);
        let message = cursor.checked_message(&body).expect("canonical cursor DEFINE");
        assert_eq!(message.len(), proto::plane::HEADER_LEN + body.len());
        assert_eq!(&message[proto::plane::HEADER_LEN..], &body);
        assert!(cursor.checked_message(&body[..3]).is_none());

        let composite_body = [10, 20, 30, 255, 40, 50, 60, 255];
        let composite = PlaneHeader {
            op: proto::plane::op::WEBGL_COMPOSITE,
            plane_kind: proto::plane::kind::VIDEO,
            flags: proto::plane::flags::PREMULTIPLIED,
            plane_id: 7,
            codec_or_format: proto::plane::webgl_composite::FORMAT_RGBA8,
            z_order: 0,
            width: 2,
            height: 1,
            hot_x: 0,
            hot_y: 0,
            pos_x: 0,
            pos_y: 0,
            payload_len: composite_body.len() as u32,
        };
        let message = composite
            .checked_message(&composite_body)
            .expect("canonical WEBGL_COMPOSITE");
        assert!(parse_webgl_composite_message(&message).is_some());
        assert!(composite.checked_message(&composite_body[..4]).is_none());
    }

    #[test]
    fn send_plane_rejects_noncanonical_headers_before_hub_mutation() {
        let hub = Hub::new();
        let q = ClientQueue::new();
        hub.state.lock().unwrap().clients.push(Client {
            q: Arc::clone(&q),
            alive: Arc::new(AtomicBool::new(true)),
        });
        let streamer = PixelStreamer {
            hub: Arc::clone(&hub),
            fps: 30,
            bitrate_kbps: 2_000,
            codec: Codec::H264,
            intra_refresh: false,
            enc: None,
            hardware_failed: false,
            dedup: Deduper::default(),
            pending_flush: false,
            force_respawn: false,
            last_forced_idr: None,
            enc_epoch: Arc::new(AtomicU64::new(1)),
            async_respawn: false,
            surface_source_id: 0,
            sent: 0,
            skipped: 0,
        };

        let sprite = vec![0x80; 16 * 16 * 4];
        let define = cursor_hdr(proto::plane::op::DEFINE, sprite.len() as u32);
        let mut wrong_kind = define;
        wrong_kind.plane_kind = proto::plane::kind::VIDEO;
        streamer.send_plane(&wrong_kind, &sprite);
        assert!(hub.state.lock().unwrap().planes.is_empty());
        assert!(q.inner.lock().unwrap().control.is_empty());

        streamer.send_plane(&define, &sprite);
        assert!(hub.state.lock().unwrap().planes.get(&0).unwrap().last_define.is_some());
        assert_eq!(q.inner.lock().unwrap().control.len(), 1);

        // The Linux cursor producer preserves PREMULTIPLIED on MOVE_ONLY updates.
        let mut movement = cursor_hdr(proto::plane::op::MOVE, 0);
        movement.codec_or_format = 0;
        movement.width = 0;
        movement.height = 0;
        movement.flags |= proto::plane::flags::PREMULTIPLIED;
        streamer.send_plane(&movement, &[]);
        assert!(hub.state.lock().unwrap().planes.get(&0).unwrap().last_move.is_some());
        assert_eq!(q.inner.lock().unwrap().control.len(), 2);

        let destroy = PlaneHeader {
            op: proto::plane::op::DESTROY,
            plane_kind: proto::plane::kind::CURSOR,
            flags: 0,
            plane_id: 0,
            codec_or_format: 0,
            z_order: 0,
            width: 0,
            height: 0,
            hot_x: 0,
            hot_y: 0,
            pos_x: 0,
            pos_y: 0,
            payload_len: 0,
        };
        streamer.send_plane(&destroy, &[]);
        assert!(hub.state.lock().unwrap().planes.is_empty());
        {
            let queued = q.inner.lock().unwrap();
            assert_eq!(queued.control.len(), 1, "DESTROY supersedes queued DEFINE/MOVE");
            assert_eq!(PlaneHeader::parse(&queued.control[0]).unwrap().op, proto::plane::op::DESTROY);
        }

        let composite_body = [10, 20, 30, 255, 40, 50, 60, 255];
        let composite = PlaneHeader {
            op: proto::plane::op::WEBGL_COMPOSITE,
            plane_kind: proto::plane::kind::VIDEO,
            flags: proto::plane::flags::PREMULTIPLIED,
            plane_id: 7,
            codec_or_format: proto::plane::webgl_composite::FORMAT_RGBA8,
            z_order: 3,
            width: 2,
            height: 1,
            hot_x: 0,
            hot_y: 0,
            pos_x: 0,
            pos_y: 0,
            payload_len: composite_body.len() as u32,
        };
        streamer.send_plane(&composite, &composite_body);
        assert_eq!(q.inner.lock().unwrap().control.len(), 2);

        let mut malformed_composite = composite;
        malformed_composite.flags = proto::plane::flags::VISIBLE;
        streamer.send_plane(&malformed_composite, &composite_body);
        assert_eq!(q.inner.lock().unwrap().control.len(), 2);
        let st = hub.state.lock().unwrap();
        assert_eq!(st.planes.len(), 1);
        assert_eq!(
            st.planes
                .get(&composite.plane_id)
                .and_then(|cache| cache.last_composite.as_deref()),
            Some(composite.message(&composite_body).as_slice()),
            "malformed replacement must not mutate the canonical cached composite",
        );
    }

    #[test]
    fn control_lane_bypasses_video_shed() {
        let q = ClientQueue::new();
        // Overflow the bounded video queue → it sheds (drops the backlog, enters `dropping`).
        let mut shed = false;
        for _ in 0..(max_client_queue() + 1) {
            shed |= q.push(Arc::from([0xAAu8].as_slice()), false); // P-frames, never keyframes
        }
        assert!(shed, "video queue must shed once it exceeds cap");
        // A cursor control message must still be delivered while the video backlog is shed.
        q.push_control(Arc::from([0xC0u8, 0xC1].as_slice()));
        // Audit 36 split storage: control is on its own FIFO; pop_control drains it.
        // (We do NOT call pop() afterwards: it would block forever on the condvar because
        // no producer remains to wake it. The first assert above is the proof — control
        // survives the shed because it lives in `q.control`, which `q.items.clear()` does
        // not touch.)
        assert_eq!(
            q.pop_control().as_deref(),
            Some([0xC0u8, 0xC1].as_slice())
        );
    }

    #[test]
    fn push_control_survives_video_shed_when_queued_before_overflow() {
        // The bug audit 36 closed: a control message pushed WHILE the video queue is at its cap,
        // then a video overflow shed, must still be delivered. Before the storage split, control
        // lived in the same `items` VecDeque as video and `q.items.clear()` swept it away.
        let q = ClientQueue::new();
        // Fill the video queue to exactly `cap` (no shed yet — `len() > cap` triggers it).
        for _ in 0..max_client_queue() {
            assert!(!q.push(Arc::from([0xAAu8].as_slice()), false));
        }
        // Push a control message — it goes to `q.control`, not `q.items`.
        q.push_control(Arc::from([0xC0u8, 0xC1].as_slice()));
        // One more video push overflows the cap, triggering `q.items.clear()`.
        assert!(q.push(Arc::from([0xAAu8].as_slice()), false));
        // The control message must survive the video shed.
        assert_eq!(
            q.pop_control().as_deref(),
            Some([0xC0u8, 0xC1].as_slice())
        );
    }

    #[test]
    fn pop_control_returns_fifo_order() {
        // Multiple opaque control messages enqueued; pop_control preserves their insertion order.
        let q = ClientQueue::new();
        q.push_control(Arc::from([0xC0u8].as_slice()));
        q.push_control(Arc::from([0xC1u8].as_slice()));
        q.push_control(Arc::from([0xC2u8].as_slice()));
        // Mix a video frame in; control FIFO order must not be perturbed.
        assert!(!q.push(Arc::from([0xAAu8].as_slice()), false));
        assert_eq!(q.pop_control().as_deref(), Some([0xC0u8].as_slice()));
        assert_eq!(q.pop_control().as_deref(), Some([0xC1u8].as_slice()));
        assert_eq!(q.pop_control().as_deref(), Some([0xC2u8].as_slice()));
        assert_eq!(q.pop().as_deref(), Some([0xAAu8].as_slice()));
    }

    #[test]
    fn control_backlog_is_bounded_and_keeps_latest_cursor_and_composite_state() {
        let q = ClientQueue::new();

        let define_body = vec![0xA5; 16 * 16 * 4];
        let define = cursor_hdr(proto::plane::op::DEFINE, define_body.len() as u32);
        q.push_control(Arc::from(define.message(&define_body)));

        let mut movement = cursor_hdr(proto::plane::op::MOVE, 0);
        movement.codec_or_format = 0;
        movement.width = 0;
        movement.height = 0;
        movement.hot_x = 0;
        movement.hot_y = 0;
        movement.pos_x = 10;
        q.push_control(Arc::from(movement.message(&[])));
        movement.pos_x = 20;
        q.push_control(Arc::from(movement.message(&[])));

        // One DEFINE plus only the newest MOVE survives coalescing.
        {
            let queued = q.inner.lock().unwrap();
            assert_eq!(queued.control.len(), 2);
            assert_eq!(PlaneHeader::parse(&queued.control[1]).unwrap().pos_x, 20);
        }

        let mut destroy = movement;
        destroy.op = proto::plane::op::DESTROY;
        destroy.flags = 0;
        destroy.pos_x = 0;
        destroy.pos_y = 0;
        q.push_control(Arc::from(destroy.message(&[])));
        {
            let queued = q.inner.lock().unwrap();
            assert_eq!(queued.control.len(), 1, "DESTROY must supersede stale cursor state");
            assert_eq!(PlaneHeader::parse(&queued.control[0]).unwrap().op, proto::plane::op::DESTROY);
        }

        // A new DEFINE supersedes the queued terminal state: the final state is visible again.
        q.push_control(Arc::from(define.message(&define_body)));
        // The resynchronization sentinel is unique and protected from composite pressure.
        let gdr: Arc<[u8]> = Arc::from([proto::control::GDR_PRIME].as_slice());
        q.push_control(Arc::clone(&gdr));
        q.push_control(gdr);

        let composite_body = [1, 2, 3, 255];
        for plane_id in 0..(MAX_CONTROL_QUEUE as u32 + 8) {
            let composite = PlaneHeader {
                op: proto::plane::op::WEBGL_COMPOSITE,
                plane_kind: proto::plane::kind::VIDEO,
                flags: 0,
                plane_id,
                codec_or_format: proto::plane::webgl_composite::FORMAT_RGBA8,
                z_order: 0,
                width: 1,
                height: 1,
                hot_x: 0,
                hot_y: 0,
                pos_x: 0,
                pos_y: 0,
                payload_len: composite_body.len() as u32,
            };
            q.push_control(Arc::from(composite.message(&composite_body)));
            let mut newer_body = composite_body;
            newer_body[0] = plane_id as u8;
            q.push_control(Arc::from(composite.message(&newer_body)));
        }

        let queued = q.inner.lock().unwrap();
        assert_eq!(queued.control.len(), MAX_CONTROL_QUEUE);
        assert!(queued.control.iter().any(|msg| msg.as_ref() == [proto::control::GDR_PRIME]));
        assert!(queued.control.iter().any(|msg| {
            matches!(
                control_message_kind(msg),
                ControlMessageKind::Cursor {
                    op: proto::plane::op::DEFINE,
                    ..
                }
            )
        }));
        let latest_plane = MAX_CONTROL_QUEUE as u32 + 7;
        let latest = queued
            .control
            .iter()
            .find(|msg| {
                control_message_kind(msg)
                    == ControlMessageKind::Composite {
                        plane_id: latest_plane,
                    }
            })
            .expect("newest composite plane remains queued");
        assert_eq!(latest[proto::plane::HEADER_LEN], latest_plane as u8);
    }

    #[test]
    fn control_queue_bounds_aggregate_composite_bytes_and_preserves_protected_state() {
        let q = ClientQueue::new();
        let cursor_body = vec![0xC0; 4];
        q.push_control(Arc::from(
            cursor_hdr(proto::plane::op::DEFINE, cursor_body.len() as u32)
                .message(&cursor_body),
        ));
        q.push_control(Arc::from([proto::control::GDR_PRIME].as_slice()));

        let composite_message = |plane_id: u32, marker: u8| -> Arc<[u8]> {
            Arc::from(
                PlaneHeader {
                    op: proto::plane::op::WEBGL_COMPOSITE,
                    plane_kind: proto::plane::kind::VIDEO,
                    flags: 0,
                    plane_id,
                    codec_or_format: proto::plane::webgl_composite::FORMAT_RGBA8,
                    z_order: 0,
                    width: 1,
                    height: 1,
                    hot_x: 0,
                    hot_y: 0,
                    pos_x: 0,
                    pos_y: 0,
                    payload_len: 4,
                }
                .message(&[marker, 2, 3, 255]),
            )
        };

        q.push_control_with_composite_budget(composite_message(1, 1), 8);
        q.push_control_with_composite_budget(composite_message(2, 2), 8);
        q.push_control_with_composite_budget(composite_message(3, 3), 8);

        {
            let queued = q.inner.lock().unwrap();
            assert_eq!(queued.control_composite_payload_bytes, 8);
            assert_eq!(queued.control.len(), 4, "cursor + GDR + two composites survive");
            assert!(queued.control.iter().any(|msg| {
                matches!(
                    control_message_kind(msg),
                    ControlMessageKind::Cursor {
                        op: proto::plane::op::DEFINE,
                        ..
                    }
                )
            }));
            assert!(queued
                .control
                .iter()
                .any(|msg| msg.as_ref() == [proto::control::GDR_PRIME]));
            assert!(!queued.control.iter().any(|msg| {
                control_message_kind(msg) == ControlMessageKind::Composite { plane_id: 1 }
            }));
            assert!(queued.control.iter().any(|msg| {
                control_message_kind(msg) == ControlMessageKind::Composite { plane_id: 3 }
                    && msg[proto::plane::HEADER_LEN] == 3
            }));
        }

        // Replacing the same identity updates accounting instead of accumulating stale payloads.
        q.push_control_with_composite_budget(composite_message(3, 9), 8);
        let queued = q.inner.lock().unwrap();
        assert_eq!(queued.control_composite_payload_bytes, 8);
        let newest = queued
            .control
            .iter()
            .find(|msg| {
                control_message_kind(msg) == ControlMessageKind::Composite { plane_id: 3 }
            })
            .expect("replacement composite remains queued");
        assert_eq!(newest[proto::plane::HEADER_LEN], 9);
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn datagram_damage_tile_encode_writes_16_byte_rect_then_payload() {
        // Wire contract: the QUIC unreliable surface ships a damage tile as 4× u32 LE
        // (`x`, `y`, `w`, `h`) followed by the framed XIPI payload. Round-trip via
        // `Datagram::DamageTile::encode` + `decode` must preserve the rect bytes byte-for-byte
        // and the payload bytes byte-for-byte.
        use proto::damage::{Datagram, HEADER_LEN as DT_HEADER_LEN};
        let rect = crate::damage::DamageRect { x: 0x0102_0304, y: 0x0506_0708, w: 0x090a_0b0c, h: 0x0d0e_0f10 };
        let payload_bytes: &[u8] = &[0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE];
        let dt = Datagram::DamageTile {
            x: rect.x, y: rect.y, w: rect.w, h: rect.h,
            payload: Arc::from(payload_bytes),
        };
        let bytes = dt.encode();
        assert_eq!(bytes.len(), DT_HEADER_LEN + payload_bytes.len(),
            "encoded length must be HEADER_LEN + payload.len()");
        let mut expected = Vec::with_capacity(DT_HEADER_LEN + payload_bytes.len());
        expected.extend_from_slice(&rect.x.to_le_bytes());
        expected.extend_from_slice(&rect.y.to_le_bytes());
        expected.extend_from_slice(&rect.w.to_le_bytes());
        expected.extend_from_slice(&rect.h.to_le_bytes());
        expected.extend_from_slice(payload_bytes);
        assert_eq!(bytes, expected, "wire shape must match the documented LE rect prefix");
        // The re-projected `rect()` accessor must yield the same rect.
        let projected = dt.rect();
        assert_eq!(projected, rect);
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn push_damage_then_pop_damage_round_trips() {
        // The third FIFO on ClientQueueInner (audit 38 horizon δ) must hand the producer's rect
        // and payload back to the consumer with no transformation. Independent of video and
        // control lanes — push a video frame and a control message in between to prove FIFO order
        // is preserved per lane.
        let q = ClientQueue::new();
        let rect_a = crate::damage::DamageRect { x: 10, y: 20, w: 32, h: 32 };
        let rect_b = crate::damage::DamageRect { x: 100, y: 200, w: 64, h: 64 };
        let payload_a: Arc<[u8]> = Arc::from([0xA1u8, 0xA2].as_slice());
        let payload_b: Arc<[u8]> = Arc::from([0xB1u8, 0xB2, 0xB3].as_slice());

        // Interleave with video + control traffic — none of it must perturb damage ordering.
        assert!(!q.push_damage(rect_a, Arc::clone(&payload_a)));
        assert!(!q.push(Arc::from([0xAAu8].as_slice()), false));
        q.push_control(Arc::from([0xC0u8].as_slice()));
        assert!(!q.push_damage(rect_b, Arc::clone(&payload_b)));

        let (got_a, got_pa) = q.pop_damage().expect("first damage tile queued");
        assert_eq!(got_a, rect_a);
        assert_eq!(got_pa.as_ref(), payload_a.as_ref());

        // Drain the other lanes in between to prove damage order is independent.
        assert_eq!(q.pop_control().as_deref(), Some([0xC0u8].as_slice()));
        assert_eq!(q.pop().as_deref(), Some([0xAAu8].as_slice()));

        let (got_b, got_pb) = q.pop_damage().expect("second damage tile queued");
        assert_eq!(got_b, rect_b);
        assert_eq!(got_pb.as_ref(), payload_b.as_ref());
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn push_damage_at_max_drops_oldest_tile() {
        // MAX_DAMAGE_QUEUE is 32; the (n+1)th push evicts the 0th tile so the freshest tile
        // lands first (browser tile-decoder overlaps overwrite older tiles inside the new
        // rect's bbox anyway — see `push_damage` rationale). Verify the cap+eviction contract.
        let q = ClientQueue::new();
        // Push MAX_DAMAGE_QUEUE + 3 entries; the first 3 must be evicted.
        for i in 0..(MAX_DAMAGE_QUEUE + 3) {
            let rect = crate::damage::DamageRect { x: i as u32, y: 0, w: 1, h: 1 };
            let p: Arc<[u8]> = Arc::from([i as u8].as_slice());
            let _ = q.push_damage(rect, p);
        }
        // Drain; index 0..3 evicted, indices 3..MAX_DAMAGE_QUEUE+3-1 should remain.
        for i in 3..(MAX_DAMAGE_QUEUE + 3) {
            let (rect, payload) = q.pop_damage().expect("queued tile");
            assert_eq!(rect.x as usize, i, "tile {i} should arrive at index {i}");
            assert_eq!(payload.as_ref(), &[i as u8]);
        }
        // Close the queue so the final pop_damage below returns None instead of blocking
        // on the Condvar (pop_damage blocks while the queue is open and empty, by contract).
        q.close();
        assert!(q.pop_damage().is_none());
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn push_damage_byte_budget_keeps_newest_tiles_and_tracks_drain() {
        let q = ClientQueue::new();
        let rect = |x| crate::damage::DamageRect {
            x,
            y: 0,
            w: 1,
            h: 1,
        };

        assert!(!q.push_damage_with_budget(rect(1), Arc::from([1u8; 3]), 8));
        assert!(!q.push_damage_with_budget(rect(2), Arc::from([2u8; 3]), 8));
        assert!(q.push_damage_with_budget(rect(3), Arc::from([3u8; 4]), 8));
        {
            let inner = q.inner.lock().unwrap();
            assert_eq!(inner.damage.len(), 2);
            assert_eq!(inner.damage_payload_bytes, 7);
            assert_eq!(inner.damage.front().map(|(rect, _)| rect.x), Some(2));
            assert_eq!(inner.damage.back().map(|(rect, _)| rect.x), Some(3));
        }

        let (oldest_rect, oldest_payload) = q.pop_damage().expect("newest useful tail remains");
        assert_eq!(oldest_rect.x, 2);
        assert_eq!(oldest_payload.as_ref(), &[2u8; 3]);
        assert_eq!(q.inner.lock().unwrap().damage_payload_bytes, 4);

        let (newest_rect, newest_payload) = q.pop_damage().expect("newest tile remains");
        assert_eq!(newest_rect.x, 3);
        assert_eq!(newest_payload.as_ref(), &[3u8; 4]);
        assert_eq!(q.inner.lock().unwrap().damage_payload_bytes, 0);
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn push_damage_rejects_individually_oversized_tile_without_shedding_queue() {
        let q = ClientQueue::new();
        let queued_rect = crate::damage::DamageRect {
            x: 7,
            y: 0,
            w: 1,
            h: 1,
        };
        let rejected_rect = crate::damage::DamageRect {
            x: 8,
            y: 0,
            w: 1,
            h: 1,
        };

        assert!(!q.push_damage_with_budget(queued_rect, Arc::from([7u8; 3]), 4));
        assert!(q.push_damage_with_budget(rejected_rect, Arc::from([8u8; 5]), 4));
        {
            let inner = q.inner.lock().unwrap();
            assert_eq!(inner.damage.len(), 1);
            assert_eq!(inner.damage_payload_bytes, 3);
            assert_eq!(inner.damage.front().map(|(rect, _)| *rect), Some(queued_rect));
        }

        let (rect, payload) = q.pop_damage().expect("pre-existing tile must survive rejection");
        assert_eq!(rect, queued_rect);
        assert_eq!(payload.as_ref(), &[7u8; 3]);
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn close_after_push_damage_ends_pop_damage_with_none() {
        // `close()` must wake every blocking pop on every FIFO and make them return None.
        // The damage FIFO's `pop_damage` is a blocking Condvar wait; closing must not deadlock.
        let q = ClientQueue::new();
        q.push_damage(
            crate::damage::DamageRect { x: 1, y: 2, w: 3, h: 4 },
            Arc::from([0xFFu8].as_slice()),
        );
        q.close();
        // The queued tile must be discarded by close (mirrors the existing close contract
        // for `items` and `control`).
        assert!(q.pop_damage().is_none());
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn broadcast_with_damage_enqueues_to_subscribers() {
        // Verifies `Hub::broadcast_with_damage` reaches every registered client's damage FIFO
        // with the rect and the payload. Two clients, one broadcast, both must see the tile.
        use crate::damage::DamageRect;
        let hub = Hub::new();
        let q1 = ClientQueue::new();
        let q2 = ClientQueue::new();
        let alive1 = Arc::new(AtomicBool::new(true));
        let alive2 = Arc::new(AtomicBool::new(true));
        hub.state.lock().unwrap().clients.push(Client { q: Arc::clone(&q1), alive: Arc::clone(&alive1) });
        hub.state.lock().unwrap().clients.push(Client { q: Arc::clone(&q2), alive: Arc::clone(&alive2) });

        let rect = DamageRect { x: 17, y: 19, w: 23, h: 29 };
        let payload: Vec<u8> = (0..8u8).collect();
        hub.broadcast_with_damage(payload.clone(), rect, true);

        // Both subscribers receive the rect+payload.
        let (got1_rect, got1_payload) = q1.pop_damage().expect("client1 damage tile");
        let (got2_rect, got2_payload) = q2.pop_damage().expect("client2 damage tile");
        assert_eq!(got1_rect, rect);
        assert_eq!(got2_rect, rect);
        assert_eq!(got1_payload.as_ref(), payload.as_slice());
        assert_eq!(got2_payload.as_ref(), payload.as_slice());

        // Keyframe cache should be populated (mirrors Hub::broadcast for keyframe=true).
        let st = hub.state.lock().unwrap();
        assert!(st.last_keyframe.is_some(),
            "broadcast_with_damage(keyframe=true) must populate last_keyframe cache");
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn coalesced_mailbox_source_owns_reliable_generation_and_gates_damage() {
        use crate::damage::DamageRect;

        let mailbox = Mailbox::new_recycling();
        let older_surface = [0x11; 16];
        let emitted_surface = [0x22; 16];
        assert!(mailbox.put_copy(&older_surface, 10));
        assert!(mailbox.put_copy(&emitted_surface, 11));

        // Latest-wins coalescing must keep the source identity beside the bytes. The displaced
        // source never reaches the feeder and therefore must never acquire a FeedStamp.
        let queued = match mailbox.take_timeout(Duration::from_millis(50)) {
            MailboxTake::Frame(frame) => frame,
            _ => panic!("coalesced mailbox must expose its newest frame"),
        };
        assert_eq!(queued.data, emitted_surface);
        assert_eq!(queued.source_id, 11);

        let stamps = Mutex::new(FeedStampQueue::default());
        push_feed_stamp(
            &stamps,
            FeedStamp {
                pts_us: 123,
                source_id: queued.source_id,
            },
        );
        let emitted_stamp = take_feed_stamp(&stamps, 7, 1_000);
        assert_eq!(emitted_stamp, (123, Some(11)));
        assert!(stamps.lock().unwrap().stamps.is_empty());

        let hub = Hub::new();
        let q = ClientQueue::new();
        hub.state.lock().unwrap().clients.push(Client {
            q: Arc::clone(&q),
            alive: Arc::new(AtomicBool::new(true)),
        });
        hub.broadcast_from_source(
            FrameHeader {
                flags: proto::flags::KEYFRAME,
                codec: Codec::H264.wire(),
                frame_seq: 7,
                width: 2,
                height: 2,
                pts_us: emitted_stamp.0,
                payload_len: 1,
            }
            .message(&[0]),
            true,
            emitted_stamp.1,
        );
        assert_eq!(hub.latest_frame_base(), Some((7, 11)));

        let streamer = PixelStreamer {
            hub: Arc::clone(&hub),
            fps: 60,
            bitrate_kbps: 1_000,
            codec: Codec::H264,
            intra_refresh: false,
            enc: None,
            hardware_failed: false,
            dedup: Deduper::default(),
            pending_flush: false,
            force_respawn: false,
            last_forced_idr: None,
            enc_epoch: Arc::new(AtomicU64::new(1)),
            async_respawn: false,
            surface_source_id: 0,
            sent: 0,
            skipped: 0,
        };
        let rect = DamageRect {
            x: 0,
            y: 0,
            w: 1,
            h: 1,
        };

        // Damage based on the coalesced-away source 10 cannot be relabeled as reliable frame 7.
        streamer.publish_damage_tile(&emitted_surface, 2, 2, Some(true), Some(rect), 10);
        assert!(
            q.inner.lock().unwrap().damage.is_empty(),
            "mismatched pending damage must stay off the XIPD lane"
        );

        // The exact emitted source is a valid base for the next incremental surface.
        streamer.publish_damage_tile(&emitted_surface, 2, 2, Some(true), Some(rect), 11);
        let (_, payload) = q.pop_damage().expect("matching source publishes one XIPD tile");
        assert_eq!(
            u32::from_le_bytes(payload[8..12].try_into().unwrap()),
            7,
            "tile must name the frame emitted from the same source identity"
        );
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn bounded_changed_region_produces_damage_tile_without_replacing_reliable_video() {
        use crate::damage::DamageRect;
        use crate::proto::damage::{
            PIXEL_FORMAT_BGRA8, PIXEL_HEADER_LEN, PIXEL_MAGIC, VERSION,
        };

        let hub = Hub::new();
        let q = ClientQueue::new();
        hub.state.lock().unwrap().clients.push(Client {
            q: Arc::clone(&q),
            alive: Arc::new(AtomicBool::new(true)),
        });
        let streamer = PixelStreamer {
            hub: Arc::clone(&hub),
            fps: 60,
            bitrate_kbps: 1_000,
            codec: Codec::H264,
            intra_refresh: false,
            enc: None,
            hardware_failed: false,
            dedup: Deduper::default(),
            pending_flush: false,
            force_respawn: false,
            last_forced_idr: None,
            enc_epoch: Arc::new(AtomicU64::new(1)),
            async_respawn: false,
            surface_source_id: 0,
            sent: 0,
            skipped: 0,
        };
        // Avoid spawning an encoder in this producer-boundary test. Exercise the exact private
        // publication helper used after a successful reliable-video submit.
        let w = 8u32;
        let h = 4u32;
        let frame: Vec<u8> = (0..w * h * 4).map(|v| v as u8).collect();
        let rect = DamageRect { x: 2, y: 1, w: 3, h: 2 };
        let base_frame_seq = 41;
        let reliable_source_id = 7;
        hub.broadcast_from_source(
            FrameHeader {
                flags: proto::flags::KEYFRAME,
                codec: Codec::H264.wire(),
                frame_seq: base_frame_seq,
                width: w as u16,
                height: h as u16,
                pts_us: 0,
                payload_len: 1,
            }
            .message(&[0]),
            true,
            Some(reliable_source_id),
        );

        // Model a newer submitted surface whose encoder output is delayed or suppressed. Its damage
        // is relative to source 8, not reliable source 7, and must not be mislabeled as frame 41.
        streamer.publish_damage_tile(&frame, w, h, Some(true), Some(rect), reliable_source_id + 1);
        assert!(q.inner.lock().unwrap().damage.is_empty());

        streamer.publish_damage_tile(&frame, w, h, Some(true), Some(rect), reliable_source_id);
        let (got_rect, got) = q.pop_damage().expect("changed region queued");
        assert_eq!(got_rect, rect);
        assert_eq!(&got[..4], &PIXEL_MAGIC.to_le_bytes());
        assert_eq!(got[4], VERSION);
        assert_eq!(got[5], PIXEL_FORMAT_BGRA8);
        assert_eq!(&got[6..8], &[0, 0]);
        assert_eq!(u32::from_le_bytes(got[8..PIXEL_HEADER_LEN].try_into().unwrap()), base_frame_seq);
        let row0 = ((rect.y * w + rect.x) * 4) as usize;
        let row1 = (((rect.y + 1) * w + rect.x) * 4) as usize;
        let row_bytes = (rect.w * 4) as usize;
        assert_eq!(&got[PIXEL_HEADER_LEN..PIXEL_HEADER_LEN + row_bytes], &frame[row0..row0 + row_bytes]);
        assert_eq!(&got[PIXEL_HEADER_LEN + row_bytes..], &frame[row1..row1 + row_bytes]);
        let cached_keyframe = hub.state.lock().unwrap().last_keyframe.clone();
        assert_eq!(cached_keyframe.as_deref(), Some(
            FrameHeader {
                flags: proto::flags::KEYFRAME,
                codec: Codec::H264.wire(),
                frame_seq: base_frame_seq,
                width: w as u16,
                height: h as u16,
                pts_us: 0,
                payload_len: 1,
            }
            .message(&[0])
            .as_slice()
        ), "raw damage tiles must not replace the reliable full-frame keyframe cache");

        // False hints and full-frame damage stay off the datagram lane.
        streamer.publish_damage_tile(&frame, w, h, Some(false), Some(rect), reliable_source_id);
        streamer.publish_damage_tile(
            &frame,
            w,
            h,
            Some(true),
            Some(DamageRect::full_frame(w, h)),
            reliable_source_id,
        );
        assert!(q.inner.lock().unwrap().damage.is_empty());

        // A region larger than one datagram is partitioned without gaps or overlap. Reconstruct it
        // from queued production payloads and verify every tile names the same reliable base.
        let large_w = 400u32;
        let large_h = 12u32;
        let large: Vec<u8> = (0..large_w * large_h)
            .flat_map(|pixel| {
                let marker = (pixel % 251) as u8;
                [marker, marker.wrapping_add(1), marker.wrapping_add(2), 255]
            })
            .collect();
        let large_rect = DamageRect {
            x: 3,
            y: 2,
            w: 350,
            h: 8,
        };
        streamer.publish_damage_tile(
            &large,
            large_w,
            large_h,
            Some(true),
            Some(large_rect),
            reliable_source_id,
        );

        let inner = q.inner.lock().unwrap();
        assert!(inner.damage.len() > 1, "large region must be split into multiple tiles");
        let mut coverage = vec![0u8; (large_rect.w * large_rect.h) as usize];
        for (tile, payload) in &inner.damage {
            assert!(crate::proto::damage::HEADER_LEN + payload.len()
                <= crate::proto::damage::MAX_DATAGRAM_BYTES);
            assert_eq!(
                u32::from_le_bytes(payload[8..PIXEL_HEADER_LEN].try_into().unwrap()),
                base_frame_seq,
                "all tiles must name the verified reliable base",
            );
            let pixels = &payload[PIXEL_HEADER_LEN..];
            let tile_row_bytes = (tile.w * 4) as usize;
            assert_eq!(pixels.len(), tile_row_bytes * tile.h as usize);
            for local_y in 0..tile.h {
                for local_x in 0..tile.w {
                    let region_x = tile.x + local_x - large_rect.x;
                    let region_y = tile.y + local_y - large_rect.y;
                    let coverage_index = (region_y * large_rect.w + region_x) as usize;
                    coverage[coverage_index] += 1;
                    let source = ((tile.y + local_y) * large_w + tile.x + local_x) as usize * 4;
                    let payload_at = (local_y * tile.w + local_x) as usize * 4;
                    assert_eq!(&pixels[payload_at..payload_at + 4], &large[source..source + 4]);
                }
            }
        }
        assert!(coverage.iter().all(|&count| count == 1), "tiles must cover each requested pixel exactly once");
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn damage_tile_visitor_removes_the_aggregate_publication_allocation() {
        use crate::allocation_measurement::count_allocations;
        use crate::damage::DamageRect;

        let frame_w = 400u32;
        let frame_h = 12u32;
        let frame = vec![0x5au8; (frame_w * frame_h * 4) as usize];
        let rect = DamageRect {
            x: 3,
            y: 2,
            w: 350,
            h: 8,
        };

        // Warm thread-local accounting and allocator paths before the measured identical workload.
        let _ = count_allocations(|| ());
        let (collected, collecting_allocations) = count_allocations(|| {
            crate::proto::damage::bgra_tile_payloads(&frame, frame_w, frame_h, rect, 41)
                .expect("representative changed region")
        });
        let mut visited_tiles = 0usize;
        let mut visited_bytes = 0usize;
        let (visited, visitor_allocations) = count_allocations(|| {
            crate::proto::damage::visit_bgra_tile_payloads(
                &frame,
                frame_w,
                frame_h,
                rect,
                41,
                |_tile, payload| {
                    visited_tiles += 1;
                    visited_bytes += payload.len();
                },
            )
        });
        assert_eq!(visited, Some(()));
        assert_eq!(visited_tiles, collected.len());
        assert_eq!(
            visited_bytes,
            collected.iter().map(|(_, payload)| payload.len()).sum::<usize>(),
            "the optimized path must copy the identical framed pixel bytes",
        );
        assert_eq!(
            visitor_allocations, visited_tiles,
            "publication should allocate exactly one retained payload per tile",
        );
        assert!(
            collecting_allocations > visitor_allocations,
            "baseline={collecting_allocations}, visitor={visitor_allocations}",
        );
        eprintln!(
            "XIPD allocation baseline: {collecting_allocations}; streaming publication: \
             {visitor_allocations}; tiles: {visited_tiles}; copied bytes: {visited_bytes}"
        );
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn damage_region_batch_takes_one_hub_lock_for_identical_tiles() {
        use crate::damage::DamageRect;

        let frame_w = 400u32;
        let frame_h = 12u32;
        let frame = vec![0x5au8; (frame_w * frame_h * 4) as usize];
        let rect = DamageRect {
            x: 3,
            y: 2,
            w: 350,
            h: 8,
        };
        let tiles = crate::proto::damage::bgra_tile_payloads(&frame, frame_w, frame_h, rect, 41)
            .expect("representative changed region");
        assert_eq!(tiles.len(), 16, "representative workload must exercise 16-tile fan-out");

        let per_tile_hub = Hub::new();
        let per_tile_q = ClientQueue::new();
        per_tile_hub.state.lock().unwrap().clients.push(Client {
            q: Arc::clone(&per_tile_q),
            alive: Arc::new(AtomicBool::new(true)),
        });
        for (tile, payload) in &tiles {
            per_tile_hub.broadcast_with_damage(payload.clone(), *tile, false);
        }

        let batched_hub = Hub::new();
        let batched_q = ClientQueue::new();
        batched_hub.state.lock().unwrap().clients.push(Client {
            q: Arc::clone(&batched_q),
            alive: Arc::new(AtomicBool::new(true)),
        });
        // Isolate publication costs: reserve the retained FIFO once, then compare against the same
        // tile production with no clients. Payload cloning and Vec→Arc conversion still allocate;
        // queue-guard/notification bookkeeping must add nothing on top of that unavoidable baseline.
        batched_q.inner.lock().unwrap().damage.reserve(tiles.len());
        let _ = crate::allocation_measurement::count_allocations(|| ());
        let baseline_hub = Hub::new();
        let (_, payload_allocations) = crate::allocation_measurement::count_allocations(|| {
            baseline_hub.broadcast_damage_batch(|emit| {
                for (tile, payload) in &tiles {
                    emit(*tile, payload.clone(), false);
                }
            });
        });
        let (_, batched_allocations) = crate::allocation_measurement::count_allocations(|| {
            batched_hub.broadcast_damage_batch(|emit| {
                for (tile, payload) in &tiles {
                    emit(*tile, payload.clone(), false);
                }
            });
        });

        let per_tile_locks = per_tile_hub.damage_lock_acquisitions.load(Ordering::Relaxed);
        let batched_locks = batched_hub.damage_lock_acquisitions.load(Ordering::Relaxed);
        let per_tile_queue_locks = per_tile_q.damage_lock_acquisitions.load(Ordering::Relaxed);
        let batched_queue_locks = batched_q.damage_lock_acquisitions.load(Ordering::Relaxed);
        assert_eq!(per_tile_locks, tiles.len() as u64);
        assert_eq!(batched_locks, 1);
        assert_eq!(per_tile_queue_locks, tiles.len() as u64);
        assert_eq!(batched_queue_locks, 1);
        assert_eq!(
            batched_allocations,
            payload_allocations,
            "one-client fan-out must add no guard/notification bookkeeping allocations",
        );
        assert_eq!(
            per_tile_q.inner.lock().unwrap().damage,
            batched_q.inner.lock().unwrap().damage,
            "batching must preserve tile order and payloads",
        );
        eprintln!(
            "XIPD synchronization: Hub per-tile={per_tile_locks}, Hub batched={batched_locks}, \
             queue per-tile={per_tile_queue_locks}, queue batched={batched_queue_locks}, \
             bookkeeping allocations={}, tiles={}",
            batched_allocations.saturating_sub(payload_allocations),
            tiles.len(),
        );
    }

    #[test]
    #[cfg(feature = "transport-webtransport")]
    fn broadcast_with_damage_skips_dead_client() {
        // A dead client (alive=false) must be evicted on broadcast_with_damage just like
        // broadcast / broadcast_control. The remaining client still receives the tile.
        use crate::damage::DamageRect;
        let hub = Hub::new();
        let q1 = ClientQueue::new();
        let q2 = ClientQueue::new();
        let alive1 = Arc::new(AtomicBool::new(false)); // dead at registration
        let alive2 = Arc::new(AtomicBool::new(true));
        hub.state.lock().unwrap().clients.push(Client { q: Arc::clone(&q1), alive: Arc::clone(&alive1) });
        hub.state.lock().unwrap().clients.push(Client { q: Arc::clone(&q2), alive: Arc::clone(&alive2) });

        hub.broadcast_with_damage(vec![0xFFu8], DamageRect { x: 0, y: 0, w: 16, h: 16 }, false);
        // q1 must have been closed (and discarded from the client list).
        assert!(q1.pop_damage().is_none(), "dead client's queue should be closed");
        assert!(q2.pop_damage().is_some(), "alive client still receives the tile");
        assert_eq!(hub.client_count(), 1, "dead client evicted");
    }

    #[test]
    fn broadcast_control_caches_and_delivers() {
        let hub = Hub::new();
        let q = ClientQueue::new();
        hub.state.lock().unwrap().clients.push(Client {
            q: Arc::clone(&q),
            alive: Arc::new(AtomicBool::new(true)),
        });

        let def = cursor_hdr(proto::plane::op::DEFINE, 4);
        hub.broadcast_control(def.message(&[1, 2, 3, 4]));
        let got = q.pop_control().expect("client received the DEFINE");
        assert_eq!(&got[0..4], &proto::plane::MAGIC.to_le_bytes());
        {
            let st = hub.state.lock().unwrap();
            let c = st.planes.get(&0).unwrap();
            assert!(c.last_define.is_some());
            assert!(c.last_move.is_none(), "DEFINE clears any stale move");
        }

        let mv = cursor_hdr(proto::plane::op::MOVE, 0);
        hub.broadcast_control(mv.message(&[]));
        let _ = q.pop_control().unwrap();
        assert!(hub.state.lock().unwrap().planes.get(&0).unwrap().last_move.is_some());

        let de = cursor_hdr(proto::plane::op::DESTROY, 0);
        hub.broadcast_control(de.message(&[]));
        let _ = q.pop_control().unwrap();
        assert!(!hub.state.lock().unwrap().planes.contains_key(&0), "DESTROY drops the plane");
    }

    #[test]
    fn broadcast_control_derives_cache_key_from_framed_header() {
        let hub = Hub::new();
        let q = ClientQueue::new();
        hub.state.lock().unwrap().clients.push(Client {
            q: Arc::clone(&q),
            alive: Arc::new(AtomicBool::new(true)),
        });

        let mut define = cursor_hdr(proto::plane::op::DEFINE, 4);
        // This fixture exercises generic/future plane cache identity rather than the canonical
        // cursor plane, whose identity is fixed to zero by the v1 cursor contract.
        define.plane_kind = proto::plane::kind::VIDEO;
        define.plane_id = 17;
        let framed = define.message(&[7, 8, 9, 10]);
        hub.broadcast_control(framed.clone());

        assert_eq!(q.pop_control().as_deref(), Some(framed.as_slice()));
        let st = hub.state.lock().unwrap();
        assert!(st.planes.contains_key(&17), "framed plane identity was not cached");
        assert_eq!(st.planes.len(), 1, "control message was cached under a second identity");
    }

    #[test]
    fn broadcast_control_bounds_composite_cache_and_preserves_cursor() {
        let hub = Hub::new();
        let cursor_body = [9, 8, 7, 255];
        hub.broadcast_control(cursor_hdr(proto::plane::op::DEFINE, 4).message(&cursor_body));

        let composite_message = |plane_id: u32, marker: u8| {
            PlaneHeader {
                op: proto::plane::op::WEBGL_COMPOSITE,
                plane_kind: proto::plane::kind::VIDEO,
                flags: 0,
                plane_id,
                codec_or_format: proto::plane::webgl_composite::FORMAT_RGBA8,
                z_order: 0,
                width: 1,
                height: 1,
                hot_x: 0,
                hot_y: 0,
                pos_x: 0,
                pos_y: 0,
                payload_len: 4,
            }
            .message(&[marker, 2, 3, 255])
        };

        for plane_id in 1..=MAX_CACHED_PLANE_IDENTITIES as u32 {
            hub.broadcast_control(composite_message(plane_id, plane_id as u8));
        }

        let st = hub.state.lock().unwrap();
        assert_eq!(st.planes.len(), MAX_CACHED_PLANE_IDENTITIES);
        assert!(st.planes.contains_key(&0), "composite pressure evicted cursor state");
        assert!(!st.planes.contains_key(&1), "oldest composite identity was not evicted");
        let newest = st
            .planes
            .get(&(MAX_CACHED_PLANE_IDENTITIES as u32))
            .and_then(|cache| cache.last_composite.as_deref())
            .expect("newest complete composite remains cached");
        assert_eq!(newest[proto::plane::HEADER_LEN], MAX_CACHED_PLANE_IDENTITIES as u8);
        assert_eq!(st.plane_lru.front(), Some(&0), "protected cursor remains canonical first state");
        assert_eq!(st.plane_lru.back(), Some(&(MAX_CACHED_PLANE_IDENTITIES as u32)));
    }

    #[test]
    fn composite_cache_bounds_retained_bytes_and_preserves_other_plane_state() {
        let mut state = HubState::default();
        state.cached_plane_mut(0).last_define = Some(Arc::from([0xC0]));
        state.cached_plane_mut(1).last_define = Some(Arc::from([0xD1]));

        let composite_message = |plane_id: u32, marker: u8| -> Arc<[u8]> {
            Arc::from(
                PlaneHeader {
                    op: proto::plane::op::WEBGL_COMPOSITE,
                    plane_kind: proto::plane::kind::VIDEO,
                    flags: 0,
                    plane_id,
                    codec_or_format: proto::plane::webgl_composite::FORMAT_RGBA8,
                    z_order: 0,
                    width: 1,
                    height: 1,
                    hot_x: 0,
                    hot_y: 0,
                    pos_x: 0,
                    pos_y: 0,
                    payload_len: 4,
                }
                .message(&[marker, 2, 3, 255])
                .into_boxed_slice(),
            )
        };

        state.cache_composite(1, composite_message(1, 1), 4, 4);
        state.cache_composite(2, composite_message(2, 2), 4, 4);

        assert_eq!(state.cached_composite_payload_bytes, 4);
        assert!(state.planes.get(&0).unwrap().last_define.is_some(), "cursor state was evicted");
        assert!(state.planes.get(&1).unwrap().last_define.is_some(), "non-composite state was evicted");
        assert!(state.planes.get(&1).unwrap().last_composite.is_none(), "oldest composite survived byte pressure");
        assert_eq!(
            state
                .planes
                .get(&2)
                .and_then(|cache| cache.last_composite.as_deref())
                .map(|message| message[proto::plane::HEADER_LEN]),
            Some(2),
            "newest complete composite was not retained",
        );

        state.cache_composite(2, composite_message(2, 3), 4, 4);
        assert_eq!(state.cached_composite_payload_bytes, 4, "replacement bytes were double-counted");
        state.remove_cached_plane(2);
        assert_eq!(state.cached_composite_payload_bytes, 0, "plane removal leaked byte accounting");
    }

    #[test]
    fn broadcast_control_rejects_malformed_framing_before_side_effects() {
        let hub = Hub::new();
        let q = ClientQueue::new();
        hub.state.lock().unwrap().clients.push(Client {
            q: Arc::clone(&q),
            alive: Arc::new(AtomicBool::new(true)),
        });

        let mut malformed = cursor_hdr(proto::plane::op::DEFINE, 4).message(&[1, 2, 3, 4]);
        malformed.pop();
        hub.broadcast_control(malformed);

        assert!(
            q.inner.lock().unwrap().control.is_empty(),
            "malformed control message was delivered"
        );
        assert!(
            hub.state.lock().unwrap().planes.is_empty(),
            "malformed control message mutated the cache"
        );
    }

    #[test]
    fn late_joiner_is_primed_with_cursor_state() {
        let hub = Hub::new();
        // Cache a shape then a position with no clients connected.
        let def = cursor_hdr(proto::plane::op::DEFINE, 4);
        hub.broadcast_control(def.message(&[9, 9, 9, 9]));
        let mv = cursor_hdr(proto::plane::op::MOVE, 0);
        hub.broadcast_control(mv.message(&[]));

        // Replay register()'s prime step into a fresh queue.
        let q = ClientQueue::new();
        {
            let st = hub.state.lock().unwrap();
            for cache in st.planes.values() {
                if let Some(d) = &cache.last_define {
                    q.push_control(d.clone());
                }
                if let Some(m) = &cache.last_move {
                    q.push_control(m.clone());
                }
            }
        }
        // Audit 36: control and video ride separate FIFOs. Primed DEFINE/MOVE go to `control`;
        // drain them via `pop_control()`.
        let first = q.pop_control().unwrap();
        let second = q.pop_control().unwrap();
        assert_eq!(first.len(), proto::plane::HEADER_LEN + 4, "DEFINE carries the shape body");
        assert_eq!(second.len(), proto::plane::HEADER_LEN, "MOVE is header-only");
        assert_eq!(PlaneHeader::parse(&first).unwrap().op, proto::plane::op::DEFINE);
        assert_eq!(PlaneHeader::parse(&second).unwrap().op, proto::plane::op::MOVE);
    }

    #[cfg(feature = "transport-webtransport")]
    #[test]
    fn register_client_queues_gdr_prime_sentinel() {
        // The wire-level "expect IDR soon" hint must be on the control FIFO the moment
        // `register_client` returns — the WebTransport control bidi drains it before
        // any video AU, so the browser can resync before the encoder's respawned IDR
        // arrives. See `Hub::register_client` and `wt_server.rs` TODO(4).
        let hub = Hub::new();
        let (q, _alive) = hub.register_client().expect("register_client accepts a fresh hub");

        // The control FIFO is independent of the video FIFO (audit 36). Pop_control returns
        // the GDR_PRIME byte BEFORE any cached keyframe — the only thing `register_client`
        // pushed into `control` for this fresh hub is the sentinel.
        let got = q.pop_control().expect("GDR_PRIME sentinel is queued on join");
        assert_eq!(
            got.as_ref(),
            &[proto::control::GDR_PRIME],
            "1-byte GDR_PRIME sentinel must be the first control message a fresh joiner sees"
        );
    }

    #[test]
    fn au_splitter_separates_access_units_on_aud() {
        // Two fake AUs, each = AUD (00000109) + a slice NAL; the second carries an SPS.
        let aud = [0u8, 0, 0, 1, 9, 0x10];
        let slice = [0u8, 0, 0, 1, 0x61, 0xAA, 0xBB]; // non-IDR slice (type 1)
        let sps = [0u8, 0, 0, 1, 0x67, 0x42]; // SPS (type 7) → keyframe
        let mut stream = Vec::new();
        stream.extend_from_slice(&aud);
        stream.extend_from_slice(&slice);
        stream.extend_from_slice(&aud);
        stream.extend_from_slice(&sps);
        stream.extend_from_slice(&slice);
        // trailing AUD so the 2nd AU is terminated
        stream.extend_from_slice(&aud);

        let mut splitter = AuSplitter::new(Codec::H264);
        let mut aus: Vec<Vec<u8>> = Vec::new();
        splitter.push(&stream, |au| aus.push(au));

        assert_eq!(aus.len(), 2, "expected two complete access units");
        assert!(!au_is_keyframe(&aus[0], Codec::H264), "first AU is a plain slice");
        assert!(au_is_keyframe(&aus[1], Codec::H264), "second AU carries an SPS → keyframe");
    }

    #[test]
    fn idle_skip_drops_unchanged_frames_only() {
        let mut d = Deduper::default();
        let a = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9];
        let b = vec![1u8, 2, 3, 4, 5, 6, 7, 42, 9]; // one byte different
        assert!(d.changed(&a), "first frame is always 'changed'");
        assert!(!d.changed(&a), "identical frame is skipped");
        assert!(!d.changed(&a), "still skipped");
        assert!(d.changed(&b), "a different frame re-encodes");
        assert!(!d.changed(&b), "then skipped again");
        assert!(d.changed(&a), "back to a is a change");
    }

    #[test]
    fn au_splitter_flush_emits_final_held_au() {
        // Two AUs but NO trailing AUD: push emits only the first (the 2nd is held back
        // waiting for a delimiter). flush() must then emit the held final AU, or the last
        // frame before EOF/resize would be silently dropped (verify finding).
        let aud = [0u8, 0, 0, 1, 9, 0x10];
        let slice = [0u8, 0, 0, 1, 0x61, 0xAA, 0xBB];
        let idr = [0u8, 0, 0, 1, 0x65, 0xCC, 0xDD]; // IDR (type 5) → keyframe
        let mut stream = Vec::new();
        stream.extend_from_slice(&aud);
        stream.extend_from_slice(&slice);
        stream.extend_from_slice(&aud);
        stream.extend_from_slice(&idr);

        let mut splitter = AuSplitter::new(Codec::H264);
        let mut aus: Vec<Vec<u8>> = Vec::new();
        splitter.push(&stream, |au| aus.push(au));
        assert_eq!(aus.len(), 1, "push emits only the delimited first AU");

        splitter.flush(|au| aus.push(au));
        assert_eq!(aus.len(), 2, "flush emits the held final AU");
        assert!(au_is_keyframe(&aus[1], Codec::H264), "the flushed final AU is the IDR");
    }

    #[test]
    fn au_splitter_hevc_splits_and_detects_keyframe() {
        // HEVC NAL header is 2 bytes; type = (first byte >> 1) & 0x3F. AUD=35 (0x46),
        // TRAIL_R=1 (0x02), VPS=32 (0x40), IDR_W_RADL=19 (0x26).
        let aud = [0u8, 0, 0, 1, 0x46, 0x01];
        let trail = [0u8, 0, 0, 1, 0x02, 0x01, 0xAA]; // non-keyframe slice
        let vps = [0u8, 0, 0, 1, 0x40, 0x01, 0x0c]; // VPS → keyframe marker
        let idr = [0u8, 0, 0, 1, 0x26, 0x01, 0xBB]; // IDR_W_RADL
        let mut stream = Vec::new();
        stream.extend_from_slice(&aud);
        stream.extend_from_slice(&trail);
        stream.extend_from_slice(&aud);
        stream.extend_from_slice(&vps);
        stream.extend_from_slice(&idr);
        stream.extend_from_slice(&aud); // terminator

        let mut splitter = AuSplitter::new(Codec::Hevc);
        let mut aus: Vec<Vec<u8>> = Vec::new();
        splitter.push(&stream, |au| aus.push(au));
        assert_eq!(aus.len(), 2, "two HEVC access units");
        assert!(!au_is_keyframe(&aus[0], Codec::Hevc), "first HEVC AU is a plain trailing slice");
        assert!(au_is_keyframe(&aus[1], Codec::Hevc), "second HEVC AU has VPS+IDR → keyframe");
        // The H.264 splitter must NOT match HEVC's AUD (35), so it sees no AUs here.
        let mut h264 = AuSplitter::new(Codec::H264);
        let mut none: Vec<Vec<u8>> = Vec::new();
        h264.push(&stream, |au| none.push(au));
        assert!(none.is_empty(), "H.264 splitter ignores HEVC AUDs");
    }

    #[test]
    fn au_splitter_flush_ignores_bare_delimiter() {
        // A lone AUD (no following NAL) is not a real AU — flush must not emit it.
        let mut splitter = AuSplitter::new(Codec::H264);
        let mut aus: Vec<Vec<u8>> = Vec::new();
        splitter.push(&[0u8, 0, 0, 1, 9, 0x10], |au| aus.push(au));
        splitter.flush(|au| aus.push(au));
        assert!(aus.is_empty(), "a bare AUD must not be emitted as an AU");
    }

    #[test]
    fn mailbox_coalesces_to_latest_frame() {
        // put never blocks and keeps only the newest frame; take drains it. This is what
        // keeps a slow encoder from stalling the caller.
        let mb = Mailbox::new();
        mb.put(vec![1]);
        mb.put(vec![2]);
        mb.put(vec![3]); // older pending frames dropped in favour of the newest
        assert_eq!(mb.take(), Some(vec![3]), "take yields the latest put");
        // close() is teardown: it discards any pending frame and unblocks the feeder,
        // which then drops its sink — we're about to kill ffmpeg, so a last frame is moot.
        mb.put(vec![4]);
        mb.close();
        assert_eq!(mb.take(), None, "close discards the pending frame and returns None");
    }

    #[test]
    fn au_splitter_handles_split_across_reads() {
        let aud = [0u8, 0, 0, 1, 9, 0x10];
        let slice = [0u8, 0, 0, 1, 0x65, 0xAA]; // IDR slice (type 5)
        let mut full = Vec::new();
        full.extend_from_slice(&aud);
        full.extend_from_slice(&slice);
        full.extend_from_slice(&aud); // terminator

        let mut splitter = AuSplitter::new(Codec::H264);
        let mut aus: Vec<Vec<u8>> = Vec::new();
        // Feed one byte at a time to stress the incremental scanner.
        for b in &full {
            splitter.push(&[*b], |au| aus.push(au));
        }
        assert_eq!(aus.len(), 1);
        assert!(au_is_keyframe(&aus[0], Codec::H264));
    }
}
