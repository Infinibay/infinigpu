#[cfg(feature = "tls")]
pub mod tls;
pub mod cuda_rpc;
pub mod vk_rpc;

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::io::{self, Read, Write};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

pub const FRAME_MAGIC: [u8; 4] = *b"IGPU";
pub const PROTOCOL_VERSION: u8 = 1;
pub const HEADER_LEN: usize = 16;
pub const MAX_PAYLOAD_LEN: usize = 64 * 1024 * 1024; // 64 MiB
pub const PRE_AUTH_MAX_PAYLOAD_LEN: usize = 16 * 1024; // 16 KiB
pub const MAX_USB_SLOTS: usize = 4;
pub const MAX_CLIPBOARD_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
const INCREMENTAL_READ_THRESHOLD: usize = 64 * 1024; // 64 KiB

type HmacSha256 = Hmac<Sha256>;

/// Writes `head` followed by `tail` in as few `write_vectored` syscalls as possible,
/// avoiding split TCP segments on `TCP_NODELAY` sockets without copying into a scratch buffer.
fn write_all_two<W: Write>(w: &mut W, mut head: &[u8], mut tail: &[u8]) -> io::Result<()> {
    while !head.is_empty() && !tail.is_empty() {
        let bufs = [io::IoSlice::new(head), io::IoSlice::new(tail)];
        match w.write_vectored(&bufs) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole vectored frame",
                ));
            }
            Ok(n) => {
                if n >= head.len() {
                    let rem = n - head.len();
                    head = &[];
                    tail = &tail[rem..];
                } else {
                    head = &head[n..];
                }
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    if !head.is_empty() {
        w.write_all(head)?;
    }
    if !tail.is_empty() {
        w.write_all(tail)?;
    }
    w.flush()
}

#[derive(Debug, Error)]
pub enum ProtoError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid frame magic")]
    InvalidMagic,
    #[error("unsupported protocol version: {0}")]
    UnsupportedVersion(u8),
    #[error("unknown message type: 0x{0:02x}")]
    UnknownMsgType(u8),
    #[error("payload too large: {0} bytes")]
    PayloadTooLarge(usize),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("invalid URI: {0}")]
    InvalidUri(String),
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsgType {
    AuthHello = 0x01,
    AuthAck = 0x02,
    VideoFrame = 0x10,
    AudioPacket = 0x11,
    CursorShape = 0x12,
    ClipboardUpdate = 0x13,
    ClipboardData = 0x14,
    MonitorLayout = 0x15,
    InputEvent = 0x20,
    AudioInPacket = 0x21,
    BitrateFeedback = 0x22,
    GpuRpcRequest = 0x30,
    GpuRpcResponse = 0x31,
    VramReclaimRequest = 0x32,
    VramReclaimAck = 0x33,
    GpuVkBinReq = 0x34,
    GpuVkBinResp = 0x35,
    CudaRpcReq = 0x36,
    CudaRpcResp = 0x37,
    Ping = 0x40,
    Pong = 0x41,
    FileTransferStart = 0x50,
    FileTransferChunk = 0x51,
    FileTransferEnd = 0x52,
    FileTransferAck = 0x53,
    FileTransferCancel = 0x54,
    UsbRedirControl = 0x60,
    UsbRedirData = 0x61,
}

impl TryFrom<u8> for MsgType {
    type Error = ProtoError;

    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0x01 => Ok(Self::AuthHello),
            0x02 => Ok(Self::AuthAck),
            0x10 => Ok(Self::VideoFrame),
            0x11 => Ok(Self::AudioPacket),
            0x12 => Ok(Self::CursorShape),
            0x13 => Ok(Self::ClipboardUpdate),
            0x14 => Ok(Self::ClipboardData),
            0x15 => Ok(Self::MonitorLayout),
            0x20 => Ok(Self::InputEvent),
            0x21 => Ok(Self::AudioInPacket),
            0x22 => Ok(Self::BitrateFeedback),
            0x30 => Ok(Self::GpuRpcRequest),
            0x31 => Ok(Self::GpuRpcResponse),
            0x32 => Ok(Self::VramReclaimRequest),
            0x33 => Ok(Self::VramReclaimAck),
            0x34 => Ok(Self::GpuVkBinReq),
            0x35 => Ok(Self::GpuVkBinResp),
            0x36 => Ok(Self::CudaRpcReq),
            0x37 => Ok(Self::CudaRpcResp),
            0x40 => Ok(Self::Ping),
            0x41 => Ok(Self::Pong),
            0x50 => Ok(Self::FileTransferStart),
            0x51 => Ok(Self::FileTransferChunk),
            0x52 => Ok(Self::FileTransferEnd),
            0x53 => Ok(Self::FileTransferAck),
            0x54 => Ok(Self::FileTransferCancel),
            0x60 => Ok(Self::UsbRedirControl),
            0x61 => Ok(Self::UsbRedirData),
            other => Err(ProtoError::UnknownMsgType(other)),
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VideoCodec {
    H264 = 0,
    Hevc = 1,
    RawBgra = 2,
    Av1 = 3,
}

impl TryFrom<u8> for VideoCodec {
    type Error = ProtoError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::H264),
            1 => Ok(Self::Hevc),
            2 => Ok(Self::RawBgra),
            3 => Ok(Self::Av1),
            other => Err(ProtoError::UnknownMsgType(other)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientKind {
    Viewer,
    GuestIcd,
    GuestAgent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthHello {
    pub ticket: String,
    pub client_kind: ClientKind,
    pub vm_id: String,
    #[serde(default)]
    pub preferred_gpu: Option<u32>,
    #[serde(default)]
    pub preferred_codec: Option<VideoCodec>,
    #[serde(default)]
    pub width: Option<u16>,
    #[serde(default)]
    pub height: Option<u16>,
    #[serde(default)]
    pub fps: Option<u16>,
    #[serde(default)]
    pub vram_min_mb: Option<u64>,
    #[serde(default)]
    pub vram_max_mb: Option<u64>,
    /// Opaque reconnect token previously issued in `AuthAck.session_token`.
    /// When present, allows reconnecting to the same VM after the single-use `ticket` was consumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthAck {
    pub ok: bool,
    pub session_id: String,
    pub gpu_index: u32,
    pub gpu_name: String,
    pub render_node: String,
    pub vram_quota_mb: u64,
    #[serde(default)]
    pub vram_min_mb: u64,
    #[serde(default)]
    pub vram_max_mb: u64,
    #[serde(default)]
    pub vram_current_mb: u64,
    pub codec: VideoCodec,
    pub width: u16,
    pub height: u16,
    pub fps: u16,
    #[serde(default)]
    pub error: Option<String>,
    /// Opaque token valid only for reconnecting the same client/VM after transient TCP drops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_token: Option<String>,
}

/// Host -> VM message requesting cooperative VRAM balloon deflate back toward `min_mb`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VramReclaimRequest {
    pub context_id: u64,
    pub current_mb: u64,
    pub target_mb: u64,
    pub reclaim_mb: u64,
    pub urgency: u8,
}

/// VM -> Host acknowledgement confirming released VRAM and new current limit.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VramReclaimAck {
    pub context_id: u64,
    pub released_mb: u64,
    pub new_current_mb: u64,
}

#[derive(Debug, Clone)]
pub struct VideoFramePacket {
    pub frame_id: u64,
    pub timestamp_us: u64,
    pub encode_us: u32,
    pub width: u16,
    pub height: u16,
    pub codec: VideoCodec,
    pub is_keyframe: bool,
    pub data: Vec<u8>,
}

struct VideoFrameMeta {
    frame_id: u64,
    timestamp_us: u64,
    encode_us: u32,
    width: u16,
    height: u16,
    codec: VideoCodec,
    is_keyframe: bool,
}

impl VideoFramePacket {
    pub const META_LEN: usize = 26;

    /// Encodes the 16-byte `Frame` header followed by the 26-byte `VideoFramePacket`
    /// metadata header into a fixed stack buffer so callers can stream the payload
    /// with zero extra allocation via vectored I/O.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_framed_header(
        seq: u32,
        frame_id: u64,
        timestamp_us: u64,
        encode_us: u32,
        width: u16,
        height: u16,
        codec: VideoCodec,
        is_keyframe: bool,
        data_len: usize,
    ) -> Result<[u8; HEADER_LEN + Self::META_LEN], ProtoError> {
        let payload_len = Self::META_LEN.saturating_add(data_len);
        if payload_len > MAX_PAYLOAD_LEN {
            return Err(ProtoError::PayloadTooLarge(payload_len));
        }
        let mut hdr = [0u8; HEADER_LEN + Self::META_LEN];
        hdr[0..4].copy_from_slice(&FRAME_MAGIC);
        hdr[4] = PROTOCOL_VERSION;
        hdr[5] = MsgType::VideoFrame as u8;
        hdr[6..8].copy_from_slice(&0u16.to_le_bytes());
        hdr[8..12].copy_from_slice(&(payload_len as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&seq.to_le_bytes());
        let m = &mut hdr[HEADER_LEN..];
        m[0..8].copy_from_slice(&frame_id.to_le_bytes());
        m[8..16].copy_from_slice(&timestamp_us.to_le_bytes());
        m[16..20].copy_from_slice(&encode_us.to_le_bytes());
        m[20..22].copy_from_slice(&width.to_le_bytes());
        m[22..24].copy_from_slice(&height.to_le_bytes());
        m[24] = codec as u8;
        m[25] = if is_keyframe { 1 } else { 0 };
        Ok(hdr)
    }

    /// Writes a framed `VideoFrame` packet directly to `w` using vectored I/O
    /// without allocating or copying the encoded bitstream.
    #[allow(clippy::too_many_arguments)]
    pub fn write_framed_to<W: Write>(
        w: &mut W,
        seq: u32,
        frame_id: u64,
        timestamp_us: u64,
        encode_us: u32,
        width: u16,
        height: u16,
        codec: VideoCodec,
        is_keyframe: bool,
        data: &[u8],
    ) -> Result<(), ProtoError> {
        let hdr = Self::encode_framed_header(
            seq,
            frame_id,
            timestamp_us,
            encode_us,
            width,
            height,
            codec,
            is_keyframe,
            data.len(),
        )?;
        write_all_two(w, &hdr, data)?;
        Ok(())
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(Self::META_LEN + self.data.len());
        buf.extend_from_slice(&self.frame_id.to_le_bytes());
        buf.extend_from_slice(&self.timestamp_us.to_le_bytes());
        buf.extend_from_slice(&self.encode_us.to_le_bytes());
        buf.extend_from_slice(&self.width.to_le_bytes());
        buf.extend_from_slice(&self.height.to_le_bytes());
        buf.push(self.codec as u8);
        buf.push(if self.is_keyframe { 1 } else { 0 });
        buf.extend_from_slice(&self.data);
        buf
    }

    fn parse_meta(bytes: &[u8]) -> Result<VideoFrameMeta, ProtoError> {
        if bytes.len() < Self::META_LEN {
            return Err(ProtoError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated video frame packet",
            )));
        }
        let frame_id = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let timestamp_us = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let encode_us = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let width = u16::from_le_bytes([bytes[20], bytes[21]]);
        let height = u16::from_le_bytes([bytes[22], bytes[23]]);
        let codec = VideoCodec::try_from(bytes[24])?;
        let is_keyframe = (bytes[25] & 1) != 0;
        Ok(VideoFrameMeta {
            frame_id,
            timestamp_us,
            encode_us,
            width,
            height,
            codec,
            is_keyframe,
        })
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let meta = Self::parse_meta(bytes)?;
        let data = bytes[Self::META_LEN..].to_vec();
        Ok(Self {
            frame_id: meta.frame_id,
            timestamp_us: meta.timestamp_us,
            encode_us: meta.encode_us,
            width: meta.width,
            height: meta.height,
            codec: meta.codec,
            is_keyframe: meta.is_keyframe,
            data,
        })
    }

    /// Decodes a `VideoFramePacket` from an owned buffer without cloning the payload.
    /// Removes the 26-byte metadata prefix in place via `Vec::drain`.
    pub fn decode_owned(mut bytes: Vec<u8>) -> Result<Self, ProtoError> {
        let meta = Self::parse_meta(&bytes)?;
        bytes.drain(..Self::META_LEN);
        Ok(Self {
            frame_id: meta.frame_id,
            timestamp_us: meta.timestamp_us,
            encode_us: meta.encode_us,
            width: meta.width,
            height: meta.height,
            codec: meta.codec,
            is_keyframe: meta.is_keyframe,
            data: bytes,
        })
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioCodec {
    PcmS16Le = 0,
    Opus = 1,
}

impl TryFrom<u8> for AudioCodec {
    type Error = ProtoError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::PcmS16Le),
            1 => Ok(Self::Opus),
            other => Err(ProtoError::UnknownMsgType(other)),
        }
    }
}

/// Compact binary audio packet for `MsgType::AudioPacket` (0x11).
///
/// Layout (16-byte header + payload):
/// - `[0]`      codec (`0` = PcmS16Le, `1` = Opus)
/// - `[1]`      channels (`1` = mono, `2` = stereo)
/// - `[2..4]`   flags (reserved, 0)
/// - `[4..8]`   sample_rate (u32 LE, e.g. 44100 or 48000)
/// - `[8..16]`  timestamp_us (u64 LE)
/// - `[16..]`   encoded audio bytes (interleaved i16 LE PCM or Opus packet)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioPacket {
    pub codec: AudioCodec,
    pub channels: u8,
    pub sample_rate: u32,
    pub timestamp_us: u64,
    pub data: Vec<u8>,
}

impl AudioPacket {
    pub const META_LEN: usize = 16;

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::META_LEN + self.data.len());
        out.push(self.codec as u8);
        out.push(self.channels);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        out.extend_from_slice(&self.timestamp_us.to_le_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    fn parse_meta(bytes: &[u8]) -> Result<(AudioCodec, u8, u32, u64), ProtoError> {
        if bytes.len() < Self::META_LEN {
            return Err(ProtoError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated audio packet",
            )));
        }
        let codec = AudioCodec::try_from(bytes[0])?;
        let channels = bytes[1];
        let sample_rate = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let timestamp_us = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        Ok((codec, channels, sample_rate, timestamp_us))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let (codec, channels, sample_rate, timestamp_us) = Self::parse_meta(bytes)?;
        Ok(Self {
            codec,
            channels,
            sample_rate,
            timestamp_us,
            data: bytes[Self::META_LEN..].to_vec(),
        })
    }

    pub fn decode_owned(mut bytes: Vec<u8>) -> Result<Self, ProtoError> {
        let (codec, channels, sample_rate, timestamp_us) = Self::parse_meta(&bytes)?;
        bytes.drain(..Self::META_LEN);
        Ok(Self {
            codec,
            channels,
            sample_rate,
            timestamp_us,
            data: bytes,
        })
    }
}

/// Maximum cursor dimension accepted over the wire (256x256 RGBA = 256 KiB).
pub const MAX_CURSOR_DIM: u16 = 256;

/// Compact binary cursor shape packet for `MsgType::CursorShape` (0x12).
///
/// Layout (12-byte header + straight RGBA8888 pixels):
/// - `[0..2]`   width (u16 LE)
/// - `[2..4]`   height (u16 LE)
/// - `[4..6]`   hotspot_x (u16 LE)
/// - `[6..8]`   hotspot_y (u16 LE)
/// - `[8..12]`  flags (u32 LE; bit 0 = visible)
/// - `[12..]`   RGBA8888 pixel data (`width * height * 4` bytes)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CursorShapePacket {
    pub width: u16,
    pub height: u16,
    pub hotspot_x: u16,
    pub hotspot_y: u16,
    pub visible: bool,
    pub rgba: Vec<u8>,
}

impl CursorShapePacket {
    pub const META_LEN: usize = 12;

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::META_LEN + self.rgba.len());
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.extend_from_slice(&self.hotspot_x.to_le_bytes());
        out.extend_from_slice(&self.hotspot_y.to_le_bytes());
        let flags: u32 = if self.visible { 1 } else { 0 };
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&self.rgba);
        out
    }

    fn parse_meta(bytes: &[u8]) -> Result<(u16, u16, u16, u16, bool), ProtoError> {
        if bytes.len() < Self::META_LEN {
            return Err(ProtoError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated cursor shape packet",
            )));
        }
        let width = u16::from_le_bytes(bytes[0..2].try_into().unwrap());
        let height = u16::from_le_bytes(bytes[2..4].try_into().unwrap());
        let hotspot_x = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
        let hotspot_y = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
        let flags = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let visible = (flags & 1) != 0;

        if width > MAX_CURSOR_DIM || height > MAX_CURSOR_DIM {
            return Err(ProtoError::PayloadTooLarge(
                (width as usize) * (height as usize) * 4,
            ));
        }
        let expected = (width as usize) * (height as usize) * 4;
        if bytes.len() - Self::META_LEN != expected {
            return Err(ProtoError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                "cursor RGBA payload length mismatch",
            )));
        }
        Ok((width, height, hotspot_x, hotspot_y, visible))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let (width, height, hotspot_x, hotspot_y, visible) = Self::parse_meta(bytes)?;
        Ok(Self {
            width,
            height,
            hotspot_x,
            hotspot_y,
            visible,
            rgba: bytes[Self::META_LEN..].to_vec(),
        })
    }

    pub fn decode_owned(mut bytes: Vec<u8>) -> Result<Self, ProtoError> {
        let (width, height, hotspot_x, hotspot_y, visible) = Self::parse_meta(&bytes)?;
        bytes.drain(..Self::META_LEN);
        Ok(Self {
            width,
            height,
            hotspot_x,
            hotspot_y,
            visible,
            rgba: bytes,
        })
    }
}

/// Compact binary rich clipboard payload for `MsgType::ClipboardData` (0x14).
///
/// Layout:
/// - `[0..2]`            `mime_len` (`u16` LE)
/// - `[2..2+mime_len]`   UTF-8 MIME type (e.g. `"text/plain"`, `"image/png"`)
/// - `[2+mime_len..]`    raw clipboard bytes (at most [`MAX_CLIPBOARD_BYTES`])
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardPayload {
    pub mime: String,
    pub data: Vec<u8>,
}

impl ClipboardPayload {
    pub fn encode(&self) -> Result<Vec<u8>, ProtoError> {
        if self.mime.len() > u16::MAX as usize {
            return Err(ProtoError::PayloadTooLarge(self.mime.len()));
        }
        if self.data.len() > MAX_CLIPBOARD_BYTES {
            return Err(ProtoError::PayloadTooLarge(self.data.len()));
        }
        let mut out = Vec::with_capacity(2 + self.mime.len() + self.data.len());
        out.extend_from_slice(&(self.mime.len() as u16).to_le_bytes());
        out.extend_from_slice(self.mime.as_bytes());
        out.extend_from_slice(&self.data);
        Ok(out)
    }

    fn parse_header(bytes: &[u8]) -> Result<(String, usize), ProtoError> {
        if bytes.len() < 2 {
            return Err(ProtoError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated clipboard payload header",
            )));
        }
        let mime_len = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
        let data_offset = 2 + mime_len;
        if bytes.len() < data_offset {
            return Err(ProtoError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated clipboard mime type",
            )));
        }
        let data_len = bytes.len() - data_offset;
        if data_len > MAX_CLIPBOARD_BYTES {
            return Err(ProtoError::PayloadTooLarge(data_len));
        }
        let mime = std::str::from_utf8(&bytes[2..data_offset])
            .map_err(|_| ProtoError::Io(io::Error::new(io::ErrorKind::InvalidData, "invalid clipboard mime UTF-8")))?
            .to_owned();
        Ok((mime, data_offset))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let (mime, data_offset) = Self::parse_header(bytes)?;
        Ok(Self {
            mime,
            data: bytes[data_offset..].to_vec(),
        })
    }

    pub fn decode_owned(mut bytes: Vec<u8>) -> Result<Self, ProtoError> {
        let (mime, data_offset) = Self::parse_header(&bytes)?;
        bytes.drain(..data_offset);
        Ok(Self { mime, data: bytes })
    }
}

/// Single monitor descriptor in `MonitorLayoutMsg`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MonitorInfo {
    pub id: u8,
    pub name: String,
    pub width: u16,
    pub height: u16,
    pub x: i32,
    pub y: i32,
    pub primary: bool,
}

/// Host -> Client JSON payload for `MsgType::MonitorLayout` (0x15).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MonitorLayoutMsg {
    pub monitors: Vec<MonitorInfo>,
}

/// Client -> Host JSON payload for `MsgType::BitrateFeedback` (0x22).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitrateFeedback {
    pub target_kbps: u32,
    pub dropped_frames: u32,
    pub rtt_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputEvent {
    MouseMove { x: i32, y: i32, absolute: bool },
    MouseButton { button: u8, pressed: bool },
    MouseWheel { dx: i16, dy: i16 },
    Key { scancode: u32, pressed: bool },
    Clipboard { text: String },
    Resize { width: u16, height: u16 },
    SelectDisplay { display_id: u8 },
    Stylus {
        x: i32,
        y: i32,
        pressure: f32,
        tilt_x: f32,
        tilt_y: f32,
        buttons: u32,
        in_range: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicalDeviceInfo {
    pub gpu_index: u32,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub driver_version: u32,
    pub device_type: u32,
    pub vram_total_mb: u64,
    pub vram_quota_mb: u64,
    pub pci_bus: String,
    pub render_node: String,
    pub supports_vulkan: bool,
    pub supports_opengl_zink: bool,
    pub supports_directx_dxvk: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum GpuRpcRequest {
    EnumeratePhysicalDevices,
    CreateContext {
        gpu_index: u32,
        vram_quota_mb: Option<u64>,
        #[serde(default)]
        vram_min_mb: Option<u64>,
        #[serde(default)]
        vram_max_mb: Option<u64>,
    },
    DestroyContext {
        context_id: u64,
    },
    RequestVram {
        context_id: u64,
        target_mb: u64,
    },
    ReleaseVram {
        context_id: u64,
        target_mb: u64,
    },
    AllocateBuffer {
        context_id: u64,
        size_bytes: u64,
        usage: u32,
    },
    FreeBuffer {
        context_id: u64,
        buffer_id: u64,
    },
    UploadBuffer {
        context_id: u64,
        buffer_id: u64,
        offset: u64,
        data: Vec<u8>,
    },
    ReadBuffer {
        context_id: u64,
        buffer_id: u64,
        offset: u64,
        size: u64,
    },
    /// Executes a real GPU vector/compute workload on the host Vulkan physical device
    /// (used to validate real hardware execution on RTX A5000 from Linux/Windows guests).
    RunComputeVerify {
        context_id: u64,
        elements: u32,
        multiplier: f32,
    },
    /// Renders a GPU frame for the VM and feeds the host NVENC streamer.
    PresentFrame {
        context_id: u64,
        width: u16,
        height: u16,
        frame_index: u64,
    },
    GetTelemetry,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuTelemetryEntry {
    pub gpu_index: u32,
    pub name: String,
    pub pci_bus: String,
    pub render_node: String,
    pub vram_total_mb: u64,
    pub vram_used_mb: u64,
    #[serde(default)]
    pub vram_usable_mb: u64,
    #[serde(default)]
    pub vram_reserved_min_mb: u64,
    #[serde(default)]
    pub vram_allocated_current_mb: u64,
    #[serde(default)]
    pub vram_burst_free_mb: u64,
    pub utilization_pct: u32,
    pub temperature_c: u32,
    pub active_vms: u32,
    pub max_vms: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum GpuRpcResponse {
    Devices {
        devices: Vec<PhysicalDeviceInfo>,
        exec_us: u32,
    },
    ContextCreated {
        context_id: u64,
        gpu_index: u32,
        gpu_name: String,
        vram_quota_mb: u64,
        exec_us: u32,
    },
    BufferAllocated {
        buffer_id: u64,
        size_bytes: u64,
        exec_us: u32,
    },
    BufferData {
        data: Vec<u8>,
        exec_us: u32,
    },
    ComputeVerified {
        gpu_name: String,
        elements: u32,
        checksum: f64,
        hardware_vulkan: bool,
        exec_us: u32,
    },
    FramePresented {
        frame_id: u64,
        encode_us: u32,
        encoded_bytes: usize,
    },
    Telemetry {
        gpus: Vec<GpuTelemetryEntry>,
    },
    VramAdjusted {
        context_id: u64,
        min_mb: u64,
        max_mb: u64,
        current_mb: u64,
        granted_mb: u64,
        reclaimed_from_peers_mb: u64,
        reason: String,
    },
    Ok {
        exec_us: u32,
    },
    Error {
        vk_result: i32,
        message: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PingPong {
    pub client_ts_us: u64,
    pub server_ts_us: u64,
}

/// Client -> Host JSON payload for `MsgType::FileTransferStart` (0x50).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileTransferStart {
    pub transfer_id: u32,
    pub rel_path: String,
    pub total_bytes: u64,
    #[serde(default)]
    pub delete: bool,
}

/// Client -> Host JSON payload for `MsgType::FileTransferEnd` (0x52).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileTransferEnd {
    pub transfer_id: u32,
}

/// Host -> Client JSON payload for `MsgType::FileTransferAck` (0x53).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileTransferAck {
    pub transfer_id: u32,
    pub ok: bool,
    pub message: String,
    #[serde(default)]
    pub guest_path: Option<String>,
}

/// Client -> Host JSON payload for `MsgType::FileTransferCancel` (0x54).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileTransferCancel {
    pub transfer_id: u32,
}

/// Binary payload helper for `MsgType::FileTransferChunk` (0x51):
/// `[4-byte LE transfer_id][raw chunk bytes]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileTransferChunkPacket {
    pub transfer_id: u32,
    pub data: Vec<u8>,
}

impl FileTransferChunkPacket {
    pub const META_LEN: usize = 4;

    pub fn encode(&self) -> Vec<u8> {
        encode_file_transfer_chunk(self.transfer_id, &self.data)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let (transfer_id, data) = decode_file_transfer_chunk(bytes)?;
        Ok(Self {
            transfer_id,
            data: data.to_vec(),
        })
    }

    pub fn decode_owned(mut bytes: Vec<u8>) -> Result<Self, ProtoError> {
        let (transfer_id, _) = decode_file_transfer_chunk(&bytes)?;
        bytes.drain(..Self::META_LEN);
        Ok(Self {
            transfer_id,
            data: bytes,
        })
    }
}

pub fn encode_file_transfer_chunk(transfer_id: u32, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + data.len());
    out.extend_from_slice(&transfer_id.to_le_bytes());
    out.extend_from_slice(data);
    out
}

pub fn decode_file_transfer_chunk(bytes: &[u8]) -> Result<(u32, &[u8]), ProtoError> {
    if bytes.len() < 4 {
        return Err(ProtoError::Io(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated file transfer chunk",
        )));
    }
    let transfer_id = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    Ok((transfer_id, &bytes[4..]))
}

/// Control action for `MsgType::UsbRedirControl` (0x60).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsbRedirAction {
    Attach,
    Detach,
    Ack,
    Error,
}

/// Bidirectional JSON payload for `MsgType::UsbRedirControl` (0x60).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsbRedirControl {
    pub slot: u8,
    pub action: UsbRedirAction,
    #[serde(default)]
    pub vendor_id: Option<u16>,
    #[serde(default)]
    pub product_id: Option<u16>,
    #[serde(default)]
    pub label: Option<String>,
}

/// Binary payload helper for `MsgType::UsbRedirData` (0x61):
/// `[1-byte slot][raw usbredir bytes]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsbRedirDataPacket {
    pub slot: u8,
    pub data: Vec<u8>,
}

impl UsbRedirDataPacket {
    pub const META_LEN: usize = 1;

    pub fn encode(&self) -> Vec<u8> {
        encode_usb_redir_data(self.slot, &self.data)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let (slot, data) = decode_usb_redir_data(bytes)?;
        Ok(Self {
            slot,
            data: data.to_vec(),
        })
    }

    pub fn decode_owned(mut bytes: Vec<u8>) -> Result<Self, ProtoError> {
        let (slot, _) = decode_usb_redir_data(&bytes)?;
        bytes.drain(..Self::META_LEN);
        Ok(Self { slot, data: bytes })
    }
}

pub fn encode_usb_redir_data(slot: u8, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + data.len());
    out.push(slot);
    out.extend_from_slice(data);
    out
}

pub fn decode_usb_redir_data(bytes: &[u8]) -> Result<(u8, &[u8]), ProtoError> {
    if bytes.is_empty() {
        return Err(ProtoError::Io(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated usbredir data packet",
        )));
    }
    Ok((bytes[0], &bytes[1..]))
}

#[derive(Debug, Clone)]
pub struct Frame {
    pub msg_type: MsgType,
    pub flags: u16,
    pub seq: u32,
    pub payload: Vec<u8>,
}

impl Frame {
    pub fn new(msg_type: MsgType, seq: u32, payload: Vec<u8>) -> Self {
        Self {
            msg_type,
            flags: 0,
            seq,
            payload,
        }
    }

    pub fn json<T: Serialize>(msg_type: MsgType, seq: u32, value: &T) -> Result<Self, ProtoError> {
        Ok(Self::new(msg_type, seq, serde_json::to_vec(value)?))
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<(), ProtoError> {
        if self.payload.len() > MAX_PAYLOAD_LEN {
            return Err(ProtoError::PayloadTooLarge(self.payload.len()));
        }
        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..4].copy_from_slice(&FRAME_MAGIC);
        hdr[4] = PROTOCOL_VERSION;
        hdr[5] = self.msg_type as u8;
        hdr[6..8].copy_from_slice(&self.flags.to_le_bytes());
        hdr[8..12].copy_from_slice(&(self.payload.len() as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&self.seq.to_le_bytes());
        write_all_two(w, &hdr, &self.payload)?;
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Self, ProtoError> {
        Self::read_from_limited(r, MAX_PAYLOAD_LEN)
    }

    /// Reads a frame enforcing `max_payload` (capped at `MAX_PAYLOAD_LEN`) before allocating.
    /// Payloads larger than `INCREMENTAL_READ_THRESHOLD` are read incrementally via `Read::take`
    /// so a malicious header claiming up to 64 MiB without sending data cannot trigger an upfront
    /// multi-megabyte allocation.
    pub fn read_from_limited<R: Read>(reader: &mut R, max_payload: usize) -> Result<Self, ProtoError> {
        let mut hdr = [0u8; HEADER_LEN];
        reader.read_exact(&mut hdr)?;
        if hdr[0..4] != FRAME_MAGIC {
            return Err(ProtoError::InvalidMagic);
        }
        let version = hdr[4];
        if version != PROTOCOL_VERSION {
            return Err(ProtoError::UnsupportedVersion(version));
        }
        let msg_type = MsgType::try_from(hdr[5])?;
        let flags = u16::from_le_bytes([hdr[6], hdr[7]]);
        let payload_len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let effective_max = max_payload.min(MAX_PAYLOAD_LEN);
        if payload_len > effective_max {
            return Err(ProtoError::PayloadTooLarge(payload_len));
        }
        let seq = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        let payload = if payload_len == 0 {
            Vec::new()
        } else if payload_len <= INCREMENTAL_READ_THRESHOLD {
            let mut buf = vec![0u8; payload_len];
            reader.read_exact(&mut buf)?;
            buf
        } else {
            let mut buf = Vec::with_capacity(INCREMENTAL_READ_THRESHOLD);
            reader
                .by_ref()
                .take(payload_len as u64)
                .read_to_end(&mut buf)?;
            if buf.len() != payload_len {
                return Err(ProtoError::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated frame payload",
                )));
            }
            buf
        };
        Ok(Self {
            msg_type,
            flags,
            seq,
            payload,
        })
    }
}

pub fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

/// Authorized client scope carried by a signed ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TicketScope {
    Viewer,
    Guest,
    GuestIcd,
    GuestAgent,
}

impl TicketScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Viewer => "viewer",
            Self::Guest => "guest",
            Self::GuestIcd => "guest_icd",
            Self::GuestAgent => "guest_agent",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "viewer" => Some(Self::Viewer),
            "guest" => Some(Self::Guest),
            "guest_icd" => Some(Self::GuestIcd),
            "guest_agent" => Some(Self::GuestAgent),
            _ => None,
        }
    }

    /// Returns `true` iff this ticket scope authorizes the requested [`ClientKind`].
    /// A `"viewer"` ticket can NEVER authorize `GuestIcd` or `GuestAgent`, and vice versa.
    pub fn allows(self, kind: ClientKind) -> bool {
        matches!(
            (self, kind),
            (Self::Viewer, ClientKind::Viewer)
                | (Self::Guest, ClientKind::GuestIcd | ClientKind::GuestAgent)
                | (Self::GuestIcd, ClientKind::GuestIcd)
                | (Self::GuestAgent, ClientKind::GuestAgent)
        )
    }
}

pub fn sign_ticket(secret: &str, vm_id: &str, expires_unix_s: u64) -> String {
    let body = format!("{vm_id}.{expires_unix_s}");
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).expect("HMAC key");
    mac.update(body.as_bytes());
    let sig = hex::encode(mac.finalize().into_bytes());
    format!("{body}.{sig}")
}

/// Signs a native ticket bound to a specific [`TicketScope`].
/// Format: `<vm_id>.<expires_unix_s>.<scope>.<hex(hmac_sha256)>`.
pub fn sign_ticket_with_scope(
    secret: &str,
    vm_id: &str,
    expires_unix_s: u64,
    scope: TicketScope,
) -> String {
    let body = format!("{vm_id}.{expires_unix_s}.{}", scope.as_str());
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).expect("HMAC key");
    mac.update(body.as_bytes());
    let sig = hex::encode(mac.finalize().into_bytes());
    format!("{body}.{sig}")
}

fn decode_base64url_nopad(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() || bytes.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
    let mut pad_count: usize = 0;
    for &b in bytes {
        if pad_count > 0 {
            if b == b'=' {
                pad_count += 1;
                if pad_count > 2 {
                    return None;
                }
                continue;
            }
            // Reject any trailing bytes after padding '='.
            return None;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            b'=' => {
                pad_count = 1;
                continue;
            }
            _ => return None,
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    if pad_count > 0 && !bytes.len().is_multiple_of(4) {
        return None;
    }
    if bits > 0 && (buf & ((1u32 << bits) - 1)) != 0 {
        return None;
    }
    Some(out)
}

#[derive(Deserialize)]
struct BackendSessionTicketPayload {
    mid: String,
    exp: u64,
    #[serde(default)]
    jti: Option<String>,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    kind: Option<String>,
}

/// Verified ticket claims returned by [`verify_ticket_claims`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedTicket {
    pub vm_id: String,
    pub exp_s: u64,
    pub jti: Option<String>,
    pub scope: TicketScope,
}

fn verify_backend_session_ticket(
    secret: &str,
    payload_b64: &str,
    sig_b64: &str,
) -> Option<VerifiedTicket> {
    let expected_sig = decode_base64url_nopad(sig_b64)?;
    if expected_sig.len() != 32 {
        return None;
    }
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).ok()?;
    mac.update(payload_b64.as_bytes());
    mac.verify_slice(&expected_sig).ok()?;

    let payload_bytes = decode_base64url_nopad(payload_b64)?;
    let payload: BackendSessionTicketPayload = serde_json::from_slice(&payload_bytes).ok()?;
    if payload.mid.is_empty() {
        return None;
    }
    // Resolve optional `scope`/`kind` claim. For backward compatibility with existing
    // infinibay-backend viewer tickets that omit both fields, default to `TicketScope::Viewer`
    // (which can NEVER authenticate as GuestIcd or GuestAgent).
    let raw_scope = payload
        .scope
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| payload.kind.as_deref().filter(|s| !s.trim().is_empty()));
    let scope = match raw_scope {
        Some(s) => TicketScope::parse(s)?,
        None => TicketScope::Viewer,
    };
    if let (Some(s1), Some(s2)) = (
        payload.scope.as_deref().filter(|s| !s.trim().is_empty()),
        payload.kind.as_deref().filter(|s| !s.trim().is_empty()),
    ) {
        if TicketScope::parse(s1) != TicketScope::parse(s2) {
            return None;
        }
    }
    // Backend InfiniGpuSessionManager encodes `exp` in epoch milliseconds.
    let exp_s = if payload.exp > 10_000_000_000 {
        payload.exp / 1000
    } else {
        payload.exp
    };
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    if exp_s < now_s {
        return None;
    }
    let jti = payload.jti.filter(|s| !s.is_empty());
    Some(VerifiedTicket {
        vm_id: payload.mid,
        exp_s,
        jti,
        scope,
    })
}

pub fn verify_ticket_claims(secret: &str, ticket: &str) -> Option<VerifiedTicket> {
    // Support three ticket formats:
    // 1. Backend InfiniGpuSessionManager: `<base64url(json)>.<base64url(hmac_sha256)>` (2 parts)
    // 2. Native Rust legacy `sign_ticket`: `<vm_id>.<exp_secs>.<hex(hmac_sha256)>` (viewer scope)
    // 3. Native Rust scoped `sign_ticket_with_scope`: `<vm_id>.<exp_secs>.<scope>.<hex(hmac_sha256)>`
    let dot_count = ticket.bytes().filter(|&b| b == b'.').count();
    if dot_count == 1 {
        let (payload_b64, sig_b64) = ticket.split_once('.')?;
        return verify_backend_session_ticket(secret, payload_b64, sig_b64);
    }

    let (body, sig_hex) = ticket.rsplit_once('.')?;
    let expected_sig = hex::decode(sig_hex).ok()?;
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).ok()?;
    mac.update(body.as_bytes());
    mac.verify_slice(&expected_sig).ok()?;

    let (prefix, last_seg) = body.rsplit_once('.')?;
    let (vm_id, exp, scope) = if let Ok(exp) = last_seg.parse::<u64>() {
        // Legacy 3-part format: `<vm_id>.<exp>.<sig>` defaults to Viewer scope.
        (prefix, exp, TicketScope::Viewer)
    } else {
        // Scoped 4-part format: `<vm_id>.<exp>.<scope>.<sig>`.
        let scope = TicketScope::parse(last_seg)?;
        let (vm_id, exp_str) = prefix.rsplit_once('.')?;
        let exp: u64 = exp_str.parse().ok()?;
        (vm_id, exp, scope)
    };
    if vm_id.is_empty() {
        return None;
    }
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    if exp < now_s {
        return None;
    }
    Some(VerifiedTicket {
        vm_id: vm_id.to_string(),
        exp_s: exp,
        jti: None,
        scope,
    })
}

pub fn verify_ticket(secret: &str, ticket: &str) -> Option<(String, u64)> {
    verify_ticket_claims(secret, ticket).map(|t| (t.vm_id, t.exp_s))
}

pub const MAX_URI_LEN: usize = 2048;
pub const MAX_DISPLAY_NAME_CHARS: usize = 64;

pub fn has_disallowed_control_chars(s: &str) -> bool {
    s.chars().any(|c| {
        c.is_control()
            || matches!(
                c,
                '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}'
            )
    })
}

pub fn is_valid_host(host: &str) -> bool {
    if host.is_empty() || host.len() > 255 {
        return false;
    }
    let inner = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    if inner.is_empty() {
        return false;
    }
    if inner.parse::<std::net::IpAddr>().is_ok() {
        return true;
    }
    if host.starts_with('[') || host.ends_with(']') {
        return false;
    }
    // Valid DNS hostname: labels of [a-zA-Z0-9-], not starting/ending with '-'.
    host.split('.').all(|label| {
        !label.is_empty()
            && label.len() <= 63
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
    })
}

pub fn is_valid_vm_id(vm_id: &str) -> bool {
    !vm_id.is_empty()
        && vm_id.len() <= 128
        && !vm_id.starts_with('.')
        && !vm_id.contains("..")
        && vm_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub fn is_valid_ticket(ticket: &str) -> bool {
    ticket
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host.trim());
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed
        .parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

fn percent_decode(input: &str) -> Result<String, ProtoError> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err(ProtoError::InvalidUri("truncated percent-encoding".into()));
                }
                let hi = (bytes[i + 1] as char)
                    .to_digit(16)
                    .ok_or_else(|| ProtoError::InvalidUri("invalid percent-encoding".into()))?;
                let lo = (bytes[i + 2] as char)
                    .to_digit(16)
                    .ok_or_else(|| ProtoError::InvalidUri("invalid percent-encoding".into()))?;
                out.push(((hi << 4) | lo) as u8);
                i += 3;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| ProtoError::InvalidUri("invalid UTF-8 in URI".into()))
}

pub fn sanitize_display_name(raw: &str) -> String {
    raw.chars()
        .filter(|c| !has_disallowed_control_chars(&c.to_string()))
        .take(MAX_DISPLAY_NAME_CHARS)
        .collect::<String>()
        .trim()
        .to_string()
}

/// Canonical or legacy InfiniBay connection URI.
#[derive(Clone, PartialEq, Eq)]
pub struct ConnectionUri {
    pub host: String,
    pub port: u16,
    pub vm_id: Option<String>,
    pub ticket: String,
    pub name: Option<String>,
    pub tls: Option<bool>,
    pub api_url: Option<String>,
    pub auth_token: Option<String>,
    pub is_legacy: bool,
}

impl std::fmt::Debug for ConnectionUri {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConnectionUri")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("vm_id", &self.vm_id)
            .field("ticket", &if self.ticket.is_empty() { "" } else { "[REDACTED]" })
            .field("name", &self.name)
            .field("tls", &self.tls)
            .field("api_url", &self.api_url)
            .field("auth_token", &self.auth_token.as_ref().map(|_| "[REDACTED]"))
            .field("is_legacy", &self.is_legacy)
            .finish()
    }
}

fn strip_prefix_ascii_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

/// Parses either:
/// - Canonical: `infinibay://connect?host=<h>&port=<p>&vm=<id>&ticket=<t>[&name=<label>]`
/// - Legacy: `infinigpu://[ticket@]host[:port][/vm-id]`
///
/// Enforces strict length, character, and parameter whitelisting to prevent argument injection.
pub fn parse_connection_uri(raw: &str) -> Result<ConnectionUri, ProtoError> {
    if raw.len() > MAX_URI_LEN {
        return Err(ProtoError::InvalidUri(format!(
            "URI exceeds maximum length of {MAX_URI_LEN} bytes"
        )));
    }
    if has_disallowed_control_chars(raw) || raw.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err(ProtoError::InvalidUri(
            "URI contains control characters or whitespace".into(),
        ));
    }

    if let Some(rest) = strip_prefix_ascii_ci(raw, "infinibay://") {
        let query = strip_prefix_ascii_ci(rest, "connect?")
            .or_else(|| strip_prefix_ascii_ci(rest, "connect/?"))
            .ok_or_else(|| ProtoError::InvalidUri("expected infinibay://connect?...".into()))?;
        let mut host: Option<String> = None;
        let mut port: u16 = 9443;
        let mut vm_id: Option<String> = None;
        let mut ticket = String::new();
        let mut name: Option<String> = None;
        let mut tls: Option<bool> = None;
        let mut api_url: Option<String> = None;
        let mut auth_token: Option<String> = None;

        for pair in query.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (k, v) = pair
                .split_once('=')
                .ok_or_else(|| ProtoError::InvalidUri("malformed query parameter".into()))?;
            if k.starts_with('-') {
                return Err(ProtoError::InvalidUri(format!(
                    "disallowed flag-like parameter '{k}'"
                )));
            }
            match k {
                "host" => {
                    let decoded = percent_decode(v)?;
                    if !is_valid_host(&decoded) {
                        return Err(ProtoError::InvalidUri("invalid host".into()));
                    }
                    host = Some(decoded);
                }
                "port" => {
                    let p: u16 = v
                        .parse()
                        .map_err(|_| ProtoError::InvalidUri("invalid port".into()))?;
                    if p == 0 {
                        return Err(ProtoError::InvalidUri("port must be 1..=65535".into()));
                    }
                    port = p;
                }
                "vm" => {
                    let decoded = percent_decode(v)?;
                    if !is_valid_vm_id(&decoded) {
                        return Err(ProtoError::InvalidUri("invalid vm id".into()));
                    }
                    vm_id = Some(decoded);
                }
                "ticket" => {
                    let decoded = percent_decode(v)?;
                    if !is_valid_ticket(&decoded) {
                        return Err(ProtoError::InvalidUri("invalid ticket".into()));
                    }
                    ticket = decoded;
                }
                "name" => {
                    let decoded = percent_decode(v)?;
                    let clean = sanitize_display_name(&decoded);
                    if !clean.is_empty() {
                        name = Some(clean);
                    }
                }
                "tls" => match v.to_ascii_lowercase().as_str() {
                    "0" | "false" => tls = Some(false),
                    "1" | "true" => tls = Some(true),
                    _ => return Err(ProtoError::InvalidUri("invalid tls parameter (expected 0|1|true|false)".into())),
                },
                "api" => {
                    let decoded = percent_decode(v)?;
                    if decoded.len() > 512
                        || has_disallowed_control_chars(&decoded)
                        || decoded.bytes().any(|b| b.is_ascii_whitespace())
                        || (!decoded.starts_with("https://") && !decoded.starts_with("http://"))
                    {
                        return Err(ProtoError::InvalidUri("invalid api parameter".into()));
                    }
                    api_url = Some(decoded);
                }
                "token" => {
                    let decoded = percent_decode(v)?;
                    if decoded.is_empty()
                        || decoded.len() > 1024
                        || has_disallowed_control_chars(&decoded)
                        || decoded.bytes().any(|b| b.is_ascii_whitespace())
                    {
                        return Err(ProtoError::InvalidUri("invalid token parameter".into()));
                    }
                    auth_token = Some(decoded);
                }
                _ => {
                    return Err(ProtoError::InvalidUri(format!(
                        "unsupported URI parameter '{k}'"
                    )));
                }
            }
        }

        let host = host.ok_or_else(|| ProtoError::InvalidUri("missing host parameter".into()))?;
        let vm_id = vm_id.ok_or_else(|| ProtoError::InvalidUri("missing vm parameter".into()))?;
        return Ok(ConnectionUri {
            host,
            port,
            vm_id: Some(vm_id),
            ticket,
            name,
            tls,
            api_url,
            auth_token,
            is_legacy: false,
        });
    }

    if raw.starts_with("infinigpu://") {
        let legacy = parse_infinigpu_uri(raw)?;
        if !is_valid_host(&legacy.host) {
            return Err(ProtoError::InvalidUri("invalid host".into()));
        }
        if legacy.port == 0 {
            return Err(ProtoError::InvalidUri("port must be 1..=65535".into()));
        }
        if !legacy.ticket.is_empty() && !is_valid_ticket(&legacy.ticket) {
            return Err(ProtoError::InvalidUri("invalid ticket".into()));
        }
        let vm_id = legacy
            .path
            .trim_matches('/')
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        if let Some(ref id) = vm_id {
            if id != &legacy.ticket && !is_valid_vm_id(id) {
                return Err(ProtoError::InvalidUri("invalid vm id".into()));
            }
        }
        return Ok(ConnectionUri {
            host: legacy.host,
            port: legacy.port,
            vm_id,
            ticket: legacy.ticket,
            name: None,
            tls: None,
            api_url: None,
            auth_token: None,
            is_legacy: true,
        });
    }

    Err(ProtoError::InvalidUri(
        "must start with infinibay:// or infinigpu://".into(),
    ))
}

/// Redacts ticket credentials from a connection URI before logging.
pub fn redact_uri(raw: &str) -> String {
    if let Some(rest) = strip_prefix_ascii_ci(raw, "infinibay://") {
        if let Some((prefix, query)) = rest.split_once('?') {
            let redacted_params: Vec<String> = query
                .split('&')
                .map(|pair| {
                    if pair.starts_with("ticket=") {
                        "ticket=[REDACTED]".to_string()
                    } else if pair.starts_with("token=") {
                        "token=[REDACTED]".to_string()
                    } else {
                        pair.to_string()
                    }
                })
                .collect();
            return format!("infinibay://{prefix}?{}", redacted_params.join("&"));
        }
    }
    if let Some(rest) = raw.strip_prefix("infinigpu://") {
        let (auth_host, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if let Some(at_idx) = auth_host.rfind('@') {
            return format!("infinigpu://[REDACTED]@{}{path}", &auth_host[at_idx + 1..]);
        }
    }
    raw.to_string()
}

fn default_connection_port() -> u16 {
    9443
}

fn default_true() -> bool {
    true
}

/// Versioned `.infinibay` JSON connection file (`application/x-infinibay-connection`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectionFile {
    pub version: u32,
    #[serde(rename = "type")]
    pub file_type: String,
    #[serde(default)]
    pub host: String,
    #[serde(default = "default_connection_port")]
    pub port: u16,
    #[serde(default)]
    pub vm_id: String,
    #[serde(default)]
    pub vm_name: Option<String>,
    #[serde(default = "default_true")]
    pub tls: bool,
    #[serde(default)]
    pub ticket: String,
    #[serde(default)]
    pub expires_at: Option<String>,
    #[serde(default = "default_true")]
    pub delete_after_open: bool,
    #[serde(default)]
    pub server_url: Option<String>,
    #[serde(default)]
    pub auth_token: Option<String>,
}

impl ConnectionFile {
    pub const CURRENT_VERSION: u32 = 1;
    pub const TYPE_CONNECT: &'static str = "infinigpu-connect";

    pub fn validate(&self) -> Result<(), ProtoError> {
        if self.version != Self::CURRENT_VERSION {
            return Err(ProtoError::InvalidUri(format!(
                "unsupported .infinibay version: {}",
                self.version
            )));
        }
        if self.file_type != Self::TYPE_CONNECT {
            return Err(ProtoError::InvalidUri(format!(
                "unsupported .infinibay type: {}",
                self.file_type
            )));
        }
        // Persistent shortcut without ticket pointing to launcher server_url.
        if self.ticket.is_empty() && self.server_url.as_deref().is_some_and(|s| !s.is_empty()) {
            return Ok(());
        }
        if !is_valid_host(&self.host) {
            return Err(ProtoError::InvalidUri("invalid host in .infinibay".into()));
        }
        if self.port == 0 {
            return Err(ProtoError::InvalidUri("invalid port in .infinibay".into()));
        }
        if !is_valid_vm_id(&self.vm_id) {
            return Err(ProtoError::InvalidUri("invalid vm_id in .infinibay".into()));
        }
        if !self.ticket.is_empty() && !is_valid_ticket(&self.ticket) {
            return Err(ProtoError::InvalidUri("invalid ticket in .infinibay".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InfiniGpuUri {
    pub ticket: String,
    pub host: String,
    pub port: u16,
    pub path: String,
}

pub fn parse_infinigpu_uri(raw: &str) -> Result<InfiniGpuUri, ProtoError> {
    let rest = raw
        .strip_prefix("infinigpu://")
        .ok_or_else(|| ProtoError::InvalidUri("must start with infinigpu://".into()))?;
    let (auth_host, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, String::new()),
    };
    let (ticket, host_port) = match auth_host.rfind('@') {
        Some(idx) => (auth_host[..idx].to_string(), &auth_host[idx + 1..]),
        None => (String::new(), auth_host),
    };
    let (host, port) = if host_port.starts_with('[') {
        let end = host_port
            .find(']')
            .ok_or_else(|| ProtoError::InvalidUri("unclosed IPv6 bracket".into()))?;
        let h = host_port[..=end].to_string();
        let rest_port = &host_port[end + 1..];
        let p = if rest_port.is_empty() {
            9443
        } else if let Some(p_str) = rest_port.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .map_err(|_| ProtoError::InvalidUri("invalid port".into()))?
        } else {
            return Err(ProtoError::InvalidUri("invalid IPv6 host:port".into()));
        };
        (h, p)
    } else {
        match host_port.rfind(':') {
            Some(idx) => {
                let p = host_port[idx + 1..]
                    .parse::<u16>()
                    .map_err(|_| ProtoError::InvalidUri("invalid port".into()))?;
                (host_port[..idx].to_string(), p)
            }
            None => (host_port.to_string(), 9443),
        }
    };
    if host.is_empty() {
        return Err(ProtoError::InvalidUri("empty host".into()));
    }
    Ok(InfiniGpuUri {
        ticket,
        host,
        port,
        path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn frame_roundtrip() {
        let hello = AuthHello {
            ticket: "t1".into(),
            client_kind: ClientKind::Viewer,
            vm_id: "vm-01".into(),
            preferred_gpu: Some(0),
            preferred_codec: Some(VideoCodec::H264),
            width: Some(1920),
            height: Some(1080),
            fps: Some(60),
            vram_min_mb: Some(2048),
            vram_max_mb: Some(8192),
            session_token: Some("tok-reconnect".into()),
        };
        let frame = Frame::json(MsgType::AuthHello, 7, &hello).unwrap();
        let mut buf = Vec::new();
        frame.write_to(&mut buf).unwrap();
        let decoded = Frame::read_from(&mut Cursor::new(buf)).unwrap();
        assert_eq!(decoded.msg_type, MsgType::AuthHello);
        assert_eq!(decoded.seq, 7);
        let parsed: AuthHello = serde_json::from_slice(&decoded.payload).unwrap();
        assert_eq!(parsed.vm_id, "vm-01");
        assert_eq!(parsed.vram_min_mb, Some(2048));
        assert_eq!(parsed.vram_max_mb, Some(8192));
    }

    #[test]
    fn vram_reclaim_frames_roundtrip() {
        let req = VramReclaimRequest {
            context_id: 7,
            current_mb: 8192,
            target_mb: 4096,
            reclaim_mb: 4096,
            urgency: 2,
        };
        let frame = Frame::json(MsgType::VramReclaimRequest, 11, &req).unwrap();
        let mut buf = Vec::new();
        frame.write_to(&mut buf).unwrap();
        let dec = Frame::read_from(&mut Cursor::new(buf)).unwrap();
        assert_eq!(dec.msg_type, MsgType::VramReclaimRequest);
        let parsed: VramReclaimRequest = serde_json::from_slice(&dec.payload).unwrap();
        assert_eq!(parsed, req);

        let ack = VramReclaimAck {
            context_id: 7,
            released_mb: 4096,
            new_current_mb: 4096,
        };
        let ack_frame = Frame::json(MsgType::VramReclaimAck, 11, &ack).unwrap();
        let mut ack_buf = Vec::new();
        ack_frame.write_to(&mut ack_buf).unwrap();
        let dec_ack = Frame::read_from(&mut Cursor::new(ack_buf)).unwrap();
        assert_eq!(dec_ack.msg_type, MsgType::VramReclaimAck);
        let parsed_ack: VramReclaimAck = serde_json::from_slice(&dec_ack.payload).unwrap();
        assert_eq!(parsed_ack, ack);
    }

    #[test]
    fn video_packet_roundtrip() {
        let pkt = VideoFramePacket {
            frame_id: 42,
            timestamp_us: 123456789,
            encode_us: 2300,
            width: 1280,
            height: 720,
            codec: VideoCodec::H264,
            is_keyframe: true,
            data: vec![0, 0, 0, 1, 0x67, 0x42],
        };
        let raw = pkt.encode();
        let dec = VideoFramePacket::decode(&raw).unwrap();
        assert_eq!(dec.frame_id, 42);
        assert_eq!(dec.encode_us, 2300);
        assert!(dec.is_keyframe);
        assert_eq!(dec.data, vec![0, 0, 0, 1, 0x67, 0x42]);
    }

    #[test]
    fn ticket_sign_and_verify() {
        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let t = sign_ticket("super-secret", "vm-abc", now_s + 300);
        let (vm, _) = verify_ticket("super-secret", &t).expect("valid ticket");
        assert_eq!(vm, "vm-abc");
        assert!(verify_ticket("wrong-secret", &t).is_none());
    }

    #[test]
    fn uri_parse() {
        let u = parse_infinigpu_uri("infinigpu://tok123@10.0.0.5:9443/session/1").unwrap();
        assert_eq!(u.ticket, "tok123");
        assert_eq!(u.host, "10.0.0.5");
        assert_eq!(u.port, 9443);
        assert_eq!(u.path, "/session/1");
    }

    #[test]
    fn video_packet_decode_owned_zero_realloc() {
        let pkt = VideoFramePacket {
            frame_id: 99,
            timestamp_us: 987_654_321,
            encode_us: 1450,
            width: 3840,
            height: 2160,
            codec: VideoCodec::Hevc,
            is_keyframe: false,
            data: vec![0xAA; 4096],
        };
        let raw = pkt.encode();
        let orig_cap = raw.capacity();
        let dec = VideoFramePacket::decode_owned(raw).unwrap();
        assert_eq!(dec.frame_id, 99);
        assert_eq!(dec.timestamp_us, 987_654_321);
        assert_eq!(dec.encode_us, 1450);
        assert_eq!(dec.width, 3840);
        assert_eq!(dec.height, 2160);
        assert_eq!(dec.codec, VideoCodec::Hevc);
        assert!(!dec.is_keyframe);
        assert_eq!(dec.data.len(), 4096);
        assert!(dec.data.iter().all(|&b| b == 0xAA));
        assert_eq!(dec.data.capacity(), orig_cap);

        // Truncated input returns UnexpectedEof without panicking.
        let err = VideoFramePacket::decode_owned(vec![0u8; VideoFramePacket::META_LEN - 1])
            .unwrap_err();
        assert!(matches!(
            err,
            ProtoError::Io(ref e) if e.kind() == io::ErrorKind::UnexpectedEof
        ));

        // Unknown codec byte returns UnknownMsgType.
        let mut bad_codec = vec![0u8; VideoFramePacket::META_LEN];
        bad_codec[24] = 0xFE;
        assert!(matches!(
            VideoFramePacket::decode_owned(bad_codec),
            Err(ProtoError::UnknownMsgType(0xFE))
        ));
    }

    fn make_raw_header(msg_type: MsgType, payload_len: u32, seq: u32) -> [u8; HEADER_LEN] {
        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..4].copy_from_slice(&FRAME_MAGIC);
        hdr[4] = PROTOCOL_VERSION;
        hdr[5] = msg_type as u8;
        hdr[8..12].copy_from_slice(&payload_len.to_le_bytes());
        hdr[12..16].copy_from_slice(&seq.to_le_bytes());
        hdr
    }

    #[test]
    fn read_from_limited_rejects_oversized_without_oom() {
        // Malicious header claiming 64 MiB with zero payload bytes sent.
        let hdr = make_raw_header(MsgType::AuthHello, MAX_PAYLOAD_LEN as u32, 1);
        let err = Frame::read_from_limited(&mut Cursor::new(&hdr), PRE_AUTH_MAX_PAYLOAD_LEN)
            .unwrap_err();
        assert!(matches!(err, ProtoError::PayloadTooLarge(n) if n == MAX_PAYLOAD_LEN));

        // Exact boundary succeeds; boundary + 1 fails.
        let ok_frame = Frame::new(MsgType::AuthHello, 2, vec![0x55; 128]);
        let mut buf = Vec::new();
        ok_frame.write_to(&mut buf).unwrap();
        let decoded = Frame::read_from_limited(&mut Cursor::new(&buf), 128).unwrap();
        assert_eq!(decoded.payload.len(), 128);

        let err_one_over = Frame::read_from_limited(&mut Cursor::new(&buf), 127).unwrap_err();
        assert!(matches!(err_one_over, ProtoError::PayloadTooLarge(128)));

        // Calling with max_payload > MAX_PAYLOAD_LEN still enforces MAX_PAYLOAD_LEN.
        let over_max_hdr = make_raw_header(MsgType::VideoFrame, (MAX_PAYLOAD_LEN + 1) as u32, 3);
        let err_global =
            Frame::read_from_limited(&mut Cursor::new(&over_max_hdr), usize::MAX).unwrap_err();
        assert!(matches!(
            err_global,
            ProtoError::PayloadTooLarge(n) if n == MAX_PAYLOAD_LEN + 1
        ));
    }

    #[test]
    fn read_from_incremental_large_payload_and_truncated_header() {
        // Malicious 16-byte header claiming 64 MiB followed by only 32 bytes:
        // must fail with UnexpectedEof without attempting a 64 MiB upfront allocation.
        let mut truncated = make_raw_header(MsgType::VideoFrame, MAX_PAYLOAD_LEN as u32, 10).to_vec();
        truncated.extend_from_slice(&[0xAB; 32]);
        let err = Frame::read_from(&mut Cursor::new(truncated)).unwrap_err();
        assert!(matches!(
            err,
            ProtoError::Io(ref e) if e.kind() == io::ErrorKind::UnexpectedEof
        ));

        // Valid > 1 MiB payload followed immediately by a second frame:
        // verifies incremental read reconstructs exact bytes and does not over-read.
        let large_len = 1_500_000;
        let large_payload: Vec<u8> = (0..large_len).map(|i| (i % 251) as u8).collect();
        let frame1 = Frame::new(MsgType::VideoFrame, 100, large_payload.clone());
        let frame2 = Frame::new(MsgType::Ping, 101, b"next".to_vec());
        let mut stream = Vec::new();
        frame1.write_to(&mut stream).unwrap();
        frame2.write_to(&mut stream).unwrap();

        let mut cursor = Cursor::new(stream);
        let dec1 = Frame::read_from(&mut cursor).unwrap();
        assert_eq!(dec1.msg_type, MsgType::VideoFrame);
        assert_eq!(dec1.seq, 100);
        assert_eq!(dec1.payload, large_payload);

        let dec2 = Frame::read_from(&mut cursor).unwrap();
        assert_eq!(dec2.msg_type, MsgType::Ping);
        assert_eq!(dec2.seq, 101);
        assert_eq!(dec2.payload, b"next");
    }

    fn encode_base64url_nopad(data: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
        for chunk in data.chunks(3) {
            let b0 = chunk[0];
            let b1 = *chunk.get(1).unwrap_or(&0);
            let b2 = *chunk.get(2).unwrap_or(&0);
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3f) as usize] as char);
            }
        }
        out
    }

    #[test]
    fn verify_backend_session_ticket_roundtrip() {
        let secret = "super-secret-key";
        let exp_ms = (SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 300)
            * 1000;
        let payload_json = format!(
            r#"{{"sid":"abc","mid":"vm-uuid-123","uid":"u1","rn":"/dev/dri/renderD128","exp":{exp_ms}}}"#
        );
        let payload_b64 = encode_base64url_nopad(payload_json.as_bytes());
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(payload_b64.as_bytes());
        let sig_b64 = encode_base64url_nopad(&mac.finalize().into_bytes());
        let ticket = format!("{payload_b64}.{sig_b64}");

        let (vm_id, exp_s) = verify_ticket(secret, &ticket).expect("valid backend ticket");
        assert_eq!(vm_id, "vm-uuid-123");
        assert_eq!(exp_s, exp_ms / 1000);
        assert!(verify_ticket("wrong-secret", &ticket).is_none());
        assert!(verify_ticket(secret, &format!("{payload_b64}.AAAA")).is_none());
    }

    #[test]
    fn audio_packet_roundtrip() {
        let pkt = AudioPacket {
            codec: AudioCodec::PcmS16Le,
            channels: 2,
            sample_rate: 48_000,
            timestamp_us: 123_456_789,
            data: vec![1, 2, 3, 4, 5, 6, 7, 8],
        };
        let encoded = pkt.encode();
        assert_eq!(encoded.len(), AudioPacket::META_LEN + 8);
        assert_eq!(AudioPacket::decode(&encoded).unwrap(), pkt);
        assert_eq!(AudioPacket::decode_owned(encoded).unwrap(), pkt);
    }

    #[test]
    fn audio_in_packet_frame_roundtrip() {
        assert_eq!(MsgType::try_from(0x21).unwrap(), MsgType::AudioInPacket);
        let pkt = AudioPacket {
            codec: AudioCodec::PcmS16Le,
            channels: 1,
            sample_rate: 48_000,
            timestamp_us: 55_000,
            data: vec![0x10, 0x20, 0x30, 0x40],
        };
        let frame = Frame::new(MsgType::AudioInPacket, 42, pkt.encode());
        let mut buf = Vec::new();
        frame.write_to(&mut buf).unwrap();
        let dec = Frame::read_from(&mut Cursor::new(buf)).unwrap();
        assert_eq!(dec.msg_type, MsgType::AudioInPacket);
        assert_eq!(dec.seq, 42);
        assert_eq!(AudioPacket::decode_owned(dec.payload).unwrap(), pkt);
    }

    #[test]
    fn file_transfer_messages_roundtrip() {
        assert_eq!(MsgType::try_from(0x50).unwrap(), MsgType::FileTransferStart);
        assert_eq!(MsgType::try_from(0x51).unwrap(), MsgType::FileTransferChunk);
        assert_eq!(MsgType::try_from(0x52).unwrap(), MsgType::FileTransferEnd);
        assert_eq!(MsgType::try_from(0x53).unwrap(), MsgType::FileTransferAck);

        let start = FileTransferStart {
            transfer_id: 77,
            rel_path: "docs/report.pdf".into(),
            total_bytes: 1024,
            delete: false,
        };
        let start_frame = Frame::json(MsgType::FileTransferStart, 1, &start).unwrap();
        let mut buf = Vec::new();
        start_frame.write_to(&mut buf).unwrap();
        let dec_start = Frame::read_from(&mut Cursor::new(buf)).unwrap();
        assert_eq!(dec_start.msg_type, MsgType::FileTransferStart);
        let parsed_start: FileTransferStart = serde_json::from_slice(&dec_start.payload).unwrap();
        assert_eq!(parsed_start, start);

        let chunk = FileTransferChunkPacket {
            transfer_id: 77,
            data: b"hello world".to_vec(),
        };
        let raw_chunk = chunk.encode();
        assert_eq!(raw_chunk.len(), 4 + 11);
        assert_eq!(
            decode_file_transfer_chunk(&raw_chunk).unwrap(),
            (77, b"hello world".as_slice())
        );
        assert_eq!(FileTransferChunkPacket::decode(&raw_chunk).unwrap(), chunk);
        assert_eq!(
            FileTransferChunkPacket::decode_owned(raw_chunk).unwrap(),
            chunk
        );
        assert!(decode_file_transfer_chunk(&[1, 2, 3]).is_err());

        let end = FileTransferEnd { transfer_id: 77 };
        let end_frame = Frame::json(MsgType::FileTransferEnd, 2, &end).unwrap();
        let parsed_end: FileTransferEnd = serde_json::from_slice(&end_frame.payload).unwrap();
        assert_eq!(parsed_end, end);

        let ack = FileTransferAck {
            transfer_id: 77,
            ok: true,
            message: "ok".into(),
            guest_path: Some("/mnt/client-share/docs/report.pdf".into()),
        };
        let ack_frame = Frame::json(MsgType::FileTransferAck, 3, &ack).unwrap();
        let parsed_ack: FileTransferAck = serde_json::from_slice(&ack_frame.payload).unwrap();
        assert_eq!(parsed_ack, ack);
    }

    #[test]
    fn usb_redir_messages_roundtrip() {
        assert_eq!(MsgType::try_from(0x60).unwrap(), MsgType::UsbRedirControl);
        assert_eq!(MsgType::try_from(0x61).unwrap(), MsgType::UsbRedirData);

        let ctrl = UsbRedirControl {
            slot: 2,
            action: UsbRedirAction::Attach,
            vendor_id: Some(0x046d),
            product_id: Some(0xc52b),
            label: Some("Logitech Receiver".into()),
        };
        let frame = Frame::json(MsgType::UsbRedirControl, 9, &ctrl).unwrap();
        let mut buf = Vec::new();
        frame.write_to(&mut buf).unwrap();
        let dec = Frame::read_from(&mut Cursor::new(buf)).unwrap();
        assert_eq!(dec.msg_type, MsgType::UsbRedirControl);
        let parsed: UsbRedirControl = serde_json::from_slice(&dec.payload).unwrap();
        assert_eq!(parsed, ctrl);

        let data_pkt = UsbRedirDataPacket {
            slot: 2,
            data: vec![0xDE, 0xAD, 0xBE, 0xEF],
        };
        let raw = data_pkt.encode();
        assert_eq!(raw, vec![2, 0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(
            decode_usb_redir_data(&raw).unwrap(),
            (2, [0xDE, 0xAD, 0xBE, 0xEF].as_slice())
        );
        assert_eq!(UsbRedirDataPacket::decode(&raw).unwrap(), data_pkt);
        assert_eq!(UsbRedirDataPacket::decode_owned(raw).unwrap(), data_pkt);
        assert!(decode_usb_redir_data(&[]).is_err());
    }

    #[test]
    fn file_transfer_cancel_and_uri_validation() {
        assert_eq!(MsgType::try_from(0x54).unwrap(), MsgType::FileTransferCancel);
        let cancel = FileTransferCancel { transfer_id: 99 };
        let f = Frame::json(MsgType::FileTransferCancel, 4, &cancel).unwrap();
        let parsed: FileTransferCancel = serde_json::from_slice(&f.payload).unwrap();
        assert_eq!(parsed, cancel);

        let u = parse_connection_uri(
            "infinibay://connect?host=gpu.miestudio.com&port=9443&vm=vm_01&ticket=abc.def&name=Workstation%2001",
        )
        .unwrap();
        assert_eq!(u.host, "gpu.miestudio.com");
        assert_eq!(u.port, 9443);
        assert_eq!(u.vm_id.as_deref(), Some("vm_01"));
        assert_eq!(u.ticket, "abc.def");
        assert_eq!(u.name.as_deref(), Some("Workstation 01"));
        assert!(!u.is_legacy);

        let leg = parse_connection_uri("infinigpu://tok.123@10.0.0.5:9443/vm-2").unwrap();
        assert!(leg.is_legacy);
        assert_eq!(leg.ticket, "tok.123");
        assert_eq!(leg.vm_id.as_deref(), Some("vm-2"));

        assert!(parse_connection_uri(
            "infinibay://connect?host=1.2.3.4&vm=x&ticket=t&--share-dir=/etc"
        )
        .is_err());
        assert!(parse_connection_uri("infinibay://connect?host=1.2.3.4\r\n&vm=x").is_err());
        let huge = format!("infinibay://connect?host=a.com&vm=x&ticket={}", "a".repeat(2100));
        assert!(parse_connection_uri(&huge).is_err());

        assert_eq!(
            redact_uri("infinibay://connect?host=a.com&ticket=secret123&vm=x"),
            "infinibay://connect?host=a.com&ticket=[REDACTED]&vm=x"
        );
        assert_eq!(
            redact_uri("infinigpu://secret123@10.0.0.1:9443/vm-1"),
            "infinigpu://[REDACTED]@10.0.0.1:9443/vm-1"
        );

        let cf_json = r#"{"version":1,"type":"infinigpu-connect","host":"gpu.local","port":9443,"vm_id":"vm-1","ticket":"a.b"}"#;
        let cf: ConnectionFile = serde_json::from_str(cf_json).unwrap();
        assert!(cf.tls);
        assert!(cf.delete_after_open);
        assert!(cf.validate().is_ok());

        let shortcut_json = r#"{"version":1,"type":"infinigpu-connect","server_url":"https://app.example.com"}"#;
        let sc: ConnectionFile = serde_json::from_str(shortcut_json).unwrap();
        assert!(sc.validate().is_ok());
    }

    #[test]
    fn verify_ticket_claims_extracts_jti() {
        let secret = "s3cr3t";
        let exp_ms = (SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 60)
            * 1000;
        let payload_json = format!(r#"{{"mid":"vm-9","jti":"jti-abc-123","exp":{exp_ms}}}"#);
        let payload_b64 = encode_base64url_nopad(payload_json.as_bytes());
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(payload_b64.as_bytes());
        let sig_b64 = encode_base64url_nopad(&mac.finalize().into_bytes());
        let ticket = format!("{payload_b64}.{sig_b64}");

        let claims = verify_ticket_claims(secret, &ticket).expect("valid");
        assert_eq!(claims.vm_id, "vm-9");
        assert_eq!(claims.jti.as_deref(), Some("jti-abc-123"));
    }

    #[test]
    fn phase_next_msg_types_and_payloads() {
        assert_eq!(MAX_USB_SLOTS, 4);
        assert_eq!(VideoCodec::try_from(3).unwrap(), VideoCodec::Av1);
        assert_eq!(MsgType::try_from(0x14).unwrap(), MsgType::ClipboardData);
        assert_eq!(MsgType::try_from(0x15).unwrap(), MsgType::MonitorLayout);
        assert_eq!(MsgType::try_from(0x22).unwrap(), MsgType::BitrateFeedback);
        assert_eq!(MsgType::try_from(0x36).unwrap(), MsgType::CudaRpcReq);
        assert_eq!(MsgType::try_from(0x37).unwrap(), MsgType::CudaRpcResp);

        let clip = ClipboardPayload {
            mime: "image/png".into(),
            data: vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4],
        };
        let enc = clip.encode().unwrap();
        assert_eq!(ClipboardPayload::decode(&enc).unwrap(), clip);
        assert_eq!(ClipboardPayload::decode_owned(enc).unwrap(), clip);
        assert!(ClipboardPayload::decode(&[0x05]).is_err());
        assert!(ClipboardPayload::decode(&[0x05, 0x00, b'a']).is_err());
        let huge = ClipboardPayload {
            mime: "image/png".into(),
            data: vec![0u8; MAX_CLIPBOARD_BYTES + 1],
        };
        assert!(matches!(huge.encode(), Err(ProtoError::PayloadTooLarge(_))));

        let layout = MonitorLayoutMsg {
            monitors: vec![MonitorInfo {
                id: 0,
                name: "DP-1".into(),
                width: 1920,
                height: 1080,
                x: 0,
                y: 0,
                primary: true,
            }],
        };
        let f = Frame::json(MsgType::MonitorLayout, 1, &layout).unwrap();
        let dec: MonitorLayoutMsg = serde_json::from_slice(&f.payload).unwrap();
        assert_eq!(dec, layout);

        let fb = BitrateFeedback {
            target_kbps: 8000,
            dropped_frames: 2,
            rtt_us: 12_500,
        };
        let f2 = Frame::json(MsgType::BitrateFeedback, 2, &fb).unwrap();
        let dec2: BitrateFeedback = serde_json::from_slice(&f2.payload).unwrap();
        assert_eq!(dec2, fb);

        let sel = InputEvent::SelectDisplay { display_id: 1 };
        let j = serde_json::to_string(&sel).unwrap();
        assert!(j.contains("\"select_display\""));

        let sty = InputEvent::Stylus {
            x: 100,
            y: 200,
            pressure: 0.75,
            tilt_x: -0.1,
            tilt_y: 0.2,
            buttons: 1,
            in_range: true,
        };
        let sj = serde_json::to_string(&sty).unwrap();
        assert!(sj.contains("\"stylus\""));
    }

    #[test]
    fn ticket_scope_isolation_and_backend_default() {
        let secret = "test-scope-secret";
        let future_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 120;
        let viewer_legacy = sign_ticket(secret, "vm-1", future_s);
        let claims = verify_ticket_claims(secret, &viewer_legacy).unwrap();
        assert_eq!(claims.scope, TicketScope::Viewer);
        assert!(claims.scope.allows(ClientKind::Viewer));
        assert!(!claims.scope.allows(ClientKind::GuestIcd));
        assert!(!claims.scope.allows(ClientKind::GuestAgent));

        let guest_tkt = sign_ticket_with_scope(secret, "vm-1", future_s, TicketScope::Guest);
        let g_claims = verify_ticket_claims(secret, &guest_tkt).unwrap();
        assert_eq!(g_claims.scope, TicketScope::Guest);
        assert!(!g_claims.scope.allows(ClientKind::Viewer));
        assert!(g_claims.scope.allows(ClientKind::GuestIcd));
        assert!(g_claims.scope.allows(ClientKind::GuestAgent));

        // Backend JWT-style ticket without scope/kind MUST default to Viewer (backward compat).
        let future_ms = (SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 120)
            * 1000;
        let payload_json = format!(r#"{{"mid":"vm-backend","exp":{future_ms},"jti":"j1"}}"#);
        let b64_encode = |data: &[u8]| -> String {
            const ALPH: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
            let mut out = String::new();
            let mut i = 0;
            while i < data.len() {
                let b0 = data[i];
                let b1 = if i + 1 < data.len() { data[i + 1] } else { 0 };
                let b2 = if i + 2 < data.len() { data[i + 2] } else { 0 };
                out.push(ALPH[(b0 >> 2) as usize] as char);
                out.push(ALPH[(((b0 & 3) << 4) | (b1 >> 4)) as usize] as char);
                if i + 1 < data.len() {
                    out.push(ALPH[(((b1 & 0xf) << 2) | (b2 >> 6)) as usize] as char);
                }
                if i + 2 < data.len() {
                    out.push(ALPH[(b2 & 0x3f) as usize] as char);
                }
                i += 3;
            }
            out
        };
        let p_b64 = b64_encode(payload_json.as_bytes());
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(p_b64.as_bytes());
        let sig_b64 = b64_encode(&mac.finalize().into_bytes());
        let backend_ticket = format!("{p_b64}.{sig_b64}");
        let bc = verify_ticket_claims(secret, &backend_ticket).unwrap();
        assert_eq!(bc.vm_id, "vm-backend");
        assert_eq!(bc.scope, TicketScope::Viewer);
        assert!(bc.scope.allows(ClientKind::Viewer));
        assert!(!bc.scope.allows(ClientKind::GuestIcd));

        // Conflicting scope & kind must be rejected.
        let bad_json =
            format!(r#"{{"mid":"vm-backend","exp":{future_ms},"scope":"viewer","kind":"guest"}}"#);
        let bad_p = b64_encode(bad_json.as_bytes());
        let mut mac2 = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac2.update(bad_p.as_bytes());
        let bad_sig = b64_encode(&mac2.finalize().into_bytes());
        assert!(verify_ticket_claims(secret, &format!("{bad_p}.{bad_sig}")).is_none());
    }

    #[test]
    fn vm_id_and_base64url_hardening() {
        assert!(is_valid_vm_id("vm-01_prod.eu"));
        assert!(!is_valid_vm_id(""));
        assert!(!is_valid_vm_id(".hidden"));
        assert!(!is_valid_vm_id(".."));
        assert!(!is_valid_vm_id("vm..escape"));
        assert!(!is_valid_vm_id("vm/01"));

        // Base64url must reject trailing bytes after '=' and non-zero trailing bits.
        assert_eq!(decode_base64url_nopad("Zm9v"), Some(b"foo".to_vec()));
        assert_eq!(decode_base64url_nopad("Zm8="), Some(b"fo".to_vec()));
        assert!(decode_base64url_nopad("Zm8=AAAA").is_none());
        assert!(decode_base64url_nopad("Zm==").is_none());
        assert!(decode_base64url_nopad("Z===").is_none());
    }

    #[test]
    fn parse_connection_uri_accepts_case_insensitive_scheme_and_connect_slash() {
        let upper = parse_connection_uri(
            "INFINIBAY://connect?host=gpu.infinibay.net&port=9443&vm=vm-42&ticket=tok_123",
        )
        .expect("uppercase scheme should parse");
        assert_eq!(upper.host, "gpu.infinibay.net");
        assert_eq!(upper.port, 9443);
        assert_eq!(upper.vm_id.as_deref(), Some("vm-42"));
        assert_eq!(upper.ticket, "tok_123");

        let slash = parse_connection_uri(
            "InFiNiBaY://CONNECT/?host=10.0.0.5&port=9444&vm=vm-win&ticket=t_abc&token=jwt_xyz",
        )
        .expect("browser/Windows normalized connect/? URI should parse");
        assert_eq!(slash.host, "10.0.0.5");
        assert_eq!(slash.port, 9444);
        assert_eq!(slash.vm_id.as_deref(), Some("vm-win"));
        assert_eq!(slash.ticket, "t_abc");
        assert_eq!(slash.auth_token.as_deref(), Some("jwt_xyz"));

        let redacted = redact_uri(
            "INFINIBAY://connect/?host=10.0.0.5&vm=vm-win&ticket=secret_tkt&token=secret_jwt",
        );
        assert!(!redacted.contains("secret_tkt"));
        assert!(!redacted.contains("secret_jwt"));
    }

    #[test]
    fn frame_error_cases_and_flags_preserved() {
        // Invalid magic
        let mut bad_magic = make_raw_header(MsgType::Ping, 0, 1);
        bad_magic[0] = b'X';
        assert!(matches!(
            Frame::read_from(&mut Cursor::new(&bad_magic)),
            Err(ProtoError::InvalidMagic)
        ));

        // Unsupported protocol version
        let mut bad_ver = make_raw_header(MsgType::Ping, 0, 1);
        bad_ver[4] = PROTOCOL_VERSION + 1;
        assert!(matches!(
            Frame::read_from(&mut Cursor::new(&bad_ver)),
            Err(ProtoError::UnsupportedVersion(2))
        ));

        // Unknown message type
        let mut bad_ty = make_raw_header(MsgType::Ping, 0, 1);
        bad_ty[5] = 0xFE;
        assert!(matches!(
            Frame::read_from(&mut Cursor::new(&bad_ty)),
            Err(ProtoError::UnknownMsgType(0xFE))
        ));

        // Flags and empty payload roundtrip
        let mut f = Frame::new(MsgType::Pong, 123, Vec::new());
        f.flags = 0xA55A;
        let mut wire = Vec::new();
        f.write_to(&mut wire).unwrap();
        assert_eq!(wire.len(), HEADER_LEN);
        let dec = Frame::read_from(&mut Cursor::new(&wire)).unwrap();
        assert_eq!(dec.msg_type, MsgType::Pong);
        assert_eq!(dec.flags, 0xA55A);
        assert_eq!(dec.seq, 123);
        assert!(dec.payload.is_empty());

        // write_to rejects payload > MAX_PAYLOAD_LEN
        let oversized = Frame::new(MsgType::VideoFrame, 1, vec![0u8; MAX_PAYLOAD_LEN + 1]);
        assert!(matches!(
            oversized.write_to(&mut Vec::new()),
            Err(ProtoError::PayloadTooLarge(_))
        ));
    }

    #[test]
    fn video_frame_write_framed_to_and_partial_vectored_writer() {
        struct ShortWriter {
            out: Vec<u8>,
            max_step: usize,
            interrupted_once: bool,
        }
        impl Write for ShortWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let n = buf.len().min(self.max_step);
                self.out.extend_from_slice(&buf[..n]);
                Ok(n)
            }
            fn write_vectored(&mut self, bufs: &[io::IoSlice<'_>]) -> io::Result<usize> {
                if !self.interrupted_once {
                    self.interrupted_once = true;
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "retry"));
                }
                let mut left = self.max_step;
                let mut total = 0;
                for b in bufs {
                    if left == 0 {
                        break;
                    }
                    let take = b.len().min(left);
                    self.out.extend_from_slice(&b[..take]);
                    left -= take;
                    total += take;
                }
                Ok(total)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut sw = ShortWriter {
            out: Vec::new(),
            max_step: 7,
            interrupted_once: false,
        };
        VideoFramePacket::write_framed_to(
            &mut sw,
            55,
            9001,
            1_234_567,
            420,
            1920,
            1080,
            VideoCodec::Av1,
            true,
            b"av1-bitstream",
        )
        .unwrap();

        let frame = Frame::read_from(&mut Cursor::new(&sw.out)).unwrap();
        assert_eq!(frame.msg_type, MsgType::VideoFrame);
        assert_eq!(frame.seq, 55);
        let pkt = VideoFramePacket::decode_owned(frame.payload).unwrap();
        assert_eq!(pkt.frame_id, 9001);
        assert_eq!(pkt.timestamp_us, 1_234_567);
        assert_eq!(pkt.encode_us, 420);
        assert_eq!(pkt.width, 1920);
        assert_eq!(pkt.height, 1080);
        assert_eq!(pkt.codec, VideoCodec::Av1);
        assert!(pkt.is_keyframe);
        assert_eq!(pkt.data, b"av1-bitstream");

        // Oversized video frame header rejected
        assert!(matches!(
            VideoFramePacket::encode_framed_header(
                1,
                1,
                0,
                0,
                16,
                16,
                VideoCodec::H264,
                false,
                MAX_PAYLOAD_LEN
            ),
            Err(ProtoError::PayloadTooLarge(_))
        ));
    }

    #[test]
    fn cursor_shape_audio_and_clipboard_edge_cases() {
        let cursor = CursorShapePacket {
            width: 2,
            height: 2,
            hotspot_x: 1,
            hotspot_y: 0,
            visible: true,
            rgba: vec![255; 16],
        };
        let enc = cursor.encode();
        assert_eq!(CursorShapePacket::decode(&enc).unwrap(), cursor);
        assert_eq!(CursorShapePacket::decode_owned(enc).unwrap(), cursor);

        // Truncated cursor header
        assert!(CursorShapePacket::decode(&[0u8; 5]).is_err());

        // Cursor dimension > MAX_CURSOR_DIM rejected
        let huge_cursor = CursorShapePacket {
            width: MAX_CURSOR_DIM + 1,
            height: 1,
            hotspot_x: 0,
            hotspot_y: 0,
            visible: false,
            rgba: vec![],
        };
        assert!(matches!(
            CursorShapePacket::decode(&huge_cursor.encode()),
            Err(ProtoError::PayloadTooLarge(_))
        ));

        // RGBA length mismatch rejected
        let mut bad_rgba = cursor.encode();
        bad_rgba.pop();
        assert!(CursorShapePacket::decode(&bad_rgba).is_err());

        // AudioPacket Opus + invalid codec + truncated
        let opus = AudioPacket {
            codec: AudioCodec::Opus,
            channels: 1,
            sample_rate: 48_000,
            timestamp_us: 77,
            data: vec![1, 2, 3],
        };
        assert_eq!(AudioPacket::decode(&opus.encode()).unwrap(), opus);
        assert!(AudioPacket::decode(&[0u8; 4]).is_err());
        let mut bad_audio = opus.encode();
        bad_audio[0] = 99;
        assert!(matches!(
            AudioPacket::decode(&bad_audio),
            Err(ProtoError::UnknownMsgType(99))
        ));

        // Clipboard invalid UTF-8 MIME rejected
        let bad_clip = vec![2, 0, 0xFF, 0xFE, b'x'];
        assert!(ClipboardPayload::decode(&bad_clip).is_err());
    }

    #[test]
    fn connection_file_uri_and_ticket_edge_cases() {
        let mut cf = ConnectionFile {
            version: 1,
            file_type: ConnectionFile::TYPE_CONNECT.into(),
            host: "[::1]".into(),
            port: 9443,
            vm_id: "vm-01".into(),
            vm_name: Some("Dev".into()),
            tls: true,
            ticket: "tok.123".into(),
            expires_at: None,
            delete_after_open: true,
            server_url: None,
            auth_token: None,
        };
        assert!(cf.validate().is_ok());

        cf.version = 2;
        assert!(cf.validate().is_err());
        cf.version = 1;

        cf.file_type = "other".into();
        assert!(cf.validate().is_err());
        cf.file_type = ConnectionFile::TYPE_CONNECT.into();

        cf.port = 0;
        assert!(cf.validate().is_err());
        cf.port = 9443;

        cf.host = "-bad-host".into();
        assert!(cf.validate().is_err());
        cf.host = "good.host".into();

        cf.vm_id = "../escape".into();
        assert!(cf.validate().is_err());
        cf.vm_id = "vm-01".into();

        cf.ticket = "bad ticket!".into();
        assert!(cf.validate().is_err());

        // Host & loopback validation + display name sanitization
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("[::1]"));
        assert!(!is_loopback_host("10.0.0.1"));
        assert!(is_valid_host("[2001:db8::1]"));
        assert!(!is_valid_host("[not-an-ip]"));
        assert!(!is_valid_host("a..b"));

        let cleaned = sanitize_display_name(&format!("  \u{202E}VM\x07{}  ", "x".repeat(80)));
        assert!(!cleaned.contains('\u{202E}'));
        assert!(!cleaned.contains('\x07'));
        assert!(cleaned.chars().count() <= MAX_DISPLAY_NAME_CHARS);

        // IPv6 infinigpu:// URI and error cases
        let ipv6 = parse_infinigpu_uri("infinigpu://tok@[::1]:9444/vm1").unwrap();
        assert_eq!(ipv6.host, "[::1]");
        assert_eq!(ipv6.port, 9444);
        assert_eq!(ipv6.ticket, "tok");
        assert!(parse_infinigpu_uri("http://example.com").is_err());
        assert!(parse_infinigpu_uri("infinigpu://[::1").is_err());
        assert!(parse_infinigpu_uri("infinigpu://:9443").is_err());

        // ConnectionUri Debug redacts ticket & auth_token
        let parsed = parse_connection_uri(
            "infinibay://connect?host=gpu.example.com&port=9443&vm=vm-1&ticket=secretT&tls=0&token=secretA",
        )
        .unwrap();
        assert_eq!(parsed.tls, Some(false));
        let dbg = format!("{parsed:?}");
        assert!(!dbg.contains("secretT"));
        assert!(!dbg.contains("secretA"));
        assert!(dbg.contains("[REDACTED]"));

        // Ticket scopes & expired ticket rejection
        assert_eq!(TicketScope::parse("guest_icd"), Some(TicketScope::GuestIcd));
        assert_eq!(
            TicketScope::parse("guest_agent"),
            Some(TicketScope::GuestAgent)
        );
        assert_eq!(TicketScope::parse("unknown"), None);
        assert!(TicketScope::GuestIcd.allows(ClientKind::GuestIcd));
        assert!(!TicketScope::GuestIcd.allows(ClientKind::GuestAgent));
        assert!(TicketScope::GuestAgent.allows(ClientKind::GuestAgent));
        assert!(!TicketScope::GuestAgent.allows(ClientKind::GuestIcd));

        let expired = sign_ticket_with_scope("sec", "vm-1", 1, TicketScope::GuestIcd);
        assert!(verify_ticket_claims("sec", &expired).is_none());
        assert!(now_us() > 0);
    }
}
