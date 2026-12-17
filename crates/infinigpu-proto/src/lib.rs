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
    InputEvent = 0x20,
    AudioInPacket = 0x21,
    GpuRpcRequest = 0x30,
    GpuRpcResponse = 0x31,
    VramReclaimRequest = 0x32,
    VramReclaimAck = 0x33,
    Ping = 0x40,
    Pong = 0x41,
    FileTransferStart = 0x50,
    FileTransferChunk = 0x51,
    FileTransferEnd = 0x52,
    FileTransferAck = 0x53,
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
            0x20 => Ok(Self::InputEvent),
            0x21 => Ok(Self::AudioInPacket),
            0x30 => Ok(Self::GpuRpcRequest),
            0x31 => Ok(Self::GpuRpcResponse),
            0x32 => Ok(Self::VramReclaimRequest),
            0x33 => Ok(Self::VramReclaimAck),
            0x40 => Ok(Self::Ping),
            0x41 => Ok(Self::Pong),
            0x50 => Ok(Self::FileTransferStart),
            0x51 => Ok(Self::FileTransferChunk),
            0x52 => Ok(Self::FileTransferEnd),
            0x53 => Ok(Self::FileTransferAck),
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
}

impl TryFrom<u8> for VideoCodec {
    type Error = ProtoError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::H264),
            1 => Ok(Self::Hevc),
            2 => Ok(Self::RawBgra),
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputEvent {
    MouseMove { x: i32, y: i32, absolute: bool },
    MouseButton { button: u8, pressed: bool },
    MouseWheel { dx: i16, dy: i16 },
    Key { scancode: u32, pressed: bool },
    Clipboard { text: String },
    Resize { width: u16, height: u16 },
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

pub fn sign_ticket(secret: &str, vm_id: &str, expires_unix_s: u64) -> String {
    let body = format!("{vm_id}.{expires_unix_s}");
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
    for &b in bytes {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            b'=' => break,
            _ => return None,
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

#[derive(Deserialize)]
struct BackendSessionTicketPayload {
    mid: String,
    exp: u64,
}

fn verify_backend_session_ticket(secret: &str, payload_b64: &str, sig_b64: &str) -> Option<(String, u64)> {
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
    Some((payload.mid, exp_s))
}

pub fn verify_ticket(secret: &str, ticket: &str) -> Option<(String, u64)> {
    // Support both ticket formats:
    // 1. Backend InfiniGpuSessionManager: `<base64url(json)>.<base64url(hmac_sha256)>` (2 parts)
    // 2. Native Rust `mint_ticket`: `<vm_id>.<exp_secs>.<hex(hmac_sha256)>` (3 parts)
    let dot_count = ticket.bytes().filter(|&b| b == b'.').count();
    if dot_count == 1 {
        let (payload_b64, sig_b64) = ticket.split_once('.')?;
        return verify_backend_session_ticket(secret, payload_b64, sig_b64);
    }

    let mut parts = ticket.rsplitn(3, '.');
    let sig_hex = parts.next()?;
    let exp_str = parts.next()?;
    let vm_id = parts.next()?;
    let exp: u64 = exp_str.parse().ok()?;
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    if exp < now_s {
        return None;
    }
    let expected_sig = hex::decode(sig_hex).ok()?;
    let body = format!("{vm_id}.{exp_str}");
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).ok()?;
    mac.update(body.as_bytes());
    mac.verify_slice(&expected_sig).ok()?;
    Some((vm_id.to_string(), exp))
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
    let (host, port) = match host_port.rfind(':') {
        Some(idx) => {
            let p = host_port[idx + 1..]
                .parse::<u16>()
                .map_err(|_| ProtoError::InvalidUri("invalid port".into()))?;
            (host_port[..idx].to_string(), p)
        }
        None => (host_port.to_string(), 9443),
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
}
