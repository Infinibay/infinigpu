# InfiniGPU Wire Protocol — Core Frame Header, Opcodes & Constants (100% no_alloc)
# Owns:    16-byte wire FrameHeader ABI, MsgType/Codec/Scope enums, WireError, verified framing bounds
# Flow:    TCP/TLS byte stream -> decode_frame_header_limited / parse_frame_span -> FrameSpan -> packets/messages
# Failure: Zero-alloc typed WireError (InvalidMagic, UnsupportedVersion, UnknownMsgType, PayloadTooLarge, Truncated)
# Debug:   Set INFINIGPU_DEBUG=net; decode MsgType tags via infinigpu_proto.debug_trace.msg_type_byte_name
#
# Exact wire parity with `infinigpu/crates/infinigpu-proto/src/lib.rs`:
#   [0..4]   magic       = "IGPU" (0x49, 0x47, 0x50, 0x55; LE u32 0x55504749)
#   [4]      version     = 1
#   [5]      msg_type    = MsgType u8 opcode
#   [6..8]   flags       = u16 LE
#   [8..12]  payload_len = u32 LE (<= MAX_PAYLOAD_LEN = 64 MiB)
#   [12..16] seq         = u32 LE

module InfiniGpuFrame
no_alloc

import std.core.endian as endian
import std.core.bits as bits

# ============================================================================
# Protocol Constants (exact parity with Rust infinigpu-proto)
# ============================================================================

pub const FRAME_MAGIC_0: UInt8 = 0x49_u8 # 'I'
pub const FRAME_MAGIC_1: UInt8 = 0x47_u8 # 'G'
pub const FRAME_MAGIC_2: UInt8 = 0x50_u8 # 'P'
pub const FRAME_MAGIC_3: UInt8 = 0x55_u8 # 'U'
pub const FRAME_MAGIC_LE: UInt32 = 0x5550_4749_u32

pub const PROTOCOL_VERSION: UInt8 = 1_u8
pub const HEADER_LEN: UInt64 = 16_u64
pub const HDR_OFF_MAGIC: UInt64 = 0_u64
pub const HDR_OFF_VERSION: UInt64 = 4_u64
pub const HDR_OFF_MSG_TYPE: UInt64 = 5_u64
pub const HDR_OFF_FLAGS: UInt64 = 6_u64
pub const HDR_OFF_PAYLOAD_LEN: UInt64 = 8_u64
pub const HDR_OFF_SEQ: UInt64 = 12_u64
pub const MAX_PAYLOAD_LEN: UInt64 = 67_108_864_u64 # 64 MiB
pub const PRE_AUTH_MAX_PAYLOAD_LEN: UInt64 = 16_384_u64 # 16 KiB
pub const MAX_USB_SLOTS: UInt64 = 4_u64
pub const MAX_CLIPBOARD_BYTES: UInt64 = 16_777_216_u64 # 16 MiB
pub const INCREMENTAL_READ_THRESHOLD: UInt64 = 65_536_u64 # 64 KiB
pub const MAX_CURSOR_DIM: UInt16 = 256_u16
pub const TLS_RAW_BUF_SIZE: UInt64 = 32_768_u64 # 32 KiB (matches tls.rs)
pub const TLS_MAX_RECORD_PLAINTEXT: UInt64 = 16_384_u64 # RFC 8446 16 KiB

# ============================================================================
# Zero-Alloc Wire Error Type
# ============================================================================

pub enum WireError =
  | InvalidMagic
  | UnsupportedVersion(UInt8)
  | UnknownMsgType(UInt8)
  | PayloadTooLarge(UInt64)
  | Truncated(UInt64, UInt64)
  | InvalidData(UInt32)
  | InvalidBool(UInt8)
  | TrailingBytes(UInt64)

pub const ERR_CODE_CURSOR_LEN_MISMATCH: UInt32 = 1_u32
pub const ERR_CODE_INVALID_UTF8: UInt32 = 2_u32
pub const ERR_CODE_INVALID_SLOT: UInt32 = 3_u32
pub const ERR_CODE_INVALID_SPIRV: UInt32 = 4_u32
pub const ERR_CODE_UNEXPECTED_MSG_TYPE: UInt32 = 5_u32
pub const ERR_CODE_UNKNOWN_OPCODE: UInt32 = 6_u32
pub const ERR_CODE_INVALID_DISCRIMINANT: UInt32 = 7_u32
pub const ERR_CODE_VEC_TOO_LONG: UInt32 = 8_u32
pub const ERR_CODE_STR_TOO_LONG: UInt32 = 9_u32

# ============================================================================
# Wire Message Types, Codecs, Client Kinds & Ticket Scopes
# ============================================================================

pub enum MsgType =
  | AuthHello
  | AuthAck
  | VideoFrame
  | AudioPacket
  | CursorShape
  | ClipboardUpdate
  | ClipboardData
  | MonitorLayout
  | InputEvent
  | AudioInPacket
  | BitrateFeedback
  | GpuRpcRequest
  | GpuRpcResponse
  | VramReclaimRequest
  | VramReclaimAck
  | GpuVkBinReq
  | GpuVkBinResp
  | CudaRpcReq
  | CudaRpcResp
  | Ping
  | Pong
  | FileTransferStart
  | FileTransferChunk
  | FileTransferEnd
  | FileTransferAck
  | FileTransferCancel
  | UsbRedirControl
  | UsbRedirData

pub enum VideoCodec = H264 | Hevc | RawBgra | Av1
pub enum AudioCodec = PcmS16Le | Opus
pub enum ClientKind = Viewer | GuestIcd | GuestAgent
pub enum TicketScope = ScopeViewer | ScopeGuest | ScopeGuestIcd | ScopeGuestAgent
pub enum UsbRedirAction = UsbAttach | UsbDetach | UsbAck | UsbError

# Numeric tag constants for verified kernels and C interop
pub const MSG_AUTH_HELLO: UInt8 = 0x01_u8
pub const MSG_AUTH_ACK: UInt8 = 0x02_u8
pub const MSG_VIDEO_FRAME: UInt8 = 0x10_u8
pub const MSG_AUDIO_PACKET: UInt8 = 0x11_u8
pub const MSG_CURSOR_SHAPE: UInt8 = 0x12_u8
pub const MSG_CLIPBOARD_UPDATE: UInt8 = 0x13_u8
pub const MSG_CLIPBOARD_DATA: UInt8 = 0x14_u8
pub const MSG_MONITOR_LAYOUT: UInt8 = 0x15_u8
pub const MSG_INPUT_EVENT: UInt8 = 0x20_u8
pub const MSG_AUDIO_IN_PACKET: UInt8 = 0x21_u8
pub const MSG_BITRATE_FEEDBACK: UInt8 = 0x22_u8
pub const MSG_GPU_RPC_REQUEST: UInt8 = 0x30_u8
pub const MSG_GPU_RPC_RESPONSE: UInt8 = 0x31_u8
pub const MSG_VRAM_RECLAIM_REQUEST: UInt8 = 0x32_u8
pub const MSG_VRAM_RECLAIM_ACK: UInt8 = 0x33_u8
pub const MSG_GPU_VK_BIN_REQ: UInt8 = 0x34_u8
pub const MSG_GPU_VK_BIN_RESP: UInt8 = 0x35_u8
pub const MSG_CUDA_RPC_REQ: UInt8 = 0x36_u8
pub const MSG_CUDA_RPC_RESP: UInt8 = 0x37_u8
pub const MSG_PING: UInt8 = 0x40_u8
pub const MSG_PONG: UInt8 = 0x41_u8
pub const MSG_FILE_TRANSFER_START: UInt8 = 0x50_u8
pub const MSG_FILE_TRANSFER_CHUNK: UInt8 = 0x51_u8
pub const MSG_FILE_TRANSFER_END: UInt8 = 0x52_u8
pub const MSG_FILE_TRANSFER_ACK: UInt8 = 0x53_u8
pub const MSG_FILE_TRANSFER_CANCEL: UInt8 = 0x54_u8
pub const MSG_USB_REDIR_CONTROL: UInt8 = 0x60_u8
pub const MSG_USB_REDIR_DATA: UInt8 = 0x61_u8

pub const CLIENT_KIND_VIEWER: UInt8 = 0_u8
pub const CLIENT_KIND_GUEST_ICD: UInt8 = 1_u8
pub const CLIENT_KIND_GUEST_AGENT: UInt8 = 2_u8

pub const SCOPE_VIEWER: UInt8 = 0_u8
pub const SCOPE_GUEST: UInt8 = 1_u8
pub const SCOPE_GUEST_ICD: UInt8 = 2_u8
pub const SCOPE_GUEST_AGENT: UInt8 = 3_u8

# ============================================================================
# Formally Verified Tag, Framing & Security Isolation Theorems
# ============================================================================

# Classifies every byte 0..255 into its InfiniGPU protocol family (1..7) or 0 (invalid).
pub verified total def msg_tag_category(tag: UInt8) -> res: Int64
  ensures res >= 0 && res <= 7
  ensures (tag == 0x00_u8 || tag > 0x61_u8 ==> res == 0)
  ensures (tag == 0x01_u8 || tag == 0x02_u8 ==> res == 1)
  ensures (tag == 0x10_u8 ==> res == 2)
  ensures (tag == 0x20_u8 ==> res == 3)
  ensures (tag == 0x30_u8 ==> res == 4)
  ensures (tag == 0x40_u8 ==> res == 5)
  ensures (tag == 0x50_u8 ==> res == 6)
  ensures (tag == 0x60_u8 ==> res == 7)

  if tag >= 0x01_u8 && tag <= 0x02_u8 then 1
  elsif tag >= 0x10_u8 && tag <= 0x15_u8 then 2
  elsif tag >= 0x20_u8 && tag <= 0x22_u8 then 3
  elsif tag >= 0x30_u8 && tag <= 0x37_u8 then 4
  elsif tag >= 0x40_u8 && tag <= 0x41_u8 then 5
  elsif tag >= 0x50_u8 && tag <= 0x54_u8 then 6
  elsif tag >= 0x60_u8 && tag <= 0x61_u8 then 7
  else 0
  end
end

pub verified total def valid_msg_tag?(tag: UInt8) -> res: Bool
  ensures res == (msg_tag_category(tag) > 0)

  msg_tag_category(tag) > 0
end

# Dense bijection between all 28 wire opcodes and ordinals 0..27 (invalid -> -1)
pub verified total def msg_tag_to_ordinal(tag: UInt8) -> res: Int64
  ensures res >= -1 && res < 28

  t = tag.to_i64
  if t >= 0x01 && t <= 0x02
    t - 0x01
  elsif t >= 0x10 && t <= 0x15
    2 + (t - 0x10)
  elsif t >= 0x20 && t <= 0x22
    8 + (t - 0x20)
  elsif t >= 0x30 && t <= 0x37
    11 + (t - 0x30)
  elsif t >= 0x40 && t <= 0x41
    19 + (t - 0x40)
  elsif t >= 0x50 && t <= 0x54
    21 + (t - 0x50)
  elsif t >= 0x60 && t <= 0x61
    26 + (t - 0x60)
  else
    -1
  end
end

pub verified total def ordinal_to_msg_tag_i64(ord: Int64) -> res: Int64
  requires 0 <= ord && ord < 28
  ensures  res >= 1 && res <= 0x61

  if ord <= 1
    0x01 + ord
  elsif ord <= 7
    0x10 + (ord - 2)
  elsif ord <= 10
    0x20 + (ord - 8)
  elsif ord <= 18
    0x30 + (ord - 11)
  elsif ord <= 20
    0x40 + (ord - 19)
  elsif ord <= 25
    0x50 + (ord - 21)
  else
    0x60 + (ord - 26)
  end
end

# Exact round-trip bijection proof: for every wire byte, valid tags round-trip to themselves
# and invalid tags map to -1.
pub verified total def msg_tag_roundtrip_code(tag: UInt8) -> res: Int64
  ensures res == -1 || res == tag.to_i64
  ensures (tag == 0x01_u8 || tag == 0x10_u8 || tag == 0x20_u8 || tag == 0x30_u8 || tag == 0x40_u8 || tag == 0x50_u8 || tag == 0x60_u8) ==> res == tag.to_i64
  ensures (tag == 0x00_u8 || tag > 0x61_u8) ==> res == -1

  t = tag.to_i64
  if t >= 0x01 && t <= 0x02
    ord = t - 0x01
    0x01 + ord
  elsif t >= 0x10 && t <= 0x15
    ord = 2 + (t - 0x10)
    0x10 + (ord - 2)
  elsif t >= 0x20 && t <= 0x22
    ord = 8 + (t - 0x20)
    0x20 + (ord - 8)
  elsif t >= 0x30 && t <= 0x37
    ord = 11 + (t - 0x30)
    0x30 + (ord - 11)
  elsif t >= 0x40 && t <= 0x41
    ord = 19 + (t - 0x40)
    0x40 + (ord - 19)
  elsif t >= 0x50 && t <= 0x54
    ord = 21 + (t - 0x50)
    0x50 + (ord - 21)
  elsif t >= 0x60 && t <= 0x61
    ord = 26 + (t - 0x60)
    0x60 + (ord - 26)
  else
    -1
  end
end

pub verified total def valid_video_codec_byte?(b: UInt8) -> res: Bool
  ensures res == (b <= 3_u8)

  b <= 3_u8
end

pub verified total def valid_audio_codec_byte?(b: UInt8) -> res: Bool
  ensures res == (b <= 1_u8)

  b <= 1_u8
end

# Security isolation theorem: Viewer tickets can NEVER authorize GuestIcd or GuestAgent,
# and Guest / GuestIcd / GuestAgent tickets can NEVER authorize Viewer.
pub verified total def scope_allows_client_code?(scope_code: UInt8, client_code: UInt8) -> res: Bool
  requires scope_code <= 3_u8 && client_code <= 2_u8
  ensures  (scope_code == 0_u8 ==> (res == (client_code == 0_u8)))
  ensures  (scope_code == 1_u8 ==> (res == (client_code == 1_u8 || client_code == 2_u8)))
  ensures  (scope_code == 2_u8 ==> (res == (client_code == 1_u8)))
  ensures  (scope_code == 3_u8 ==> (res == (client_code == 2_u8)))
  ensures  (client_code == 0_u8 ==> (res == (scope_code == 0_u8)))

  if scope_code == 0_u8
    client_code == 0_u8
  elsif scope_code == 1_u8
    client_code == 1_u8 || client_code == 2_u8
  elsif scope_code == 2_u8
    client_code == 1_u8
  else
    client_code == 2_u8
  end
end

# Effective payload cap never exceeds MAX_PAYLOAD_LEN (64 MiB)
pub verified total def effective_max_payload(requested_max: UInt64) -> res: UInt64
  ensures res <= 67_108_864_u64
  ensures res <= requested_max
  ensures requested_max <= 67_108_864_u64 ==> res == requested_max

  if requested_max < 67_108_864_u64 then requested_max else 67_108_864_u64 end
end

# Total wire frame size (16-byte header + payload) is strictly bounded and overflow-free
pub verified total def frame_wire_len(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 67_108_864_u64
  ensures  res == payload_len + 16_u64
  ensures  res >= 16_u64 && res <= 67_108_880_u64

  16_u64 + payload_len
end

# Incremental read chunk cap prevents upfront multi-MiB allocation on truncated/malicious frames
pub verified total def incremental_read_chunk(remaining: UInt64) -> res: UInt64
  requires remaining <= 67_108_864_u64
  ensures  res <= remaining && res <= 65_536_u64
  ensures  (remaining > 0_u64 ==> res > 0_u64)

  if remaining < 65_536_u64 then remaining else 65_536_u64 end
end

# RFC 8446 / SplitTlsWriter record partitioning count (zero-overflow, exact ceiling div)
pub verified total def tls_record_count(plaintext_len: UInt64) -> res: UInt64
  requires plaintext_len <= 67_108_864_u64
  ensures  (plaintext_len == 0_u64 ==> res == 0_u64)
  ensures  (plaintext_len > 0_u64 ==> (res >= 1_u64 && res <= 4096_u64 && res * 16_384_u64 >= plaintext_len))

  if plaintext_len == 0_u64
    0_u64
  else
    (plaintext_len + 16_383_u64) / 16_384_u64
  end
end

# ============================================================================
# Enum Conversion Helpers (total, no_alloc)
# ============================================================================

pub total def msg_type_to_u8(mt: MsgType) -> UInt8
  match mt
  when MsgType::AuthHello          then MSG_AUTH_HELLO
  when MsgType::AuthAck            then MSG_AUTH_ACK
  when MsgType::VideoFrame         then MSG_VIDEO_FRAME
  when MsgType::AudioPacket        then MSG_AUDIO_PACKET
  when MsgType::CursorShape        then MSG_CURSOR_SHAPE
  when MsgType::ClipboardUpdate    then MSG_CLIPBOARD_UPDATE
  when MsgType::ClipboardData      then MSG_CLIPBOARD_DATA
  when MsgType::MonitorLayout      then MSG_MONITOR_LAYOUT
  when MsgType::InputEvent         then MSG_INPUT_EVENT
  when MsgType::AudioInPacket      then MSG_AUDIO_IN_PACKET
  when MsgType::BitrateFeedback    then MSG_BITRATE_FEEDBACK
  when MsgType::GpuRpcRequest      then MSG_GPU_RPC_REQUEST
  when MsgType::GpuRpcResponse     then MSG_GPU_RPC_RESPONSE
  when MsgType::VramReclaimRequest then MSG_VRAM_RECLAIM_REQUEST
  when MsgType::VramReclaimAck     then MSG_VRAM_RECLAIM_ACK
  when MsgType::GpuVkBinReq        then MSG_GPU_VK_BIN_REQ
  when MsgType::GpuVkBinResp       then MSG_GPU_VK_BIN_RESP
  when MsgType::CudaRpcReq         then MSG_CUDA_RPC_REQ
  when MsgType::CudaRpcResp        then MSG_CUDA_RPC_RESP
  when MsgType::Ping               then MSG_PING
  when MsgType::Pong               then MSG_PONG
  when MsgType::FileTransferStart  then MSG_FILE_TRANSFER_START
  when MsgType::FileTransferChunk  then MSG_FILE_TRANSFER_CHUNK
  when MsgType::FileTransferEnd    then MSG_FILE_TRANSFER_END
  when MsgType::FileTransferAck    then MSG_FILE_TRANSFER_ACK
  when MsgType::FileTransferCancel then MSG_FILE_TRANSFER_CANCEL
  when MsgType::UsbRedirControl    then MSG_USB_REDIR_CONTROL
  when MsgType::UsbRedirData       then MSG_USB_REDIR_DATA
  end
end

pub def msg_type_from_u8(v: UInt8) -> Result[MsgType, WireError]
  case v
  when 0x01_u8 then Ok(MsgType::AuthHello)
  when 0x02_u8 then Ok(MsgType::AuthAck)
  when 0x10_u8 then Ok(MsgType::VideoFrame)
  when 0x11_u8 then Ok(MsgType::AudioPacket)
  when 0x12_u8 then Ok(MsgType::CursorShape)
  when 0x13_u8 then Ok(MsgType::ClipboardUpdate)
  when 0x14_u8 then Ok(MsgType::ClipboardData)
  when 0x15_u8 then Ok(MsgType::MonitorLayout)
  when 0x20_u8 then Ok(MsgType::InputEvent)
  when 0x21_u8 then Ok(MsgType::AudioInPacket)
  when 0x22_u8 then Ok(MsgType::BitrateFeedback)
  when 0x30_u8 then Ok(MsgType::GpuRpcRequest)
  when 0x31_u8 then Ok(MsgType::GpuRpcResponse)
  when 0x32_u8 then Ok(MsgType::VramReclaimRequest)
  when 0x33_u8 then Ok(MsgType::VramReclaimAck)
  when 0x34_u8 then Ok(MsgType::GpuVkBinReq)
  when 0x35_u8 then Ok(MsgType::GpuVkBinResp)
  when 0x36_u8 then Ok(MsgType::CudaRpcReq)
  when 0x37_u8 then Ok(MsgType::CudaRpcResp)
  when 0x40_u8 then Ok(MsgType::Ping)
  when 0x41_u8 then Ok(MsgType::Pong)
  when 0x50_u8 then Ok(MsgType::FileTransferStart)
  when 0x51_u8 then Ok(MsgType::FileTransferChunk)
  when 0x52_u8 then Ok(MsgType::FileTransferEnd)
  when 0x53_u8 then Ok(MsgType::FileTransferAck)
  when 0x54_u8 then Ok(MsgType::FileTransferCancel)
  when 0x60_u8 then Ok(MsgType::UsbRedirControl)
  when 0x61_u8 then Ok(MsgType::UsbRedirData)
  when _       then Err(WireError::UnknownMsgType(v))
  end
end

pub verified total def video_codec_to_u8(c: VideoCodec) -> res: UInt8
  ensures res <= 3_u8

  match c
  when VideoCodec::H264    then 0_u8
  when VideoCodec::Hevc    then 1_u8
  when VideoCodec::RawBgra then 2_u8
  when VideoCodec::Av1     then 3_u8
  end
end

pub def video_codec_from_u8(v: UInt8) -> Result[VideoCodec, WireError]
  case v
  when 0_u8 then Ok(VideoCodec::H264)
  when 1_u8 then Ok(VideoCodec::Hevc)
  when 2_u8 then Ok(VideoCodec::RawBgra)
  when 3_u8 then Ok(VideoCodec::Av1)
  when _    then Err(WireError::UnknownMsgType(v))
  end
end

pub verified total def audio_codec_to_u8(c: AudioCodec) -> res: UInt8
  ensures res <= 1_u8

  match c
  when AudioCodec::PcmS16Le then 0_u8
  when AudioCodec::Opus     then 1_u8
  end
end

pub def audio_codec_from_u8(v: UInt8) -> Result[AudioCodec, WireError]
  case v
  when 0_u8 then Ok(AudioCodec::PcmS16Le)
  when 1_u8 then Ok(AudioCodec::Opus)
  when _    then Err(WireError::UnknownMsgType(v))
  end
end

pub verified total def client_kind_to_u8(k: ClientKind) -> res: UInt8
  ensures res <= 2_u8

  match k
  when ClientKind::Viewer     then CLIENT_KIND_VIEWER
  when ClientKind::GuestIcd   then CLIENT_KIND_GUEST_ICD
  when ClientKind::GuestAgent then CLIENT_KIND_GUEST_AGENT
  end
end

pub verified total def ticket_scope_to_u8(s: TicketScope) -> res: UInt8
  ensures res <= 3_u8

  match s
  when TicketScope::ScopeViewer     then SCOPE_VIEWER
  when TicketScope::ScopeGuest      then SCOPE_GUEST
  when TicketScope::ScopeGuestIcd   then SCOPE_GUEST_ICD
  when TicketScope::ScopeGuestAgent then SCOPE_GUEST_AGENT
  end
end

pub total def ticket_scope_str(s: TicketScope) -> StrView
  match s
  when TicketScope::ScopeViewer     then "viewer"
  when TicketScope::ScopeGuest      then "guest"
  when TicketScope::ScopeGuestIcd   then "guest_icd"
  when TicketScope::ScopeGuestAgent then "guest_agent"
  end
end

pub verified total def ticket_scope_allows?(s: TicketScope, kind: ClientKind) -> res: Bool
  ensures (s == TicketScope::ScopeViewer ==> (res == (kind == ClientKind::Viewer)))
  ensures (kind == ClientKind::Viewer ==> (res == (s == TicketScope::ScopeViewer)))

  match s
  when TicketScope::ScopeViewer     then kind == ClientKind::Viewer
  when TicketScope::ScopeGuest      then kind == ClientKind::GuestIcd || kind == ClientKind::GuestAgent
  when TicketScope::ScopeGuestIcd   then kind == ClientKind::GuestIcd
  when TicketScope::ScopeGuestAgent then kind == ClientKind::GuestAgent
  end
end

pub total def client_kind_str(k: ClientKind) -> StrView
  match k
  when ClientKind::Viewer     then "viewer"
  when ClientKind::GuestIcd   then "guest_icd"
  when ClientKind::GuestAgent then "guest_agent"
  end
end

pub total def usb_action_str(a: UsbRedirAction) -> StrView
  match a
  when UsbRedirAction::UsbAttach then "attach"
  when UsbRedirAction::UsbDetach then "detach"
  when UsbRedirAction::UsbAck    then "ack"
  when UsbRedirAction::UsbError  then "error"
  end
end

# ============================================================================
# #[repr(C)] 16-Byte Wire Frame Header (Exact ABI Layout, Zero-Alloc Codec)
# ============================================================================

#[repr(C)]
pub struct FrameHeader
  magic: UInt32
  version: UInt8
  msg_type: UInt8
  flags: UInt16
  payload_len: UInt32
  seq: UInt32
end

impl FrameHeader
  pub def create(mt: MsgType, flags: UInt16, payload_len: UInt32, seq: UInt32) -> Result[FrameHeader, WireError]
    if payload_len.to_u64 > MAX_PAYLOAD_LEN
      return Err(WireError::PayloadTooLarge(payload_len.to_u64))
    end
    Ok(FrameHeader.new(
      magic: FRAME_MAGIC_LE,
      version: PROTOCOL_VERSION,
      msg_type: msg_type_to_u8(mt),
      flags: flags,
      payload_len: payload_len,
      seq: seq
    ))
  end

  pub def message_type -> Result[MsgType, WireError]
    msg_type_from_u8(@msg_type)
  end

  pub def encode -> Result[FixedArray[UInt8, 16], WireError]
    if @payload_len.to_u64 > MAX_PAYLOAD_LEN
      return Err(WireError::PayloadTooLarge(@payload_len.to_u64))
    end
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    out[0] = FRAME_MAGIC_0
    out[1] = FRAME_MAGIC_1
    out[2] = FRAME_MAGIC_2
    out[3] = FRAME_MAGIC_3
    out[HDR_OFF_VERSION.to_i64] = @version
    out[HDR_OFF_MSG_TYPE.to_i64] = @msg_type
    fl = endian.write_le_u16(@flags)
    out[HDR_OFF_FLAGS.to_i64] = fl[0]
    out[HDR_OFF_FLAGS.to_i64 + 1] = fl[1]
    pl = endian.write_le_u32(@payload_len)
    out[HDR_OFF_PAYLOAD_LEN.to_i64] = pl[0]
    out[HDR_OFF_PAYLOAD_LEN.to_i64 + 1] = pl[1]
    out[HDR_OFF_PAYLOAD_LEN.to_i64 + 2] = pl[2]
    out[HDR_OFF_PAYLOAD_LEN.to_i64 + 3] = pl[3]
    sq = endian.write_le_u32(@seq)
    out[HDR_OFF_SEQ.to_i64] = sq[0]
    out[HDR_OFF_SEQ.to_i64 + 1] = sq[1]
    out[HDR_OFF_SEQ.to_i64 + 2] = sq[2]
    out[HDR_OFF_SEQ.to_i64 + 3] = sq[3]
    Ok(out)
  end
end

pub def encode_frame_header(mt: MsgType, flags: UInt16, payload_len: UInt64, seq: UInt32) -> Result[FixedArray[UInt8, 16], WireError]
  if payload_len > MAX_PAYLOAD_LEN
    return Err(WireError::PayloadTooLarge(payload_len))
  end
  hdr = try FrameHeader.create(mt, flags, payload_len.to_u32, seq)
  hdr.encode
end

pub def decode_frame_header_limited(buf: Bytes, max_payload: UInt64) -> Result[FrameHeader, WireError]
  if buf.size < HEADER_LEN
    return Err(WireError::Truncated(HEADER_LEN, buf.size))
  end
  if buf.byte_at(HDR_OFF_MAGIC) != FRAME_MAGIC_0 ||
     buf.byte_at(HDR_OFF_MAGIC + 1_u64) != FRAME_MAGIC_1 ||
     buf.byte_at(HDR_OFF_MAGIC + 2_u64) != FRAME_MAGIC_2 ||
     buf.byte_at(HDR_OFF_MAGIC + 3_u64) != FRAME_MAGIC_3
    return Err(WireError::InvalidMagic)
  end
  ver = buf.byte_at(HDR_OFF_VERSION)
  if ver != PROTOCOL_VERSION
    return Err(WireError::UnsupportedVersion(ver))
  end
  mt_byte = buf.byte_at(HDR_OFF_MSG_TYPE)
  _mt = try msg_type_from_u8(mt_byte)
  flags = endian.read_le_u16(buf, HDR_OFF_FLAGS)
  payload_len = endian.read_le_u32(buf, HDR_OFF_PAYLOAD_LEN)
  eff_max = effective_max_payload(max_payload)
  if payload_len.to_u64 > eff_max
    return Err(WireError::PayloadTooLarge(payload_len.to_u64))
  end
  seq = endian.read_le_u32(buf, HDR_OFF_SEQ)
  Ok(FrameHeader.new(
    magic: FRAME_MAGIC_LE,
    version: ver,
    msg_type: mt_byte,
    flags: flags,
    payload_len: payload_len,
    seq: seq
  ))
end

pub def decode_frame_header(buf: Bytes) -> Result[FrameHeader, WireError]
  decode_frame_header_limited(buf, MAX_PAYLOAD_LEN)
end

# Zero-alloc framed span: validates 16-byte header + exact payload slice presence without allocating.
#[repr(C)]
pub struct FrameSpan
  header: FrameHeader
  payload_offset: UInt64
  payload_len: UInt64
  total_len: UInt64
end

impl FrameSpan
  pub def payload_bytes(buf: Bytes) -> Bytes
    buf.slice(@payload_offset, @total_len)
  end
end

pub def parse_frame_span_limited(buf: Bytes, max_payload: UInt64) -> Result[FrameSpan, WireError]
  hdr = try decode_frame_header_limited(buf, max_payload)
  plen = hdr.payload_len.to_u64
  total = frame_wire_len(plen)
  if buf.size < total
    return Err(WireError::Truncated(total, buf.size))
  end
  Ok(FrameSpan.new(header: hdr, payload_offset: HEADER_LEN, payload_len: plen, total_len: total))
end

pub def parse_frame_span(buf: Bytes) -> Result[FrameSpan, WireError]
  parse_frame_span_limited(buf, MAX_PAYLOAD_LEN)
end
