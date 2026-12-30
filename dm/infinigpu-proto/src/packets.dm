# InfiniGPU Wire Protocol — Hot-Path Zero-Alloc Binary Packet Framing (100% no_alloc)
# Owns:    Zero-alloc binary meta/span codecs for Video, Audio, Cursor, Clipboard, FileChunk, UsbData & SIMD scanner
# Flow:    Frame payload Bytes -> decode_*_span / decode_*_view -> zero-copy spans; encode_video_framed_header -> wire
# Failure: Returns typed frame.WireError (Truncated, PayloadTooLarge, InvalidData) with zero heap allocations
# Debug:   Set INFINIGPU_DEBUG=video,net; decode codec tags via infinigpu_proto.debug_trace.codec_name
#
# Exact wire parity with Rust `infinigpu-proto/src/lib.rs`:
#   - VideoFramePacket (26-byte meta, 42-byte combined FrameHeader + meta stack buffer)
#   - AudioPacket      (16-byte meta: codec, channels, reserved flags, sample_rate, timestamp_us)
#   - CursorShapePacket (12-byte meta: w, h, hot_x, hot_y, flags; RGBA = w*h*4, max 256x256)
#   - ClipboardPayload  (2-byte mime_len LE + UTF-8 MIME + raw bytes <= 16 MiB)
#   - FileTransferChunk (4-byte transfer_id LE + raw chunk bytes)
#   - UsbRedirData      (1-byte slot + raw usbredir bytes)

module InfiniGpuPackets
no_alloc

import std.core.endian as endian
import std.core.simd as simd
import frame as frame

# ============================================================================
# Packet Header Size Constants
# ============================================================================

pub const VIDEO_META_LEN: UInt64 = 26_u64
pub const VIDEO_FRAMED_HDR_LEN: UInt64 = 42_u64 # 16 + 26
pub const AUDIO_META_LEN: UInt64 = 16_u64
pub const CURSOR_META_LEN: UInt64 = 12_u64
pub const CLIPBOARD_HDR_LEN: UInt64 = 2_u64
pub const FILE_CHUNK_META_LEN: UInt64 = 4_u64
pub const USB_DATA_META_LEN: UInt64 = 1_u64

# Named wire byte offsets & bit flags for binary packet headers
const VIDEO_OFF_FRAME_ID: UInt64 = 0_u64
const VIDEO_OFF_TIMESTAMP_US: UInt64 = 8_u64
const VIDEO_OFF_ENCODE_US: UInt64 = 16_u64
const VIDEO_OFF_WIDTH: UInt64 = 20_u64
const VIDEO_OFF_HEIGHT: UInt64 = 22_u64
const VIDEO_OFF_CODEC: UInt64 = 24_u64
const VIDEO_OFF_IS_KEYFRAME: UInt64 = 25_u64
const VIDEO_FLAG_KEYFRAME: UInt8 = 1_u8

const AUDIO_OFF_CODEC: UInt64 = 0_u64
const AUDIO_OFF_CHANNELS: UInt64 = 1_u64
const AUDIO_OFF_FLAGS: UInt64 = 2_u64
const AUDIO_OFF_SAMPLE_RATE: UInt64 = 4_u64
const AUDIO_OFF_TIMESTAMP_US: UInt64 = 8_u64

const CURSOR_OFF_WIDTH: UInt64 = 0_u64
const CURSOR_OFF_HEIGHT: UInt64 = 2_u64
const CURSOR_OFF_HOTSPOT_X: UInt64 = 4_u64
const CURSOR_OFF_HOTSPOT_Y: UInt64 = 6_u64
const CURSOR_OFF_FLAGS: UInt64 = 8_u64
const CURSOR_FLAG_VISIBLE: UInt32 = 1_u32

# ============================================================================
# Formally Verified Packet Length, Overflow & Bounds Theorems
# ============================================================================

pub verified total def video_payload_len(data_len: UInt64) -> res: UInt64
  requires data_len <= 67_108_838_u64
  ensures  res == data_len + 26_u64
  ensures  res >= 26_u64 && res <= 67_108_864_u64

  26_u64 + data_len
end

pub verified total def video_framed_wire_len(data_len: UInt64) -> res: UInt64
  requires data_len <= 67_108_838_u64
  ensures  res == data_len + 42_u64
  ensures  res >= 42_u64 && res <= 67_108_880_u64

  42_u64 + data_len
end

pub verified total def audio_payload_len(data_len: UInt64) -> res: UInt64
  requires data_len <= 67_108_848_u64
  ensures  res == data_len + 16_u64
  ensures  res >= 16_u64 && res <= 67_108_864_u64

  16_u64 + data_len
end

pub verified total def cursor_rgba_bytes(width: UInt16, height: UInt16) -> res: UInt64
  requires width <= 256_u16 && height <= 256_u16
  ensures  res == width.to_u64 * height.to_u64 * 4_u64
  ensures  res <= 262_144_u64
  ensures  (res % 4_u64) == 0_u64

  width.to_u64 * height.to_u64 * 4_u64
end

pub verified total def cursor_wire_len(width: UInt16, height: UInt16) -> res: UInt64
  requires width <= 256_u16 && height <= 256_u16
  ensures  res == 12_u64 + width.to_u64 * height.to_u64 * 4_u64
  ensures  res >= 12_u64 && res <= 262_156_u64

  12_u64 + cursor_rgba_bytes(width, height)
end

pub verified total def clipboard_wire_len(mime_len: UInt64, data_len: UInt64) -> res: UInt64
  requires mime_len <= 65_535_u64 && data_len <= 16_777_216_u64
  ensures  res == 2_u64 + mime_len + data_len
  ensures  res >= 2_u64 && res <= 16_842_753_u64

  2_u64 + mime_len + data_len
end

pub verified total def file_chunk_wire_len(data_len: UInt64) -> res: UInt64
  requires data_len <= 67_108_860_u64
  ensures  res == 4_u64 + data_len
  ensures  res >= 4_u64 && res <= 67_108_864_u64

  4_u64 + data_len
end

pub verified total def usb_data_wire_len(data_len: UInt64) -> res: UInt64
  requires data_len <= 67_108_863_u64
  ensures  res == 1_u64 + data_len
  ensures  res >= 1_u64 && res <= 67_108_864_u64

  1_u64 + data_len
end

pub verified total def valid_usb_slot?(slot: UInt8) -> res: Bool
  ensures res == (slot < 4_u8)

  slot < 4_u8
end

# ============================================================================
# 1. VideoFramePacket — Hot-Path #[repr(C)] Meta & 42-Byte Framed Header
# ============================================================================

#[repr(C)]
pub struct VideoFrameMeta
  frame_id: UInt64
  timestamp_us: UInt64
  encode_us: UInt32
  width: UInt16
  height: UInt16
  codec: UInt8
  is_keyframe: UInt8
end

impl VideoFrameMeta
  pub def create(
    frame_id: UInt64,
    timestamp_us: UInt64,
    encode_us: UInt32,
    width: UInt16,
    height: UInt16,
    codec: frame.VideoCodec,
    is_keyframe: Bool
  ) -> VideoFrameMeta
    VideoFrameMeta.new(
      frame_id: frame_id,
      timestamp_us: timestamp_us,
      encode_us: encode_us,
      width: width,
      height: height,
      codec: frame.video_codec_to_u8(codec),
      is_keyframe: if is_keyframe then 1_u8 else 0_u8 end
    )
  end

  pub def video_codec -> Result[frame.VideoCodec, frame.WireError]
    frame.video_codec_from_u8(@codec)
  end

  pub def keyframe? -> Bool = (@is_keyframe & VIDEO_FLAG_KEYFRAME) != 0_u8

  pub def encode_meta -> FixedArray[UInt8, 26]
    out: FixedArray[UInt8, 26] = FixedArray.filled(0_u8)
    f_b = endian.write_le_u64(@frame_id)
    t_b = endian.write_le_u64(@timestamp_us)
    e_b = endian.write_le_u32(@encode_us)
    w_b = endian.write_le_u16(@width)
    h_b = endian.write_le_u16(@height)
    for i in 0...8
      out[VIDEO_OFF_FRAME_ID.to_i64 + i] = f_b[i]
      out[VIDEO_OFF_TIMESTAMP_US.to_i64 + i] = t_b[i]
    end
    out[VIDEO_OFF_ENCODE_US.to_i64] = e_b[0]
    out[VIDEO_OFF_ENCODE_US.to_i64 + 1] = e_b[1]
    out[VIDEO_OFF_ENCODE_US.to_i64 + 2] = e_b[2]
    out[VIDEO_OFF_ENCODE_US.to_i64 + 3] = e_b[3]
    out[VIDEO_OFF_WIDTH.to_i64] = w_b[0]
    out[VIDEO_OFF_WIDTH.to_i64 + 1] = w_b[1]
    out[VIDEO_OFF_HEIGHT.to_i64] = h_b[0]
    out[VIDEO_OFF_HEIGHT.to_i64 + 1] = h_b[1]
    out[VIDEO_OFF_CODEC.to_i64] = @codec
    out[VIDEO_OFF_IS_KEYFRAME.to_i64] = if (@is_keyframe & VIDEO_FLAG_KEYFRAME) != 0_u8 then 1_u8 else 0_u8 end
    out
  end
end

# Exact parity with Rust `VideoFramePacket::encode_framed_header`:
# Encodes the 16-byte Frame header + 26-byte VideoFrameMeta into a 42-byte stack array (0 allocs).
pub def encode_video_framed_header(
  seq: UInt32,
  frame_id: UInt64,
  timestamp_us: UInt64,
  encode_us: UInt32,
  width: UInt16,
  height: UInt16,
  codec: frame.VideoCodec,
  is_keyframe: Bool,
  data_len: UInt64
) -> Result[FixedArray[UInt8, 42], frame.WireError]
  if data_len > frame.MAX_PAYLOAD_LEN - VIDEO_META_LEN
    sat_len = if data_len > frame.MAX_PAYLOAD_LEN then data_len else VIDEO_META_LEN + data_len end
    return Err(frame.WireError::PayloadTooLarge(sat_len))
  end
  payload_len = video_payload_len(data_len)
  fhdr = try frame.encode_frame_header(frame.MsgType::VideoFrame, 0_u16, payload_len, seq)
  meta = VideoFrameMeta.create(frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe)
  mbytes = meta.encode_meta

  out: FixedArray[UInt8, 42] = FixedArray.filled(0_u8)
  for i in 0...16
    out[i] = fhdr[i]
  end
  for j in 0...26
    out[16 + j] = mbytes[j]
  end
  Ok(out)
end

#[repr(C)]
pub struct VideoFrameSpan
  meta: VideoFrameMeta
  data_offset: UInt64
  data_len: UInt64
end

impl VideoFrameSpan
  pub def data_bytes(buf: Bytes) -> Bytes
    buf.slice(@data_offset, @data_offset + @data_len)
  end
end

pub def decode_video_meta(buf: Bytes) -> Result[VideoFrameMeta, frame.WireError]
  if buf.size < VIDEO_META_LEN
    return Err(frame.WireError::Truncated(VIDEO_META_LEN, buf.size))
  end
  frame_id = endian.read_le_u64(buf, VIDEO_OFF_FRAME_ID)
  timestamp_us = endian.read_le_u64(buf, VIDEO_OFF_TIMESTAMP_US)
  encode_us = endian.read_le_u32(buf, VIDEO_OFF_ENCODE_US)
  width = endian.read_le_u16(buf, VIDEO_OFF_WIDTH)
  height = endian.read_le_u16(buf, VIDEO_OFF_HEIGHT)
  codec_b = buf.byte_at(VIDEO_OFF_CODEC)
  _codec = try frame.video_codec_from_u8(codec_b)
  is_kf = if (buf.byte_at(VIDEO_OFF_IS_KEYFRAME) & VIDEO_FLAG_KEYFRAME) != 0_u8 then 1_u8 else 0_u8 end
  Ok(VideoFrameMeta.new(
    frame_id: frame_id,
    timestamp_us: timestamp_us,
    encode_us: encode_us,
    width: width,
    height: height,
    codec: codec_b,
    is_keyframe: is_kf
  ))
end

pub def decode_video_span(buf: Bytes) -> Result[VideoFrameSpan, frame.WireError]
  meta = try decode_video_meta(buf)
  Ok(VideoFrameSpan.new(meta: meta, data_offset: VIDEO_META_LEN, data_len: buf.size - VIDEO_META_LEN))
end

# ============================================================================
# 2. AudioPacket — Hot-Path #[repr(C)] 16-Byte Meta & Zero-Copy View
# ============================================================================

#[repr(C)]
pub struct AudioPacketMeta
  codec: UInt8
  channels: UInt8
  flags: UInt16
  sample_rate: UInt32
  timestamp_us: UInt64
end

impl AudioPacketMeta
  pub def create(codec: frame.AudioCodec, channels: UInt8, sample_rate: UInt32, timestamp_us: UInt64) -> AudioPacketMeta
    AudioPacketMeta.new(
      codec: frame.audio_codec_to_u8(codec),
      channels: channels,
      flags: 0_u16,
      sample_rate: sample_rate,
      timestamp_us: timestamp_us
    )
  end

  pub def audio_codec -> Result[frame.AudioCodec, frame.WireError]
    frame.audio_codec_from_u8(@codec)
  end

  pub def encode_meta -> FixedArray[UInt8, 16]
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    out[AUDIO_OFF_CODEC.to_i64] = @codec
    out[AUDIO_OFF_CHANNELS.to_i64] = @channels
    fl = endian.write_le_u16(@flags)
    out[AUDIO_OFF_FLAGS.to_i64] = fl[0]
    out[AUDIO_OFF_FLAGS.to_i64 + 1] = fl[1]
    sr = endian.write_le_u32(@sample_rate)
    out[AUDIO_OFF_SAMPLE_RATE.to_i64] = sr[0]
    out[AUDIO_OFF_SAMPLE_RATE.to_i64 + 1] = sr[1]
    out[AUDIO_OFF_SAMPLE_RATE.to_i64 + 2] = sr[2]
    out[AUDIO_OFF_SAMPLE_RATE.to_i64 + 3] = sr[3]
    ts = endian.write_le_u64(@timestamp_us)
    for i in 0...8
      out[AUDIO_OFF_TIMESTAMP_US.to_i64 + i] = ts[i]
    end
    out
  end
end

#[repr(C)]
pub struct AudioPacketSpan
  meta: AudioPacketMeta
  data_offset: UInt64
  data_len: UInt64
end

impl AudioPacketSpan
  pub def data_bytes(buf: Bytes) -> Bytes
    buf.slice(@data_offset, @data_offset + @data_len)
  end
end

pub def decode_audio_meta(buf: Bytes) -> Result[AudioPacketMeta, frame.WireError]
  if buf.size < AUDIO_META_LEN
    return Err(frame.WireError::Truncated(AUDIO_META_LEN, buf.size))
  end
  codec_b = buf.byte_at(AUDIO_OFF_CODEC)
  _codec = try frame.audio_codec_from_u8(codec_b)
  channels = buf.byte_at(AUDIO_OFF_CHANNELS)
  flags = endian.read_le_u16(buf, AUDIO_OFF_FLAGS)
  sample_rate = endian.read_le_u32(buf, AUDIO_OFF_SAMPLE_RATE)
  timestamp_us = endian.read_le_u64(buf, AUDIO_OFF_TIMESTAMP_US)
  Ok(AudioPacketMeta.new(
    codec: codec_b,
    channels: channels,
    flags: flags,
    sample_rate: sample_rate,
    timestamp_us: timestamp_us
  ))
end

pub def decode_audio_span(buf: Bytes) -> Result[AudioPacketSpan, frame.WireError]
  meta = try decode_audio_meta(buf)
  Ok(AudioPacketSpan.new(meta: meta, data_offset: AUDIO_META_LEN, data_len: buf.size - AUDIO_META_LEN))
end

# ============================================================================
# 3. CursorShapePacket — Hot-Path #[repr(C)] 12-Byte Meta & Zero-Copy View
# ============================================================================

#[repr(C)]
pub struct CursorShapeMeta
  width: UInt16
  height: UInt16
  hotspot_x: UInt16
  hotspot_y: UInt16
  flags: UInt32
end

impl CursorShapeMeta
  pub def create(width: UInt16, height: UInt16, hotspot_x: UInt16, hotspot_y: UInt16, visible: Bool) -> CursorShapeMeta
    CursorShapeMeta.new(
      width: width,
      height: height,
      hotspot_x: hotspot_x,
      hotspot_y: hotspot_y,
      flags: if visible then CURSOR_FLAG_VISIBLE else 0_u32 end
    )
  end

  pub def visible? -> Bool = (@flags & CURSOR_FLAG_VISIBLE) != 0_u32

  pub def encode_meta -> FixedArray[UInt8, 12]
    out: FixedArray[UInt8, 12] = FixedArray.filled(0_u8)
    wb = endian.write_le_u16(@width)
    hb = endian.write_le_u16(@height)
    xb = endian.write_le_u16(@hotspot_x)
    yb = endian.write_le_u16(@hotspot_y)
    fb = endian.write_le_u32(@flags)
    out[CURSOR_OFF_WIDTH.to_i64] = wb[0]
    out[CURSOR_OFF_WIDTH.to_i64 + 1] = wb[1]
    out[CURSOR_OFF_HEIGHT.to_i64] = hb[0]
    out[CURSOR_OFF_HEIGHT.to_i64 + 1] = hb[1]
    out[CURSOR_OFF_HOTSPOT_X.to_i64] = xb[0]
    out[CURSOR_OFF_HOTSPOT_X.to_i64 + 1] = xb[1]
    out[CURSOR_OFF_HOTSPOT_Y.to_i64] = yb[0]
    out[CURSOR_OFF_HOTSPOT_Y.to_i64 + 1] = yb[1]
    out[CURSOR_OFF_FLAGS.to_i64] = fb[0]
    out[CURSOR_OFF_FLAGS.to_i64 + 1] = fb[1]
    out[CURSOR_OFF_FLAGS.to_i64 + 2] = fb[2]
    out[CURSOR_OFF_FLAGS.to_i64 + 3] = fb[3]
    out
  end
end

#[repr(C)]
pub struct CursorShapeSpan
  meta: CursorShapeMeta
  rgba_offset: UInt64
  rgba_len: UInt64
end

impl CursorShapeSpan
  pub def rgba_bytes(buf: Bytes) -> Bytes
    buf.slice(@rgba_offset, @rgba_offset + @rgba_len)
  end
end

pub def decode_cursor_span(buf: Bytes) -> Result[CursorShapeSpan, frame.WireError]
  if buf.size < CURSOR_META_LEN
    return Err(frame.WireError::Truncated(CURSOR_META_LEN, buf.size))
  end
  width = endian.read_le_u16(buf, CURSOR_OFF_WIDTH)
  height = endian.read_le_u16(buf, CURSOR_OFF_HEIGHT)
  hotspot_x = endian.read_le_u16(buf, CURSOR_OFF_HOTSPOT_X)
  hotspot_y = endian.read_le_u16(buf, CURSOR_OFF_HOTSPOT_Y)
  flags = endian.read_le_u32(buf, CURSOR_OFF_FLAGS)
  if width > frame.MAX_CURSOR_DIM || height > frame.MAX_CURSOR_DIM
    return Err(frame.WireError::PayloadTooLarge(width.to_u64 * height.to_u64 * 4_u64))
  end
  expected = cursor_rgba_bytes(width, height)
  actual = buf.size - CURSOR_META_LEN
  if actual != expected
    return Err(frame.WireError::InvalidData(frame.ERR_CODE_CURSOR_LEN_MISMATCH))
  end
  meta = CursorShapeMeta.new(
    width: width,
    height: height,
    hotspot_x: hotspot_x,
    hotspot_y: hotspot_y,
    flags: flags & 1_u32
  )
  Ok(CursorShapeSpan.new(meta: meta, rgba_offset: CURSOR_META_LEN, rgba_len: actual))
end

# ============================================================================
# 4. Clipboard, FileTransferChunk & UsbRedirData Zero-Copy Views
# ============================================================================

pub view struct ClipboardView
  mime: Bytes
  data: Bytes
end

pub def decode_clipboard_view(buf: Bytes) -> Result[ClipboardView, frame.WireError]
  if buf.size < CLIPBOARD_HDR_LEN
    return Err(frame.WireError::Truncated(CLIPBOARD_HDR_LEN, buf.size))
  end
  mime_len = endian.read_le_u16(buf, 0_u64).to_u64
  data_offset = CLIPBOARD_HDR_LEN + mime_len
  if buf.size < data_offset
    return Err(frame.WireError::Truncated(data_offset, buf.size))
  end
  data_len = buf.size - data_offset
  if data_len > frame.MAX_CLIPBOARD_BYTES
    return Err(frame.WireError::PayloadTooLarge(data_len))
  end
  Ok(ClipboardView.new(
    mime: buf.slice(CLIPBOARD_HDR_LEN, data_offset),
    data: buf.slice(data_offset, buf.size)
  ))
end

pub view struct FileTransferChunkView
  transfer_id: UInt32
  data: Bytes
end

pub def encode_file_chunk_header(transfer_id: UInt32) -> FixedArray[UInt8, 4]
  endian.write_le_u32(transfer_id)
end

pub def decode_file_chunk_view(buf: Bytes) -> Result[FileTransferChunkView, frame.WireError]
  if buf.size < FILE_CHUNK_META_LEN
    return Err(frame.WireError::Truncated(FILE_CHUNK_META_LEN, buf.size))
  end
  tid = endian.read_le_u32(buf, 0_u64)
  Ok(FileTransferChunkView.new(transfer_id: tid, data: buf.slice(FILE_CHUNK_META_LEN, buf.size)))
end

pub view struct UsbRedirDataView
  slot: UInt8
  data: Bytes
end

pub def encode_usb_data_header(slot: UInt8) -> FixedArray[UInt8, 1]
  out: FixedArray[UInt8, 1] = FixedArray.filled(slot)
  out
end

pub def decode_usb_data_view(buf: Bytes) -> Result[UsbRedirDataView, frame.WireError]
  if buf.size < USB_DATA_META_LEN
    return Err(frame.WireError::Truncated(USB_DATA_META_LEN, buf.size))
  end
  slot = buf.byte_at(0_u64)
  Ok(UsbRedirDataView.new(slot: slot, data: buf.slice(USB_DATA_META_LEN, buf.size)))
end

# ============================================================================
# 5. SIMD-Accelerated Fast Byte Scanner (`std.core.simd` u8x16, 100% no_alloc)
# ============================================================================

# Formally verified 16-byte block ASCII printable scanner with explicit `invariant`, `decreases` & `forall`:
# Proves returning `true` iff every byte in `blk[0..16)` is strictly > 0x20 and != 0x7F.
pub verified total def fixed16_all_printable_ascii?(blk: FixedArray[UInt8, 16]) -> res: Bool
  ensures res ==> (forall k in 0...16: blk[k] > 0x20_u8 && blk[k] != 0x7F_u8)

  mut i: Int64 = 0
  while i < 16
    invariant i >= 0 && i <= 16
    invariant forall k in 0...i: blk[k] > 0x20_u8 && blk[k] != 0x7F_u8
    decreases 16 - i
    if blk[i] <= 0x20_u8 || blk[i] == 0x7F_u8
      return false
    end
    i += 1
  end
  true
end

# Fast zero-alloc check for ASCII control chars (< 0x20 or 0x7F) or whitespace (0x20)
# over 16-byte chunks using direct SIMD `u8x16.load` before scalar tail.
pub def has_ascii_ctrl_or_space_simd?(data: Bytes) -> Bool
  n = data.size
  mut i: Size = 0_u64
  v_space = u8x16.splat(0x20_u8)
  v_del = u8x16.splat(0x7F_u8)
  while i + 16_u64 <= n
    vec = u8x16.load(data.as_ptr, i.to_i64)
    # Any byte <= 0x20 (control char 0x00..0x1F or space 0x20) or == 0x7F (DEL)
    mask_le = (vec <= v_space).bitmask
    mask_del = (vec == v_del).bitmask
    return true if (mask_le | mask_del) != 0_u64
    i += 16_u64
  end
  for tail_i in i.to_i64...n.to_i64
    b = data.byte_at(tail_i.to_u64)
    return true if b <= 0x20_u8 || b == 0x7F_u8
  end
  false
end

# Fast SIMD search for a delimiter byte (e.g. '.' or '&' in tickets/URIs) via `std.core.simd.find_byte`.
pub def find_byte_fast(data: Bytes, needle: UInt8) -> Option[Int64]
  idx = simd.find_byte(data, needle)
  if idx < 0 then None else Some(idx) end
end
