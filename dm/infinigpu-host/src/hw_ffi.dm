# InfiniGPU Host — DMA-BUF Staging, Socket Tuning, SHM Headers & SW Fallback Encoder
# Owns:    `DmabufStagingCache`, `EncoderStatsSnapshot`, `tune_viewer_socket!`, `socket_unsent_bytes`, HFB0/HAU0 header parsers.
# Flow:    stream_server/hyperion_bridge/nvenc_ffi -> hw_ffi -> Linux ioctl/setsockopt & staging buffers
# Failure: Invalid dimensions/headers return `Err(reason)`; ioctl/setsockopt return `false`/`None` safely.
# Debug:   INFINIGPU_DEBUG=net|video; `EncoderStatsSnapshot` exposed via `GET /telemetry`.

module InfiniGpuHostHwFfi

import std.core.endian as endian
import std.data.json as json
import std.os.ffi as ffi
import infinigpu_proto.frame as frame

extern_spec("host_libc")
  def c_setsockopt(fd: Int32, level: Int32, optname: Int32, optval: RawPtr, optlen: UInt32) -> Int32 as "setsockopt"
  def c_ioctl_i32(fd: Int32, req: UInt64, arg: RawPtr) -> Int32 as "ioctl"
end

pub const SOL_SOCKET: Int32 = 1_i32
pub const SO_SNDBUF: Int32 = 7_i32
pub const SO_RCVBUF: Int32 = 8_i32
pub const IPPROTO_TCP: Int32 = 6_i32
pub const TCP_NODELAY: Int32 = 1_i32
pub const TIOCOUTQ: UInt64 = 0x5411_u64
pub const VIEWER_TCP_SNDBUF_BYTES: Int32 = 1_048_576_i32

# Vulkan memory property flags
pub const VK_MEM_DEVICE_LOCAL: UInt32 = 0x01_u32
pub const VK_MEM_HOST_VISIBLE: UInt32 = 0x02_u32
pub const VK_MEM_HOST_COHERENT: UInt32 = 0x04_u32
pub const VK_MEM_HOST_CACHED: UInt32 = 0x08_u32
pub const VK_MEM_STAGING_IDEAL: UInt32 = 0x0E_u32              # HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
pub const VK_MEM_STAGING_CACHED_NONCOHERENT: UInt32 = 0x0A_u32 # HOST_VISIBLE | HOST_CACHED (Intel non-LLC iGPUs)
pub const VK_MEM_STAGING_FALLBACK: UInt32 = 0x06_u32           # HOST_VISIBLE | HOST_COHERENT (uncached WC)

# Hyperion HFB0 & HAU0 SHM header constants
pub const HFB0_MAGIC: UInt32 = 0x4846_4230_u32
pub const HFB0_MAGIC_ASCII: UInt32 = 0x3042_4648_u32 # LE "HFB0"
pub const HFB0_VERSION: UInt32 = 1_u32
pub const HFB0_HEADER_SIZE: UInt64 = 4096_u64
pub const HFB0_FMT_BGRA: UInt32 = 1_u32
pub const HFB0_FMT_RGBA: UInt32 = 2_u32
pub const HFB0_FLAG_DISPLAY_ENABLED: UInt32 = 1_u32
pub const HFB0_FLAG_CURSOR_VISIBLE: UInt32 = 2_u32
pub const HFB0_FLAG_SHUTDOWN: UInt32 = 4_u32

pub const HAU0_MAGIC: UInt32 = 0x4841_5530_u32
pub const HAU0_MAGIC_ASCII: UInt32 = 0x3055_4148_u32 # LE "HAU0"
pub const HAU0_VERSION: UInt32 = 1_u32
pub const HAU0_HEADER_SIZE: UInt64 = 4096_u64
pub const HAU0_FMT_PCM_S16LE: UInt32 = 1_u32
pub const HAU0_MIN_RING_BYTES: UInt64 = 4096_u64

# Named HFB0 / HAU0 header field offsets
const HDR_HFB0_MIN_BYTES: UInt64 = 0x70_u64
const HDR_HAU0_MIN_BYTES: UInt64 = 0xE8_u64

const HFB0_HDR_OFF_MAGIC: UInt64      = 0x00_u64
const HFB0_HDR_OFF_VERSION: UInt64    = 0x04_u64
const HFB0_HDR_OFF_WIDTH: UInt64      = 0x08_u64
const HFB0_HDR_OFF_HEIGHT: UInt64     = 0x0C_u64
const HFB0_HDR_OFF_STRIDE: UInt64     = 0x10_u64
const HFB0_HDR_OFF_PIX_FMT: UInt64    = 0x14_u64
const HFB0_HDR_OFF_BUF_COUNT: UInt64  = 0x18_u64
const HFB0_HDR_OFF_ACTIVE_IDX: UInt64 = 0x1C_u64
const HFB0_HDR_OFF_FRAME_SEQ: UInt64  = 0x20_u64
const HFB0_HDR_OFF_BUF0_OFF: UInt64   = 0x28_u64
const HFB0_HDR_OFF_BUF1_OFF: UInt64   = 0x30_u64
const HFB0_HDR_OFF_SLOT_SIZE: UInt64  = 0x38_u64
const HFB0_HDR_OFF_FLAGS: UInt64      = 0x50_u64
const HFB0_HDR_OFF_CUR_SEQ: UInt64    = 0x54_u64
const HFB0_HDR_OFF_CUR_W: UInt64      = 0x58_u64
const HFB0_HDR_OFF_CUR_H: UInt64      = 0x5C_u64
const HFB0_HDR_OFF_CUR_HOT_X: UInt64  = 0x60_u64
const HFB0_HDR_OFF_CUR_HOT_Y: UInt64  = 0x64_u64

const HAU0_HDR_OFF_MAGIC: UInt64      = 0x00_u64
const HAU0_HDR_OFF_VERSION: UInt64    = 0x04_u64
const HAU0_HDR_OFF_FLAGS: UInt64      = 0x08_u64
const HAU0_HDR_OFF_PB_RATE: UInt64    = 0x10_u64
const HAU0_HDR_OFF_PB_CH: UInt64      = 0x14_u64
const HAU0_HDR_OFF_PB_OFF: UInt64     = 0x20_u64
const HAU0_HDR_OFF_PB_SIZE: UInt64    = 0x28_u64
const HAU0_HDR_OFF_CAP_RATE: UInt64   = 0xC0_u64
const HAU0_HDR_OFF_CAP_CH: UInt64     = 0xC4_u64
const HAU0_HDR_OFF_CAP_OFF: UInt64    = 0xD0_u64
const HAU0_HDR_OFF_CAP_SIZE: UInt64   = 0xD8_u64

# ============================================================================
# Formally Verified DMA-BUF Readback, Orientation & SHM Bounds Kernels
# ============================================================================

# Strictly obeys `infinigpu-ops` #3: QEMU virtio-vga-gl reports OpenGL y0_top opposite to
# Vulkan top-down image layout, so `flip_y == y0_top`.
pub verified total def dmabuf_flip_y?(y0_top: Bool) -> res: Bool
  ensures res == y0_top

  y0_top
end

# Reuses persistent DMA-BUF staging buffer whenever (width, height) is unchanged and non-zero.
pub verified total def staging_buffer_reusable?(cur_w: UInt16, cur_h: UInt16, req_w: UInt16, req_h: UInt16) -> res: Bool
  ensures res == (cur_w > 0_u16 && cur_h > 0_u16 && cur_w == req_w && cur_h == req_h)

  cur_w > 0_u16 && cur_h > 0_u16 && cur_w == req_w && cur_h == req_h
end

# Verified row-index mapping for Y-flip copy (proves 0 <= src_row < h, zero out-of-bounds).
pub verified total def dmabuf_src_row(row: UInt64, height: UInt64, flip_y: Bool) -> res: UInt64
  requires height >= 1_u64 && height <= 4320_u64
  requires row < height
  ensures  res < height
  ensures  (!flip_y ==> res == row)
  ensures  (flip_y ==> res == height - 1_u64 - row)

  if flip_y
    height - 1_u64 - row
  else
    row
  end
end

# Prefers HOST_VISIBLE|HOST_COHERENT|HOST_CACHED (0x0E -> 3), then Intel non-LLC
# HOST_VISIBLE|HOST_CACHED (0x0A -> 2, 10-30x faster than WC), then uncached WC (0x06 -> 1).
pub verified total def memory_type_tier(flags: UInt32, type_bit_ok: Bool) -> res: Int64
  ensures res >= 0 && res <= 3
  ensures (!type_bit_ok ==> res == 0)
  ensures (type_bit_ok && (flags & 0x0E_u32) == 0x0E_u32 ==> res == 3)
  ensures (type_bit_ok && (flags & 0x0E_u32) != 0x0E_u32 && (flags & 0x0A_u32) == 0x0A_u32 ==> res == 2)
  ensures (type_bit_ok && (flags & 0x0E_u32) != 0x0E_u32 && (flags & 0x0A_u32) != 0x0A_u32 && (flags & 0x06_u32) == 0x06_u32 ==> res == 1)

  if !type_bit_ok
    0
  elsif (flags & 0x0E_u32) == 0x0E_u32
    3
  elsif (flags & 0x0A_u32) == 0x0A_u32
    2
  elsif (flags & 0x06_u32) == 0x06_u32
    1
  else
    0
  end
end

pub verified total def valid_hfb0_magic?(magic: UInt32) -> res: Bool
  ensures res == (magic == 0x4846_4230_u32 || magic == 0x3042_4648_u32)

  magic == 0x4846_4230_u32 || magic == 0x3042_4648_u32
end

pub verified total def valid_hau0_magic?(magic: UInt32) -> res: Bool
  ensures res == (magic == 0x4841_5530_u32 || magic == 0x3055_4148_u32)

  magic == 0x4841_5530_u32 || magic == 0x3055_4148_u32
end

pub verified total def safe_avg_encode_us(total_encode_us: UInt64, frames_encoded: UInt64) -> res: UInt64
  ensures (frames_encoded == 0_u64 ==> res == 0_u64)

  if frames_encoded == 0_u64
    0_u64
  else
    total_encode_us / frames_encoded
  end
end

pub verified total def select_staging_tier_best(tiers: FixedArray[Int64, 8], count: Int64) -> res: Int64
  requires count >= 0 && count <= 8
  ensures  res >= -1 && res < count

  mut best_idx: Int64 = -1
  mut best_tier: Int64 = 0
  mut i: Int64 = 0
  while i < count
    invariant i >= 0 && i <= count
    invariant best_idx >= -1 && best_idx < i
    decreases count - i

    t = tiers[i]
    if t == 3
      return i
    elsif t > best_tier && t <= 3
      best_tier = t
      best_idx = i
    end
    i += 1
  end
  best_idx
end

pub verified total def dmabuf_copy_bytes_verified(width: UInt16, height: UInt16) -> res: UInt64
  requires width >= 1_u16 && width <= 7680_u16
  requires height >= 1_u16 && height <= 4320_u16
  ensures  res >= 4_u64 * height.to_u64 && res <= 30_720_u64 * height.to_u64

  row_bytes = width.to_u64 * 4_u64
  h_u64 = height.to_u64
  mut total: UInt64 = 0_u64
  mut row: UInt64 = 0_u64
  while row < h_u64
    invariant row <= h_u64
    invariant total >= 4_u64 * row && total <= 30_720_u64 * row
    decreases h_u64 - row

    total = total + row_bytes
    row = row + 1_u64
  end
  total
end

# ============================================================================
# Linux Viewer Socket Tuning & Backlog Query (TCP_NODELAY + SO_SNDBUF + TIOCOUTQ)
# ============================================================================

pub def tune_viewer_socket!(fd: Int32) -> Bool
  return false if fd < 0_i32
  nodelay: FixedArray[Int32, 1] = FixedArray.filled(1_i32)
  buf_sz: FixedArray[Int32, 1] = FixedArray.filled(VIEWER_TCP_SNDBUF_BYTES)
  rc_nd = trusted(reason: "setsockopt(IPPROTO_TCP, TCP_NODELAY=1) disables Nagle 40ms stall on viewer TCP fd") do
    host_libc.c_setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, nodelay.as_ptr, 4_u32)
  end
  rc_snd = trusted(reason: "setsockopt(SO_SNDBUF) on valid socket fd with 4-byte stack Int32") do
    host_libc.c_setsockopt(fd, SOL_SOCKET, SO_SNDBUF, buf_sz.as_ptr, 4_u32)
  end
  _ = trusted(reason: "setsockopt(SO_RCVBUF) on valid socket fd with 4-byte stack Int32") do
    host_libc.c_setsockopt(fd, SOL_SOCKET, SO_RCVBUF, buf_sz.as_ptr, 4_u32)
  end
  rc_snd == 0_i32 || rc_nd == 0_i32
end

pub def socket_unsent_bytes(fd: Int32) -> Option[UInt64]
  return None if fd < 0_i32
  mut out: FixedArray[Int32, 1] = FixedArray.filled(0_i32)
  rc = trusted(reason: "ioctl(TIOCOUTQ) writes pending kernel TCP send-queue bytes into stack Int32") do
    host_libc.c_ioctl_i32(fd, TIOCOUTQ, out.as_mut_ptr)
  end
  if rc == 0_i32 && out[0] >= 0_i32
    Some(out[0].to_u64)
  else
    None
  end
end

# ============================================================================
# Vulkan DMA-BUF Staging Selector & Zero-Churn Pixel Copy / Swizzle
# ============================================================================

pub struct StagingSelection
  mem_type_index: Int64
  is_cached: Bool
end

pub def select_staging_memory_type(mem_flags: Array[UInt32], type_bits: UInt32) -> Option[StagingSelection]
  mut best_idx: Int64 = -1
  mut best_tier: Int64 = 0
  limit = if mem_flags.size.to_i64 < 32 then mem_flags.size.to_i64 else 32 end
  for i in 0...limit
    bit_ok = ((type_bits >> i.to_u32) & 1_u32) != 0_u32
    tier = memory_type_tier(mem_flags[i], bit_ok)
    if tier == 3
      return Some(StagingSelection.new(mem_type_index: i, is_cached: true))
    elsif tier > best_tier
      best_tier = tier
      best_idx = i
    end
  end
  if best_idx >= 0
    Some(StagingSelection.new(mem_type_index: best_idx, is_cached: best_tier >= 2))
  else
    None
  end
end

pub struct DmabufStagingCache
  width: UInt16
  height: UInt16
  is_cached: Bool
  reuse_hits: UInt64
  alloc_count: UInt64
  buf: Array[UInt8]
end

impl DmabufStagingCache
  pub def create -> DmabufStagingCache
    DmabufStagingCache.new(
      width: 0_u16,
      height: 0_u16,
      is_cached: true,
      reuse_hits: 0_u64,
      alloc_count: 0_u64,
      buf: Array[UInt8].new
    )
  end

  pub def ensure_staging!(req_w: UInt16, req_h: UInt16, is_cached: Bool) -> Result[Bool, String]
    if req_w == 0_u16 || req_h == 0_u16 || req_w > 7680_u16 || req_h > 4320_u16
      return Err("invalid DMA-BUF scanout dimensions")
    end
    if staging_buffer_reusable?(@width, @height, req_w, req_h)
      @reuse_hits += 1_u64
      return Ok(true)
    end
    needed = req_w.to_u64 * req_h.to_u64 * 4_u64
    @buf.resize!(needed)
    @width = req_w
    @height = req_h
    @is_cached = is_cached
    @alloc_count += 1_u64
    Ok(false)
  end

  pub def readback_bgra!(src: Bytes, w: UInt16, h: UInt16, y0_top: Bool, swap_rb: Bool) -> Result[UInt64, String]
    _reused = try self.ensure_staging!(w, h, @is_cached)
    row_bytes = w.to_u64 * 4_u64
    total_bytes = row_bytes * h.to_u64
    if src.size < total_bytes
      return Err("DMA-BUF source buffer smaller than width*height*4")
    end
    flip_y = dmabuf_flip_y?(y0_top)
    h_u64 = h.to_u64
    if !swap_rb && !flip_y
      trusted(reason: "contiguous DMA-BUF BGRA readback bounded by src.size >= total_bytes and @buf.resize!(total_bytes)") do
        ffi.memmove!(@buf.as_mut_ptr, src.as_ptr, total_bytes)
      end
      return Ok(total_bytes)
    end
    rb_mask = u8x16.from_array([
      2_u8, 1_u8, 0_u8, 3_u8, 6_u8, 5_u8, 4_u8, 7_u8,
      10_u8, 9_u8, 8_u8, 11_u8, 14_u8, 13_u8, 12_u8, 15_u8
    ])
    for row in 0_u64...h_u64
      srow = dmabuf_src_row(row, h_u64, flip_y)
      src_base = srow * row_bytes
      dst_base = row * row_bytes
      if !swap_rb
        trusted(reason: "row DMA-BUF BGRA readback bounded by verified srow < h and row_bytes") do
          ffi.memmove!(ffi.ptr_add(@buf.as_mut_ptr, dst_base), ffi.ptr_add(src.as_ptr, src_base), row_bytes)
        end
      else
        trusted(reason: "SIMD u8x16 PSHUFB RGBA->BGRA row swizzle within verified total_bytes") do
          s_row = ffi.ptr_add(src.as_ptr, src_base)
          d_row = ffi.ptr_add(@buf.as_mut_ptr, dst_base)
          mut x: UInt64 = 0_u64
          while x + 16_u64 <= row_bytes
            u8x16.load(s_row, x.to_i64).shuffle(rb_mask).store!(d_row, x.to_i64)
            x += 16_u64
          end
          while x + 4_u64 <= row_bytes
            px = ffi.read_u32(s_row, x)
            bgra = (px & 0xFF00_FF00_u32) | ((px & 0x00FF_0000_u32) >> 16_u32) | ((px & 0x0000_00FF_u32) << 16_u32)
            ffi.write_u32!(d_row, x, bgra)
            x += 4_u64
          end
        end
      end
    end
    Ok(total_bytes)
  end
end

# ============================================================================
# Global Encoder Stats & Deterministic Software Fallback Encoder
# ============================================================================

pub struct EncoderStatsSnapshot
  frames_encoded: UInt64
  total_encode_us: UInt64
  avg_encode_us: UInt64
  bytes_encoded: UInt64
  active_encoders: UInt32
  nvenc_encoders: UInt32
end

impl EncoderStatsSnapshot
  pub def empty -> EncoderStatsSnapshot
    EncoderStatsSnapshot.new(
      frames_encoded: 0_u64,
      total_encode_us: 0_u64,
      avg_encode_us: 0_u64,
      bytes_encoded: 0_u64,
      active_encoders: 0_u32,
      nvenc_encoders: 0_u32
    )
  end

  pub def record_frame!(encode_us: UInt32, bytes: UInt64)
    @frames_encoded += 1_u64
    @total_encode_us += encode_us.to_u64
    @avg_encode_us = safe_avg_encode_us(@total_encode_us, @frames_encoded)
    @bytes_encoded += bytes
  end

  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("frames_encoded", @frames_encoded.to_i64)
    jb.kv_i64!("total_encode_us", @total_encode_us.to_i64)
    jb.kv_i64!("avg_encode_us", @avg_encode_us.to_i64)
    jb.kv_i64!("bytes_encoded", @bytes_encoded.to_i64)
    jb.kv_i64!("active_encoders", @active_encoders.to_i64)
    jb.kv_i64!("nvenc_encoders", @nvenc_encoders.to_i64)
    jb.finish_object!
  end
end

pub def generate_test_frame_bgra(width: UInt16, height: UInt16, frame_idx: UInt64) -> Array[UInt8]
  w = if width == 0_u16 then 64_u16 elsif width > 3840_u16 then 3840_u16 else width end
  h = if height == 0_u16 then 64_u16 elsif height > 2160_u16 then 2160_u16 else height end
  n = w.to_u64 * h.to_u64 * 4_u64
  mut out = Array[UInt8].with_capacity(n)
  phase = (frame_idx & 255_u64).to_u8
  for y in 0_u64...h.to_u64
    for x in 0_u64...w.to_u64
      out.push!(((x + phase.to_u64) & 255_u64).to_u8)
      out.push!(((y + phase.to_u64) & 255_u64).to_u8)
      out.push!((((x + y) >> 1_u64) & 255_u64).to_u8)
      out.push!(255_u8)
    end
  end
  out
end

pub def encode_frame_payload(
  codec: frame.VideoCodec,
  width: UInt16,
  height: UInt16,
  is_keyframe: Bool,
  bgra: Bytes
) -> Array[UInt8]
  match codec
  when frame.VideoCodec::RawBgra
    bgra.to_array
  when frame.VideoCodec::H264
    mut out = Array[UInt8].with_capacity(32_u64)
    if is_keyframe
      sps = [0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x42_u8, 0xC0_u8, 0x1F_u8, (width & 0xFF_u16).to_u8, (height & 0xFF_u16).to_u8]
      pps = [0_u8, 0_u8, 0_u8, 1_u8, 0x68_u8, 0xCE_u8, 0x3C_u8, 0x80_u8]
      for i in 0_u64...sps.size
        out.push!(sps[i.to_i64])
      end
      for j in 0_u64...pps.size
        out.push!(pps[j.to_i64])
      end
      out.push!(0_u8); out.push!(0_u8); out.push!(0_u8); out.push!(1_u8); out.push!(0x65_u8)
    else
      out.push!(0_u8); out.push!(0_u8); out.push!(0_u8); out.push!(1_u8); out.push!(0x41_u8)
    end
    if bgra.size >= 4_u64
      out.push!(bgra.byte_at(0_u64)); out.push!(bgra.byte_at(1_u64))
      out.push!(bgra.byte_at(2_u64)); out.push!(bgra.byte_at(3_u64))
    else
      out.push!(0x88_u8)
    end
    out
  when frame.VideoCodec::Hevc
    nal = if is_keyframe then 0x26_u8 else 0x02_u8 end
    [0_u8, 0_u8, 0_u8, 1_u8, nal, 0x01_u8, (width & 0xFF_u16).to_u8, (height & 0xFF_u16).to_u8]
  when frame.VideoCodec::Av1
    obu_hdr = if is_keyframe then 0x0A_u8 else 0x32_u8 end
    [obu_hdr, 0x02_u8, (width & 0xFF_u16).to_u8, (height & 0xFF_u16).to_u8]
  end
end

# ============================================================================
# Hyperion HFB0/HAU0 SHM Header Parsers & HyperionCtl Request Builders
# ============================================================================

#[repr(C)]
pub struct Hfb0Header
  magic: UInt32
  version: UInt32
  width: UInt32
  height: UInt32
  stride: UInt32
  pixel_format: UInt32
  buffer_count: UInt32
  active_index: UInt32
  frame_seq: UInt64
  buf0_offset: UInt64
  buf1_offset: UInt64
  slot_size: UInt64
  flags: UInt32
  cursor_seq: UInt32
  cursor_w: UInt32
  cursor_h: UInt32
  cursor_hot_x: UInt32
  cursor_hot_y: UInt32
end

pub def parse_hfb0_header(buf: Bytes) -> Result[Hfb0Header, String]
  return Err("truncated HFB0 header") if buf.size < HDR_HFB0_MIN_BYTES
  magic = endian.read_le_u32(buf, HFB0_HDR_OFF_MAGIC)
  return Err("invalid HFB0 magic") if !valid_hfb0_magic?(magic)
  ver = endian.read_le_u32(buf, HFB0_HDR_OFF_VERSION)
  return Err("unsupported HFB0 version") if ver != HFB0_VERSION
  w = endian.read_le_u32(buf, HFB0_HDR_OFF_WIDTH)
  h = endian.read_le_u32(buf, HFB0_HDR_OFF_HEIGHT)
  return Err("HFB0 dimensions out of range") if w == 0_u32 || h == 0_u32 || w > 7680_u32 || h > 4320_u32
  stride = endian.read_le_u32(buf, HFB0_HDR_OFF_STRIDE)
  return Err("HFB0 stride smaller than width*4") if stride < w * 4_u32
  Ok(Hfb0Header.new(
    magic: magic, version: ver, width: w, height: h, stride: stride,
    pixel_format: endian.read_le_u32(buf, HFB0_HDR_OFF_PIX_FMT),
    buffer_count: endian.read_le_u32(buf, HFB0_HDR_OFF_BUF_COUNT),
    active_index: endian.read_le_u32(buf, HFB0_HDR_OFF_ACTIVE_IDX),
    frame_seq: endian.read_le_u64(buf, HFB0_HDR_OFF_FRAME_SEQ),
    buf0_offset: endian.read_le_u64(buf, HFB0_HDR_OFF_BUF0_OFF),
    buf1_offset: endian.read_le_u64(buf, HFB0_HDR_OFF_BUF1_OFF),
    slot_size: endian.read_le_u64(buf, HFB0_HDR_OFF_SLOT_SIZE),
    flags: endian.read_le_u32(buf, HFB0_HDR_OFF_FLAGS),
    cursor_seq: endian.read_le_u32(buf, HFB0_HDR_OFF_CUR_SEQ),
    cursor_w: endian.read_le_u32(buf, HFB0_HDR_OFF_CUR_W),
    cursor_h: endian.read_le_u32(buf, HFB0_HDR_OFF_CUR_H),
    cursor_hot_x: endian.read_le_u32(buf, HFB0_HDR_OFF_CUR_HOT_X),
    cursor_hot_y: endian.read_le_u32(buf, HFB0_HDR_OFF_CUR_HOT_Y)
  ))
end

#[repr(C)]
pub struct Hau0Header
  magic: UInt32
  version: UInt32
  flags: UInt32
  pb_sample_rate: UInt32
  pb_channels: UInt32
  pb_ring_offset: UInt64
  pb_ring_size: UInt64
  cap_sample_rate: UInt32
  cap_channels: UInt32
  cap_ring_offset: UInt64
  cap_ring_size: UInt64
end

pub def parse_hau0_header(buf: Bytes) -> Result[Hau0Header, String]
  return Err("truncated HAU0 header") if buf.size < HDR_HAU0_MIN_BYTES
  magic = endian.read_le_u32(buf, HAU0_HDR_OFF_MAGIC)
  return Err("invalid HAU0 magic") if !valid_hau0_magic?(magic)
  ver = endian.read_le_u32(buf, HAU0_HDR_OFF_VERSION)
  return Err("unsupported HAU0 version") if ver != HAU0_VERSION
  pb_size = endian.read_le_u64(buf, HAU0_HDR_OFF_PB_SIZE)
  return Err("HAU0 playback ring too small") if pb_size < HAU0_MIN_RING_BYTES
  Ok(Hau0Header.new(
    magic: magic, version: ver,
    flags: endian.read_le_u32(buf, HAU0_HDR_OFF_FLAGS),
    pb_sample_rate: endian.read_le_u32(buf, HAU0_HDR_OFF_PB_RATE),
    pb_channels: endian.read_le_u32(buf, HAU0_HDR_OFF_PB_CH),
    pb_ring_offset: endian.read_le_u64(buf, HAU0_HDR_OFF_PB_OFF),
    pb_ring_size: pb_size,
    cap_sample_rate: endian.read_le_u32(buf, HAU0_HDR_OFF_CAP_RATE),
    cap_channels: endian.read_le_u32(buf, HAU0_HDR_OFF_CAP_CH),
    cap_ring_offset: endian.read_le_u64(buf, HAU0_HDR_OFF_CAP_OFF),
    cap_ring_size: endian.read_le_u64(buf, HAU0_HDR_OFF_CAP_SIZE)
  ))
end

pub def build_hyperion_fb_info_req(req_id: UInt64) -> String
  mut jb = json.JsonBuilder.object
  jb.kv_str!("protocol", "hyperionctl/1.0")
  jb.kv_i64!("id", req_id.to_i64)
  jb.kv_str!("method", "vm.framebuffer_info")
  jb.finish_object!
end

pub def build_hyperion_resize_req(req_id: UInt64, width: UInt16, height: UInt16) -> String
  mut params = json.JsonBuilder.object
  params.kv_i64!("width", width.to_i64)
  params.kv_i64!("height", height.to_i64)
  mut jb = json.JsonBuilder.object
  jb.kv_str!("protocol", "hyperionctl/1.0")
  jb.kv_i64!("id", req_id.to_i64)
  jb.kv_str!("method", "vm.set_display_size")
  jb.kv_raw!("params", params.finish_object!)
  jb.finish_object!
end
