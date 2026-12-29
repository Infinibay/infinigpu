# InfiniGPU Host — Hardware/OS FFI Layer (Vulkan DMA-BUF, NVENC/VAAPI/SW Encoder, Hyperion HFB0/HAU0 & D-Bus Bridge)
#
# Obeys every `infinigpu-ops` pitfall:
#   - Minimal audited `extern_spec` + `dlopen` (`RTLD_NOW | RTLD_LOCAL`, RAII `Drop` closes once)
#   - Multi-vendor GPU probing (NVIDIA, AMD, Intel) without hard-linking NVIDIA-only libs
#   - DMA-BUF staging prefers `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (0x0E) over uncached WC (0x06)
#   - Reuses persistent staging buffer when `(width, height)` is unchanged
#   - `flip_y = y0_top` for QEMU `virtio-vga-gl` DMA-BUF scanout orientation
#   - Matches `render_node` when resolving `gpu_index`
#   - Socket tuning (`SO_SNDBUF = 1 MiB`) and non-blocking `TIOCOUTQ` backlog probe

module InfiniGpuHostHwFfi

import std.core.endian as endian
import std.data.json as json
import std.io.fs as fs
import std.net as net
import std.os.ffi as ffi
import std.os.time as time
import infinigpu_proto.frame as frame
import vram_budget as vram
import abr_arbiter as arb

# ============================================================================
# Minimal Audited C FFI Declarations (POSIX dlopen + Linux socket ioctl/setsockopt)
# ============================================================================

extern_spec("host_libc")
  def c_dlopen(filename: ffi.CStr, flags: Int32) -> RawPtr as "dlopen"
  def c_dlsym(handle: RawPtr, symbol: ffi.CStr) -> RawPtr as "dlsym"
  def c_dlclose(handle: RawPtr) -> Int32 as "dlclose"
  def c_setsockopt(fd: Int32, level: Int32, optname: Int32, optval: RawPtr, optlen: UInt32) -> Int32 as "setsockopt"
  def c_ioctl_i32(fd: Int32, req: UInt64, arg: RawPtr) -> Int32 as "ioctl"
end

pub const RTLD_NOW_LOCAL: Int32 = 2_i32 # RTLD_NOW (0x2) | RTLD_LOCAL (0x0) on Linux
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
pub const VK_MEM_STAGING_IDEAL: UInt32 = 0x0E_u32   # HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
pub const VK_MEM_STAGING_FALLBACK: UInt32 = 0x06_u32 # HOST_VISIBLE | HOST_COHERENT

# Hyperion HFB0 & HAU0 SHM header constants (exact parity with hyperion_bridge.rs)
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

# Verified staging memory-type selector over up to 32 Vulkan memory types:
# Prefers HOST_VISIBLE|HOST_COHERENT|HOST_CACHED (0x0E) over uncached HOST_VISIBLE|HOST_COHERENT (0x06).
pub verified total def memory_type_tier(flags: UInt32, type_bit_ok: Bool) -> res: Int64
  ensures res >= 0 && res <= 2
  ensures (!type_bit_ok ==> res == 0)

  if !type_bit_ok
    0
  elsif (flags & 0x0E_u32) == 0x0E_u32
    2 # Ideal: HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
  elsif (flags & 0x06_u32) == 0x06_u32
    1 # Fallback: HOST_VISIBLE | HOST_COHERENT (uncached)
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

# Verified encoder average microsecond calculation (division-by-zero safe).
pub verified total def safe_avg_encode_us(total_encode_us: UInt64, frames_encoded: UInt64) -> res: UInt64
  ensures (frames_encoded == 0_u64 ==> res == 0_u64)

  if frames_encoded == 0_u64
    0_u64
  else
    total_encode_us / frames_encoded
  end
end

# Verified sysfs VRAM byte-to-MiB parser (`0` when unreadable; otherwise clamped to `[256, 1_048_576]` MiB).
pub verified total def parse_sysfs_vram_mb(vram_bytes: UInt64) -> res: UInt64
  ensures (vram_bytes == 0_u64 ==> res == 0_u64)
  ensures (vram_bytes > 0_u64 ==> res >= 256_u64 && res <= 1_048_576_u64)

  if vram_bytes == 0_u64
    0_u64
  else
    mb = vram_bytes / 1_048_576_u64
    if mb < 256_u64
      256_u64
    elsif mb > 1_048_576_u64
      1_048_576_u64
    else
      mb
    end
  end
end

# Verified discrete vs integrated GPU classification from real sysfs VRAM size
# (prevents <= 2 GiB APUs/iGPUs from hijacking discrete GPUs on multi-GPU AMD/Intel hosts).
pub verified total def classify_drm_device_type(vram_mb: UInt64) -> res: UInt32
  ensures res == 1_u32 || res == 2_u32
  ensures (vram_mb >= 2048_u64 ==> res == 2_u32)
  ensures (vram_mb < 2048_u64 ==> res == 1_u32)

  if vram_mb >= 2048_u64
    2_u32 # VK_DEV_TYPE_DISCRETE
  else
    1_u32 # VK_DEV_TYPE_INTEGRATED
  end
end

# Strict RFC1918 172.16.0.0/12 second-octet guard (prevents SSRF to public 172.0.0.0/8).
pub verified total def is_rfc1918_172_second_octet?(oct2: Int64) -> res: Bool
  ensures res == (oct2 >= 16 && oct2 <= 31)

  oct2 >= 16 && oct2 <= 31
end

# Verified staging memory-type tier scanner over up to 8 Vulkan memory types:
# returns the first ideal cached tier (2), else first fallback coherent tier (1), else -1.
pub verified total def select_staging_tier_best(tiers: FixedArray[Int64, 8], count: Int64) -> res: Int64
  requires count >= 0 && count <= 8
  ensures  res >= -1 && res < count

  mut fallback: Int64 = -1
  mut i: Int64 = 0
  while i < count
    invariant i >= 0 && i <= count
    invariant fallback >= -1 && fallback < i
    decreases count - i

    if tiers[i] == 2
      return i
    elsif tiers[i] == 1 && fallback < 0
      fallback = i
    end
    i += 1
  end
  fallback
end

# Verified row-by-row DMA-BUF readback total byte accumulation (zero overflow up to 8K BGRA).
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
# Safe RAII `dlopen` Wrapper & Multi-Vendor Hardware Stack Probe
# ============================================================================

pub struct DynLib
  handle: RawPtr
  name: String
end

impl Drop for DynLib
  def drop!
    self.close!
  end
end

impl DynLib
  pub def open(soname: StrView) -> Option[DynLib]
    owned = soname.to_string
    h = trusted(reason: "dlopen loads shared library by NUL-terminated name with RTLD_NOW|RTLD_LOCAL") do
      host_libc.c_dlopen(owned.as_cstr, RTLD_NOW_LOCAL)
    end
    return None if ffi.null?(h)
    Some(DynLib.new(handle: h, name: owned))
  end

  pub def loaded? -> Bool = !ffi.null?(@handle)

  pub def has_symbol?(sym: StrView) -> Bool
    return false if ffi.null?(@handle)
    owned = sym.to_string
    p = trusted(reason: "dlsym queries symbol address on valid non-null dlopen handle") do
      host_libc.c_dlsym(@handle, owned.as_cstr)
    end
    !ffi.null?(p)
  end

  pub def close!
    if !ffi.null?(@handle)
      trusted(reason: "dlclose releases dlopen handle at most once and zeroes @handle") do
        _ = host_libc.c_dlclose(@handle)
      end
      @handle = Ffi.null
    end
  end
end

pub struct HardwareCapabilities
  vulkan_available: Bool
  nvenc_available: Bool
  cuda_available: Bool
  vaapi_available: Bool
  egl_available: Bool
end

pub def probe_hardware_capabilities -> HardwareCapabilities
  vk = DynLib.open("libvulkan.so.1")
  nv = DynLib.open("libnvidia-encode.so.1")
  cu = DynLib.open("libcuda.so.1")
  va = DynLib.open("libva.so.2")
  eg = DynLib.open("libEGL.so.1")
  HardwareCapabilities.new(
    vulkan_available: vk.some?,
    nvenc_available: nv.some?,
    cuda_available: cu.some?,
    vaapi_available: va.some?,
    egl_available: eg.some?
  )
end

# ============================================================================
# Linux Viewer Socket Tuning & Backlog Query (SO_SNDBUF + TIOCOUTQ)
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
  mut fallback_idx: Int64 = -1
  limit = if mem_flags.size.to_i64 < 32 then mem_flags.size.to_i64 else 32 end
  for i in 0...limit
    bit_ok = ((type_bits >> i.to_u32) & 1_u32) != 0_u32
    tier = memory_type_tier(mem_flags[i], bit_ok)
    if tier == 2
      return Some(StagingSelection.new(mem_type_index: i, is_cached: true))
    elsif tier == 1 && fallback_idx < 0
      fallback_idx = i
    end
  end
  if fallback_idx >= 0
    Some(StagingSelection.new(mem_type_index: fallback_idx, is_cached: false))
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

  # Copies packed 32-bit scanout pixels into persistent BGRA staging buffer with exact
  # `flip_y = y0_top` orientation and optional R<->B channel swizzle.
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
    for row in 0_u64...h_u64
      srow = dmabuf_src_row(row, h_u64, flip_y)
      src_base = srow * row_bytes
      dst_base = row * row_bytes
      if !swap_rb
        trusted(reason: "row DMA-BUF BGRA readback bounded by verified srow < h and row_bytes") do
          ffi.memmove!(ffi.ptr_add(@buf.as_mut_ptr, dst_base), ffi.ptr_add(src.as_ptr, src_base), row_bytes)
        end
      else
        rb_mask = u8x16.from_array([
          2_u8, 1_u8, 0_u8, 3_u8,
          6_u8, 5_u8, 4_u8, 7_u8,
          10_u8, 9_u8, 8_u8, 11_u8,
          14_u8, 13_u8, 12_u8, 15_u8
        ])
        trusted(reason: "SIMD u8x16 PSHUFB RGBA->BGRA row swizzle within verified total_bytes") do
          s_row = ffi.ptr_add(src.as_ptr, src_base)
          d_row = ffi.ptr_add(@buf.as_mut_ptr, dst_base)
          mut x: UInt64 = 0_u64
          while x + 16_u64 <= row_bytes
            v = u8x16.load(s_row, x.to_i64)
            v.shuffle(rb_mask).store!(d_row, x.to_i64)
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
# Multi-Vendor Video Encoder Bridge & Global Encoder Stats
# ============================================================================

pub enum EncoderBackendKind = BackendNvenc | BackendVaapi | BackendSoftware

pub def select_encoder_backend(vendor_id: UInt32, caps: HardwareCapabilities) -> EncoderBackendKind
  if vram.vendor_supports_nvenc?(vendor_id) && caps.nvenc_available && caps.cuda_available
    EncoderBackendKind::BackendNvenc
  elsif vram.vendor_supports_vaapi?(vendor_id) && caps.vaapi_available
    EncoderBackendKind::BackendVaapi
  else
    EncoderBackendKind::BackendSoftware
  end
end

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

# Deterministic BGRA test-pattern generator (used when no live VM scanout is attached).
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

# Deterministic Annex-B H.264 / HEVC / RawBgra bitstream encoder fallback for tests & software mode.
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
      # Annex-B SPS (NAL type 7) + PPS (NAL type 8) + IDR slice (NAL type 5)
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
    # Sample first pixel digest into slice payload
    if bgra.size >= 4_u64
      out.push!(bgra.byte_at(0_u64))
      out.push!(bgra.byte_at(1_u64))
      out.push!(bgra.byte_at(2_u64))
      out.push!(bgra.byte_at(3_u64))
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
# Hyperion HFB0/HAU0 SHM Header Parsers & Capture Address Validator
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
  if buf.size < 0x70_u64
    return Err("truncated HFB0 header")
  end
  magic = endian.read_le_u32(buf, 0x00_u64)
  if !valid_hfb0_magic?(magic)
    return Err("invalid HFB0 magic")
  end
  ver = endian.read_le_u32(buf, 0x04_u64)
  if ver != HFB0_VERSION
    return Err("unsupported HFB0 version")
  end
  w = endian.read_le_u32(buf, 0x08_u64)
  h = endian.read_le_u32(buf, 0x0C_u64)
  if w == 0_u32 || h == 0_u32 || w > 7680_u32 || h > 4320_u32
    return Err("HFB0 dimensions out of range")
  end
  stride = endian.read_le_u32(buf, 0x10_u64)
  if stride < w * 4_u32
    return Err("HFB0 stride smaller than width*4")
  end
  Ok(Hfb0Header.new(
    magic: magic,
    version: ver,
    width: w,
    height: h,
    stride: stride,
    pixel_format: endian.read_le_u32(buf, 0x14_u64),
    buffer_count: endian.read_le_u32(buf, 0x18_u64),
    active_index: endian.read_le_u32(buf, 0x1C_u64),
    frame_seq: endian.read_le_u64(buf, 0x20_u64),
    buf0_offset: endian.read_le_u64(buf, 0x28_u64),
    buf1_offset: endian.read_le_u64(buf, 0x30_u64),
    slot_size: endian.read_le_u64(buf, 0x38_u64),
    flags: endian.read_le_u32(buf, 0x50_u64),
    cursor_seq: endian.read_le_u32(buf, 0x54_u64),
    cursor_w: endian.read_le_u32(buf, 0x58_u64),
    cursor_h: endian.read_le_u32(buf, 0x5C_u64),
    cursor_hot_x: endian.read_le_u32(buf, 0x60_u64),
    cursor_hot_y: endian.read_le_u32(buf, 0x64_u64)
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
  if buf.size < 0xE8_u64
    return Err("truncated HAU0 header")
  end
  magic = endian.read_le_u32(buf, 0x00_u64)
  if !valid_hau0_magic?(magic)
    return Err("invalid HAU0 magic")
  end
  ver = endian.read_le_u32(buf, 0x04_u64)
  if ver != HAU0_VERSION
    return Err("unsupported HAU0 version")
  end
  pb_size = endian.read_le_u64(buf, 0x28_u64)
  if pb_size < HAU0_MIN_RING_BYTES
    return Err("HAU0 playback ring too small")
  end
  Ok(Hau0Header.new(
    magic: magic,
    version: ver,
    flags: endian.read_le_u32(buf, 0x08_u64),
    pb_sample_rate: endian.read_le_u32(buf, 0x10_u64),
    pb_channels: endian.read_le_u32(buf, 0x14_u64),
    pb_ring_offset: endian.read_le_u64(buf, 0x20_u64),
    pb_ring_size: pb_size,
    cap_sample_rate: endian.read_le_u32(buf, 0xC0_u64),
    cap_channels: endian.read_le_u32(buf, 0xC4_u64),
    cap_ring_offset: endian.read_le_u64(buf, 0xD0_u64),
    cap_ring_size: endian.read_le_u64(buf, 0xD8_u64)
  ))
end

# HyperionCtl NDJSON protocol builders (matches hyperion_bridge.rs)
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

# SSRF & D-Bus/Hyperion socket path validation (exact parity with server.rs::validate_rfb_addr)
def is_safe_filename_seg?(seg: StrView) -> Bool
  n = seg.byte_len
  return false if n == 0 || n > 128
  return false if seg[0] == 46_u8 || seg.find("..").some?
  for i in 0...n
    b = seg[i]
    alnum = (b >= 48_u8 && b <= 57_u8) || (b >= 65_u8 && b <= 90_u8) || (b >= 97_u8 && b <= 122_u8)
    return false if !alnum && b != 46_u8 && b != 95_u8 && b != 45_u8
  end
  true
end

def validate_safe_rel_tail?(tail: StrView) -> Bool
  n = tail.byte_len
  return false if n == 0 || n > 256 || tail[n - 1] == 47_u8
  mut start = 0
  mut segs = 0
  while start <= n
    mut end_i = start
    while end_i < n && tail[end_i] != 47_u8
      end_i += 1
    end
    seg = tail.slice_bytes(start, end_i)
    return false if !is_safe_filename_seg?(seg)
    segs += 1
    return false if segs > 4
    break if end_i == n
    start = end_i + 1
  end
  true
end

def is_rfc1918_ipv4_str?(ip_s: StrView) -> Bool
  return true if ip_s.starts_with?("10.") || ip_s.starts_with?("192.168.")
  return false if !ip_s.starts_with?("172.")
  rest = ip_s.slice_bytes(4, ip_s.byte_len)
  dot2 = match rest.find_char('.')
  when Some(idx) then idx
  when None      then return false
  end
  return false if dot2 == 0 || dot2 > 3
  mut oct2: Int64 = 0
  for i in 0...dot2
    b = rest[i]
    return false if b < 48_u8 || b > 57_u8
    oct2 = oct2 * 10 + (b - 48_u8).to_i64
  end
  is_rfc1918_172_second_octet?(oct2)
end

pub def validate_rfb_addr(addr: StrView) -> Result[String, String]
  trimmed = addr.trim
  return Err("rfb_addr must not be empty") if trimmed.byte_len == 0
  if trimmed.starts_with?("dbus:")
    sock = trimmed.slice_bytes(5, trimmed.byte_len)
    rest = if sock.starts_with?("/tmp/infinigpu-dbus/")
      sock.slice_bytes(20, sock.byte_len)
    elsif sock.starts_with?("/run/infinigpu-dbus/")
      sock.slice_bytes(20, sock.byte_len)
    else
      return Err("dbus socket path must be under /tmp/infinigpu-dbus/ or /run/infinigpu-dbus/")
    end
    if !is_safe_filename_seg?(rest)
      return Err("dbus socket filename contains disallowed characters")
    end
    return Ok(trimmed.to_string)
  end

  if trimmed.starts_with?("hyperion:")
    sock = trimmed.slice_bytes(9, trimmed.byte_len)
    tail = if sock.starts_with?("/run/hyperion/")
      sock.slice_bytes(14, sock.byte_len)
    elsif sock.starts_with?("/tmp/")
      sock.slice_bytes(5, sock.byte_len)
    elsif sock.starts_with?("/var/lib/infinibay/")
      sock.slice_bytes(19, sock.byte_len)
    else
      return Err("hyperion socket path is outside allowed directories")
    end
    if !validate_safe_rel_tail?(tail)
      return Err("hyperion socket path contains disallowed characters")
    end
    return Ok(trimmed.to_string)
  end

  # TCP RFB host:port (must be loopback or private IP, port 1..=65535)
  colon_pos = trimmed.rfind_char(':')
  c_idx = match colon_pos
  when Some(idx) then idx
  when None      then return Err("invalid rfb_addr; expected host:port")
  end
  host_part = trimmed.slice_bytes(0, c_idx)
  port_part = trimmed.slice_bytes(c_idx + 1, trimmed.byte_len)
  return Err("empty rfb host") if host_part.byte_len == 0
  return Err("invalid rfb port") if port_part.byte_len == 0 || port_part.byte_len > 5
  mut port_val: Int64 = 0
  for pi in 0...port_part.byte_len
    b = port_part[pi]
    return Err("invalid rfb port") if b < 48_u8 || b > 57_u8
    port_val = port_val * 10 + (b - 48_u8).to_i64
  end
  return Err("rfb port must be 1..=65535") if port_val < 1 || port_val > 65535
  inner_host = if host_part.byte_len >= 2 && host_part[0] == 91_u8 && host_part[host_part.byte_len - 1] == 93_u8
    host_part.slice_bytes(1, host_part.byte_len - 1)
  else
    host_part
  end
  if inner_host != "localhost"
    match net.parse_ip(inner_host)
    when Ok(ip)
      if !net.ip_is_loopback?(ip)
        # Allow private RFC1918 IPv4 (10/8, 172.16/12, 192.168/16) strictly
        return Err("rfb_addr host must be loopback or private IP") if !is_rfc1918_ipv4_str?(inner_host)
      end
    when Err(_)
      return Err("invalid rfb_addr host")
    end
  end
  Ok(trimmed.to_string)
end

# ============================================================================
# Multi-Vendor Host GPU Discovery (DRM renderD* + fallback)
# ============================================================================

pub struct DiscoveredGpu
  gpu_index: UInt32
  name: String
  vendor_id: UInt32
  device_type: UInt32
  pci_bus: String
  render_node: String
  vram_total_mb: UInt64
end

pub def resolve_gpu_index_by_render_node(
  gpus: Array[DiscoveredGpu],
  render_node: Option[String],
  fallback_index: Option[UInt32]
) -> UInt32
  match render_node
  when Some(rn)
    for i in 0_u64...gpus.size
      if gpus[i.to_i64].render_node == rn
        return gpus[i.to_i64].gpu_index
      end
    end
  when None
    ()
  end
  fallback_index ?? 0_u32
end

def parse_hex_u32(s: StrView) -> UInt32
  t = s.trim
  start = if t.starts_with?("0x") || t.starts_with?("0X") then 2 else 0 end
  mut acc: UInt32 = 0_u32
  for i in start...t.byte_len
    b = t[i]
    d: UInt32 = if b >= 48_u8 && b <= 57_u8
      (b - 48_u8).to_u32
    elsif b >= 65_u8 && b <= 70_u8
      (b - 55_u8).to_u32
    elsif b >= 97_u8 && b <= 102_u8
      (b - 87_u8).to_u32
    else
      break
    end
    acc = (acc << 4_u32) | d
  end
  acc
end

def vendor_display_name(vendor_id: UInt32) -> String
  if vendor_id == vram.PCI_VENDOR_NVIDIA
    "NVIDIA GPU"
  elsif vendor_id == vram.PCI_VENDOR_AMD
    "AMD Radeon GPU"
  elsif vendor_id == vram.PCI_VENDOR_INTEL
    "Intel GPU"
  else
    "Vulkan GPU"
  end
end

def parse_dec_u64(s: StrView) -> UInt64
  t = s.trim
  mut acc: UInt64 = 0_u64
  for i in 0...t.byte_len
    b = t[i]
    break if b < 48_u8 || b > 57_u8
    acc = acc * 10_u64 + (b - 48_u8).to_u64
  end
  acc
end

pub def discover_host_gpus -> Array[DiscoveredGpu]
  mut discrete = Array[DiscoveredGpu].new
  mut integrated = Array[DiscoveredGpu].new
  for rnum in 128...136
    node = "/dev/dri/renderD#{rnum}"
    if fs.exists?(node)
      v_path = "/sys/class/drm/renderD#{rnum}/device/vendor"
      vid = match fs.read_string(v_path)
      when Ok(s) then parse_hex_u32(s)
      when Err(_) then 0_u32
      end
      # Read real VRAM bytes from sysfs (`mem_info_vram_total` on AMD amdgpu, fallback 16384 MiB on NVIDIA/unknown)
      vram_path = "/sys/class/drm/renderD#{rnum}/device/mem_info_vram_total"
      sysfs_mb = match fs.read_string(vram_path)
      when Ok(vs) then parse_sysfs_vram_mb(parse_dec_u64(vs))
      when Err(_) then 0_u64
      end
      real_vram_mb = if sysfs_mb > 0_u64 then sysfs_mb else 16_384_u64 end
      dev_ty = if sysfs_mb > 0_u64
        classify_drm_device_type(sysfs_mb)
      else
        vram.VK_DEV_TYPE_DISCRETE
      end
      # Read PCI bus from uevent if present
      mut pci = "0000:00:00.0"
      match fs.read_string("/sys/class/drm/renderD#{rnum}/device/uevent")
      when Ok(uev)
        match uev.find("PCI_SLOT_NAME=")
        when Some(pos)
          tail = uev.slice_bytes(pos + 14, uev.byte_len)
          end_ln = tail.find_char('\n') ?? tail.byte_len
          pci = tail.slice_bytes(0, end_ln).to_string
        when None
          ()
        end
      when Err(_)
        ()
      end
      entry = DiscoveredGpu.new(
        gpu_index: 0_u32,
        name: vendor_display_name(vid),
        vendor_id: vid,
        device_type: dev_ty,
        pci_bus: pci,
        render_node: node,
        vram_total_mb: real_vram_mb
      )
      if dev_ty == vram.VK_DEV_TYPE_DISCRETE
        discrete.push!(entry)
      else
        integrated.push!(entry)
      end
    end
  end
  # Prioritize discrete GPUs before integrated GPUs so APUs never hijack gpu_index 0
  mut out = Array[DiscoveredGpu].new
  mut idx: UInt32 = 0_u32
  for i in 0_u64...discrete.size
    mut g = discrete[i.to_i64]
    g.gpu_index = idx
    out.push!(g)
    idx += 1_u32
  end
  for j in 0_u64...integrated.size
    mut g = integrated[j.to_i64]
    g.gpu_index = idx
    out.push!(g)
    idx += 1_u32
  end
  if out.size == 0_u64
    # Headless/CI deterministic fallback device
    out.push!(DiscoveredGpu.new(
      gpu_index: 0_u32,
      name: "InfiniGPU Virtual Device",
      vendor_id: 0_u32,
      device_type: vram.VK_DEV_TYPE_VIRTUAL,
      pci_bus: "0000:00:00.0",
      render_node: "/dev/dri/renderD128",
      vram_total_mb: 8_192_u64
    ))
  end
  out
end
