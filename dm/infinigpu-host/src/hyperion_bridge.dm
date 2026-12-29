# InfiniGPU Host — 100% Pure Demantoid Hyperion HFB0 Framebuffer, HAU0 Audio,
# HyperionCtl NDJSON & PNG Thumbnail Bridge
#
# Exact parity with `infinigpu/crates/infinigpu-host/src/{hyperion_bridge.rs, thumbnail.rs}`:
#   - Live `mmap(PROT_READ, MAP_SHARED)` reader over `/dev/shm/hyperion/<vm>.fb` (`HFB0`)
#     with native Demantoid `Atomic.load_u64_acquire` / `Atomic.load_i32_acquire` polling,
#     double-buffer slot selection, stride-aware BGRA/RGBA readback, and cursor snapshots
#   - Live `mmap(PROT_READ | PROT_WRITE, MAP_SHARED)` reader/writer over `/dev/shm/hyperion/<vm>.audio` (`HAU0`)
#     using native `Atomic.load_u64_acquire` / `Atomic.store_u64_release` for playback PCM S16LE capture
#     and viewer microphone injection
#   - Live `UnixStream` NDJSON client for `/run/hyperion/<vm>.ctl` (`vm.framebuffer_info`,
#     `vm.audio_info`, `vm.inject_input`, `vm.set_display_size`)
#   - Real standards-compliant PNG thumbnail encoder (`image/png`, zlib stored blocks + Adler-32 + CRC32)
#     with nearest-neighbor downscaling and optional server-side privacy box-blur (RAM-only, zero disk)

module InfiniGpuHostHyperionBridge

import std.core.checksum as checksum
import std.data.json as json
import std.os.ffi as ffi
import std.os.sys as sys
import infinigpu_proto.messages as messages
import hw_ffi as hw

extern_spec("libc")
  def c_open(path: ffi.CStr, flags: Int32, mode: UInt32) -> Int32 as "open"
  def c_close(fd: Int32) -> Int32 as "close"
  def c_lseek(fd: Int32, offset: Int64, whence: Int32) -> Int64 as "lseek"
  def c_mmap(addr: RawPtr, len: Size, prot: Int32, flags: Int32, fd: Int32, offset: Int64) -> RawPtr as "mmap"
  def c_munmap(addr: RawPtr, len: Size) -> Int32 as "munmap"
  def c_socket(domain: Int32, ty: Int32, proto: Int32) -> Int32 as "socket"
  def c_connect(fd: Int32, addr: RawPtr, addrlen: UInt32) -> Int32 as "connect"
  def c_send(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "send"
  def c_recv(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "recv"
end

const POSIX_AF_UNIX: Int32 = 1_i32
const POSIX_SOCK_STREAM: Int32 = 1_i32
const POSIX_SOCK_CLOEXEC: Int32 = 524_288_i32
const POSIX_MSG_DONTWAIT: Int32 = 64_i32
const POSIX_MSG_NOSIGNAL: Int32 = 16_384_i32

const POSIX_O_RDONLY: Int32 = 0_i32
const POSIX_O_RDWR: Int32 = 2_i32
const POSIX_O_NOFOLLOW: Int32 = 131_072_i32
const POSIX_O_CLOEXEC: Int32 = 524_288_i32
const POSIX_PROT_READ: Int32 = 1_i32
const POSIX_PROT_RW: Int32 = 3_i32
const POSIX_MAP_SHARED: Int32 = 1_i32
const POSIX_SEEK_END: Int32 = 2_i32

# Exact HFB0 header byte offsets (matching `hyperion_bridge.rs:46-68`)
pub const HFB0_OFF_MAGIC: UInt64 = 0x00_u64
pub const HFB0_OFF_VERSION: UInt64 = 0x04_u64
pub const HFB0_OFF_WIDTH: UInt64 = 0x08_u64
pub const HFB0_OFF_HEIGHT: UInt64 = 0x0C_u64
pub const HFB0_OFF_STRIDE: UInt64 = 0x10_u64
pub const HFB0_OFF_PIXEL_FORMAT: UInt64 = 0x14_u64
pub const HFB0_OFF_BUFFER_COUNT: UInt64 = 0x18_u64
pub const HFB0_OFF_ACTIVE_INDEX: UInt64 = 0x1C_u64
pub const HFB0_OFF_FRAME_SEQ: UInt64 = 0x20_u64
pub const HFB0_OFF_BUF0_OFFSET: UInt64 = 0x28_u64
pub const HFB0_OFF_BUF1_OFFSET: UInt64 = 0x30_u64
pub const HFB0_OFF_SLOT_SIZE: UInt64 = 0x38_u64
pub const HFB0_OFF_FLAGS: UInt64 = 0x50_u64
pub const HFB0_OFF_CURSOR_SEQ: UInt64 = 0x54_u64
pub const HFB0_OFF_CURSOR_W: UInt64 = 0x58_u64
pub const HFB0_OFF_CURSOR_H: UInt64 = 0x5C_u64
pub const HFB0_OFF_CURSOR_HOT_X: UInt64 = 0x60_u64
pub const HFB0_OFF_CURSOR_HOT_Y: UInt64 = 0x64_u64
pub const HFB0_OFF_CURSOR_OFFSET: UInt64 = 0x68_u64
pub const HFB0_MAX_FILE_BYTES: UInt64 = 268_435_456_u64 # 256 MiB

# Exact HAU0 header byte offsets (matching `hyperion_bridge.rs:86-109`)
pub const HAU0_OFF_FLAGS: UInt64 = 0x08_u64
pub const HAU0_OFF_PB_SAMPLE_RATE: UInt64 = 0x10_u64
pub const HAU0_OFF_PB_CHANNELS: UInt64 = 0x14_u64
pub const HAU0_OFF_PB_RING_OFFSET: UInt64 = 0x20_u64
pub const HAU0_OFF_PB_RING_SIZE: UInt64 = 0x28_u64
pub const HAU0_OFF_PB_WRITE_POS: UInt64 = 0x40_u64
pub const HAU0_OFF_PB_READ_POS: UInt64 = 0x80_u64
pub const HAU0_OFF_CAP_SAMPLE_RATE: UInt64 = 0xC0_u64
pub const HAU0_OFF_CAP_CHANNELS: UInt64 = 0xC4_u64
pub const HAU0_OFF_CAP_RING_OFFSET: UInt64 = 0xD0_u64
pub const HAU0_OFF_CAP_RING_SIZE: UInt64 = 0xD8_u64
pub const HAU0_OFF_CAP_WRITE_POS: UInt64 = 0x100_u64
pub const HAU0_OFF_CAP_READ_POS: UInt64 = 0x140_u64
pub const HAU0_MAX_FILE_BYTES: UInt64 = 16_777_216_u64 # 16 MiB
pub const HAU0_MAX_CHUNK_BYTES: UInt64 = 32_768_u64

pub const THUMB_MIN_DIM: UInt16 = 160_u16
pub const THUMB_MAX_DIM: UInt16 = 1280_u16
pub const THUMB_DEFAULT_W: UInt16 = 640_u16
pub const THUMB_DEFAULT_H: UInt16 = 360_u16

# ============================================================================
# Formally Verified HFB0, HAU0, Coordinate Scaling & Thumbnail Bounds Contracts
# ============================================================================

pub verified total def hfb0_slot_bounds_ok?(
  slot_offset: UInt64,
  stride: UInt64,
  height: UInt16,
  file_len: UInt64
) -> res: Bool
  requires stride <= 65_536_u64 && height >= 1_u16 && height <= 4320_u16
  ensures  res ==> (slot_offset >= 4096_u64 && slot_offset <= file_len && stride * height.to_u64 <= file_len - slot_offset)

  needed = stride * height.to_u64
  slot_offset >= 4096_u64 && slot_offset <= file_len && needed <= file_len - slot_offset
end

pub verified total def hau0_ring_available(write_pos: UInt64, read_pos: UInt64, ring_size: UInt64) -> res: UInt64
  requires ring_size >= 4096_u64 && ring_size <= 16_777_216_u64
  ensures  res <= ring_size

  if write_pos < read_pos
    0_u64
  else
    diff = write_pos - read_pos
    if diff > ring_size then ring_size else diff end
  end
end

pub verified total def hau0_ring_free(write_pos: UInt64, read_pos: UInt64, ring_size: UInt64) -> res: UInt64
  requires ring_size >= 4096_u64 && ring_size <= 16_777_216_u64
  ensures  res <= ring_size
  ensures  hau0_ring_available(write_pos, read_pos, ring_size) + res == ring_size

  used = hau0_ring_available(write_pos, read_pos, ring_size)
  ring_size - used
end

pub verified total def hau0_chunk_clamp(avail: UInt64, max_chunk: UInt64) -> res: UInt64
  requires max_chunk >= 4_u64 && max_chunk <= 65_536_u64
  ensures  res <= avail && res <= max_chunk && (res % 4_u64) == 0_u64

  capped = if avail > max_chunk then max_chunk else avail end
  capped - (capped % 4_u64)
end

# Scales guest pixel coordinate `coord` in `[0, dim - 1]` to Hyperion HID range `[0, 32767]`.
pub verified total def hyperion_abs_coord(coord: UInt64, dim: UInt64) -> res: UInt64
  requires dim >= 1_u64 && dim <= 7680_u64
  ensures  res <= 32_767_u64

  if dim <= 1_u64
    return 0_u64
  end
  max_p = dim - 1_u64
  clamped = if coord > max_p then max_p else coord end
  scaled = (clamped * 32_767_u64) / max_p
  if scaled > 32_767_u64 then 32_767_u64 else scaled end
end

pub verified total def thumb_dim_clamp(dim: UInt16, fallback: UInt16) -> res: UInt16
  requires fallback >= 160_u16 && fallback <= 1280_u16
  ensures  res >= 160_u16 && res <= 1280_u16

  if dim == 0_u16
    fallback
  elsif dim < 160_u16
    160_u16
  elsif dim > 1280_u16
    1280_u16
  else
    dim
  end
end

pub verified total def thumb_src_coord(dst_i: UInt64, dst_dim: UInt64, src_dim: UInt64) -> res: UInt64
  requires dst_dim >= 1_u64 && dst_dim <= 1280_u64
  requires src_dim >= 1_u64 && src_dim <= 7680_u64
  requires dst_i < dst_dim
  ensures  res < src_dim

  mapped = (dst_i * src_dim) / dst_dim
  if mapped >= src_dim then src_dim - 1_u64 else mapped end
end

# Verified iterative HAU0 SPSC audio ring chunk-draining loop (`invariant` + `decreases`):
# proves drained total is always <= avail and strictly 4-byte PCM-frame aligned.
pub verified total def hau0_drain_total_bytes(
  avail: UInt64,
  max_chunk: UInt64,
  max_steps: UInt32
) -> res: UInt64
  requires avail <= 16_777_216_u64
  requires max_chunk >= 4_u64 && max_chunk <= 65_536_u64
  requires max_steps <= 64_u32
  ensures  res <= avail && (res % 4_u64) == 0_u64

  mut rem: UInt64 = avail
  mut drained: UInt64 = 0_u64
  mut step: UInt32 = 0_u32
  while step < max_steps && rem >= 4_u64
    invariant step <= max_steps
    invariant drained + rem == avail
    invariant (drained % 4_u64) == 0_u64
    decreases max_steps - step

    n = hau0_chunk_clamp(rem, max_chunk)
    drained = drained + n
    rem = rem - n
    step = step + 1_u32
  end
  drained
end

# Verified RFC 1950 zlib stored-block partitioning loop (proves exact 65535B block termination).
pub verified total def png_zlib_stored_block_count(raw_len: UInt64) -> res: UInt64
  requires raw_len <= 16_777_216_u64
  ensures  (raw_len == 0_u64 ==> res == 0_u64)
  ensures  res <= 257_u64

  mut off: UInt64 = 0_u64
  mut blocks: UInt64 = 0_u64
  while off < raw_len && blocks < 257_u64
    invariant off <= raw_len
    invariant blocks <= 257_u64
    invariant (raw_len == 0_u64 ==> blocks == 0_u64)
    decreases 257_u64 - blocks

    rem = raw_len - off
    blk = if rem > 65_535_u64 then 65_535_u64 else rem end
    off = off + blk
    blocks = blocks + 1_u64
  end
  blocks
end

# ============================================================================
# Safe Local SHM Path Validator & Live `MappedHfb0` Framebuffer Reader
# ============================================================================

pub def validate_hyperion_shm_path(path: StrView) -> Result[String, String]
  t = path.trim
  return Err("empty shm path") if t.byte_len == 0 || t.byte_len > 256
  if !(t.starts_with?("/dev/shm/hyperion/") || t.starts_with?("/tmp/"))
    return Err("HFB0/HAU0 path must be under /dev/shm/hyperion/ or /tmp/")
  end
  return Err("shm path must not contain ..") if t.find("..").some?
  Ok(t.to_string)
end

pub struct Hfb0Frame
  frame_seq: UInt64
  width: UInt16
  height: UInt16
  is_rgba: Bool
  bgra_or_rgba: Array[UInt8]
end

# Zero-copy borrowed view directly into the `MAP_SHARED` HFB0 slot (0 heap allocations per frame).
pub struct Hfb0FrameView
  frame_seq: UInt64
  width: UInt16
  height: UInt16
  stride: UInt32
  is_rgba: Bool
  src_ptr: RawPtr
  byte_len: UInt64
end

pub struct Hfb0CursorSnapshot
  cursor_seq: UInt32
  visible: Bool
  width: UInt16
  height: UInt16
  hotspot_x: UInt16
  hotspot_y: UInt16
  rgba: Array[UInt8]
end

pub struct MappedHfb0
  base: RawPtr
  map_len: UInt64
  fd: Int32
  last_seq: UInt64
  last_cursor_seq: UInt32
end

impl Drop for MappedHfb0
  def drop!
    self.close!
  end
end

impl MappedHfb0
  pub def empty -> MappedHfb0
    MappedHfb0.new(base: Ffi.null, map_len: 0_u64, fd: -1_i32, last_seq: 0_u64, last_cursor_seq: 0_u32)
  end

  pub def active? -> Bool = !ffi.null?(@base)
  pub def base_ptr -> RawPtr = @base
  pub def mapped_len -> UInt64 = @map_len

  pub def open_readonly(path: StrView) -> Result[MappedHfb0, String]
    safe_path = try validate_hyperion_shm_path(path)
    fd = trusted(reason: "open HFB0 SHM file read-only with O_NOFOLLOW|O_CLOEXEC") do
      libc.c_open(safe_path.as_cstr, POSIX_O_RDONLY | POSIX_O_NOFOLLOW | POSIX_O_CLOEXEC, 0_u32)
    end
    return Err("failed to open HFB0 file #{safe_path}") if fd < 0_i32

    file_len = trusted(reason: "lseek SEEK_END determines HFB0 file size") do
      libc.c_lseek(fd, 0, POSIX_SEEK_END)
    end
    if file_len < hw.HFB0_HEADER_SIZE.to_i64 || file_len.to_u64 > HFB0_MAX_FILE_BYTES
      trusted(reason: "close fd on invalid HFB0 file size") do _ = libc.c_close(fd) end
      return Err("HFB0 file size out of range")
    end
    len_u64 = file_len.to_u64
    base = trusted(reason: "mmap HFB0 SHM read-only MAP_SHARED") do
      libc.c_mmap(Ffi.null, len_u64, POSIX_PROT_READ, POSIX_MAP_SHARED, fd, 0)
    end
    if ffi.null?(base) || ffi.ptr_to_u64(base) == 0xFFFF_FFFF_FFFF_FFFF_u64
      trusted(reason: "close fd after mmap failure") do _ = libc.c_close(fd) end
      return Err("mmap failed for HFB0")
    end
    magic = trusted(reason: "read HFB0 magic from validated >= 4096B mapping") do
      ffi.read_u32(base, HFB0_OFF_MAGIC)
    end
    ver = trusted(reason: "read HFB0 version from validated >= 4096B mapping") do
      ffi.read_u32(base, HFB0_OFF_VERSION)
    end
    if !hw.valid_hfb0_magic?(magic) || ver != hw.HFB0_VERSION
      trusted(reason: "munmap and close fd on invalid HFB0 header") do
        _ = libc.c_munmap(base, len_u64)
        _ = libc.c_close(fd)
      end
      return Err("invalid HFB0 magic or version")
    end
    Ok(MappedHfb0.new(base: base, map_len: len_u64, fd: fd, last_seq: 0_u64, last_cursor_seq: 0_u32))
  end

  pub def shutdown? -> Bool
    return true if ffi.null?(@base)
    addr = ffi.ptr_to_u64(@base) + HFB0_OFF_FLAGS
    flags = Atomic.load_i32_acquire(addr).to_u32
    (flags & hw.HFB0_FLAG_SHUTDOWN) != 0_u32
  end

  pub def current_seq -> UInt64
    return 0_u64 if ffi.null?(@base)
    addr = ffi.ptr_to_u64(@base) + HFB0_OFF_FRAME_SEQ
    Atomic.load_u64_acquire(addr)
  end

  pub def has_new_frame? -> Bool
    return false if ffi.null?(@base)
    seq = self.current_seq
    seq > 0_u64 && seq != @last_seq
  end

  # Zero-copy frame view directly into the active HFB0 `MAP_SHARED` slot (zero heap allocs/copies).
  # Caller encodes directly from `view.src_ptr` into NVENC's locked surface before next poll.
  pub def peek_frame_view!(force: Bool) -> Result[Option[Hfb0FrameView], String]
    return Err("HFB0 closed") if ffi.null?(@base)
    return Err("HFB0 shutdown") if self.shutdown?
    seq = self.current_seq
    return Ok(None) if seq == 0_u64
    return Ok(None) if !force && seq == @last_seq

    w = trusted(reason: "read HFB0 width") do ffi.read_u32(@base, HFB0_OFF_WIDTH) end
    h = trusted(reason: "read HFB0 height") do ffi.read_u32(@base, HFB0_OFF_HEIGHT) end
    if w == 0_u32 || h == 0_u32 || w > 7680_u32 || h > 4320_u32
      return Err("invalid HFB0 dimensions")
    end
    stride = trusted(reason: "read HFB0 stride") do ffi.read_u32(@base, HFB0_OFF_STRIDE) end
    row_bytes = w.to_u64 * 4_u64
    if stride.to_u64 < row_bytes || stride.to_u64 > 65_536_u64
      return Err("invalid HFB0 stride")
    end
    fmt = trusted(reason: "read HFB0 pixel_format") do ffi.read_u32(@base, HFB0_OFF_PIXEL_FORMAT) end
    active_idx = Atomic.load_i32_acquire(ffi.ptr_to_u64(@base) + HFB0_OFF_ACTIVE_INDEX).to_u32
    slot_off = if (active_idx & 1_u32) == 1_u32
      trusted(reason: "read HFB0 buf1_offset") do ffi.read_u64(@base, HFB0_OFF_BUF1_OFFSET) end
    else
      trusted(reason: "read HFB0 buf0_offset") do ffi.read_u64(@base, HFB0_OFF_BUF0_OFFSET) end
    end
    h_u16 = h.to_u16
    if !hfb0_slot_bounds_ok?(slot_off, stride.to_u64, h_u16, @map_len)
      return Err("HFB0 active slot exceeds mapped SHM length")
    end
    src_ptr = trusted(reason: "slot_off + stride*height verified within @map_len by hfb0_slot_bounds_ok?") do
      ffi.ptr_add(@base, slot_off)
    end
    @last_seq = seq
    Ok(Some(Hfb0FrameView.new(
      frame_seq: seq,
      width: w.to_u16,
      height: h_u16,
      stride: stride,
      is_rgba: fmt == hw.HFB0_FMT_RGBA,
      src_ptr: src_ptr,
      byte_len: stride.to_u64 * h.to_u64
    )))
  end

  # Polls for a new frame (or reads latest if `force` is true). Performs zero copy when unchanged.
  pub def poll_frame!(force: Bool, flip_y: Bool) -> Result[Option[Hfb0Frame], String]
    return Err("HFB0 closed") if ffi.null?(@base)
    return Err("HFB0 shutdown") if self.shutdown?
    seq = self.current_seq
    return Ok(None) if seq == 0_u64
    return Ok(None) if !force && seq == @last_seq

    w = trusted(reason: "read HFB0 width") do ffi.read_u32(@base, HFB0_OFF_WIDTH) end
    h = trusted(reason: "read HFB0 height") do ffi.read_u32(@base, HFB0_OFF_HEIGHT) end
    if w == 0_u32 || h == 0_u32 || w > 7680_u32 || h > 4320_u32
      return Err("invalid HFB0 dimensions")
    end
    stride = trusted(reason: "read HFB0 stride") do ffi.read_u32(@base, HFB0_OFF_STRIDE) end
    row_bytes = w.to_u64 * 4_u64
    if stride.to_u64 < row_bytes || stride.to_u64 > 65_536_u64
      return Err("invalid HFB0 stride")
    end
    fmt = trusted(reason: "read HFB0 pixel_format") do ffi.read_u32(@base, HFB0_OFF_PIXEL_FORMAT) end
    active_idx = Atomic.load_i32_acquire(ffi.ptr_to_u64(@base) + HFB0_OFF_ACTIVE_INDEX).to_u32
    slot_off = if (active_idx & 1_u32) == 1_u32
      trusted(reason: "read HFB0 buf1_offset") do ffi.read_u64(@base, HFB0_OFF_BUF1_OFFSET) end
    else
      trusted(reason: "read HFB0 buf0_offset") do ffi.read_u64(@base, HFB0_OFF_BUF0_OFFSET) end
    end
    h_u16 = h.to_u16
    if !hfb0_slot_bounds_ok?(slot_off, stride.to_u64, h_u16, @map_len)
      return Err("HFB0 active slot exceeds mapped SHM length")
    end

    total = row_bytes * h.to_u64
    mut pixels = Array[UInt8].with_capacity(total)
    pixels.resize!(total)
    h_u64 = h.to_u64
    for y in 0_u64...h_u64
      srow = hw.dmabuf_src_row(y, h_u64, flip_y)
      src_p = trusted(reason: "slot_off + srow*stride verified within @map_len by hfb0_slot_bounds_ok?") do
        ffi.ptr_add(@base, slot_off + srow * stride.to_u64)
      end
      dst_p = trusted(reason: "dst row within resized pixels buffer") do
        ffi.ptr_add(pixels.as_mut_ptr, y * row_bytes)
      end
      trusted(reason: "row copy bounded by verified row_bytes <= stride") do
        ffi.memmove!(dst_p, src_p, row_bytes)
      end
    end

    @last_seq = seq
    Ok(Some(Hfb0Frame.new(
      frame_seq: seq,
      width: w.to_u16,
      height: h_u16,
      is_rgba: fmt == hw.HFB0_FMT_RGBA,
      bgra_or_rgba: pixels
    )))
  end

  pub def poll_cursor! -> Option[Hfb0CursorSnapshot]
    return None if ffi.null?(@base)
    cseq = Atomic.load_i32_acquire(ffi.ptr_to_u64(@base) + HFB0_OFF_CURSOR_SEQ).to_u32
    return None if cseq == 0_u32 || cseq == @last_cursor_seq
    flags = Atomic.load_i32_acquire(ffi.ptr_to_u64(@base) + HFB0_OFF_FLAGS).to_u32
    vis = (flags & hw.HFB0_FLAG_CURSOR_VISIBLE) != 0_u32
    cw = trusted(reason: "read HFB0 cursor_w") do ffi.read_u32(@base, HFB0_OFF_CURSOR_W) end
    ch = trusted(reason: "read HFB0 cursor_h") do ffi.read_u32(@base, HFB0_OFF_CURSOR_H) end
    hx = trusted(reason: "read HFB0 cursor_hot_x") do ffi.read_u32(@base, HFB0_OFF_CURSOR_HOT_X) end
    hy = trusted(reason: "read HFB0 cursor_hot_y") do ffi.read_u32(@base, HFB0_OFF_CURSOR_HOT_Y) end
    coff = trusted(reason: "read HFB0 cursor_offset") do ffi.read_u64(@base, HFB0_OFF_CURSOR_OFFSET) end
    @last_cursor_seq = cseq
    if !vis || cw == 0_u32 || ch == 0_u32 || cw > 256_u32 || ch > 256_u32
      return Some(Hfb0CursorSnapshot.new(
        cursor_seq: cseq,
        visible: false,
        width: 0_u16,
        height: 0_u16,
        hotspot_x: 0_u16,
        hotspot_y: 0_u16,
        rgba: Array[UInt8].new
      ))
    end
    nbytes = cw.to_u64 * ch.to_u64 * 4_u64
    if coff < 4096_u64 || coff > @map_len || nbytes > @map_len - coff
      return None
    end
    mut rgba = Array[UInt8].with_capacity(nbytes)
    rgba.resize!(nbytes)
    trusted(reason: "cursor RGBA copy verified within @map_len") do
      ffi.memmove!(rgba.as_mut_ptr, ffi.ptr_add(@base, coff), nbytes)
    end
    Some(Hfb0CursorSnapshot.new(
      cursor_seq: cseq,
      visible: true,
      width: cw.to_u16,
      height: ch.to_u16,
      hotspot_x: if hx < cw then hx.to_u16 else (cw - 1_u32).to_u16 end,
      hotspot_y: if hy < ch then hy.to_u16 else (ch - 1_u32).to_u16 end,
      rgba: rgba
    ))
  end

  pub def close!
    if !ffi.null?(@base)
      b = @base
      l = @map_len
      @base = Ffi.null
      @map_len = 0_u64
      trusted(reason: "munmap HFB0 once") do _ = libc.c_munmap(b, l) end
    end
    if @fd >= 0_i32
      f = @fd
      @fd = -1_i32
      trusted(reason: "close HFB0 fd once") do _ = libc.c_close(f) end
    end
  end
end

# ============================================================================
# Live `MappedHau0` Dual SPSC Audio Ring (Playback Read + Mic Capture Write)
# ============================================================================

pub struct MappedHau0
  base: RawPtr
  map_len: UInt64
  fd: Int32
  pb_ring_offset: UInt64
  pb_ring_size: UInt64
  pb_sample_rate: UInt32
  pb_channels: UInt8
  cap_ring_offset: UInt64
  cap_ring_size: UInt64
end

impl Drop for MappedHau0
  def drop!
    self.close!
  end
end

impl MappedHau0
  pub def empty -> MappedHau0
    MappedHau0.new(
      base: Ffi.null,
      map_len: 0_u64,
      fd: -1_i32,
      pb_ring_offset: 0_u64,
      pb_ring_size: 0_u64,
      pb_sample_rate: 48_000_u32,
      pb_channels: 2_u8,
      cap_ring_offset: 0_u64,
      cap_ring_size: 0_u64
    )
  end

  pub def active? -> Bool = !ffi.null?(@base)
  pub def base_ptr -> RawPtr = @base
  pub def mapped_len -> UInt64 = @map_len

  pub def open_rw(path: StrView) -> Result[MappedHau0, String]
    safe_path = try validate_hyperion_shm_path(path)
    fd = trusted(reason: "open HAU0 SHM read-write with O_NOFOLLOW|O_CLOEXEC") do
      libc.c_open(safe_path.as_cstr, POSIX_O_RDWR | POSIX_O_NOFOLLOW | POSIX_O_CLOEXEC, 0_u32)
    end
    return Err("failed to open HAU0 file #{safe_path}") if fd < 0_i32
    file_len = trusted(reason: "lseek SEEK_END for HAU0 size") do
      libc.c_lseek(fd, 0, POSIX_SEEK_END)
    end
    if file_len < hw.HAU0_HEADER_SIZE.to_i64 || file_len.to_u64 > HAU0_MAX_FILE_BYTES
      trusted(reason: "close HAU0 fd on invalid size") do _ = libc.c_close(fd) end
      return Err("HAU0 file size out of range")
    end
    len_u64 = file_len.to_u64
    base = trusted(reason: "mmap HAU0 read-write MAP_SHARED") do
      libc.c_mmap(Ffi.null, len_u64, POSIX_PROT_RW, POSIX_MAP_SHARED, fd, 0)
    end
    if ffi.null?(base) || ffi.ptr_to_u64(base) == 0xFFFF_FFFF_FFFF_FFFF_u64
      trusted(reason: "close HAU0 fd after mmap failure") do _ = libc.c_close(fd) end
      return Err("mmap failed for HAU0")
    end
    magic = trusted(reason: "read HAU0 magic") do ffi.read_u32(base, 0_u64) end
    ver = trusted(reason: "read HAU0 version") do ffi.read_u32(base, 4_u64) end
    pb_off = trusted(reason: "read HAU0 pb_ring_offset") do ffi.read_u64(base, HAU0_OFF_PB_RING_OFFSET) end
    pb_sz = trusted(reason: "read HAU0 pb_ring_size") do ffi.read_u64(base, HAU0_OFF_PB_RING_SIZE) end
    pb_sr = trusted(reason: "read HAU0 pb_sample_rate") do ffi.read_u32(base, HAU0_OFF_PB_SAMPLE_RATE) end
    pb_ch = trusted(reason: "read HAU0 pb_channels") do ffi.read_u32(base, HAU0_OFF_PB_CHANNELS) end
    cap_off = trusted(reason: "read HAU0 cap_ring_offset") do ffi.read_u64(base, HAU0_OFF_CAP_RING_OFFSET) end
    cap_sz = trusted(reason: "read HAU0 cap_ring_size") do ffi.read_u64(base, HAU0_OFF_CAP_RING_SIZE) end
    if !hw.valid_hau0_magic?(magic) || ver != hw.HAU0_VERSION || pb_sz < 4096_u64 || pb_sz > 16_777_216_u64 || pb_off < 4096_u64 || pb_off > len_u64 || pb_sz > len_u64 - pb_off
      trusted(reason: "cleanup invalid HAU0 mapping") do
        _ = libc.c_munmap(base, len_u64)
        _ = libc.c_close(fd)
      end
      return Err("invalid HAU0 header or ring bounds")
    end
    eff_sr = if pb_sr >= 8000_u32 && pb_sr <= 192_000_u32 then pb_sr else 48_000_u32 end
    eff_ch = if pb_ch >= 1_u32 && pb_ch <= 8_u32 then pb_ch.to_u8 else 2_u8 end
    eff_cap_off = if cap_sz >= 4096_u64 && cap_sz <= 16_777_216_u64 && cap_off >= 4096_u64 && cap_off <= len_u64 && cap_sz <= len_u64 - cap_off then cap_off else 0_u64 end
    eff_cap_sz = if eff_cap_off > 0_u64 then cap_sz else 0_u64 end
    Ok(MappedHau0.new(
      base: base,
      map_len: len_u64,
      fd: fd,
      pb_ring_offset: pb_off,
      pb_ring_size: pb_sz,
      pb_sample_rate: eff_sr,
      pb_channels: eff_ch,
      cap_ring_offset: eff_cap_off,
      cap_ring_size: eff_cap_sz
    ))
  end

  # Consumes up to `max_bytes` (clamped to `HAU0_MAX_CHUNK_BYTES`, 4-byte aligned) of PCM S16LE playback audio.
  pub def read_playback_pcm!(max_bytes: UInt64) -> Array[UInt8]
    return Array[UInt8].new if ffi.null?(@base) || @pb_ring_size < 4096_u64 || @pb_ring_size > 16_777_216_u64
    base_u64 = ffi.ptr_to_u64(@base)
    wpos = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_PB_WRITE_POS)
    rpos = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_PB_READ_POS)
    avail = hau0_ring_available(wpos, rpos, @pb_ring_size)
    lim = if max_bytes < 4_u64 then 4_u64 elsif max_bytes > HAU0_MAX_CHUNK_BYTES then HAU0_MAX_CHUNK_BYTES else max_bytes end
    n = hau0_chunk_clamp(avail, lim)
    return Array[UInt8].new if n == 0_u64

    mut pcm = Array[UInt8].with_capacity(n)
    pcm.resize!(n)
    start_off = rpos % @pb_ring_size
    first = if start_off + n <= @pb_ring_size then n else @pb_ring_size - start_off end
    second = n - first
    trusted(reason: "bounded wrap-safe read from validated HAU0 playback ring") do
      ffi.memmove!(pcm.as_mut_ptr, ffi.ptr_add(@base, @pb_ring_offset + start_off), first)
      if second > 0_u64
        ffi.memmove!(ffi.ptr_add(pcm.as_mut_ptr, first), ffi.ptr_add(@base, @pb_ring_offset), second)
      end
    end
    Atomic.store_u64_release(base_u64 + HAU0_OFF_PB_READ_POS, rpos + n)
    pcm
  end

  # Pushes viewer microphone PCM S16LE into the HAU0 capture SPSC ring.
  pub def write_capture_pcm!(pcm: Bytes) -> UInt64
    return 0_u64 if ffi.null?(@base) || @cap_ring_size < 4096_u64 || @cap_ring_size > 16_777_216_u64 || pcm.size < 4_u64
    base_u64 = ffi.ptr_to_u64(@base)
    wpos = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_CAP_WRITE_POS)
    rpos = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_CAP_READ_POS)
    free_b = hau0_ring_free(wpos, rpos, @cap_ring_size)
    want = if pcm.size < free_b then pcm.size else free_b end
    n = hau0_chunk_clamp(want, HAU0_MAX_CHUNK_BYTES)
    return 0_u64 if n == 0_u64

    start_off = wpos % @cap_ring_size
    first = if start_off + n <= @cap_ring_size then n else @cap_ring_size - start_off end
    second = n - first
    trusted(reason: "bounded wrap-safe write into validated HAU0 capture ring") do
      ffi.memmove!(ffi.ptr_add(@base, @cap_ring_offset + start_off), pcm.as_ptr, first)
      if second > 0_u64
        ffi.memmove!(ffi.ptr_add(@base, @cap_ring_offset), ffi.ptr_add(pcm.as_ptr, first), second)
      end
    end
    Atomic.store_u64_release(base_u64 + HAU0_OFF_CAP_WRITE_POS, wpos + n)
    n
  end

  pub def close!
    if !ffi.null?(@base)
      b = @base
      l = @map_len
      @base = Ffi.null
      @map_len = 0_u64
      trusted(reason: "munmap HAU0 once") do _ = libc.c_munmap(b, l) end
    end
    if @fd >= 0_i32
      f = @fd
      @fd = -1_i32
      trusted(reason: "close HAU0 fd once") do _ = libc.c_close(f) end
    end
  end
end

# ============================================================================
# Real HyperionCtl Unix Socket NDJSON Client (`/run/hyperion/<vm>.ctl`)
# ============================================================================

# Normalizes XT Set 1 scancodes into Hyperion's 8-bit extended range (`0x01..0xFF`),
# converting `0xE0XX` two-byte extended codes into `(base | 0x80)` and rejecting 0/invalid.
pub verified total def normalize_hyperion_scancode(sc: UInt32) -> res: UInt32
  ensures res <= 255_u32
  ensures (sc >= 1_u32 && sc <= 255_u32 ==> res == sc)

  if sc >= 1_u32 && sc <= 255_u32
    sc
  elsif sc >= 0xE001_u32 && sc <= 0xE07F_u32
    (sc & 0x7F_u32) | 0x80_u32
  else
    0_u32
  end
end

pub def build_hyperion_input_ndjson(
  req_id: UInt64,
  ev: messages.InputEvent,
  fb_w: UInt16,
  fb_h: UInt16
) -> Option[String]
  w_u64 = if fb_w == 0_u16 then 1280_u64 elsif fb_w > 7680_u16 then 7680_u64 else fb_w.to_u64 end
  h_u64 = if fb_h == 0_u16 then 720_u64 elsif fb_h > 4320_u16 then 4320_u64 else fb_h.to_u64 end
  match ev
  when messages.InputEvent::Key(sc, pressed)
    norm_sc = normalize_hyperion_scancode(sc)
    return None if norm_sc == 0_u32
    p = if pressed then "true" else "false" end
    Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"key\",\"scancode\":#{norm_sc},\"pressed\":#{p}}\n")
  when messages.InputEvent::MouseMove(x, y, abs)
    if abs
      px = if x < 0_i32 then 0_i32 else x end
      py = if y < 0_i32 then 0_i32 else y end
      ax = hyperion_abs_coord(px.to_u64, w_u64)
      ay = hyperion_abs_coord(py.to_u64, h_u64)
      Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_move\",\"x\":#{px},\"y\":#{py},\"absolute\":true,\"abs_x\":#{ax},\"abs_y\":#{ay}}\n")
    else
      return None if x == 0_i32 && y == 0_i32
      Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_move\",\"x\":#{x},\"y\":#{y},\"absolute\":false,\"abs_x\":0,\"abs_y\":0}\n")
    end
  when messages.InputEvent::MouseButton(btn, pressed)
    return None if btn > 5_u8
    p = if pressed then "true" else "false" end
    Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_button\",\"button\":#{btn},\"pressed\":#{p}}\n")
  when messages.InputEvent::MouseWheel(dx, dy)
    return None if dx == 0_i16 && dy == 0_i16
    Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_wheel\",\"dx\":#{dx},\"dy\":#{dy}}\n")
  when messages.InputEvent::Stylus(x, y, pressure, _tx, _ty, _btns, in_range)
    if in_range || pressure > 0.0
      px = if x < 0_i32 then 0_i32 else x end
      py = if y < 0_i32 then 0_i32 else y end
      ax = hyperion_abs_coord(px.to_u64, w_u64)
      ay = hyperion_abs_coord(py.to_u64, h_u64)
      Some("{\"id\":\"in-#{req_id}\",\"op\":\"vm.inject_input\",\"kind\":\"mouse_move\",\"x\":#{px},\"y\":#{py},\"absolute\":true,\"abs_x\":#{ax},\"abs_y\":#{ay}}\n")
    else
      None
    end
  when messages.InputEvent::Resize(rw, rh)
    cw = if rw < 640_u16 then 640_u16 elsif rw > 3840_u16 then 3840_u16 else rw - (rw % 2_u16) end
    ch = if rh < 480_u16 then 480_u16 elsif rh > 2160_u16 then 2160_u16 else rh - (rh % 2_u16) end
    Some("{\"id\":\"rs-#{req_id}\",\"op\":\"vm.set_display_size\",\"width\":#{cw},\"height\":#{ch}}\n")
  when _
    None
  end
end

def ctl_unix_connect_fd(ctl_sock_path: StrView) -> Result[Int32, String]
  p = ctl_sock_path.trim
  return Err("empty hyperion ctl socket path") if p.byte_len == 0 || p.byte_len >= 108
  fd = trusted(reason: "create AF_UNIX SOCK_STREAM|SOCK_CLOEXEC socket for HyperionCtl") do
    libc.c_socket(POSIX_AF_UNIX, POSIX_SOCK_STREAM | POSIX_SOCK_CLOEXEC, 0_i32)
  end
  return Err("hyperion ctl socket() failed") if fd < 0_i32

  mut sa = Array[UInt8].with_capacity(110_u64)
  sa.resize!(110_u64)
  sa[0] = 1_u8
  sa[1] = 0_u8
  for i in 0...p.byte_len
    sa[2 + i] = p[i]
  end
  sa[2 + p.byte_len] = 0_u8
  addrlen = (2 + p.byte_len + 1).to_u32
  rc = trusted(reason: "connect AF_UNIX HyperionCtl socket with validated sockaddr_un length <= 110") do
    libc.c_connect(fd, sa.as_ptr, addrlen)
  end
  if rc < 0_i32
    trusted(reason: "close fd after HyperionCtl connect failure") do _ = libc.c_close(fd) end
    return Err("hyperion ctl connect failed for #{p}")
  end
  Ok(fd)
end

def ctl_send_all_fd(fd: Int32, data: Bytes) -> Bool
  return false if fd < 0_i32
  mut off: UInt64 = 0_u64
  while off < data.size
    rem = data.size - off
    n = trusted(reason: "send validated slice to HyperionCtl AF_UNIX fd with MSG_NOSIGNAL") do
      libc.c_send(fd, ffi.ptr_add(data.as_ptr, off), rem, POSIX_MSG_NOSIGNAL)
    end
    return false if n <= 0
    off += n.to_u64
  end
  true
end

def extract_ctl_shm_path(line: StrView) -> Option[String]
  match json.path_raw(line, "result")
  when Some(res_raw)
    match json.get_str(res_raw, "shm_path")
    when Some(p) then return Some(p)
    when None
      match json.get_str(res_raw, "path")
      when Some(p2) then return Some(p2)
      when None     then ()
      end
    end
  when None
    ()
  end
  match json.get_str(line, "shm_path")
  when Some(p) then Some(p)
  when None    then json.get_str(line, "path")
  end
end

pub struct HyperionCtlClient
  fd: Int32
  sock_path: String
  req_seq: UInt64
end

impl Drop for HyperionCtlClient
  def drop!
    self.close!
  end
end

impl HyperionCtlClient
  pub def empty -> HyperionCtlClient
    HyperionCtlClient.new(fd: -1_i32, sock_path: "", req_seq: 1_u64)
  end

  pub def active? -> Bool = @fd >= 0_i32
  pub def fd -> Int32 = @fd

  pub def connect_in_place!(ctl_sock_path: StrView) -> Result[Unit, String]
    self.close!
    @sock_path = ctl_sock_path.trim.to_string
    new_fd = try ctl_unix_connect_fd(@sock_path)
    @fd = new_fd
    Ok(Unit)
  end

  pub def connect(ctl_sock_path: StrView) -> Result[HyperionCtlClient, String]
    new_fd = try ctl_unix_connect_fd(ctl_sock_path)
    Ok(HyperionCtlClient.new(fd: new_fd, sock_path: ctl_sock_path.trim.to_string, req_seq: 1_u64))
  end

  def read_ndjson_line_timeout!(timeout_ms: Int32) -> Result[String, String]
    return Err("hyperion ctl closed") if @fd < 0_i32
    mut out = String.with_capacity(256)
    mut ch = Array[UInt8].with_capacity(1_u64)
    ch.resize!(1_u64)
    while out.byte_len < 65_536
      revents = match sys.poll_fd(@fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, timeout_ms)
      when Ok(r)  then r
      when Err(e) then return Err("hyperion ctl poll failed: #{e.message}")
      end
      return Err("hyperion ctl read timeout") if revents == 0_i32
      return Err("hyperion ctl poll error") if (revents & sys.POLLERR) != 0_i32
      if (revents & sys.POLLIN) == 0_i32
        return Err("hyperion ctl peer closed")
      end
      got = trusted(reason: "read 1 byte from ready HyperionCtl AF_UNIX fd") do
        libc.c_recv(@fd, ch.as_mut_ptr, 1_u64, POSIX_MSG_DONTWAIT)
      end
      return Err("hyperion ctl EOF") if got <= 0
      b = ch[0]
      break if b == 10_u8
      out.push_byte!(b) if b != 13_u8
    end
    Ok(out)
  end

  # Non-blocking drain of queued Hyperion `HELLO`, `frame_ready`, and `vm.inject_input` replies.
  # Returns `true` if `"frame_ready"` appeared in any drained chunk so TX wakes in < 50 us.
  pub def drain_incoming_frame_ready! -> Bool
    return false if @fd < 0_i32
    mut saw_frame_ready = false
    mut scratch = Array[UInt8].with_capacity(4096_u64)
    scratch.resize!(4096_u64)
    for _step in 0...32
      revents = match sys.poll_fd(@fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, 0_i32)
      when Ok(r)  then r
      when Err(_) then break
      end
      if (revents & sys.POLLERR) != 0_i32
        self.close!
        break
      end
      if (revents & sys.POLLIN) != 0_i32
        n = trusted(reason: "non-blocking drain of HyperionCtl replies/events into 4096B scratch") do
          libc.c_recv(@fd, scratch.as_mut_ptr, 4096_u64, POSIX_MSG_DONTWAIT)
        end
        if n > 0
          if !saw_frame_ready && n >= 11
            lim = n - 10
            for i in 0...lim
              # Match ASCII "frame_ready" (11 bytes) without heap allocation
              if scratch[i] == 102_u8 && scratch[i + 1] == 114_u8 && scratch[i + 2] == 97_u8 &&
                 scratch[i + 3] == 109_u8 && scratch[i + 4] == 101_u8 && scratch[i + 5] == 95_u8 &&
                 scratch[i + 6] == 114_u8 && scratch[i + 7] == 101_u8 && scratch[i + 8] == 97_u8 &&
                 scratch[i + 9] == 100_u8 && scratch[i + 10] == 121_u8
                saw_frame_ready = true
                break
              end
            end
          end
        elsif n == 0
          self.close!
          break
        else
          break
        end
      elsif (revents & sys.POLLHUP) != 0_i32
        self.close!
        break
      else
        break
      end
    end
    saw_frame_ready
  end

  # Non-blocking drain of queued Hyperion `HELLO`, `frame_ready`, and `vm.inject_input` replies
  # so Hyperion's AF_UNIX send buffer never fills up and closes our control connection.
  pub def drain_incoming! -> UInt64
    return 0_u64 if @fd < 0_i32
    mut drained: UInt64 = 0_u64
    mut scratch = Array[UInt8].with_capacity(4096_u64)
    scratch.resize!(4096_u64)
    for _step in 0...32
      revents = match sys.poll_fd(@fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, 0_i32)
      when Ok(r)  then r
      when Err(_) then break
      end
      if (revents & sys.POLLERR) != 0_i32
        self.close!
        break
      end
      if (revents & sys.POLLIN) != 0_i32
        n = trusted(reason: "non-blocking drain of HyperionCtl replies/events into 4096B scratch") do
          libc.c_recv(@fd, scratch.as_mut_ptr, 4096_u64, POSIX_MSG_DONTWAIT)
        end
        if n > 0
          drained += n.to_u64
        elsif n == 0
          self.close!
          break
        else
          break
        end
      elsif (revents & sys.POLLHUP) != 0_i32
        self.close!
        break
      else
        break
      end
    end
    drained
  end

  def query_shm_path_for_op!(prefix: StrView, op: StrView) -> Result[String, String]
    return Err("hyperion ctl not connected") if @fd < 0_i32
    _ = self.drain_incoming!
    id = @req_seq
    @req_seq += 1_u64
    req_id = "#{prefix}-#{id}"
    req = "{\"id\":\"#{req_id}\",\"op\":\"#{op}\"}\n"
    if !ctl_send_all_fd(@fd, req.as_bytes)
      self.close!
      return Err("hyperion ctl write failed for #{op}")
    end
    # Skip asynchronous `HELLO` / `frame_ready` events until we see our matching request `id`
    # (or a direct flat response without an `event` field from simple mock servers).
    for _attempt in 0...32
      line = try self.read_ndjson_line_timeout!(1500_i32)
      next if line.trim.byte_len == 0
      if json.get_str(line, "event").some? && json.get_str(line, "id").none?
        next
      end
      match json.get_str(line, "id")
      when Some(got_id)
        next if got_id != req_id && !extract_ctl_shm_path(line).some?
      when None
        ()
      end
      match extract_ctl_shm_path(line)
      when Some(p) then return Ok(p)
      when None    then return Err("#{op} response missing shm_path")
      end
    end
    Err("#{op} timed out waiting for matching response")
  end

  pub def query_framebuffer_shm_path! -> Result[String, String]
    self.query_shm_path_for_op!("fb", "vm.framebuffer_info")
  end

  pub def query_audio_shm_path! -> Result[String, String]
    self.query_shm_path_for_op!("au", "vm.audio_info")
  end

  pub def forward_input!(ev: messages.InputEvent, fb_w: UInt16, fb_h: UInt16) -> Bool
    id = @req_seq
    @req_seq += 1_u64
    line = match build_hyperion_input_ndjson(id, ev, fb_w, fb_h)
    when Some(l) then l
    when None    then return false
    end

    _ = self.drain_incoming!
    if @fd < 0_i32 && @sock_path.byte_len > 0
      match ctl_unix_connect_fd(@sock_path)
      when Ok(nfd) then @fd = nfd
      when Err(_)  then return false
      end
      _ = self.drain_incoming!
    end
    return false if @fd < 0_i32

    if ctl_send_all_fd(@fd, line.as_bytes)
      _ = self.drain_incoming!
      return true
    end

    # Single auto-reconnect & retry on stale/reset HyperionCtl socket
    if @sock_path.byte_len > 0
      self.close!
      match ctl_unix_connect_fd(@sock_path)
      when Ok(nfd)
        @fd = nfd
        _ = self.drain_incoming!
        if ctl_send_all_fd(@fd, line.as_bytes)
          _ = self.drain_incoming!
          return true
        end
        self.close!
      when Err(_)
        ()
      end
    end
    false
  end

  pub def close!
    if @fd >= 0_i32
      f = @fd
      @fd = -1_i32
      trusted(reason: "close HyperionCtl AF_UNIX fd exactly once") do
        _ = libc.c_close(f)
      end
    end
  end
end

# ============================================================================
# Real Standards-Compliant PNG Thumbnail Encoder (Pure Demantoid, Zero Disk)
# ============================================================================

def push_be_u32!(mut out: Array[UInt8], v: UInt32)
  out.push!(((v >> 24_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 16_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 8_u32) & 0xFF_u32).to_u8)
  out.push!((v & 0xFF_u32).to_u8)
end

def push_png_chunk!(mut out: Array[UInt8], tag0: UInt8, tag1: UInt8, tag2: UInt8, tag3: UInt8, data: Bytes)
  push_be_u32!(mut out, data.size.to_u32)
  mut crc_buf = Array[UInt8].with_capacity(4_u64 + data.size)
  crc_buf.push!(tag0); crc_buf.push!(tag1); crc_buf.push!(tag2); crc_buf.push!(tag3)
  for i in 0...data.size.to_i64
    crc_buf.push!(data.byte_at(i.to_u64))
  end
  crc = checksum.crc32_ieee(crc_buf.as_bytes)
  for j in 0...crc_buf.size.to_i64
    out.push!(crc_buf[j])
  end
  push_be_u32!(mut out, crc)
end

# Encodes BGRA/RGBA source pixels into a downscaled `image/png` thumbnail (`160..=1280`),
# optionally applying a horizontal privacy box blur across the frame (`full_blur = true`).
pub def render_thumbnail_png(
  src_pixels: Bytes,
  src_w: UInt16,
  src_h: UInt16,
  is_rgba: Bool,
  req_w: UInt16,
  req_h: UInt16,
  full_blur: Bool
) -> Result[Array[UInt8], String]
  return Err("invalid source dimensions") if src_w == 0_u16 || src_h == 0_u16 || src_w > 7680_u16 || src_h > 4320_u16
  expected_src = src_w.to_u64 * src_h.to_u64 * 4_u64
  return Err("source buffer too small") if src_pixels.size < expected_src

  dw = thumb_dim_clamp(req_w, THUMB_DEFAULT_W)
  dh = thumb_dim_clamp(req_h, THUMB_DEFAULT_H)
  dw_u64 = dw.to_u64
  dh_u64 = dh.to_u64
  sw_u64 = src_w.to_u64
  sh_u64 = src_h.to_u64

  # Step 1: Downscale to tightly packed RGB24 (`dw * dh * 3`)
  rgb_len = dw_u64 * dh_u64 * 3_u64
  mut rgb = Array[UInt8].with_capacity(rgb_len)
  rgb.resize!(rgb_len)
  for y_i in 0...dh.to_i64
    y = y_i.to_u64
    sy = thumb_src_coord(y, dh_u64, sh_u64)
    for x_i in 0...dw.to_i64
      x = x_i.to_u64
      sx = thumb_src_coord(x, dw_u64, sw_u64)
      soff = (sy * sw_u64 + sx) * 4_u64
      doff = ((y * dw_u64 + x) * 3_u64).to_i64
      b0 = src_pixels.byte_at(soff)
      b1 = src_pixels.byte_at(soff + 1_u64)
      b2 = src_pixels.byte_at(soff + 2_u64)
      if is_rgba
        rgb[doff] = b0
        rgb[doff + 1] = b1
        rgb[doff + 2] = b2
      else
        rgb[doff] = b2
        rgb[doff + 1] = b1
        rgb[doff + 2] = b0
      end
    end
  end

  # Step 2: Optional 3-pixel horizontal privacy box blur
  if full_blur && dw >= 4_u16 && dh >= 4_u16
    for by_i in 0...dh.to_i64
      by = by_i.to_u64
      for bx_i in 1...(dw.to_i64 - 1)
        bx = bx_i.to_u64
        p0 = ((by * dw_u64 + (bx - 1_u64)) * 3_u64).to_i64
        p1 = ((by * dw_u64 + bx) * 3_u64).to_i64
        p2 = ((by * dw_u64 + (bx + 1_u64)) * 3_u64).to_i64
        rgb[p1] = ((rgb[p0].to_u32 + rgb[p1].to_u32 + rgb[p2].to_u32) / 3_u32).to_u8
        rgb[p1 + 1] = ((rgb[p0 + 1].to_u32 + rgb[p1 + 1].to_u32 + rgb[p2 + 1].to_u32) / 3_u32).to_u8
        rgb[p1 + 2] = ((rgb[p0 + 2].to_u32 + rgb[p1 + 2].to_u32 + rgb[p2 + 2].to_u32) / 3_u32).to_u8
      end
    end
  end

  # Step 3: Build raw PNG scanlines (filter byte 0 + RGB24 per row) & compute Adler-32
  row_stride = 1_u64 + dw_u64 * 3_u64
  raw_len = row_stride * dh_u64
  mut raw = Array[UInt8].with_capacity(raw_len)
  mut s1: UInt32 = 1_u32
  mut s2: UInt32 = 0_u32
  row_rgb_bytes = (dw_u64 * 3_u64).to_i64
  for ry_i in 0...dh.to_i64
    ry = ry_i.to_u64
    raw.push!(0_u8) # PNG filter type 0 (None)
    s2 = (s2 + s1) % 65_521_u32
    row_base = (ry * dw_u64 * 3_u64).to_i64
    for rx in 0...row_rgb_bytes
      v = rgb[row_base + rx]
      raw.push!(v)
      s1 = (s1 + v.to_u32) % 65_521_u32
      s2 = (s2 + s1) % 65_521_u32
    end
  end
  adler = (s2 << 16_u32) | s1

  # Step 4: Wrap scanlines in RFC 1950 zlib stream with RFC 1951 stored DEFLATE blocks (<= 65535B each)
  mut zstream = Array[UInt8].with_capacity(raw_len + 64_u64)
  zstream.push!(0x78_u8) # CMF: deflate, 32K window
  zstream.push!(0x01_u8) # FLG: no preset dict, FCHECK valid (0x7801 % 31 == 0)
  mut off: Size = 0_u64
  while off < raw.size
    rem = raw.size - off
    blk = if rem > 65_535_u64 then 65_535_u64 else rem end
    bfinal: UInt8 = if off + blk >= raw.size then 1_u8 else 0_u8 end
    zstream.push!(bfinal)
    blen = blk.to_u16
    nlen = blen ^ 0xFFFF_u16
    zstream.push!((blen & 0xFF_u16).to_u8)
    zstream.push!(((blen >> 8_u16) & 0xFF_u16).to_u8)
    zstream.push!((nlen & 0xFF_u16).to_u8)
    zstream.push!(((nlen >> 8_u16) & 0xFF_u16).to_u8)
    for bi in 0...blk.to_i64
      zstream.push!(raw[off.to_i64 + bi])
    end
    off += blk
  end
  push_be_u32!(mut zstream, adler)

  # Step 5: Emit PNG signature + IHDR + IDAT + IEND
  mut png = Array[UInt8].with_capacity(zstream.size + 128_u64)
  png.push!(137_u8); png.push!(80_u8); png.push!(78_u8); png.push!(71_u8)
  png.push!(13_u8); png.push!(10_u8); png.push!(26_u8); png.push!(10_u8)

  mut ihdr = Array[UInt8].with_capacity(13_u64)
  push_be_u32!(mut ihdr, dw.to_u32)
  push_be_u32!(mut ihdr, dh.to_u32)
  ihdr.push!(8_u8) # bit depth = 8
  ihdr.push!(2_u8) # color type = 2 (Truecolor RGB)
  ihdr.push!(0_u8) # compression = 0
  ihdr.push!(0_u8) # filter = 0
  ihdr.push!(0_u8) # interlace = 0
  push_png_chunk!(mut png, 73_u8, 72_u8, 68_u8, 82_u8, ihdr.as_bytes) # IHDR
  push_png_chunk!(mut png, 73_u8, 68_u8, 65_u8, 84_u8, zstream.as_bytes) # IDAT
  empty_iend = Array[UInt8].new
  push_png_chunk!(mut png, 73_u8, 69_u8, 78_u8, 68_u8, empty_iend.as_bytes) # IEND
  Ok(png)
end
