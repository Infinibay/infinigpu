# InfiniGPU Host — Live Hyperion HFB0 Framebuffer & HAU0 Audio SPSC SHM Bridges
# Owns:    `MappedHfb0` (zero-copy `MAP_SHARED` frame view + cursor reader) and `MappedHau0` (dual SPSC PCM ring).
# Flow:    Hyperion VM SHM (`/dev/shm/hyperion/<vm>.{fb,audio}`) -> hyperion_bridge -> stream_server/control_http
# Failure: Validates path, header magic/version, and slot/ring bounds before mmap/access; RAII `Drop` munmaps/closes.
# Debug:   INFINIGPU_DEBUG=video; frame_seq/cursor_seq read via `Atomic.load_*_acquire` (zero lock).

module InfiniGpuHostHyperionBridge

import std.os.ffi as ffi
import hw_ffi as hw

extern_spec("libc")
  def c_open(path: ffi.CStr, flags: Int32, mode: UInt32) -> Int32 as "open"
  def c_close(fd: Int32) -> Int32 as "close"
  def c_lseek(fd: Int32, offset: Int64, whence: Int32) -> Int64 as "lseek"
  def c_mmap(addr: RawPtr, len: Size, prot: Int32, flags: Int32, fd: Int32, offset: Int64) -> RawPtr as "mmap"
  def c_munmap(addr: RawPtr, len: Size) -> Int32 as "munmap"
end

const POSIX_O_RDONLY: Int32 = 0_i32
const POSIX_O_RDWR: Int32 = 2_i32
const POSIX_O_NOFOLLOW: Int32 = 131_072_i32
const POSIX_O_CLOEXEC: Int32 = 524_288_i32
const POSIX_PROT_READ: Int32 = 1_i32
const POSIX_PROT_RW: Int32 = 3_i32
const POSIX_MAP_SHARED: Int32 = 1_i32
const POSIX_SEEK_END: Int32 = 2_i32

# Named HFB0 header byte offsets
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

# Named HAU0 header byte offsets
pub const HAU0_OFF_VER: UInt64 = 0x04_u64
pub const HAU0_OFF_FLAGS: UInt64 = 0x08_u64
pub const HAU0_OFF_PB_SAMPLE_RATE: UInt64 = 0x10_u64
pub const HAU0_OFF_PB_CHANNELS: UInt64 = 0x14_u64
pub const HAU0_OFF_PB_RING_OFFSET: UInt64 = 0x20_u64
pub const HAU0_OFF_PB_RING_SIZE: UInt64 = 0x28_u64
pub const HAU0_OFF_PB_FORMAT_GEN: UInt64 = 0x30_u64
pub const HAU0_OFF_PB_MUTED: UInt64 = 0x34_u64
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

# ============================================================================
# Formally Verified HFB0 & HAU0 Ring Bounds Contracts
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

pub verified total def hau0_effective_read_pos(
  write_pos: UInt64,
  read_pos: UInt64,
  ring_size: UInt64
) -> res: UInt64
  requires ring_size >= 4096_u64 && ring_size <= 16_777_216_u64
  ensures  res <= write_pos
  ensures  write_pos - res <= ring_size

  if read_pos > write_pos
    write_pos
  elsif write_pos - read_pos > ring_size
    keep = if ring_size >= 7680_u64 then 7680_u64 else 4096_u64 end
    write_pos - keep
  else
    read_pos
  end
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

  ring_size - hau0_ring_available(write_pos, read_pos, ring_size)
end

pub verified total def hau0_chunk_clamp(avail: UInt64, max_chunk: UInt64) -> res: UInt64
  requires max_chunk >= 4_u64 && max_chunk <= 65_536_u64
  ensures  res <= avail && res <= max_chunk && (res % 4_u64) == 0_u64

  capped = if avail > max_chunk then max_chunk else avail end
  capped - (capped % 4_u64)
end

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

# ============================================================================
# Safe Local SHM Path Validator & Live `MappedHfb0` Framebuffer Reader
# ============================================================================

pub def validate_hyperion_shm_path(path: StrView) -> Result[String, String]
  for i in 0...path.byte_len
    return Err("shm path must not contain NUL byte") if path.byte_at(i) == 0_u8
  end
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
    file_len = trusted(reason: "lseek SEEK_END determines HFB0 file size") do libc.c_lseek(fd, 0, POSIX_SEEK_END) end
    if file_len < hw.HFB0_HEADER_SIZE.to_i64 || file_len.to_u64 > HFB0_MAX_FILE_BYTES
      trusted(reason: "close fd on invalid HFB0 file size") do _ = libc.c_close(fd) end
      return Err("HFB0 file size out of range")
    end
    len_u64 = file_len.to_u64
    base = trusted(reason: "mmap HFB0 SHM read-only MAP_SHARED") do
      libc.c_mmap(Ffi.null, len_u64, POSIX_PROT_READ, POSIX_MAP_SHARED, fd, 0)
    end
    # POSIX mmap retains the file description independently of fd; close immediately so
    # long-lived or repeated HFB0 mappings never hold or exhaust process file descriptors.
    trusted(reason: "close HFB0 fd immediately after mmap") do _ = libc.c_close(fd) end
    if ffi.null?(base) || ffi.ptr_to_u64(base) == 0xFFFF_FFFF_FFFF_FFFF_u64
      return Err("mmap failed for HFB0")
    end
    magic = trusted(reason: "read HFB0 magic from validated >= 4096B mapping") do ffi.read_u32(base, HFB0_OFF_MAGIC) end
    ver = trusted(reason: "read HFB0 version from validated >= 4096B mapping") do ffi.read_u32(base, HFB0_OFF_VERSION) end
    flags = Atomic.load_i32_acquire(ffi.ptr_to_u64(base) + HFB0_OFF_FLAGS).to_u32
    if !hw.valid_hfb0_magic?(magic) || ver != hw.HFB0_VERSION || (flags & hw.HFB0_FLAG_SHUTDOWN) != 0_u32
      trusted(reason: "munmap on invalid or shutdown HFB0 header") do
        _ = libc.c_munmap(base, len_u64)
      end
      return Err("invalid or shutdown HFB0 header")
    end
    Ok(MappedHfb0.new(base: base, map_len: len_u64, fd: -1_i32, last_seq: 0_u64, last_cursor_seq: 0_u32))
  end

  pub def shutdown? -> Bool
    return true if ffi.null?(@base)
    flags = Atomic.load_i32_acquire(ffi.ptr_to_u64(@base) + HFB0_OFF_FLAGS).to_u32
    (flags & hw.HFB0_FLAG_SHUTDOWN) != 0_u32
  end

  pub def current_seq -> UInt64
    return 0_u64 if ffi.null?(@base)
    Atomic.load_u64_acquire(ffi.ptr_to_u64(@base) + HFB0_OFF_FRAME_SEQ)
  end

  pub def has_new_frame? -> Bool
    return false if ffi.null?(@base)
    seq = self.current_seq
    seq > 0_u64 && seq != @last_seq
  end

  def read_active_slot_meta -> Result[(UInt16, UInt16, UInt32, UInt32, UInt64), String]
    w = trusted(reason: "read HFB0 width") do ffi.read_u32(@base, HFB0_OFF_WIDTH) end
    h = trusted(reason: "read HFB0 height") do ffi.read_u32(@base, HFB0_OFF_HEIGHT) end
    return Err("invalid HFB0 dimensions") if w == 0_u32 || h == 0_u32 || w > 7680_u32 || h > 4320_u32
    stride = trusted(reason: "read HFB0 stride") do ffi.read_u32(@base, HFB0_OFF_STRIDE) end
    return Err("invalid HFB0 stride") if stride.to_u64 < w.to_u64 * 4_u64 || stride.to_u64 > 65_536_u64
    fmt = trusted(reason: "read HFB0 pixel_format") do ffi.read_u32(@base, HFB0_OFF_PIXEL_FORMAT) end
    active_idx = Atomic.load_i32_acquire(ffi.ptr_to_u64(@base) + HFB0_OFF_ACTIVE_INDEX).to_u32
    slot_off = if (active_idx & 1_u32) == 1_u32
      trusted(reason: "read HFB0 buf1_offset") do ffi.read_u64(@base, HFB0_OFF_BUF1_OFFSET) end
    else
      trusted(reason: "read HFB0 buf0_offset") do ffi.read_u64(@base, HFB0_OFF_BUF0_OFFSET) end
    end
    h_u16 = h.to_u16
    return Err("HFB0 active slot exceeds mapped SHM length") if !hfb0_slot_bounds_ok?(slot_off, stride.to_u64, h_u16, @map_len)
    Ok((w.to_u16, h_u16, stride, fmt, slot_off))
  end

  pub def peek_frame_view!(force: Bool) -> Result[Option[Hfb0FrameView], String]
    return Err("HFB0 closed") if ffi.null?(@base)
    return Err("HFB0 shutdown") if self.shutdown?
    seq = self.current_seq
    return Ok(None) if seq == 0_u64 || (!force && seq == @last_seq)
    (w, h, stride, fmt, slot_off) = try self.read_active_slot_meta
    src_ptr = trusted(reason: "slot_off + stride*height verified within @map_len by hfb0_slot_bounds_ok?") do
      ffi.ptr_add(@base, slot_off)
    end
    @last_seq = seq
    Ok(Some(Hfb0FrameView.new(
      frame_seq: seq, width: w, height: h, stride: stride,
      is_rgba: fmt == hw.HFB0_FMT_RGBA, src_ptr: src_ptr,
      byte_len: stride.to_u64 * h.to_u64
    )))
  end

  pub def poll_frame!(force: Bool, flip_y: Bool) -> Result[Option[Hfb0Frame], String]
    return Err("HFB0 closed") if ffi.null?(@base)
    return Err("HFB0 shutdown") if self.shutdown?
    seq = self.current_seq
    return Ok(None) if seq == 0_u64 || (!force && seq == @last_seq)
    (w, h, stride, fmt, slot_off) = try self.read_active_slot_meta
    row_bytes = w.to_u64 * 4_u64
    h_u64 = h.to_u64
    total = row_bytes * h_u64
    mut pixels = Array[UInt8].with_capacity(total)
    pixels.resize!(total)
    for y in 0_u64...h_u64
      srow = hw.dmabuf_src_row(y, h_u64, flip_y)
      trusted(reason: "row copy bounded by verified slot_off + srow*stride <= @map_len") do
        ffi.memmove!(
          ffi.ptr_add(pixels.as_mut_ptr, y * row_bytes),
          ffi.ptr_add(@base, slot_off + srow * stride.to_u64),
          row_bytes
        )
      end
    end
    @last_seq = seq
    Ok(Some(Hfb0Frame.new(
      frame_seq: seq, width: w, height: h, is_rgba: fmt == hw.HFB0_FMT_RGBA, bgra_or_rgba: pixels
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
        cursor_seq: cseq, visible: false, width: 0_u16, height: 0_u16,
        hotspot_x: 0_u16, hotspot_y: 0_u16, rgba: Array[UInt8].new
      ))
    end
    nbytes = cw.to_u64 * ch.to_u64 * 4_u64
    return None if coff < 4096_u64 || coff > @map_len || nbytes > @map_len - coff
    mut rgba = Array[UInt8].with_capacity(nbytes)
    rgba.resize!(nbytes)
    trusted(reason: "cursor RGBA copy verified within @map_len") do
      ffi.memmove!(rgba.as_mut_ptr, ffi.ptr_add(@base, coff), nbytes)
    end
    Some(Hfb0CursorSnapshot.new(
      cursor_seq: cseq, visible: true, width: cw.to_u16, height: ch.to_u16,
      hotspot_x: if hx < cw then hx.to_u16 else (cw - 1_u32).to_u16 end,
      hotspot_y: if hy < ch then hy.to_u16 else (ch - 1_u32).to_u16 end,
      rgba: rgba
    ))
  end

  pub def close!
    if !ffi.null?(@base)
      b = @base; l = @map_len
      @base = Ffi.null; @map_len = 0_u64
      trusted(reason: "munmap HFB0 once") do _ = libc.c_munmap(b, l) end
    end
    if @fd >= 0_i32
      f = @fd; @fd = -1_i32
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
  pb_format_gen: UInt32
  pb_read_pos: UInt64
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
      base: Ffi.null, map_len: 0_u64, fd: -1_i32, pb_ring_offset: 0_u64,
      pb_ring_size: 0_u64, pb_sample_rate: 48_000_u32, pb_channels: 2_u8,
      pb_format_gen: 0_u32, pb_read_pos: 0_u64, cap_ring_offset: 0_u64, cap_ring_size: 0_u64
    )
  end

  pub def active? -> Bool = !ffi.null?(@base)

  pub def open_rw(path: StrView) -> Result[MappedHau0, String]
    safe_path = try validate_hyperion_shm_path(path)
    fd = trusted(reason: "open HAU0 SHM read-write with O_NOFOLLOW|O_CLOEXEC") do
      libc.c_open(safe_path.as_cstr, POSIX_O_RDWR | POSIX_O_NOFOLLOW | POSIX_O_CLOEXEC, 0_u32)
    end
    return Err("failed to open HAU0 file #{safe_path}") if fd < 0_i32
    file_len = trusted(reason: "lseek SEEK_END for HAU0 size") do libc.c_lseek(fd, 0, POSIX_SEEK_END) end
    if file_len < hw.HAU0_HEADER_SIZE.to_i64 || file_len.to_u64 > HAU0_MAX_FILE_BYTES
      trusted(reason: "close HAU0 fd on invalid size") do _ = libc.c_close(fd) end
      return Err("HAU0 file size out of range")
    end
    len_u64 = file_len.to_u64
    base = trusted(reason: "mmap HAU0 read-write MAP_SHARED") do
      libc.c_mmap(Ffi.null, len_u64, POSIX_PROT_RW, POSIX_MAP_SHARED, fd, 0)
    end
    trusted(reason: "close HAU0 fd immediately after mmap") do _ = libc.c_close(fd) end
    if ffi.null?(base) || ffi.ptr_to_u64(base) == 0xFFFF_FFFF_FFFF_FFFF_u64
      return Err("mmap failed for HAU0")
    end
    magic = trusted(reason: "read HAU0 magic") do ffi.read_u32(base, 0_u64) end
    ver = trusted(reason: "read HAU0 version") do ffi.read_u32(base, HAU0_OFF_VER) end
    pb_off = trusted(reason: "read HAU0 pb_ring_offset") do ffi.read_u64(base, HAU0_OFF_PB_RING_OFFSET) end
    pb_sz = trusted(reason: "read HAU0 pb_ring_size") do ffi.read_u64(base, HAU0_OFF_PB_RING_SIZE) end
    pb_sr = trusted(reason: "read HAU0 pb_sample_rate") do ffi.read_u32(base, HAU0_OFF_PB_SAMPLE_RATE) end
    pb_ch = trusted(reason: "read HAU0 pb_channels") do ffi.read_u32(base, HAU0_OFF_PB_CHANNELS) end
    cap_off = trusted(reason: "read HAU0 cap_ring_offset") do ffi.read_u64(base, HAU0_OFF_CAP_RING_OFFSET) end
    cap_sz = trusted(reason: "read HAU0 cap_ring_size") do ffi.read_u64(base, HAU0_OFF_CAP_RING_SIZE) end
    if !hw.valid_hau0_magic?(magic) || ver != hw.HAU0_VERSION || pb_sz < 4096_u64 || pb_sz > 16_777_216_u64 || pb_off < 4096_u64 || pb_off > len_u64 || pb_sz > len_u64 - pb_off
      trusted(reason: "cleanup invalid HAU0 mapping") do
        _ = libc.c_munmap(base, len_u64)
      end
      return Err("invalid HAU0 header or ring bounds")
    end
    eff_sr = if pb_sr >= 8000_u32 && pb_sr <= 192_000_u32 then pb_sr else 48_000_u32 end
    eff_ch = if pb_ch >= 1_u32 && pb_ch <= 8_u32 then pb_ch.to_u8 else 2_u8 end
    eff_cap_off = if cap_sz >= 4096_u64 && cap_sz <= 16_777_216_u64 && cap_off >= 4096_u64 && cap_off <= len_u64 && cap_sz <= len_u64 - cap_off then cap_off else 0_u64 end
    eff_cap_sz = if eff_cap_off > 0_u64 then cap_sz else 0_u64 end
    base_u64 = ffi.ptr_to_u64(base)
    pb_fgen = Atomic.load_i32_acquire(base_u64 + HAU0_OFF_PB_FORMAT_GEN).to_u32
    cur_wpos = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_PB_WRITE_POS)
    init_rpos = cur_wpos - (cur_wpos % 4_u64)
    shm_rpos = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_PB_READ_POS)
    if init_rpos > shm_rpos || shm_rpos > cur_wpos
      Atomic.store_u64_release(base_u64 + HAU0_OFF_PB_READ_POS, init_rpos)
    end
    Ok(MappedHau0.new(
      base: base, map_len: len_u64, fd: -1_i32, pb_ring_offset: pb_off, pb_ring_size: pb_sz,
      pb_sample_rate: eff_sr, pb_channels: eff_ch, pb_format_gen: pb_fgen,
      pb_read_pos: init_rpos, cap_ring_offset: eff_cap_off, cap_ring_size: eff_cap_sz
    ))
  end

  pub def read_playback_pcm!(max_bytes: UInt64) -> Array[UInt8]
    return Array[UInt8].new if ffi.null?(@base) || @pb_ring_size < 4096_u64 || @pb_ring_size > 16_777_216_u64
    base_u64 = ffi.ptr_to_u64(@base)
    fgen = Atomic.load_i32_acquire(base_u64 + HAU0_OFF_PB_FORMAT_GEN).to_u32
    if fgen != @pb_format_gen
      sr = trusted(reason: "read refreshed HAU0 pb_sample_rate") do ffi.read_u32(@base, HAU0_OFF_PB_SAMPLE_RATE) end
      ch = trusted(reason: "read refreshed HAU0 pb_channels") do ffi.read_u32(@base, HAU0_OFF_PB_CHANNELS) end
      if sr >= 8000_u32 && sr <= 192_000_u32 then @pb_sample_rate = sr end
      if ch >= 1_u32 && ch <= 8_u32 then @pb_channels = ch.to_u8 end
      @pb_format_gen = fgen
    end
    wpos = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_PB_WRITE_POS)
    # Use this session's local playback cursor (SPMC-safe) so multiple concurrent viewer
    # sessions attached to the same VM never steal PCM slices from each other!
    eff_raw = hau0_effective_read_pos(wpos, @pb_read_pos, @pb_ring_size)
    eff_rpos = eff_raw - (eff_raw % 4_u64)
    @pb_read_pos = eff_rpos
    avail_raw = wpos - eff_rpos
    avail = if avail_raw > @pb_ring_size then @pb_ring_size else avail_raw end
    lim = if max_bytes < 4_u64 then 4_u64 elsif max_bytes > HAU0_MAX_CHUNK_BYTES then HAU0_MAX_CHUNK_BYTES else max_bytes end
    n = hau0_chunk_clamp(avail, lim)
    if n == 0_u64
      shm_rpos0 = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_PB_READ_POS)
      if eff_rpos > shm_rpos0 || shm_rpos0 > wpos
        Atomic.store_u64_release(base_u64 + HAU0_OFF_PB_READ_POS, eff_rpos)
      end
      return Array[UInt8].new
    end

    muted = Atomic.load_i32_acquire(base_u64 + HAU0_OFF_PB_MUTED).to_u32
    if muted != 0_u32
      next_m = eff_rpos + n
      @pb_read_pos = next_m
      shm_rm = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_PB_READ_POS)
      if next_m > shm_rm || shm_rm > wpos
        Atomic.store_u64_release(base_u64 + HAU0_OFF_PB_READ_POS, next_m)
      end
      return Array[UInt8].new
    end

    mut pcm = Array[UInt8].with_capacity(n)
    pcm.resize!(n)
    start_off = eff_rpos % @pb_ring_size
    first = if start_off + n <= @pb_ring_size then n else @pb_ring_size - start_off end
    second = n - first
    trusted(reason: "bounded wrap-safe read from validated HAU0 playback ring") do
      ffi.memmove!(pcm.as_mut_ptr, ffi.ptr_add(@base, @pb_ring_offset + start_off), first)
      if second > 0_u64
        ffi.memmove!(ffi.ptr_add(pcm.as_mut_ptr, first), ffi.ptr_add(@base, @pb_ring_offset), second)
      end
    end
    next_rpos = eff_rpos + n
    @pb_read_pos = next_rpos
    shm_rpos = Atomic.load_u64_acquire(base_u64 + HAU0_OFF_PB_READ_POS)
    if next_rpos > shm_rpos || shm_rpos > wpos
      Atomic.store_u64_release(base_u64 + HAU0_OFF_PB_READ_POS, next_rpos)
    end
    pcm
  end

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
      b = @base; l = @map_len
      @base = Ffi.null; @map_len = 0_u64
      trusted(reason: "munmap HAU0 once") do _ = libc.c_munmap(b, l) end
    end
    if @fd >= 0_i32
      f = @fd; @fd = -1_i32
      trusted(reason: "close HAU0 fd once") do _ = libc.c_close(f) end
    end
  end
end
