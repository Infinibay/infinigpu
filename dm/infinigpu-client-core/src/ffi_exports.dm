# InfiniGPU Client Core — Zero-Runtime Freestanding C-ABI Exports (100% no_alloc)
# Owns:    29 `#[export("igpu_client_*")]` freestanding C-ABI entrypoints for Rust infinigpu-client
# Flow:    Rust GPUI viewer -> C-ABI extern "C" -> verified no_alloc kernels (video/ABR/input/media)
# Failure: Total/infallible; invalid pointers/dims/bounds return 0 or clamped safe defaults (zero unwind)
# Debug:   Inspect symbols with `nm -u igpu_client_core.o` (0 dm_rt_* undefs) and `nm -g` (29 T exports)
#
# Exports 29 `#[export("igpu_client_*")]` + `#[extern_c(no_unwind)]` C-ABI entrypoints with
# ZERO libc, ZERO runtime allocator, and ZERO unwinding dependencies, so Rust `infinigpu-client`
# (GPUI shell on Linux/Windows/macOS) can link this verified core directly as:
#   - Linux ELF64 PIC `.o` / `.a` / `.so` (`--freestanding --no-runtime-contracts --cpu x86-64-v3 -O3`)
#   - Windows PE32+ `x86_64-pc-windows-gnu` `.o` / `.dll` (`--no-runtime-contracts --target x86_64-pc-windows-gnu -O3`)
#
# Matching C99/C11 header: `include/infinigpu_client_core.h`.

module InfiniGpuClientFfiExports
no_alloc

import video_decoder as vdec
import telemetry_abr as tabr
import input_state as inp
import media_devices as mdev

pub const IGPU_CLIENT_CORE_ABI_VERSION: UInt32 = 0x0001_0000_u32

# Named ASCII bytes & bounds for freestanding C-ABI path validation
const MAX_REL_PATH_LEN: UInt64 = 1024_u64
const ASCII_SPACE: UInt8 = 32_u8
const ASCII_DOT: UInt8 = 46_u8       # '.'
const ASCII_SLASH: UInt8 = 47_u8     # '/'
const ASCII_COLON: UInt8 = 58_u8     # ':'
const ASCII_BACKSLASH: UInt8 = 92_u8 # '\'
const ASCII_DEL: UInt8 = 127_u8

# ============================================================================
# 1. ABI Version & Video / Decoder Policy C-ABI Exports
# ============================================================================

#[export("igpu_client_abi_version")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_abi_version -> res: UInt32
  ensures res == 0x0001_0000_u32

  0x0001_0000_u32
end

#[export("igpu_client_is_valid_video_dims")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_is_valid_video_dims(width: UInt16, height: UInt16) -> res: UInt8
  ensures res <= 1_u8

  if vdec.is_valid_video_dims?(width, height) then 1_u8 else 0_u8 end
end

#[export("igpu_client_raw_bgra_bytes")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_raw_bgra_bytes(width: UInt16, height: UInt16) -> res: UInt64
  ensures res <= 132_710_400_u64

  if vdec.is_valid_video_dims?(width, height)
    vdec.raw_bgra_expected_bytes(width, height)
  else
    0_u64
  end
end

#[export("igpu_client_select_decoder_backend")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_select_decoder_backend(
  codec: UInt8,
  hwdec_mode: UInt8,
  native_hw_ok: UInt8,
  ffmpeg_hw_ok: UInt8,
  ffmpeg_sw_ok: UInt8,
  openh264_ok: UInt8
) -> res: UInt8
  ensures res <= 5_u8

  if codec > 3_u8 || hwdec_mode > 2_u8
    return 0_u8
  end
  vdec.select_decoder_backend(
    codec,
    hwdec_mode,
    native_hw_ok != 0_u8,
    ffmpeg_hw_ok != 0_u8,
    ffmpeg_sw_ok != 0_u8,
    openh264_ok != 0_u8
  )
end

#[export("igpu_client_jitter_ewma_step")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_jitter_ewma_step(prev_jitter_us: UInt64, delta_us: UInt64) -> res: UInt64
  ensures res <= 1_000_000_u64

  prev_c = if prev_jitter_us > 1_000_000_u64 then 1_000_000_u64 else prev_jitter_us end
  vdec.jitter_ewma_step(prev_c, delta_us)
end

# Packs full-range BT.709 NV12 pixel (Y, U, V) into opaque little-endian BGRA8 u32: 0xFF_RR_GG_BB.
#[export("igpu_client_nv12_full_bt709_bgra")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_nv12_full_bt709_bgra(y: UInt8, u: UInt8, v: UInt8) -> res: UInt32
  b = vdec.nv12_full_bt709_b(y, u)
  g = vdec.nv12_full_bt709_g(y, u, v)
  r = vdec.nv12_full_bt709_r(y, v)
  rgb = r * 65_536_i32 + g * 256_i32 + b
  0xFF00_0000_u32 | rgb.to_u32
end

# Scans a raw C byte buffer `[ptr, ptr + len)` for a valid H.264/HEVC Annex-B start code + NAL byte.
# Fast-paths offset 0 and scans 16 bytes/iter via SSE2 `u8x16` (`pcmpeqb` + `pmovmskb`).
#[export("igpu_client_has_valid_annex_b")]
#[extern_c(no_unwind)]
pub def igpu_client_has_valid_annex_b(ptr: RawPtr, len: UInt64) -> UInt8
  return 0_u8 if Ffi.null?(ptr) || len < 4_u64 || len > 67_108_864_u64
  b0 = Mem.volatile_read_u8(Ffi.ptr_add(ptr, 0))
  b1 = Mem.volatile_read_u8(Ffi.ptr_add(ptr, 1))
  b2 = Mem.volatile_read_u8(Ffi.ptr_add(ptr, 2))
  if b0 == 0_u8 && b1 == 0_u8
    return 1_u8 if b2 == 1_u8
    return 1_u8 if len >= 5_u64 && b2 == 0_u8 && Mem.volatile_read_u8(Ffi.ptr_add(ptr, 3)) == 1_u8
  end
  # Bounded SIMD scan up to first 64 KiB for leading padding before Annex-B start code
  scan_max = if len > 65_536_u64 then 65_536_u64 else len end
  limit = scan_max - 1_u64
  v_one = u8x16.splat(1_u8)
  mut pos: UInt64 = 2_u64
  while pos + 16_u64 <= limit
    vec = u8x16.load(ptr, pos.to_i64)
    mut mask = (vec == v_one).bitmask
    if mask != 0_u64
      mut bit: UInt64 = 0_u64
      while mask != 0_u64
        if (mask & 1_u64) != 0_u64
          hit = pos + bit
          if Mem.volatile_read_u8(Ffi.ptr_add(ptr, (hit - 2_u64).to_i64)) == 0_u8 &&
             Mem.volatile_read_u8(Ffi.ptr_add(ptr, (hit - 1_u64).to_i64)) == 0_u8
            return 1_u8
          end
        end
        mask = mask >> 1_u64
        bit += 1_u64
      end
    end
    pos += 16_u64
  end
  while pos < limit
    if Mem.volatile_read_u8(Ffi.ptr_add(ptr, pos.to_i64)) == 1_u8 &&
       Mem.volatile_read_u8(Ffi.ptr_add(ptr, (pos - 2_u64).to_i64)) == 0_u8 &&
       Mem.volatile_read_u8(Ffi.ptr_add(ptr, (pos - 1_u64).to_i64)) == 0_u8
      return 1_u8
    end
    pos += 1_u64
  end
  0_u8
end

# ============================================================================
# 2. Telemetry, ABR & Reconnect Backoff C-ABI Exports
# ============================================================================

#[export("igpu_client_ewma_u64")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_ewma_u64(prev: UInt64, sample: UInt64, cap: UInt64, has_prev: UInt8) -> res: UInt64
  ensures res <= 10_000_000_u64

  eff_cap = if cap < 1_u64 then 1_u64 elsif cap > 10_000_000_u64 then 10_000_000_u64 else cap end
  eff_prev = if prev > eff_cap then eff_cap else prev end
  tabr.ewma_update_u64(eff_prev, sample, eff_cap, has_prev != 0_u8)
end

#[export("igpu_client_next_backoff_ms")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_next_backoff_ms(cur_ms: UInt64) -> res: UInt64
  ensures res >= 250_u64 && res <= 5_000_u64

  clamped = if cur_ms < 250_u64 then 250_u64 elsif cur_ms > 5_000_u64 then 5_000_u64 else cur_ms end
  tabr.next_reconnect_backoff_ms(clamped)
end

#[export("igpu_client_compute_fps_x10")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_compute_fps_x10(frames: UInt64, elapsed_ms: UInt64) -> res: UInt64
  ensures res <= 10_000_u64

  f = if frames > 1_000_000_u64 then 1_000_000_u64 else frames end
  tabr.compute_fps_x10(f, elapsed_ms)
end

#[export("igpu_client_compute_bitrate_kbps")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_compute_bitrate_kbps(total_bytes: UInt64, elapsed_ms: UInt64) -> res: UInt64
  ensures res <= 1_000_000_u64

  b = if total_bytes > 1_000_000_000_000_u64 then 1_000_000_000_000_u64 else total_bytes end
  tabr.compute_measured_bitrate_kbps(b, elapsed_ms)
end

# ============================================================================
# 3. Input Normalization, Clamping & Adaptive Mouse Pacing C-ABI Exports
# ============================================================================

#[export("igpu_client_clamp_even_width")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_clamp_even_width(w: UInt32) -> res: UInt32
  ensures res >= 640_u32 && res <= 3840_u32 && (res % 2_u32) == 0_u32

  inp.clamp_even_width(w)
end

#[export("igpu_client_clamp_even_height")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_clamp_even_height(h: UInt32) -> res: UInt32
  ensures res >= 480_u32 && res <= 2160_u32 && (res % 2_u32) == 0_u32

  inp.clamp_even_height(h)
end

#[export("igpu_client_normalize_coord")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_normalize_coord(px: Int32, viewport_dim: UInt32, stream_dim: UInt16) -> res: UInt64
  ensures res < 7_680_u64

  if viewport_dim == 0_u32 || stream_dim == 0_u16
    return 0_u64
  end
  vp = if viewport_dim > 16_384_u32 then 16_384_u32 else viewport_dim end
  sd = if stream_dim > 7_680_u16 then 7_680_u16 else stream_dim end
  inp.normalize_viewport_coord(px, vp, sd)
end

#[export("igpu_client_clamp_mouse_delta")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_clamp_mouse_delta(v: Int32) -> res: Int32
  ensures res >= -32_767_i32 && res <= 32_767_i32

  inp.clamp_mouse_delta_i32(v)
end

#[export("igpu_client_clamp_wheel_delta")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_clamp_wheel_delta(d: Int16) -> res: Int16
  ensures res >= -1_200_i16 && res <= 1_200_i16

  inp.clamp_wheel_delta_i16(d)
end

#[export("igpu_client_clamp_stylus_pressure_q15")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_clamp_stylus_pressure_q15(p: Int32) -> res: Int32
  ensures res >= 0_i32 && res <= 32_767_i32

  inp.clamp_stylus_pressure_q15(p)
end

#[export("igpu_client_clamp_stylus_tilt_q15")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_clamp_stylus_tilt_q15(t: Int32) -> res: Int32
  ensures res >= -32_767_i32 && res <= 32_767_i32

  inp.clamp_stylus_tilt_q15(t)
end

#[export("igpu_client_adaptive_mouse_interval_us")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_adaptive_mouse_interval_us(
  x: Int32,
  y: Int32,
  absolute: UInt8,
  has_last_abs: UInt8,
  last_x: Int32,
  last_y: Int32
) -> res: UInt64
  ensures res == 1_000_u64 || res == 2_000_u64

  cx = inp.clamp_mouse_delta_i32(x)
  cy = inp.clamp_mouse_delta_i32(y)
  clx = inp.clamp_mouse_delta_i32(last_x)
  cly = inp.clamp_mouse_delta_i32(last_y)
  inp.adaptive_mouse_interval_us(cx, cy, absolute != 0_u8, has_last_abs != 0_u8, clx, cly)
end

#[export("igpu_client_clamp_monitor_id")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_clamp_monitor_id(requested_id: UInt8, monitor_count: UInt8) -> res: UInt8
  ensures res < 8_u8

  mc = if monitor_count < 1_u8 then 1_u8 elsif monitor_count > 8_u8 then 8_u8 else monitor_count end
  inp.clamp_monitor_id(requested_id, mc)
end

# ============================================================================
# 4. Audio Playout, Cursor Validation, File Transfer & USB Redir C-ABI Exports
# ============================================================================

#[export("igpu_client_audio_align_down")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_audio_align_down(samples: UInt64, channels: UInt64) -> res: UInt64
  ensures res <= samples

  ch = if channels < 1_u64 then 1_u64 elsif channels > 8_u64 then 8_u64 else channels end
  mdev.audio_align_down(samples, ch)
end

#[export("igpu_client_audio_ms_to_samples")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_audio_ms_to_samples(sample_rate: UInt32, channels: UInt8, ms: UInt64) -> res: UInt64
  ensures res <= 1_536_000_u64

  sr = if sample_rate < 8_000_u32 then 8_000_u32 elsif sample_rate > 192_000_u32 then 192_000_u32 else sample_rate end
  ch = if channels < 1_u8 then 1_u8 elsif channels > 8_u8 then 8_u8 else channels end
  m = if ms > 1_000_u64 then 1_000_u64 else ms end
  mdev.audio_ms_to_samples(sr, ch, m)
end

#[export("igpu_client_validate_cursor")]
#[extern_c(no_unwind)]
pub def igpu_client_validate_cursor(
  width: UInt16,
  height: UInt16,
  hot_x: UInt16,
  hot_y: UInt16,
  rgba_len: UInt64,
  out_hot_x: RawPtr,
  out_hot_y: RawPtr
) -> UInt8
  r = mdev.validate_cursor_surface(width, height, hot_x, hot_y, rgba_len)
  if r.valid == 1_u8
    if !Ffi.null?(out_hot_x)
      Mem.volatile_write_u16(out_hot_x, r.clamped_hot_x)
    end
    if !Ffi.null?(out_hot_y)
      Mem.volatile_write_u16(out_hot_y, r.clamped_hot_y)
    end
  end
  r.valid
end

#[export("igpu_client_file_next_chunk_len")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_file_next_chunk_len(bytes_sent: UInt64, total_bytes: UInt64) -> res: UInt64
  ensures res <= 65_536_u64

  mdev.file_next_chunk_len(bytes_sent, total_bytes)
end

#[export("igpu_client_file_progress_pct")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_file_progress_pct(bytes_sent: UInt64, total_bytes: UInt64) -> res: UInt64
  ensures res <= 100_u64

  bs = if bytes_sent > 100_000_000_000_u64 then 100_000_000_000_u64 else bytes_sent end
  mdev.file_progress_pct(bs, total_bytes)
end

#[export("igpu_client_file_share_budget_ok")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_file_share_budget_ok(file_count: UInt64, total_bytes: UInt64) -> res: UInt8
  ensures res <= 1_u8

  if mdev.file_share_budget_ok?(file_count, total_bytes) then 1_u8 else 0_u8 end
end

#[export("igpu_client_file_should_emit_progress")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_file_should_emit_progress(
  elapsed_ms: UInt64,
  new_pct: UInt64,
  last_pct: UInt64,
  bytes_sent: UInt64,
  total_bytes: UInt64
) -> res: UInt8
  ensures res <= 1_u8

  if mdev.file_should_emit_progress?(elapsed_ms, new_pct, last_pct, bytes_sent, total_bytes) then 1_u8 else 0_u8 end
end

# Validates a raw C byte path `[ptr, ptr + len)` against leading `/`, `\`, `:`, NUL, control chars, and `..` segments.
#[export("igpu_client_file_rel_path_safe")]
#[extern_c(no_unwind)]
pub def igpu_client_file_rel_path_safe(ptr: RawPtr, len: UInt64) -> UInt8
  return 0_u8 if Ffi.null?(ptr) || len == 0_u64 || len > MAX_REL_PATH_LEN
  return 0_u8 if Mem.volatile_read_u8(Ffi.ptr_add(ptr, 0)) == ASCII_SLASH
  for idx in 0...len.to_i64
    i = idx.to_u64
    b = Mem.volatile_read_u8(Ffi.ptr_add(ptr, idx))
    return 0_u8 if b == 0_u8 || b == ASCII_BACKSLASH || b == ASCII_COLON || b < ASCII_SPACE || b == ASCII_DEL
    if b == ASCII_DOT && i + 1_u64 < len && Mem.volatile_read_u8(Ffi.ptr_add(ptr, idx + 1)) == ASCII_DOT
      prev_sep = i == 0_u64 || Mem.volatile_read_u8(Ffi.ptr_add(ptr, idx - 1)) == ASCII_SLASH
      next_sep = (i + 2_u64 == len) || Mem.volatile_read_u8(Ffi.ptr_add(ptr, idx + 2)) == ASCII_SLASH
      return 0_u8 if prev_sep && next_sep
    end
  end
  1_u8
end

#[export("igpu_client_usb_rx_can_enqueue")]
#[extern_c(no_unwind)]
pub verified total def igpu_client_usb_rx_can_enqueue(queued: UInt64, incoming: UInt64) -> res: UInt8
  ensures res <= 1_u8

  if queued > 8_388_608_u64
    return 0_u8
  end
  if mdev.usb_rx_can_enqueue?(queued, incoming) then 1_u8 else 0_u8 end
end
