# InfiniGPU Wire Protocol — Formally Verified Streaming, Display & Input Bounds (100% no_alloc)
# Owns:    Verified display clamping, NV12/BGRA surface sizing, FPS/bitrate pacing, input bounds & VRAM balloon math
# Flow:    Host / client-core callers -> verified total bounds kernels -> clamped dimensions/rates/deltas
# Failure: Total & infallible; out-of-range inputs are clamped or rejected via verified Bool predicates
# Debug:   Set INFINIGPU_DEBUG=video,input; inspect contract proofs via `dm verify --audit-specs src/validation.dm`
#
# All arithmetic, clamping, pacing, coalescing, and VRAM balloon invariants in this
# module are proved by Demantoid's native pure-Rust formal contract verifier (`dm verify`).

module InfiniGpuValidation
no_alloc

# ============================================================================
# Streaming & Display Constants
# ============================================================================

pub const MIN_DISPLAY_WIDTH: UInt16 = 64_u16
pub const MIN_DISPLAY_HEIGHT: UInt16 = 64_u16
pub const MAX_DISPLAY_WIDTH: UInt16 = 7680_u16 # 8K UHD
pub const MAX_DISPLAY_HEIGHT: UInt16 = 4320_u16 # 8K UHD

pub const MIN_FPS: UInt16 = 1_u16
pub const MAX_FPS: UInt16 = 240_u16

pub const MIN_BITRATE_KBPS: UInt32 = 500_u32
pub const MAX_BITRATE_KBPS: UInt32 = 250_000_u32 # 250 Mbps

pub const MOUSE_NORM_MAX: UInt16 = 65_535_u16
pub const MAX_WHEEL_DELTA: Int16 = 1200_i16
pub const MIN_WHEEL_DELTA: Int16 = -1200_i16
pub const MAX_COALESCED_EVENTS: UInt32 = 64_u32
pub const MAX_COALESCED_DELTA: Int32 = 32_767_i32
pub const MIN_COALESCED_DELTA: Int32 = -32_767_i32
pub const STYLUS_PRESSURE_MAX_Q15: Int32 = 32_767_i32
pub const STYLUS_TILT_MAX_Q15: Int32 = 32_767_i32
pub const STYLUS_TILT_MIN_Q15: Int32 = -32_767_i32

# ============================================================================
# 1. Resolution Validation, Even-Alignment & Zero-Overflow Surface Sizing
# ============================================================================

pub verified total def valid_resolution?(w: UInt16, h: UInt16) -> res: Bool
  ensures res == (w >= 64_u16 && w <= 7680_u16 && h >= 64_u16 && h <= 4320_u16)

  w >= 64_u16 && w <= 7680_u16 && h >= 64_u16 && h <= 4320_u16
end

pub verified total def clamp_display_width(w: UInt16) -> res: UInt16
  ensures res >= 64_u16 && res <= 7680_u16
  ensures (res % 2_u16) == 0_u16

  clamped = if w < 64_u16
    64_u16
  elsif w > 7680_u16
    7680_u16
  else
    w
  end
  # NVENC / H.264 / HEVC / AV1 require even dimensions (round down safely; >= 64 stays >= 64)
  clamped - (clamped % 2_u16)
end

pub verified total def clamp_display_height(h: UInt16) -> res: UInt16
  ensures res >= 64_u16 && res <= 4320_u16
  ensures (res % 2_u16) == 0_u16

  clamped = if h < 64_u16
    64_u16
  elsif h > 4320_u16
    4320_u16
  else
    h
  end
  clamped - (clamped % 2_u16)
end

pub verified total def bgra_surface_bytes(w: UInt16, h: UInt16) -> res: UInt64
  requires w >= 64_u16 && w <= 7680_u16
  requires h >= 64_u16 && h <= 4320_u16
  ensures  res == w.to_u64 * h.to_u64 * 4_u64
  ensures  res >= 16_384_u64 && res <= 132_710_400_u64
  ensures  (res % 4_u64) == 0_u64

  w.to_u64 * h.to_u64 * 4_u64
end

pub verified total def nv12_surface_bytes(w: UInt16, h: UInt16) -> res: UInt64
  requires w >= 64_u16 && w <= 7680_u16 && (w % 2_u16) == 0_u16
  requires h >= 64_u16 && h <= 4320_u16 && (h % 2_u16) == 0_u16
  ensures  res == (w.to_u64 * h.to_u64 * 3_u64) / 2_u64
  ensures  res >= 6_144_u64 && res <= 49_766_400_u64

  pixels = w.to_u64 * h.to_u64
  pixels + (pixels / 2_u64)
end

# ============================================================================
# 2. FPS, Bitrate & Frame Pacing Arithmetic Safety
# ============================================================================

pub verified total def valid_fps?(fps: UInt16) -> res: Bool
  ensures res == (fps >= 1_u16 && fps <= 240_u16)

  fps >= 1_u16 && fps <= 240_u16
end

pub verified total def clamp_fps(fps: UInt16) -> res: UInt16
  ensures res >= 1_u16 && res <= 240_u16

  if fps < 1_u16
    1_u16
  elsif fps > 240_u16
    240_u16
  else
    fps
  end
end

pub verified total def frame_interval_us(fps: UInt16) -> res: UInt64
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 4_166_u64 && res <= 1_000_000_u64

  raw = 1_000_000_u64 / fps.to_u64
  if raw < 4_166_u64
    4_166_u64
  elsif raw > 1_000_000_u64
    1_000_000_u64
  else
    raw
  end
end

pub verified total def clamp_bitrate_kbps(kbps: UInt32) -> res: UInt32
  ensures res >= 500_u32 && res <= 250_000_u32

  if kbps < 500_u32
    500_u32
  elsif kbps > 250_000_u32
    250_000_u32
  else
    kbps
  end
end

# Exact per-frame byte budget: (kbps * 1000 bits/s) / (8 bits/byte * fps) = (kbps * 125) / fps
pub verified total def frame_byte_budget(kbps: UInt32, fps: UInt16) -> res: UInt64
  requires kbps >= 500_u32 && kbps <= 250_000_u32
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 260_u64 && res <= 31_250_000_u64

  raw = (kbps.to_u64 * 125_u64) / fps.to_u64
  if raw < 260_u64
    260_u64
  elsif raw > 31_250_000_u64
    31_250_000_u64
  else
    raw
  end
end

# Exact linear per-frame budget at 60 FPS (zero non-linear division; exact LIA proof)
pub verified total def frame_byte_budget_60fps(kbps: UInt32) -> res: UInt64
  requires kbps >= 500_u32 && kbps <= 250_000_u32
  ensures  res == (kbps.to_u64 * 125_u64) / 60_u64
  ensures  res >= 1_041_u64 && res <= 520_833_u64

  (kbps.to_u64 * 125_u64) / 60_u64
end

# Adaptive bitrate controller step (based on BitrateFeedback dropped_frames + rtt_us):
# Pure UInt32 arithmetic: 250_000 * 21 = 5_250_000 << UInt32::MAX (zero overflow, exact LIA!)
pub verified total def adapt_bitrate_kbps(current_kbps: UInt32, dropped_frames: UInt32, rtt_us: UInt64) -> res: UInt32
  requires current_kbps >= 500_u32 && current_kbps <= 250_000_u32
  ensures  res >= 500_u32 && res <= 250_000_u32
  ensures  (dropped_frames >= 1_u32 ==> res <= current_kbps)
  ensures  (dropped_frames == 0_u32 && rtt_us < 25_000_u64 ==> res >= current_kbps)

  next_val = if dropped_frames >= 3_u32 || rtt_us >= 80_000_u64
    (current_kbps * 3_u32) / 4_u32
  elsif dropped_frames >= 1_u32 || rtt_us >= 40_000_u64
    (current_kbps * 9_u32) / 10_u32
  elsif rtt_us < 25_000_u64
    (current_kbps * 21_u32) / 20_u32
  else
    current_kbps
  end

  if next_val < 500_u32
    500_u32
  elsif next_val > 250_000_u32
    250_000_u32
  else
    next_val
  end
end

# ============================================================================
# 3. Mouse, Display & Stylus Coordinate Clamping
# ============================================================================

pub verified total def clamp_coord(coord: Int32, dim: UInt16) -> res: Int32
  requires dim >= 1_u16 && dim <= 7680_u16
  ensures  res >= 0_i32 && res < dim.to_i32
  ensures  (coord >= 0_i32 && coord < dim.to_i32) ==> res == coord

  max_c = dim.to_i32 - 1_i32
  if coord < 0_i32
    0_i32
  elsif coord > max_c
    max_c
  else
    coord
  end
end

# Normalize absolute display coordinate [0, dim-1] to HID/USB tablet space [0, 65535]
# Note: max intermediate = 7679 * 65535 = 503_243_265 << Int32::MAX (zero overflow in Int32!)
pub verified total def normalize_coord_i32(coord: Int32, dim: UInt16) -> res: Int32
  requires dim >= 2_u16 && dim <= 7680_u16
  ensures  res >= 0_i32 && res <= 65_535_i32
  ensures  (coord <= 0_i32 ==> res == 0_i32)
  ensures  (coord >= dim.to_i32 - 1_i32 ==> res == 65_535_i32)

  if coord <= 0_i32
    return 0_i32
  end
  max_c = dim.to_i32 - 1_i32
  if coord >= max_c
    return 65_535_i32
  end
  scaled = (coord * 65_535_i32) / max_c
  if scaled < 0_i32
    0_i32
  elsif scaled > 65_535_i32
    65_535_i32
  else
    scaled
  end
end

pub def normalize_coord_u16(coord: Int32, dim: UInt16) -> UInt16
  return 0_u16 if dim < 2_u16 || dim > 7680_u16
  normalize_coord_i32(coord, dim).to_u16
end

pub verified total def clamp_wheel_delta(delta: Int16) -> res: Int16
  ensures res >= -1200_i16 && res <= 1200_i16

  if delta < -1200_i16
    -1200_i16
  elsif delta > 1200_i16
    1200_i16
  else
    delta
  end
end

pub verified total def clamp_stylus_pressure_q15(p: Int32) -> res: Int32
  ensures res >= 0_i32 && res <= 32_767_i32

  if p < 0_i32
    0_i32
  elsif p > 32_767_i32
    32_767_i32
  else
    p
  end
end

pub verified total def clamp_stylus_tilt_q15(t: Int32) -> res: Int32
  ensures res >= -32_767_i32 && res <= 32_767_i32

  if t < -32_767_i32
    -32_767_i32
  elsif t > 32_767_i32
    32_767_i32
  else
    t
  end
end

pub verified total def monitor_contains_point?(
  mon_x: Int32,
  mon_y: Int32,
  mon_w: UInt16,
  mon_h: UInt16,
  px: Int32,
  py: Int32
) -> res: Bool
  requires mon_w >= 1_u16 && mon_w <= 7680_u16
  requires mon_h >= 1_u16 && mon_h <= 4320_u16
  requires mon_x >= -1_000_000_i32 && mon_x <= 1_000_000_i32
  requires mon_y >= -1_000_000_i32 && mon_y <= 1_000_000_i32
  ensures  res == (px >= mon_x && px < mon_x + mon_w.to_i32 && py >= mon_y && py < mon_y + mon_h.to_i32)

  px >= mon_x && px < mon_x + mon_w.to_i32 && py >= mon_y && py < mon_y + mon_h.to_i32
end

# ============================================================================
# 4. Input Coalescing State Machine (Struct Invariant + MVS Verified Transforms)
# ============================================================================

pub verified total def clamp_coalesced_delta(val: Int32) -> res: Int32
  ensures res >= -32_767_i32 && res <= 32_767_i32

  if val < -32_767_i32
    -32_767_i32
  elsif val > 32_767_i32
    32_767_i32
  else
    val
  end
end

pub struct MouseCoalescer
  dx: Int32
  dy: Int32
  pending_events: UInt32

  invariant @dx >= -32_767_i32 && @dx <= 32_767_i32
  invariant @dy >= -32_767_i32 && @dy <= 32_767_i32
  invariant @pending_events <= 64_u32
end

impl MouseCoalescer
  pub verified total def empty -> res: MouseCoalescer
    ensures res.dx == 0_i32 && res.dy == 0_i32 && res.pending_events == 0_u32

    MouseCoalescer.new(dx: 0_i32, dy: 0_i32, pending_events: 0_u32)
  end

  pub verified total def push_relative!(step_dx: Int32, step_dy: Int32) -> flushed: Bool
    requires step_dx >= -4096_i32 && step_dx <= 4096_i32
    requires step_dy >= -4096_i32 && step_dy <= 4096_i32
    ensures  (old(@pending_events) == 64_u32 ==> flushed && @pending_events == 64_u32)
    ensures  (old(@pending_events) < 64_u32 ==> @pending_events == old(@pending_events) + 1_u32)

    if @pending_events == 64_u32
      return true
    end
    @dx = clamp_coalesced_delta(@dx + step_dx)
    @dy = clamp_coalesced_delta(@dy + step_dy)
    @pending_events += 1_u32
    @pending_events == 64_u32
  end

  pub verified total def reset!
    ensures @dx == 0_i32 && @dy == 0_i32 && @pending_events == 0_u32

    @dx = 0_i32
    @dy = 0_i32
    @pending_events = 0_u32
  end
end

# Verified bounded loop over an array of relative deltas (while + invariant + decreases)
pub verified total def coalesce_batch_count(n_events: UInt32) -> res: UInt32
  requires n_events <= 1024_u32
  ensures  res <= 64_u32 && res <= n_events
  ensures  (n_events <= 64_u32 ==> res == n_events)
  ensures  (n_events > 64_u32 ==> res == 64_u32)

  mut processed: UInt32 = 0_u32
  while processed < n_events && processed < 64_u32
    invariant processed <= n_events && processed <= 64_u32
    decreases n_events - processed

    processed += 1_u32
  end
  processed
end

# Verified batch coalescer over a fixed 16-element delta array (`invariant` + `decreases` + `forall`)
pub verified total def coalesce_deltas_array(deltas: FixedArray[Int32, 16], count: Int64) -> res: Int32
  requires count >= 0 && count <= 16
  requires forall k in 0...count: deltas[k] >= -4096_i32 && deltas[k] <= 4096_i32
  ensures  res >= -32_767_i32 && res <= 32_767_i32

  mut acc: Int32 = 0_i32
  mut i: Int64 = 0
  while i < count
    invariant i >= 0 && i <= count
    invariant acc >= -32_767_i32 && acc <= 32_767_i32
    decreases count - i

    acc = clamp_coalesced_delta(acc + deltas[i])
    i += 1
  end
  acc
end

# Verified multi-step AIMD bitrate trajectory (`invariant` + `decreases`):
# Proves repeated feedback ticks stay in [500, 250000] kbps and never rise under packet loss.
pub verified total def adapt_bitrate_steps(
  initial_kbps: UInt32,
  dropped_frames: UInt32,
  rtt_us: UInt64,
  steps: UInt32
) -> res: UInt32
  requires initial_kbps >= 500_u32 && initial_kbps <= 250_000_u32
  requires steps <= 64_u32
  ensures  res >= 500_u32 && res <= 250_000_u32
  ensures  (dropped_frames >= 1_u32 ==> res <= initial_kbps)

  mut cur: UInt32 = initial_kbps
  mut i: UInt32 = 0_u32
  while i < steps
    invariant i <= steps
    invariant cur >= 500_u32 && cur <= 250_000_u32
    invariant (dropped_frames >= 1_u32 ==> cur <= initial_kbps)
    decreases steps - i

    cur = adapt_bitrate_kbps(cur, dropped_frames, rtt_us)
    i += 1_u32
  end
  cur
end

# Verified multi-monitor resolution validator (`invariant` + `decreases` + `forall`):
# Proves `true` iff every monitor in `0...count` satisfies `valid_resolution?`.
pub verified total def all_monitors_valid_dims?(
  widths: FixedArray[UInt16, 8],
  heights: FixedArray[UInt16, 8],
  count: Int64
) -> res: Bool
  requires count >= 0 && count <= 8
  ensures  res ==> (forall k in 0...count: valid_resolution?(widths[k], heights[k]))

  mut i: Int64 = 0
  while i < count
    invariant i >= 0 && i <= count
    invariant forall k in 0...i: valid_resolution?(widths[k], heights[k])
    decreases count - i

    if !valid_resolution?(widths[i], heights[i])
      return false
    end
    i += 1
  end
  true
end

# ============================================================================
# 5. Cooperative VRAM Balloon / Reclaim Arithmetic Safety
# ============================================================================

pub verified total def vram_reclaim_amount(current_mb: UInt64, target_mb: UInt64, min_mb: UInt64) -> res: UInt64
  requires min_mb <= current_mb && current_mb <= 1_048_576_u64
  requires target_mb <= 1_048_576_u64
  ensures  res <= current_mb - min_mb
  ensures  current_mb - res >= min_mb
  ensures  (target_mb >= current_mb ==> res == 0_u64)

  eff_target = if target_mb < min_mb then min_mb else target_mb end
  if eff_target >= current_mb
    0_u64
  else
    current_mb - eff_target
  end
end
