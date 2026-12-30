# InfiniGPU Client Core — Input Normalization, Multi-Monitor & High-Rate Mouse Coalescer (100% no_alloc)
# Owns:    Viewport->stream coordinate mapping, resize clamping, 1000Hz/500Hz mouse coalescer & ClientInputState
# Flow:    GPUI mouse/wheel/stylus/resize events -> normalize & merge_deferred_move! -> bounded wire InputEvents
# Failure: Total/infallible; out-of-range coordinates, deltas, and monitor IDs clamp safely inside invariants
# Debug:   Set INFINIGPU_DEBUG=input; verify struct invariants via `dm verify --audit-specs src/input_state.dm`
#
# Exact parity with `infinigpu/crates/infinigpu-client/src/session.rs`:
#   - `clamp_even_width` / `clamp_even_height` (`[640..3840] x [480..2160]`, even-aligned)
#   - Verified viewport -> stream coordinate mapping (zero overflow, zero div-by-zero, `[0, stream_dim)`)
#   - Adaptive mouse coalescing interval: 1000 us (1000 Hz gaming/relative or dist >= 4) vs 2000 us (500 Hz micro)
#   - `ClientInputState` with struct `invariant`s: deferred move merging (`merge_deferred_move!`
#     accumulating relative deltas, overwriting absolute moves, flushing immediately on mode switch),
#     multi-monitor clamping, mouse button & modifier bitmasks, wheel & stylus Q15 clamping.

module InfiniGpuClientInputState
no_alloc

pub const MIN_CLIENT_RESIZE_W: UInt16 = 640_u16
pub const MAX_CLIENT_RESIZE_W: UInt16 = 3840_u16
pub const MIN_CLIENT_RESIZE_H: UInt16 = 480_u16
pub const MAX_CLIENT_RESIZE_H: UInt16 = 2160_u16

pub const MOUSE_INTERVAL_GAMING_US: UInt64 = 1_000_u64 # 1000 Hz
pub const MOUSE_INTERVAL_MICRO_US: UInt64 = 2_000_u64  # 500 Hz

pub const MAX_COALESCED_DELTA: Int32 = 32_767_i32
pub const MIN_COALESCED_DELTA: Int32 = -32_767_i32
pub const MAX_WHEEL_DELTA: Int16 = 1_200_i16
pub const MIN_WHEEL_DELTA: Int16 = -1_200_i16
pub const STYLUS_Q15_MAX: Int32 = 32_767_i32
pub const STYLUS_Q15_MIN: Int32 = -32_767_i32

# Modifier bitmask constants
pub const MOD_SHIFT: UInt8 = 0x01_u8
pub const MOD_CTRL: UInt8 = 0x02_u8
pub const MOD_ALT: UInt8 = 0x04_u8
pub const MOD_SUPER: UInt8 = 0x08_u8

# ============================================================================
# Formally Verified Resolution, Coordinate, Wheel, Stylus & Pacing Kernels
# ============================================================================

# Exact parity with Rust `session.rs:114-118`: `[640..3840]` even-aligned.
pub verified total def clamp_even_width(w: UInt32) -> res: UInt32
  ensures res >= 640_u32 && res <= 3840_u32 && (res % 2_u32) == 0_u32

  c = if w < 640_u32 then 640_u32 elsif w > 3840_u32 then 3840_u32 else w end
  c - (c % 2_u32)
end

# Exact parity with Rust `session.rs:114-118`: `[480..2160]` even-aligned.
pub verified total def clamp_even_height(h: UInt32) -> res: UInt32
  ensures res >= 480_u32 && res <= 2160_u32 && (res % 2_u32) == 0_u32

  c = if h < 480_u32 then 480_u32 elsif h > 2160_u32 then 2160_u32 else h end
  c - (c % 2_u32)
end

# Maps viewport pixel `px` in `[0, viewport_dim)` onto stream pixel `[0, stream_dim)` with
# zero division-by-zero and zero overflow (all arithmetic in UInt64).
pub verified total def normalize_viewport_coord(
  px: Int32,
  viewport_dim: UInt32,
  stream_dim: UInt16
) -> res: UInt64
  requires viewport_dim >= 1_u32 && viewport_dim <= 16_384_u32
  requires stream_dim >= 1_u16 && stream_dim <= 7_680_u16
  ensures  res < stream_dim.to_u64

  if px <= 0_i32
    return 0_u64
  end
  px_u64 = px.to_u64
  vp_u64 = viewport_dim.to_u64
  st_u64 = stream_dim.to_u64
  if px_u64 >= vp_u64
    return st_u64 - 1_u64
  end
  scaled = (px_u64 * st_u64) / vp_u64
  if scaled >= st_u64
    st_u64 - 1_u64
  else
    scaled
  end
end

pub verified total def clamp_mouse_delta_i32(v: Int32) -> res: Int32
  ensures res >= -32_767_i32 && res <= 32_767_i32

  if v < -32_767_i32
    -32_767_i32
  elsif v > 32_767_i32
    32_767_i32
  else
    v
  end
end

pub verified total def clamp_wheel_delta_i16(d: Int16) -> res: Int16
  ensures res >= -1_200_i16 && res <= 1_200_i16

  if d < -1_200_i16
    -1_200_i16
  elsif d > 1_200_i16
    1_200_i16
  else
    d
  end
end

pub verified total def clamp_stylus_pressure_q15(p: Int32) -> res: Int32
  ensures res >= 0_i32 && res <= 32_767_i32

  if p < 0_i32 then 0_i32 elsif p > 32_767_i32 then 32_767_i32 else p end
end

pub verified total def clamp_stylus_tilt_q15(t: Int32) -> res: Int32
  ensures res >= -32_767_i32 && res <= 32_767_i32

  if t < -32_767_i32 then -32_767_i32 elsif t > 32_767_i32 then 32_767_i32 else t end
end

# Exact parity with Rust `session.rs:171-185`:
# 1000 us (1000 Hz) for relative/gaming motion or Manhattan dist >= 4; 2000 us (500 Hz) for micro moves.
pub verified total def adaptive_mouse_interval_us(
  x: Int32,
  y: Int32,
  absolute: Bool,
  has_last_abs: Bool,
  last_x: Int32,
  last_y: Int32
) -> res: UInt64
  requires x >= -32_767_i32 && x <= 32_767_i32
  requires y >= -32_767_i32 && y <= 32_767_i32
  requires last_x >= -32_767_i32 && last_x <= 32_767_i32
  requires last_y >= -32_767_i32 && last_y <= 32_767_i32
  ensures  res == 1_000_u64 || res == 2_000_u64
  ensures  (!absolute ==> res == 1_000_u64)

  if !absolute
    return 1_000_u64
  end
  if !has_last_abs
    return 1_000_u64
  end
  dx = if x >= last_x then x - last_x else last_x - x end
  dy = if y >= last_y then y - last_y else last_y - y end
  if dx + dy >= 4_i32
    1_000_u64
  else
    2_000_u64
  end
end

pub verified total def clamp_monitor_id(requested_id: UInt8, monitor_count: UInt8) -> res: UInt8
  requires monitor_count >= 1_u8 && monitor_count <= 8_u8
  ensures  res < monitor_count
  ensures  (requested_id < monitor_count ==> res == requested_id)

  if requested_id < monitor_count then requested_id else 0_u8 end
end

# ============================================================================
# Formally Verified Client Input & Deferred Mouse Coalescer State
# ============================================================================

#[repr(C)]
pub struct MouseFlushMove
  has_move: UInt8
  absolute: UInt8
  pad0: UInt16
  x: Int32
  y: Int32
end

#[repr(C)]
pub struct ClientInputState
  last_move_sent_us: UInt64
  events_sent: UInt64
  pending_x: Int32
  pending_y: Int32
  last_sent_x: Int32
  last_sent_y: Int32
  stylus_pressure_q15: Int32
  stylus_tilt_x_q15: Int32
  stylus_tilt_y_q15: Int32
  coalesced_count: UInt32
  stream_w: UInt16
  stream_h: UInt16
  has_pending_move: UInt8
  pending_abs: UInt8
  has_last_abs: UInt8
  mouse_buttons: UInt8
  modifiers: UInt8
  selected_monitor: UInt8
  monitor_count: UInt8
  stylus_in_range: UInt8

  invariant @monitor_count >= 1_u8 && @monitor_count <= 8_u8
  invariant @selected_monitor < @monitor_count
  invariant @stream_w >= 64_u16 && @stream_w <= 7_680_u16
  invariant @stream_h >= 64_u16 && @stream_h <= 4_320_u16
  invariant @pending_x >= -32_767_i32 && @pending_x <= 32_767_i32
  invariant @pending_y >= -32_767_i32 && @pending_y <= 32_767_i32
  invariant @last_sent_x >= -32_767_i32 && @last_sent_x <= 32_767_i32
  invariant @last_sent_y >= -32_767_i32 && @last_sent_y <= 32_767_i32
  invariant @stylus_pressure_q15 >= 0_i32 && @stylus_pressure_q15 <= 32_767_i32
  invariant @stylus_tilt_x_q15 >= -32_767_i32 && @stylus_tilt_x_q15 <= 32_767_i32
  invariant @stylus_tilt_y_q15 >= -32_767_i32 && @stylus_tilt_y_q15 <= 32_767_i32
  invariant @coalesced_count <= 256_u32
  invariant @has_pending_move <= 1_u8 && @pending_abs <= 1_u8 && @has_last_abs <= 1_u8 && @stylus_in_range <= 1_u8
end

impl ClientInputState
  pub verified total def create(stream_w: UInt16, stream_h: UInt16, monitor_count: UInt8) -> res: ClientInputState
    ensures res.has_pending_move == 0_u8 && res.coalesced_count == 0_u32
    ensures res.mouse_buttons == 0_u8 && res.modifiers == 0_u8

    sw = if stream_w < 64_u16 then 64_u16 elsif stream_w > 7_680_u16 then 7_680_u16 else stream_w end
    sh = if stream_h < 64_u16 then 64_u16 elsif stream_h > 4_320_u16 then 4_320_u16 else stream_h end
    mc = if monitor_count < 1_u8 then 1_u8 elsif monitor_count > 8_u8 then 8_u8 else monitor_count end
    ClientInputState.new(
      last_move_sent_us: 0_u64,
      events_sent: 0_u64,
      pending_x: 0_i32,
      pending_y: 0_i32,
      last_sent_x: 0_i32,
      last_sent_y: 0_i32,
      stylus_pressure_q15: 0_i32,
      stylus_tilt_x_q15: 0_i32,
      stylus_tilt_y_q15: 0_i32,
      coalesced_count: 0_u32,
      stream_w: sw,
      stream_h: sh,
      has_pending_move: 0_u8,
      pending_abs: 1_u8,
      has_last_abs: 0_u8,
      mouse_buttons: 0_u8,
      modifiers: 0_u8,
      selected_monitor: 0_u8,
      monitor_count: mc,
      stylus_in_range: 0_u8
    )
  end

  # Exact parity with Rust `session.rs:133-159` `merge_deferred_move`:
  #   - Consecutive relative moves accumulate with saturation in `[-32767, 32767]`
  #   - Consecutive absolute moves overwrite with latest coordinates
  #   - Mode switch (relative <-> absolute) immediately returns the previous move for flushing
  pub verified total def merge_deferred_move!(x: Int32, y: Int32, absolute: Bool) -> flush_prev: MouseFlushMove
    ensures @has_pending_move == 1_u8
    ensures flush_prev.has_move <= 1_u8 && flush_prev.absolute <= 1_u8

    cx = clamp_mouse_delta_i32(x)
    cy = clamp_mouse_delta_i32(y)
    abs_u8: UInt8 = if absolute then 1_u8 else 0_u8 end

    if @has_pending_move == 0_u8
      @has_pending_move = 1_u8
      @pending_abs = abs_u8
      @pending_x = cx
      @pending_y = cy
      @coalesced_count = 1_u32
      return MouseFlushMove.new(has_move: 0_u8, absolute: 0_u8, pad0: 0_u16, x: 0_i32, y: 0_i32)
    end

    if @pending_abs == 0_u8 && !absolute
      # Accumulate relative deltas safely (both in [-32767, 32767], sum fits in Int32 with zero overflow)
      @pending_x = clamp_mouse_delta_i32(@pending_x + cx)
      @pending_y = clamp_mouse_delta_i32(@pending_y + cy)
      if @coalesced_count < 256_u32
        @coalesced_count += 1_u32
      end
      return MouseFlushMove.new(has_move: 0_u8, absolute: 0_u8, pad0: 0_u16, x: 0_i32, y: 0_i32)
    end

    if @pending_abs == 1_u8 && absolute
      @pending_x = cx
      @pending_y = cy
      if @coalesced_count < 256_u32
        @coalesced_count += 1_u32
      end
      return MouseFlushMove.new(has_move: 0_u8, absolute: 0_u8, pad0: 0_u16, x: 0_i32, y: 0_i32)
    end

    # Mode switch: return previous pending move for immediate flush, store new move
    prev = MouseFlushMove.new(has_move: 1_u8, absolute: @pending_abs, pad0: 0_u16, x: @pending_x, y: @pending_y)
    @pending_abs = abs_u8
    @pending_x = cx
    @pending_y = cy
    @coalesced_count = 1_u32
    prev
  end

  pub verified total def flush_due?(now_us: UInt64) -> res: Bool
    ensures (@has_pending_move == 0_u8 ==> !res)

    if @has_pending_move == 0_u8
      return false
    end
    if @coalesced_count >= 256_u32
      return true
    end
    min_iv = adaptive_mouse_interval_us(
      @pending_x, @pending_y, @pending_abs == 1_u8, @has_last_abs == 1_u8, @last_sent_x, @last_sent_y
    )
    if @last_move_sent_us == 0_u64
      true
    elsif now_us >= @last_move_sent_us
      (now_us - @last_move_sent_us) >= min_iv
    else
      true
    end
  end

  pub verified total def take_pending_move!(now_us: UInt64) -> out: MouseFlushMove
    ensures @has_pending_move == 0_u8 && @coalesced_count == 0_u32
    ensures out.has_move <= 1_u8 && out.absolute <= 1_u8

    if @has_pending_move == 0_u8
      @coalesced_count = 0_u32
      return MouseFlushMove.new(has_move: 0_u8, absolute: 0_u8, pad0: 0_u16, x: 0_i32, y: 0_i32)
    end
    mv = MouseFlushMove.new(has_move: 1_u8, absolute: @pending_abs, pad0: 0_u16, x: @pending_x, y: @pending_y)
    if @pending_abs == 1_u8
      @has_last_abs = 1_u8
      @last_sent_x = @pending_x
      @last_sent_y = @pending_y
    end
    @last_move_sent_us = now_us
    @has_pending_move = 0_u8
    @coalesced_count = 0_u32
    if @events_sent < UInt64::MAX
      @events_sent += 1_u64
    end
    mv
  end

  pub verified total def select_monitor!(requested_id: UInt8) -> chosen: UInt8
    ensures chosen == @selected_monitor && chosen < @monitor_count

    @selected_monitor = clamp_monitor_id(requested_id, @monitor_count)
    @selected_monitor
  end

  pub verified total def set_monitor_count!(count: UInt8)
    ensures (count >= 1_u8 && count <= 8_u8 ==> @monitor_count == count)
    ensures (count < 1_u8 ==> @monitor_count == 1_u8)
    ensures (count > 8_u8 ==> @monitor_count == 8_u8)

    mc = if count < 1_u8 then 1_u8 elsif count > 8_u8 then 8_u8 else count end
    @monitor_count = mc
    if @selected_monitor >= @monitor_count
      @selected_monitor = 0_u8
    end
  end

  pub verified total def update_stream_size!(w: UInt16, h: UInt16)
    @stream_w = if w < 64_u16 then 64_u16 elsif w > 7_680_u16 then 7_680_u16 else w end
    @stream_h = if h < 64_u16 then 64_u16 elsif h > 4_320_u16 then 4_320_u16 else h end
  end

  pub verified total def update_mouse_button!(button_idx: UInt8, pressed: Bool)
    requires button_idx < 8_u8

    mask: UInt8 = case button_idx
    when 0_u8 then 1_u8
    when 1_u8 then 2_u8
    when 2_u8 then 4_u8
    when 3_u8 then 8_u8
    when 4_u8 then 16_u8
    when 5_u8 then 32_u8
    when 6_u8 then 64_u8
    when _    then 128_u8
    end
    if pressed
      @mouse_buttons = @mouse_buttons | mask
    else
      @mouse_buttons = @mouse_buttons & (255_u8 ^ mask)
    end
  end

  pub verified total def update_modifiers!(mod_mask: UInt8, pressed: Bool)
    if pressed
      @modifiers = @modifiers | mod_mask
    else
      @modifiers = @modifiers & (255_u8 ^ mod_mask)
    end
  end

  pub verified total def set_stylus!(pressure_q15: Int32, tilt_x_q15: Int32, tilt_y_q15: Int32, in_range: Bool)
    @stylus_pressure_q15 = clamp_stylus_pressure_q15(pressure_q15)
    @stylus_tilt_x_q15 = clamp_stylus_tilt_q15(tilt_x_q15)
    @stylus_tilt_y_q15 = clamp_stylus_tilt_q15(tilt_y_q15)
    @stylus_in_range = if in_range then 1_u8 else 0_u8 end
  end
end
