# InfiniGPU Host — Formally Verified AIMD ABR, HPRS Frame Arbiter & Mouse Coalescer (100% no_alloc)
# Owns:    `AbrState`, `FrameArbiterState` (HPRS vs desktop override), `InputMouseCoalescer`.
# Flow:    stream_server/capture_bridge -> abr_arbiter -> bitrate/frame-source/coalesced-input decisions
# Failure: Pure verified state machines; all outputs strictly clamped to safe protocol ranges.
# Debug:   INFINIGPU_DEBUG=video|input; ABR changes surface via `GET /telemetry` & trace logs.

module InfiniGpuHostAbrArbiter
no_alloc

# ============================================================================
# Constants (exact parity with abr.rs, frame_arbiter.rs & server.rs)
# ============================================================================

pub const ABR_MIN_BITRATE_KBPS: UInt32 = 1_000_u32
pub const ABR_MAX_BITRATE_KBPS: UInt32 = 50_000_u32
pub const ABR_BASE_1080P_KBPS: UInt32 = 12_000_u32
pub const ABR_REF_PIXELS_1080P: UInt64 = 2_073_600_u64 # 1920 * 1080
pub const ABR_INCREASE_KBPS_PER_SEC: UInt32 = 250_u32
pub const ABR_CONGESTION_UNSENT_BYTES: UInt64 = 262_144_u64 # 256 KiB
pub const ABR_CONGESTION_RTT_US: UInt64 = 100_000_u64       # 100 ms
pub const VIEWER_DROP_QUEUE_BYTES: UInt64 = 524_288_u64     # 512 KiB
pub const HPRS_OVERRIDE_LEASE_MS: UInt64 = 10_000_u64       # 10 s crash-only watchdog
pub const HPRS_PERSISTENT_DESKTOP_SURFACE_ID: UInt64 = 0xFFFF_0001_u64
pub const HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP: UInt16 = 32_u16
pub const MAX_MONITORS: UInt8 = 8_u8

# ============================================================================
# 1. Formally Verified AIMD Bitrate Controller (`abr.rs`)
# ============================================================================

pub verified total def abr_clamp_kbps(kbps: UInt64, max_kbps: UInt64) -> res: UInt64
  requires max_kbps >= 1_000_u64 && max_kbps <= 50_000_u64
  ensures  res >= 1_000_u64 && res <= max_kbps

  if kbps < 1_000_u64
    1_000_u64
  elsif kbps > max_kbps
    max_kbps
  else
    kbps
  end
end

# Resolution-scaled initial bitrate anchored at 12000 kbps for 1920x1080 (exact integer rounding).
pub verified total def abr_initial_bitrate_kbps(width: UInt16, height: UInt16) -> res: UInt64
  requires width <= 7680_u16 && height <= 4320_u16
  ensures  res >= 1_000_u64 && res <= 50_000_u64
  ensures  (width == 0_u16 || height == 0_u16 ==> res == 12_000_u64)

  if width == 0_u16 || height == 0_u16
    return 12_000_u64
  end
  pixels = width.to_u64 * height.to_u64
  scaled = (12_000_u64 * pixels + 1_036_800_u64) / 2_073_600_u64
  if scaled < 1_000_u64
    1_000_u64
  elsif scaled > 50_000_u64
    50_000_u64
  else
    scaled
  end
end

# Resolution-aware upper cap: 2x initial bitrate clamped to [1000, 50000] (24 Mbps for 1080p, 50 Mbps for 4K).
pub verified total def abr_max_bitrate_kbps(width: UInt16, height: UInt16) -> res: UInt64
  requires width <= 7680_u16 && height <= 4320_u16
  ensures  res >= 1_000_u64 && res <= 50_000_u64

  init = abr_initial_bitrate_kbps(width, height)
  cap = init * 2_u64
  if cap < 1_000_u64
    1_000_u64
  elsif cap > 50_000_u64
    50_000_u64
  else
    cap
  end
end

# Applies an optional client-requested bitrate cap (`client_target_kbps > 0`) without violating [1000, max_kbps].
pub verified total def abr_apply_client_cap_kbps(
  desired_kbps: UInt64,
  client_target_kbps: UInt32,
  max_kbps: UInt64
) -> res: UInt64
  requires max_kbps >= 1_000_u64 && max_kbps <= 50_000_u64
  requires desired_kbps >= 1_000_u64 && desired_kbps <= max_kbps
  ensures  res >= 1_000_u64 && res <= max_kbps
  ensures  res <= desired_kbps
  ensures  (client_target_kbps == 0_u32 ==> res == desired_kbps)

  if client_target_kbps == 0_u32
    return desired_kbps
  end
  cap = abr_clamp_kbps(client_target_kbps.to_u64, max_kbps)
  if desired_kbps > cap
    cap
  else
    desired_kbps
  end
end

# 8% hysteresis prevents thrashing NVENC reconfigure on tiny ABR deltas.
pub verified total def abr_should_reconfigure?(applied_kbps: UInt32, desired_kbps: UInt32) -> res: Bool
  requires applied_kbps <= 50_000_u32 && desired_kbps <= 50_000_u32
  ensures  (desired_kbps == 0_u32 ==> !res)
  ensures  (desired_kbps > 0_u32 && applied_kbps == 0_u32 ==> res)

  if desired_kbps == 0_u32
    return false
  end
  if applied_kbps == 0_u32
    return true
  end
  diff = if applied_kbps >= desired_kbps
    applied_kbps - desired_kbps
  else
    desired_kbps - applied_kbps
  end
  diff * 100_u32 >= applied_kbps * 8_u32
end

pub verified total def abr_is_congested?(dropped_frames: UInt32, rtt_us: UInt64, unsent_bytes: UInt64) -> res: Bool
  ensures res == (dropped_frames > 0_u32 || unsent_bytes > 262_144_u64 || rtt_us > 100_000_u64)

  dropped_frames > 0_u32 || unsent_bytes > 262_144_u64 || rtt_us > 100_000_u64
end

pub verified total def should_drop_video_frame?(unsent_bytes: UInt64) -> res: Bool
  ensures res == (unsent_bytes >= 524_288_u64)

  unsent_bytes >= 524_288_u64
end

# Exact integer AIMD step (all UInt64, zero narrowing casts, exact LIA proof):
# - Congested -> round(current * 3 / 4) = (current * 3 + 2) / 4, clamped to [1000, max_kbps]
# - Healthy (unsent_bytes == 0) -> current + (250 * clamped_elapsed_ms) / 1000, clamped to [1000, max_kbps]
# - Moderate backlog (0 < unsent_bytes <= 256 KiB) -> hold steady
pub verified total def abr_step_kbps(
  current_kbps: UInt64,
  max_kbps: UInt64,
  dropped_frames: UInt32,
  rtt_us: UInt64,
  unsent_bytes: UInt64,
  elapsed_ms: UInt64
) -> res: UInt64
  requires max_kbps >= 1_000_u64 && max_kbps <= 50_000_u64
  requires current_kbps >= 1_000_u64 && current_kbps <= max_kbps
  ensures  res >= 1_000_u64 && res <= max_kbps
  ensures  (dropped_frames > 0_u32 ==> res <= current_kbps)
  ensures  (dropped_frames == 0_u32 && rtt_us <= 100_000_u64 && unsent_bytes == 0_u64 ==> res >= current_kbps)

  if dropped_frames > 0_u32 || unsent_bytes > 262_144_u64 || rtt_us > 100_000_u64
    reduced = (current_kbps * 3_u64 + 2_u64) / 4_u64
    abr_clamp_kbps(reduced, max_kbps)
  elsif unsent_bytes == 0_u64
    dt_ms = if elapsed_ms > 60_000_u64 then 60_000_u64 else elapsed_ms end
    inc = (dt_ms * 250_u64) / 1_000_u64
    cand = current_kbps + inc
    abr_clamp_kbps(cand, max_kbps)
  else
    current_kbps
  end
end

pub struct AbrState
  current_kbps: UInt64
  max_kbps: UInt64
  width: UInt16
  height: UInt16
  last_update_ms: UInt64

  invariant @max_kbps >= 1_000_u64 && @max_kbps <= 50_000_u64
  invariant @current_kbps >= 1_000_u64 && @current_kbps <= @max_kbps
  invariant @width <= 7680_u16 && @height <= 4320_u16
end

impl AbrState
  pub verified total def create(width: UInt16, height: UInt16, now_ms: UInt64) -> res: AbrState
    requires width <= 7680_u16 && height <= 4320_u16
    ensures  res.width == width && res.height == height && res.last_update_ms == now_ms

    init = abr_initial_bitrate_kbps(width, height)
    cap = abr_max_bitrate_kbps(width, height)
    cur = abr_clamp_kbps(init, cap)
    AbrState.new(
      current_kbps: cur,
      max_kbps: cap,
      width: width,
      height: height,
      last_update_ms: now_ms
    )
  end

  pub verified total def with_initial(kbps: UInt64, now_ms: UInt64) -> res: AbrState
    ensures res.max_kbps == 50_000_u64 && res.last_update_ms == now_ms

    clamped = abr_clamp_kbps(kbps, 50_000_u64)
    AbrState.new(
      current_kbps: clamped,
      max_kbps: 50_000_u64,
      width: 1920_u16,
      height: 1080_u16,
      last_update_ms: now_ms
    )
  end

  pub verified total def on_feedback_at!(
    dropped_frames: UInt32,
    rtt_us: UInt64,
    unsent_bytes: UInt64,
    now_ms: UInt64
  ) -> res: UInt64
    ensures res == @current_kbps
    ensures @last_update_ms == now_ms

    elapsed = if now_ms > @last_update_ms then now_ms - @last_update_ms else 0_u64 end
    @last_update_ms = now_ms
    @current_kbps = abr_step_kbps(@current_kbps, @max_kbps, dropped_frames, rtt_us, unsent_bytes, elapsed)
    @current_kbps
  end

  pub verified total def on_resize!(new_w: UInt16, new_h: UInt16)
    requires new_w <= 7680_u16 && new_h <= 4320_u16
    ensures  (new_w > 0_u16 && new_h > 0_u16 ==> @width == new_w && @height == new_h)

    return if new_w == 0_u16 || new_h == 0_u16 || (new_w == @width && new_h == @height)
    new_max = abr_max_bitrate_kbps(new_w, new_h)
    new_init = abr_initial_bitrate_kbps(new_w, new_h)
    @max_kbps = new_max
    @current_kbps = abr_clamp_kbps(new_init, new_max)
    @width = new_w
    @height = new_h
  end
end

# ============================================================================
# 2. Pixel Format & Frame Source Arbiter State Machine (`frame_arbiter.rs`)
# ============================================================================

pub enum FramePixelFormat = Bgra | Rgba

# Maps VkFormat (37..=43 = R8G8B8A8_UNORM..SRGB -> Rgba, else Bgra)
pub verified total def vk_format_is_rgba?(vk_format: Int32) -> res: Bool
  ensures res == (vk_format >= 37_i32 && vk_format <= 43_i32)

  vk_format >= 37_i32 && vk_format <= 43_i32
end

pub total def pixel_format_from_vk(vk_format: Int32) -> FramePixelFormat
  if vk_format_is_rgba?(vk_format) then FramePixelFormat::Rgba else FramePixelFormat::Bgra end
end

# Verified HPRS persistent desktop predicates & saturating lease expiry (RFC-0003 HOST-05/HOST-09)
pub verified total def hprs_is_persistent_desktop?(surface_id: UInt64, flags: UInt16) -> res: Bool
  ensures res == (surface_id == 0xFFFF_0001_u64 && (flags & 32_u16) != 0_u16)

  surface_id == 0xFFFF_0001_u64 && (flags & 32_u16) != 0_u16
end

pub verified total def hprs_lease_valid?(
  hprs_active: Bool,
  persistent: Bool,
  now_ms: UInt64,
  expires_ms: UInt64
) -> res: Bool
  ensures res == (hprs_active && (persistent || now_ms < expires_ms))
  ensures (hprs_active && persistent ==> res)
  ensures (!hprs_active ==> !res)

  hprs_active && (persistent || now_ms < expires_ms)
end

pub verified total def hprs_lease_expiry_ms(now_ms: UInt64, persistent: Bool) -> res: UInt64
  ensures persistent ==> res == UInt64::MAX
  ensures !persistent ==> (res >= now_ms && res - now_ms <= 10_000_u64)

  if persistent
    UInt64::MAX
  elsif now_ms <= UInt64::MAX - HPRS_OVERRIDE_LEASE_MS
    now_ms + HPRS_OVERRIDE_LEASE_MS
  else
    UInt64::MAX
  end
end

# Pure deterministic HPRS vs Desktop Frame Source Arbiter (monotonic ms clock)
pub struct FrameArbiterState
  has_desktop: Bool
  desktop_width: UInt16
  desktop_height: UInt16
  hprs_active: Bool
  hprs_persistent: Bool
  hprs_surface_hi: UInt64
  hprs_surface_lo: UInt64
  hprs_expires_ms: UInt64
  generation: UInt64
  force_idr_epoch: UInt64
end

#[repr(C)]
pub struct ArbiterPushResult
  published_to_viewers: Bool
  request_idr: Bool
  released_hprs: Bool
end

impl FrameArbiterState
  pub verified total def empty -> res: FrameArbiterState
    ensures !res.has_desktop && !res.hprs_active && !res.hprs_persistent && res.generation == 0_u64

    FrameArbiterState.new(
      has_desktop: false,
      desktop_width: 0_u16,
      desktop_height: 0_u16,
      hprs_active: false,
      hprs_persistent: false,
      hprs_surface_hi: 0_u64,
      hprs_surface_lo: 0_u64,
      hprs_expires_ms: 0_u64,
      generation: 0_u64,
      force_idr_epoch: 0_u64
    )
  end

  pub verified total def hprs_override_active?(now_ms: UInt64) -> res: Bool
    ensures res == (@hprs_active && (@hprs_persistent || now_ms < @hprs_expires_ms))

    hprs_lease_valid?(@hprs_active, @hprs_persistent, now_ms, @hprs_expires_ms)
  end

  pub verified total def should_skip_desktop_capture?(now_ms: UInt64) -> res: Bool
    ensures res == (@has_desktop && @hprs_active && (@hprs_persistent || now_ms < @hprs_expires_ms))

    @has_desktop && hprs_lease_valid?(@hprs_active, @hprs_persistent, now_ms, @hprs_expires_ms)
  end

  pub def push_desktop!(width: UInt16, height: UInt16, now_ms: UInt64) -> ArbiterPushResult
    mut req_idr = false
    mut rel_hprs = false
    if @hprs_active && !@hprs_persistent && now_ms >= @hprs_expires_ms
      @hprs_active = false
      req_idr = true
      rel_hprs = true
      @force_idr_epoch += 1_u64
    end
    @has_desktop = true
    @desktop_width = width
    @desktop_height = height
    pub_v = !hprs_override_active?(now_ms)
    if pub_v
      @generation += 1_u64
    end
    ArbiterPushResult.new(published_to_viewers: pub_v, request_idr: req_idr, released_hprs: rel_hprs)
  end

  pub def push_hprs_persistent!(surf_hi: UInt64, surf_lo: UInt64, now_ms: UInt64, persistent: Bool) -> ArbiterPushResult
    switched = !@hprs_active || @hprs_surface_hi != surf_hi || @hprs_surface_lo != surf_lo || (!@hprs_persistent && now_ms >= @hprs_expires_ms)
    @hprs_active = true
    @hprs_persistent = persistent
    @hprs_surface_hi = surf_hi
    @hprs_surface_lo = surf_lo
    @hprs_expires_ms = hprs_lease_expiry_ms(now_ms, persistent)
    @generation += 1_u64
    if switched
      @force_idr_epoch += 1_u64
    end
    ArbiterPushResult.new(published_to_viewers: true, request_idr: switched, released_hprs: false)
  end

  pub def push_hprs!(surf_hi: UInt64, surf_lo: UInt64, now_ms: UInt64) -> ArbiterPushResult
    self.push_hprs_persistent!(surf_hi, surf_lo, now_ms, false)
  end

  pub def release_hprs!(match_surface: Bool, surf_hi: UInt64, surf_lo: UInt64) -> ArbiterPushResult
    if !@hprs_active
      return ArbiterPushResult.new(published_to_viewers: false, request_idr: false, released_hprs: false)
    end
    if match_surface && (@hprs_surface_hi != surf_hi || @hprs_surface_lo != surf_lo)
      return ArbiterPushResult.new(published_to_viewers: false, request_idr: false, released_hprs: false)
    end
    @hprs_active = false
    @hprs_persistent = false
    @force_idr_epoch += 1_u64
    if @has_desktop
      @generation += 1_u64
    end
    ArbiterPushResult.new(published_to_viewers: @has_desktop, request_idr: true, released_hprs: true)
  end

  pub def check_expiry!(now_ms: UInt64) -> ArbiterPushResult
    if @hprs_active && !@hprs_persistent && now_ms >= @hprs_expires_ms
      release_hprs!(false, 0_u64, 0_u64)
    else
      ArbiterPushResult.new(published_to_viewers: false, request_idr: false, released_hprs: false)
    end
  end
end

# ============================================================================
# 3. Cursor, Monitor Selection & Mouse-Move Coalescer (`infinigpu-ops` #3)
# ============================================================================

pub verified total def clamp_display_selection(requested_id: UInt8, monitor_count: UInt8) -> res: UInt8
  requires monitor_count >= 1_u8 && monitor_count <= 8_u8
  ensures  res < monitor_count
  ensures  (requested_id < monitor_count ==> res == requested_id)

  if requested_id < monitor_count
    requested_id
  else
    0_u8
  end
end

pub verified total def clamp_negotiated_width(raw_w: UInt16) -> res: UInt16
  ensures res >= 64_u16 && res <= 3840_u16 && (res % 2_u16) == 0_u16

  c = if raw_w < 64_u16 then 64_u16 elsif raw_w > 3840_u16 then 3840_u16 else raw_w end
  c - (c % 2_u16)
end

pub verified total def clamp_negotiated_height(raw_h: UInt16) -> res: UInt16
  ensures res >= 64_u16 && res <= 2160_u16 && (res % 2_u16) == 0_u16

  c = if raw_h < 64_u16 then 64_u16 elsif raw_h > 2160_u16 then 2160_u16 else raw_h end
  c - (c % 2_u16)
end

# Coalesces consecutive MouseMove events (both absolute latest-wins and relative delta sum)
# so high-rate mice never stall D-Bus / HyperionCtl queues.
pub struct InputMouseCoalescer
  has_pending: Bool
  is_absolute: Bool
  abs_x: Int32
  abs_y: Int32
  rel_dx: Int32
  rel_dy: Int32
  coalesced_count: UInt32

  invariant @rel_dx >= -32_767_i32 && @rel_dx <= 32_767_i32
  invariant @rel_dy >= -32_767_i32 && @rel_dy <= 32_767_i32
  invariant @coalesced_count <= 256_u32
end

impl InputMouseCoalescer
  pub verified total def empty -> res: InputMouseCoalescer
    ensures !res.has_pending && res.coalesced_count == 0_u32

    InputMouseCoalescer.new(
      has_pending: false,
      is_absolute: true,
      abs_x: 0_i32,
      abs_y: 0_i32,
      rel_dx: 0_i32,
      rel_dy: 0_i32,
      coalesced_count: 0_u32
    )
  end

  pub verified total def push_absolute!(x: Int32, y: Int32) -> must_flush: Bool
    ensures @has_pending && @is_absolute && @abs_x == x && @abs_y == y
    ensures (old(@coalesced_count) == 256_u32 ==> must_flush)

    @has_pending = true
    @is_absolute = true
    @abs_x = x
    @abs_y = y
    if @coalesced_count < 256_u32
      @coalesced_count += 1_u32
    end
    @coalesced_count == 256_u32
  end

  pub verified total def push_relative!(dx: Int32, dy: Int32) -> must_flush: Bool
    requires dx >= -4096_i32 && dx <= 4096_i32
    requires dy >= -4096_i32 && dy <= 4096_i32
    ensures  @has_pending && !@is_absolute
    ensures  (old(@coalesced_count) == 256_u32 ==> must_flush)

    @has_pending = true
    @is_absolute = false
    nx = @rel_dx + dx
    @rel_dx = if nx < -32_767_i32 then -32_767_i32 elsif nx > 32_767_i32 then 32_767_i32 else nx end
    ny = @rel_dy + dy
    @rel_dy = if ny < -32_767_i32 then -32_767_i32 elsif ny > 32_767_i32 then 32_767_i32 else ny end
    if @coalesced_count < 256_u32
      @coalesced_count += 1_u32
    end
    @coalesced_count == 256_u32
  end

  pub verified total def clear!
    ensures !@has_pending && @rel_dx == 0_i32 && @rel_dy == 0_i32 && @coalesced_count == 0_u32

    @has_pending = false
    @rel_dx = 0_i32
    @rel_dy = 0_i32
    @coalesced_count = 0_u32
  end
end

# Verified multi-step AIMD trajectory (`invariant` + `decreases`):
# Proves iterative feedback steps stay strictly in `[1000, max_kbps]` and never increase under drops.
pub verified total def abr_trajectory_kbps(
  init_kbps: UInt64,
  max_kbps: UInt64,
  dropped_frames: UInt32,
  rtt_us: UInt64,
  unsent_bytes: UInt64,
  elapsed_ms: UInt64,
  steps: UInt32
) -> res: UInt64
  requires max_kbps >= 1_000_u64 && max_kbps <= 50_000_u64
  requires init_kbps >= 1_000_u64 && init_kbps <= max_kbps
  requires steps <= 64_u32
  ensures  res >= 1_000_u64 && res <= max_kbps
  ensures  (dropped_frames > 0_u32 ==> res <= init_kbps)

  mut cur: UInt64 = init_kbps
  mut i: UInt32 = 0_u32
  while i < steps
    invariant i <= steps
    invariant cur >= 1_000_u64 && cur <= max_kbps
    invariant (dropped_frames > 0_u32 ==> cur <= init_kbps)
    decreases steps - i

    cur = abr_step_kbps(cur, max_kbps, dropped_frames, rtt_us, unsent_bytes, elapsed_ms)
    i += 1_u32
  end
  cur
end

# Verified iterative AIMD additive-increase ramp (+250 kbps/sec clamped to [1000, max_kbps]).
pub verified total def abr_simulate_healthy_ramp(
  start_kbps: UInt64,
  max_kbps: UInt64,
  seconds: UInt32
) -> res: UInt64
  requires max_kbps >= 1_000_u64 && max_kbps <= 50_000_u64
  requires start_kbps >= 1_000_u64 && start_kbps <= max_kbps
  requires seconds <= 60_u32
  ensures  res >= start_kbps && res <= max_kbps

  mut cur: UInt64 = start_kbps
  mut s: UInt32 = 0_u32
  while s < seconds
    invariant s <= seconds
    invariant cur >= start_kbps && cur <= max_kbps
    decreases seconds - s

    cur = abr_step_kbps(cur, max_kbps, 0_u32, 10_000_u64, 0_u64, 1_000_u64)
    s = s + 1_u32
  end
  cur
end

# Verified iterative AIMD congestion multiplicative backoff (*3/4 clamped to [1000, max_kbps]).
pub verified total def abr_simulate_congestion_backoff(
  start_kbps: UInt64,
  max_kbps: UInt64,
  events: UInt32
) -> res: UInt64
  requires max_kbps >= 1_000_u64 && max_kbps <= 50_000_u64
  requires start_kbps >= 1_000_u64 && start_kbps <= max_kbps
  requires events <= 32_u32
  ensures  res >= 1_000_u64 && res <= start_kbps

  mut cur: UInt64 = start_kbps
  mut e: UInt32 = 0_u32
  while e < events
    invariant e <= events
    invariant cur >= 1_000_u64 && cur <= start_kbps && cur <= max_kbps
    decreases events - e

    cur = abr_step_kbps(cur, max_kbps, 1_u32, 120_000_u64, 0_u64, 100_u64)
    e = e + 1_u32
  end
  cur
end
