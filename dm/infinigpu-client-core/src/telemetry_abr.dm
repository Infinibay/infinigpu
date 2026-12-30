# InfiniGPU Client Core — ABR BitrateFeedback, RTT/EWMA Telemetry & Backoff (100% no_alloc)
# Owns:    7/8+1/8 integer EWMA smoothing, 500ms BitrateFeedback scheduler, HUD FPS/bitrate, reconnect backoff
# Flow:    Frame/RTT samples -> ClientTelemetryState -> bounded HUD metrics & periodic ClientAbrFeedbackSample
# Failure: Total/infallible; elapsed_ms == 0 returns 0 (zero div-by-zero), backoff caps cleanly at 5000 ms
# Debug:   Inspect live HUD metrics (fps_x10, bitrate_kbps, rtt_us_ewma) and `dm verify src/telemetry_abr.dm`
#
# Exact parity with `infinigpu/crates/infinigpu-client/src/{stats.rs, session.rs}`:
#   - Overflow-free 7/8 + 1/8 EWMA smoothing for RTT and encode latency
#   - 500 ms `BitrateFeedback` emission scheduler with saturating dropped-frame delta
#   - Zero-division-safe integer HUD FPS (`fps_x10`) and throughput (`bitrate_kbps`)
#   - Exponential reconnect backoff (`250 ms` -> `500 ms` -> ... -> `5000 ms` cap)

module InfiniGpuClientTelemetryAbr
no_alloc

pub const FEEDBACK_INTERVAL_MS: UInt64 = 500_u64
pub const MAX_EWMA_RTT_US: UInt64 = 10_000_000_u64    # 10s cap
pub const MAX_EWMA_ENCODE_US: UInt64 = 1_000_000_u64  # 1s cap
pub const MAX_TARGET_BITRATE_KBPS: UInt32 = 250_000_u32
pub const INITIAL_RECONNECT_BACKOFF_MS: UInt64 = 250_u64
pub const MAX_RECONNECT_BACKOFF_MS: UInt64 = 5_000_u64

# ============================================================================
# Formally Verified EWMA, HUD Rate & Reconnect Backoff Kernels
# ============================================================================

# Overflow-safe 7/8 + 1/8 integer EWMA update, strictly preserving `[0, cap]`.
pub verified total def ewma_update_u64(prev: UInt64, sample: UInt64, cap: UInt64, has_prev: Bool) -> res: UInt64
  requires cap >= 1_u64 && cap <= 10_000_000_u64
  requires prev <= cap
  ensures  res <= cap
  ensures  (!has_prev && sample <= cap ==> res == sample)

  clamped = if sample > cap then cap else sample end
  if !has_prev
    clamped
  else
    (prev * 7_u64 + clamped) / 8_u64
  end
end

# Exponential reconnect backoff matching Rust `session.rs:483` (`(backoff * 2).min(5000)`).
pub verified total def next_reconnect_backoff_ms(cur_ms: UInt64) -> res: UInt64
  requires cur_ms >= 250_u64 && cur_ms <= 5_000_u64
  ensures  res >= cur_ms && res <= 5_000_u64
  ensures  (cur_ms <= 2_500_u64 ==> res == cur_ms * 2_u64)
  ensures  (cur_ms > 2_500_u64 ==> res == 5_000_u64)

  doubled = cur_ms * 2_u64
  if doubled > 5_000_u64 then 5_000_u64 else doubled end
end

# Zero-division-safe live FPS * 10 for client HUD (`live_fps_x10` in `session.rs:62`).
pub verified total def compute_fps_x10(frames: UInt64, elapsed_ms: UInt64) -> res: UInt64
  requires frames <= 1_000_000_u64
  ensures  res <= 10_000_u64
  ensures  (elapsed_ms == 0_u64 ==> res == 0_u64)

  if elapsed_ms == 0_u64 || frames == 0_u64
    return 0_u64
  end
  # frames * 10_000 / elapsed_ms <= 10_000_000_000 (fits cleanly in UInt64)
  raw = (frames * 10_000_u64) / elapsed_ms
  if raw > 10_000_u64
    10_000_u64
  else
    raw
  end
end

# Zero-division-safe measured stream bitrate in kbps: `(bytes * 8) / elapsed_ms`.
pub verified total def compute_measured_bitrate_kbps(total_bytes: UInt64, elapsed_ms: UInt64) -> res: UInt64
  requires total_bytes <= 1_000_000_000_000_u64
  ensures  res <= 1_000_000_u64
  ensures  (elapsed_ms == 0_u64 ==> res == 0_u64)

  if elapsed_ms == 0_u64 || total_bytes == 0_u64
    return 0_u64
  end
  raw = (total_bytes * 8_u64) / elapsed_ms
  if raw > 1_000_000_u64
    1_000_000_u64
  else
    raw
  end
end

# ============================================================================
# Formally Verified Client Telemetry & BitrateFeedback Scheduler State
# ============================================================================

#[repr(C)]
pub struct ClientAbrFeedbackSample
  due: UInt8
  pad0: UInt8
  pad1: UInt8
  pad2: UInt8
  target_kbps: UInt32
  dropped_delta: UInt32
  pad3: UInt32
  rtt_us: UInt64
end

#[repr(C)]
pub struct ClientTelemetryState
  frames_received: UInt64
  keyframes: UInt64
  invalid_frames: UInt64
  total_bytes: UInt64
  last_feedback_dropped: UInt64
  last_feedback_ms: UInt64
  encode_us_ewma: UInt64
  rtt_us_ewma: UInt64
  min_rtt_us: UInt64
  max_rtt_us: UInt64
  latest_rtt_us: UInt64
  pings_sent: UInt64
  pongs_received: UInt64
  backoff_ms: UInt64
  target_bitrate_kbps: UInt32
  reconnects: UInt32
  has_encode_sample: UInt8
  has_rtt_sample: UInt8
  pad0: UInt16
  pad1: UInt32

  invariant @encode_us_ewma <= 1_000_000_u64
  invariant @rtt_us_ewma <= 10_000_000_u64
  invariant @latest_rtt_us <= 10_000_000_u64
  invariant @target_bitrate_kbps <= 250_000_u32
  invariant @backoff_ms >= 250_u64 && @backoff_ms <= 5_000_u64
  invariant @has_encode_sample <= 1_u8 && @has_rtt_sample <= 1_u8
end

impl ClientTelemetryState
  pub verified total def create(now_ms: UInt64) -> res: ClientTelemetryState
    ensures res.frames_received == 0_u64 && res.backoff_ms == 250_u64
    ensures res.last_feedback_ms == now_ms

    ClientTelemetryState.new(
      frames_received: 0_u64,
      keyframes: 0_u64,
      invalid_frames: 0_u64,
      total_bytes: 0_u64,
      last_feedback_dropped: 0_u64,
      last_feedback_ms: now_ms,
      encode_us_ewma: 0_u64,
      rtt_us_ewma: 0_u64,
      min_rtt_us: 0_u64,
      max_rtt_us: 0_u64,
      latest_rtt_us: 0_u64,
      pings_sent: 0_u64,
      pongs_received: 0_u64,
      backoff_ms: 250_u64,
      target_bitrate_kbps: 0_u32,
      reconnects: 0_u32,
      has_encode_sample: 0_u8,
      has_rtt_sample: 0_u8,
      pad0: 0_u16,
      pad1: 0_u32
    )
  end

  pub verified total def set_target_bitrate_kbps!(kbps: UInt32)
    ensures (kbps <= 250_000_u32 ==> @target_bitrate_kbps == kbps)
    ensures (kbps > 250_000_u32 ==> @target_bitrate_kbps == 250_000_u32)

    @target_bitrate_kbps = if kbps > 250_000_u32 then 250_000_u32 else kbps end
  end

  pub verified total def record_frame!(payload_bytes: UInt64, encode_us: UInt32, is_keyframe: Bool, is_valid: Bool)
    ensures @has_encode_sample == 1_u8

    if @frames_received < UInt64::MAX
      @frames_received += 1_u64
    end
    if is_keyframe && @keyframes < UInt64::MAX
      @keyframes += 1_u64
    end
    if !is_valid && @invalid_frames < UInt64::MAX
      @invalid_frames += 1_u64
    end
    if payload_bytes <= UInt64::MAX - @total_bytes
      @total_bytes += payload_bytes
    else
      @total_bytes = UInt64::MAX
    end
    @encode_us_ewma = ewma_update_u64(@encode_us_ewma, encode_us.to_u64, 1_000_000_u64, @has_encode_sample == 1_u8)
    @has_encode_sample = 1_u8
  end

  pub verified total def record_ping_sent!
    if @pings_sent < UInt64::MAX
      @pings_sent += 1_u64
    end
  end

  pub verified total def record_rtt!(rtt_us: UInt64)
    ensures @has_rtt_sample == 1_u8

    clamped = if rtt_us > 10_000_000_u64 then 10_000_000_u64 else rtt_us end
    if @pongs_received < UInt64::MAX
      @pongs_received += 1_u64
    end
    if @has_rtt_sample == 0_u8
      @min_rtt_us = clamped
      @max_rtt_us = clamped
    else
      if clamped < @min_rtt_us
        @min_rtt_us = clamped
      end
      if clamped > @max_rtt_us
        @max_rtt_us = clamped
      end
    end
    @latest_rtt_us = clamped
    @rtt_us_ewma = ewma_update_u64(@rtt_us_ewma, clamped, 10_000_000_u64, @has_rtt_sample == 1_u8)
    @has_rtt_sample = 1_u8
  end

  # Emits a `BitrateFeedback` sample every >= 500 ms (exact parity with `session.rs:686-698`).
  pub verified total def poll_bitrate_feedback!(now_ms: UInt64, total_dropped: UInt64) -> sample: ClientAbrFeedbackSample
    ensures sample.due <= 1_u8
    ensures sample.rtt_us <= 10_000_000_u64

    if now_ms >= @last_feedback_ms && (now_ms - @last_feedback_ms) >= 500_u64
      delta_u64 = if total_dropped >= @last_feedback_dropped
        total_dropped - @last_feedback_dropped
      else
        0_u64
      end
      delta_u32 = if delta_u64 > 4_294_967_295_u64 then 4_294_967_295_u32 else delta_u64.to_u32 end
      @last_feedback_dropped = total_dropped
      @last_feedback_ms = now_ms
      ClientAbrFeedbackSample.new(
        due: 1_u8,
        pad0: 0_u8,
        pad1: 0_u8,
        pad2: 0_u8,
        target_kbps: @target_bitrate_kbps,
        dropped_delta: delta_u32,
        pad3: 0_u32,
        rtt_us: @latest_rtt_us
      )
    else
      ClientAbrFeedbackSample.new(
        due: 0_u8,
        pad0: 0_u8,
        pad1: 0_u8,
        pad2: 0_u8,
        target_kbps: 0_u32,
        dropped_delta: 0_u32,
        pad3: 0_u32,
        rtt_us: 0_u64
      )
    end
  end

  pub verified total def record_reconnect_attempt! -> wait_ms: UInt64
    ensures wait_ms >= 250_u64 && wait_ms <= 5_000_u64

    wait_now = @backoff_ms
    @backoff_ms = next_reconnect_backoff_ms(@backoff_ms)
    if @reconnects < UInt32::MAX
      @reconnects += 1_u32
    end
    wait_now
  end

  pub verified total def reset_backoff!
    ensures @backoff_ms == 250_u64

    @backoff_ms = 250_u64
  end
end
