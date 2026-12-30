# InfiniGPU Client Core — Zero-PII End-to-End Audio Self-Test & Stream Probe (`--audio-probe`)
# Owns:    Formally verified audio framing/duration/health contracts, streaming Zero-PII AudioProbeAnalyzer,
#          real AudioPlayoutController simulation, and deterministic 440 Hz synthetic loopback self-test.
# Flow:    headless_diag -> AudioProbeAnalyzer.ingest_payload! -> Zero-PII numeric metrics (ZERO samples retained)
# Failure: Bounded overflow-free arithmetic; classifies ok / idle_silence / degraded / corrupt without failing video.
# Debug:   Run `infinigpu-client-core --self-test` or `--headless-diag --audio-probe --audio-window-ms 800 ...`.

module InfiniGpuClientHeadlessDiagAudio

import std.core.endian as endian
import std.math as math

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages

import media_devices as mdev

pub const DIAG_DEFAULT_AUDIO_WINDOW_MS: Int64 = 900
pub const DIAG_MIN_AUDIO_WINDOW_MS: Int64 = 200
pub const DIAG_MAX_AUDIO_WINDOW_MS: Int64 = 5_000

pub const AUDIO_HEALTH_OK: UInt8 = 0_u8
pub const AUDIO_HEALTH_IDLE_SILENCE: UInt8 = 1_u8
pub const AUDIO_HEALTH_DEGRADED: UInt8 = 2_u8
pub const AUDIO_HEALTH_CORRUPT: UInt8 = 3_u8

const TWO_PI: Float64 = 6.28318530717958647692
const PCM_FULL_SCALE: Float64 = 32768.0
const SILENCE_FLOOR_DBFS: Float64 = -120.0

# ============================================================================
# Formally Verified Audio Window, Alignment, Step, Duration & Health Contracts
# ============================================================================

# Diagnostic audio sampling window is clamped to `[200, 5000]` ms (default `900` ms when `<= 0`).
pub verified total def diag_clamp_audio_window_ms(ms: Int64) -> res: Int64
  ensures res >= 200 && res <= 5_000
  ensures (ms <= 0 ==> res == 900)
  ensures (ms >= 200 && ms <= 5_000 ==> res == ms)
  ensures (ms > 0 && ms < 200 ==> res == 200)
  ensures (ms > 5_000 ==> res == 5_000)

  if ms <= 0
    900
  else
    if ms < 200
      200
    else
      if ms > 5_000
        5_000
      else
        ms
      end
    end
  end
end

# PCM S16LE byte-length frame alignment predicate: requires `1..=8` channels and exact `channels * 2` multiple.
pub verified total def audio_pcm_frame_aligned?(byte_len: UInt64, channels: UInt8) -> res: Bool
  ensures (channels < 1_u8 || channels > 8_u8 ==> !res)
  ensures (channels == 1_u8 ==> res == ((byte_len % 2_u64) == 0_u64))
  ensures (channels == 2_u8 ==> res == ((byte_len % 4_u64) == 0_u64))
  ensures (channels == 3_u8 ==> res == ((byte_len % 6_u64) == 0_u64))
  ensures (channels == 4_u8 ==> res == ((byte_len % 8_u64) == 0_u64))
  ensures (channels == 5_u8 ==> res == ((byte_len % 10_u64) == 0_u64))
  ensures (channels == 6_u8 ==> res == ((byte_len % 12_u64) == 0_u64))
  ensures (channels == 7_u8 ==> res == ((byte_len % 14_u64) == 0_u64))
  ensures (channels == 8_u8 ==> res == ((byte_len % 16_u64) == 0_u64))

  if channels == 1_u8
    (byte_len % 2_u64) == 0_u64
  else
    if channels == 2_u8
      (byte_len % 4_u64) == 0_u64
    else
      if channels == 3_u8
        (byte_len % 6_u64) == 0_u64
      else
        if channels == 4_u8
          (byte_len % 8_u64) == 0_u64
        else
          if channels == 5_u8
            (byte_len % 10_u64) == 0_u64
          else
            if channels == 6_u8
              (byte_len % 12_u64) == 0_u64
            else
              if channels == 7_u8
                (byte_len % 14_u64) == 0_u64
              else
                if channels == 8_u8
                  (byte_len % 16_u64) == 0_u64
                else
                  false
                end
              end
            end
          end
        end
      end
    end
  end
end

# Overflow-safe absolute PCM sample delta `|curr - prev|` in `0..=65535` (widened via Int32).
pub verified total def audio_sample_step_abs(prev: Int16, curr: Int16) -> res: UInt32
  ensures res <= 65_535_u32
  ensures (prev == curr ==> res == 0_u32)

  p = prev.to_i32
  c = curr.to_i32
  if c == p
    0_u32
  else
    diff = if c > p then c - p else p - c end
    raw = diff.to_u32
    if raw > 65_535_u32
      65_535_u32
    else
      raw
    end
  end
end

# Exact overflow-free PCM S16LE packet duration in microseconds: `(frames * 1_000_000) / sample_rate`.
pub verified total def audio_packet_duration_us(
  byte_len: UInt64,
  sample_rate: UInt32,
  channels: UInt8
) -> res: UInt64
  requires sample_rate >= 8_000_u32 && sample_rate <= 192_000_u32
  requires channels >= 1_u8 && channels <= 8_u8
  requires byte_len <= 1_048_576_u64
  ensures  res <= 65_536_000_u64
  ensures  (byte_len == 0_u64 ==> res == 0_u64)

  if byte_len == 0_u64
    0_u64
  else
    stride = channels.to_u64 * 2_u64
    frames = byte_len / stride
    dur = (frames * 1_000_000_u64) / sample_rate.to_u64
    if dur > 65_536_000_u64
      65_536_000_u64
    else
      dur
    end
  end
end

# Closed-vocabulary audio stream health classifier:
#   0 = "ok"           (packets >= 1 and zero decode/align/ts/gap/discontinuity/underrun faults)
#   1 = "idle_silence" (packets == 0 and no corrupt decode/alignment/ts/discontinuity faults)
#   2 = "degraded"     (gap_events > 0 || discontinuity_events in 1..2 || playout_underruns > 0)
#   3 = "corrupt"      (decode_errors > 0 || alignment_errors > 0 || ts_regressions > 0 || discontinuity_events >= 3)
pub verified total def audio_classify_health(
  packets: UInt64,
  decode_errors: UInt64,
  alignment_errors: UInt64,
  ts_regressions: UInt64,
  gap_events: UInt64,
  discontinuity_events: UInt64,
  playout_underruns: UInt64,
  has_non_zero_audio: Bool
) -> res: UInt8
  ensures res <= 3_u8
  ensures (decode_errors > 0_u64 || alignment_errors > 0_u64 || ts_regressions > 0_u64 || discontinuity_events >= 3_u64 ==> res == 3_u8)
  ensures (decode_errors == 0_u64 && alignment_errors == 0_u64 && ts_regressions == 0_u64 && discontinuity_events < 3_u64 && packets == 0_u64 ==> res == 1_u8)
  ensures (packets >= 1_u64 && decode_errors == 0_u64 && alignment_errors == 0_u64 && ts_regressions == 0_u64 && discontinuity_events < 3_u64 && (gap_events > 0_u64 || discontinuity_events > 0_u64 || playout_underruns > 0_u64) ==> res == 2_u8)
  ensures (packets >= 1_u64 && decode_errors == 0_u64 && alignment_errors == 0_u64 && ts_regressions == 0_u64 && gap_events == 0_u64 && discontinuity_events == 0_u64 && playout_underruns == 0_u64 ==> res == 0_u8)

  if decode_errors > 0_u64 || alignment_errors > 0_u64 || ts_regressions > 0_u64 || discontinuity_events >= 3_u64
    3_u8
  else
    if packets == 0_u64
      1_u8
    else
      if gap_events > 0_u64 || discontinuity_events > 0_u64 || playout_underruns > 0_u64
        2_u8
      else
        if has_non_zero_audio
          0_u8
        else
          0_u8
        end
      end
    end
  end
end

pub def audio_health_status_str(code: UInt8) -> StrView
  if code == AUDIO_HEALTH_OK
    "ok"
  elsif code == AUDIO_HEALTH_IDLE_SILENCE
    "idle_silence"
  elsif code == AUDIO_HEALTH_DEGRADED
    "degraded"
  else
    "corrupt"
  end
end

# ============================================================================
# Streaming Zero-PII Audio Probe Analyzer (NEVER Buffers or Retains Samples)
# ============================================================================

def read_le_i16(b: Bytes, off: UInt64) -> Int16
  u = endian.read_le_u16(b, off).to_i32
  if u >= 32_768_i32
    (u - 65_536_i32).to_i16
  else
    u.to_i16
  end
end

def write_le_i16!(mut out: Array[UInt8], s: Int16)
  v = s.to_i32
  u = if v < 0_i32 then (v + 65_536_i32).to_u16 else v.to_u16 end
  b = endian.write_le_u16(u)
  out.push!(b[0])
  out.push!(b[1])
end

def audio_codec_str(c: frame.AudioCodec) -> StrView
  match c
  when frame.AudioCodec::PcmS16Le then "pcm_s16le"
  when frame.AudioCodec::Opus     then "opus"
  end
end

pub struct AudioProbeAnalyzer
  packets: UInt64
  bytes_total: UInt64
  samples_total: UInt64
  codec: String
  sample_rate: UInt32
  channels: UInt8
  decode_errors: UInt64
  alignment_errors: UInt64
  format_changes: UInt64
  ts_regressions: UInt64
  gap_events: UInt64
  max_gap_ms: UInt64
  discontinuity_events: UInt64
  boundary_max_step: UInt32
  intra_max_step: UInt32
  clipped_samples: UInt64
  peak_abs: UInt32
  non_zero_samples: UInt64
  rms_sum_sq: Float64
  zero_crossings_pos: UInt64
  active_frames: UInt64
  playout: mdev.AudioPlayoutController
  playout_started_ns: Int64
  playout_consumed_frames: UInt64
  first_recv_ns: Option[Int64]
  last_ts_us: Option[UInt64]
  last_recv_ns: Option[Int64]
  last_pkt_dur_us: UInt64
  has_prev_sample: Bool
  prev_l: Int16
  prev_r: Int16
  prev_l_sign_pos: Bool
end

impl AudioProbeAnalyzer
  pub def create -> AudioProbeAnalyzer
    AudioProbeAnalyzer.new(
      packets: 0_u64,
      bytes_total: 0_u64,
      samples_total: 0_u64,
      codec: "none".to_string,
      sample_rate: 0_u32,
      channels: 0_u8,
      decode_errors: 0_u64,
      alignment_errors: 0_u64,
      format_changes: 0_u64,
      ts_regressions: 0_u64,
      gap_events: 0_u64,
      max_gap_ms: 0_u64,
      discontinuity_events: 0_u64,
      boundary_max_step: 0_u32,
      intra_max_step: 0_u32,
      clipped_samples: 0_u64,
      peak_abs: 0_u32,
      non_zero_samples: 0_u64,
      rms_sum_sq: 0.0,
      zero_crossings_pos: 0_u64,
      active_frames: 0_u64,
      playout: mdev.AudioPlayoutController.create(48_000_u32, 2_u8),
      playout_started_ns: 0,
      playout_consumed_frames: 0_u64,
      first_recv_ns: None,
      last_ts_us: None,
      last_recv_ns: None,
      last_pkt_dur_us: 0_u64,
      has_prev_sample: false,
      prev_l: 0_i16,
      prev_r: 0_i16,
      prev_l_sign_pos: true
    )
  end

  # Streams one AudioPacket payload in-memory; discards samples immediately after updating metrics.
  pub def ingest_payload!(payload: Bytes, recv_ns: Int64)
    pkt = match messages.AudioPacket.decode(payload)
    when Ok(v)  then v
    when Err(_)
      @decode_errors += 1_u64
      return
    end

    @packets += 1_u64
    @bytes_total += pkt.data.size
    if @first_recv_ns.none?
      @first_recv_ns = Some(recv_ns)
    end

    pkt_codec_s = audio_codec_str(pkt.codec)
    if @packets == 1_u64
      @codec = pkt_codec_s.to_string
      @sample_rate = pkt.sample_rate
      @channels = pkt.channels
      if pkt.sample_rate >= 8_000_u32 && pkt.sample_rate <= 192_000_u32 && pkt.channels >= 1_u8 && pkt.channels <= 8_u8
        @playout = mdev.AudioPlayoutController.create(pkt.sample_rate, pkt.channels)
      end
    elsif @codec != pkt_codec_s || @sample_rate != pkt.sample_rate || @channels != pkt.channels
      @format_changes += 1_u64
      @codec = pkt_codec_s.to_string
      @sample_rate = pkt.sample_rate
      @channels = pkt.channels
      if pkt.sample_rate >= 8_000_u32 && pkt.sample_rate <= 192_000_u32 && pkt.channels >= 1_u8 && pkt.channels <= 8_u8
        @playout = mdev.AudioPlayoutController.create(pkt.sample_rate, pkt.channels)
      end
      @playout_started_ns = 0
      @playout_consumed_frames = 0_u64
      @has_prev_sample = false
    end

    # Check timestamp_us monotonicity
    match @last_ts_us
    when Some(prev_ts)
      if pkt.timestamp_us < prev_ts
        @ts_regressions += 1_u64
      end
    when None then ()
    end
    @last_ts_us = Some(pkt.timestamp_us)

    # Check wall-clock inter-packet gap against max(45 ms, expected_pkt_ms * 3)
    match @last_recv_ns
    when Some(prev_ns)
      delta_ms = if recv_ns > prev_ns then ((recv_ns - prev_ns) / 1_000_000).to_u64 else 0_u64 end
      if delta_ms > @max_gap_ms
        @max_gap_ms = delta_ms
      end
      expected_pkt_ms = if @last_pkt_dur_us > 0_u64 then (@last_pkt_dur_us + 999_u64) / 1_000_u64 else 10_u64 end
      thr_ms = expected_pkt_ms * 3_u64
      gap_threshold_ms = if thr_ms > 45_u64 then thr_ms else 45_u64 end
      if delta_ms > gap_threshold_ms
        @gap_events += 1_u64
      end
    when None then ()
    end
    @last_recv_ns = Some(recv_ns)

    is_pcm = match pkt.codec
    when frame.AudioCodec::PcmS16Le then true
    when frame.AudioCodec::Opus     then false
    end
    return if !is_pcm

    if !audio_pcm_frame_aligned?(pkt.data.size, pkt.channels)
      @alignment_errors += 1_u64
      return
    end
    if pkt.sample_rate < 8_000_u32 || pkt.sample_rate > 192_000_u32
      @alignment_errors += 1_u64
      return
    end

    if pkt.data.size <= 1_048_576_u64
      @last_pkt_dur_us = audio_packet_duration_us(pkt.data.size, pkt.sample_rate, pkt.channels)
    else
      @last_pkt_dur_us = 0_u64
    end

    samples_in_pkt = pkt.data.size / 2_u64
    ch = pkt.channels.to_u64
    frames_in_pkt = samples_in_pkt / ch
    @samples_total += samples_in_pkt

    # Simulate real-time DAC consumption through the verified AudioPlayoutController
    if @playout.prebuffering == 0_u8
      elapsed_ns = if recv_ns > @playout_started_ns then (recv_ns - @playout_started_ns).to_u64 else 0_u64 end
      secs = elapsed_ns / 1_000_000_000_u64
      rem_ns = elapsed_ns % 1_000_000_000_u64
      sr_u64 = @playout.sample_rate.to_u64
      total_due_frames = secs * sr_u64 + (rem_ns * sr_u64) / 1_000_000_000_u64
      if total_due_frames > @playout_consumed_frames
        delta_frames = total_due_frames - @playout_consumed_frames
        _ = @playout.pop_samples!(delta_frames * @playout.channels.to_u64)
        @playout_consumed_frames = total_due_frames
      end
    end

    was_prebuf = @playout.prebuffering == 1_u8
    _ = @playout.push_samples!(samples_in_pkt)
    _ = @playout.trim_overrun!
    if was_prebuf && @playout.prebuffering == 0_u8
      @playout_started_ns = recv_ns
      @playout_consumed_frames = 0_u64
    end

    return if frames_in_pkt == 0_u64

    # Stream through S16LE frames in-memory without retaining any audio samples
    b = pkt.data.as_bytes
    non_zero_before = @non_zero_samples
    mut frame_prev_l: Int16 = 0_i16
    mut frame_prev_r: Int16 = 0_i16
    mut frame_prev_l_pos: Bool = true

    for fi in 0...frames_in_pkt.to_i64
      foff = fi.to_u64 * ch * 2_u64
      l = read_le_i16(b, foff)
      r = if ch >= 2_u64 then read_le_i16(b, foff + 2_u64) else 0_i16 end

      for ci in 0...ch.to_i64
        s = read_le_i16(b, foff + ci.to_u64 * 2_u64)
        abs_s = audio_sample_step_abs(0_i16, s)
        if abs_s > @peak_abs
          @peak_abs = abs_s
        end
        if abs_s >= 16_u32
          @non_zero_samples += 1_u64
        end
        if abs_s >= 32_760_u32
          @clipped_samples += 1_u64
        end
        sf = s.to_f64
        @rms_sum_sq += sf * sf
      end

      if fi == 0
        if @has_prev_sample
          mut bstep = audio_sample_step_abs(@prev_l, l)
          if ch >= 2_u64
            step_r = audio_sample_step_abs(@prev_r, r)
            if step_r > bstep
              bstep = step_r
            end
          end
          if bstep > @boundary_max_step
            @boundary_max_step = bstep
          end
          # Packet-boundary discontinuity check (catches SPMC 4ms slice-stealing)
          if @peak_abs >= 512_u32 && bstep >= 2_500_u32
            if @intra_max_step == 0_u32 || bstep > @intra_max_step * 2_u32 + 512_u32
              @discontinuity_events += 1_u64
            end
          end
          if !@prev_l_sign_pos && l >= 0_i16
            @zero_crossings_pos += 1_u64
          end
        end
      else
        mut istep = audio_sample_step_abs(frame_prev_l, l)
        if ch >= 2_u64
          step_r = audio_sample_step_abs(frame_prev_r, r)
          if step_r > istep
            istep = step_r
          end
        end
        if istep > @intra_max_step
          @intra_max_step = istep
        end
        if !frame_prev_l_pos && l >= 0_i16
          @zero_crossings_pos += 1_u64
        end
      end

      frame_prev_l = l
      frame_prev_r = r
      frame_prev_l_pos = l >= 0_i16
    end

    if @non_zero_samples > non_zero_before
      @active_frames += frames_in_pkt
    end
    @has_prev_sample = true
    @prev_l = frame_prev_l
    @prev_r = frame_prev_r
    @prev_l_sign_pos = frame_prev_l_pos
  end

  pub def rms_dbfs -> Float64
    return SILENCE_FLOOR_DBFS if @samples_total == 0_u64 || @rms_sum_sq <= 0.0
    rms = math.sqrt(@rms_sum_sq / @samples_total.to_f64)
    norm = rms / PCM_FULL_SCALE
    return SILENCE_FLOOR_DBFS if norm <= 0.000001
    db = 20.0 * math.log10(norm)
    if db < SILENCE_FLOOR_DBFS then SILENCE_FLOOR_DBFS else db end
  end

  pub def silence_only? -> Bool
    @non_zero_samples == 0_u64
  end

  pub def est_freq_hz -> Float64
    return 0.0 if @non_zero_samples == 0_u64 || @active_frames == 0_u64 || @sample_rate == 0_u32
    (@zero_crossings_pos.to_f64 * @sample_rate.to_f64) / @active_frames.to_f64
  end

  pub def health_code -> UInt8
    audio_classify_health(
      @packets,
      @decode_errors,
      @alignment_errors,
      @ts_regressions,
      @gap_events,
      @discontinuity_events,
      @playout.underrun_count,
      @non_zero_samples > 0_u64
    )
  end

  pub def health_status -> StrView
    audio_health_status_str(self.health_code)
  end
end

# ============================================================================
# Deterministic Synthetic 440 Hz Stereo PCM Generator & Loopback Self-Test
# ============================================================================

pub def generate_sine_pcm_packet(
  freq_hz: Float64,
  amp: Float64,
  sample_rate: UInt32,
  channels: UInt8,
  start_frame: UInt64,
  frame_count: UInt64,
  timestamp_us: UInt64
) -> messages.AudioPacket
  ch = if channels < 1_u8 then 1_u8 elsif channels > 8_u8 then 8_u8 else channels end
  mut pcm = Array[UInt8].with_capacity(frame_count * ch.to_u64 * 2_u64)
  sr_f = sample_rate.to_f64
  for i in 0...frame_count.to_i64
    t = (start_frame + i.to_u64).to_f64 / sr_f
    val_f = amp * math.sin(TWO_PI * freq_hz * t)
    clamped = if val_f > 32767.0 then 32767.0 elsif val_f < -32768.0 then -32768.0 else val_f end
    s = clamped.to_i32.to_i16
    for _ in 0...ch.to_i64
      write_le_i16!(mut pcm, s)
    end
  end
  messages.AudioPacket.new(
    codec: frame.AudioCodec::PcmS16Le,
    channels: ch,
    sample_rate: sample_rate,
    timestamp_us: timestamp_us,
    data: pcm
  )
end

# Runs both:
#   1. Clean 440 Hz stereo S16LE 48 kHz synthetic stream (~200 ms, 10 ms packets) -> asserts health == "ok".
#   2. Negative fault-injection (drops every odd 4 ms slice, reproducing the 2-viewer SPMC race) -> asserts corrupt!
pub def run_synthetic_audio_self_test -> Bool
  # 1. Clean 440 Hz stereo loopback (20 packets x 10 ms = 200 ms @ 48 kHz, amp 16000)
  mut clean = AudioProbeAnalyzer.create
  for pi in 0...20
    start_f = pi.to_u64 * 480_u64
    ts_us = pi.to_u64 * 10_000_u64
    recv_ns = pi * 10_000_000
    pkt = generate_sine_pcm_packet(440.0, 16000.0, 48_000_u32, 2_u8, start_f, 480_u64, ts_us)
    enc = pkt.encode
    clean.ingest_payload!(enc.as_bytes, recv_ns)
  end

  return false if clean.health_code != AUDIO_HEALTH_OK
  return false if clean.decode_errors != 0_u64 || clean.alignment_errors != 0_u64
  return false if clean.discontinuity_events != 0_u64
  return false if clean.playout.underrun_count != 0_u64
  freq = clean.est_freq_hz
  return false if freq < 420.0 || freq > 460.0
  db = clean.rms_dbfs
  return false if db < -12.0 || db > -7.0

  # 2. Negative fault-injection: drop every odd 4 ms slice (simulates SPMC 2-viewer slice stealing)
  mut faulty = AudioProbeAnalyzer.create
  for si in 0...50
    if (si % 2) == 0
      start_f = si.to_u64 * 192_u64
      ts_us = si.to_u64 * 4_000_u64
      recv_ns = si * 4_000_000
      pkt = generate_sine_pcm_packet(440.0, 16000.0, 48_000_u32, 2_u8, start_f, 192_u64, ts_us)
      enc = pkt.encode
      faulty.ingest_payload!(enc.as_bytes, recv_ns)
    end
  end

  return false if faulty.discontinuity_events < 3_u64
  return false if faulty.health_code == AUDIO_HEALTH_OK
  true
end
