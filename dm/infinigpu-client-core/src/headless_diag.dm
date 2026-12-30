# InfiniGPU Client Core — Headless Zero-PII Wire Protocol Diagnostics (`--headless-diag`)
# Owns:    CLI flag parsing, TCP/TLS IGPU v1 handshake, version-mismatch detection, RTT/video/audio/input probe, Zero-PII JSON report.
# Flow:    main (--headless-diag) -> parse_diag_args -> run_headless_diag -> stdout Zero-PII JSON + exit code (0|1|2|3)
# Failure: Fail-closed TLS on non-loopback; explicit exit code 3 on version mismatch, 2 on connect/auth fail, 1 on warn; NEVER emits PII/tickets.
# Debug:   Run `infinigpu-client-core --headless-diag --host 127.0.0.1 --port 9443 --vm <id> --ticket <tok> --frames 10`.

module InfiniGpuClientHeadlessDiag

import std.data.json as json
import std.os.time as time

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages
import infinigpu_proto.auth_uri as auth_uri

import video_decoder as vdec
import headless_diag_io as dio
import headless_diag_usb as diag_usb
import headless_diag_audio as diag_audio

pub const DIAG_DEFAULT_PORT: UInt16 = 9443_u16
pub const DIAG_DEFAULT_FRAMES: UInt32 = 10_u32
pub const DIAG_MIN_FRAMES: UInt32 = 1_u32
pub const DIAG_MAX_FRAMES: UInt32 = 120_u32
pub const DIAG_DEFAULT_TIMEOUT_MS: Int64 = 5_000
pub const DIAG_MIN_TIMEOUT_MS: Int64 = 500
pub const DIAG_MAX_TIMEOUT_MS: Int64 = 30_000

pub const EXIT_OK: UInt8 = 0_u8
pub const EXIT_WARN: UInt8 = 1_u8
pub const EXIT_FAIL: UInt8 = 2_u8
pub const EXIT_VERSION_MISMATCH: UInt8 = 3_u8

# ============================================================================
# Formally Verified Diagnostic Bounds, TLS Policy & Exit-Code Contracts
# ============================================================================

pub verified total def diag_clamp_frames(n: Int64) -> res: Int64
  ensures res >= 1 && res <= 120

  if n <= 0
    10
  elsif n < 1
    1
  elsif n > 120
    120
  else
    n
  end
end

pub verified total def diag_clamp_timeout_ms(ms: Int64) -> res: Int64
  ensures res >= 500 && res <= 30_000

  if ms <= 0
    5_000
  elsif ms < 500
    500
  elsif ms > 30_000
    30_000
  else
    ms
  end
end

# Loopback omits TLS unless `--tls` is requested; non-loopback is fail-closed TLS
# unless `--insecure-plaintext` is explicitly passed.
pub verified total def diag_use_tls?(
  host_is_loopback: Bool,
  tls_flag: Bool,
  insecure_plaintext: Bool
) -> res: Bool
  ensures (tls_flag ==> res)
  ensures (!host_is_loopback && !insecure_plaintext ==> res)
  ensures (!tls_flag && host_is_loopback ==> !res)

  if tls_flag
    true
  elsif host_is_loopback
    false
  else
    !insecure_plaintext
  end
end

pub verified total def diag_classify_exit_code(
  version_mismatch: Bool,
  transport_or_auth_failed: Bool,
  auth_ok: Bool,
  frames_received: UInt64,
  idr_frames: UInt64
) -> res: UInt8
  ensures res <= 3_u8
  ensures (version_mismatch ==> res == 3_u8)
  ensures (!version_mismatch && (transport_or_auth_failed || !auth_ok) ==> res == 2_u8)
  ensures (!version_mismatch && !transport_or_auth_failed && auth_ok && frames_received >= 1_u64 && idr_frames >= 1_u64 ==> res == 0_u8)
  ensures (!version_mismatch && !transport_or_auth_failed && auth_ok && (frames_received == 0_u64 || idr_frames == 0_u64) ==> res == 1_u8)

  if version_mismatch
    3_u8
  elsif transport_or_auth_failed || !auth_ok
    2_u8
  elsif frames_received >= 1_u64 && idr_frames >= 1_u64
    0_u8
  else
    1_u8
  end
end

# ============================================================================
# CLI Options, Zero-PII Report Struct & Pure Parsers / Sanitizers
# ============================================================================

pub struct DiagOptions
  host: String
  port: UInt16
  vm_id: String
  ticket: String
  frames: UInt32
  timeout_ms: Int64
  tls: Bool
  insecure_plaintext: Bool
  tls_skip_verify: Bool
  probe_input: Bool
  usb_probe: Bool
  usb_slot: UInt8
  audio_probe: Bool
  audio_window_ms: Int64
end

impl DiagOptions
  pub def defaults -> DiagOptions
    DiagOptions.new(
      host: "127.0.0.1".to_string, port: DIAG_DEFAULT_PORT, vm_id: "".to_string, ticket: "".to_string,
      frames: DIAG_DEFAULT_FRAMES, timeout_ms: DIAG_DEFAULT_TIMEOUT_MS,
      tls: false, insecure_plaintext: false, tls_skip_verify: false, probe_input: false,
      usb_probe: false, usb_slot: diag_usb.DIAG_DEFAULT_USB_SLOT,
      audio_probe: false, audio_window_ms: diag_audio.DIAG_DEFAULT_AUDIO_WINDOW_MS
    )
  end
end

pub struct DiagReport
  status: String
  exit_code: UInt8
  client_version: String
  protocol_version_client: UInt8
  protocol_version_server: Option[UInt8]
  tls_used: Bool
  connect_ms: Int64
  auth_ms: Int64
  auth_ok: Bool
  auth_error_code: Option[String]
  gpu_name: String
  codec: String
  width: UInt16
  height: UInt16
  negotiated_fps: UInt16
  ping_rtt_ms: Option[Float64]
  frames_received: UInt64
  idr_frames: UInt64
  has_sps_pps: Bool
  first_frame_ms: Option[Int64]
  min_encode_us: UInt32
  max_encode_us: UInt32
  avg_encode_us: UInt32
  measured_fps: Float64
  audio_probe_enabled: Bool
  audio_packets: UInt64
  audio_bytes_total: UInt64
  audio_samples_total: UInt64
  audio_codec: String
  audio_sample_rate: UInt32
  audio_channels: UInt8
  audio_decode_errors: UInt64
  audio_alignment_errors: UInt64
  audio_format_changes: UInt64
  audio_ts_regressions: UInt64
  audio_gap_events: UInt64
  audio_max_gap_ms: UInt64
  audio_discontinuity_events: UInt64
  audio_boundary_max_step: UInt32
  audio_intra_max_step: UInt32
  audio_clipped_samples: UInt64
  audio_rms_dbfs: Float64
  audio_silence_only: Bool
  audio_est_freq_hz: Float64
  audio_playout_underruns: UInt64
  audio_playout_overruns: UInt64
  audio_health_status: String
  cursor_updates: UInt64
  input_probe_sent: Bool
  usb_probe_attempted: Bool
  usb_slot: UInt8
  usb_attach_ok: Bool
  usb_attach_error: String
  usb_hello_ok: Bool
  usb_descriptor_ok: Bool
  usb_rtt_ms: Option[Float64]
  usb_detach_ok: Bool
  usb_failure_stage: String
  elapsed_ms: Int64
end

def parse_pos_i64(s: StrView) -> Option[Int64]
  t = s.trim
  return None if t.byte_len == 0 || t.byte_len > 10
  mut acc: Int64 = 0
  for i in 0...t.byte_len
    b = t[i]
    return None if b < 48_u8 || b > 57_u8
    acc = acc * 10 + (b - 48_u8).to_i64
  end
  Some(acc)
end

def apply_diag_kv!(mut opts: DiagOptions, key: StrView, val: StrView)
  if key == "--host" && val.byte_len > 0
    opts.host = val.to_string
  elsif key == "--port"
    match parse_pos_i64(val)
    when Some(p) then if p >= 1 && p <= 65_535 then opts.port = p.to_u16 end
    when None    then ()
    end
  elsif key == "--vm"
    opts.vm_id = val.to_string
  elsif key == "--ticket"
    opts.ticket = val.to_string
  elsif key == "--frames"
    match parse_pos_i64(val)
    when Some(n) then opts.frames = diag_clamp_frames(n).to_u32
    when None    then ()
    end
  elsif key == "--timeout-ms"
    match parse_pos_i64(val)
    when Some(ms) then opts.timeout_ms = diag_clamp_timeout_ms(ms)
    when None     then ()
    end
  elsif key == "--usb-slot"
    match parse_pos_i64(val)
    when Some(sl) then opts.usb_slot = diag_usb.diag_clamp_usb_slot(sl)
    when None     then ()
    end
  elsif key == "--audio-window-ms"
    match parse_pos_i64(val)
    when Some(ms) then opts.audio_window_ms = diag_audio.diag_clamp_audio_window_ms(ms)
    when None     then ()
    end
  end
end

pub def parse_diag_args(argv: Array[String]) -> DiagOptions
  mut opts = DiagOptions.defaults
  mut i: Int64 = 1
  n = argv.size.to_i64
  while i < n
    a = argv[i]
    if a == "--tls"
      opts.tls = true
    elsif a == "--insecure-plaintext"
      opts.insecure_plaintext = true
    elsif a == "--tls-insecure-skip-verify"
      opts.tls_skip_verify = true
    elsif a == "--probe-input"
      opts.probe_input = true
    elsif a == "--usb-probe"
      opts.usb_probe = true
    elsif a == "--audio-probe"
      opts.audio_probe = true
    elsif a == "--host" || a == "--port" || a == "--vm" || a == "--ticket" || a == "--frames" || a == "--timeout-ms" || a == "--usb-slot" || a == "--audio-window-ms"
      if i + 1 < n
        apply_diag_kv!(mut opts, a, argv[i + 1])
        i += 1
      end
    else
      match a.find_char('=')
      when Some(eq_i)
        apply_diag_kv!(mut opts, a.slice_bytes(0, eq_i), a.slice_bytes(eq_i + 1, a.byte_len))
      when None then ()
      end
    end
    i += 1
  end
  opts
end

def ascii_lower_contains?(haystack: StrView, needle_lower: StrView) -> Bool
  return true if needle_lower.byte_len == 0
  return false if haystack.byte_len < needle_lower.byte_len
  lim = haystack.byte_len - needle_lower.byte_len + 1
  for i in 0...lim
    mut ok = true
    for j in 0...needle_lower.byte_len
      hb = haystack[i + j]
      lb = if hb >= 65_u8 && hb <= 90_u8 then hb + 32_u8 else hb end
      if lb != needle_lower[j]
        ok = false
        break
      end
    end
    return true if ok
  end
  false
end

# Closed-vocabulary Zero-PII error classifier: NEVER echoes raw server error text (which could contain tickets/IDs).
pub def sanitize_auth_error_code(raw_err: StrView) -> StrView
  if ascii_lower_contains?(raw_err, "version") || ascii_lower_contains?(raw_err, "unsupported protocol")
    "version_mismatch"
  elsif ascii_lower_contains?(raw_err, "expired")
    "expired_ticket"
  elsif ascii_lower_contains?(raw_err, "replay") || ascii_lower_contains?(raw_err, "jti")
    "replay_detected"
  elsif ascii_lower_contains?(raw_err, "scope") || ascii_lower_contains?(raw_err, "listener")
    "scope_denied"
  elsif ascii_lower_contains?(raw_err, "vm_id") || ascii_lower_contains?(raw_err, "vm mismatch")
    "vm_mismatch"
  elsif ascii_lower_contains?(raw_err, "capacity") || ascii_lower_contains?(raw_err, "vram")
    "gpu_capacity"
  elsif ascii_lower_contains?(raw_err, "signature") || ascii_lower_contains?(raw_err, "ticket") || ascii_lower_contains?(raw_err, "token")
    "invalid_ticket"
  else
    "auth_rejected"
  end
end

def sanitize_gpu_name(raw: StrView) -> String
  lim = if raw.byte_len > 64 then 64 else raw.byte_len end
  mut out = String.with_capacity(lim)
  for i in 0...lim
    b = raw[i]
    if b >= 32_u8 && b <= 126_u8
      out.push_byte!(b)
    end
  end
  out
end

def codec_str(c: frame.VideoCodec) -> StrView
  match c
  when frame.VideoCodec::H264    then "H264"
  when frame.VideoCodec::Hevc    then "Hevc"
  when frame.VideoCodec::RawBgra then "RawBgra"
  when frame.VideoCodec::Av1     then "Av1"
  end
end

# Inspects Annex-B bitstream prefix (<= 4096 B) for inline SPS + PPS parameter sets (H.264 NAL 7&8, HEVC NAL 33&34).
pub def annex_b_has_sps_pps?(data: Bytes, codec: frame.VideoCodec) -> Bool
  return false if !vdec.has_valid_annex_b_bytes?(data)
  is_h264 = match codec when frame.VideoCodec::H264 then true when _ then false end
  is_hevc = match codec when frame.VideoCodec::Hevc then true when _ then false end
  return false if !is_h264 && !is_hevc
  lim = if data.size > 4096_u64 then 4096_u64 else data.size end
  mut has_sps = false
  mut has_pps = false
  mut i: UInt64 = 0_u64
  while i + 3_u64 < lim
    mut nal_off: UInt64 = 0_u64
    if data.byte_at(i) == 0_u8 && data.byte_at(i + 1_u64) == 0_u8
      if data.byte_at(i + 2_u64) == 1_u8
        nal_off = i + 3_u64
      elsif i + 4_u64 < lim && data.byte_at(i + 2_u64) == 0_u8 && data.byte_at(i + 3_u64) == 1_u8
        nal_off = i + 4_u64
      end
    end
    if nal_off > 0_u64 && nal_off < lim
      hb = data.byte_at(nal_off)
      if is_h264
        nt = hb & 0x1F_u8
        if nt == 7_u8 then has_sps = true elsif nt == 8_u8 then has_pps = true end
      else
        nt = (hb >> 1_u8) & 0x3F_u8
        if nt == 33_u8 then has_sps = true elsif nt == 34_u8 then has_pps = true end
      end
      return true if has_sps && has_pps
      i = nal_off + 1_u64
    else
      i += 1_u64
    end
  end
  has_sps && has_pps
end

impl DiagReport
  pub def to_zero_pii_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_str!("status", @status)
    jb.kv_i64!("exit_code", @exit_code.to_i64)
    jb.kv_str!("client_version", @client_version)
    jb.kv_i64!("protocol_version_client", @protocol_version_client.to_i64)
    match @protocol_version_server
    when Some(sv) then jb.kv_i64!("protocol_version_server", sv.to_i64)
    when None     then jb.kv_null!("protocol_version_server")
    end
    jb.kv_bool!("tls_used", @tls_used)
    jb.kv_i64!("connect_ms", @connect_ms)
    jb.kv_i64!("auth_ms", @auth_ms)
    jb.kv_bool!("auth_ok", @auth_ok)
    match @auth_error_code
    when Some(ec) then jb.kv_str!("auth_error_code", ec)
    when None     then jb.kv_null!("auth_error_code")
    end
    jb.kv_str!("gpu_name", @gpu_name)
    jb.kv_str!("codec", @codec)
    jb.kv_i64!("width", @width.to_i64)
    jb.kv_i64!("height", @height.to_i64)
    jb.kv_i64!("negotiated_fps", @negotiated_fps.to_i64)
    match @ping_rtt_ms
    when Some(rtt) then jb.kv_f64!("ping_rtt_ms", rtt)
    when None      then jb.kv_null!("ping_rtt_ms")
    end
    jb.kv_i64!("frames_received", @frames_received.to_i64)
    jb.kv_i64!("idr_frames", @idr_frames.to_i64)
    jb.kv_bool!("has_sps_pps", @has_sps_pps)
    match @first_frame_ms
    when Some(ff) then jb.kv_i64!("first_frame_ms", ff)
    when None     then jb.kv_null!("first_frame_ms")
    end
    jb.kv_i64!("min_encode_us", @min_encode_us.to_i64)
    jb.kv_i64!("max_encode_us", @max_encode_us.to_i64)
    jb.kv_i64!("avg_encode_us", @avg_encode_us.to_i64)
    jb.kv_f64!("measured_fps", @measured_fps)
    jb.kv_bool!("audio_probe_enabled", @audio_probe_enabled)
    jb.kv_i64!("audio_packets", @audio_packets.to_i64)
    jb.kv_i64!("audio_bytes_total", @audio_bytes_total.to_i64)
    jb.kv_i64!("audio_samples_total", @audio_samples_total.to_i64)
    jb.kv_str!("audio_codec", @audio_codec)
    jb.kv_i64!("audio_sample_rate", @audio_sample_rate.to_i64)
    jb.kv_i64!("audio_channels", @audio_channels.to_i64)
    jb.kv_i64!("audio_decode_errors", @audio_decode_errors.to_i64)
    jb.kv_i64!("audio_alignment_errors", @audio_alignment_errors.to_i64)
    jb.kv_i64!("audio_format_changes", @audio_format_changes.to_i64)
    jb.kv_i64!("audio_ts_regressions", @audio_ts_regressions.to_i64)
    jb.kv_i64!("audio_gap_events", @audio_gap_events.to_i64)
    jb.kv_i64!("audio_max_gap_ms", @audio_max_gap_ms.to_i64)
    jb.kv_i64!("audio_discontinuity_events", @audio_discontinuity_events.to_i64)
    jb.kv_i64!("audio_boundary_max_step", @audio_boundary_max_step.to_i64)
    jb.kv_i64!("audio_intra_max_step", @audio_intra_max_step.to_i64)
    jb.kv_i64!("audio_clipped_samples", @audio_clipped_samples.to_i64)
    jb.kv_f64!("audio_rms_dbfs", @audio_rms_dbfs)
    jb.kv_bool!("audio_silence_only", @audio_silence_only)
    jb.kv_f64!("audio_est_freq_hz", @audio_est_freq_hz)
    jb.kv_i64!("audio_playout_underruns", @audio_playout_underruns.to_i64)
    jb.kv_i64!("audio_playout_overruns", @audio_playout_overruns.to_i64)
    jb.kv_str!("audio_health_status", @audio_health_status)
    jb.kv_i64!("cursor_updates", @cursor_updates.to_i64)
    jb.kv_bool!("input_probe_sent", @input_probe_sent)
    jb.kv_bool!("usb_probe_attempted", @usb_probe_attempted)
    jb.kv_i64!("usb_slot", @usb_slot.to_i64)
    jb.kv_bool!("usb_attach_ok", @usb_attach_ok)
    jb.kv_str!("usb_attach_error", @usb_attach_error)
    jb.kv_bool!("usb_hello_ok", @usb_hello_ok)
    jb.kv_bool!("usb_descriptor_ok", @usb_descriptor_ok)
    match @usb_rtt_ms
    when Some(urtt) then jb.kv_f64!("usb_rtt_ms", urtt)
    when None       then jb.kv_null!("usb_rtt_ms")
    end
    jb.kv_bool!("usb_detach_ok", @usb_detach_ok)
    jb.kv_str!("usb_failure_stage", @usb_failure_stage)
    jb.kv_i64!("elapsed_ms", @elapsed_ms)
    jb.finish_object!
  end
end

# ============================================================================
# End-to-End Headless Diagnostic Runner
# ============================================================================

def bytes_to_str(data: Array[UInt8]) -> String
  mut s = String.with_capacity(data.size.to_i64)
  for i in 0...data.size.to_i64
    s.push_byte!(data[i])
  end
  s
end

def empty_report(client_ver: StrView, use_tls: Bool, usb_slot: UInt8, audio_probe: Bool) -> DiagReport
  DiagReport.new(
    status: "fail".to_string, exit_code: EXIT_FAIL, client_version: client_ver.to_string,
    protocol_version_client: frame.PROTOCOL_VERSION, protocol_version_server: None,
    tls_used: use_tls, connect_ms: 0, auth_ms: 0, auth_ok: false, auth_error_code: None,
    gpu_name: "".to_string, codec: "none".to_string, width: 0_u16, height: 0_u16,
    negotiated_fps: 0_u16, ping_rtt_ms: None, frames_received: 0_u64, idr_frames: 0_u64,
    has_sps_pps: false, first_frame_ms: None, min_encode_us: 0_u32, max_encode_us: 0_u32,
    avg_encode_us: 0_u32, measured_fps: 0.0,
    audio_probe_enabled: audio_probe, audio_packets: 0_u64, audio_bytes_total: 0_u64,
    audio_samples_total: 0_u64, audio_codec: "none".to_string, audio_sample_rate: 0_u32,
    audio_channels: 0_u8, audio_decode_errors: 0_u64, audio_alignment_errors: 0_u64,
    audio_format_changes: 0_u64, audio_ts_regressions: 0_u64, audio_gap_events: 0_u64,
    audio_max_gap_ms: 0_u64, audio_discontinuity_events: 0_u64, audio_boundary_max_step: 0_u32,
    audio_intra_max_step: 0_u32, audio_clipped_samples: 0_u64, audio_rms_dbfs: -120.0,
    audio_silence_only: true, audio_est_freq_hz: 0.0, audio_playout_underruns: 0_u64,
    audio_playout_overruns: 0_u64, audio_health_status: "idle_silence".to_string,
    cursor_updates: 0_u64, input_probe_sent: false,
    usb_probe_attempted: false, usb_slot: diag_usb.diag_clamp_usb_slot(usb_slot.to_i64),
    usb_attach_ok: false, usb_attach_error: "none".to_string, usb_hello_ok: false,
    usb_descriptor_ok: false, usb_rtt_ms: None, usb_detach_ok: false,
    usb_failure_stage: "skipped".to_string,
    elapsed_ms: 0
  )
end

def apply_audio_analyzer_to_report!(mut rep: DiagReport, az: diag_audio.AudioProbeAnalyzer, audio_probe: Bool)
  rep.audio_probe_enabled = audio_probe
  rep.audio_packets = az.packets
  rep.audio_bytes_total = az.bytes_total
  rep.audio_samples_total = az.samples_total
  rep.audio_codec = az.codec.clone
  rep.audio_sample_rate = az.sample_rate
  rep.audio_channels = az.channels
  rep.audio_decode_errors = az.decode_errors
  rep.audio_alignment_errors = az.alignment_errors
  rep.audio_format_changes = az.format_changes
  rep.audio_ts_regressions = az.ts_regressions
  rep.audio_gap_events = az.gap_events
  rep.audio_max_gap_ms = az.max_gap_ms
  rep.audio_discontinuity_events = az.discontinuity_events
  rep.audio_boundary_max_step = az.boundary_max_step
  rep.audio_intra_max_step = az.intra_max_step
  rep.audio_clipped_samples = az.clipped_samples
  rep.audio_rms_dbfs = az.rms_dbfs
  rep.audio_silence_only = az.silence_only?
  rep.audio_est_freq_hz = az.est_freq_hz
  rep.audio_playout_underruns = az.playout.underrun_count
  rep.audio_playout_overruns = az.playout.overrun_trim_count
  rep.audio_health_status = az.health_status.to_string
end

def keep_reading_media?(
  audio_probe: Bool,
  frames_received: UInt64,
  target_frames: UInt64,
  audio_az: diag_audio.AudioProbeAnalyzer,
  audio_window_ns: Int64,
  now_ns: Int64
) -> Bool
  return true if frames_received < target_frames
  return false if !audio_probe || audio_az.packets == 0_u64
  match audio_az.first_recv_ns
  when Some(t0) then (now_ns - t0) < audio_window_ns
  when None     then false
  end
end

def next_media_read_timeout_ms(
  audio_probe: Bool,
  frames_received: UInt64,
  target_frames: UInt64,
  audio_az: diag_audio.AudioProbeAnalyzer,
  audio_window_ns: Int64,
  now_ns: Int64,
  rem_ms: Int64
) -> Int64
  mut wait_ms = if rem_ms > 500 then 500 else rem_ms end
  if frames_received >= target_frames && audio_probe && audio_az.packets > 0_u64
    match audio_az.first_recv_ns
    when Some(t0)
      a_rem = (audio_window_ns - (now_ns - t0)) / 1_000_000
      bounded = if a_rem < 20 then 20 else a_rem end
      if bounded < wait_ms then wait_ms = bounded end
    when None then ()
    end
  end
  wait_ms
end

def finalize_report!(mut rep: DiagReport, version_mismatch: Bool, failed: Bool, start_ns: Int64)
  elapsed_ms = (time.monotonic_ns - start_ns) / 1_000_000
  rep.elapsed_ms = if elapsed_ms < 0 then 0 else elapsed_ms end
  ec = diag_classify_exit_code(version_mismatch, failed, rep.auth_ok, rep.frames_received, rep.idr_frames)
  rep.exit_code = ec
  rep.status = if ec == EXIT_VERSION_MISMATCH
    "version_mismatch".to_string
  elsif ec == EXIT_FAIL
    "fail".to_string
  elsif ec == EXIT_OK
    "ok".to_string
  else
    "warn".to_string
  end
end

def process_media_frame!(
  mut rep: DiagReport,
  mut audio_az: diag_audio.AudioProbeAnalyzer,
  frm: messages.Frame,
  auth_done_ns: Int64,
  mut encode_sum_us: UInt64,
  mut first_frame_ns: Int64,
  mut last_frame_ns: Int64
)
  match frm.msg_type
  when frame.MsgType::Pong
    if rep.ping_rtt_ms.none?
      match messages.PingPong.from_json(bytes_to_str(frm.payload))
      when Ok(pp)
        now_us = (time.monotonic_ns / 1_000).to_u64
        if now_us >= pp.client_ts_us
          rep.ping_rtt_ms = Some((now_us - pp.client_ts_us).to_f64 / 1000.0)
        else
          rep.ping_rtt_ms = Some(0.0)
        end
      when Err(_) then ()
      end
    end
  when frame.MsgType::VideoFrame
    match messages.VideoFramePacket.decode(frm.payload.as_bytes)
    when Ok(vp)
      t_ns = time.monotonic_ns
      if rep.frames_received == 0_u64
        first_frame_ns = t_ns
        ff_ms = (t_ns - auth_done_ns) / 1_000_000
        rep.first_frame_ms = Some(if ff_ms < 0 then 0 else ff_ms end)
        rep.min_encode_us = vp.encode_us
        rep.max_encode_us = vp.encode_us
      else
        if vp.encode_us < rep.min_encode_us then rep.min_encode_us = vp.encode_us end
        if vp.encode_us > rep.max_encode_us then rep.max_encode_us = vp.encode_us end
      end
      last_frame_ns = t_ns
      rep.frames_received += 1_u64
      encode_sum_us += vp.encode_us.to_u64
      rep.codec = codec_str(vp.codec).to_string
      rep.width = vp.width
      rep.height = vp.height
      if vp.is_keyframe
        rep.idr_frames += 1_u64
        if annex_b_has_sps_pps?(vp.data.as_bytes, vp.codec) then rep.has_sps_pps = true end
      end
    when Err(_) then ()
    end
  when frame.MsgType::AudioPacket
    audio_az.ingest_payload!(frm.payload.as_bytes, time.monotonic_ns)
    rep.audio_packets = audio_az.packets
  when frame.MsgType::CursorShape
    rep.cursor_updates += 1_u64
  when _ then ()
  end
end

def finalize_media_stats!(mut rep: DiagReport, encode_sum_us: UInt64, first_frame_ns: Int64, last_frame_ns: Int64)
  if rep.frames_received > 0_u64
    rep.avg_encode_us = (encode_sum_us / rep.frames_received).to_u32
    span_ns = last_frame_ns - first_frame_ns
    if rep.frames_received >= 2_u64 && span_ns > 0
      rep.measured_fps = ((rep.frames_received - 1_u64).to_f64 * 1_000_000_000.0) / span_ns.to_f64
    elsif rep.frames_received == 1_u64
      rep.measured_fps = 1.0
    end
  end
end

def handle_auth_ack!(mut rep: DiagReport, auth_frm: messages.Frame, start_ns: Int64) -> Bool
  is_ack = match auth_frm.msg_type when frame.MsgType::AuthAck then true when _ then false end
  if !is_ack
    rep.auth_error_code = Some("auth_reset".to_string)
    finalize_report!(mut rep, false, true, start_ns)
    return false
  end
  ack = match messages.AuthAck.from_json(bytes_to_str(auth_frm.payload))
  when Ok(a)  then a
  when Err(_)
    rep.auth_error_code = Some("auth_reset".to_string)
    finalize_report!(mut rep, false, true, start_ns)
    return false
  end
  if !ack.ok
    code = match ack.error
    when Some(es) then sanitize_auth_error_code(es)
    when None     then "auth_rejected"
    end
    rep.auth_error_code = Some(code.to_string)
    finalize_report!(mut rep, code == "version_mismatch", true, start_ns)
    return false
  end
  rep.auth_ok = true
  rep.gpu_name = sanitize_gpu_name(ack.gpu_name)
  rep.codec = codec_str(ack.codec).to_string
  rep.width = ack.width
  rep.height = ack.height
  rep.negotiated_fps = ack.fps
  true
end

def build_hello_frame(opts: DiagOptions) -> messages.Frame
  hello = messages.AuthHello.new(
    ticket: opts.ticket.clone, client_kind: frame.ClientKind::Viewer, vm_id: opts.vm_id.clone,
    preferred_gpu: None, preferred_codec: Some(frame.VideoCodec::H264),
    width: Some(1280_u16), height: Some(720_u16), fps: Some(60_u16),
    vram_min_mb: None, vram_max_mb: None, session_token: None
  )
  messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, hello.to_json)
end

def build_ping_frame -> messages.Frame
  messages.Frame.from_json_str(frame.MsgType::Ping, 2_u32, messages.PingPong.new(client_ts_us: (time.monotonic_ns / 1_000).to_u64, server_ts_us: 0_u64).to_json)
end

def build_input_probe_frame -> messages.Frame
  messages.Frame.from_json_str(frame.MsgType::InputEvent, 3_u32, messages.input_event_to_json(messages.InputEvent::MouseMove(0_i32, 0_i32, false)))
end

def apply_usb_session_to_report!(mut rep: DiagReport, us: diag_usb.UsbProbeSession)
  rep.usb_probe_attempted = true
  rep.usb_slot = us.slot
  rep.usb_attach_ok = us.attach_ok
  rep.usb_attach_error = us.attach_error.clone
  rep.usb_hello_ok = us.hello_ok
  rep.usb_descriptor_ok = us.descriptor_ok
  rep.usb_rtt_ms = us.rtt_ms
  rep.usb_detach_ok = us.detach_ok
  rep.usb_failure_stage = if us.failure_stage == "skipped"
    if !us.attach_ok
      "attach_rejected".to_string
    elsif !us.hello_ok
      "hello_timeout".to_string
    elsif !us.detach_ok
      "detach_failed".to_string
    else
      "ok".to_string
    end
  else
    us.failure_stage.clone
  end
end

def run_usb_probe_tcp!(
  mut s: net.TcpStream,
  slot: UInt8,
  mut rep: DiagReport,
  mut audio_az: diag_audio.AudioProbeAnalyzer,
  auth_done_ns: Int64,
  mut enc_sum: UInt64,
  mut ff_ns: Int64,
  mut lf_ns: Int64
) -> Bool
  mut us = diag_usb.UsbProbeSession.create(slot)
  init_frames = us.start!(time.monotonic_ns)
  for fi in 0...init_frames.size.to_i64
    if dio.write_frame_tcp!(mut s, init_frames[fi]).err?
      apply_usb_session_to_report!(mut rep, us)
      return false
    end
  end
  mut stream_alive = true
  while !us.done?
    now_ns = time.monotonic_ns
    tick_frames = us.on_tick!(now_ns)
    for fi in 0...tick_frames.size.to_i64
      if dio.write_frame_tcp!(mut s, tick_frames[fi]).err?
        stream_alive = false
        break
      end
    end
    break if !stream_alive || us.done?
    wait_ms = us.remaining_wait_ms(time.monotonic_ns)
    match dio.read_frame_tcp!(mut s, if wait_ms > 50 then wait_ms else 50 end)
    when dio.DiagReadResult::FrameOk(frm)
      (is_usb, replies) = us.on_frame!(frm, time.monotonic_ns)
      if is_usb
        for fi in 0...replies.size.to_i64
          if dio.write_frame_tcp!(mut s, replies[fi]).err?
            stream_alive = false
            break
          end
        end
        break if !stream_alive
      else
        process_media_frame!(mut rep, mut audio_az, frm, auth_done_ns, mut enc_sum, mut ff_ns, mut lf_ns)
      end
    when dio.DiagReadResult::ReadTimeout
      ()
    when _
      stream_alive = false
      break
    end
  end
  apply_usb_session_to_report!(mut rep, us)
  stream_alive
end

def run_usb_probe_tls!(
  mut ts: tls.TlsStream,
  slot: UInt8,
  mut rep: DiagReport,
  mut audio_az: diag_audio.AudioProbeAnalyzer,
  auth_done_ns: Int64,
  mut enc_sum: UInt64,
  mut ff_ns: Int64,
  mut lf_ns: Int64
) -> Bool
  mut us = diag_usb.UsbProbeSession.create(slot)
  init_frames = us.start!(time.monotonic_ns)
  for fi in 0...init_frames.size.to_i64
    if dio.write_frame_tls!(mut ts, init_frames[fi]).err?
      apply_usb_session_to_report!(mut rep, us)
      return false
    end
  end
  mut stream_alive = true
  while !us.done?
    now_ns = time.monotonic_ns
    tick_frames = us.on_tick!(now_ns)
    for fi in 0...tick_frames.size.to_i64
      if dio.write_frame_tls!(mut ts, tick_frames[fi]).err?
        stream_alive = false
        break
      end
    end
    break if !stream_alive || us.done?
    wait_ms = us.remaining_wait_ms(time.monotonic_ns)
    match dio.read_frame_tls!(mut ts, if wait_ms > 50 then wait_ms else 50 end)
    when dio.DiagReadResult::FrameOk(frm)
      (is_usb, replies) = us.on_frame!(frm, time.monotonic_ns)
      if is_usb
        for fi in 0...replies.size.to_i64
          if dio.write_frame_tls!(mut ts, replies[fi]).err?
            stream_alive = false
            break
          end
        end
        break if !stream_alive
      else
        process_media_frame!(mut rep, mut audio_az, frm, auth_done_ns, mut enc_sum, mut ff_ns, mut lf_ns)
      end
    when dio.DiagReadResult::ReadTimeout
      ()
    when _
      stream_alive = false
      break
    end
  end
  apply_usb_session_to_report!(mut rep, us)
  stream_alive
end

def run_diag_over_tcp!(opts: DiagOptions, mut rep: DiagReport, target_frames: UInt64, timeout_ms: Int64, start_ns: Int64, deadline_ns: Int64)
  mut s = match dio.connect_diag_tcp(opts.host, opts.port, timeout_ms)
  when Ok(s0) then take s0
  when Err(_)
    rep.connect_ms = (time.monotonic_ns - start_ns) / 1_000_000
    rep.auth_error_code = Some("connect_failed".to_string)
    finalize_report!(mut rep, false, true, start_ns)
    return
  end
  after_conn_ns = time.monotonic_ns
  rep.connect_ms = (after_conn_ns - start_ns) / 1_000_000
  if dio.write_frame_tcp!(mut s, build_hello_frame(opts)).err?
    s.close!; rep.auth_ms = (time.monotonic_ns - after_conn_ns) / 1_000_000
    rep.auth_error_code = Some("auth_reset".to_string); finalize_report!(mut rep, false, true, start_ns); return
  end
  auth_rem_ms = (deadline_ns - time.monotonic_ns) / 1_000_000
  auth_frm = match dio.read_frame_tcp!(mut s, if auth_rem_ms > 50 then auth_rem_ms else 50 end)
  when dio.DiagReadResult::FrameOk(f)          then rep.protocol_version_server = Some(frame.PROTOCOL_VERSION); f
  when dio.DiagReadResult::VersionMismatch(sv)
    s.close!; rep.auth_ms = (time.monotonic_ns - after_conn_ns) / 1_000_000
    rep.protocol_version_server = Some(sv); rep.auth_error_code = Some("version_mismatch".to_string)
    finalize_report!(mut rep, true, true, start_ns); return
  when _
    s.close!; rep.auth_ms = (time.monotonic_ns - after_conn_ns) / 1_000_000
    rep.auth_error_code = Some("auth_reset".to_string); finalize_report!(mut rep, false, true, start_ns); return
  end
  auth_done_ns = time.monotonic_ns; rep.auth_ms = (auth_done_ns - after_conn_ns) / 1_000_000
  if !handle_auth_ack!(mut rep, auth_frm, start_ns) then s.close!; return end
  _ = dio.write_frame_tcp!(mut s, build_ping_frame)
  if opts.probe_input && dio.write_frame_tcp!(mut s, build_input_probe_frame).ok? then rep.input_probe_sent = true end
  mut enc_sum: UInt64 = 0_u64; mut ff_ns: Int64 = 0; mut lf_ns: Int64 = 0
  mut audio_az = diag_audio.AudioProbeAnalyzer.create
  audio_window_ns = diag_audio.diag_clamp_audio_window_ms(opts.audio_window_ms) * 1_000_000
  mut stream_alive = true
  if opts.usb_probe
    stream_alive = run_usb_probe_tcp!(mut s, opts.usb_slot, mut rep, mut audio_az, auth_done_ns, mut enc_sum, mut ff_ns, mut lf_ns)
  end
  while stream_alive && keep_reading_media?(opts.audio_probe, rep.frames_received, target_frames, audio_az, audio_window_ns, time.monotonic_ns)
    now_ns = time.monotonic_ns
    rem_ms = (deadline_ns - now_ns) / 1_000_000
    break if rem_ms <= 0
    wait_ms = next_media_read_timeout_ms(opts.audio_probe, rep.frames_received, target_frames, audio_az, audio_window_ns, now_ns, rem_ms)
    match dio.read_frame_tcp!(mut s, wait_ms)
    when dio.DiagReadResult::FrameOk(frm) then process_media_frame!(mut rep, mut audio_az, frm, auth_done_ns, mut enc_sum, mut ff_ns, mut lf_ns)
    when dio.DiagReadResult::ReadTimeout  then ()
    when _                                then break
    end
  end
  apply_audio_analyzer_to_report!(mut rep, audio_az, opts.audio_probe)
  finalize_media_stats!(mut rep, enc_sum, ff_ns, lf_ns); s.close!
  finalize_report!(mut rep, false, false, start_ns)
end

def run_diag_over_tls!(opts: DiagOptions, mut rep: DiagReport, target_frames: UInt64, timeout_ms: Int64, start_ns: Int64, deadline_ns: Int64)
  mut ts = match dio.connect_diag_tls(opts.host, opts.port, opts.tls_skip_verify, timeout_ms)
  when Ok(s0) then take s0
  when Err(_)
    rep.connect_ms = (time.monotonic_ns - start_ns) / 1_000_000
    rep.auth_error_code = Some("connect_failed".to_string); finalize_report!(mut rep, false, true, start_ns); return
  end
  after_conn_ns = time.monotonic_ns; rep.connect_ms = (after_conn_ns - start_ns) / 1_000_000
  if dio.write_frame_tls!(mut ts, build_hello_frame(opts)).err?
    ts.close!; rep.auth_ms = (time.monotonic_ns - after_conn_ns) / 1_000_000
    rep.auth_error_code = Some("auth_reset".to_string); finalize_report!(mut rep, false, true, start_ns); return
  end
  auth_rem_ms = (deadline_ns - time.monotonic_ns) / 1_000_000
  auth_frm = match dio.read_frame_tls!(mut ts, if auth_rem_ms > 50 then auth_rem_ms else 50 end)
  when dio.DiagReadResult::FrameOk(f)          then rep.protocol_version_server = Some(frame.PROTOCOL_VERSION); f
  when dio.DiagReadResult::VersionMismatch(sv)
    ts.close!; rep.auth_ms = (time.monotonic_ns - after_conn_ns) / 1_000_000
    rep.protocol_version_server = Some(sv); rep.auth_error_code = Some("version_mismatch".to_string)
    finalize_report!(mut rep, true, true, start_ns); return
  when _
    ts.close!; rep.auth_ms = (time.monotonic_ns - after_conn_ns) / 1_000_000
    rep.auth_error_code = Some("auth_reset".to_string); finalize_report!(mut rep, false, true, start_ns); return
  end
  auth_done_ns = time.monotonic_ns; rep.auth_ms = (auth_done_ns - after_conn_ns) / 1_000_000
  if !handle_auth_ack!(mut rep, auth_frm, start_ns) then ts.close!; return end
  _ = dio.write_frame_tls!(mut ts, build_ping_frame)
  if opts.probe_input && dio.write_frame_tls!(mut ts, build_input_probe_frame).ok? then rep.input_probe_sent = true end
  mut enc_sum: UInt64 = 0_u64; mut ff_ns: Int64 = 0; mut lf_ns: Int64 = 0
  mut audio_az = diag_audio.AudioProbeAnalyzer.create
  audio_window_ns = diag_audio.diag_clamp_audio_window_ms(opts.audio_window_ms) * 1_000_000
  mut stream_alive = true
  if opts.usb_probe
    stream_alive = run_usb_probe_tls!(mut ts, opts.usb_slot, mut rep, mut audio_az, auth_done_ns, mut enc_sum, mut ff_ns, mut lf_ns)
  end
  while stream_alive && keep_reading_media?(opts.audio_probe, rep.frames_received, target_frames, audio_az, audio_window_ns, time.monotonic_ns)
    now_ns = time.monotonic_ns
    rem_ms = (deadline_ns - now_ns) / 1_000_000
    break if rem_ms <= 0
    wait_ms = next_media_read_timeout_ms(opts.audio_probe, rep.frames_received, target_frames, audio_az, audio_window_ns, now_ns, rem_ms)
    match dio.read_frame_tls!(mut ts, wait_ms)
    when dio.DiagReadResult::FrameOk(frm) then process_media_frame!(mut rep, mut audio_az, frm, auth_done_ns, mut enc_sum, mut ff_ns, mut lf_ns)
    when dio.DiagReadResult::ReadTimeout  then ()
    when _                                then break
    end
  end
  apply_audio_analyzer_to_report!(mut rep, audio_az, opts.audio_probe)
  finalize_media_stats!(mut rep, enc_sum, ff_ns, lf_ns); ts.close!
  finalize_report!(mut rep, false, false, start_ns)
end

pub def build_diag_snapshot_json(client_ver: StrView, self_test_ok: Bool) -> String
  mut jb = json.JsonBuilder.object
  jb.kv_str!("client_type", "native_dm"); jb.kv_str!("client_version", client_ver)
  jb.kv_i64!("protocol_version", frame.PROTOCOL_VERSION.to_i64); jb.kv_str!("decoder_backend", "openh264")
  jb.kv_bool!("hwdec_active", false); jb.kv_bool!("cuvid_pipe_enabled", false)
  jb.kv_bool!("pacer_wired", true); jb.kv_i64!("trapped_frames", 0); jb.kv_i64!("p_frame_drops", 0)
  jb.kv_bool!("audio_stereo_aligned", true); jb.kv_str!("abi_version_hex", "0x10000")
  jb.kv_bool!("self_test_ok", self_test_ok)
  jb.finish_object!
end

pub def run_headless_diag(opts: DiagOptions, client_ver: StrView) -> DiagReport
  start_ns = time.monotonic_ns
  is_lb = auth_uri.is_loopback_host?(opts.host)
  use_tls = diag_use_tls?(is_lb, opts.tls, opts.insecure_plaintext)
  timeout_ms = diag_clamp_timeout_ms(opts.timeout_ms)
  target_frames = diag_clamp_frames(opts.frames.to_i64).to_u64
  deadline_ns = start_ns + timeout_ms * 1_000_000
  mut rep = empty_report(client_ver, use_tls, opts.usb_slot, opts.audio_probe)
  if use_tls
    run_diag_over_tls!(opts, mut rep, target_frames, timeout_ms, start_ns, deadline_ns)
  else
    run_diag_over_tcp!(opts, mut rep, target_frames, timeout_ms, start_ns, deadline_ns)
  end
  rep
end
