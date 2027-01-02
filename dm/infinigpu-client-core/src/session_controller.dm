# InfiniGPU Client Core — 1-Click `infinibay://connect` Session Controller & Wire Framing
# Owns:    ClientConnectionPlan (URI/.infinibay), fail-closed TLS policy, ClientSessionController & TCP frame I/O
# Flow:    URI/ConnectionFile -> ClientConnectionPlan -> ClientSessionController -> TCP frames <-> host
# Failure: Returns descriptive Result::Err on invalid URI/video/TCP; AuthFailed disables auto-reconnect
# Debug:   Set INFINIGPU_DEBUG=auth,net,video; inspect `last_error` & `phase` transitions
#
# Integrates all `no_alloc` verified core engines (`video_decoder`, `telemetry_abr`,
# `input_state`, `media_devices`) with `infinigpu_proto` (`frame`, `messages`, `auth_uri`):
#   - 1-click `infinibay://connect?...` URI & `.infinibay` JSON `ConnectionFile` planner
#   - Fail-closed TLS-by-default policy (plaintext TCP permitted ONLY for loopback + explicit flag)
#   - `parse_vid_pid` (`"045e:02ea"` / `"0x045e:0x02ea"`) & `validate_video_frame_packet`
#   - `ClientSessionController` managing lifecycle (`Disconnected` -> `Authenticating` -> `Active`
#     -> `Reconnecting` -> `AuthFailed` -> `Closed`), single-use `session_token` reconnect,
#     `AuthHello`/`AuthAck`, `VideoFramePacket`, `Ping`/`Pong`, `BitrateFeedback`, `InputEvent`,
#     `MonitorLayoutMsg`, `CursorShapePacket`, `FileTransfer*`, and `UsbRedirControl`.

module InfiniGpuClientSessionController

import std.net as net
import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages
import infinigpu_proto.auth_uri as auth_uri
import infinigpu_proto.debug_trace as debug_trace

import video_decoder as vdec
import telemetry_abr as tabr
import input_state as inp
import media_devices as mdev

const ASCII_DIGIT_0: UInt8 = 48_u8
const ASCII_DIGIT_9: UInt8 = 57_u8
const ASCII_UPPER_A: UInt8 = 65_u8
const ASCII_UPPER_F: UInt8 = 70_u8
const ASCII_LOWER_A: UInt8 = 97_u8
const ASCII_LOWER_F: UInt8 = 102_u8
const HEX_UPPER_OFFSET: UInt8 = 55_u8 # 'A' (65) - 10
const HEX_LOWER_OFFSET: UInt8 = 87_u8 # 'a' (97) - 10
const TCP_READ_CHUNK_MAX: Int64 = 65_536

# ============================================================================
# Formally Verified Transport Security & Reconnect Policy Kernels
# ============================================================================

# Security invariant matching `cli.rs`/`protocol.rs`:
# Non-loopback hosts ALWAYS require TLS regardless of `--insecure-allow-plaintext`.
pub verified total def client_requires_tls?(host_is_loopback: Bool, insecure_allow_plaintext: Bool) -> res: Bool
  ensures (!host_is_loopback ==> res)
  ensures (!insecure_allow_plaintext ==> res)
  ensures (host_is_loopback && insecure_allow_plaintext ==> !res)

  !(host_is_loopback && insecure_allow_plaintext)
end

# Transient errors (network drop, timeout) allow auto-reconnect when enabled;
# `AuthRejected` is NEVER auto-retried (prevents hammering host with invalid/expired ticket).
pub verified total def should_auto_reconnect?(is_transient_err: Bool, auto_reconnect_enabled: Bool) -> res: Bool
  ensures (!is_transient_err ==> !res)
  ensures (!auto_reconnect_enabled ==> !res)

  is_transient_err && auto_reconnect_enabled
end

# ============================================================================
# Helpers: `parse_vid_pid` (`usb.rs:56-76`) & `validate_video_frame_packet` (`stats.rs:14-58`)
# ============================================================================

def parse_hex_u16_strict(s: StrView) -> Option[UInt16]
  t = s.trim
  body = if t.starts_with?("0x") || t.starts_with?("0X")
    t.slice_bytes(2, t.byte_len)
  else
    t
  end
  return None if body.byte_len == 0 || body.byte_len > 4
  mut acc: UInt32 = 0_u32
  for i in 0...body.byte_len
    b = body[i]
    d: UInt32 = if b >= ASCII_DIGIT_0 && b <= ASCII_DIGIT_9
      (b - ASCII_DIGIT_0).to_u32
    elsif b >= ASCII_UPPER_A && b <= ASCII_UPPER_F
      (b - HEX_UPPER_OFFSET).to_u32
    elsif b >= ASCII_LOWER_A && b <= ASCII_LOWER_F
      (b - HEX_LOWER_OFFSET).to_u32
    else
      return None
    end
    acc = (acc << 4_u32) | d
  end
  Some(acc.to_u16)
end

pub def parse_vid_pid(raw: StrView) -> Result[(UInt16, UInt16), String]
  t = raw.trim
  cpos = match t.find_char(':')
  when Some(idx) then idx
  when None      then return Err("expected VID:PID hex format (e.g. 045e:02ea)")
  end
  vid_s = t.slice_bytes(0, cpos)
  pid_s = t.slice_bytes(cpos + 1, t.byte_len)
  vid = match parse_hex_u16_strict(vid_s)
  when Some(v) then v
  when None    then return Err("invalid hex vendor ID")
  end
  pid = match parse_hex_u16_strict(pid_s)
  when Some(p) then p
  when None    then return Err("invalid hex product ID")
  end
  Ok((vid, pid))
end

pub def validate_video_frame_packet(pkt: messages.VideoFramePacket) -> Result[Unit, String]
  if !vdec.is_valid_video_dims?(pkt.width, pkt.height)
    return Err("video frame has invalid dimensions")
  end
  match pkt.codec
  when frame.VideoCodec::H264, frame.VideoCodec::Hevc
    if vdec.has_valid_annex_b_bytes?(pkt.data.as_bytes)
      Ok(Unit)
    else
      Err("video frame missing valid Annex-B start code")
    end
  when frame.VideoCodec::Av1
    if pkt.data.size > 0_u64
      Ok(Unit)
    else
      Err("AV1 frame payload is empty")
    end
  when frame.VideoCodec::RawBgra
    expected = vdec.raw_bgra_expected_bytes(pkt.width, pkt.height)
    if pkt.data.size == expected
      Ok(Unit)
    else
      Err("RawBgra frame byte length mismatch")
    end
  end
end

# ============================================================================
# 1-Click `infinibay://connect` & `.infinibay` Connection Plan
# ============================================================================

pub struct ClientConnectionPlan
  host: String
  port: UInt16
  vm_id: String
  ticket: String
  display_name: String
  use_tls: Bool
  preferred_codec: frame.VideoCodec
  width: UInt16
  height: UInt16
  fps: UInt16
  auto_reconnect: Bool
end

impl ClientConnectionPlan
  pub def from_uri(
    raw_uri: StrView,
    insecure_allow_plaintext: Bool,
    preferred_codec: frame.VideoCodec,
    width: UInt16,
    height: UInt16,
    fps: UInt16
  ) -> Result[ClientConnectionPlan, String]
    parsed = try auth_uri.parse_connection_uri(raw_uri)
    vm_id = match parsed.vm_id
    when Some(v) then if v.byte_len > 0 then v else "vm-01".to_string end
    when None    then "vm-01".to_string
    end
    ticket = parsed.ticket
    is_lb = auth_uri.is_loopback_host?(parsed.host)
    use_tls = client_requires_tls?(is_lb, insecure_allow_plaintext)
    cw = inp.clamp_even_width(width.to_u32).to_u16
    ch = inp.clamp_even_height(height.to_u32).to_u16
    cfps = if fps < 1_u16 then 60_u16 elsif fps > 240_u16 then 240_u16 else fps end
    Ok(ClientConnectionPlan.new(
      host: parsed.host,
      port: parsed.port,
      vm_id: vm_id,
      ticket: ticket,
      display_name: parsed.name ?? "",
      use_tls: use_tls,
      preferred_codec: preferred_codec,
      width: cw,
      height: ch,
      fps: cfps,
      auto_reconnect: true
    ))
  end

  pub def from_connection_file_json(
    raw_json: StrView,
    insecure_allow_plaintext: Bool
  ) -> Result[ClientConnectionPlan, String]
    cf = try auth_uri.ConnectionFile.from_json(raw_json)
    try cf.validate
    return Err("connection file missing host or vm_id") if cf.host.byte_len == 0 || cf.vm_id.byte_len == 0
    is_lb = auth_uri.is_loopback_host?(cf.host)
    use_tls = client_requires_tls?(is_lb, insecure_allow_plaintext)
    Ok(ClientConnectionPlan.new(
      host: cf.host,
      port: cf.port,
      vm_id: cf.vm_id,
      ticket: cf.ticket,
      display_name: cf.vm_name ?? "",
      use_tls: use_tls,
      preferred_codec: frame.VideoCodec::H264,
      width: 1920_u16,
      height: 1080_u16,
      fps: 60_u16,
      auto_reconnect: true
    ))
  end
end

# ============================================================================
# Unified Client Session Controller
# ============================================================================

pub enum ClientConnPhase =
  | PhaseDisconnected
  | PhaseAuthenticating
  | PhaseActive
  | PhaseReconnecting
  | PhaseAuthFailed
  | PhaseClosed

pub struct ClientSessionController
  plan: ClientConnectionPlan
  phase: ClientConnPhase
  session_id: String
  gpu_name: String
  reconnect_token: Option[String]
  tx_seq: UInt32
  active_codec: frame.VideoCodec
  hwdec_mode: UInt8
  video: vdec.VideoJitterPacer
  telemetry: tabr.ClientTelemetryState
  input: inp.ClientInputState
  audio: mdev.AudioPlayoutController
  file_xfer: mdev.FileTransferTracker
  usb: mdev.UsbRedirSessionState
  last_cursor_valid: Bool
  last_cursor_hot_x: UInt16
  last_cursor_hot_y: UInt16
  last_error: String
end

impl ClientSessionController
  pub def create(plan: ClientConnectionPlan, hwdec_mode: UInt8, now_ms: UInt64) -> ClientSessionController
    hwm = if hwdec_mode > 2_u8 then vdec.HWDEC_MODE_OFF else hwdec_mode end
    codec_b = frame.video_codec_to_u8(plan.preferred_codec)
    w = plan.width
    h = plan.height
    fps = plan.fps
    pref_c = plan.preferred_codec
    ClientSessionController.new(
      plan: plan,
      phase: ClientConnPhase::PhaseDisconnected,
      session_id: "",
      gpu_name: "",
      reconnect_token: None,
      tx_seq: 1_u32,
      active_codec: pref_c,
      hwdec_mode: hwm,
      video: vdec.VideoJitterPacer.create(fps, codec_b),
      telemetry: tabr.ClientTelemetryState.create(now_ms),
      input: inp.ClientInputState.create(w, h, 1_u8),
      audio: mdev.AudioPlayoutController.create(48_000_u32, 2_u8),
      file_xfer: mdev.FileTransferTracker.idle,
      usb: mdev.UsbRedirSessionState.empty,
      last_cursor_valid: false,
      last_cursor_hot_x: 0_u16,
      last_cursor_hot_y: 0_u16,
      last_error: ""
    )
  end

  pub def next_seq! -> UInt32
    s = @tx_seq
    @tx_seq = @tx_seq + 1_u32
    s
  end

  pub def build_auth_hello_frame! -> messages.Frame
    @phase = ClientConnPhase::PhaseAuthenticating
    hello = messages.AuthHello.new(
      ticket: @plan.ticket.clone,
      client_kind: frame.ClientKind::Viewer,
      vm_id: @plan.vm_id.clone,
      preferred_gpu: None,
      preferred_codec: Some(@plan.preferred_codec),
      width: Some(@plan.width),
      height: Some(@plan.height),
      fps: Some(@plan.fps),
      vram_min_mb: None,
      vram_max_mb: None,
      session_token: match @reconnect_token
        when Some(t) then Some(t.clone)
        when None    then None
      end
    )
    messages.Frame.from_json_str(frame.MsgType::AuthHello, self.next_seq!, hello.to_json)
  end

  pub def on_auth_ack!(ack: messages.AuthAck) -> Result[Unit, String]
    if !ack.ok
      @phase = ClientConnPhase::PhaseAuthFailed
      msg = ack.error ?? "authentication rejected"
      @last_error = msg.clone
      return Err(msg)
    end
    @phase = ClientConnPhase::PhaseActive
    @session_id = ack.session_id.clone
    @gpu_name = ack.gpu_name.clone
    @active_codec = ack.codec
    match ack.session_token
    when Some(t)
      if t.byte_len > 0
        @reconnect_token = Some(t.clone)
      end
    when None
      ()
    end
    @input.update_stream_size!(ack.width, ack.height)
    @telemetry.reset_backoff!
    @video.force_idr_recovery!
    Ok(Unit)
  end

  pub def on_video_frame!(pkt: messages.VideoFramePacket, arrival_us: UInt64, queue_depth: UInt32) -> UInt8
    valid = validate_video_frame_packet(pkt).ok?
    @telemetry.record_frame!(pkt.data.size, pkt.encode_us, pkt.is_keyframe, valid)
    return vdec.PACKET_ACTION_DROP_INVALID if !valid
    @active_codec = pkt.codec
    @input.update_stream_size!(pkt.width, pkt.height)
    @video.decide_packet!(
      pkt.frame_id,
      pkt.timestamp_us,
      arrival_us,
      pkt.width,
      pkt.height,
      frame.video_codec_to_u8(pkt.codec),
      pkt.is_keyframe,
      queue_depth
    )
  end

  pub def build_ping_frame!(now_us: UInt64) -> messages.Frame
    @telemetry.record_ping_sent!
    pp = messages.PingPong.new(client_ts_us: now_us, server_ts_us: 0_u64)
    messages.Frame.from_json_str(frame.MsgType::Ping, self.next_seq!, pp.to_json)
  end

  pub def on_pong!(pong: messages.PingPong, received_us: UInt64) -> UInt64
    rtt = if received_us >= pong.client_ts_us then received_us - pong.client_ts_us else 0_u64 end
    @telemetry.record_rtt!(rtt)
    rtt
  end

  pub def poll_bitrate_feedback_frame!(now_ms: UInt64, total_dropped: UInt64) -> Option[messages.Frame]
    sample = @telemetry.poll_bitrate_feedback!(now_ms, total_dropped)
    return None if sample.due == 0_u8
    fb = messages.BitrateFeedback.new(
      target_kbps: sample.target_kbps,
      dropped_frames: sample.dropped_delta,
      rtt_us: sample.rtt_us
    )
    Some(messages.Frame.from_json_str(frame.MsgType::BitrateFeedback, self.next_seq!, fb.to_json))
  end

  pub def on_monitor_layout!(layout: messages.MonitorLayoutMsg) -> UInt8
    cnt = if layout.monitors.size == 0_u64
      1_u8
    elsif layout.monitors.size > 8_u64
      8_u8
    else
      layout.monitors.size.to_u8
    end
    @input.set_monitor_count!(cnt)
    @input.selected_monitor
  end

  pub def on_cursor_shape!(pkt: messages.CursorShapePacket) -> Bool
    res = mdev.validate_cursor_surface(pkt.width, pkt.height, pkt.hotspot_x, pkt.hotspot_y, pkt.rgba.size)
    @last_cursor_valid = res.valid == 1_u8
    @last_cursor_hot_x = res.clamped_hot_x
    @last_cursor_hot_y = res.clamped_hot_y
    @last_cursor_valid
  end

  pub def on_disconnect!(reason: StrView, is_transient: Bool) -> Option[UInt64]
    @last_error = reason.to_string
    @audio.reset!
    @usb.detach_all!
    if should_auto_reconnect?(is_transient, @plan.auto_reconnect)
      @phase = ClientConnPhase::PhaseReconnecting
      Some(@telemetry.record_reconnect_attempt!)
    else
      @phase = if is_transient then ClientConnPhase::PhaseClosed else ClientConnPhase::PhaseAuthFailed end
      None
    end
  end
end

# Live TCP frame exchange helpers for end-to-end client-core <-> host wire testing.
pub def client_write_frame_tcp!(mut stream: net.TcpStream, frm: messages.Frame) -> Result[Unit, String]
  wire = match frm.encode_wire
  when Ok(b)  then b
  when Err(_) then return Err("client frame encode failed")
  end
  match stream.write_all!(wire.as_bytes)
  when Ok(_)  then Ok(Unit)
  when Err(e) then Err("client tcp write failed: #{e.message}")
  end
end

pub def client_read_frame_tcp!(mut stream: net.TcpStream) -> Result[messages.Frame, String]
  mut hdr_buf = Array[UInt8].with_capacity(frame.HEADER_LEN)
  mut chunk = Array[UInt8].new
  while hdr_buf.size < frame.HEADER_LEN
    want = (frame.HEADER_LEN - hdr_buf.size).to_i64
    chunk.clear!
    n = match stream.read!(mut chunk, want)
    when Ok(k)  then k
    when Err(e) then return Err("client tcp read failed: #{e.message}")
    end
    return Err("unexpected EOF reading frame header") if n <= 0
    for i in 0...n
      hdr_buf.push!(chunk[i])
    end
  end
  hdr = match frame.decode_frame_header_limited(hdr_buf.as_bytes, frame.MAX_PAYLOAD_LEN)
  when Ok(h)  then h
  when Err(_) then return Err("invalid frame header")
  end
  mt = match hdr.message_type
  when Ok(t)  then t
  when Err(_) then return Err("unknown message type: #{debug_trace.msg_type_byte_name(hdr.msg_type)} (0x#{hdr.msg_type})")
  end
  plen = hdr.payload_len.to_u64
  mut pl = Array[UInt8].with_capacity(plen)
  while pl.size < plen
    rem = (plen - pl.size).to_i64
    want = if rem > TCP_READ_CHUNK_MAX then TCP_READ_CHUNK_MAX else rem end
    chunk.clear!
    n = match stream.read!(mut chunk, want)
    when Ok(k)  then k
    when Err(e) then return Err("client tcp payload read failed: #{e.message}")
    end
    return Err("unexpected EOF reading frame payload") if n <= 0
    for i in 0...n
      pl.push!(chunk[i])
    end
  end
  Ok(messages.Frame.new(msg_type: mt, flags: hdr.flags, seq: hdr.seq, payload: pl))
end
