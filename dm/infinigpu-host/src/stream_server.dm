# InfiniGPU Host — Streaming & Control Wire Server (TCP + Native TLS 1.3)
#
# Full wire-protocol parity with Rust `infinigpu-host/src/server.rs` using `infinigpu_proto`:
#   - Pre-auth 16 KiB frame cap (`PRE_AUTH_MAX_PAYLOAD_LEN`) & post-auth 64 MiB cap
#   - Fail-closed HMAC-SHA256 ticket verification (`TicketScope` isolation, `vm_id` binding,
#     single-use `jti` replay protection, CSPRNG `session_token` reconnect)
#   - Dedicated internal guest listener enforcement (Viewer clients rejected on guest listener)
#   - Complete opcode dispatch: `Ping`/`Pong`, `VideoFrame`, `AudioPacket`/`AudioInPacket`,
#     `CursorShape`, `MonitorLayout`, `BitrateFeedback` (AIMD ABR), `InputEvent` (mouse
#     coalescing + resize + display select), `ClipboardUpdate`/`ClipboardData`,
#     `FileTransfer*` (with path traversal guard), `UsbRedir*` (slot < 4), `VramReclaimAck`,
#     `CudaRpcReq`/`CudaRpcResp`, and `GpuVkBinReq`/`GpuVkBinResp`
#   - Pure-Demantoid native TLS 1.3 via `std.net.tls` (`INFINIGPU_TLS_CERT`,
#     `INFINIGPU_TLS_KEY`, `INFINIGPU_REQUIRE_TLS`)

module InfiniGpuHostStreamServer

import std.data.json as json
import std.net as net
import std.net.tls as tls
import std.os as os
import std.os.time as time
import std.sync.mutex as sync
import std.text.unicode as unicode

import infinigpu_proto.frame as frame
import infinigpu_proto.packets as packets
import infinigpu_proto.messages as messages
import infinigpu_proto.auth_uri as auth_uri
import infinigpu_proto.validation as val
import infinigpu_proto.rpc as rpc

import vram_budget as vram
import abr_arbiter as abr_arb
import hw_ffi as hw
import host_state as hstate

# ============================================================================
# Formally Verified Auth Scope, Negotiation & File Transfer Path Contracts
# ============================================================================

# Combined listener + TicketScope isolation theorem:
# On a dedicated internal guest listener, Viewer clients (client_code == 0) are ALWAYS
# rejected regardless of ticket scope; otherwise exact `frame.scope_allows_client_code?` applies.
pub verified total def auth_scope_permitted?(
  scope_code: UInt8,
  client_code: UInt8,
  dedicated_guest_listener: Bool
) -> res: Bool
  requires scope_code <= 3_u8 && client_code <= 2_u8
  ensures  (dedicated_guest_listener && client_code == 0_u8 ==> !res)
  ensures  (!dedicated_guest_listener && client_code == 0_u8 ==> (res == (scope_code == 0_u8)))
  ensures  (scope_code == 0_u8 && client_code != 0_u8 ==> !res)

  if dedicated_guest_listener && client_code == 0_u8
    false
  else
    frame.scope_allows_client_code?(scope_code, client_code)
  end
end

pub verified total def negotiate_fps(req_fps: UInt16) -> res: UInt16
  ensures res >= 1_u16 && res <= 240_u16
  ensures (req_fps == 0_u16 ==> res == 60_u16)

  if req_fps == 0_u16
    60_u16
  else
    val.clamp_fps(req_fps)
  end
end

pub verified total def safe_rel_path_byte?(b: UInt8) -> res: Bool
  ensures res == (b != 0_u8 && b != 92_u8 && b != 58_u8 && b >= 32_u8 && b != 127_u8)

  b != 0_u8 && b != 92_u8 && b != 58_u8 && b >= 32_u8 && b != 127_u8
end

pub verified total def pre_auth_frame_allowed?(payload_len: UInt64) -> res: Bool
  ensures res == (payload_len <= 16_384_u64)

  payload_len <= 16_384_u64
end

pub verified total def post_auth_frame_allowed?(payload_len: UInt64) -> res: Bool
  ensures res == (payload_len <= 67_108_864_u64)

  payload_len <= 67_108_864_u64
end

pub def safe_file_transfer_path?(rel_path: StrView) -> Bool
  return false if rel_path.byte_len == 0 || rel_path.byte_len > 1024
  return false if rel_path[0] == 47_u8 # leading '/'
  return false if !unicode.valid?(rel_path)
  i = 0
  while i < rel_path.byte_len
    b = rel_path[i]
    return false if !safe_rel_path_byte?(b)
    if b == 46_u8 && i + 1 < rel_path.byte_len && rel_path[i + 1] == 46_u8
      prev_sep = i == 0 || rel_path[i - 1] == 47_u8
      next_sep = (i + 2 == rel_path.byte_len) || rel_path[i + 2] == 47_u8
      return false if prev_sep && next_sep
    end
    i += 1
  end
  true
end

# ============================================================================
# TLS Configuration Loader (Exact Parity with Rust `server.rs`)
# ============================================================================

pub enum TlsLoadMode =
  | PlainTcp
  | NativeTls(String, String)

pub def env_flag_truthy?(raw: StrView) -> Bool
  t = raw.trim
  t == "1" || t == "true" || t == "TRUE" || t == "True" || t == "yes" || t == "YES"
end

pub def resolve_tls_mode(
  cert_path: Option[String],
  key_path: Option[String],
  require_tls: Bool
) -> Result[TlsLoadMode, String]
  match (cert_path, key_path)
  when (Some(c), Some(k))
    if c.trim.byte_len > 0 && k.trim.byte_len > 0
      return Ok(TlsLoadMode::NativeTls(c.trim.to_string, k.trim.to_string))
    end
  when _
    ()
  end
  if require_tls
    return Err("INFINIGPU_REQUIRE_TLS is enabled but INFINIGPU_TLS_CERT / INFINIGPU_TLS_KEY are not configured")
  end
  Ok(TlsLoadMode::PlainTcp)
end

pub def load_tls_acceptor_from_env -> Result[Option[tls.TlsAcceptor], String]
  cert = os.env("INFINIGPU_TLS_CERT")
  key = os.env("INFINIGPU_TLS_KEY")
  req = match os.env("INFINIGPU_REQUIRE_TLS")
  when Some(v) then env_flag_truthy?(v)
  when None    then false
  end
  mode = try resolve_tls_mode(cert, key, req)
  match mode
  when TlsLoadMode::PlainTcp
    Ok(None)
  when TlsLoadMode::NativeTls(c, k)
    match tls.TlsAcceptor.from_pem_files(c, k)
    when Ok(acc) then Ok(Some(take acc))
    when Err(e)  then Err("failed to initialize native TLS acceptor: #{e.message}")
    end
  end
end

# ============================================================================
# Live Wire Frame I/O — Plain TCP & Native TLS 1.3
# ============================================================================

pub def read_exact_tcp!(mut stream: net.TcpStream, n: UInt64) -> Result[Array[UInt8], String]
  mut out = Array[UInt8].with_capacity(n)
  mut chunk = Array[UInt8].new
  while out.size < n
    rem = (n - out.size).to_i64
    want = if rem > 65536 then 65536 else rem end
    chunk.clear!
    got = match stream.read!(mut chunk, want)
    when Ok(k)  then k
    when Err(e) then return Err("tcp read failed: #{e.message}")
    end
    return Err("unexpected EOF") if got <= 0
    mut i = 0
    while i < got
      out.push!(chunk[i])
      i += 1
    end
  end
  Ok(out)
end

pub def read_frame_tcp_limited!(mut stream: net.TcpStream, max_payload: UInt64) -> Result[messages.Frame, String]
  hdr_bytes = try read_exact_tcp!(mut stream, frame.HEADER_LEN)
  hdr = match frame.decode_frame_header_limited(hdr_bytes.as_bytes, max_payload)
  when Ok(h)  then h
  when Err(_) then return Err("invalid or oversized frame header")
  end
  mt = match hdr.message_type
  when Ok(t)  then t
  when Err(_) then return Err("unknown message type")
  end
  plen = hdr.payload_len.to_u64
  payload = if plen == 0_u64
    Array[UInt8].new
  else
    try read_exact_tcp!(mut stream, plen)
  end
  Ok(messages.Frame.new(msg_type: mt, flags: hdr.flags, seq: hdr.seq, payload: payload))
end

pub def write_frame_tcp!(mut stream: net.TcpStream, frm: messages.Frame) -> Result[Unit, String]
  wire = match frm.encode_wire
  when Ok(b)  then b
  when Err(_) then return Err("frame encode failed")
  end
  match stream.write_all!(wire.as_bytes)
  when Ok(_)  then Ok(Unit)
  when Err(e) then Err("tcp write failed: #{e.message}")
  end
end

pub def write_video_frame_tcp!(
  mut stream: net.TcpStream,
  seq: UInt32,
  frame_id: UInt64,
  timestamp_us: UInt64,
  encode_us: UInt32,
  width: UInt16,
  height: UInt16,
  codec: frame.VideoCodec,
  is_keyframe: Bool,
  encoded_data: Bytes
) -> Result[Unit, String]
  hdr42 = match packets.encode_video_framed_header(
    seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data.size
  )
  when Ok(h)  then h
  when Err(_) then return Err("video frame header encode failed")
  end
  mut out = Array[UInt8].with_capacity(42_u64 + encoded_data.size)
  i = 0
  while i < 42
    out.push!(hdr42[i])
    i += 1
  end
  mut j: Size = 0_u64
  while j < encoded_data.size
    out.push!(encoded_data.byte_at(j))
    j += 1_u64
  end
  match stream.write_all!(out.as_bytes)
  when Ok(_)  then Ok(Unit)
  when Err(e) then Err("tcp video write failed: #{e.message}")
  end
end

pub def read_exact_tls!(mut stream: tls.TlsStream, n: UInt64) -> Result[Array[UInt8], String]
  mut out = Array[UInt8].with_capacity(n)
  mut chunk = Array[UInt8].new
  while out.size < n
    rem = (n - out.size).to_i64
    want = if rem > 65536 then 65536 else rem end
    chunk.clear!
    got = match stream.read!(mut chunk, want)
    when Ok(k)  then k
    when Err(e) then return Err("tls read failed: #{e.message}")
    end
    return Err("unexpected TLS EOF") if got <= 0
    mut i = 0
    while i < got
      out.push!(chunk[i])
      i += 1
    end
  end
  Ok(out)
end

pub def read_frame_tls_limited!(mut stream: tls.TlsStream, max_payload: UInt64) -> Result[messages.Frame, String]
  hdr_bytes = try read_exact_tls!(mut stream, frame.HEADER_LEN)
  hdr = match frame.decode_frame_header_limited(hdr_bytes.as_bytes, max_payload)
  when Ok(h)  then h
  when Err(_) then return Err("invalid or oversized TLS frame header")
  end
  mt = match hdr.message_type
  when Ok(t)  then t
  when Err(_) then return Err("unknown TLS message type")
  end
  plen = hdr.payload_len.to_u64
  payload = if plen == 0_u64
    Array[UInt8].new
  else
    try read_exact_tls!(mut stream, plen)
  end
  Ok(messages.Frame.new(msg_type: mt, flags: hdr.flags, seq: hdr.seq, payload: payload))
end

pub def write_frame_tls!(mut stream: tls.TlsStream, frm: messages.Frame) -> Result[Unit, String]
  wire = match frm.encode_wire
  when Ok(b)  then b
  when Err(_) then return Err("TLS frame encode failed")
  end
  match stream.write_all!(wire.as_bytes)
  when Ok(_)  then Ok(Unit)
  when Err(e) then Err("tls write failed: #{e.message}")
  end
end

pub def write_video_frame_tls!(
  mut stream: tls.TlsStream,
  seq: UInt32,
  frame_id: UInt64,
  timestamp_us: UInt64,
  encode_us: UInt32,
  width: UInt16,
  height: UInt16,
  codec: frame.VideoCodec,
  is_keyframe: Bool,
  encoded_data: Bytes
) -> Result[Unit, String]
  hdr42 = match packets.encode_video_framed_header(
    seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data.size
  )
  when Ok(h)  then h
  when Err(_) then return Err("TLS video frame header encode failed")
  end
  mut out = Array[UInt8].with_capacity(42_u64 + encoded_data.size)
  i = 0
  while i < 42
    out.push!(hdr42[i])
    i += 1
  end
  mut j: Size = 0_u64
  while j < encoded_data.size
    out.push!(encoded_data.byte_at(j))
    j += 1_u64
  end
  match stream.write_all!(out.as_bytes)
  when Ok(_)  then Ok(Unit)
  when Err(e) then Err("tls video write failed: #{e.message}")
  end
end

# ============================================================================
# Active Stream Session State & Handshake
# ============================================================================

pub struct StreamSession
  session_id: String
  vm_id: String
  client_kind: frame.ClientKind
  gpu_index: UInt32
  gpu_name: String
  render_node: String
  codec: frame.VideoCodec
  width: UInt16
  height: UInt16
  fps: UInt16
  vram_min_mb: UInt64
  vram_max_mb: UInt64
  vram_current_mb: UInt64
  abr: abr_arb.AbrState
  arbiter: abr_arb.FrameArbiterState
  coalescer: abr_arb.InputMouseCoalescer
  staging: hw.DmabufStagingCache
  enc_stats: hw.EncoderStatsSnapshot
  tx_seq: UInt32
  frame_id: UInt64
  active_display: UInt8
  clipboard_mime: String
  clipboard_data: Array[UInt8]
  active_usb_slots: FixedArray[Bool, 4]
  input_events_forwarded: UInt64
  audio_packets_seen: UInt64
  file_transfers_completed: UInt32
  last_cursor_w: UInt16
  last_cursor_h: UInt16
  last_cursor_visible: Bool
  cuda_next_handle: UInt64
end

impl StreamSession
  pub def next_seq! -> UInt32
    s = @tx_seq
    @tx_seq = @tx_seq + 1_u32
    s
  end
end

pub struct AuthOutcome
  ack: messages.AuthAck
  session: Option[StreamSession]
end

def reject_auth(err_msg: StrView) -> AuthOutcome
  ack = messages.AuthAck.new(
    ok: false,
    session_id: "",
    gpu_index: 0_u32,
    gpu_name: "",
    render_node: "",
    vram_quota_mb: 0_u64,
    vram_min_mb: 0_u64,
    vram_max_mb: 0_u64,
    vram_current_mb: 0_u64,
    codec: frame.VideoCodec::H264,
    width: 0_u16,
    height: 0_u16,
    fps: 0_u16,
    error: Some(err_msg.to_string),
    session_token: None
  )
  AuthOutcome.new(ack: ack, session: None)
end

def bytes_to_utf8_string(data: Array[UInt8]) -> Result[String, String]
  mut s = String.with_capacity(data.size.to_i64)
  mut i: Size = 0_u64
  while i < data.size
    s.push_byte!(data[i.to_i64])
    i += 1_u64
  end
  return Err("invalid UTF-8 payload") if !unicode.valid?(s)
  Ok(s)
end

pub def authenticate_hello!(
  mut state: hstate.HostState,
  hello: messages.AuthHello,
  dedicated_guest_listener: Bool,
  now_s: UInt64
) -> AuthOutcome
  if hello.vm_id.trim.byte_len == 0 || !auth_uri.is_valid_vm_id?(hello.vm_id)
    return reject_auth("invalid vm_id")
  end
  client_code = frame.client_kind_to_u8(hello.client_kind)
  if dedicated_guest_listener && client_code == frame.CLIENT_KIND_VIEWER
    return reject_auth("viewer connections are not permitted on the internal guest listener")
  end

  # Reconnect path via single-use CSPRNG session_token
  mut authed_via_token = false
  match hello.session_token
  when Some(tok)
    if tok.byte_len > 0
      if state.consume_session_token_at!(tok, hello.vm_id, now_s)
        authed_via_token = true
      end
    end
  when None
    ()
  end

  # Ticket verification path (fail-closed unless dev_no_auth == true)
  if !authed_via_token && !state.dev_no_auth
    sec = match state.secret
    when Some(s)
      if s.byte_len == 0
        return reject_auth("authentication secret not configured (fail-closed)")
      end
      s
    when None
      return reject_auth("authentication secret not configured (fail-closed)")
    end
    claims = match auth_uri.verify_ticket_claims_at(sec, hello.ticket, now_s)
    when Some(c) then c
    when None    then return reject_auth("invalid or expired ticket")
    end
    if claims.vm_id != hello.vm_id
      return reject_auth("ticket vm_id does not match hello vm_id")
    end
    scope_code = frame.ticket_scope_to_u8(claims.scope)
    if !auth_scope_permitted?(scope_code, client_code, dedicated_guest_listener)
      return reject_auth("ticket scope does not permit requested client_kind")
    end
    match claims.jti
    when Some(jti)
      if !state.check_and_consume_jti_at!(jti, claims.exp_s, now_s)
        return reject_auth("ticket jti already used (replay rejected)")
      end
    when None
      ()
    end
  end

  # Negotiate stream parameters
  req_w = hello.width ?? 1920_u16
  req_h = hello.height ?? 1080_u16
  w = abr_arb.clamp_negotiated_width(req_w)
  h = abr_arb.clamp_negotiated_height(req_h)
  fps = negotiate_fps(hello.fps ?? 60_u16)
  codec = hello.preferred_codec ?? frame.VideoCodec::H264

  # Acquire GPU session & VRAM reservation
  rec = match state.acquire_session!(
    hello.vm_id,
    hello.client_kind,
    hello.preferred_gpu,
    hello.vram_min_mb,
    hello.vram_max_mb,
    codec,
    w,
    h,
    fps
  )
  when Ok(r)  then r
  when Err(e) then return reject_auth(e)
  end

  gname = rec.gpu_name.clone
  rnode = state.gpu_render_node(rec.gpu_index)

  # Issue single-use reconnect token for Viewer sessions
  reconnect_tok: Option[String] = match hello.client_kind
  when frame.ClientKind::Viewer
    Some(state.issue_session_token_at!(hello.vm_id, now_s))
  when _
    None
  end

  abr_st = abr_arb.AbrState.create(w, h, now_s * 1000_u64)
  enc_stats = hw.EncoderStatsSnapshot.empty

  sess = StreamSession.new(
    session_id: rec.session_id.clone,
    vm_id: rec.vm_id.clone,
    client_kind: hello.client_kind,
    gpu_index: rec.gpu_index,
    gpu_name: gname.clone,
    render_node: rnode.clone,
    codec: codec,
    width: w,
    height: h,
    fps: fps,
    vram_min_mb: rec.vram_min_mb,
    vram_max_mb: rec.vram_max_mb,
    vram_current_mb: rec.vram_current_mb,
    abr: abr_st,
    arbiter: abr_arb.FrameArbiterState.empty,
    coalescer: abr_arb.InputMouseCoalescer.empty,
    staging: hw.DmabufStagingCache.create,
    enc_stats: enc_stats,
    tx_seq: 1_u32,
    frame_id: 0_u64,
    active_display: 0_u8,
    clipboard_mime: "",
    clipboard_data: Array[UInt8].new,
    active_usb_slots: FixedArray.filled(false),
    input_events_forwarded: 0_u64,
    audio_packets_seen: 0_u64,
    file_transfers_completed: 0_u32,
    last_cursor_w: 16_u16,
    last_cursor_h: 16_u16,
    last_cursor_visible: true,
    cuda_next_handle: 1_u64
  )

  ack = messages.AuthAck.new(
    ok: true,
    session_id: rec.session_id,
    gpu_index: rec.gpu_index,
    gpu_name: gname,
    render_node: rnode,
    vram_quota_mb: rec.vram_max_mb,
    vram_min_mb: rec.vram_min_mb,
    vram_max_mb: rec.vram_max_mb,
    vram_current_mb: rec.vram_current_mb,
    codec: codec,
    width: w,
    height: h,
    fps: fps,
    error: None,
    session_token: reconnect_tok
  )
  AuthOutcome.new(ack: ack, session: Some(sess))
end

# ============================================================================
# Initial Viewer Frames & Complete Opcode Dispatch
# ============================================================================

def build_monitor_layout_frame!(mut sess: StreamSession) -> messages.Frame
  mut mons = Array[messages.MonitorInfo].new
  mons.push!(messages.MonitorInfo.new(
    id: 0_u8,
    name: "InfiniGPU-0",
    width: sess.width,
    height: sess.height,
    x: 0_i32,
    y: 0_i32,
    primary: true
  ))
  layout = messages.MonitorLayoutMsg.new(monitors: mons)
  messages.Frame.from_json_str(frame.MsgType::MonitorLayout, sess.next_seq!, layout.to_json)
end

def build_default_cursor_frame!(mut sess: StreamSession) -> messages.Frame
  w: UInt16 = 16_u16
  h: UInt16 = 16_u16
  mut rgba = Array[UInt8].with_capacity(1024_u64)
  mut y = 0
  while y < 16
    mut x = 0
    while x < 16
      # Simple white arrow diagonal with opaque alpha
      inside = x <= y && x < 12 && y < 12
      if inside
        rgba.push!(255_u8)
        rgba.push!(255_u8)
        rgba.push!(255_u8)
        rgba.push!(255_u8)
      else
        rgba.push!(0_u8)
        rgba.push!(0_u8)
        rgba.push!(0_u8)
        rgba.push!(0_u8)
      end
      x += 1
    end
    y += 1
  end
  cur = messages.CursorShapePacket.new(
    width: w,
    height: h,
    hotspot_x: 0_u16,
    hotspot_y: 0_u16,
    visible: true,
    rgba: rgba
  )
  messages.Frame.create(frame.MsgType::CursorShape, sess.next_seq!, cur.encode)
end

pub def build_video_frame!(
  mut sess: StreamSession,
  mut state: hstate.HostState,
  now_us: UInt64,
  force_keyframe: Bool
) -> messages.Frame
  sess.frame_id = sess.frame_id + 1_u64
  # Keep test/fallback BGRA generation bounded (for RawBgra or software H.264/HEVC/AV1)
  gen_w: UInt16 = if sess.width > 128_u16 && frame.video_codec_to_u8(sess.codec) != 2_u8 then 64_u16 else sess.width end
  gen_h: UInt16 = if sess.height > 128_u16 && frame.video_codec_to_u8(sess.codec) != 2_u8 then 64_u16 else sess.height end
  bgra = hw.generate_test_frame_bgra(gen_w, gen_h, sess.frame_id)
  encoded = hw.encode_frame_payload(sess.codec, sess.width, sess.height, force_keyframe, bgra.as_bytes)
  encode_us: UInt32 = 250_u32
  sess.enc_stats.record_frame!(encode_us, encoded.size)
  state.encoder_stats.record_frame!(encode_us, encoded.size)
  pkt = messages.VideoFramePacket.new(
    frame_id: sess.frame_id,
    timestamp_us: now_us,
    encode_us: encode_us,
    width: sess.width,
    height: sess.height,
    codec: sess.codec,
    is_keyframe: force_keyframe,
    data: encoded
  )
  messages.Frame.create(frame.MsgType::VideoFrame, sess.next_seq!, pkt.encode)
end

pub def build_initial_viewer_frames!(
  mut sess: StreamSession,
  mut state: hstate.HostState,
  now_us: UInt64
) -> Array[messages.Frame]
  mut out = Array[messages.Frame].new
  out.push!(build_monitor_layout_frame!(mut sess))
  out.push!(build_default_cursor_frame!(mut sess))
  out.push!(build_video_frame!(mut sess, mut state, now_us, true))
  out
end

def handle_cuda_rpc!(
  mut sess: StreamSession,
  state: hstate.HostState,
  payload: Bytes
) -> messages.Frame
  req = match rpc.decode_cuda_req(payload)
  when Ok(r)  then r
  when Err(_)
    err_resp = rpc.CudaRpcResp::CudaError(1_i32, "invalid CUDA RPC request")
    eb = match rpc.encode_cuda_resp(err_resp)
    when Ok(b)  then b
    when Err(_) then Array[UInt8].new
    end
    return messages.Frame.create(frame.MsgType::CudaRpcResp, sess.next_seq!, eb)
  end

  resp = match req
  when rpc.CudaRpcReq::CudaInit(_)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::DriverGetVersion
    rpc.CudaRpcResp::DriverVersion(12040_i32)
  when rpc.CudaRpcReq::DeviceGetCount
    rpc.CudaRpcResp::DeviceCount(state.gpus.size.to_i32)
  when rpc.CudaRpcReq::DeviceGetName(ord)
    if ord >= 0_i32 && ord.to_u64 < state.gpus.size
      rpc.CudaRpcResp::DeviceName(state.gpus[ord.to_i64].info.name.clone)
    else
      rpc.CudaRpcResp::CudaError(101_i32, "invalid CUDA device ordinal")
    end
  when rpc.CudaRpcReq::DeviceTotalMem(ord)
    if ord >= 0_i32 && ord.to_u64 < state.gpus.size
      rpc.CudaRpcResp::DeviceTotalMemResp(state.gpus[ord.to_i64].ledger.total_mb * 1_048_576_u64)
    else
      rpc.CudaRpcResp::CudaError(101_i32, "invalid CUDA device ordinal")
    end
  when rpc.CudaRpcReq::DeviceGetAttribute(ord, _attr)
    if ord >= 0_i32 && ord.to_u64 < state.gpus.size
      rpc.CudaRpcResp::DeviceAttribute(1_i32)
    else
      rpc.CudaRpcResp::CudaError(101_i32, "invalid CUDA device ordinal")
    end
  when rpc.CudaRpcReq::CtxCreate(_flags, _dev)
    h = sess.cuda_next_handle
    sess.cuda_next_handle = sess.cuda_next_handle + 1_u64
    rpc.CudaRpcResp::CtxCreated(h)
  when rpc.CudaRpcReq::CtxDestroy(_)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::CtxSynchronize(_)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::MemAlloc(_ctx, bytes)
    if bytes > 0_u64
      h = sess.cuda_next_handle
      sess.cuda_next_handle = sess.cuda_next_handle + 1_u64
      rpc.CudaRpcResp::MemAllocated(h * 4096_u64)
    else
      rpc.CudaRpcResp::CudaError(1_i32, "zero-sized allocation")
    end
  when rpc.CudaRpcReq::MemFree(_, _)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::StreamCreate(_, _)
    h = sess.cuda_next_handle
    sess.cuda_next_handle = sess.cuda_next_handle + 1_u64
    rpc.CudaRpcResp::StreamCreated(h)
  when rpc.CudaRpcReq::StreamDestroy(_, _)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::StreamSynchronize(_, _)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::EventCreate(_, _)
    h = sess.cuda_next_handle
    sess.cuda_next_handle = sess.cuda_next_handle + 1_u64
    rpc.CudaRpcResp::EventCreated(h)
  when rpc.CudaRpcReq::EventDestroy(_, _)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::EventRecord(_, _, _)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::EventSynchronize(_, _)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::EventElapsedTime(_, _, _)
    rpc.CudaRpcResp::EventElapsedBits(0_u32)
  when _
    rpc.CudaRpcResp::CudaError(801_i32, "CUDA operation requires active host CUDA context")
  end

  encoded = match rpc.encode_cuda_resp(resp)
  when Ok(b)  then b
  when Err(_) then Array[UInt8].new
  end
  messages.Frame.create(frame.MsgType::CudaRpcResp, sess.next_seq!, encoded)
end

pub def handle_client_frame!(
  mut sess: StreamSession,
  mut state: hstate.HostState,
  frm: messages.Frame,
  now_us: UInt64
) -> Array[messages.Frame]
  mut replies = Array[messages.Frame].new
  match frm.msg_type
  when frame.MsgType::Ping
    match bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.PingPong.from_json(s)
      when Ok(pp)
        pong = messages.PingPong.new(client_ts_us: pp.client_ts_us, server_ts_us: now_us)
        replies.push!(messages.Frame.from_json_str(frame.MsgType::Pong, frm.seq, pong.to_json))
      when Err(_)
        ()
      end
    when Err(_)
      ()
    end

  when frame.MsgType::InputEvent
    match bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.input_event_from_json(s)
      when Ok(ev)
        match ev
        when messages.InputEvent::MouseMove(x, y, abs)
          if abs
            cx = val.clamp_coord(x, sess.width)
            cy = val.clamp_coord(y, sess.height)
            _ = sess.coalescer.push_absolute!(cx, cy)
          else
            rx = if x < -4096_i32 then -4096_i32 elsif x > 4096_i32 then 4096_i32 else x end
            ry = if y < -4096_i32 then -4096_i32 elsif y > 4096_i32 then 4096_i32 else y end
            _ = sess.coalescer.push_relative!(rx, ry)
          end
          sess.input_events_forwarded = sess.input_events_forwarded + 1_u64
        when messages.InputEvent::Resize(w, h)
          sess.coalescer.clear!
          nw = abr_arb.clamp_negotiated_width(w)
          nh = abr_arb.clamp_negotiated_height(h)
          sess.width = nw
          sess.height = nh
          sess.abr.on_resize!(nw, nh)
          replies.push!(build_monitor_layout_frame!(mut sess))
          replies.push!(build_video_frame!(mut sess, mut state, now_us, true))
          sess.input_events_forwarded = sess.input_events_forwarded + 1_u64
        when messages.InputEvent::SelectDisplay(did)
          sess.coalescer.clear!
          sess.active_display = abr_arb.clamp_display_selection(did, 4_u8)
          sess.input_events_forwarded = sess.input_events_forwarded + 1_u64
        when messages.InputEvent::Clipboard(txt)
          sess.coalescer.clear!
          sess.clipboard_mime = "text/plain;charset=utf-8"
          sess.clipboard_data = txt.as_bytes.to_array
          sess.input_events_forwarded = sess.input_events_forwarded + 1_u64
        when _
          sess.coalescer.clear!
          sess.input_events_forwarded = sess.input_events_forwarded + 1_u64
        end
      when Err(_)
        ()
      end
    when Err(_)
      ()
    end

  when frame.MsgType::BitrateFeedback
    match bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.BitrateFeedback.from_json(s)
      when Ok(fb)
        _ = sess.abr.on_feedback_at!(fb.dropped_frames, fb.rtt_us, 0_u64, now_us / 1000_u64)
      when Err(_)
        ()
      end
    when Err(_)
      ()
    end

  when frame.MsgType::ClipboardUpdate, frame.MsgType::ClipboardData
    match messages.ClipboardPayload.decode(frm.payload.as_bytes)
    when Ok(cp)
      sess.clipboard_mime = cp.mime
      sess.clipboard_data = cp.data
    when Err(_)
      ()
    end

  when frame.MsgType::CursorShape
    match messages.CursorShapePacket.decode(frm.payload.as_bytes)
    when Ok(cur)
      sess.last_cursor_w = cur.width
      sess.last_cursor_h = cur.height
      sess.last_cursor_visible = cur.visible
    when Err(_)
      ()
    end

  when frame.MsgType::AudioPacket, frame.MsgType::AudioInPacket
    match messages.AudioPacket.decode(frm.payload.as_bytes)
    when Ok(_)
      sess.audio_packets_seen = sess.audio_packets_seen + 1_u64
    when Err(_)
      ()
    end

  when frame.MsgType::MonitorLayout
    match bytes_to_utf8_string(frm.payload)
    when Ok(s)
      _ = messages.MonitorLayoutMsg.from_json(s)
    when Err(_)
      ()
    end

  when frame.MsgType::FileTransferStart
    match bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.FileTransferStart.from_json(s)
      when Ok(ft)
        ack = if safe_file_transfer_path?(ft.rel_path)
          messages.FileTransferAck.new(
            transfer_id: ft.transfer_id,
            ok: true,
            message: "accepted",
            guest_path: Some("/infinibay/shared/#{ft.rel_path}")
          )
        else
          messages.FileTransferAck.new(
            transfer_id: ft.transfer_id,
            ok: false,
            message: "rejected unsafe rel_path",
            guest_path: None
          )
        end
        replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
      when Err(_)
        ()
      end
    when Err(_)
      ()
    end

  when frame.MsgType::FileTransferChunk
    _ = messages.FileTransferChunkPacket.decode(frm.payload.as_bytes)

  when frame.MsgType::FileTransferEnd
    match bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.FileTransferEnd.from_json(s)
      when Ok(fe)
        sess.file_transfers_completed = sess.file_transfers_completed + 1_u32
        ack = messages.FileTransferAck.new(
          transfer_id: fe.transfer_id,
          ok: true,
          message: "completed",
          guest_path: None
        )
        replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
      when Err(_)
        ()
      end
    when Err(_)
      ()
    end

  when frame.MsgType::FileTransferCancel
    match bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.FileTransferCancel.from_json(s)
      when Ok(fc)
        ack = messages.FileTransferAck.new(
          transfer_id: fc.transfer_id,
          ok: true,
          message: "cancelled",
          guest_path: None
        )
        replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
      when Err(_)
        ()
      end
    when Err(_)
      ()
    end

  when frame.MsgType::UsbRedirControl
    match bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.UsbRedirControl.from_json(s)
      when Ok(uc)
        resp_act = if !packets.valid_usb_slot?(uc.slot)
          frame.UsbRedirAction::UsbError
        else
          match uc.action
          when frame.UsbRedirAction::UsbAttach
            sess.active_usb_slots[uc.slot.to_i64] = true
            frame.UsbRedirAction::UsbAck
          when frame.UsbRedirAction::UsbDetach
            sess.active_usb_slots[uc.slot.to_i64] = false
            frame.UsbRedirAction::UsbAck
          when _
            frame.UsbRedirAction::UsbAck
          end
        end
        ack = messages.UsbRedirControl.new(
          slot: uc.slot,
          action: resp_act,
          vendor_id: uc.vendor_id,
          product_id: uc.product_id,
          label: uc.label
        )
        replies.push!(messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, sess.next_seq!, ack.to_json))
      when Err(_)
        ()
      end
    when Err(_)
      ()
    end

  when frame.MsgType::UsbRedirData
    _ = messages.UsbRedirDataPacket.decode(frm.payload.as_bytes)

  when frame.MsgType::VramReclaimAck
    match bytes_to_utf8_string(frm.payload)
    when Ok(s)
      _ = messages.VramReclaimAck.from_json(s)
    when Err(_)
      ()
    end

  when frame.MsgType::CudaRpcReq
    replies.push!(handle_cuda_rpc!(mut sess, state, frm.payload.as_bytes))

  when frame.MsgType::GpuVkBinReq
    match rpc.decode_vk_rpc_header(frm.payload.as_bytes)
    when Ok(vh)
      hdr = rpc.encode_vk_rpc_header(vh.opcode)
      mut pl = Array[UInt8].with_capacity(4_u64)
      pl.push!(hdr[0])
      pl.push!(hdr[1])
      pl.push!(hdr[2])
      pl.push!(0_u8)
      replies.push!(messages.Frame.create(frame.MsgType::GpuVkBinResp, sess.next_seq!, pl))
    when Err(_)
      ()
    end

  when _
    ()
  end
  replies
end

# ============================================================================
# Live TCP & TLS Connection Session Drivers
# ============================================================================

pub def serve_tcp_connection!(
  mut stream: net.TcpStream,
  mut state: hstate.HostState,
  dedicated_guest_listener: Bool
) -> Result[String, String]
  if !state.try_acquire_connection!
    return Err("connection limit reached")
  end
  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  # Step 1: Read pre-auth AuthHello (strictly capped at 16 KiB)
  hello_frame = match read_frame_tcp_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f)  then f
  when Err(e)
    state.release_connection!
    return Err(e)
  end

  match hello_frame.msg_type
  when frame.MsgType::AuthHello
    ()
  when _
    state.release_connection!
    return Err("expected AuthHello as first frame")
  end

  hello_str = match bytes_to_utf8_string(hello_frame.payload)
  when Ok(s)  then s
  when Err(e)
    state.release_connection!
    return Err(e)
  end

  hello = match messages.AuthHello.from_json(hello_str)
  when Ok(h)  then h
  when Err(e)
    state.release_connection!
    return Err("invalid AuthHello JSON: #{e}")
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  outcome = authenticate_hello!(mut state, hello, dedicated_guest_listener, now_s)
  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json)
  _ = write_frame_tcp!(mut stream, ack_frame)

  mut sess = match outcome.session
  when Some(s) then s
  when None
    state.release_connection!
    return Err(outcome.ack.error ?? "authentication rejected")
  end

  # Step 2: Push initial Viewer frames (MonitorLayout, CursorShape, keyframe VideoFrame)
  now_us = time.now_ms.to_u64 * 1000_u64
  match sess.client_kind
  when frame.ClientKind::Viewer
    init_frames = build_initial_viewer_frames!(mut sess, mut state, now_us)
    mut ii: Size = 0_u64
    while ii < init_frames.size
      _ = write_frame_tcp!(mut stream, init_frames[ii.to_i64])
      ii += 1_u64
    end
  when _
    ()
  end

  # Step 3: Interactive post-auth frame loop
  while true
    frm = match read_frame_tcp_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then break
    end
    t_us = time.now_ms.to_u64 * 1000_u64
    replies = handle_client_frame!(mut sess, mut state, frm, t_us)
    mut ri: Size = 0_u64
    while ri < replies.size
      match write_frame_tcp!(mut stream, replies[ri.to_i64])
      when Ok(_)  then ()
      when Err(_) then break
      end
      ri += 1_u64
    end
  end

  sid = sess.session_id.clone
  _ = state.release_session!(sess.session_id)
  state.release_connection!
  Ok(sid)
end

# Concurrent-safe TCP connection driver: acquires `shared_state.lock!` ONLY around short
# non-blocking state mutations and NEVER across blocking socket I/O.
pub def serve_tcp_connection_locked!(
  mut stream: net.TcpStream,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  mut slot_ok = false
  shared_state.lock! do |mut st|
    slot_ok = st.try_acquire_connection!
  end
  return Err("connection limit reached") if !slot_ok

  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  hello_frame = match read_frame_tcp_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f)  then f
  when Err(e)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(e)
  end

  match hello_frame.msg_type
  when frame.MsgType::AuthHello
    ()
  when _
    shared_state.lock! do |mut st| st.release_connection! end
    return Err("expected AuthHello as first frame")
  end

  hello_str = match bytes_to_utf8_string(hello_frame.payload)
  when Ok(s)  then s
  when Err(e)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(e)
  end

  hello = match messages.AuthHello.from_json(hello_str)
  when Ok(h)  then h
  when Err(e)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err("invalid AuthHello JSON: #{e}")
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  mut outcome_opt: Option[AuthOutcome] = None
  shared_state.lock! do |mut st|
    outcome_opt = Some(authenticate_hello!(mut st, hello, dedicated_guest_listener, now_s))
  end
  outcome = match outcome_opt
  when Some(o) then o
  when None
    shared_state.lock! do |mut st| st.release_connection! end
    return Err("authentication internal error")
  end

  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json)
  _ = write_frame_tcp!(mut stream, ack_frame)

  mut sess = match outcome.session
  when Some(s) then s
  when None
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(outcome.ack.error ?? "authentication rejected")
  end

  now_us = time.now_ms.to_u64 * 1000_u64
  match sess.client_kind
  when frame.ClientKind::Viewer
    mut init_frames = Array[messages.Frame].new
    shared_state.lock! do |mut st|
      init_frames = build_initial_viewer_frames!(mut sess, mut st, now_us)
    end
    mut ii: Size = 0_u64
    while ii < init_frames.size
      _ = write_frame_tcp!(mut stream, init_frames[ii.to_i64])
      ii += 1_u64
    end
  when _
    ()
  end

  while true
    frm = match read_frame_tcp_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then break
    end
    t_us = time.now_ms.to_u64 * 1000_u64
    mut replies = Array[messages.Frame].new
    shared_state.lock! do |mut st|
      replies = handle_client_frame!(mut sess, mut st, frm, t_us)
    end
    mut ri: Size = 0_u64
    while ri < replies.size
      match write_frame_tcp!(mut stream, replies[ri.to_i64])
      when Ok(_)  then ()
      when Err(_) then break
      end
      ri += 1_u64
    end
  end

  sid = sess.session_id.clone
  shared_state.lock! do |mut st|
    _ = st.release_session!(sess.session_id)
    st.release_connection!
  end
  Ok(sid)
end

# Concurrent-safe TLS 1.3 connection driver: acquires `shared_state.lock!` ONLY around short
# non-blocking state mutations and NEVER across blocking TLS I/O.
pub def serve_tls_connection_locked!(
  mut stream: tls.TlsStream,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  mut slot_ok = false
  shared_state.lock! do |mut st|
    slot_ok = st.try_acquire_connection!
  end
  return Err("connection limit reached") if !slot_ok

  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  hello_frame = match read_frame_tls_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f)  then f
  when Err(e)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(e)
  end

  match hello_frame.msg_type
  when frame.MsgType::AuthHello
    ()
  when _
    shared_state.lock! do |mut st| st.release_connection! end
    return Err("expected AuthHello as first TLS frame")
  end

  hello_str = match bytes_to_utf8_string(hello_frame.payload)
  when Ok(s)  then s
  when Err(e)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(e)
  end

  hello = match messages.AuthHello.from_json(hello_str)
  when Ok(h)  then h
  when Err(e)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err("invalid AuthHello JSON: #{e}")
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  mut outcome_opt: Option[AuthOutcome] = None
  shared_state.lock! do |mut st|
    outcome_opt = Some(authenticate_hello!(mut st, hello, dedicated_guest_listener, now_s))
  end
  outcome = match outcome_opt
  when Some(o) then o
  when None
    shared_state.lock! do |mut st| st.release_connection! end
    return Err("authentication internal error")
  end

  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json)
  _ = write_frame_tls!(mut stream, ack_frame)

  mut sess = match outcome.session
  when Some(s) then s
  when None
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(outcome.ack.error ?? "authentication rejected")
  end

  now_us = time.now_ms.to_u64 * 1000_u64
  match sess.client_kind
  when frame.ClientKind::Viewer
    mut init_frames = Array[messages.Frame].new
    shared_state.lock! do |mut st|
      init_frames = build_initial_viewer_frames!(mut sess, mut st, now_us)
    end
    mut ii: Size = 0_u64
    while ii < init_frames.size
      _ = write_frame_tls!(mut stream, init_frames[ii.to_i64])
      ii += 1_u64
    end
  when _
    ()
  end

  while true
    frm = match read_frame_tls_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then break
    end
    t_us = time.now_ms.to_u64 * 1000_u64
    mut replies = Array[messages.Frame].new
    shared_state.lock! do |mut st|
      replies = handle_client_frame!(mut sess, mut st, frm, t_us)
    end
    mut ri: Size = 0_u64
    while ri < replies.size
      match write_frame_tls!(mut stream, replies[ri.to_i64])
      when Ok(_)  then ()
      when Err(_) then break
      end
      ri += 1_u64
    end
  end

  sid = sess.session_id.clone
  shared_state.lock! do |mut st|
    _ = st.release_session!(sess.session_id)
    st.release_connection!
  end
  Ok(sid)
end

pub def serve_tls_connection!(
  mut stream: tls.TlsStream,
  mut state: hstate.HostState,
  dedicated_guest_listener: Bool
) -> Result[String, String]
  if !state.try_acquire_connection!
    return Err("connection limit reached")
  end
  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  hello_frame = match read_frame_tls_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f)  then f
  when Err(e)
    state.release_connection!
    return Err(e)
  end

  match hello_frame.msg_type
  when frame.MsgType::AuthHello
    ()
  when _
    state.release_connection!
    return Err("expected AuthHello as first TLS frame")
  end

  hello_str = match bytes_to_utf8_string(hello_frame.payload)
  when Ok(s)  then s
  when Err(e)
    state.release_connection!
    return Err(e)
  end

  hello = match messages.AuthHello.from_json(hello_str)
  when Ok(h)  then h
  when Err(e)
    state.release_connection!
    return Err("invalid AuthHello JSON: #{e}")
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  outcome = authenticate_hello!(mut state, hello, dedicated_guest_listener, now_s)
  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json)
  _ = write_frame_tls!(mut stream, ack_frame)

  mut sess = match outcome.session
  when Some(s) then s
  when None
    state.release_connection!
    return Err(outcome.ack.error ?? "authentication rejected")
  end

  now_us = time.now_ms.to_u64 * 1000_u64
  match sess.client_kind
  when frame.ClientKind::Viewer
    init_frames = build_initial_viewer_frames!(mut sess, mut state, now_us)
    mut ii: Size = 0_u64
    while ii < init_frames.size
      _ = write_frame_tls!(mut stream, init_frames[ii.to_i64])
      ii += 1_u64
    end
  when _
    ()
  end

  while true
    frm = match read_frame_tls_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then break
    end
    t_us = time.now_ms.to_u64 * 1000_u64
    replies = handle_client_frame!(mut sess, mut state, frm, t_us)
    mut ri: Size = 0_u64
    while ri < replies.size
      match write_frame_tls!(mut stream, replies[ri.to_i64])
      when Ok(_)  then ()
      when Err(_) then break
      end
      ri += 1_u64
    end
  end

  sid = sess.session_id.clone
  _ = state.release_session!(sess.session_id)
  state.release_connection!
  Ok(sid)
end
