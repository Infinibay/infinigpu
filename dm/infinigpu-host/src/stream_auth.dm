# InfiniGPU Host — Stream Authentication, TLS Loader & Wire Frame I/O (TCP / TLS 1.3 / Zero-Copy `sendmsg`)
# Owns:    Verified auth/pacing/coalescing contracts, `StreamSession`, `AuthOutcome`, `authenticate_hello!`, wire frame codecs.
# Flow:    TCP/TLS socket -> stream_auth.{read_frame_*, authenticate_hello!} -> stream_server / stream_dispatch
# Failure: Fail-closed pre-auth (16 KiB cap, HMAC-SHA256 ticket + scope + single-use jti); logs structured warnings.
# Debug:   INFINIGPU_DEBUG=auth|net; all pre-auth rejections emit `[ERROR] infinigpu-host [stage=pre_auth]: ...`.

module InfiniGpuHostStreamAuth

import std.net as net
import std.net.tls as tls
import std.os as os
import std.os.ffi as ffi
import std.text.unicode as unicode

import infinigpu_proto.frame as frame
import infinigpu_proto.packets as packets
import infinigpu_proto.messages as messages
import infinigpu_proto.auth_uri as auth_uri
import infinigpu_proto.validation as val
import infinigpu_proto.debug_trace as dtrace

import abr_arbiter as abr_arb
import hw_ffi as hw
import host_state as hstate

#[repr(C)]
struct StreamIovec
  iov_base: RawPtr
  iov_len: Size
end

#[repr(C)]
struct StreamMsghdr
  msg_name: RawPtr
  msg_namelen: UInt32
  _pad_namelen: UInt32
  msg_iov: RawPtr
  msg_iovlen: Size
  msg_control: RawPtr
  msg_controllen: Size
  msg_flags: Int32
  _pad_flags: Int32
end

extern_spec("stream_io_libc")
  def c_send(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "send"
  def c_recv(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "recv"
  def c_sendmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "sendmsg"
end

const STREAM_MSG_NOSIGNAL: Int32 = 16_384_i32
const VIDEO_WIRE_HDR_LEN: UInt64 = 42_u64

pub const IDLE_KEEPALIVE_INTERVAL_MS: UInt64 = 250_u64

# ============================================================================
# Formally Verified Auth Scope, Pacing, Backpressure & Mouse Coalescing Contracts
# ============================================================================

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

  if req_fps == 0_u16 then 60_u16 else val.clamp_fps(req_fps) end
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

pub verified total def viewer_frame_interval_ms(fps: UInt16) -> res: UInt64
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 4_u64 && res <= 1_000_u64

  raw = 1_000_u64 / fps.to_u64
  if raw < 4_u64 then 4_u64 else raw end
end

pub verified total def viewer_frame_interval_us(fps: UInt16) -> res: UInt64
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 4_166_u64 && res <= 1_000_000_u64

  raw = 1_000_000_u64 / fps.to_u64
  if raw < 4_166_u64 then 4_166_u64 elsif raw > 1_000_000_u64 then 1_000_000_u64 else raw end
end

pub verified total def clamp_rel_mouse_delta(acc: Int32, delta: Int32) -> res: Int32
  requires acc >= -32_767_i32 && acc <= 32_767_i32
  requires delta >= -32_767_i32 && delta <= 32_767_i32
  ensures  res >= -32_767_i32 && res <= 32_767_i32

  sum = acc + delta
  if sum < -32_767_i32 then -32_767_i32 elsif sum > 32_767_i32 then 32_767_i32 else sum end
end

pub verified total def should_skip_frame_backpressure?(unsent_bytes: UInt64, is_keyframe: Bool) -> res: Bool
  ensures (is_keyframe ==> !res)
  ensures (!is_keyframe ==> res == (unsent_bytes > 524_288_u64))

  !is_keyframe && unsent_bytes > 524_288_u64
end

pub verified total def idle_keepalive_due?(now_ms: UInt64, last_sent_ms: UInt64) -> res: Bool
  ensures res == (last_sent_ms == 0_u64 || (now_ms >= last_sent_ms && now_ms - last_sent_ms >= 250_u64))

  last_sent_ms == 0_u64 || (now_ms >= last_sent_ms && now_ms - last_sent_ms >= 250_u64)
end

pub def safe_file_transfer_path?(rel_path: StrView) -> Bool
  return false if rel_path.byte_len == 0 || rel_path.byte_len > 1024 || rel_path[0] == 47_u8
  return false if !unicode.valid?(rel_path)
  for i in 0...rel_path.byte_len
    b = rel_path[i]
    return false if !safe_rel_path_byte?(b)
    if b == 46_u8 && i + 1 < rel_path.byte_len && rel_path[i + 1] == 46_u8
      prev_sep = i == 0 || rel_path[i - 1] == 47_u8
      next_sep = (i + 2 == rel_path.byte_len) || rel_path[i + 2] == 47_u8
      return false if prev_sep && next_sep
    end
  end
  true
end

# ============================================================================
# TLS Configuration Loader
# ============================================================================

pub enum TlsLoadMode =
  | PlainTcp
  | NativeTls(String, String)

pub def env_flag_truthy?(raw: StrView) -> Bool
  t = raw.trim
  t == "1" || t == "true" || t == "TRUE" || t == "True" || t == "yes" || t == "YES"
end

pub def resolve_tls_mode(cert_path: Option[String], key_path: Option[String], require_tls: Bool) -> Result[TlsLoadMode, String]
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
  match try resolve_tls_mode(cert, key, req)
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
# Live Wire Frame I/O — Plain TCP, Raw FD, Scatter-Gather `sendmsg` & TLS 1.3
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
    for i in 0...got
      out.push!(chunk[i])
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
  payload = if plen == 0_u64 then Array[UInt8].new else try read_exact_tcp!(mut stream, plen) end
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

pub def send_all_fd!(fd: Int32, data: Bytes) -> Result[Unit, String]
  return Err("invalid socket fd") if fd < 0_i32
  total = data.size
  mut sent: UInt64 = 0_u64
  while sent < total
    n = trusted(reason: "send verified remaining slice on active TCP fd with MSG_NOSIGNAL") do
      stream_io_libc.c_send(fd, ffi.ptr_add(data.as_ptr, sent), total - sent, STREAM_MSG_NOSIGNAL)
    end
    return Err("tcp fd send failed or peer closed") if n <= 0
    sent = sent + n.to_u64
  end
  Ok(Unit)
end

def send_raw_ptr_fd!(fd: Int32, ptr: RawPtr, len: UInt64) -> Result[Unit, String]
  return Err("invalid socket fd") if fd < 0_i32
  return Ok(Unit) if len == 0_u64 || ffi.null?(ptr)
  mut sent: UInt64 = 0_u64
  while sent < len
    n = trusted(reason: "send verified remaining raw pointer slice with MSG_NOSIGNAL") do
      stream_io_libc.c_send(fd, ffi.ptr_add(ptr, sent), len - sent, STREAM_MSG_NOSIGNAL)
    end
    return Err("tcp fd raw send failed or peer closed") if n <= 0
    sent = sent + n.to_u64
  end
  Ok(Unit)
end

pub def recv_exact_fd!(fd: Int32, n: UInt64) -> Result[Array[UInt8], String]
  return Err("invalid socket fd") if fd < 0_i32
  return Ok(Array[UInt8].new) if n == 0_u64
  mut out = Array[UInt8].with_capacity(n)
  out.resize!(n)
  mut got_total: UInt64 = 0_u64
  while got_total < n
    k = trusted(reason: "recv directly into pre-sized buffer slice on active TCP fd") do
      stream_io_libc.c_recv(fd, ffi.ptr_add(out.as_mut_ptr, got_total), n - got_total, 0_i32)
    end
    return Err("unexpected EOF on tcp fd") if k <= 0
    got_total = got_total + k.to_u64
  end
  Ok(out)
end

pub def read_frame_fd_limited!(fd: Int32, max_payload: UInt64) -> Result[messages.Frame, String]
  hdr_bytes = try recv_exact_fd!(fd, frame.HEADER_LEN)
  hdr = match frame.decode_frame_header_limited(hdr_bytes.as_bytes, max_payload)
  when Ok(h)  then h
  when Err(_) then return Err("invalid or oversized frame header")
  end
  mt = match hdr.message_type
  when Ok(t)  then t
  when Err(_) then return Err("unknown message type")
  end
  plen = hdr.payload_len.to_u64
  payload = if plen == 0_u64 then Array[UInt8].new else try recv_exact_fd!(fd, plen) end
  Ok(messages.Frame.new(msg_type: mt, flags: hdr.flags, seq: hdr.seq, payload: payload))
end

pub def send_frame_fd!(fd: Int32, frm: messages.Frame) -> Result[Unit, String]
  wire = match frm.encode_wire
  when Ok(b)  then b
  when Err(_) then return Err("frame encode failed")
  end
  send_all_fd!(fd, wire.as_bytes)
end

def assemble_video_wire_packet(
  seq: UInt32, frame_id: UInt64, timestamp_us: UInt64, encode_us: UInt32,
  width: UInt16, height: UInt16, codec: frame.VideoCodec, is_keyframe: Bool, encoded_data: Bytes
) -> Result[Array[UInt8], String]
  hdr42 = match packets.encode_video_framed_header(seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data.size)
  when Ok(h)  then h
  when Err(_) then return Err("video frame header encode failed")
  end
  total = VIDEO_WIRE_HDR_LEN + encoded_data.size
  mut out = Array[UInt8].with_capacity(total)
  out.resize!(total)
  trusted(reason: "bulk copy 42B video frame header + Annex-B bitstream into contiguous wire buffer") do
    ffi.memmove!(out.as_mut_ptr, hdr42.as_ptr, VIDEO_WIRE_HDR_LEN)
    if encoded_data.size > 0_u64
      ffi.memmove!(ffi.ptr_add(out.as_mut_ptr, VIDEO_WIRE_HDR_LEN), encoded_data.as_ptr, encoded_data.size)
    end
  end
  Ok(out)
end

# Zero-copy scatter-gather `sendmsg([hdr42, bs_ptr], MSG_NOSIGNAL)`: 0 bitstream heap allocs & 0 copies!
pub def send_video_frame_iov_fd!(
  fd: Int32, seq: UInt32, frame_id: UInt64, timestamp_us: UInt64, encode_us: UInt32,
  width: UInt16, height: UInt16, codec: frame.VideoCodec, is_keyframe: Bool,
  bs_ptr: RawPtr, bs_len: UInt64
) -> Result[Unit, String]
  return Err("invalid socket fd") if fd < 0_i32
  hdr42 = match packets.encode_video_framed_header(seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, bs_len)
  when Ok(h)  then h
  when Err(_) then return Err("video frame header encode failed")
  end
  if bs_len == 0_u64 || ffi.null?(bs_ptr)
    return send_raw_ptr_fd!(fd, hdr42.as_ptr, VIDEO_WIRE_HDR_LEN)
  end
  mut iovs: FixedArray[StreamIovec, 2] = FixedArray.filled(StreamIovec.new(iov_base: Ffi.null, iov_len: 0_u64))
  iovs[0] = StreamIovec.new(iov_base: hdr42.as_ptr, iov_len: VIDEO_WIRE_HDR_LEN)
  iovs[1] = StreamIovec.new(iov_base: bs_ptr, iov_len: bs_len)
  mut mhdr = StreamMsghdr.new(
    msg_name: Ffi.null, msg_namelen: 0_u32, _pad_namelen: 0_u32,
    msg_iov: iovs.as_mut_ptr, msg_iovlen: 2_u64,
    msg_control: Ffi.null, msg_controllen: 0_u64, msg_flags: 0_i32, _pad_flags: 0_i32
  )
  n = trusted(reason: "zero-copy scatter-gather sendmsg([42B header, locked NVENC bitstream], MSG_NOSIGNAL)") do
    stream_io_libc.c_sendmsg(fd, Mem.addr_of(mut mhdr), STREAM_MSG_NOSIGNAL)
  end
  return Err("tcp sendmsg failed or peer closed") if n <= 0
  written = n.to_u64
  return Ok(Unit) if written >= VIDEO_WIRE_HDR_LEN + bs_len
  if written < VIDEO_WIRE_HDR_LEN
    try send_raw_ptr_fd!(fd, trusted(reason: "offset within 42B hdr42") do ffi.ptr_add(hdr42.as_ptr, written) end, VIDEO_WIRE_HDR_LEN - written)
    send_raw_ptr_fd!(fd, bs_ptr, bs_len)
  else
    bs_off = written - VIDEO_WIRE_HDR_LEN
    send_raw_ptr_fd!(fd, trusted(reason: "offset within locked bs_len") do ffi.ptr_add(bs_ptr, bs_off) end, bs_len - bs_off)
  end
end

pub def send_video_frame_fd!(
  fd: Int32, seq: UInt32, frame_id: UInt64, timestamp_us: UInt64, encode_us: UInt32,
  width: UInt16, height: UInt16, codec: frame.VideoCodec, is_keyframe: Bool, encoded_data: Bytes
) -> Result[Unit, String]
  out = try assemble_video_wire_packet(seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data)
  send_all_fd!(fd, out.as_bytes)
end

pub def write_video_frame_tcp!(
  mut stream: net.TcpStream, seq: UInt32, frame_id: UInt64, timestamp_us: UInt64, encode_us: UInt32,
  width: UInt16, height: UInt16, codec: frame.VideoCodec, is_keyframe: Bool, encoded_data: Bytes
) -> Result[Unit, String]
  out = try assemble_video_wire_packet(seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data)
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
    for i in 0...got
      out.push!(chunk[i])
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
  payload = if plen == 0_u64 then Array[UInt8].new else try read_exact_tls!(mut stream, plen) end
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
  mut stream: tls.TlsStream, seq: UInt32, frame_id: UInt64, timestamp_us: UInt64, encode_us: UInt32,
  width: UInt16, height: UInt16, codec: frame.VideoCodec, is_keyframe: Bool, encoded_data: Bytes
) -> Result[Unit, String]
  out = try assemble_video_wire_packet(seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data)
  match stream.write_all!(out.as_bytes)
  when Ok(_)  then Ok(Unit)
  when Err(e) then Err("tls video write failed: #{e.message}")
  end
end

# ============================================================================
# Active Stream Session State & Fail-Closed Handshake Authentication
# ============================================================================

pub struct StreamSession
  session_id: String
  vm_id: String
  client_kind: frame.ClientKind
  gpu_index: UInt32
  gpu_vendor_id: UInt32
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
  AuthOutcome.new(
    ack: messages.AuthAck.new(
      ok: false, session_id: "", gpu_index: 0_u32, gpu_name: "", render_node: "",
      vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
      codec: frame.VideoCodec::H264, width: 0_u16, height: 0_u16, fps: 0_u16,
      error: Some(err_msg.to_string), session_token: None
    ),
    session: None
  )
end

pub def log_pre_auth_warn(peer_addr: StrView, reason: StrView)
  p = if peer_addr.trim.byte_len > 0 then peer_addr.trim else "unknown" end
  dtrace.log_error_ctx("pre_auth", "peer=#{p} #{reason}")
end

pub def send_auth_error_tcp!(mut stream: net.TcpStream, seq: UInt32, err_msg: StrView)
  ack = reject_auth(err_msg).ack
  _ = write_frame_tcp!(mut stream, messages.Frame.from_json_str(frame.MsgType::AuthAck, seq, ack.to_json))
end

pub def send_auth_error_tls!(mut stream: tls.TlsStream, seq: UInt32, err_msg: StrView)
  ack = reject_auth(err_msg).ack
  _ = write_frame_tls!(mut stream, messages.Frame.from_json_str(frame.MsgType::AuthAck, seq, ack.to_json))
end

pub def bytes_to_utf8_string(data: Array[UInt8]) -> Result[String, String]
  mut s = String.with_capacity(data.size.to_i64)
  for i in 0...data.size.to_i64
    s.push_byte!(data[i])
  end
  return Err("invalid UTF-8 payload") if !unicode.valid?(s)
  Ok(s)
end

def verify_auth_credentials!(
  mut state: hstate.HostState,
  hello: messages.AuthHello,
  client_code: UInt8,
  dedicated_guest_listener: Bool,
  now_s: UInt64
) -> Result[Unit, String]
  if client_code == frame.CLIENT_KIND_VIEWER && !dedicated_guest_listener
    match hello.session_token
    when Some(tok)
      if tok.byte_len > 0 && state.consume_session_token_at!(tok, hello.vm_id, now_s)
        return Ok(Unit)
      end
    when None
      ()
    end
  end
  return Ok(Unit) if state.dev_no_auth

  sec = match state.secret
  when Some(s)
    return Err("authentication secret not configured (fail-closed)") if s.byte_len == 0
    s
  when None
    return Err("authentication secret not configured (fail-closed)")
  end
  claims = match auth_uri.verify_ticket_claims_at(sec, hello.ticket, now_s)
  when Some(c) then c
  when None    then return Err("invalid or expired ticket")
  end
  return Err("ticket vm_id does not match hello vm_id") if claims.vm_id != hello.vm_id
  if !auth_scope_permitted?(frame.ticket_scope_to_u8(claims.scope), client_code, dedicated_guest_listener)
    return Err("ticket scope does not permit requested client_kind")
  end
  match claims.jti
  when Some(jti)
    return Err("ticket jti already used (replay rejected)") if !state.check_and_consume_jti_at!(jti, claims.exp_s, now_s)
  when None
    ()
  end
  Ok(Unit)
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
  match verify_auth_credentials!(mut state, hello, client_code, dedicated_guest_listener, now_s)
  when Ok(_)  then ()
  when Err(e) then return reject_auth(e)
  end

  w = abr_arb.clamp_negotiated_width(hello.width ?? 1920_u16)
  h = abr_arb.clamp_negotiated_height(hello.height ?? 1080_u16)
  fps = negotiate_fps(hello.fps ?? 60_u16)
  codec = hello.preferred_codec ?? frame.VideoCodec::H264

  rec = match state.acquire_session!(
    hello.vm_id, hello.client_kind, hello.preferred_gpu,
    hello.vram_min_mb, hello.vram_max_mb, codec, w, h, fps
  )
  when Ok(r)  then r
  when Err(e) then return reject_auth(e)
  end

  gname = rec.gpu_name.clone
  gvid = state.gpu_vendor_id(rec.gpu_index)
  rnode = state.gpu_render_node(rec.gpu_index)
  reconnect_tok: Option[String] = match hello.client_kind
  when frame.ClientKind::Viewer then Some(state.issue_session_token_at!(hello.vm_id, now_s))
  when _                        then None
  end

  sess = StreamSession.new(
    session_id: rec.session_id.clone, vm_id: rec.vm_id.clone, client_kind: hello.client_kind,
    gpu_index: rec.gpu_index, gpu_vendor_id: gvid, gpu_name: gname.clone, render_node: rnode.clone,
    codec: codec, width: w, height: h, fps: fps,
    vram_min_mb: rec.vram_min_mb, vram_max_mb: rec.vram_max_mb, vram_current_mb: rec.vram_current_mb,
    abr: abr_arb.AbrState.create(w, h, now_s * 1000_u64),
    arbiter: abr_arb.FrameArbiterState.empty,
    coalescer: abr_arb.InputMouseCoalescer.empty,
    staging: hw.DmabufStagingCache.create,
    enc_stats: hw.EncoderStatsSnapshot.empty,
    tx_seq: 1_u32, frame_id: 0_u64, active_display: 0_u8,
    clipboard_mime: "", clipboard_data: Array[UInt8].new,
    active_usb_slots: FixedArray.filled(false),
    input_events_forwarded: 0_u64, audio_packets_seen: 0_u64, file_transfers_completed: 0_u32,
    last_cursor_w: 16_u16, last_cursor_h: 16_u16, last_cursor_visible: true, cuda_next_handle: 1_u64
  )
  ack = messages.AuthAck.new(
    ok: true, session_id: rec.session_id, gpu_index: rec.gpu_index, gpu_name: gname,
    render_node: rnode, vram_quota_mb: rec.vram_max_mb, vram_min_mb: rec.vram_min_mb,
    vram_max_mb: rec.vram_max_mb, vram_current_mb: rec.vram_current_mb,
    codec: codec, width: w, height: h, fps: fps, error: None, session_token: reconnect_tok
  )
  AuthOutcome.new(ack: ack, session: Some(sess))
end
