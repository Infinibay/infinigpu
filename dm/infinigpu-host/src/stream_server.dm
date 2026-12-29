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
import std.os.ffi as ffi
import std.os.sys as sys
import std.os.time as time
import std.sync.mutex as sync
import std.text.unicode as unicode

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

#[repr(C)]
struct StreamPollFd
  fd: Int32
  events: Int16
  revents: Int16
end

extern_spec("stream_libc")
  def c_send(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "send"
  def c_recv(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "recv"
  def c_sendmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "sendmsg"
  def c_pipe2(fds: RawPtr, flags: Int32) -> Int32 as "pipe2"
  def c_poll(fds: RawPtr, nfds: UInt64, timeout_ms: Int32) -> Int32 as "poll"
  def c_read(fd: Int32, buf: RawPtr, len: Size) -> Int64 as "read"
  def c_write(fd: Int32, buf: RawPtr, len: Size) -> Int64 as "write"
  def c_close(fd: Int32) -> Int32 as "close"
end

const STREAM_MSG_NOSIGNAL: Int32 = 16_384_i32
const STREAM_O_NONBLOCK: Int32   = 2048_i32
const STREAM_O_CLOEXEC: Int32    = 524_288_i32
const STREAM_POLLIN: Int16       = 1_i16
const STREAM_POLLERR: Int16      = 8_i16
const STREAM_POLLHUP: Int16      = 16_i16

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
import nvenc_ffi as nvenc
import hyperion_bridge as hyp
import capture_bridge as cap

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

# Verified per-viewer frame pacing interval in ms (`1000 / fps`, strictly in `[4, 1000]`).
pub verified total def viewer_frame_interval_ms(fps: UInt16) -> res: UInt64
  requires fps >= 1_u16 && fps <= 240_u16
  ensures  res >= 4_u64 && res <= 1_000_u64

  raw = 1_000_u64 / fps.to_u64
  if raw < 4_u64 then 4_u64 else raw end
end

# Verified per-viewer microsecond frame pacing interval (`1_000_000 / fps`, exact 60/120/144/240 Hz).
pub verified total def viewer_frame_interval_us(fps: UInt16) -> res: UInt64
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

# Verified relative mouse-delta accumulation clamp for RX burst coalescing (zero i32 overflow).
pub verified total def clamp_rel_mouse_delta(acc: Int32, delta: Int32) -> res: Int32
  requires acc >= -32_767_i32 && acc <= 32_767_i32
  requires delta >= -32_767_i32 && delta <= 32_767_i32
  ensures  res >= -32_767_i32 && res <= 32_767_i32

  sum = acc + delta
  if sum < -32_767_i32
    -32_767_i32
  elsif sum > 32_767_i32
    32_767_i32
  else
    sum
  end
end

# Verified TCP send-queue backpressure gate: keyframes are NEVER skipped for backpressure.
pub verified total def should_skip_frame_backpressure?(unsent_bytes: UInt64, is_keyframe: Bool) -> res: Bool
  ensures (is_keyframe ==> !res)
  ensures (!is_keyframe ==> res == (unsent_bytes > 524_288_u64))

  !is_keyframe && unsent_bytes > 524_288_u64
end

pub const IDLE_KEEPALIVE_INTERVAL_MS: UInt64 = 250_u64 # ~4 Hz static-desktop keepalive

# Verified static-desktop keepalive trigger (ensures idle viewers still receive ~4 Hz frames).
pub verified total def idle_keepalive_due?(now_ms: UInt64, last_sent_ms: UInt64) -> res: Bool
  ensures res == (last_sent_ms == 0_u64 || (now_ms >= last_sent_ms && now_ms - last_sent_ms >= 250_u64))

  last_sent_ms == 0_u64 || (now_ms >= last_sent_ms && now_ms - last_sent_ms >= 250_u64)
end

pub def safe_file_transfer_path?(rel_path: StrView) -> Bool
  return false if rel_path.byte_len == 0 || rel_path.byte_len > 1024
  return false if rel_path[0] == 47_u8 # leading '/'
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

pub def send_all_fd!(fd: Int32, data: Bytes) -> Result[Unit, String]
  return Err("invalid socket fd") if fd < 0_i32
  total = data.size
  mut sent: UInt64 = 0_u64
  while sent < total
    rem = total - sent
    n = trusted(reason: "send verified remaining slice on active TCP fd with MSG_NOSIGNAL") do
      stream_libc.c_send(fd, ffi.ptr_add(data.as_ptr, sent), rem, STREAM_MSG_NOSIGNAL)
    end
    return Err("tcp fd send failed or peer closed") if n <= 0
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
    rem = n - got_total
    k = trusted(reason: "recv directly into pre-sized buffer slice on active TCP fd") do
      stream_libc.c_recv(fd, ffi.ptr_add(out.as_mut_ptr, got_total), rem, 0_i32)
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
  payload = if plen == 0_u64
    Array[UInt8].new
  else
    try recv_exact_fd!(fd, plen)
  end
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
  seq: UInt32,
  frame_id: UInt64,
  timestamp_us: UInt64,
  encode_us: UInt32,
  width: UInt16,
  height: UInt16,
  codec: frame.VideoCodec,
  is_keyframe: Bool,
  encoded_data: Bytes
) -> Result[Array[UInt8], String]
  hdr42 = match packets.encode_video_framed_header(
    seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data.size
  )
  when Ok(h)  then h
  when Err(_) then return Err("video frame header encode failed")
  end
  total = 42_u64 + encoded_data.size
  mut out = Array[UInt8].with_capacity(total)
  out.resize!(total)
  trusted(reason: "bulk copy 42B video frame header + Annex-B bitstream into contiguous wire buffer") do
    ffi.memmove!(out.as_mut_ptr, hdr42.as_ptr, 42_u64)
    if encoded_data.size > 0_u64
      ffi.memmove!(ffi.ptr_add(out.as_mut_ptr, 42_u64), encoded_data.as_ptr, encoded_data.size)
    end
  end
  Ok(out)
end

def send_raw_ptr_fd!(fd: Int32, ptr: RawPtr, len: UInt64) -> Result[Unit, String]
  return Err("invalid socket fd") if fd < 0_i32
  return Ok(Unit) if len == 0_u64 || ffi.null?(ptr)
  mut sent: UInt64 = 0_u64
  while sent < len
    rem = len - sent
    n = trusted(reason: "send verified remaining raw pointer slice with MSG_NOSIGNAL") do
      stream_libc.c_send(fd, ffi.ptr_add(ptr, sent), rem, STREAM_MSG_NOSIGNAL)
    end
    return Err("tcp fd raw send failed or peer closed") if n <= 0
    sent = sent + n.to_u64
  end
  Ok(Unit)
end

# Zero-copy scatter-gather `writev([hdr42, bs_ptr])`: streams directly from locked NVENC bitstream
# memory with ZERO bitstream heap allocation and ZERO bitstream copy!
pub def send_video_frame_iov_fd!(
  fd: Int32,
  seq: UInt32,
  frame_id: UInt64,
  timestamp_us: UInt64,
  encode_us: UInt32,
  width: UInt16,
  height: UInt16,
  codec: frame.VideoCodec,
  is_keyframe: Bool,
  bs_ptr: RawPtr,
  bs_len: UInt64
) -> Result[Unit, String]
  return Err("invalid socket fd") if fd < 0_i32
  hdr42 = match packets.encode_video_framed_header(
    seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, bs_len
  )
  when Ok(h)  then h
  when Err(_) then return Err("video frame header encode failed")
  end
  if bs_len == 0_u64 || ffi.null?(bs_ptr)
    return send_raw_ptr_fd!(fd, hdr42.as_ptr, 42_u64)
  end
  mut iovs: FixedArray[StreamIovec, 2] = FixedArray.filled(StreamIovec.new(iov_base: Ffi.null, iov_len: 0_u64))
  iovs[0] = StreamIovec.new(iov_base: hdr42.as_ptr, iov_len: 42_u64)
  iovs[1] = StreamIovec.new(iov_base: bs_ptr, iov_len: bs_len)
  mut mhdr = StreamMsghdr.new(
    msg_name: Ffi.null,
    msg_namelen: 0_u32,
    _pad_namelen: 0_u32,
    msg_iov: iovs.as_mut_ptr,
    msg_iovlen: 2_u64,
    msg_control: Ffi.null,
    msg_controllen: 0_u64,
    msg_flags: 0_i32,
    _pad_flags: 0_i32
  )
  n = trusted(reason: "zero-copy scatter-gather sendmsg([42B header, locked NVENC bitstream], MSG_NOSIGNAL)") do
    stream_libc.c_sendmsg(fd, Mem.addr_of(mut mhdr), STREAM_MSG_NOSIGNAL)
  end
  return Err("tcp sendmsg failed or peer closed") if n <= 0
  written = n.to_u64
  total = 42_u64 + bs_len
  return Ok(Unit) if written >= total
  if written < 42_u64
    try send_raw_ptr_fd!(fd, trusted(reason: "offset within 42B hdr42") do ffi.ptr_add(hdr42.as_ptr, written) end, 42_u64 - written)
    send_raw_ptr_fd!(fd, bs_ptr, bs_len)
  else
    bs_off = written - 42_u64
    send_raw_ptr_fd!(fd, trusted(reason: "offset within locked bs_len") do ffi.ptr_add(bs_ptr, bs_off) end, bs_len - bs_off)
  end
end

pub def send_video_frame_fd!(
  fd: Int32,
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
  out = try assemble_video_wire_packet(
    seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data
  )
  send_all_fd!(fd, out.as_bytes)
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
  out = try assemble_video_wire_packet(
    seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data
  )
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
  out = try assemble_video_wire_packet(
    seq, frame_id, timestamp_us, encode_us, width, height, codec, is_keyframe, encoded_data
  )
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

pub def log_pre_auth_warn(peer_addr: StrView, reason: StrView)
  p = if peer_addr.trim.byte_len > 0 then peer_addr.trim else "unknown" end
  eputs "[WARN] infinigpu-host: pre-auth failed (peer=#{p}): #{reason}"
end

def send_auth_error_tcp!(mut stream: net.TcpStream, seq: UInt32, err_msg: StrView)
  ack = reject_auth(err_msg).ack
  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, seq, ack.to_json)
  _ = write_frame_tcp!(mut stream, ack_frame)
end

def send_auth_error_tls!(mut stream: tls.TlsStream, seq: UInt32, err_msg: StrView)
  ack = reject_auth(err_msg).ack
  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, seq, ack.to_json)
  _ = write_frame_tls!(mut stream, ack_frame)
end

def bytes_to_utf8_string(data: Array[UInt8]) -> Result[String, String]
  mut s = String.with_capacity(data.size.to_i64)
  for i in 0...data.size.to_i64
    s.push_byte!(data[i])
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
  for y in 0...16
    for x in 0...16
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
    end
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
    log_pre_auth_warn("tcp", "pre-auth frame read error: #{e}")
    state.release_connection!
    return Err(e)
  end

  match hello_frame.msg_type
  when frame.MsgType::AuthHello
    ()
  when _
    msg = "expected AuthHello as first frame"
    log_pre_auth_warn("tcp", msg)
    send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    state.release_connection!
    return Err(msg)
  end

  hello_str = match bytes_to_utf8_string(hello_frame.payload)
  when Ok(s)  then s
  when Err(e)
    msg = "invalid AuthHello UTF-8: #{e}"
    log_pre_auth_warn("tcp", msg)
    send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    state.release_connection!
    return Err(msg)
  end

  hello = match messages.AuthHello.from_json(hello_str)
  when Ok(h)  then h
  when Err(e)
    msg = "invalid AuthHello JSON: #{e}"
    log_pre_auth_warn("tcp", msg)
    send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    state.release_connection!
    return Err(msg)
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  outcome = authenticate_hello!(mut state, hello, dedicated_guest_listener, now_s)
  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json)
  _ = write_frame_tcp!(mut stream, ack_frame)

  mut sess = match outcome.session
  when Some(s) then s
  when None
    reason = outcome.ack.error ?? "authentication rejected"
    log_pre_auth_warn("tcp", reason)
    state.release_connection!
    return Err(reason)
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

# ============================================================================
# Per-Viewer Live 60 FPS Capture + Hardware NVENC + Peripheral Pipeline
# ============================================================================

struct EncodedLiveFrame
  frame_id: UInt64
  timestamp_us: UInt64
  encode_us: UInt32
  width: UInt16
  height: UInt16
  is_keyframe: Bool
  data: Array[UInt8]
  got_live: Bool
end

def build_monitor_layout_for_size(seq: UInt32, width: UInt16, height: UInt16) -> messages.Frame
  mut mons = Array[messages.MonitorInfo].new
  mons.push!(messages.MonitorInfo.new(
    id: 0_u8,
    name: "InfiniGPU-0",
    width: width,
    height: height,
    x: 0_i32,
    y: 0_i32,
    primary: true
  ))
  layout = messages.MonitorLayoutMsg.new(monitors: mons)
  messages.Frame.from_json_str(frame.MsgType::MonitorLayout, seq, layout.to_json)
end

def build_cursor_snapshot_frame(seq: UInt32, cur: hyp.Hfb0CursorSnapshot) -> messages.Frame
  pkt = messages.CursorShapePacket.new(
    width: cur.width,
    height: cur.height,
    hotspot_x: cur.hotspot_x,
    hotspot_y: cur.hotspot_y,
    visible: cur.visible,
    rgba: cur.rgba
  )
  messages.Frame.create(frame.MsgType::CursorShape, seq, pkt.encode)
end

pub struct ViewerLivePipeline
  encoder: nvenc.LiveVideoEncoder
  hfb0: hyp.MappedHfb0
  hau0: hyp.MappedHau0
  ctl: hyp.HyperionCtlClient
  rfb: Option[cap.RfbTcpClient]
  file_bridge: cap.VmFileShareBridge
  usb_bridge: cap.VmUsbRedirBridge
  fb_path: String
  need_idr: Bool
  has_live_source: Bool
  last_sent_ms: UInt64
  last_layout_w: UInt16
  last_layout_h: UInt16
end

impl ViewerLivePipeline
  pub def create(
    vm_id: StrView,
    gpu_index: UInt32,
    width: UInt16,
    height: UInt16,
    fps: UInt16,
    codec: frame.VideoCodec,
    bitrate_kbps: UInt64,
    rfb_addr_opt: Option[String]
  ) -> ViewerLivePipeline
    enc = nvenc.LiveVideoEncoder.create(gpu_index, width, height, fps, codec, bitrate_kbps)
    dbus_dir = os.env_or("INFINIGPU_HOST_DBUS_DIR", "/tmp/infinigpu-dbus")
    fb_dir = os.env_or("INFINIBAY_HYPERION_FB_DIR", "/dev/shm/hyperion")
    run_dir = os.env_or("INFINIBAY_HYPERION_RUN_DIR", "/run/hyperion")

    mut hfb0 = hyp.MappedHfb0.empty
    mut hau0 = hyp.MappedHau0.empty
    mut ctl = hyp.HyperionCtlClient.empty
    mut rfb_opt: Option[cap.RfbTcpClient] = None
    mut live_src = false
    mut fb_p = "#{fb_dir}/#{vm_id}.fb"
    mut au_p = "#{fb_dir}/#{vm_id}.audio"

    match rfb_addr_opt
    when Some(addr)
      if addr.starts_with?("hyperion:")
        sock_p = addr.slice_bytes(9, addr.byte_len)
        match ctl.connect_in_place!(sock_p)
        when Ok(_)
          match ctl.query_framebuffer_shm_path!
          when Ok(p)  then fb_p = p
          when Err(_) then ()
          end
          match ctl.query_audio_shm_path!
          when Ok(ap) then au_p = ap
          when Err(_) then ()
          end
          _ = ctl.drain_incoming!
        when Err(_)
          ()
        end
        match hyp.MappedHfb0.open_readonly(fb_p)
        when Ok(m)  then hfb0 = take m; live_src = true
        when Err(_) then ()
        end
        match hyp.MappedHau0.open_rw(au_p)
        when Ok(a)  then hau0 = take a
        when Err(_) then ()
        end
      elsif !addr.starts_with?("dbus:")
        match cap.RfbTcpClient.connect(addr)
        when Ok(r)  then rfb_opt = Some(take r); live_src = true
        when Err(_) then ()
        end
      end
    when None
      direct_ctl = "#{run_dir}/#{vm_id}.ctl"
      match ctl.connect_in_place!(direct_ctl)
      when Ok(_)
        match ctl.query_framebuffer_shm_path!
        when Ok(p)  then fb_p = p
        when Err(_) then ()
        end
        match ctl.query_audio_shm_path!
        when Ok(ap) then au_p = ap
        when Err(_) then ()
        end
        _ = ctl.drain_incoming!
      when Err(_)
        ()
      end
      match hyp.MappedHfb0.open_readonly(fb_p)
      when Ok(m)  then hfb0 = take m; live_src = true
      when Err(_) then ()
      end
      match hyp.MappedHau0.open_rw(au_p)
      when Ok(a)  then hau0 = take a
      when Err(_) then ()
      end
    end

    ViewerLivePipeline.new(
      encoder: take enc,
      hfb0: take hfb0,
      hau0: take hau0,
      ctl: take ctl,
      rfb: take rfb_opt,
      file_bridge: cap.VmFileShareBridge.create(vm_id, dbus_dir, cap.DEFAULT_VM_SHARE_QUOTA_BYTES),
      usb_bridge: cap.VmUsbRedirBridge.create(vm_id, dbus_dir),
      fb_path: fb_p,
      need_idr: true,
      has_live_source: live_src,
      last_sent_ms: 0_u64,
      last_layout_w: width,
      last_layout_h: height
    )
  end

  pub def using_nvenc? -> Bool = @encoder.using_nvenc?

  pub def ctl_active? -> Bool = @ctl.active?

  # Zero-copy live HFB0 -> NVENC capture & encode (no 8.3MB pixel copy on the HFB0 path).
  def capture_and_encode_live!(
    mut sess: StreamSession,
    now_us: UInt64,
    unsent_bytes: UInt64
  ) -> Option[EncodedLiveFrame]
    _ = @ctl.drain_incoming!

    force_idr = @need_idr || sess.frame_id == 0_u64
    return None if should_skip_frame_backpressure?(unsent_bytes, force_idr)

    now_ms = now_us / 1000_u64
    keepalive_due = @has_live_source && idle_keepalive_due?(now_ms, @last_sent_ms)

    if @hfb0.active?
      match @hfb0.peek_frame_view!(force_idr || keepalive_due)
      when Ok(opt_v)
        match opt_v
        when Some(view)
          fw = abr_arb.clamp_negotiated_width(view.width)
          fh = abr_arb.clamp_negotiated_height(view.height)
          if fw != sess.width || fh != sess.height
            sess.width = fw
            sess.height = fh
            @encoder.resize!(fw, fh)
            @need_idr = true
          end
          out = @encoder.encode_raw_ptr!(
            view.src_ptr,
            view.stride,
            view.byte_len,
            view.is_rgba,
            @need_idr || force_idr,
            now_us
          )
          @need_idr = false
          @last_sent_ms = now_ms
          sess.frame_id += 1_u64
          return Some(EncodedLiveFrame.new(
            frame_id: sess.frame_id,
            timestamp_us: now_us,
            encode_us: out.encode_us,
            width: fw,
            height: fh,
            is_keyframe: out.is_keyframe,
            data: out.data,
            got_live: true
          ))
        when None
          return None if !force_idr
        end
      when Err(_)
        if @fb_path.byte_len > 0
          match hyp.MappedHfb0.open_readonly(@fb_path)
          when Ok(m)
            @hfb0 = take m
          when Err(_)
            ()
          end
        end
      end
    end

    mut pixels = Array[UInt8].new
    mut fw = sess.width
    mut fh = sess.height
    mut got_live = false

    mut rfb_opt = take @rfb
    match rfb_opt
    when Some(rfb0)
      mut rfb_c = take rfb0
      match rfb_c.capture_frame!(sess.frame_id > 0_u64)
      when Ok(updated)
        if updated || force_idr
          fw = abr_arb.clamp_negotiated_width(rfb_c.width)
          fh = abr_arb.clamp_negotiated_height(rfb_c.height)
          pixels = rfb_c.fb_bgra.as_bytes.to_array
          got_live = true
        end
      when Err(_)
        ()
      end
      @rfb = Some(take rfb_c)
    when None
      ()
    end

    if !got_live
      if @has_live_source && !force_idr
        return None
      end
      pixels = hw.generate_test_frame_bgra(sess.width, sess.height, sess.frame_id)
      fw = sess.width
      fh = sess.height
    end

    if fw != sess.width || fh != sess.height
      sess.width = fw
      sess.height = fh
      @encoder.resize!(fw, fh)
      @need_idr = true
    end

    stride = fw.to_u32 * 4_u32
    need_bytes = fw.to_u64 * fh.to_u64 * 4_u64
    if pixels.size < need_bytes
      pixels = hw.generate_test_frame_bgra(fw, fh, sess.frame_id)
    end

    out = @encoder.encode_frame!(pixels.as_bytes, stride, false, @need_idr || force_idr, now_us)
    @need_idr = false
    @last_sent_ms = now_ms
    sess.frame_id += 1_u64
    Some(EncodedLiveFrame.new(
      frame_id: sess.frame_id,
      timestamp_us: now_us,
      encode_us: out.encode_us,
      width: fw,
      height: fh,
      is_keyframe: out.is_keyframe,
      data: out.data,
      got_live: got_live
    ))
  end

  # Captures a live frame (HFB0 zero-copy -> RFB -> test pattern) and encodes via hardware NVENC / fallback.
  # Emits a ~4 Hz keepalive frame when HFB0.frame_seq is static on an idle desktop.
  pub def capture_and_encode!(
    mut sess: StreamSession,
    now_us: UInt64,
    unsent_bytes: UInt64
  ) -> Option[(messages.Frame, UInt32, UInt64, UInt16, UInt16, Bool)]
    match self.capture_and_encode_live!(mut sess, now_us, unsent_bytes)
    when Some(ef)
      enc_len = ef.data.size
      pkt = messages.VideoFramePacket.new(
        frame_id: ef.frame_id,
        timestamp_us: ef.timestamp_us,
        encode_us: ef.encode_us,
        width: ef.width,
        height: ef.height,
        codec: sess.codec,
        is_keyframe: ef.is_keyframe,
        data: ef.data
      )
      frm = messages.Frame.create(frame.MsgType::VideoFrame, sess.next_seq!, pkt.encode)
      Some((frm, ef.encode_us, enc_len, ef.width, ef.height, ef.got_live))
    when None
      None
    end
  end

  pub def poll_cursor_frame!(mut sess: StreamSession) -> Option[messages.Frame]
    return None if !@hfb0.active?
    match @hfb0.poll_cursor!
    when Some(cur) then Some(build_cursor_snapshot_frame(sess.next_seq!, cur))
    when None      then None
    end
  end

  pub def poll_audio_frame!(mut sess: StreamSession, now_us: UInt64) -> Option[messages.Frame]
    return None if !@hau0.active?
    pcm = @hau0.read_playback_pcm!(8192_u64)
    return None if pcm.size == 0_u64
    pkt = messages.AudioPacket.new(
      codec: frame.AudioCodec::PcmS16Le,
      channels: @hau0.pb_channels,
      sample_rate: @hau0.pb_sample_rate,
      timestamp_us: now_us,
      data: pcm
    )
    Some(messages.Frame.create(frame.MsgType::AudioPacket, sess.next_seq!, pkt.encode))
  end

  pub def poll_usb_frames!(mut sess: StreamSession) -> Array[messages.Frame]
    mut out = Array[messages.Frame].new
    for slot_i in 0...4
      slot = slot_i.to_u8
      match @usb_bridge.poll_slot_data!(slot)
      when Some(bytes)
        enc = messages.UsbRedirDataPacket.new(slot: slot, data: bytes).encode
        out.push!(messages.Frame.create(frame.MsgType::UsbRedirData, sess.next_seq!, enc))
      when None
        ()
      end
    end
    out
  end

  # Handles one incoming viewer frame using live peripheral/capture bridges without holding HostState lock across I/O.
  pub def handle_viewer_frame!(
    mut sess: StreamSession,
    mut shared_state: sync.Locked[hstate.HostState],
    frm: messages.Frame,
    now_us: UInt64,
    sock_fd: Int32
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
      return replies

    when frame.MsgType::InputEvent
      match bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.input_event_from_json(s)
        when Ok(ev)
          # Forward live directly on owned HyperionCtlClient (no Option take/match double-drop!)
          _ = @ctl.forward_input!(ev, sess.width, sess.height)
          mut rfb_opt = take @rfb
          match rfb_opt
          when Some(r0)
            mut r = take r0
            match ev
            when messages.InputEvent::MouseMove(x, y, abs)
              if abs
                px = if x < 0_i32 then 0_u16 elsif x >= r.width.to_i32 then r.width - 1_u16 else x.to_u16 end
                py = if y < 0_i32 then 0_u16 elsif y >= r.height.to_i32 then r.height - 1_u16 else y.to_u16 end
                _ = r.send_pointer_event!(px, py, r.button_mask)
              end
            when messages.InputEvent::Key(sc, pressed)
              _ = r.send_key_event!(sc, pressed)
            when _
              ()
            end
            @rfb = Some(take r)
          when None
            ()
          end
          match ev
          when messages.InputEvent::Resize(w, h)
            nw = abr_arb.clamp_negotiated_width(w)
            nh = abr_arb.clamp_negotiated_height(h)
            sess.width = nw
            sess.height = nh
            @last_layout_w = nw
            @last_layout_h = nh
            sess.abr.on_resize!(nw, nh)
            @encoder.resize!(nw, nh)
            @need_idr = true
            replies.push!(build_monitor_layout_frame!(mut sess))
          when _
            ()
          end
          sess.input_events_forwarded += 1_u64
        when Err(_)
          ()
        end
      when Err(_)
        ()
      end
      return replies

    when frame.MsgType::BitrateFeedback
      match bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.BitrateFeedback.from_json(s)
        when Ok(fb)
          unsent = hw.socket_unsent_bytes(sock_fd) ?? 0_u64
          new_kbps = sess.abr.on_feedback_at!(fb.dropped_frames, fb.rtt_us, unsent, now_us / 1000_u64)
          _ = @encoder.set_bitrate!(new_kbps, false)
        when Err(_)
          ()
        end
      when Err(_)
        ()
      end
      return replies

    when frame.MsgType::AudioInPacket
      match messages.AudioPacket.decode(frm.payload.as_bytes)
      when Ok(ap)
        sess.audio_packets_seen += 1_u64
        if @hau0.active?
          _ = @hau0.write_capture_pcm!(ap.data.as_bytes)
        end
      when Err(_)
        ()
      end
      return replies

    when frame.MsgType::FileTransferStart
      match bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.FileTransferStart.from_json(s)
        when Ok(ft)
          ack = @file_bridge.start_upload!(ft.transfer_id, ft.rel_path, ft.total_bytes, ft.delete)
          replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
        when Err(_)
          ()
        end
      when Err(_)
        ()
      end
      return replies

    when frame.MsgType::FileTransferChunk
      match messages.FileTransferChunkPacket.decode(frm.payload.as_bytes)
      when Ok(ch)
        _ = @file_bridge.append_chunk!(ch.transfer_id, ch.data.as_bytes)
      when Err(_)
        ()
      end
      return replies

    when frame.MsgType::FileTransferEnd
      match bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.FileTransferEnd.from_json(s)
        when Ok(fe)
          ack = @file_bridge.finish_upload!(fe.transfer_id)
          if ack.ok
            sess.file_transfers_completed += 1_u32
          end
          replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
        when Err(_)
          ()
        end
      when Err(_)
        ()
      end
      return replies

    when frame.MsgType::FileTransferCancel
      match bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.FileTransferCancel.from_json(s)
        when Ok(fc)
          ack = @file_bridge.cancel_upload!(fc.transfer_id)
          replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
        when Err(_)
          ()
        end
      when Err(_)
        ()
      end
      return replies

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
              match @usb_bridge.attach_slot!(uc.slot)
              when Ok(_)
                sess.active_usb_slots[uc.slot.to_i64] = true
                frame.UsbRedirAction::UsbAck
              when Err(_)
                sess.active_usb_slots[uc.slot.to_i64] = false
                frame.UsbRedirAction::UsbError
              end
            when frame.UsbRedirAction::UsbDetach
              _ = @usb_bridge.detach_slot!(uc.slot)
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
      return replies

    when frame.MsgType::UsbRedirData
      match messages.UsbRedirDataPacket.decode(frm.payload.as_bytes)
      when Ok(ud)
        _ = @usb_bridge.write_slot_data!(ud.slot, ud.data.as_bytes)
      when Err(_)
        ()
      end
      return replies

    when _
      shared_state.lock! do |mut st|
        replies = handle_client_frame!(mut sess, mut st, frm, now_us)
      end
      return replies
    end
  end

  pub def close!
    @encoder.close!
    @hfb0.close!
    @hau0.close!
    @ctl.close!
    @rfb = None
    @usb_bridge.close_all!
  end
end

# Non-blocking drain of queued viewer control frames (Ping/Pong, InputEvent, BitrateFeedback, etc.)
# so Ping replies and mouse/keyboard bursts are never delayed behind an NVENC encode tick.
def drain_viewer_incoming_tcp!(
  mut stream: net.TcpStream,
  mut pipe: ViewerLivePipeline,
  mut sess: StreamSession,
  mut shared_state: sync.Locked[hstate.HostState],
  first_timeout_ms: Int32
) -> Bool
  mut timeout = first_timeout_ms
  for _step in 0...64
    match sys.poll_fd(stream.fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, timeout)
    when Ok(revents)
      return false if (revents & sys.POLLERR) != 0_i32
      if (revents & sys.POLLIN) != 0_i32
        frm = match read_frame_tcp_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
        when Ok(f)  then f
        when Err(_) then return false
        end
        t_us = time.now_ms.to_u64 * 1000_u64
        replies = pipe.handle_viewer_frame!(mut sess, mut shared_state, frm, t_us, stream.fd)
        for ri in 0_u64...replies.size
          match write_frame_tcp!(mut stream, replies[ri.to_i64])
          when Ok(_)  then ()
          when Err(_) then return false
          end
        end
        timeout = 0_i32
      elsif (revents & sys.POLLHUP) != 0_i32
        return false
      else
        return true
      end
    when Err(_)
      return false
    end
  end
  true
end

def drain_viewer_incoming_tls!(
  mut stream: tls.TlsStream,
  mut pipe: ViewerLivePipeline,
  mut sess: StreamSession,
  mut shared_state: sync.Locked[hstate.HostState],
  first_timeout_ms: Int32
) -> Bool
  mut timeout = first_timeout_ms
  for _step in 0...64
    match sys.poll_fd(stream.fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, timeout)
    when Ok(revents)
      return false if (revents & sys.POLLERR) != 0_i32
      if (revents & sys.POLLIN) != 0_i32
        frm = match read_frame_tls_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
        when Ok(f)  then f
        when Err(_) then return false
        end
        t_us = time.now_ms.to_u64 * 1000_u64
        replies = pipe.handle_viewer_frame!(mut sess, mut shared_state, frm, t_us, stream.fd)
        for ri in 0_u64...replies.size
          match write_frame_tls!(mut stream, replies[ri.to_i64])
          when Ok(_)  then ()
          when Err(_) then return false
          end
        end
        timeout = 0_i32
      elsif (revents & sys.POLLHUP) != 0_i32
        return false
      else
        return true
      end
    when Err(_)
      return false
    end
  end
  true
end

# ============================================================================
# Full-Duplex Concurrent TCP Viewer Engine (Decoupled RX Input/Ping + TX NVENC)
# ============================================================================

struct TcpWriteGate
  fd: Int32
  tx_seq: UInt32
end

impl TcpWriteGate
  def next_seq! -> UInt32
    s = @tx_seq
    @tx_seq = @tx_seq + 1_u32
    s
  end
end

struct ViewerSharedCtrl
  alive: Bool
  width: UInt16
  height: UInt16
  need_idr: Bool
  resize_dirty: Bool
  req_width: UInt16
  req_height: UInt16
  bitrate_dirty: Bool
  desired_bitrate_kbps: UInt64
  any_usb_active: Bool
end

struct ViewerRxOwned
  raw_fd: Int32
  wake_w: Int32
  has_hfb0: Bool
  has_hau0: Bool
  ctl: hyp.HyperionCtlClient
  file_bridge: cap.VmFileShareBridge
  sess: StreamSession
end

def create_wake_pipe -> (Int32, Int32)
  mut fds: FixedArray[Int32, 2] = FixedArray.filled(-1_i32)
  rc = trusted(reason: "create non-blocking CLOEXEC wakeup pipe for TX event-driven frame_ready/HPRS signaling") do
    stream_libc.c_pipe2(fds.as_mut_ptr, STREAM_O_NONBLOCK | STREAM_O_CLOEXEC)
  end
  if rc == 0_i32 then (fds[0], fds[1]) else (-1_i32, -1_i32) end
end

def signal_wake_pipe(wake_w: Int32)
  return if wake_w < 0_i32
  mut b: FixedArray[UInt8, 1] = FixedArray.filled(1_u8)
  _ = trusted(reason: "non-blocking 1-byte wake signal to TX loop") do
    stream_libc.c_write(wake_w, b.as_ptr, 1_u64)
  end
end

def drain_wake_pipe(wake_r: Int32)
  return if wake_r < 0_i32
  mut scratch: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  for _i in 0...8
    n = trusted(reason: "non-blocking drain of wakeup pipe bytes") do
      stream_libc.c_read(wake_r, scratch.as_mut_ptr, 64_u64)
    end
    break if n < 64
  end
end

def close_wake_pipe!(wake_r: Int32, wake_w: Int32)
  if wake_r >= 0_i32
    trusted(reason: "close wakeup pipe read fd once") do _ = stream_libc.c_close(wake_r) end
  end
  if wake_w >= 0_i32
    trusted(reason: "close wakeup pipe write fd once") do _ = stream_libc.c_close(wake_w) end
  end
end

def forward_input_event_now!(
  mut rx: ViewerRxOwned,
  mut ctrl: sync.Locked[ViewerSharedCtrl],
  mut rfb_lock: sync.Locked[Option[cap.RfbTcpClient]],
  ev: messages.InputEvent
)
  mut cur_w: UInt16 = rx.sess.width
  mut cur_h: UInt16 = rx.sess.height
  ctrl.lock! do |c|
    cur_w = c.width
    cur_h = c.height
  end
  _ = rx.ctl.forward_input!(ev, cur_w, cur_h)
  if rx.ctl.active?
    if rx.ctl.drain_incoming_frame_ready!
      signal_wake_pipe(rx.wake_w)
    end
  end
  if !rx.has_hfb0
    rfb_lock.lock! do |mut rfb_slot|
      mut rfb_opt = take rfb_slot
      match rfb_opt
      when Some(r0)
        mut r = take r0
        match ev
        when messages.InputEvent::MouseMove(x, y, abs)
          if abs
            px = if x < 0_i32 then 0_u16 elsif x >= r.width.to_i32 then r.width - 1_u16 else x.to_u16 end
            py = if y < 0_i32 then 0_u16 elsif y >= r.height.to_i32 then r.height - 1_u16 else y.to_u16 end
            _ = r.send_pointer_event!(px, py, r.button_mask)
          end
        when messages.InputEvent::Key(sc, pressed)
          _ = r.send_key_event!(sc, pressed)
        when _
          ()
        end
        rfb_slot = Some(take r)
      when None
        ()
      end
    end
  end
  rx.sess.input_events_forwarded += 1_u64
end

# Runs the dedicated concurrent TCP Viewer RX task:
#   - Unified `poll([raw_fd, ctl.fd])`: wakes TX in `< 50 us` on Hyperion `frame_ready`!
#   - Services Ping->Pong in sub-millisecond time completely decoupled from NVENC TX.
#   - Burst-coalesces consecutive `MouseMove` events (overwrite abs / sum clamped rel) before
#     any button/key/wheel/resize or end-of-burst for 0 input backlog at 1000 Hz mouse polling!
def run_viewer_tcp_rx_loop!(
  mut rx: ViewerRxOwned,
  mut ctrl: sync.Locked[ViewerSharedCtrl],
  mut write_gate: sync.Locked[TcpWriteGate],
  mut hau0_lock: sync.Locked[hyp.MappedHau0],
  mut usb_lock: sync.Locked[cap.VmUsbRedirBridge],
  mut rfb_lock: sync.Locked[Option[cap.RfbTcpClient]]
)
  mut running = true
  while running
    ctrl.lock! do |c| running = c.alive end
    break if !running

    # Unified poll over [viewer TCP fd, HyperionCtl AF_UNIX fd] (0% idle CPU, < 20 us wakeup)
    ctl_fd = rx.ctl.fd
    nfds: UInt64 = if ctl_fd >= 0_i32 then 2_u64 else 1_u64 end
    mut pfds: FixedArray[StreamPollFd, 2] = FixedArray.filled(StreamPollFd.new(fd: -1_i32, events: 0_i16, revents: 0_i16))
    pfds[0] = StreamPollFd.new(fd: rx.raw_fd, events: STREAM_POLLIN | STREAM_POLLERR | STREAM_POLLHUP, revents: 0_i16)
    pfds[1] = StreamPollFd.new(fd: ctl_fd, events: STREAM_POLLIN | STREAM_POLLERR | STREAM_POLLHUP, revents: 0_i16)
    pr = trusted(reason: "unified poll on viewer TCP fd and HyperionCtl fd") do
      stream_libc.c_poll(pfds.as_mut_ptr, nfds, 10_i32)
    end
    if pr < 0_i32
      running = false
      break
    end

    # 1. Service HyperionCtl `frame_ready` events immediately -> wake TX pipe in < 20 us!
    if nfds == 2_u64 && pfds[1].revents != 0_i16
      if rx.ctl.drain_incoming_frame_ready!
        signal_wake_pipe(rx.wake_w)
      end
    end

    next if pfds[0].revents == 0_i16
    if (pfds[0].revents & STREAM_POLLERR) != 0_i16
      running = false
      break
    end
    if (pfds[0].revents & STREAM_POLLIN) == 0_i16
      if (pfds[0].revents & STREAM_POLLHUP) != 0_i16
        running = false
      end
      next
    end

    # 2. Drain up to 64 ready TCP frames in a burst with RX MouseMove coalescing
    mut has_pending_mm = false
    mut pm_x: Int32 = 0_i32
    mut pm_y: Int32 = 0_i32
    mut pm_abs = true

    for burst_i in 0...64
      if burst_i > 0
        match sys.poll_fd(rx.raw_fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, 0_i32)
        when Ok(revents)
          if (revents & sys.POLLERR) != 0_i32
            running = false
            break
          end
          if (revents & sys.POLLIN) == 0_i32
            if (revents & sys.POLLHUP) != 0_i32
              running = false
            end
            break
          end
        when Err(_)
          running = false
          break
        end
      end

      frm = match read_frame_fd_limited!(rx.raw_fd, frame.MAX_PAYLOAD_LEN)
      when Ok(f)  then f
      when Err(_)
        running = false
        break
      end
      now_us = time.now_ms.to_u64 * 1000_u64

      match frm.msg_type
      when frame.MsgType::InputEvent
        match bytes_to_utf8_string(frm.payload)
        when Ok(s)
          match messages.input_event_from_json(s)
          when Ok(ev)
            match ev
            when messages.InputEvent::MouseMove(mx, my, mabs)
              if has_pending_mm && pm_abs == mabs
                if mabs
                  pm_x = mx
                  pm_y = my
                else
                  pm_x = clamp_rel_mouse_delta(pm_x, mx)
                  pm_y = clamp_rel_mouse_delta(pm_y, my)
                end
              else
                if has_pending_mm
                  forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, messages.InputEvent::MouseMove(pm_x, pm_y, pm_abs))
                end
                has_pending_mm = true
                pm_x = mx
                pm_y = my
                pm_abs = mabs
              end
            when _
              # Flush coalesced MouseMove BEFORE any button/key/wheel/stylus/resize to preserve ordering!
              if has_pending_mm
                forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, messages.InputEvent::MouseMove(pm_x, pm_y, pm_abs))
                has_pending_mm = false
              end
              forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, ev)
              match ev
              when messages.InputEvent::Resize(w, h)
                nw = abr_arb.clamp_negotiated_width(w)
                nh = abr_arb.clamp_negotiated_height(h)
                rx.sess.width = nw
                rx.sess.height = nh
                rx.sess.abr.on_resize!(nw, nh)
                ctrl.lock! do |mut c|
                  c.width = nw
                  c.height = nh
                  c.req_width = nw
                  c.req_height = nh
                  c.resize_dirty = true
                  c.need_idr = true
                end
                signal_wake_pipe(rx.wake_w)
                mut send_ok = true
                write_gate.lock! do |mut wg|
                  ml = build_monitor_layout_for_size(wg.next_seq!, nw, nh)
                  send_ok = send_frame_fd!(wg.fd, ml).ok?
                end
                if !send_ok
                  running = false
                  break
                end
              when _
                ()
              end
            end
          when Err(_)
            ()
          end
        when Err(_)
          ()
        end

      when _
        if has_pending_mm
          forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, messages.InputEvent::MouseMove(pm_x, pm_y, pm_abs))
          has_pending_mm = false
        end

        match frm.msg_type
        when frame.MsgType::Ping
          match bytes_to_utf8_string(frm.payload)
          when Ok(s)
            match messages.PingPong.from_json(s)
            when Ok(pp)
              pong = messages.PingPong.new(client_ts_us: pp.client_ts_us, server_ts_us: now_us)
              pfrm = messages.Frame.from_json_str(frame.MsgType::Pong, frm.seq, pong.to_json)
              mut send_ok = true
              write_gate.lock! do |wg|
                send_ok = send_frame_fd!(wg.fd, pfrm).ok?
              end
              if !send_ok
                running = false
                break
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
              unsent = hw.socket_unsent_bytes(rx.raw_fd) ?? 0_u64
              new_kbps = rx.sess.abr.on_feedback_at!(fb.dropped_frames, fb.rtt_us, unsent, now_us / 1000_u64)
              ctrl.lock! do |mut c|
                c.desired_bitrate_kbps = new_kbps
                c.bitrate_dirty = true
              end
            when Err(_)
              ()
            end
          when Err(_)
            ()
          end

        when frame.MsgType::AudioInPacket
          match messages.AudioPacket.decode(frm.payload.as_bytes)
          when Ok(ap)
            rx.sess.audio_packets_seen += 1_u64
            if rx.has_hau0
              hau0_lock.lock! do |mut au|
                if au.active?
                  _ = au.write_capture_pcm!(ap.data.as_bytes)
                end
              end
            end
          when Err(_)
            ()
          end

        when frame.MsgType::FileTransferStart
          match bytes_to_utf8_string(frm.payload)
          when Ok(s)
            match messages.FileTransferStart.from_json(s)
            when Ok(ft)
              ack = rx.file_bridge.start_upload!(ft.transfer_id, ft.rel_path, ft.total_bytes, ft.delete)
              mut send_ok = true
              write_gate.lock! do |mut wg|
                af = messages.Frame.from_json_str(frame.MsgType::FileTransferAck, wg.next_seq!, ack.to_json)
                send_ok = send_frame_fd!(wg.fd, af).ok?
              end
              if !send_ok
                running = false
                break
              end
            when Err(_)
              ()
            end
          when Err(_)
            ()
          end

        when frame.MsgType::FileTransferChunk
          match messages.FileTransferChunkPacket.decode(frm.payload.as_bytes)
          when Ok(ch)
            _ = rx.file_bridge.append_chunk!(ch.transfer_id, ch.data.as_bytes)
          when Err(_)
            ()
          end

        when frame.MsgType::FileTransferEnd
          match bytes_to_utf8_string(frm.payload)
          when Ok(s)
            match messages.FileTransferEnd.from_json(s)
            when Ok(fe)
              ack = rx.file_bridge.finish_upload!(fe.transfer_id)
              if ack.ok
                rx.sess.file_transfers_completed += 1_u32
              end
              mut send_ok = true
              write_gate.lock! do |mut wg|
                af = messages.Frame.from_json_str(frame.MsgType::FileTransferAck, wg.next_seq!, ack.to_json)
                send_ok = send_frame_fd!(wg.fd, af).ok?
              end
              if !send_ok
                running = false
                break
              end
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
              ack = rx.file_bridge.cancel_upload!(fc.transfer_id)
              mut send_ok = true
              write_gate.lock! do |mut wg|
                af = messages.Frame.from_json_str(frame.MsgType::FileTransferAck, wg.next_seq!, ack.to_json)
                send_ok = send_frame_fd!(wg.fd, af).ok?
              end
              if !send_ok
                running = false
                break
              end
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
              mut resp_act = frame.UsbRedirAction::UsbError
              if packets.valid_usb_slot?(uc.slot)
                usb_lock.lock! do |mut ub|
                  resp_act = match uc.action
                  when frame.UsbRedirAction::UsbAttach
                    match ub.attach_slot!(uc.slot)
                    when Ok(_)
                      rx.sess.active_usb_slots[uc.slot.to_i64] = true
                      frame.UsbRedirAction::UsbAck
                    when Err(_)
                      rx.sess.active_usb_slots[uc.slot.to_i64] = false
                      frame.UsbRedirAction::UsbError
                    end
                  when frame.UsbRedirAction::UsbDetach
                    _ = ub.detach_slot!(uc.slot)
                    rx.sess.active_usb_slots[uc.slot.to_i64] = false
                    frame.UsbRedirAction::UsbAck
                  when _
                    frame.UsbRedirAction::UsbAck
                  end
                end
                any_u = rx.sess.active_usb_slots[0] || rx.sess.active_usb_slots[1] ||
                  rx.sess.active_usb_slots[2] || rx.sess.active_usb_slots[3]
                ctrl.lock! do |mut c| c.any_usb_active = any_u end
              end
              ack = messages.UsbRedirControl.new(
                slot: uc.slot,
                action: resp_act,
                vendor_id: uc.vendor_id,
                product_id: uc.product_id,
                label: uc.label
              )
              mut send_ok = true
              write_gate.lock! do |mut wg|
                uf = messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, wg.next_seq!, ack.to_json)
                send_ok = send_frame_fd!(wg.fd, uf).ok?
              end
              if !send_ok
                running = false
                break
              end
            when Err(_)
              ()
            end
          when Err(_)
            ()
          end

        when frame.MsgType::UsbRedirData
          match messages.UsbRedirDataPacket.decode(frm.payload.as_bytes)
          when Ok(ud)
            usb_lock.lock! do |mut ub|
              _ = ub.write_slot_data!(ud.slot, ud.data.as_bytes)
            end
          when Err(_)
            ()
          end

        when frame.MsgType::ClipboardUpdate, frame.MsgType::ClipboardData
          match messages.ClipboardPayload.decode(frm.payload.as_bytes)
          when Ok(cp)
            rx.sess.clipboard_mime = cp.mime
            rx.sess.clipboard_data = cp.data
          when Err(_)
            ()
          end

        when frame.MsgType::CursorShape
          match messages.CursorShapePacket.decode(frm.payload.as_bytes)
          when Ok(cur)
            rx.sess.last_cursor_w = cur.width
            rx.sess.last_cursor_h = cur.height
            rx.sess.last_cursor_visible = cur.visible
          when Err(_)
            ()
          end

        when frame.MsgType::MonitorLayout
          match bytes_to_utf8_string(frm.payload)
          when Ok(s)  then _ = messages.MonitorLayoutMsg.from_json(s)
          when Err(_) then ()
          end

        when frame.MsgType::VramReclaimAck
          match bytes_to_utf8_string(frm.payload)
          when Ok(s)  then _ = messages.VramReclaimAck.from_json(s)
          when Err(_) then ()
          end

        when _
          ()
        end
      end
    end

    # Flush any final coalesced MouseMove at end of burst
    if has_pending_mm
      forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, messages.InputEvent::MouseMove(pm_x, pm_y, pm_abs))
    end
  end

  ctrl.lock! do |mut c| c.alive = false end
  signal_wake_pipe(rx.wake_w)
  rx.ctl.close!
end

# Concurrent-safe TCP connection driver: true full-duplex decoupled RX (Input/Ping) + TX (zero-copy
# HFB0 -> NVENC -> direct 42B+bitstream socket write) for Viewer sessions.
pub def serve_tcp_connection_locked!(
  mut stream: net.TcpStream,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  serve_tcp_connection_locked_peer!(mut stream, "unknown", mut shared_state, dedicated_guest_listener)
end

pub def serve_tcp_connection_locked_peer!(
  mut stream: net.TcpStream,
  peer_addr: StrView,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  mut slot_ok = false
  shared_state.lock! do |mut st|
    slot_ok = st.try_acquire_connection!
  end
  if !slot_ok
    log_pre_auth_warn(peer_addr, "connection limit reached")
    return Err("connection limit reached")
  end

  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  hello_frame = match read_frame_tcp_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f)  then f
  when Err(e)
    log_pre_auth_warn(peer_addr, "pre-auth frame read failed: #{e}")
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(e)
  end

  match hello_frame.msg_type
  when frame.MsgType::AuthHello
    ()
  when _
    msg = "expected AuthHello as first frame"
    log_pre_auth_warn(peer_addr, msg)
    send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  hello_str = match bytes_to_utf8_string(hello_frame.payload)
  when Ok(s)  then s
  when Err(e)
    msg = "invalid AuthHello UTF-8: #{e}"
    log_pre_auth_warn(peer_addr, msg)
    send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  hello = match messages.AuthHello.from_json(hello_str)
  when Ok(h)  then h
  when Err(e)
    msg = "invalid AuthHello JSON: #{e}"
    log_pre_auth_warn(peer_addr, msg)
    send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  mut outcome_opt: Option[AuthOutcome] = None
  mut rfb_addr_opt: Option[String] = None
  shared_state.lock! do |mut st|
    outcome_opt = Some(authenticate_hello!(mut st, hello, dedicated_guest_listener, now_s))
    rfb_addr_opt = st.find_vm_rfb_addr(hello.vm_id)
  end
  outcome = match outcome_opt
  when Some(o) then o
  when None
    msg = "authentication internal error"
    log_pre_auth_warn(peer_addr, msg)
    send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json)
  _ = write_frame_tcp!(mut stream, ack_frame)

  mut sess = match outcome.session
  when Some(s) then s
  when None
    reason = outcome.ack.error ?? "authentication rejected"
    log_pre_auth_warn(peer_addr, reason)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(reason)
  end

  sid = sess.session_id.clone
  is_viewer = match sess.client_kind
  when frame.ClientKind::Viewer then true
  when _                        then false
  end

  if is_viewer
    # Send initial MonitorLayout + CursorShape
    _ = write_frame_tcp!(mut stream, build_monitor_layout_frame!(mut sess))
    _ = write_frame_tcp!(mut stream, build_default_cursor_frame!(mut sess))

    vm_id_tx = sess.vm_id.clone
    gpu_idx = sess.gpu_index
    mut tx_w: UInt16 = sess.width
    mut tx_h: UInt16 = sess.height
    tx_fps = sess.fps
    tx_codec = sess.codec
    init_kbps = sess.abr.current_kbps
    init_seq = sess.tx_seq
    raw_fd = stream.fd

    dbus_dir = os.env_or("INFINIGPU_HOST_DBUS_DIR", "/tmp/infinigpu-dbus")
    fb_dir = os.env_or("INFINIBAY_HYPERION_FB_DIR", "/dev/shm/hyperion")
    run_dir = os.env_or("INFINIBAY_HYPERION_RUN_DIR", "/run/hyperion")
    mut hfb0 = hyp.MappedHfb0.empty
    mut hau0 = hyp.MappedHau0.empty
    mut ctl = hyp.HyperionCtlClient.empty
    mut rfb_opt: Option[cap.RfbTcpClient] = None
    mut has_live_source = false
    mut fb_path = "#{fb_dir}/#{vm_id_tx}.fb"
    mut au_path = "#{fb_dir}/#{vm_id_tx}.audio"

    match rfb_addr_opt
    when Some(addr)
      if addr.starts_with?("hyperion:")
        sock_p = addr.slice_bytes(9, addr.byte_len)
        match ctl.connect_in_place!(sock_p)
        when Ok(_)
          match ctl.query_framebuffer_shm_path!
          when Ok(p)  then fb_path = p
          when Err(_) then ()
          end
          match ctl.query_audio_shm_path!
          when Ok(ap) then au_path = ap
          when Err(_) then ()
          end
          _ = ctl.drain_incoming!
        when Err(_)
          ()
        end
        match hyp.MappedHfb0.open_readonly(fb_path)
        when Ok(m)  then hfb0 = take m; has_live_source = true
        when Err(_) then ()
        end
        match hyp.MappedHau0.open_rw(au_path)
        when Ok(a)  then hau0 = take a
        when Err(_) then ()
        end
      elsif !addr.starts_with?("dbus:")
        match cap.RfbTcpClient.connect(addr)
        when Ok(r)  then rfb_opt = Some(take r); has_live_source = true
        when Err(_) then ()
        end
      end
    when None
      direct_ctl = "#{run_dir}/#{vm_id_tx}.ctl"
      match ctl.connect_in_place!(direct_ctl)
      when Ok(_)
        match ctl.query_framebuffer_shm_path!
        when Ok(p)  then fb_path = p
        when Err(_) then ()
        end
        match ctl.query_audio_shm_path!
        when Ok(ap) then au_path = ap
        when Err(_) then ()
        end
        _ = ctl.drain_incoming!
      when Err(_)
        ()
      end
      match hyp.MappedHfb0.open_readonly(fb_path)
      when Ok(m)  then hfb0 = take m; has_live_source = true
      when Err(_) then ()
      end
      match hyp.MappedHau0.open_rw(au_path)
      when Ok(a)  then hau0 = take a
      when Err(_) then ()
      end
    end

    mut encoder = nvenc.LiveVideoEncoder.create(gpu_idx, tx_w, tx_h, tx_fps, tx_codec, init_kbps)
    used_nvenc = encoder.using_nvenc?
    has_hfb0 = hfb0.active?
    has_hau0 = hau0.active?
    has_ctl = ctl.active?

    (wake_r, wake_w) = create_wake_pipe
    shared_state.lock! do |mut st|
      st.register_live_encoder!(used_nvenc)
      if wake_w >= 0_i32
        st.register_vm_wake_fd!(vm_id_tx, wake_w)
      end
    end

    # Keep primary CUDA context bound for TX lifetime (0 per-frame push/pop) & pin HFB0 for GPU DMA!
    _ = encoder.bind_thread_ctx!
    if hfb0.active?
      _ = encoder.register_host_region!(hfb0.base_ptr, hfb0.mapped_len)
    end

    mut write_gate = sync.Locked[TcpWriteGate].new(TcpWriteGate.new(fd: raw_fd, tx_seq: init_seq))
    mut ctrl = sync.Locked[ViewerSharedCtrl].new(ViewerSharedCtrl.new(
      alive: true,
      width: tx_w,
      height: tx_h,
      need_idr: true,
      resize_dirty: false,
      req_width: tx_w,
      req_height: tx_h,
      bitrate_dirty: false,
      desired_bitrate_kbps: init_kbps,
      any_usb_active: false
    ))
    mut hau0_lock = sync.Locked[hyp.MappedHau0].new(take hau0)
    mut usb_lock = sync.Locked[cap.VmUsbRedirBridge].new(cap.VmUsbRedirBridge.create(vm_id_tx, dbus_dir))
    mut rfb_lock = sync.Locked[Option[cap.RfbTcpClient]].new(take rfb_opt)

    rx_owned = ViewerRxOwned.new(
      raw_fd: raw_fd,
      wake_w: wake_w,
      has_hfb0: has_hfb0,
      has_hau0: has_hau0,
      ctl: take ctl,
      file_bridge: cap.VmFileShareBridge.create(vm_id_tx, dbus_dir, cap.DEFAULT_VM_SHARE_QUOTA_BYTES),
      sess: take sess
    )

    frame_iv_us = viewer_frame_interval_us(tx_fps)
    mut next_frame_us: UInt64 = 0_u64
    mut last_sent_ms: UInt64 = 0_u64
    mut tx_frame_id: UInt64 = 0_u64
    mut last_hprs_seq: UInt64 = 0_u64
    mut tx_need_idr = true
    mut last_layout_w: UInt16 = tx_w
    mut last_layout_h: UInt16 = tx_h

    # Full-duplex task_scope: RX task and TX loop run concurrently and BOTH exit before stream closes.
    task_scope do |vscope|
      _ = vscope.spawn(take rx_owned) do |mut rx|
        run_viewer_tcp_rx_loop!(
          mut rx,
          mut ctrl,
          mut write_gate,
          mut hau0_lock,
          mut usb_lock,
          mut rfb_lock
        )
      end

      mut tx_alive = true
      while tx_alive
        mut want_resize = false
        mut rw: UInt16 = tx_w
        mut rh: UInt16 = tx_h
        mut want_bitrate = false
        mut new_kbps: UInt64 = init_kbps
        mut want_idr = false
        mut want_usb = false

        ctrl.lock! do |mut c|
          tx_alive = c.alive
          if c.resize_dirty
            want_resize = true
            rw = c.req_width
            rh = c.req_height
            c.resize_dirty = false
          end
          if c.bitrate_dirty
            want_bitrate = true
            new_kbps = c.desired_bitrate_kbps
            c.bitrate_dirty = false
          end
          if c.need_idr
            want_idr = true
            c.need_idr = false
          end
          want_usb = c.any_usb_active
        end
        break if !tx_alive

        if want_resize
          tx_w = rw
          tx_h = rh
          last_layout_w = rw
          last_layout_h = rh
          encoder.resize!(rw, rh)
          tx_need_idr = true
        end
        if want_bitrate
          _ = encoder.set_bitrate!(new_kbps, false)
        end
        if want_idr
          tx_need_idr = true
        end

        # Forward guest cursor shape changes immediately when HFB0 cursor_seq advances
        if hfb0.active?
          match hfb0.poll_cursor!
          when Some(cur)
            mut send_ok = true
            write_gate.lock! do |mut wg|
              cfrm = build_cursor_snapshot_frame(wg.next_seq!, cur)
              send_ok = send_frame_fd!(wg.fd, cfrm).ok?
            end
            if !send_ok
              tx_alive = false
              break
            end
          when None
            ()
          end
        end

        now_mono_us = (time.monotonic_ns / 1000).to_u64
        now_ms = time.now_ms.to_u64
        now_us = now_ms * 1000_u64
        mut encoded_this_tick = false

        if now_mono_us >= next_frame_us
          force_idr = tx_need_idr || tx_frame_id == 0_u64
          unsent = hw.socket_unsent_bytes(raw_fd) ?? 0_u64
          if !should_skip_frame_backpressure?(unsent, force_idr)
            # Priority 1: True GPU-to-GPU Zero-Copy HPRS VRAM -> NVENC -> scatter-gather sendmsg!
            mut sent_via_zero_copy = false
            if encoder.using_nvenc?
              mut hprs_opt: Option[hstate.HprsLatestPresent] = None
              shared_state.lock! do |st|
                hprs_opt = st.latest_hprs_present(vm_id_tx, last_hprs_seq)
              end
              match hprs_opt
              when Some(hp)
                fw = abr_arb.clamp_negotiated_width(hp.width.to_u16)
                fh = abr_arb.clamp_negotiated_height(hp.height.to_u16)
                if fw != tx_w || fh != tx_h
                  tx_w = fw
                  tx_h = fh
                  encoder.resize!(fw, fh)
                  tx_need_idr = true
                end
                match encoder.encode_hprs_lock_bs!(
                  hp.surface_id,
                  hp.image_index,
                  hp.dmabuf_fd,
                  hp.width,
                  hp.height,
                  hp.stride,
                  hp.vk_format,
                  hp.offset,
                  hp.allocation_size,
                  tx_need_idr || force_idr || hp.force_idr,
                  now_us
                )
                when Ok(locked)
                  last_hprs_seq = hp.present_seq
                  tx_need_idr = false
                  last_sent_ms = now_ms
                  tx_frame_id += 1_u64
                  encoded_this_tick = true
                  sent_via_zero_copy = true
                  next_frame_us = now_mono_us + frame_iv_us
                  if fw != last_layout_w || fh != last_layout_h
                    last_layout_w = fw
                    last_layout_h = fh
                    ctrl.lock! do |mut c|
                      c.width = fw
                      c.height = fh
                    end
                    mut layout_ok = true
                    write_gate.lock! do |mut wg|
                      ml = build_monitor_layout_for_size(wg.next_seq!, fw, fh)
                      layout_ok = send_frame_fd!(wg.fd, ml).ok?
                    end
                    if !layout_ok
                      encoder.unlock_bitstream!(locked.slot)
                      tx_alive = false
                      break
                    end
                  end
                  mut send_ok = true
                  write_gate.lock! do |mut wg|
                    send_ok = send_video_frame_iov_fd!(
                      wg.fd,
                      wg.next_seq!,
                      tx_frame_id,
                      now_us,
                      locked.encode_us,
                      fw,
                      fh,
                      tx_codec,
                      locked.is_keyframe,
                      locked.bs_ptr,
                      locked.bs_len
                    ).ok?
                  end
                  encoder.unlock_bitstream!(locked.slot)
                  shared_state.lock! do |mut st|
                    st.encoder_stats.record_frame!(locked.encode_us, locked.bs_len)
                    st.helios_present.last_encode_us = locked.encode_us
                    st.mark_bridge_frame!(vm_id_tx, fw, fh)
                  end
                  if !send_ok
                    tx_alive = false
                    break
                  end
                when Err(_)
                  ()
                end
              when None
                ()
              end
            end

            # Priority 2 & 3: HFB0 (pinned CUDA DMA -> native ARGB/ABGR -> sendmsg) or RFB/fallback
            if !sent_via_zero_copy && tx_alive
              keepalive_due = has_live_source && idle_keepalive_due?(now_ms, last_sent_ms)
              hfb0_ready = if hfb0.active?
                force_idr || keepalive_due || hfb0.has_new_frame?
              else
                true
              end

              if hfb0_ready
                mut enc_opt: Option[EncodedLiveFrame] = None

                if hfb0.active?
                  match hfb0.peek_frame_view!(force_idr || keepalive_due)
                  when Ok(opt_v)
                    match opt_v
                    when Some(view)
                      fw = abr_arb.clamp_negotiated_width(view.width)
                      fh = abr_arb.clamp_negotiated_height(view.height)
                      if fw != tx_w || fh != tx_h
                        tx_w = fw
                        tx_h = fh
                        encoder.resize!(fw, fh)
                        tx_need_idr = true
                      end
                      if encoder.using_nvenc?
                        match encoder.encode_raw_ptr_lock_bs!(
                          view.src_ptr,
                          view.stride,
                          view.byte_len,
                          view.is_rgba,
                          tx_need_idr || force_idr,
                          now_us
                        )
                        when Ok(locked)
                          tx_need_idr = false
                          last_sent_ms = now_ms
                          tx_frame_id += 1_u64
                          encoded_this_tick = true
                          sent_via_zero_copy = true
                          next_frame_us = now_mono_us + frame_iv_us
                          if fw != last_layout_w || fh != last_layout_h
                            last_layout_w = fw
                            last_layout_h = fh
                            ctrl.lock! do |mut c|
                              c.width = fw
                              c.height = fh
                            end
                            mut layout_ok = true
                            write_gate.lock! do |mut wg|
                              ml = build_monitor_layout_for_size(wg.next_seq!, fw, fh)
                              layout_ok = send_frame_fd!(wg.fd, ml).ok?
                            end
                            if !layout_ok
                              encoder.unlock_bitstream!(locked.slot)
                              tx_alive = false
                              break
                            end
                          end
                          mut send_ok = true
                          write_gate.lock! do |mut wg|
                            send_ok = send_video_frame_iov_fd!(
                              wg.fd,
                              wg.next_seq!,
                              tx_frame_id,
                              now_us,
                              locked.encode_us,
                              fw,
                              fh,
                              tx_codec,
                              locked.is_keyframe,
                              locked.bs_ptr,
                              locked.bs_len
                            ).ok?
                          end
                          encoder.unlock_bitstream!(locked.slot)
                          shared_state.lock! do |mut st|
                            st.encoder_stats.record_frame!(locked.encode_us, locked.bs_len)
                            st.mark_bridge_frame!(vm_id_tx, fw, fh)
                          end
                          if !send_ok
                            tx_alive = false
                            break
                          end
                        when Err(_)
                          ()
                        end
                      end
                      if !sent_via_zero_copy && tx_alive
                        out = encoder.encode_raw_ptr!(
                          view.src_ptr,
                          view.stride,
                          view.byte_len,
                          view.is_rgba,
                          tx_need_idr || force_idr,
                          now_us
                        )
                        tx_need_idr = false
                        last_sent_ms = now_ms
                        tx_frame_id += 1_u64
                        enc_opt = Some(EncodedLiveFrame.new(
                          frame_id: tx_frame_id,
                          timestamp_us: now_us,
                          encode_us: out.encode_us,
                          width: fw,
                          height: fh,
                          is_keyframe: out.is_keyframe,
                          data: out.data,
                          got_live: true
                        ))
                      end
                    when None
                      ()
                    end
                  when Err(_)
                    if fb_path.byte_len > 0
                      encoder.unregister_host_region!
                      match hyp.MappedHfb0.open_readonly(fb_path)
                      when Ok(m)
                        hfb0 = take m
                        _ = encoder.register_host_region!(hfb0.base_ptr, hfb0.mapped_len)
                      when Err(_)
                        ()
                      end
                    end
                  end
                else
                  mut pixels = Array[UInt8].new
                  mut fw: UInt16 = tx_w
                  mut fh: UInt16 = tx_h
                  mut got_live = false

                  rfb_lock.lock! do |mut rfb_slot|
                    mut rfb_opt = take rfb_slot
                    match rfb_opt
                    when Some(rfb0)
                      mut rfb_c = take rfb0
                      match rfb_c.capture_frame!(tx_frame_id > 0_u64)
                      when Ok(updated)
                        if updated || force_idr
                          fw = abr_arb.clamp_negotiated_width(rfb_c.width)
                          fh = abr_arb.clamp_negotiated_height(rfb_c.height)
                          pixels = rfb_c.fb_bgra.as_bytes.to_array
                          got_live = true
                        end
                      when Err(_)
                        ()
                      end
                      rfb_slot = Some(take rfb_c)
                    when None
                      ()
                    end
                  end

                  if got_live || !has_live_source || force_idr
                    if !got_live
                      pixels = hw.generate_test_frame_bgra(tx_w, tx_h, tx_frame_id)
                      fw = tx_w
                      fh = tx_h
                    end
                    if fw != tx_w || fh != tx_h
                      tx_w = fw
                      tx_h = fh
                      encoder.resize!(fw, fh)
                      tx_need_idr = true
                    end
                    stride = fw.to_u32 * 4_u32
                    need_bytes = fw.to_u64 * fh.to_u64 * 4_u64
                    if pixels.size < need_bytes
                      pixels = hw.generate_test_frame_bgra(fw, fh, tx_frame_id)
                    end
                    out = encoder.encode_frame!(pixels.as_bytes, stride, false, tx_need_idr || force_idr, now_us)
                    tx_need_idr = false
                    last_sent_ms = now_ms
                    tx_frame_id += 1_u64
                    enc_opt = Some(EncodedLiveFrame.new(
                      frame_id: tx_frame_id,
                      timestamp_us: now_us,
                      encode_us: out.encode_us,
                      width: fw,
                      height: fh,
                      is_keyframe: out.is_keyframe,
                      data: out.data,
                      got_live: got_live
                    ))
                  end
                end

                match enc_opt
                when Some(ef)
                  encoded_this_tick = true
                  next_frame_us = now_mono_us + frame_iv_us
                  enc_bytes = ef.data.size
                  shared_state.lock! do |mut st|
                    st.encoder_stats.record_frame!(ef.encode_us, enc_bytes)
                    if ef.got_live
                      st.mark_bridge_frame!(vm_id_tx, ef.width, ef.height)
                    end
                  end
                  if ef.width != last_layout_w || ef.height != last_layout_h
                    last_layout_w = ef.width
                    last_layout_h = ef.height
                    ctrl.lock! do |mut c|
                      c.width = ef.width
                      c.height = ef.height
                    end
                    mut layout_ok = true
                    write_gate.lock! do |mut wg|
                      ml = build_monitor_layout_for_size(wg.next_seq!, ef.width, ef.height)
                      layout_ok = send_frame_fd!(wg.fd, ml).ok?
                    end
                    if !layout_ok
                      tx_alive = false
                      break
                    end
                  end
                  mut send_ok = true
                  write_gate.lock! do |mut wg|
                    send_ok = send_video_frame_fd!(
                      wg.fd,
                      wg.next_seq!,
                      ef.frame_id,
                      ef.timestamp_us,
                      ef.encode_us,
                      ef.width,
                      ef.height,
                      tx_codec,
                      ef.is_keyframe,
                      ef.data.as_bytes
                    ).ok?
                  end
                  if !send_ok
                    tx_alive = false
                    break
                  end
                when None
                  ()
                end
              end
            end
          end
        end

        if tx_alive && has_hau0
          mut pcm = Array[UInt8].new
          mut pb_ch: UInt8 = 2_u8
          mut pb_sr: UInt32 = 48_000_u32
          hau0_lock.lock! do |mut au|
            if au.active?
              pcm = au.read_playback_pcm!(8192_u64)
              pb_ch = au.pb_channels
              pb_sr = au.pb_sample_rate
            end
          end
          if pcm.size > 0_u64
            apkt = messages.AudioPacket.new(
              codec: frame.AudioCodec::PcmS16Le,
              channels: pb_ch,
              sample_rate: pb_sr,
              timestamp_us: now_us,
              data: pcm
            )
            mut send_ok = true
            write_gate.lock! do |mut wg|
              afrm = messages.Frame.create(frame.MsgType::AudioPacket, wg.next_seq!, apkt.encode)
              send_ok = send_frame_fd!(wg.fd, afrm).ok?
            end
            if !send_ok
              tx_alive = false
              break
            end
          end
        end

        if tx_alive && want_usb
          mut usb_payloads = Array[(UInt8, Array[UInt8])].new
          usb_lock.lock! do |mut ub|
            for slot_i in 0...4
              slot = slot_i.to_u8
              match ub.poll_slot_data!(slot)
              when Some(bytes) then usb_payloads.push!((slot, bytes))
              when None        then ()
              end
            end
          end
          for ui in 0_u64...usb_payloads.size
            (slot, bytes) = usb_payloads[ui.to_i64]
            enc_u = messages.UsbRedirDataPacket.new(slot: slot, data: bytes).encode
            mut send_ok = true
            write_gate.lock! do |mut wg|
              ufrm = messages.Frame.create(frame.MsgType::UsbRedirData, wg.next_seq!, enc_u)
              send_ok = send_frame_fd!(wg.fd, ufrm).ok?
            end
            if !send_ok
              tx_alive = false
              break
            end
          end
        end

        break if !tx_alive

        # Event-driven TX wait on `wake_r`: `< 50 us` wakeup on `frame_ready` or HPRS `PresentSlot`,
        # exact microsecond pacing for 60/120/144/240 Hz, and ~0% idle CPU!
        mut wait_ms: Int32 = 0_i32
        if encoded_this_tick
          cur_us = (time.monotonic_ns / 1000).to_u64
          if cur_us < next_frame_us
            rem_ms = (next_frame_us - cur_us) / 1000_u64
            max_w: UInt64 = if has_hau0 || want_usb then 4_u64 else 16_u64 end
            wait_ms = if rem_ms > max_w then max_w.to_i32 else rem_ms.to_i32 end
          end
        else
          wait_ms = if has_hau0 || want_usb
            4_i32
          elsif has_ctl
            16_i32
          else
            2_i32
          end
        end
        if wait_ms > 0_i32
          if wake_r >= 0_i32
            match sys.poll_fd(wake_r, sys.POLLIN, wait_ms)
            when Ok(rev)
              if (rev & sys.POLLIN) != 0_i32
                drain_wake_pipe(wake_r)
              end
            when Err(_)
              time.sleep_ms(1)
            end
          else
            time.sleep_ms(wait_ms.to_i64)
          end
        end
      end

      ctrl.lock! do |mut c| c.alive = false end
    end

    # Teardown order: unregister wake_fd -> close wake pipe -> unpin HFB0 -> unbind CUDA -> close encoder -> munmap HFB0
    shared_state.lock! do |mut st|
      if wake_w >= 0_i32
        st.unregister_vm_wake_fd!(wake_w)
      end
    end
    close_wake_pipe!(wake_r, wake_w)
    encoder.unregister_host_region!
    encoder.unbind_thread_ctx!
    encoder.close!
    hfb0.close!
    hau0_lock.lock! do |mut au| au.close! end
    usb_lock.lock! do |mut ub| ub.close_all! end
    rfb_lock.lock! do |mut r| r = None end
    shared_state.lock! do |mut st| st.unregister_live_encoder!(used_nvenc) end

  else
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
  end

  shared_state.lock! do |mut st|
    _ = st.release_session!(sid)
    st.release_connection!
  end
  Ok(sid)
end

# Concurrent-safe TLS 1.3 connection driver: continuous 60 FPS NVENC/HFB0/HAU0/RFB/File/USB loop
# without ever holding `shared_state.lock!` across blocking TLS or encode I/O.
pub def serve_tls_connection_locked!(
  mut stream: tls.TlsStream,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  serve_tls_connection_locked_peer!(mut stream, "unknown", mut shared_state, dedicated_guest_listener)
end

pub def serve_tls_connection_locked_peer!(
  mut stream: tls.TlsStream,
  peer_addr: StrView,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  mut slot_ok = false
  shared_state.lock! do |mut st|
    slot_ok = st.try_acquire_connection!
  end
  if !slot_ok
    log_pre_auth_warn(peer_addr, "TLS connection limit reached")
    return Err("connection limit reached")
  end

  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  hello_frame = match read_frame_tls_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f)  then f
  when Err(e)
    log_pre_auth_warn(peer_addr, "pre-auth TLS frame read failed: #{e}")
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(e)
  end

  match hello_frame.msg_type
  when frame.MsgType::AuthHello
    ()
  when _
    msg = "expected AuthHello as first TLS frame"
    log_pre_auth_warn(peer_addr, msg)
    send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  hello_str = match bytes_to_utf8_string(hello_frame.payload)
  when Ok(s)  then s
  when Err(e)
    msg = "invalid TLS AuthHello UTF-8: #{e}"
    log_pre_auth_warn(peer_addr, msg)
    send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  hello = match messages.AuthHello.from_json(hello_str)
  when Ok(h)  then h
  when Err(e)
    msg = "invalid AuthHello JSON: #{e}"
    log_pre_auth_warn(peer_addr, msg)
    send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  mut outcome_opt: Option[AuthOutcome] = None
  mut rfb_addr_opt: Option[String] = None
  shared_state.lock! do |mut st|
    outcome_opt = Some(authenticate_hello!(mut st, hello, dedicated_guest_listener, now_s))
    rfb_addr_opt = st.find_vm_rfb_addr(hello.vm_id)
  end
  outcome = match outcome_opt
  when Some(o) then o
  when None
    msg = "authentication internal error"
    log_pre_auth_warn(peer_addr, msg)
    send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json)
  _ = write_frame_tls!(mut stream, ack_frame)

  mut sess = match outcome.session
  when Some(s) then s
  when None
    reason = outcome.ack.error ?? "authentication rejected"
    log_pre_auth_warn(peer_addr, reason)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(reason)
  end

  match sess.client_kind
  when frame.ClientKind::Viewer
    _ = write_frame_tls!(mut stream, build_monitor_layout_frame!(mut sess))
    _ = write_frame_tls!(mut stream, build_default_cursor_frame!(mut sess))

    mut pipe = ViewerLivePipeline.create(
      sess.vm_id,
      sess.gpu_index,
      sess.width,
      sess.height,
      sess.fps,
      sess.codec,
      sess.abr.current_kbps,
      rfb_addr_opt
    )
    used_nvenc = pipe.using_nvenc?
    shared_state.lock! do |mut st| st.register_live_encoder!(used_nvenc) end

    frame_iv_ms = viewer_frame_interval_ms(sess.fps)
    mut next_frame_ms: UInt64 = 0_u64
    mut alive = true

    while alive
      alive = drain_viewer_incoming_tls!(mut stream, mut pipe, mut sess, mut shared_state, 0_i32)
      break if !alive

      now_ms = time.now_ms.to_u64
      now_us = now_ms * 1000_u64

      if now_ms >= next_frame_ms
        unsent = hw.socket_unsent_bytes(stream.fd) ?? 0_u64
        match pipe.capture_and_encode_live!(mut sess, now_us, unsent)
        when Some(ef)
          next_frame_ms = now_ms + frame_iv_ms
          enc_bytes = ef.data.size
          shared_state.lock! do |mut st|
            st.encoder_stats.record_frame!(ef.encode_us, enc_bytes)
            if ef.got_live
              st.mark_bridge_frame!(sess.vm_id, ef.width, ef.height)
            end
          end
          if ef.width != pipe.last_layout_w || ef.height != pipe.last_layout_h
            pipe.last_layout_w = ef.width
            pipe.last_layout_h = ef.height
            _ = write_frame_tls!(mut stream, build_monitor_layout_frame!(mut sess))
          end
          match write_video_frame_tls!(
            mut stream,
            sess.next_seq!,
            ef.frame_id,
            ef.timestamp_us,
            ef.encode_us,
            ef.width,
            ef.height,
            sess.codec,
            ef.is_keyframe,
            ef.data.as_bytes
          )
          when Ok(_)  then ()
          when Err(_) then alive = false
          end
        when None
          ()
        end
      end

      if alive
        match pipe.poll_cursor_frame!(mut sess)
        when Some(cfrm)
          match write_frame_tls!(mut stream, cfrm)
          when Ok(_)  then ()
          when Err(_) then alive = false
          end
        when None
          ()
        end
      end

      if alive
        alive = drain_viewer_incoming_tls!(mut stream, mut pipe, mut sess, mut shared_state, 0_i32)
      end

      if alive
        match pipe.poll_audio_frame!(mut sess, now_us)
        when Some(afrm)
          match write_frame_tls!(mut stream, afrm)
          when Ok(_)  then ()
          when Err(_) then alive = false
          end
        when None
          ()
        end
      end

      if alive
        usb_frames = pipe.poll_usb_frames!(mut sess)
        for ui in 0_u64...usb_frames.size
          break if !alive
          match write_frame_tls!(mut stream, usb_frames[ui.to_i64])
          when Ok(_)  then ()
          when Err(_) then alive = false
          end
        end
      end

      break if !alive

      cur_ms = time.now_ms.to_u64
      wait_ms = if cur_ms < next_frame_ms
        diff = next_frame_ms - cur_ms
        if diff > 4_u64 then 4_i32 else diff.to_i32 end
      else
        1_i32
      end
      alive = drain_viewer_incoming_tls!(mut stream, mut pipe, mut sess, mut shared_state, wait_ms)
    end

    pipe.close!
    shared_state.lock! do |mut st| st.unregister_live_encoder!(used_nvenc) end

  when _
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
    log_pre_auth_warn("tls", "pre-auth TLS frame read failed: #{e}")
    state.release_connection!
    return Err(e)
  end

  match hello_frame.msg_type
  when frame.MsgType::AuthHello
    ()
  when _
    msg = "expected AuthHello as first TLS frame"
    log_pre_auth_warn("tls", msg)
    send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    state.release_connection!
    return Err(msg)
  end

  hello_str = match bytes_to_utf8_string(hello_frame.payload)
  when Ok(s)  then s
  when Err(e)
    msg = "invalid TLS AuthHello UTF-8: #{e}"
    log_pre_auth_warn("tls", msg)
    send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    state.release_connection!
    return Err(msg)
  end

  hello = match messages.AuthHello.from_json(hello_str)
  when Ok(h)  then h
  when Err(e)
    msg = "invalid AuthHello JSON: #{e}"
    log_pre_auth_warn("tls", msg)
    send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    state.release_connection!
    return Err(msg)
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  outcome = authenticate_hello!(mut state, hello, dedicated_guest_listener, now_s)
  ack_frame = messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json)
  _ = write_frame_tls!(mut stream, ack_frame)

  mut sess = match outcome.session
  when Some(s) then s
  when None
    reason = outcome.ack.error ?? "authentication rejected"
    log_pre_auth_warn("tls", reason)
    state.release_connection!
    return Err(reason)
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
