# InfiniGPU Client Core — Headless Diagnostics TCP & TLS Wire Framing
# Owns:    `DiagReadResult` and zero-move `mut TcpStream`/`mut TlsStream` frame read/write helpers.
# Flow:    headless_diag -> {write,read}_frame_{tcp,tls}! -> IGPU v1 wire peer
# Failure: Classifies `WireError::UnsupportedVersion(v)` into `VersionMismatch(v)`, timeouts into `ReadTimeout`.
# Debug:   Pure std.net / std.net.tls transport (zero raw libc FFI, zero C/ASM, zero Option<Stream> moves).

module InfiniGpuClientHeadlessDiagIo

import std.error as err
import std.net as net
import std.net.tls as tls

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages

const READ_CHUNK_MAX: Int64 = 65_536

pub enum DiagReadResult =
  | FrameOk(messages.Frame)
  | VersionMismatch(UInt8)
  | ReadTimeout
  | ReadError(String)

def io_err_is_timeout?(e: err.IoError) -> Bool
  match e.kind
  when err.IoErrorKind::TimedOut, err.IoErrorKind::WouldBlock then true
  when _                                                      then false
  end
end

def decode_diag_header(hdr_bytes: Array[UInt8]) -> Result[(frame.MsgType, UInt16, UInt32, UInt64), DiagReadResult]
  hdr = match frame.decode_frame_header_limited(hdr_bytes.as_bytes, frame.MAX_PAYLOAD_LEN)
  when Ok(h) then h
  when Err(frame.WireError::UnsupportedVersion(sv)) then return Err(DiagReadResult::VersionMismatch(sv))
  when Err(_) then return Err(DiagReadResult::ReadError("bad_header"))
  end
  mt = match hdr.message_type
  when Ok(t)  then t
  when Err(_) then return Err(DiagReadResult::ReadError("unknown_msg_type"))
  end
  Ok((mt, hdr.flags, hdr.seq, hdr.payload_len.to_u64))
end

pub def connect_diag_tcp(host: StrView, port: UInt16, timeout_ms: Int64) -> Result[net.TcpStream, String]
  match net.TcpStream.connect_timeout(host, port.to_i64, timeout_ms)
  when Ok(s0)
    mut s = take s0
    _ = s.set_nodelay!(true)
    _ = s.set_timeouts!(timeout_ms, timeout_ms)
    Ok(take s)
  when Err(_)
    Err("connect_failed")
  end
end

pub def connect_diag_tls(host: StrView, port: UInt16, skip_verify: Bool, timeout_ms: Int64) -> Result[tls.TlsStream, String]
  mut cfg = if skip_verify then tls.TlsConfig.insecure(host) else tls.TlsConfig.default(host) end
  cfg.with_timeout!(timeout_ms)
  match tls.TlsStream.connect(host, port.to_i64, cfg)
  when Ok(ts0)
    mut ts = take ts0
    _ = ts.set_timeouts!(timeout_ms, timeout_ms)
    Ok(take ts)
  when Err(_)
    Err("connect_failed")
  end
end

pub def write_frame_tcp!(mut s: net.TcpStream, frm: messages.Frame) -> Result[Unit, String]
  wire = match frm.encode_wire
  when Ok(b)  then b
  when Err(_) then return Err("encode_failed")
  end
  if s.write_all!(wire.as_bytes).ok? then Ok(Unit) else Err("write_failed") end
end

pub def write_frame_tls!(mut ts: tls.TlsStream, frm: messages.Frame) -> Result[Unit, String]
  wire = match frm.encode_wire
  when Ok(b)  then b
  when Err(_) then return Err("encode_failed")
  end
  if ts.write_all!(wire.as_bytes).ok? then Ok(Unit) else Err("write_failed") end
end

def read_exact_tcp!(mut s: net.TcpStream, n: UInt64) -> Result[Array[UInt8], DiagReadResult]
  mut out = Array[UInt8].with_capacity(n)
  mut chunk = Array[UInt8].new
  while out.size < n
    rem = (n - out.size).to_i64
    want = if rem > READ_CHUNK_MAX then READ_CHUNK_MAX else rem end
    chunk.clear!
    got = match s.read!(mut chunk, want)
    when Ok(k)  then k
    when Err(e)
      return Err(if io_err_is_timeout?(e) then DiagReadResult::ReadTimeout else DiagReadResult::ReadError("io_reset") end)
    end
    return Err(DiagReadResult::ReadError("eof")) if got <= 0
    for i in 0...got
      out.push!(chunk[i])
    end
  end
  Ok(out)
end

def read_exact_tls!(mut ts: tls.TlsStream, n: UInt64) -> Result[Array[UInt8], DiagReadResult]
  mut out = Array[UInt8].with_capacity(n)
  mut chunk = Array[UInt8].new
  while out.size < n
    rem = (n - out.size).to_i64
    want = if rem > READ_CHUNK_MAX then READ_CHUNK_MAX else rem end
    chunk.clear!
    got = match ts.read!(mut chunk, want)
    when Ok(k)  then k
    when Err(e)
      return Err(if io_err_is_timeout?(e) then DiagReadResult::ReadTimeout else DiagReadResult::ReadError("io_reset") end)
    end
    return Err(DiagReadResult::ReadError("eof")) if got <= 0
    for i in 0...got
      out.push!(chunk[i])
    end
  end
  Ok(out)
end

pub def read_frame_tcp!(mut s: net.TcpStream, timeout_ms: Int64) -> DiagReadResult
  eff = if timeout_ms < 50 then 50 else timeout_ms end
  _ = s.set_timeouts!(eff, eff)
  hdr_bytes = match read_exact_tcp!(mut s, frame.HEADER_LEN)
  when Ok(b)  then b
  when Err(r) then return r
  end
  (mt, flags, seq, plen) = match decode_diag_header(hdr_bytes)
  when Ok(tup) then tup
  when Err(r)  then return r
  end
  pl = if plen == 0_u64
    Array[UInt8].new
  else
    match read_exact_tcp!(mut s, plen)
    when Ok(b)  then b
    when Err(r) then return r
    end
  end
  DiagReadResult::FrameOk(messages.Frame.new(msg_type: mt, flags: flags, seq: seq, payload: pl))
end

pub def read_frame_tls!(mut ts: tls.TlsStream, timeout_ms: Int64) -> DiagReadResult
  eff = if timeout_ms < 50 then 50 else timeout_ms end
  _ = ts.set_timeouts!(eff, eff)
  hdr_bytes = match read_exact_tls!(mut ts, frame.HEADER_LEN)
  when Ok(b)  then b
  when Err(r) then return r
  end
  (mt, flags, seq, plen) = match decode_diag_header(hdr_bytes)
  when Ok(tup) then tup
  when Err(r)  then return r
  end
  pl = if plen == 0_u64
    Array[UInt8].new
  else
    match read_exact_tls!(mut ts, plen)
    when Ok(b)  then b
    when Err(r) then return r
    end
  end
  DiagReadResult::FrameOk(messages.Frame.new(msg_type: mt, flags: flags, seq: seq, payload: pl))
end
