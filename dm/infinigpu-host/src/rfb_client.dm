# InfiniGPU Host — QEMU RFB 3.8 TCP Fallback Capture & Input Forwarder
# Owns:    `RfbTcpClient` and verified `rfb_rect_in_bounds?` framebuffer rect bounds check.
# Flow:    stream_server (non-Hyperion VMs) -> rfb_client -> QEMU VNC TCP socket
# Failure: Validates target via `rfb_validator.validate_rfb_addr`; returns `Err(reason)` on EOF/malformed rects.
# Debug:   INFINIGPU_DEBUG=video|input; used only when Hyperion HFB0 is not attached.

module InfiniGpuHostRfbClient

import std.core.endian as endian
import std.net as net
import rfb_validator as rfbv

const RFB_MSG_FRAMEBUFFER_UPDATE: UInt8 = 0_u8
const RFB_MSG_SET_PIXEL_FORMAT: UInt8 = 0_u8
const RFB_MSG_SET_ENCODINGS: UInt8 = 2_u8
const RFB_MSG_FB_UPDATE_REQ: UInt8 = 3_u8
const RFB_MSG_KEY_EVENT: UInt8 = 4_u8
const RFB_MSG_POINTER_EVENT: UInt8 = 5_u8
const RFB_ENC_RAW: Int32 = 0_i32

pub verified total def rfb_rect_in_bounds?(
  rx: UInt16,
  ry: UInt16,
  rw: UInt16,
  rh: UInt16,
  fb_w: UInt16,
  fb_h: UInt16
) -> res: Bool
  requires fb_w <= 7680_u16 && fb_h <= 4320_u16
  ensures  res ==> (rx.to_u64 + rw.to_u64 <= fb_w.to_u64 && ry.to_u64 + rh.to_u64 <= fb_h.to_u64)

  rx.to_u64 + rw.to_u64 <= fb_w.to_u64 && ry.to_u64 + rh.to_u64 <= fb_h.to_u64
end

def put_be_u16!(mut dst: Array[UInt8], off: UInt64, v: UInt16)
  b = endian.write_be_u16(v)
  o = off.to_i64
  dst[o] = b[0]
  dst[o + 1] = b[1]
end

def put_be_u32!(mut dst: Array[UInt8], off: UInt64, v: UInt32)
  b = endian.write_be_u32(v)
  o = off.to_i64
  dst[o] = b[0]; dst[o + 1] = b[1]; dst[o + 2] = b[2]; dst[o + 3] = b[3]
end

def rfb_read_exact!(mut stream: net.TcpStream, n: UInt64) -> Result[Array[UInt8], String]
  mut out = Array[UInt8].with_capacity(n)
  mut chunk = Array[UInt8].new
  while out.size < n
    rem = (n - out.size).to_i64
    want = if rem > 65_536 then 65_536 else rem end
    chunk.clear!
    got = match stream.read!(mut chunk, want)
    when Ok(k)  then k
    when Err(e) then return Err("RFB read failed: #{e.message}")
    end
    return Err("RFB EOF") if got <= 0
    for i in 0...got
      out.push!(chunk[i])
    end
  end
  Ok(out)
end

def rfb_handshake_and_init!(mut stream: net.TcpStream) -> Result[(UInt16, UInt16), String]
  _srv_ver = try rfb_read_exact!(mut stream, 12_u64)
  match stream.write_all!("RFB 003.008\n".as_bytes)
  when Ok(_)  then ()
  when Err(e) then return Err("RFB version write failed: #{e.message}")
  end

  nsec = try rfb_read_exact!(mut stream, 1_u64)
  cnt = nsec[0].to_u64
  return Err("RFB server offered 0 security types") if cnt == 0_u64
  _types = try rfb_read_exact!(mut stream, cnt)
  match stream.write_all!([1_u8].as_bytes)
  when Ok(_)  then ()
  when Err(e) then return Err("RFB sec select failed: #{e.message}")
  end
  sec_res = try rfb_read_exact!(mut stream, 4_u64)
  return Err("RFB security handshake rejected") if endian.read_be_u32(sec_res.as_bytes, 0_u64) != 0_u32

  match stream.write_all!([1_u8].as_bytes)
  when Ok(_)  then ()
  when Err(e) then return Err("RFB ClientInit failed: #{e.message}")
  end
  sinit = try rfb_read_exact!(mut stream, 24_u64)
  fb_w = endian.read_be_u16(sinit.as_bytes, 0_u64)
  fb_h = endian.read_be_u16(sinit.as_bytes, 2_u64)
  name_len = endian.read_be_u32(sinit.as_bytes, 20_u64).to_u64
  if name_len > 0_u64 && name_len <= 4096_u64
    _ = try rfb_read_exact!(mut stream, name_len)
  end
  return Err("invalid RFB dimensions") if fb_w == 0_u16 || fb_h == 0_u16 || fb_w > 7680_u16 || fb_h > 4320_u16

  # Request 32bpp little-endian BGRA + Raw encoding
  spf = [
    RFB_MSG_SET_PIXEL_FORMAT, 0_u8, 0_u8, 0_u8,
    32_u8, 24_u8, 0_u8, 1_u8,
    0_u8, 255_u8, 0_u8, 255_u8, 0_u8, 255_u8,
    16_u8, 8_u8, 0_u8, 0_u8, 0_u8, 0_u8
  ]
  match stream.write_all!(spf.as_bytes)
  when Ok(_)  then ()
  when Err(e) then return Err("RFB SetPixelFormat failed: #{e.message}")
  end
  senc = [RFB_MSG_SET_ENCODINGS, 0_u8, 0_u8, 1_u8, 0_u8, 0_u8, 0_u8, 0_u8]
  match stream.write_all!(senc.as_bytes)
  when Ok(_)  then ()
  when Err(e) then return Err("RFB SetEncodings failed: #{e.message}")
  end
  Ok((fb_w, fb_h))
end

pub struct RfbTcpClient
  stream: net.TcpStream
  width: UInt16
  height: UInt16
  fb_bgra: Array[UInt8]
  button_mask: UInt8
end

impl RfbTcpClient
  pub def connect(rfb_addr: StrView) -> Result[RfbTcpClient, String]
    valid = try rfbv.validate_rfb_addr(rfb_addr)
    if valid.starts_with?("dbus:") || valid.starts_with?("hyperion:")
      return Err("RfbTcpClient requires TCP host:port, not dbus:/hyperion:")
    end
    c_pos = match valid.rfind_char(':')
    when Some(idx) then idx
    when None      then return Err("invalid RFB addr")
    end
    host = valid.slice_bytes(0, c_pos)
    port_s = valid.slice_bytes(c_pos + 1, valid.byte_len)
    mut port: Int64 = 0
    for pi in 0...port_s.byte_len
      port = port * 10 + (port_s[pi] - 48_u8).to_i64
    end
    mut stream = match net.TcpStream.connect(host, port)
    when Ok(s)  then s
    when Err(e) then return Err("RFB connect failed: #{e.message}")
    end
    _ = stream.set_timeouts!(2000, 2000)
    (fb_w, fb_h) = try rfb_handshake_and_init!(mut stream)
    fb_bytes = fb_w.to_u64 * fb_h.to_u64 * 4_u64
    mut fb = Array[UInt8].with_capacity(fb_bytes)
    fb.resize!(fb_bytes)
    Ok(RfbTcpClient.new(stream: take stream, width: fb_w, height: fb_h, fb_bgra: fb, button_mask: 0_u8))
  end

  pub def capture_frame!(incremental: Bool) -> Result[Bool, String]
    mut req = Array[UInt8].with_capacity(10_u64)
    req.resize!(10_u64)
    req[0] = RFB_MSG_FB_UPDATE_REQ
    req[1] = if incremental then 1_u8 else 0_u8 end
    put_be_u16!(mut req, 2_u64, 0_u16)
    put_be_u16!(mut req, 4_u64, 0_u16)
    put_be_u16!(mut req, 6_u64, @width)
    put_be_u16!(mut req, 8_u64, @height)
    match @stream.write_all!(req.as_bytes)
    when Ok(_)  then ()
    when Err(e) then return Err("RFB update req write failed: #{e.message}")
    end

    hdr = try rfb_read_exact!(mut @stream, 4_u64)
    return Ok(false) if hdr[0] != RFB_MSG_FRAMEBUFFER_UPDATE
    num_rects = endian.read_be_u16(hdr.as_bytes, 2_u64)
    for _r in 0...num_rects.to_i64
      rhdr = try rfb_read_exact!(mut @stream, 12_u64)
      rx = endian.read_be_u16(rhdr.as_bytes, 0_u64)
      ry = endian.read_be_u16(rhdr.as_bytes, 2_u64)
      rw = endian.read_be_u16(rhdr.as_bytes, 4_u64)
      rh = endian.read_be_u16(rhdr.as_bytes, 6_u64)
      enc = endian.read_be_i32(rhdr.as_bytes, 8_u64)
      return Err("unsupported RFB encoding #{enc}") if enc != RFB_ENC_RAW
      return Err("RFB rect out of bounds") if !rfb_rect_in_bounds?(rx, ry, rw, rh, @width, @height)
      raw_bytes = rw.to_u64 * rh.to_u64 * 4_u64
      pixels = try rfb_read_exact!(mut @stream, raw_bytes)
      fb_stride = @width.to_u64 * 4_u64
      rect_stride = rw.to_u64 * 4_u64
      for row_i in 0...rh.to_i64
        dst_off = (ry.to_u64 + row_i.to_u64) * fb_stride + rx.to_u64 * 4_u64
        src_off = row_i.to_u64 * rect_stride
        for col_i in 0...rect_stride.to_i64
          @fb_bgra[dst_off.to_i64 + col_i] = pixels[src_off.to_i64 + col_i]
        end
      end
    end
    Ok(num_rects > 0_u16)
  end

  pub def send_pointer_event!(x: UInt16, y: UInt16, button_mask: UInt8) -> Bool
    @button_mask = button_mask
    mut msg = Array[UInt8].with_capacity(6_u64)
    msg.resize!(6_u64)
    msg[0] = RFB_MSG_POINTER_EVENT
    msg[1] = button_mask
    put_be_u16!(mut msg, 2_u64, x)
    put_be_u16!(mut msg, 4_u64, y)
    @stream.write_all!(msg.as_bytes).ok?
  end

  pub def send_key_event!(keysym: UInt32, pressed: Bool) -> Bool
    mut msg = Array[UInt8].with_capacity(8_u64)
    msg.resize!(8_u64)
    msg[0] = RFB_MSG_KEY_EVENT
    msg[1] = if pressed then 1_u8 else 0_u8 end
    put_be_u32!(mut msg, 4_u64, keysym)
    @stream.write_all!(msg.as_bytes).ok?
  end

  pub def close!
    @stream.close!
  end
end
