# InfiniGPU Host — SSRF-Safe RFB, D-Bus & Hyperion Socket Address Validator
# Owns:    Allowlist validation for `dbus:`, `hyperion:`, and TCP `host:port` attach targets.
# Flow:    control_http/rfb_client -> rfb_validator.validate_rfb_addr -> safe normalized address
# Failure: Returns `Err(reason)` rejecting path traversal, disallowed dirs, and non-private IPs.
# Debug:   INFINIGPU_DEBUG=auth|all; rejections surface directly as HTTP 400 JSON errors.

module InfiniGpuHostRfbValidator

import std.net as net

# Strict RFC1918 172.16.0.0/12 second-octet guard (prevents SSRF to public 172.0.0.0/8).
pub verified total def is_rfc1918_172_second_octet?(oct2: Int64) -> res: Bool
  ensures res == (oct2 >= 16 && oct2 <= 31)

  oct2 >= 16 && oct2 <= 31
end

def is_safe_filename_seg?(seg: StrView) -> Bool
  n = seg.byte_len
  return false if n == 0 || n > 128
  return false if seg[0] == 46_u8 || seg.find("..").some?
  for i in 0...n
    b = seg[i]
    alnum = (b >= 48_u8 && b <= 57_u8) || (b >= 65_u8 && b <= 90_u8) || (b >= 97_u8 && b <= 122_u8)
    return false if !alnum && b != 46_u8 && b != 95_u8 && b != 45_u8
  end
  true
end

def validate_safe_rel_tail?(tail: StrView) -> Bool
  n = tail.byte_len
  return false if n == 0 || n > 256 || tail[n - 1] == 47_u8
  mut start = 0
  mut segs = 0
  while start <= n
    mut end_i = start
    while end_i < n && tail[end_i] != 47_u8
      end_i += 1
    end
    seg = tail.slice_bytes(start, end_i)
    return false if !is_safe_filename_seg?(seg)
    segs += 1
    return false if segs > 4
    break if end_i == n
    start = end_i + 1
  end
  true
end

def is_rfc1918_ipv4_str?(ip_s: StrView) -> Bool
  return true if ip_s.starts_with?("10.") || ip_s.starts_with?("192.168.")
  return false if !ip_s.starts_with?("172.")
  rest = ip_s.slice_bytes(4, ip_s.byte_len)
  dot2 = match rest.find_char('.')
  when Some(idx) then idx
  when None      then return false
  end
  return false if dot2 == 0 || dot2 > 3
  mut oct2: Int64 = 0
  for i in 0...dot2
    b = rest[i]
    return false if b < 48_u8 || b > 57_u8
    oct2 = oct2 * 10 + (b - 48_u8).to_i64
  end
  is_rfc1918_172_second_octet?(oct2)
end

def validate_dbus_addr(trimmed: StrView) -> Result[String, String]
  sock = trimmed.slice_bytes(5, trimmed.byte_len)
  rest = if sock.starts_with?("/tmp/infinigpu-dbus/")
    sock.slice_bytes(20, sock.byte_len)
  elsif sock.starts_with?("/run/infinigpu-dbus/")
    sock.slice_bytes(20, sock.byte_len)
  else
    return Err("dbus socket path must be under /tmp/infinigpu-dbus/ or /run/infinigpu-dbus/")
  end
  if !is_safe_filename_seg?(rest)
    return Err("dbus socket filename contains disallowed characters")
  end
  Ok(trimmed.to_string)
end

def validate_hyperion_addr(trimmed: StrView) -> Result[String, String]
  sock = trimmed.slice_bytes(9, trimmed.byte_len)
  tail = if sock.starts_with?("/run/hyperion/")
    sock.slice_bytes(14, sock.byte_len)
  elsif sock.starts_with?("/tmp/")
    sock.slice_bytes(5, sock.byte_len)
  elsif sock.starts_with?("/var/lib/infinibay/")
    sock.slice_bytes(19, sock.byte_len)
  else
    return Err("hyperion socket path is outside allowed directories")
  end
  if !validate_safe_rel_tail?(tail)
    return Err("hyperion socket path contains disallowed characters")
  end
  Ok(trimmed.to_string)
end

def validate_tcp_rfb_addr(trimmed: StrView) -> Result[String, String]
  c_idx = match trimmed.rfind_char(':')
  when Some(idx) then idx
  when None      then return Err("invalid rfb_addr; expected host:port")
  end
  host_part = trimmed.slice_bytes(0, c_idx)
  port_part = trimmed.slice_bytes(c_idx + 1, trimmed.byte_len)
  return Err("empty rfb host") if host_part.byte_len == 0
  return Err("invalid rfb port") if port_part.byte_len == 0 || port_part.byte_len > 5
  mut port_val: Int64 = 0
  for pi in 0...port_part.byte_len
    b = port_part[pi]
    return Err("invalid rfb port") if b < 48_u8 || b > 57_u8
    port_val = port_val * 10 + (b - 48_u8).to_i64
  end
  return Err("rfb port must be 1..=65535") if port_val < 1 || port_val > 65535
  inner_host = if host_part.byte_len >= 2 && host_part[0] == 91_u8 && host_part[host_part.byte_len - 1] == 93_u8
    host_part.slice_bytes(1, host_part.byte_len - 1)
  else
    host_part
  end
  if inner_host != "localhost"
    match net.parse_ip(inner_host)
    when Ok(ip)
      if !net.ip_is_loopback?(ip)
        return Err("rfb_addr host must be loopback or private IP") if !is_rfc1918_ipv4_str?(inner_host)
      end
    when Err(_)
      return Err("invalid rfb_addr host")
    end
  end
  Ok(trimmed.to_string)
end

# SSRF & D-Bus/Hyperion socket path validation (exact parity with Rust `validate_rfb_addr`).
pub def validate_rfb_addr(addr: StrView) -> Result[String, String]
  trimmed = addr.trim
  return Err("rfb_addr must not be empty") if trimmed.byte_len == 0
  if trimmed.starts_with?("dbus:")
    validate_dbus_addr(trimmed)
  elsif trimmed.starts_with?("hyperion:")
    validate_hyperion_addr(trimmed)
  else
    validate_tcp_rfb_addr(trimmed)
  end
end
