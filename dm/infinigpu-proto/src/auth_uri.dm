# InfiniGPU Wire Protocol — HMAC-SHA256 Tickets, URI Validation, Redaction & ConnectionFile
#
# Exact parity with Rust `infinigpu-proto/src/lib.rs`:
#   - HMAC-SHA256 ticket signing (`sign_ticket`, `sign_ticket_with_scope`) via `std.crypto`
#   - Constant-time ticket verification (`verify_ticket_claims_at`, `verify_ticket_claims`, `verify_ticket`)
#     supporting all 3 formats (backend 2-part base64url JSON, legacy 3-part hex, scoped 4-part hex)
#   - Host, VM ID, ticket, loopback, and Unicode control/bidi character validation
#   - `parse_connection_uri` (`infinibay://connect?...`, `connect/?...`, legacy `infinigpu://...`)
#   - `redact_uri` and `.infinibay` `ConnectionFile` validation & JSON codec

module InfiniGpuAuthUri

import std.crypto as crypto
import std.crypto.encoding as enc
import std.data.json as json
import std.net as net
import std.os.time as time
import std.text.unicode as unicode
import frame as frame

pub const MAX_URI_LEN: Int64 = 2048
pub const MAX_DISPLAY_NAME_CHARS: Int64 = 64
pub const DEFAULT_CONNECTION_PORT: UInt16 = 9443_u16
pub const CONNECTION_FILE_VERSION: UInt32 = 1_u32
pub const CONNECTION_FILE_TYPE_CONNECT: StrView = "infinigpu-connect"

# ============================================================================
# Formally Verified Ticket Expiry & Port Bounds Kernels
# ============================================================================

# Backend InfiniGpuSessionManager encodes `exp` in epoch milliseconds (> 10^10);
# native tickets encode `exp` in epoch seconds.
pub verified total def normalize_exp_secs(raw_exp: UInt64) -> res: UInt64
  ensures (raw_exp > 10_000_000_000_u64 ==> res == raw_exp / 1000_u64)
  ensures (raw_exp <= 10_000_000_000_u64 ==> res == raw_exp)

  if raw_exp > 10_000_000_000_u64
    raw_exp / 1000_u64
  else
    raw_exp
  end
end

pub verified total def ticket_expired?(exp_s: UInt64, now_s: UInt64) -> res: Bool
  ensures res == (exp_s < now_s)

  exp_s < now_s
end

pub verified total def valid_tcp_port?(port: UInt16) -> res: Bool
  ensures res == (port >= 1_u16)

  port >= 1_u16
end

pub verified total def uri_len_allowed?(len: Int64) -> res: Bool
  ensures res == (len >= 0 && len <= 2048)

  len >= 0 && len <= 2048
end

pub verified total def is_disallowed_cp?(cp: Int64) -> res: Bool
  ensures res == ((cp >= 0 && cp <= 0x1F) || (cp >= 0x7F && cp <= 0x9F) || (cp >= 0x202A && cp <= 0x202E) || (cp >= 0x2066 && cp <= 0x2069) || cp == 0x200E || cp == 0x200F)

  (cp >= 0 && cp <= 0x1F) ||
    (cp >= 0x7F && cp <= 0x9F) ||
    (cp >= 0x202A && cp <= 0x202E) ||
    (cp >= 0x2066 && cp <= 0x2069) ||
    cp == 0x200E ||
    cp == 0x200F
end

# Formally verified constant-time 32-byte MAC equality check (`invariant` + `decreases` + `forall`)
pub verified total def fixed32_mac_eq_verified?(a: FixedArray[UInt8, 32], b: FixedArray[UInt8, 32]) -> res: Bool
  ensures res ==> (forall k in 0...32: a[k] == b[k])

  mut diff: UInt8 = 0_u8
  mut i: Int64 = 0
  while i < 32
    invariant i >= 0 && i <= 32
    invariant (diff == 0_u8) == (forall k in 0...i: a[k] == b[k])
    decreases 32 - i

    if a[i] != b[i]
      diff = 1_u8
    end
    i += 1
  end
  diff == 0_u8
end

# ============================================================================
# Internal ASCII / Parsing Helpers
# ============================================================================

def ascii_lower_byte(b: UInt8) -> UInt8
  if b >= 65_u8 && b <= 90_u8 then b + 32_u8 else b end
end

def ascii_lower(s: StrView) -> String
  mut out = String.with_capacity(s.byte_len)
  for i in 0...s.byte_len
    out.push_byte!(ascii_lower_byte(s[i]))
  end
  out
end

def ascii_eq_ci?(a: StrView, b: StrView) -> Bool
  return false if a.byte_len != b.byte_len
  for i in 0...a.byte_len
    return false if ascii_lower_byte(a[i]) != ascii_lower_byte(b[i])
  end
  true
end

def ascii_starts_with_ci?(s: StrView, prefix: StrView) -> Bool
  return false if s.byte_len < prefix.byte_len
  for i in 0...prefix.byte_len
    return false if ascii_lower_byte(s[i]) != ascii_lower_byte(prefix[i])
  end
  true
end

def ascii_alnum?(b: UInt8) -> Bool
  (b >= 48_u8 && b <= 57_u8) || (b >= 65_u8 && b <= 90_u8) || (b >= 97_u8 && b <= 122_u8)
end

def ascii_whitespace?(b: UInt8) -> Bool
  b == 32_u8 || b == 9_u8 || b == 10_u8 || b == 12_u8 || b == 13_u8
end

def parse_u64_strict(s: StrView) -> Option[UInt64]
  n = s.byte_len
  return None if n == 0 || n > 20
  mut acc: UInt64 = 0_u64
  for i in 0...n
    b = s[i]
    return None if b < 48_u8 || b > 57_u8
    d = (b - 48_u8).to_u64
    if acc > (UInt64::MAX - d) / 10_u64
      return None
    end
    acc = acc * 10_u64 + d
  end
  Some(acc)
end

def parse_u16_strict(s: StrView) -> Option[UInt16]
  v = try parse_u64_strict(s)
  return None if v > 65_535_u64
  Some(v.to_u16)
end

def trim_ascii(s: StrView) -> StrView
  n = s.byte_len
  mut lo = 0
  while lo < n && ascii_whitespace?(s[lo])
    lo += 1
  end
  mut hi = n
  while hi > lo && ascii_whitespace?(s[hi - 1])
    hi -= 1
  end
  s.slice_bytes(lo, hi)
end

def count_byte(s: StrView, ch: UInt8) -> Int64
  mut cnt = 0
  for i in 0...s.byte_len
    cnt += 1 if s[i] == ch
  end
  cnt
end

def rfind_byte(s: StrView, ch: UInt8) -> Option[Int64]
  i = s.byte_len - 1
  while i >= 0
    return Some(i) if s[i] == ch
    i -= 1
  end
  None
end

def find_byte_sv(s: StrView, ch: UInt8) -> Option[Int64]
  for i in 0...s.byte_len
    return Some(i) if s[i] == ch
  end
  None
end

# ============================================================================
# HMAC-SHA256 Signed Tickets (Exact Parity with Rust infinigpu-proto)
# ============================================================================

pub def parse_ticket_scope(s: StrView) -> Option[frame.TicketScope]
  low = ascii_lower(trim_ascii(s))
  if low == "viewer"
    Some(frame.TicketScope::ScopeViewer)
  elsif low == "guest"
    Some(frame.TicketScope::ScopeGuest)
  elsif low == "guest_icd"
    Some(frame.TicketScope::ScopeGuestIcd)
  elsif low == "guest_agent"
    Some(frame.TicketScope::ScopeGuestAgent)
  else
    None
  end
end

pub def sign_ticket(secret: StrView, vm_id: StrView, expires_unix_s: UInt64) -> String
  body = "#{vm_id}.#{expires_unix_s}"
  sig = crypto.hmac_sha256_hex(secret.as_bytes, body.as_bytes)
  "#{body}.#{sig}"
end

pub def sign_ticket_with_scope(secret: StrView, vm_id: StrView, expires_unix_s: UInt64, scope: frame.TicketScope) -> String
  scope_s = frame.ticket_scope_str(scope)
  body = "#{vm_id}.#{expires_unix_s}.#{scope_s}"
  sig = crypto.hmac_sha256_hex(secret.as_bytes, body.as_bytes)
  "#{body}.#{sig}"
end

pub struct VerifiedTicket
  vm_id: String
  exp_s: UInt64
  jti: Option[String]
  scope: frame.TicketScope
end

def array_to_fixed32(arr: Array[UInt8]) -> Option[FixedArray[UInt8, 32]]
  return None if arr.size != 32_u64
  out: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  for i in 0...32
    out[i] = arr[i]
  end
  Some(out)
end

def verify_backend_session_ticket_at(secret: StrView, payload_b64: StrView, sig_b64: StrView, now_s: UInt64) -> Option[VerifiedTicket]
  return None if payload_b64.byte_len == 0 || sig_b64.byte_len == 0
  sig_bytes = match enc.base64url_decode_strict(sig_b64)
  when Ok(v) then v
  when Err(_) then return None
  end
  expected_fixed = try array_to_fixed32(sig_bytes)
  computed = crypto.hmac_sha256(secret.as_bytes, payload_b64.as_bytes)
  return None if !crypto.ct_eq_fixed32?(computed, expected_fixed)

  payload_bytes = match enc.base64url_decode_strict(payload_b64)
  when Ok(v) then v
  when Err(_) then return None
  end
  mut payload_str = String.with_capacity(payload_bytes.size.to_i64)
  for i in 0...payload_bytes.size.to_i64
    payload_str.push_byte!(payload_bytes[i])
  end
  return None if !unicode.valid?(payload_str)
  return None if !json.valid?(payload_str)

  mid = try json.get_str(payload_str, "mid")
  return None if mid.byte_len == 0
  raw_exp_i64 = try json.get_i64(payload_str, "exp")
  return None if raw_exp_i64 < 0
  exp_s = normalize_exp_secs(raw_exp_i64.to_u64)
  return None if ticket_expired?(exp_s, now_s)

  scope_opt = json.get_str(payload_str, "scope")
  kind_opt = json.get_str(payload_str, "kind")

  has_scope = match scope_opt
  when Some(sv) then trim_ascii(sv).byte_len > 0
  when None     then false
  end
  has_kind = match kind_opt
  when Some(kv) then trim_ascii(kv).byte_len > 0
  when None     then false
  end

  scope = if has_scope && has_kind
    s1 = match scope_opt
    when Some(sv) then try parse_ticket_scope(sv)
    when None     then return None
    end
    s2 = match kind_opt
    when Some(kv) then try parse_ticket_scope(kv)
    when None     then return None
    end
    return None if frame.ticket_scope_to_u8(s1) != frame.ticket_scope_to_u8(s2)
    s1
  elsif has_scope
    match scope_opt
    when Some(sv) then try parse_ticket_scope(sv)
    when None     then return None
    end
  elsif has_kind
    match kind_opt
    when Some(kv) then try parse_ticket_scope(kv)
    when None     then return None
    end
  else
    frame.TicketScope::ScopeViewer
  end

  jti = match json.get_str(payload_str, "jti")
  when Some(jv)
    if jv.byte_len == 0 then None else Some(jv) end
  when None
    None
  end

  Some(VerifiedTicket.new(vm_id: mid, exp_s: exp_s, jti: jti, scope: scope))
end

pub def verify_ticket_claims_at(secret: StrView, ticket: StrView, now_s: UInt64) -> Option[VerifiedTicket]
  dots = count_byte(ticket, 46_u8) # '.'
  if dots == 1
    dot_pos = try find_byte_sv(ticket, 46_u8)
    payload_b64 = ticket.slice_bytes(0, dot_pos)
    sig_b64 = ticket.slice_bytes(dot_pos + 1, ticket.byte_len)
    return verify_backend_session_ticket_at(secret, payload_b64, sig_b64, now_s)
  end

  last_dot = try rfind_byte(ticket, 46_u8)
  body = ticket.slice_bytes(0, last_dot)
  sig_hex = ticket.slice_bytes(last_dot + 1, ticket.byte_len)
  sig_bytes = match enc.hex_decode(sig_hex)
  when Ok(v) then v
  when Err(_) then return None
  end
  expected_fixed = try array_to_fixed32(sig_bytes)
  computed = crypto.hmac_sha256(secret.as_bytes, body.as_bytes)
  return None if !crypto.ct_eq_fixed32?(computed, expected_fixed)

  sep = try rfind_byte(body, 46_u8)
  prefix = body.slice_bytes(0, sep)
  last_seg = body.slice_bytes(sep + 1, body.byte_len)

  match parse_u64_strict(last_seg)
  when Some(exp)
    return None if prefix.byte_len == 0 || ticket_expired?(exp, now_s)
    Some(VerifiedTicket.new(
      vm_id: prefix.to_string,
      exp_s: exp,
      jti: None,
      scope: frame.TicketScope::ScopeViewer
    ))
  when None
    scope = try parse_ticket_scope(last_seg)
    sep2 = try rfind_byte(prefix, 46_u8)
    vm_id = prefix.slice_bytes(0, sep2)
    exp_str = prefix.slice_bytes(sep2 + 1, prefix.byte_len)
    exp = try parse_u64_strict(exp_str)
    return None if vm_id.byte_len == 0 || ticket_expired?(exp, now_s)
    Some(VerifiedTicket.new(
      vm_id: vm_id.to_string,
      exp_s: exp,
      jti: None,
      scope: scope
    ))
  end
end

pub def verify_ticket_claims(secret: StrView, ticket: StrView) -> Option[VerifiedTicket]
  now_s = time.now_secs
  now_u = if now_s < 0 then 0_u64 else now_s.to_u64 end
  verify_ticket_claims_at(secret, ticket, now_u)
end

pub def verify_ticket(secret: StrView, ticket: StrView) -> Option[(String, UInt64)]
  claims = try verify_ticket_claims(secret, ticket)
  Some((claims.vm_id, claims.exp_s))
end

# ============================================================================
# Host, VM ID, Ticket, Control-Char & Display Name Validation
# ============================================================================

pub def has_disallowed_control_chars?(s: StrView) -> Bool
  n = s.byte_len
  mut pos = 0
  while pos < n
    match unicode.decode_at(s, pos)
    when Some((cp, step))
      return true if is_disallowed_cp?(cp)
      pos += if step > 0 then step else 1 end
    when None
      return true
    end
  end
  false
end

pub def has_ascii_whitespace?(s: StrView) -> Bool
  for i in 0...s.byte_len
    return true if ascii_whitespace?(s[i])
  end
  false
end

pub def is_valid_host?(host: StrView) -> Bool
  n = host.byte_len
  return false if n == 0 || n > 255
  bracketed = host[0] == 91_u8 && host[n - 1] == 93_u8 # '[' ... ']'
  inner = if bracketed then host.slice_bytes(1, n - 1) else host end
  return false if inner.byte_len == 0
  match net.parse_ip(inner)
  when Ok(_) then return true
  when Err(_) then ()
  end
  return false if host[0] == 91_u8 || host[n - 1] == 93_u8
  # Valid DNS hostname: dot-separated labels of [a-zA-Z0-9-], len 1..=63, no leading/trailing '-'
  mut start = 0
  while start <= n
    mut end_idx = start
    while end_idx < n && host[end_idx] != 46_u8
      end_idx += 1
    end
    llen = end_idx - start
    return false if llen == 0 || llen > 63
    return false if host[start] == 45_u8 || host[end_idx - 1] == 45_u8
    for k in start...end_idx
      b = host[k]
      return false if !ascii_alnum?(b) && b != 45_u8
    end
    break if end_idx == n
    start = end_idx + 1
  end
  true
end

pub def is_valid_vm_id?(vm_id: StrView) -> Bool
  n = vm_id.byte_len
  return false if n == 0 || n > 128
  return false if vm_id[0] == 46_u8
  return false if vm_id.find("..").some?
  for i in 0...n
    b = vm_id[i]
    return false if !ascii_alnum?(b) && b != 46_u8 && b != 95_u8 && b != 45_u8
  end
  true
end

pub def is_valid_ticket?(ticket: StrView) -> Bool
  for i in 0...ticket.byte_len
    b = ticket[i]
    return false if !ascii_alnum?(b) && b != 46_u8 && b != 95_u8 && b != 45_u8
  end
  true
end

pub def is_loopback_host?(host: StrView) -> Bool
  t = trim_ascii(host)
  n = t.byte_len
  return false if n == 0
  inner = if n >= 2 && t[0] == 91_u8 && t[n - 1] == 93_u8
    t.slice_bytes(1, n - 1)
  else
    t
  end
  return true if ascii_eq_ci?(inner, "localhost")
  match net.parse_ip(inner)
  when Ok(ip) then net.ip_is_loopback?(ip)
  when Err(_) then false
  end
end

pub def percent_decode(input: StrView) -> Result[String, String]
  n = input.byte_len
  mut out = String.with_capacity(n)
  mut i = 0
  while i < n
    b = input[i]
    if b == 37_u8 # '%'
      if i + 2 >= n
        return Err("truncated percent-encoding")
      end
      hi = enc.ascii_to_hex_nibble(input[i + 1].to_i64)
      lo = enc.ascii_to_hex_nibble(input[i + 2].to_i64)
      if hi < 0 || lo < 0
        return Err("invalid percent-encoding")
      end
      out.push_byte!(((hi << 4) | lo).to_u8)
      i += 3
    elsif b == 43_u8 # '+'
      out.push_byte!(32_u8)
      i += 1
    else
      out.push_byte!(b)
      i += 1
    end
  end
  if !unicode.valid?(out)
    return Err("invalid UTF-8 in URI")
  end
  Ok(out)
end

pub def sanitize_display_name(raw: StrView) -> String
  n = raw.byte_len
  mut out = String.with_capacity(if n < 64 then n else 64 end)
  mut pos = 0
  mut chars = 0
  while pos < n && chars < MAX_DISPLAY_NAME_CHARS
    match unicode.decode_at(raw, pos)
    when Some((cp, step))
      adv = if step > 0 then step else 1 end
      if !is_disallowed_cp?(cp)
        mut k = 0
        while k < adv && pos + k < n
          out.push_byte!(raw[pos + k])
          k += 1
        end
        chars += 1
      end
      pos += adv
    when None
      pos += 1
    end
  end
  trim_ascii(out).to_string
end

# ============================================================================
# Connection URI Parsing (`infinibay://connect?...` & `infinigpu://...`) & Redaction
# ============================================================================

pub struct InfiniGpuUri
  ticket: String
  host: String
  port: UInt16
  path: String
end

pub def parse_infinigpu_uri(raw: StrView) -> Result[InfiniGpuUri, String]
  if !raw.starts_with?("infinigpu://")
    return Err("must start with infinigpu://")
  end
  rest = raw.slice_bytes(12, raw.byte_len)
  slash_opt = find_byte_sv(rest, 47_u8) # '/'
  auth_host = match slash_opt
  when Some(idx) then rest.slice_bytes(0, idx)
  when None      then rest
  end
  path = match slash_opt
  when Some(idx) then rest.slice_bytes(idx, rest.byte_len).to_string
  when None      then ""
  end

  at_opt = rfind_byte(auth_host, 64_u8) # '@'
  ticket = match at_opt
  when Some(idx) then auth_host.slice_bytes(0, idx).to_string
  when None      then ""
  end
  host_port = match at_opt
  when Some(idx) then auth_host.slice_bytes(idx + 1, auth_host.byte_len)
  when None      then auth_host
  end

  mut host = ""
  mut port: UInt16 = DEFAULT_CONNECTION_PORT
  if host_port.byte_len > 0 && host_port[0] == 91_u8 # '['
    end_b = match find_byte_sv(host_port, 93_u8) # ']'
    when Some(idx) then idx
    when None      then return Err("unclosed IPv6 bracket")
    end
    host = host_port.slice_bytes(0, end_b + 1).to_string
    rest_port = host_port.slice_bytes(end_b + 1, host_port.byte_len)
    if rest_port.byte_len == 0
      port = DEFAULT_CONNECTION_PORT
    elsif rest_port[0] == 58_u8 # ':'
      p_str = rest_port.slice_bytes(1, rest_port.byte_len)
      port = match parse_u16_strict(p_str)
      when Some(p) then p
      when None    then return Err("invalid port")
      end
    else
      return Err("invalid IPv6 host:port")
    end
  else
    match rfind_byte(host_port, 58_u8) # ':'
    when Some(idx)
      p_str = host_port.slice_bytes(idx + 1, host_port.byte_len)
      port = match parse_u16_strict(p_str)
      when Some(p) then p
      when None    then return Err("invalid port")
      end
      host = host_port.slice_bytes(0, idx).to_string
    when None
      host = host_port.to_string
      port = DEFAULT_CONNECTION_PORT
    end
  end
  if host.byte_len == 0
    return Err("empty host")
  end
  Ok(InfiniGpuUri.new(ticket: ticket, host: host, port: port, path: path))
end

pub struct ConnectionUri
  host: String
  port: UInt16
  vm_id: Option[String]
  ticket: String
  name: Option[String]
  tls: Option[Bool]
  api_url: Option[String]
  auth_token: Option[String]
  is_legacy: Bool
end

impl ConnectionUri
  pub def debug_redacted -> String
    t_str = if @ticket.byte_len == 0 then "" else "[REDACTED]" end
    tok_str = match @auth_token
    when Some(_) then "Some([REDACTED])"
    when None    then "None"
    end
    vm_s = match @vm_id
    when Some(v) then v.clone
    when None    then "None"
    end
    "ConnectionUri(host=#{@host}, port=#{@port}, vm_id=#{vm_s}, ticket=#{t_str}, auth_token=#{tok_str}, is_legacy=#{@is_legacy})"
  end
end

pub def parse_connection_uri(raw: StrView) -> Result[ConnectionUri, String]
  if !uri_len_allowed?(raw.byte_len)
    return Err("URI exceeds maximum length of 2048 bytes")
  end
  if has_disallowed_control_chars?(raw) || has_ascii_whitespace?(raw)
    return Err("URI contains control characters or whitespace")
  end

  if ascii_starts_with_ci?(raw, "infinibay://")
    rest = raw.slice_bytes(12, raw.byte_len)
    query = if ascii_starts_with_ci?(rest, "connect?")
      rest.slice_bytes(8, rest.byte_len)
    elsif ascii_starts_with_ci?(rest, "connect/?")
      rest.slice_bytes(9, rest.byte_len)
    else
      return Err("expected infinibay://connect?...")
    end

    mut host_opt: Option[String] = None
    mut port: UInt16 = DEFAULT_CONNECTION_PORT
    mut vm_opt: Option[String] = None
    mut ticket = ""
    mut name_opt: Option[String] = None
    mut tls_opt: Option[Bool] = None
    mut api_opt: Option[String] = None
    mut tok_opt: Option[String] = None

    qlen = query.byte_len
    mut pos = 0
    while pos <= qlen
      mut end_p = pos
      while end_p < qlen && query[end_p] != 38_u8 # '&'
        end_p += 1
      end
      pair = query.slice_bytes(pos, end_p)
      if pair.byte_len > 0
        eq_idx = match find_byte_sv(pair, 61_u8) # '='
        when Some(idx) then idx
        when None      then return Err("malformed query parameter")
        end
        k = pair.slice_bytes(0, eq_idx)
        v = pair.slice_bytes(eq_idx + 1, pair.byte_len)
        if k.byte_len > 0 && k[0] == 45_u8 # '-'
          return Err("disallowed flag-like parameter")
        end
        if k == "host"
          dec = try percent_decode(v)
          return Err("invalid host") if !is_valid_host?(dec)
          host_opt = Some(dec)
        elsif k == "port"
          p = match parse_u16_strict(v)
          when Some(val) then val
          when None      then return Err("invalid port")
          end
          return Err("port must be 1..=65535") if !valid_tcp_port?(p)
          port = p
        elsif k == "vm"
          dec = try percent_decode(v)
          return Err("invalid vm id") if !is_valid_vm_id?(dec)
          vm_opt = Some(dec)
        elsif k == "ticket"
          dec = try percent_decode(v)
          return Err("invalid ticket") if !is_valid_ticket?(dec)
          ticket = dec
        elsif k == "name"
          dec = try percent_decode(v)
          clean = sanitize_display_name(dec)
          if clean.byte_len > 0
            name_opt = Some(clean)
          end
        elsif k == "tls"
          low = ascii_lower(v)
          if low == "0" || low == "false"
            tls_opt = Some(false)
          elsif low == "1" || low == "true"
            tls_opt = Some(true)
          else
            return Err("invalid tls parameter (expected 0|1|true|false)")
          end
        elsif k == "api"
          dec = try percent_decode(v)
          if dec.byte_len > 512 || has_disallowed_control_chars?(dec) || has_ascii_whitespace?(dec) ||
             (!dec.starts_with?("https://") && !dec.starts_with?("http://"))
            return Err("invalid api parameter")
          end
          api_opt = Some(dec)
        elsif k == "token"
          dec = try percent_decode(v)
          if dec.byte_len == 0 || dec.byte_len > 1024 || has_disallowed_control_chars?(dec) || has_ascii_whitespace?(dec)
            return Err("invalid token parameter")
          end
          tok_opt = Some(dec)
        else
          return Err("unsupported URI parameter")
        end
      end
      break if end_p == qlen
      pos = end_p + 1
    end

    host = match host_opt
    when Some(h) then h
    when None    then return Err("missing host parameter")
    end
    vm_id = match vm_opt
    when Some(vid) then vid
    when None      then return Err("missing vm parameter")
    end
    return Ok(ConnectionUri.new(
      host: host,
      port: port,
      vm_id: Some(vm_id),
      ticket: ticket,
      name: name_opt,
      tls: tls_opt,
      api_url: api_opt,
      auth_token: tok_opt,
      is_legacy: false
    ))
  end

  if raw.starts_with?("infinigpu://")
    leg = try parse_infinigpu_uri(raw)
    return Err("invalid host") if !is_valid_host?(leg.host)
    return Err("port must be 1..=65535") if !valid_tcp_port?(leg.port)
    if leg.ticket.byte_len > 0 && !is_valid_ticket?(leg.ticket)
      return Err("invalid ticket")
    end
    # Extract last non-empty path segment after trimming '/'
    p = leg.path
    mut lo = 0
    mut hi = p.byte_len
    while lo < hi && p[lo] == 47_u8
      lo += 1
    end
    while hi > lo && p[hi - 1] == 47_u8
      hi -= 1
    end
    trimmed_path = p.slice_bytes(lo, hi)
    mut vm_opt: Option[String] = None
    if trimmed_path.byte_len > 0
      seg = match rfind_byte(trimmed_path, 47_u8)
      when Some(idx) then trimmed_path.slice_bytes(idx + 1, trimmed_path.byte_len)
      when None      then trimmed_path
      end
      if seg.byte_len > 0
        if seg != leg.ticket && !is_valid_vm_id?(seg)
          return Err("invalid vm id")
        end
        vm_opt = Some(seg.to_string)
      end
    end
    return Ok(ConnectionUri.new(
      host: leg.host,
      port: leg.port,
      vm_id: vm_opt,
      ticket: leg.ticket,
      name: None,
      tls: None,
      api_url: None,
      auth_token: None,
      is_legacy: true
    ))
  end

  Err("must start with infinibay:// or infinigpu://")
end

pub def redact_uri(raw: StrView) -> String
  if ascii_starts_with_ci?(raw, "infinibay://")
    rest = raw.slice_bytes(12, raw.byte_len)
    match find_byte_sv(rest, 63_u8) # '?'
    when Some(q_idx)
      prefix = rest.slice_bytes(0, q_idx)
      query = rest.slice_bytes(q_idx + 1, rest.byte_len)
      mut out = String.with_capacity(raw.byte_len + 32)
      out << "infinibay://"
      out << prefix
      out.push_byte!(63_u8)
      qlen = query.byte_len
      mut pos = 0
      mut first = true
      while pos <= qlen
        mut end_p = pos
        while end_p < qlen && query[end_p] != 38_u8
          end_p += 1
        end
        pair = query.slice_bytes(pos, end_p)
        if !first
          out.push_byte!(38_u8)
        end
        first = false
        if pair.starts_with?("ticket=")
          out << "ticket=[REDACTED]"
        elsif pair.starts_with?("token=")
          out << "token=[REDACTED]"
        else
          out << pair
        end
        break if end_p == qlen
        pos = end_p + 1
      end
      return out
    when None
      ()
    end
  end

  if raw.starts_with?("infinigpu://")
    rest = raw.slice_bytes(12, raw.byte_len)
    slash_opt = find_byte_sv(rest, 47_u8)
    auth_host = match slash_opt
    when Some(idx) then rest.slice_bytes(0, idx)
    when None      then rest
    end
    path = match slash_opt
    when Some(idx) then rest.slice_bytes(idx, rest.byte_len)
    when None      then ""
    end
    match rfind_byte(auth_host, 64_u8) # '@'
    when Some(at_idx)
      after_at = auth_host.slice_bytes(at_idx + 1, auth_host.byte_len)
      return "infinigpu://[REDACTED]@#{after_at}#{path}"
    when None
      ()
    end
  end

  raw.to_string
end

# ============================================================================
# Versioned `.infinibay` JSON ConnectionFile
# ============================================================================

pub struct ConnectionFile
  version: UInt32
  file_type: String
  host: String
  port: UInt16
  vm_id: String
  vm_name: Option[String]
  tls: Bool
  ticket: String
  expires_at: Option[String]
  delete_after_open: Bool
  server_url: Option[String]
  auth_token: Option[String]
end

impl ConnectionFile
  pub def validate -> Result[Unit, String]
    if @version != CONNECTION_FILE_VERSION
      return Err("unsupported .infinibay version")
    end
    if @file_type != CONNECTION_FILE_TYPE_CONNECT
      return Err("unsupported .infinibay type")
    end
    has_srv = match @server_url
    when Some(s) then s.byte_len > 0
    when None    then false
    end
    if @ticket.byte_len == 0 && has_srv
      return Ok(Unit)
    end
    return Err("invalid host in .infinibay") if !is_valid_host?(@host)
    return Err("invalid port in .infinibay") if !valid_tcp_port?(@port)
    return Err("invalid vm_id in .infinibay") if !is_valid_vm_id?(@vm_id)
    if @ticket.byte_len > 0 && !is_valid_ticket?(@ticket)
      return Err("invalid ticket in .infinibay")
    end
    Ok(Unit)
  end

  pub def from_json(raw: StrView) -> Result[ConnectionFile, String]
    return Err("invalid JSON") if !json.valid?(raw)
    ver_i = match json.get_i64(raw, "version")
    when Some(v) then v
    when None    then return Err("missing version")
    end
    return Err("invalid version") if ver_i < 0 || ver_i > 4_294_967_295
    ftype = match json.get_str(raw, "type")
    when Some(s) then s
    when None    then return Err("missing type")
    end
    host = json.get_str(raw, "host") ?? ""
    port_i = json.get_i64(raw, "port") ?? 9443
    return Err("invalid port") if port_i < 0 || port_i > 65535
    vm_id = json.get_str(raw, "vm_id") ?? ""
    vm_name = json.get_str(raw, "vm_name")
    tls = json.get_bool(raw, "tls") ?? true
    ticket = json.get_str(raw, "ticket") ?? ""
    expires_at = json.get_str(raw, "expires_at")
    delete_after_open = json.get_bool(raw, "delete_after_open") ?? true
    server_url = json.get_str(raw, "server_url")
    auth_token = json.get_str(raw, "auth_token")
    Ok(ConnectionFile.new(
      version: ver_i.to_u32,
      file_type: ftype,
      host: host,
      port: port_i.to_u16,
      vm_id: vm_id,
      vm_name: vm_name,
      tls: tls,
      ticket: ticket,
      expires_at: expires_at,
      delete_after_open: delete_after_open,
      server_url: server_url,
      auth_token: auth_token
    ))
  end
end
