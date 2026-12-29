# InfiniGPU Host — HTTP/1.1 Control Plane Server (`/health`, `/telemetry`, `/vm/:id/*`)
#
# Exact parity with `infinigpu/crates/infinigpu-host/src/server.rs`:
#   - Enforces `MAX_HTTP_HEADERS = 64`, `MAX_HEADER_LINE_LEN = 8192`, `MAX_HTTP_BODY_BYTES = 64 KiB`
#   - `GET /health` -> public JSON `HealthResponse`
#   - `GET /telemetry` (authorized) -> JSON `TelemetryResponse`
#   - `POST /vm/:id/attach` (authorized) -> validates `rfb_addr`, resolves `render_node` -> `gpu_index`
#   - `DELETE /vm/:id/attach` (authorized) -> detaches VM bridge
#   - `POST /vm/:id/vram-policy` (authorized) -> updates elastic VRAM min/max policy
#   - `GET`/`POST /vm/:id/thumbnail` (authorized) -> thumbnail endpoint

module InfiniGpuHostControlHttp

import std.data.json as json
import std.net as net
import std.sync.mutex as sync
import hw_ffi as hw
import host_state as hs

pub const MAX_HTTP_HEADERS: Int64 = 64
pub const MAX_HEADER_LINE_LEN: Int64 = 8192
pub const MAX_HTTP_BODY_BYTES: Int64 = 65_536 # 64 KiB

# ============================================================================
# Formally Verified HTTP Framing Bounds Kernels
# ============================================================================

pub verified total def http_header_count_ok?(count: Int64) -> res: Bool
  ensures res == (count >= 0 && count <= 64)

  count >= 0 && count <= 64
end

pub verified total def http_body_len_ok?(len: Int64) -> res: Bool
  ensures res == (len >= 0 && len <= 65_536)

  len >= 0 && len <= 65_536
end

pub verified total def http_line_len_ok?(len: Int64) -> res: Bool
  ensures res == (len >= 0 && len <= 8192)

  len >= 0 && len <= 8192
end

# ============================================================================
# HTTP Response Type & Pure Control-Plane Dispatcher
# ============================================================================

pub struct ControlHttpResponse
  status_code: Int64
  status_line: String
  body: String
end

impl ControlHttpResponse
  pub def json_resp(code: Int64, line: StrView, body: StrView) -> ControlHttpResponse
    ControlHttpResponse.new(status_code: code, status_line: line.to_string, body: body.to_string)
  end

  pub def encode_wire -> String
    "HTTP/1.1 #{@status_line}\r\nContent-Type: application/json\r\nContent-Length: #{@body.byte_len}\r\nConnection: close\r\n\r\n#{@body}"
  end
end

def json_error_body(msg: StrView) -> String
  mut jb = json.JsonBuilder.object
  jb.kv_str!("error", msg)
  jb.finish_object!
end

pub def dispatch_http_request(
  method: StrView,
  path: StrView,
  peer_ip: Option[String],
  provided_secret: Option[String],
  req_body: StrView,
  mut state: hs.HostState
) -> ControlHttpResponse
  if method == "GET" && path == "/health"
    return ControlHttpResponse.json_resp(200, "200 OK", state.health_json)
  end

  if method == "GET" && path == "/telemetry"
    if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
      return ControlHttpResponse.json_resp(403, "403 Forbidden", r#"{"error":"control plane access denied"}"#)
    end
    return ControlHttpResponse.json_resp(200, "200 OK", state.telemetry_json)
  end

  if method == "GET" || method == "POST"
    match hs.parse_vm_thumbnail_route(path)
    when Some(vm_id)
      if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
        return ControlHttpResponse.json_resp(403, "403 Forbidden", r#"{"error":"control plane access denied"}"#)
      end
      if req_body.byte_len > 0 && !json.valid?(req_body)
        return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("invalid JSON body"))
      end
      return ControlHttpResponse.json_resp(404, "404 Not Found", json_error_body("no frame cached for vm #{vm_id}"))
    when None
      ()
    end
  end

  if method == "POST"
    match hs.parse_vm_attach_route(path)
    when Some(vm_id)
      if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
        return ControlHttpResponse.json_resp(403, "403 Forbidden", r#"{"error":"control plane access denied"}"#)
      end
      if !json.valid?(req_body)
        return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("invalid JSON body"))
      end
      rfb_raw = match json.get_str(req_body, "rfb_addr")
      when Some(v) then v
      when None    then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("missing rfb_addr"))
      end
      rfb_valid = match hw.validate_rfb_addr(rfb_raw)
      when Ok(v)    then v
      when Err(msg) then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body(msg))
      end
      w = (json.get_i64(req_body, "width") ?? 0).to_u16
      h = (json.get_i64(req_body, "height") ?? 0).to_u16
      rn_opt = json.get_str(req_body, "render_node")
      gidx_opt = match json.get_i64(req_body, "gpu_index")
      when Some(v) then if v >= 0 then Some(v.to_u32) else None end
      when None    then None
      end
      resolved_gpu = state.resolve_gpu_for_render_node(rn_opt, gidx_opt)
      state.attach_vm_bridge!(vm_id, rfb_valid, w, h, resolved_gpu)
      mut jb = json.JsonBuilder.object
      jb.kv_str!("status", "attached")
      jb.kv_str!("vm_id", vm_id)
      jb.kv_str!("rfb_addr", rfb_valid)
      return ControlHttpResponse.json_resp(200, "200 OK", jb.finish_object!)
    when None
      ()
    end

    match hs.parse_vm_vram_policy_route(path)
    when Some(vm_id)
      if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
        return ControlHttpResponse.json_resp(403, "403 Forbidden", r#"{"error":"control plane access denied"}"#)
      end
      if !json.valid?(req_body)
        return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("invalid JSON body"))
      end
      vmin_i = match json.get_i64(req_body, "vram_min_mb")
      when Some(v) then v
      when None    then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("missing vram_min_mb"))
      end
      vmax_i = match json.get_i64(req_body, "vram_max_mb")
      when Some(v) then v
      when None    then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("missing vram_max_mb"))
      end
      if vmin_i < 0 || vmax_i < 0
        return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("VRAM policy must be non-negative"))
      end
      match state.update_vm_vram_policy!(vm_id, vmin_i.to_u64, vmax_i.to_u64)
      when Ok(updated)
        mut jb = json.JsonBuilder.object
        jb.kv_str!("status", "updated")
        jb.kv_str!("vm_id", vm_id)
        jb.kv_i64!("vram_min_mb", vmin_i)
        jb.kv_i64!("vram_max_mb", vmax_i)
        jb.kv_i64!("updated_leases", updated.to_i64)
        return ControlHttpResponse.json_resp(200, "200 OK", jb.finish_object!)
      when Err(msg)
        return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body(msg))
      end
    when None
      ()
    end
  end

  if method == "DELETE"
    match hs.parse_vm_attach_route(path)
    when Some(vm_id)
      if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
        return ControlHttpResponse.json_resp(403, "403 Forbidden", r#"{"error":"control plane access denied"}"#)
      end
      was_attached = state.detach_vm_bridge!(vm_id)
      mut jb = json.JsonBuilder.object
      jb.kv_str!("status", "detached")
      jb.kv_str!("vm_id", vm_id)
      jb.kv_bool!("was_attached", was_attached)
      return ControlHttpResponse.json_resp(200, "200 OK", jb.finish_object!)
    when None
      ()
    end
  end

  ControlHttpResponse.json_resp(404, "404 Not Found", r#"{"error":"not found"}"#)
end

# ============================================================================
# Raw HTTP/1.1 Parser & Live TCP Connection Handler
# ============================================================================

def ascii_eq_ci?(a: StrView, b: StrView) -> Bool
  return false if a.byte_len != b.byte_len
  i = 0
  while i < a.byte_len
    ca = if a[i] >= 65_u8 && a[i] <= 90_u8 then a[i] + 32_u8 else a[i] end
    cb = if b[i] >= 65_u8 && b[i] <= 90_u8 then b[i] + 32_u8 else b[i] end
    return false if ca != cb
    i += 1
  end
  true
end

def parse_nonneg_i64(s: StrView) -> Option[Int64]
  t = s.trim
  return None if t.byte_len == 0 || t.byte_len > 10
  mut acc = 0
  i = 0
  while i < t.byte_len
    b = t[i]
    return None if b < 48_u8 || b > 57_u8
    acc = acc * 10 + (b - 48_u8).to_i64
    i += 1
  end
  Some(acc)
end

pub def handle_raw_http_request(
  raw_req: StrView,
  peer_ip: Option[String],
  mut state: hs.HostState
) -> ControlHttpResponse
  sep_opt = raw_req.find("\r\n\r\n")
  sep_idx = match sep_opt
  when Some(idx) then idx
  when None      then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("incomplete HTTP headers"))
  end
  head = raw_req.slice_bytes(0, sep_idx)
  body_raw = raw_req.slice_bytes(sep_idx + 4, raw_req.byte_len)

  # Split request line & headers
  first_rn = head.find("\r\n") ?? head.byte_len
  req_line = head.slice_bytes(0, first_rn)
  if !http_line_len_ok?(req_line.byte_len)
    return ControlHttpResponse.json_resp(431, "431 Request Header Fields Too Large", json_error_body("request line too long"))
  end
  sp1 = match req_line.find_char(' ')
  when Some(idx) then idx
  when None      then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("malformed request line"))
  end
  method = req_line.slice_bytes(0, sp1)
  after_m = req_line.slice_bytes(sp1 + 1, req_line.byte_len)
  sp2 = after_m.find_char(' ') ?? after_m.byte_len
  path = after_m.slice_bytes(0, sp2)

  mut header_count = 0
  mut content_len = 0
  mut provided_secret: Option[String] = None
  mut pos = if first_rn < head.byte_len then first_rn + 2 else head.byte_len end
  while pos < head.byte_len
    tail = head.slice_bytes(pos, head.byte_len)
    rel_end = tail.find("\r\n") ?? tail.byte_len
    line = tail.slice_bytes(0, rel_end)
    if !http_line_len_ok?(line.byte_len)
      return ControlHttpResponse.json_resp(431, "431 Request Header Fields Too Large", json_error_body("header line too long"))
    end
    header_count += 1
    if !http_header_count_ok?(header_count)
      return ControlHttpResponse.json_resp(431, "431 Request Header Fields Too Large", r#"{"error":"too many headers"}"#)
    end
    match line.find_char(':')
    when Some(cidx)
      k = line.slice_bytes(0, cidx).trim
      v = line.slice_bytes(cidx + 1, line.byte_len).trim
      if ascii_eq_ci?(k, "content-length")
        cl = match parse_nonneg_i64(v)
        when Some(n) then n
        when None    then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("invalid Content-Length header"))
        end
        if !http_body_len_ok?(cl)
          return ControlHttpResponse.json_resp(413, "413 Payload Too Large", r#"{"error":"request body exceeds 64 KiB limit"}"#)
        end
        content_len = cl
      elsif ascii_eq_ci?(k, "x-infinigpu-secret")
        provided_secret = Some(v.to_string)
      end
    when None
      ()
    end
    pos = if rel_end < tail.byte_len then pos + rel_end + 2 else head.byte_len end
  end

  eff_body = if content_len > 0 && content_len <= body_raw.byte_len
    body_raw.slice_bytes(0, content_len)
  else
    body_raw
  end
  dispatch_http_request(method, path, peer_ip, provided_secret, eff_body, mut state)
end

def extract_content_length_ci(head: StrView) -> Int64
  first_rn = head.find("\r\n") ?? head.byte_len
  mut pos = if first_rn < head.byte_len then first_rn + 2 else head.byte_len end
  while pos < head.byte_len
    tail = head.slice_bytes(pos, head.byte_len)
    rel_end = tail.find("\r\n") ?? tail.byte_len
    line = tail.slice_bytes(0, rel_end)
    match line.find_char(':')
    when Some(cidx)
      k = line.slice_bytes(0, cidx).trim
      if ascii_eq_ci?(k, "content-length")
        v = line.slice_bytes(cidx + 1, line.byte_len).trim
        return parse_nonneg_i64(v) ?? 0
      end
    when None
      ()
    end
    pos = if rel_end < tail.byte_len then pos + rel_end + 2 else head.byte_len end
  end
  0
end

def read_raw_http_from_stream!(mut stream: net.TcpStream) -> String
  _ = stream.set_timeouts!(5000, 5000)
  mut raw = String.with_capacity(1024)
  mut buf = Array[UInt8].new
  mut total_read = 0
  while total_read < 73_728 # 8 KiB headers + 64 KiB max body
    n = match stream.read!(mut buf, 4096)
    when Ok(cnt) then cnt
    when Err(_)  then break
    end
    break if n == 0
    mut i = 0
    while i < n
      raw.push_byte!(buf[i])
      i += 1
    end
    total_read += n
    match raw.find("\r\n\r\n")
    when Some(sep)
      head = raw.slice_bytes(0, sep)
      want = extract_content_length_ci(head)
      break if raw.byte_len - (sep + 4) >= want
    when None
      ()
    end
  end
  raw
end

pub def serve_http_connection!(mut stream: net.TcpStream, peer: StrView, mut state: hs.HostState)
  raw = read_raw_http_from_stream!(mut stream)
  return if raw.byte_len == 0
  resp = handle_raw_http_request(raw, Some(peer.to_string), mut state)
  wire = resp.encode_wire
  _ = stream.write_all!(wire.as_bytes)
end

# Concurrent-safe HTTP connection handler: never holds `shared_state.lock!` across blocking socket I/O.
pub def serve_http_connection_locked!(mut stream: net.TcpStream, peer: StrView, mut shared_state: sync.Locked[hs.HostState])
  raw = read_raw_http_from_stream!(mut stream)
  return if raw.byte_len == 0
  mut wire = String.new
  shared_state.lock! do |mut st|
    resp = handle_raw_http_request(raw, Some(peer.to_string), mut st)
    wire = resp.encode_wire
  end
  _ = stream.write_all!(wire.as_bytes)
end
