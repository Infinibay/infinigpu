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
import std.os as os
import std.sync.mutex as sync
import hw_ffi as hw
import host_state as hs
import hyperion_bridge as hyp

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
  content_type: String
  body: String
  binary_body: Array[UInt8]
  is_binary: Bool
  extra_headers: String
end

impl ControlHttpResponse
  pub def json_resp(code: Int64, line: StrView, body: StrView) -> ControlHttpResponse
    ControlHttpResponse.new(
      status_code: code,
      status_line: line.to_string,
      content_type: "application/json",
      body: body.to_string,
      binary_body: Array[UInt8].new,
      is_binary: false,
      extra_headers: ""
    )
  end

  pub def png_resp(png: Array[UInt8], frame_seq: UInt64, privacy_applied: StrView) -> ControlHttpResponse
    ControlHttpResponse.new(
      status_code: 200,
      status_line: "200 OK",
      content_type: "image/png",
      body: "",
      binary_body: png,
      is_binary: true,
      extra_headers: "X-Infinibay-Frame-Seq: #{frame_seq}\r\nX-Infinibay-Privacy-Applied: #{privacy_applied}\r\nCache-Control: no-store\r\n"
    )
  end

  pub def encode_wire -> String
    "HTTP/1.1 #{@status_line}\r\nContent-Type: #{@content_type}\r\nContent-Length: #{@body.byte_len}\r\n#{@extra_headers}Connection: close\r\n\r\n#{@body}"
  end

  pub def encode_wire_bytes -> Array[UInt8]
    if !@is_binary
      return self.encode_wire.as_bytes.to_array
    end
    hdr = "HTTP/1.1 #{@status_line}\r\nContent-Type: #{@content_type}\r\nContent-Length: #{@binary_body.size}\r\n#{@extra_headers}Connection: close\r\n\r\n"
    hb = hdr.as_bytes
    mut out = Array[UInt8].with_capacity(hb.size + @binary_body.size)
    for i in 0...hb.size.to_i64
      out.push!(hb.byte_at(i.to_u64))
    end
    for j in 0...@binary_body.size.to_i64
      out.push!(@binary_body[j])
    end
    out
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
      mut req_w: UInt16 = hyp.THUMB_DEFAULT_W
      mut req_h: UInt16 = hyp.THUMB_DEFAULT_H
      mut apply_blur = true
      mut privacy_lbl = "full"
      mut explicit_shm: Option[String] = None
      if req_body.byte_len > 0
        match json.get_i64(req_body, "width")
        when Some(wi) then if wi > 0 && wi <= 4096 then req_w = wi.to_u16 end
        when None     then ()
        end
        match json.get_i64(req_body, "height")
        when Some(hi) then if hi > 0 && hi <= 4096 then req_h = hi.to_u16 end
        when None     then ()
        end
        match json.get_str(req_body, "privacy_mode")
        when Some(pm)
          if pm == "none"
            apply_blur = false
            privacy_lbl = "none"
          elsif pm == "windows"
            apply_blur = true
            privacy_lbl = "full_fallback"
          end
        when None
          ()
        end
        explicit_shm = json.get_str(req_body, "shm_path")
      end

      fb_dir = os.env_or("INFINIBAY_HYPERION_FB_DIR", "/dev/shm/hyperion")
      shm_candidate = match explicit_shm
      when Some(p) then p
      when None    then "#{fb_dir}/#{vm_id}.fb"
      end
      match hyp.MappedHfb0.open_readonly(shm_candidate)
      when Ok(mapped0)
        mut mapped = take mapped0
        match mapped.poll_frame!(true, false)
        when Ok(Some(f))
          match hyp.render_thumbnail_png(f.bgra_or_rgba.as_bytes, f.width, f.height, f.is_rgba, req_w, req_h, apply_blur)
          when Ok(png_bytes)
            return ControlHttpResponse.png_resp(png_bytes, f.frame_seq, privacy_lbl)
          when Err(_)
            ()
          end
        when _
          ()
        end
      when Err(_)
        ()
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
  for i in 0...a.byte_len
    ca = if a[i] >= 65_u8 && a[i] <= 90_u8 then a[i] + 32_u8 else a[i] end
    cb = if b[i] >= 65_u8 && b[i] <= 90_u8 then b[i] + 32_u8 else b[i] end
    return false if ca != cb
  end
  true
end

def parse_nonneg_i64(s: StrView) -> Option[Int64]
  t = s.trim
  return None if t.byte_len == 0 || t.byte_len > 10
  mut acc = 0
  for i in 0...t.byte_len
    b = t[i]
    return None if b < 48_u8 || b > 57_u8
    acc = acc * 10 + (b - 48_u8).to_i64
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
    for i in 0...n
      raw.push_byte!(buf[i])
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
  wire = resp.encode_wire_bytes
  _ = stream.write_all!(wire.as_bytes)
end

# Concurrent-safe HTTP connection handler: never holds `shared_state.lock!` across blocking socket I/O.
pub def serve_http_connection_locked!(mut stream: net.TcpStream, peer: StrView, mut shared_state: sync.Locked[hs.HostState])
  raw = read_raw_http_from_stream!(mut stream)
  return if raw.byte_len == 0
  mut wire = Array[UInt8].new
  shared_state.lock! do |mut st|
    resp = handle_raw_http_request(raw, Some(peer.to_string), mut st)
    wire = resp.encode_wire_bytes
  end
  _ = stream.write_all!(wire.as_bytes)
end
