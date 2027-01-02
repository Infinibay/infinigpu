# InfiniGPU Host — HTTP/1.1 Control Plane Server (`/health`, `/telemetry`, `/vm/:id/*`)
# Owns:    HTTP/1.1 framing validation, route dispatch, thumbnail/attach/vram-policy/detach handlers.
# Flow:    TCP client -> serve_http_connection_locked! -> handle_raw_http_request -> HostState/thumbnail_png
# Failure: Enforces 64 headers / 8 KiB line / 256 KiB body; returns structured JSON 400/403/404/413/431.
# Debug:   INFINIGPU_DEBUG=auth|net; test live endpoints with `curl http://127.0.0.1:9444/health`.

module InfiniGpuHostControlHttp

import std.data.json as json
import std.net as net
import std.os as os
import std.os.time as time
import std.sync.mutex as sync
import rfb_validator as rfbv
import host_state as hs
import hyperion_bridge as hyp
import diag_probe as dprobe
import thumbnail_privacy as priv
import thumbnail_png as thumb
import telemetry_json as telem
import nvenc_hprs as nv_hprs

pub const MAX_HTTP_HEADERS: Int64 = 64
pub const MAX_HEADER_LINE_LEN: Int64 = 8192
pub const MAX_HTTP_BODY_BYTES: Int64 = 262_144 # 256 KiB

# ============================================================================
# Formally Verified HTTP Framing Bounds Kernels
# ============================================================================

pub verified total def http_header_count_ok?(count: Int64) -> res: Bool
  ensures res == (count >= 0 && count <= 64)

  count >= 0 && count <= 64
end

pub verified total def http_body_len_ok?(len: Int64) -> res: Bool
  ensures res == (len >= 0 && len <= 262_144)

  len >= 0 && len <= 262_144
end

pub verified total def http_line_len_ok?(len: Int64) -> res: Bool
  ensures res == (len >= 0 && len <= 8192)

  len >= 0 && len <= 8192
end

# ============================================================================
# HTTP Response Type & Modular Route Handlers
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
      status_code: code, status_line: line.to_string, content_type: "application/json",
      body: body.to_string, binary_body: Array[UInt8].new, is_binary: false, extra_headers: ""
    )
  end

  pub def png_resp(png: Array[UInt8], frame_seq: UInt64, privacy_applied: StrView) -> ControlHttpResponse
    ControlHttpResponse.new(
      status_code: 200, status_line: "200 OK", content_type: "image/png",
      body: "", binary_body: png, is_binary: true,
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

def forbidden_resp -> ControlHttpResponse
  ControlHttpResponse.json_resp(403, "403 Forbidden", r#"{"error":"control plane access denied"}"#)
end

def hprs_vk_format_is_rgba?(vk_fmt: Int32) -> Bool
  vk_fmt == 37_i32 || vk_fmt == 43_i32
end

def handle_vm_thumbnail_req(vm_id: StrView, req_body: StrView, hprs_active: Bool, hprs_opt: Option[telem.HprsLatestPresent]) -> ControlHttpResponse
  if req_body.byte_len > 0 && !json.valid?(req_body)
    return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("invalid JSON body"))
  end
  mut req_w: UInt16 = thumb.THUMB_DEFAULT_W
  mut req_h: UInt16 = thumb.THUMB_DEFAULT_H
  mut mode = priv.PrivacyMode::Windows
  mut windows_opt: Option[priv.WindowGeometry] = None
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
    when Some(pm) then mode = priv.parse_privacy_mode(pm)
    when None     then ()
    end
    match json.get_raw(req_body, "windows")
    when Some(w_raw) then windows_opt = priv.parse_window_geometry_json(w_raw)
    when None        then ()
    end
    explicit_shm = json.get_str(req_body, "shm_path")
  end
  # When Helios HPRS scanout (0xFFFF_0001) is active and caller did not pin an explicit HFB0 shm_path,
  # read back the live HPRS surface first (UEFI GOP HFB0 stops updating once WDDM/Helios owns scanout!).
  if explicit_shm.none?
    match hprs_opt
    when Some(hp)
      if hp.dmabuf_fd >= 0_i32 && hp.width > 0_u32 && hp.height > 0_u32 && hp.width <= 7680_u32 && hp.height <= 4320_u32
        match nv_hprs.readback_hprs_linear_pixels(hp.dmabuf_fd, hp.width, hp.height, hp.stride, hp.offset, hp.allocation_size)
        when Ok(pixels)
          is_rgba = hprs_vk_format_is_rgba?(hp.vk_format)
          match thumb.render_thumbnail_png_with_privacy(pixels.as_bytes, hp.width.to_u16, hp.height.to_u16, is_rgba, req_w, req_h, mode, windows_opt, true)
          when Ok((png_bytes, applied))
            return ControlHttpResponse.png_resp(png_bytes, hp.present_seq, priv.privacy_applied_header(applied))
          when Err(_)
            ()
          end
        when Err(_)
          ()
        end
      end
    when None
      ()
    end
  end
  fb_dir = os.env_or("INFINIBAY_HYPERION_FB_DIR", "/dev/shm/hyperion")
  shm_candidate = explicit_shm ?? "#{fb_dir}/#{vm_id}.fb"
  match hyp.MappedHfb0.open_readonly(shm_candidate)
  when Ok(mapped0)
    mut mapped = take mapped0
    frame_res = mapped.poll_frame!(true, false)
    mapped.close!
    match frame_res
    when Ok(Some(f))
      match thumb.render_thumbnail_png_with_privacy(f.bgra_or_rgba.as_bytes, f.width, f.height, f.is_rgba, req_w, req_h, mode, windows_opt, hprs_active)
      when Ok((png_bytes, applied))
        return ControlHttpResponse.png_resp(png_bytes, f.frame_seq, priv.privacy_applied_header(applied))
      when Err(_)
        ()
      end
    when _
      ()
    end
  when Err(_)
    ()
  end
  ControlHttpResponse.json_resp(404, "404 Not Found", json_error_body("no frame cached for vm #{vm_id}"))
end

def handle_vm_attach_req(vm_id: StrView, req_body: StrView, mut state: hs.HostState) -> ControlHttpResponse
  return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("invalid JSON body")) if !json.valid?(req_body)
  rfb_raw = match json.get_str(req_body, "rfb_addr")
  when Some(v) then v
  when None    then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("missing rfb_addr"))
  end
  rfb_valid = match rfbv.validate_rfb_addr(rfb_raw)
  when Ok(v)    then v
  when Err(msg) then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body(msg))
  end
  w_i = json.get_i64(req_body, "width") ?? 0
  h_i = json.get_i64(req_body, "height") ?? 0
  if w_i < 0 || w_i > 7680 || h_i < 0 || h_i > 4320
    return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("invalid width or height"))
  end
  w = w_i.to_u16
  h = h_i.to_u16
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
  ControlHttpResponse.json_resp(200, "200 OK", jb.finish_object!)
end

def handle_vm_vram_policy_req(vm_id: StrView, req_body: StrView, mut state: hs.HostState) -> ControlHttpResponse
  return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("invalid JSON body")) if !json.valid?(req_body)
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
    ControlHttpResponse.json_resp(200, "200 OK", jb.finish_object!)
  when Err(msg)
    ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body(msg))
  end
end

def handle_diag_gpu_caps_req(state: hs.HostState) -> ControlHttpResponse
  mut usable: UInt64 = 0_u64
  mut alloc: UInt64 = 0_u64
  for i in 0...state.gpus.size.to_i64
    usable += state.gpus[i].ledger.usable_mb
    alloc += state.gpus[i].ledger.allocated_current_mb
  end
  f = state.diag_flags
  body = dprobe.format_diag_gpu_caps_json(
    "0.1.0-dm", state.gpus.size,
    (f & dprobe.DIAG_FLAG_NVENC) != 0_u8, (f & dprobe.DIAG_FLAG_VAAPI) != 0_u8,
    (f & dprobe.DIAG_FLAG_VULKAN) != 0_u8, (f & dprobe.DIAG_FLAG_TLS) != 0_u8,
    (f & dprobe.DIAG_FLAG_HPRS) != 0_u8,
    state.sessions.size, state.bridges.size, usable, alloc
  )
  ControlHttpResponse.json_resp(200, "200 OK", body)
end

def handle_vm_debug_trace_post_req(vm_id: StrView, req_body: StrView, mut state: hs.HostState) -> ControlHttpResponse
  if req_body.byte_len > 0 && !json.valid?(req_body)
    return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("invalid JSON body"))
  end
  enabled = if req_body.byte_len > 0 then json.get_bool(req_body, "enabled") ?? true else true end
  raw_ttl_i = if req_body.byte_len > 0 then json.get_i64(req_body, "ttl_sec") ?? 0 else 0 end
  raw_ttl = if raw_ttl_i > 0 && raw_ttl_i <= 100_000 then raw_ttl_i.to_u32 else 0_u32 end
  mut vm_reg = false
  for bi in 0...state.bridges.size.to_i64
    if state.bridges[bi].vm_id == vm_id then vm_reg = true; break end
  end
  if !vm_reg
    for si in 0...state.sessions.size.to_i64
      if state.sessions[si].vm_id == vm_id then vm_reg = true; break end
    end
  end
  (en, eff_ttl, rem_s, cnt) = state.debug_traces.set_vm_trace!(vm_id, enabled, raw_ttl, time.now_ms.to_u64)
  body = dprobe.format_set_trace_json(vm_reg, en, eff_ttl, rem_s, cnt)
  ControlHttpResponse.json_resp(200, "200 OK", body)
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
    return forbidden_resp if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
    return ControlHttpResponse.json_resp(200, "200 OK", state.telemetry_json)
  end
  if method == "GET" && path == "/diag/gpu-caps"
    return forbidden_resp if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
    return handle_diag_gpu_caps_req(state)
  end
  if method == "POST" && path == "/diag/active-probe"
    return forbidden_resp if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
    f = state.diag_flags
    body = dprobe.run_active_probe_json(
      (f & dprobe.DIAG_FLAG_NVENC) != 0_u8, (f & dprobe.DIAG_FLAG_VAAPI) != 0_u8,
      (f & dprobe.DIAG_FLAG_HPRS) != 0_u8
    )
    return ControlHttpResponse.json_resp(200, "200 OK", body)
  end
  if method == "GET" || method == "POST"
    match dprobe.parse_vm_debug_trace_route(path)
    when Some(vm_id)
      return forbidden_resp if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
      if method == "POST"
        return handle_vm_debug_trace_post_req(vm_id, req_body, mut state)
      else
        return ControlHttpResponse.json_resp(200, "200 OK", state.debug_traces.get_vm_trace_json!(vm_id, time.now_ms.to_u64))
      end
    when None
      ()
    end
    match hs.parse_vm_thumbnail_route(path)
    when Some(vm_id)
      return forbidden_resp if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
      hprs_act = state.hprs_present_lease_active?(vm_id, time.now_ms.to_u64)
      hprs_opt = state.latest_hprs_present(vm_id, 0_u64)
      return handle_vm_thumbnail_req(vm_id, req_body, hprs_act, hprs_opt)
    when None
      ()
    end
  end
  if method == "POST"
    match hs.parse_vm_attach_route(path)
    when Some(vm_id)
      return forbidden_resp if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
      return handle_vm_attach_req(vm_id, req_body, mut state)
    when None
      ()
    end
    match hs.parse_vm_vram_policy_route(path)
    when Some(vm_id)
      return forbidden_resp if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
      return handle_vm_vram_policy_req(vm_id, req_body, mut state)
    when None
      ()
    end
  end
  if method == "DELETE"
    match hs.parse_vm_attach_route(path)
    when Some(vm_id)
      return forbidden_resp if !hs.is_control_plane_authorized?(peer_ip, provided_secret, state.secret)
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
  sep_idx = match raw_req.find("\r\n\r\n")
  when Some(idx) then idx
  when None      then return ControlHttpResponse.json_resp(400, "400 Bad Request", json_error_body("incomplete HTTP headers"))
  end
  head = raw_req.slice_bytes(0, sep_idx)
  body_raw = raw_req.slice_bytes(sep_idx + 4, raw_req.byte_len)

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
          return ControlHttpResponse.json_resp(413, "413 Payload Too Large", r#"{"error":"request body exceeds 256 KiB limit"}"#)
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

  if !http_body_len_ok?(body_raw.byte_len)
    return ControlHttpResponse.json_resp(413, "413 Payload Too Large", r#"{"error":"request body exceeds 256 KiB limit"}"#)
  end
  eff_body = if content_len > 0 && content_len <= body_raw.byte_len then body_raw.slice_bytes(0, content_len) else body_raw end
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
      if ascii_eq_ci?(line.slice_bytes(0, cidx).trim, "content-length")
        return parse_nonneg_i64(line.slice_bytes(cidx + 1, line.byte_len).trim) ?? 0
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
  while total_read < 270_336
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
      want = extract_content_length_ci(raw.slice_bytes(0, sep))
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
