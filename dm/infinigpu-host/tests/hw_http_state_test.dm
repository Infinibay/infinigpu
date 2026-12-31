# Unit & Live Loopback TCP Tests for `hw_ffi.dm` (31/31), `host_state.dm` (32/32), & `control_http.dm` (8/8)

module HwHttpStateTest

import std.test as test
import std.core.endian as endian
import std.net as net
import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages
import src.vram_budget as vram
import src.hw_ffi as hw
import src.host_state as hs
import src.control_http as chttp
import std.data.json as json
import src.gpu_discovery as gpudisc
import src.rfb_validator as rfbv
import src.telemetry_json as telem
import src.nvenc_hprs as nhprs

def make_test_gpus -> Array[gpudisc.DiscoveredGpu]
  mut g = Array[gpudisc.DiscoveredGpu].new
  g.push!(gpudisc.DiscoveredGpu.new(
    gpu_index: 0_u32,
    name: "NVIDIA RTX A5000",
    vendor_id: vram.PCI_VENDOR_NVIDIA,
    device_type: vram.VK_DEV_TYPE_DISCRETE,
    pci_bus: "0000:41:00.0",
    render_node: "/dev/dri/renderD128",
    vram_total_mb: 24_576_u64
  ))
  g.push!(gpudisc.DiscoveredGpu.new(
    gpu_index: 1_u32,
    name: "AMD Radeon PRO W7900",
    vendor_id: vram.PCI_VENDOR_AMD,
    device_type: vram.VK_DEV_TYPE_DISCRETE,
    pci_bus: "0000:81:00.0",
    render_node: "/dev/dri/renderD129",
    vram_total_mb: 49_152_u64
  ))
  g
end

def test_hw_dynlib_and_sockets!
  match gpudisc.DynLib.open("libc.so.6")
  when Some(l)
    mut lib = take l
    assert(lib.loaded?)
    assert(lib.has_symbol?("strlen"))
    assert(!(lib.has_symbol?("infinigpu_nonexistent_sym_xyz")))
    lib.close!
    assert(!(lib.loaded?))
  when None
    assert(false)
  end

  bad = gpudisc.DynLib.open("lib_definitely_missing_99999.so")
  assert(bad.none?)

  caps = gpudisc.probe_hardware_capabilities
  _ = gpudisc.select_encoder_backend(vram.PCI_VENDOR_NVIDIA, caps)
  _ = gpudisc.select_encoder_backend(vram.PCI_VENDOR_AMD, caps)
  _ = gpudisc.select_encoder_backend(0_u32, caps)

  assert(!(hw.tune_viewer_socket!(-1_i32)))
  assert(hw.socket_unsent_bytes(-1_i32).none?)
end

def test_hw_dmabuf_and_encoder!
  assert(hw.dmabuf_flip_y?(true))
  assert(!(hw.dmabuf_flip_y?(false)))
  assert(hw.staging_buffer_reusable?(1920_u16, 1080_u16, 1920_u16, 1080_u16))
  assert(!(hw.staging_buffer_reusable?(1920_u16, 1080_u16, 1280_u16, 720_u16)))
  test.eq!(hw.dmabuf_src_row(0_u64, 1080_u64, true), 1079_u64)
  test.eq!(hw.dmabuf_src_row(0_u64, 1080_u64, false), 0_u64)
  test.eq!(hw.memory_type_tier(0x0E_u32, true), 3)
  test.eq!(hw.memory_type_tier(0x0A_u32, true), 2)
  test.eq!(hw.memory_type_tier(0x06_u32, true), 1)
  test.eq!(hw.memory_type_tier(0x02_u32, true), 0)
  test.eq!(hw.memory_type_tier(0x0E_u32, false), 0)
  test.eq!(hw.safe_avg_encode_us(1000_u64, 4_u64), 250_u64)
  test.eq!(hw.safe_avg_encode_us(1000_u64, 0_u64), 0_u64)

  mut flags = Array[UInt32].new
  flags.push!(0x06_u32)
  flags.push!(0x0E_u32)
  match hw.select_staging_memory_type(flags, 0x03_u32)
  when Some(sel)
    test.eq!(sel.mem_type_index, 1)
    assert(sel.is_cached)
  when None
    assert(false)
  end

  # Intel non-LLC iGPU: exposes 0x06 (WC) and 0x0A (cached non-coherent), no 0x0E -> must pick 0x0A!
  mut intel_flags = Array[UInt32].new
  intel_flags.push!(0x06_u32)
  intel_flags.push!(0x0A_u32)
  match hw.select_staging_memory_type(intel_flags, 0x03_u32)
  when Some(sel)
    test.eq!(sel.mem_type_index, 1)
    assert(sel.is_cached)
  when None
    assert(false)
  end

  mut cache = hw.DmabufStagingCache.create
  match cache.ensure_staging!(2_u16, 2_u16, true)
  when Ok(reused) then assert(!(reused))
  when Err(_)     then assert(false)
  end
  match cache.ensure_staging!(2_u16, 2_u16, true)
  when Ok(reused) then assert(reused)
  when Err(_)     then assert(false)
  end
  test.eq!(cache.alloc_count, 1_u64)
  src: Array[UInt8] = [
    10_u8, 20_u8, 30_u8, 255_u8, 11_u8, 21_u8, 31_u8, 255_u8,
    40_u8, 50_u8, 60_u8, 255_u8, 41_u8, 51_u8, 61_u8, 255_u8
  ]
  match cache.readback_bgra!(src.as_bytes, 2_u16, 2_u16, true, true)
  when Ok(nbytes) then test.eq!(nbytes, 16_u64)
  when Err(_)     then assert(false)
  end
  test.eq!(cache.buf[0], 60_u8)
  test.eq!(cache.buf[1], 50_u8)
  test.eq!(cache.buf[2], 40_u8)
  test.eq!(cache.buf[3], 255_u8)

  mut es = hw.EncoderStatsSnapshot.empty
  es.record_frame!(300_u32, 4096_u64)
  test.eq!(es.frames_encoded, 1_u64)
  test.eq!(es.avg_encode_us, 300_u64)
  assert(json.valid?(es.to_json))

  bgra = hw.generate_test_frame_bgra(64_u16, 64_u16, 1_u64)
  test.eq!(bgra.size, 16_384_u64)
  h264_idr = hw.encode_frame_payload(frame.VideoCodec::H264, 64_u16, 64_u16, true, bgra.as_bytes)
  assert(h264_idr.size >= 15_u64)
  test.eq!(h264_idr[4], 0x67_u8)
  hevc_idr = hw.encode_frame_payload(frame.VideoCodec::Hevc, 64_u16, 64_u16, true, bgra.as_bytes)
  test.eq!(hevc_idr[4], 0x26_u8)
  av1_idr = hw.encode_frame_payload(frame.VideoCodec::Av1, 64_u16, 64_u16, true, bgra.as_bytes)
  test.eq!(av1_idr[0], 0x0A_u8)
  raw_out = hw.encode_frame_payload(frame.VideoCodec::RawBgra, 64_u16, 64_u16, true, bgra.as_bytes)
  test.eq!(raw_out.size, 16_384_u64)
end

def test_hw_shm_rfb_and_discovery!
  assert(hw.valid_hfb0_magic?(hw.HFB0_MAGIC))
  assert(!(hw.valid_hfb0_magic?(0_u32)))
  assert(hw.valid_hau0_magic?(hw.HAU0_MAGIC))
  assert(!(hw.valid_hau0_magic?(0_u32)))

  mut hfb = Array[UInt8].with_capacity(0x70_u64)
  mut z = 0
  while z < 0x70
    hfb.push!(0_u8)
    z += 1
  end
  m_b = endian.write_le_u32(hw.HFB0_MAGIC)
  v_b = endian.write_le_u32(1_u32)
  w_b = endian.write_le_u32(1920_u32)
  h_b = endian.write_le_u32(1080_u32)
  s_b = endian.write_le_u32(7680_u32)
  bc_b = endian.write_le_u32(2_u32)
  mut k = 0
  while k < 4
    hfb[k] = m_b[k]
    hfb[4 + k] = v_b[k]
    hfb[8 + k] = w_b[k]
    hfb[12 + k] = h_b[k]
    hfb[16 + k] = s_b[k]
    hfb[24 + k] = bc_b[k]
    k += 1
  end
  match hw.parse_hfb0_header(hfb.as_bytes)
  when Ok(parsed)
    test.eq!(parsed.width, 1920_u32)
    test.eq!(parsed.height, 1080_u32)
  when Err(_)
    assert(false)
  end
  assert(hw.parse_hfb0_header([0_u8, 1_u8].as_bytes).err?)

  mut hau = Array[UInt8].with_capacity(0xE8_u64)
  z = 0
  while z < 0xE8
    hau.push!(0_u8)
    z += 1
  end
  am_b = endian.write_le_u32(hw.HAU0_MAGIC)
  sr_b = endian.write_le_u32(48000_u32)
  ch_b = endian.write_le_u32(2_u32)
  rc_b = endian.write_le_u64(65536_u64)
  k = 0
  while k < 4
    hau[k] = am_b[k]
    hau[4 + k] = v_b[k]
    hau[0x10 + k] = sr_b[k]
    hau[0x14 + k] = ch_b[k]
    k += 1
  end
  mut k8 = 0
  while k8 < 8
    hau[0x28 + k8] = rc_b[k8]
    k8 += 1
  end
  match hw.parse_hau0_header(hau.as_bytes)
  when Ok(pa)
    test.eq!(pa.pb_sample_rate, 48000_u32)
    test.eq!(pa.pb_channels, 2_u32)
    test.eq!(pa.pb_ring_size, 65536_u64)
  when Err(_)
    assert(false)
  end
  assert(hw.parse_hau0_header([0_u8].as_bytes).err?)

  assert(!(rfbv.is_rfc1918_172_second_octet?(15)))
  assert(rfbv.is_rfc1918_172_second_octet?(16))
  assert(rfbv.is_rfc1918_172_second_octet?(31))
  assert(!(rfbv.is_rfc1918_172_second_octet?(32)))

  assert(rfbv.validate_rfb_addr("127.0.0.1:5900").ok?)
  assert(rfbv.validate_rfb_addr("10.0.0.12:5901").ok?)
  assert(rfbv.validate_rfb_addr("172.16.0.1:5900").ok?)
  assert(rfbv.validate_rfb_addr("172.31.255.254:5900").ok?)
  assert(rfbv.validate_rfb_addr("172.15.0.1:5900").err?)
  assert(rfbv.validate_rfb_addr("172.32.0.1:5900").err?)
  assert(rfbv.validate_rfb_addr("172.1.2.3:5900").err?)
  assert(rfbv.validate_rfb_addr("172.217.0.1:5900").err?)
  assert(rfbv.validate_rfb_addr("dbus:/run/infinigpu-dbus/vm1.dbus.sock").ok?)
  assert(rfbv.validate_rfb_addr("hyperion:/run/hyperion/vm1.ctl.sock").ok?)
  assert(rfbv.validate_rfb_addr("dbus:/run/infinibay/vm1.dbus.sock").err?)
  assert(rfbv.validate_rfb_addr("8.8.8.8:5900").err?)
  assert(rfbv.validate_rfb_addr("dbus:/tmp/../etc/passwd").err?)
  assert(rfbv.validate_rfb_addr("hyperion:relative.sock").err?)

  gpus = make_test_gpus
  test.eq!(gpudisc.resolve_gpu_index_by_render_node(gpus, Some("/dev/dri/renderD129".to_string), Some(0_u32)), 1_u32)
  test.eq!(gpudisc.resolve_gpu_index_by_render_node(gpus, Some("/dev/dri/renderD999".to_string), Some(1_u32)), 1_u32)
  disc = gpudisc.discover_host_gpus
  assert(disc.size >= 1_u64)
end

def test_host_state_complete!
  assert(hs.connection_slot_available?(0_u64))
  assert(!(hs.connection_slot_available?(hs.MAX_CONCURRENT_CONNECTIONS)))
  assert(!(hs.token_cache_needs_eviction?(10_u64)))
  assert(hs.token_cache_needs_eviction?(hs.MAX_TRACKED_TOKENS))
  assert(hs.vram_policy_valid?(512_u64, 4096_u64))
  assert(!(hs.vram_policy_valid?(8192_u64, 4096_u64)))

  match hs.parse_vm_attach_route("/vm/vm-42/attach?foo=1")
  when Some(v) then test.eq!(v, "vm-42")
  when None    then assert(false)
  end
  assert(hs.parse_vm_attach_route("/vm/../etc/attach").none?)
  match hs.parse_vm_vram_policy_route("/vm/vm-42/vram-policy")
  when Some(v) then test.eq!(v, "vm-42")
  when None    then assert(false)
  end
  match hs.parse_vm_thumbnail_route("/vm/vm-42/thumbnail")
  when Some(v) then test.eq!(v, "vm-42")
  when None    then assert(false)
  end

  assert(hs.is_loopback_peer?("127.0.0.1:54321"))
  assert(hs.is_loopback_peer?("[::1]:54321"))
  assert(!(hs.is_loopback_peer?("10.0.0.5:54321")))
  assert(hs.is_control_plane_authorized?(Some("127.0.0.1".to_string), None, Some("s3cr3t".to_string)))
  assert(!(hs.is_control_plane_authorized?(Some("10.0.0.5".to_string), None, Some("s3cr3t".to_string))))
  assert(hs.is_control_plane_authorized?(Some("10.0.0.5".to_string), Some("s3cr3t".to_string), Some("s3cr3t".to_string)))

  mut st = hs.HostState.create(make_test_gpus, 512_u64, Some("ctrl-sec".to_string), false)
  test.eq!(st.gpu_count, 2_u64)
  test.eq!(st.active_session_count, 0_u64)
  assert(st.try_acquire_connection!)
  st.release_connection!
  sid0 = st.alloc_session_id!
  assert(sid0.starts_with?("sess-"))

  tok = st.issue_session_token_at!("vm-1", 1000_u64)
  test.eq!(tok.byte_len, 64)
  assert(st.consume_session_token_at!(tok, "vm-1", 1010_u64))
  assert(!(st.consume_session_token_at!(tok, "vm-1", 1011_u64)))

  assert(st.check_and_consume_jti_at!("jti-abc", 1500_u64, 1000_u64))
  assert(!(st.check_and_consume_jti_at!("jti-abc", 1500_u64, 1005_u64)))

  assert(st.lookup_vm_vram_policy("vm-1").none?)
  assert(st.update_vm_vram_policy!("vm-1", 1024_u64, 8192_u64).ok?)
  match st.lookup_vm_vram_policy("vm-1")
  when Some((mn, mx))
    test.eq!(mn, 1024_u64)
    test.eq!(mx, 8192_u64)
  when None
    assert(false)
  end
  test.eq!(st.resolve_gpu_for_render_node(Some("/dev/dri/renderD129".to_string), None), 1_u32)
  st.attach_vm_bridge!("vm-1", "127.0.0.1:5900", 1920_u16, 1080_u16, 1_u32)
  assert(json.valid?(st.bridges[0].to_json))

  rec = match st.acquire_session!("vm-1", frame.ClientKind::Viewer, None, Some(1024_u64), Some(4096_u64), frame.VideoCodec::H264, 1920_u16, 1080_u16, 60_u16)
  when Ok(r)  then r
  when Err(_) then assert(false); return
  end
  test.eq!(rec.gpu_index, 1_u32)
  test.eq!(st.gpu_render_node(1_u32), "/dev/dri/renderD129")
  assert(json.valid?(rec.to_json))
  assert(json.valid?(st.gpus[0].to_telemetry_entry.to_json))
  hp = telem.HeliosPresentTelemetry.empty
  hp_json = hp.to_json
  assert(json.valid?(hp_json))
  assert(hp_json.contains?(r#""active_surfaces":0"#))
  assert(hp_json.contains?(r#""zero_copy_surfaces":0"#))
  assert(hp_json.contains?(r#""frames_presented":0"#))
  assert(hp_json.contains?(r#""frames_zero_copy":0"#))
  assert(hp_json.contains?(r#""frames_fallback_staging":0"#))
  assert(hp_json.contains?(r#""frames_zero_viewer_passthrough":0"#))
  assert(hp_json.contains?(r#""demote_desktop_events":0"#))
  assert(hp_json.contains?(r#""cursor_updates":0"#))
  assert(hp_json.contains?(r#""cursor_visible":false"#))
  assert(hp_json.contains?(r#""cursor_width":0"#))
  assert(hp_json.contains?(r#""cursor_height":0"#))
  assert(hp_json.contains?(r#""last_encode_us":0"#))
  assert(hp_json.contains?(r#""in_flight_presents":0"#))
  assert(json.valid?(st.health_json))
  assert(json.valid?(st.telemetry_json))

  assert(st.release_session!(rec.session_id))
  assert(st.detach_vm_bridge!("vm-1"))
end

def test_control_http_and_live_tcp!
  assert(chttp.http_header_count_ok?(10))
  assert(!(chttp.http_header_count_ok?(65)))
  assert(chttp.http_body_len_ok?(4096))
  assert(chttp.http_body_len_ok?(262_144))
  assert(!(chttp.http_body_len_ok?(262_145)))
  assert(chttp.http_line_len_ok?(100))
  assert(!(chttp.http_line_len_ok?(9000)))

  r = chttp.ControlHttpResponse.json_resp(200, "200 OK", r#"{"ok":true}"#)
  assert(r.encode_wire.starts_with?("HTTP/1.1 200 OK\r\n"))

  mut st = hs.HostState.create(make_test_gpus, 512_u64, Some("http-sec".to_string), false)
  rh = chttp.handle_raw_http_request("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", Some("127.0.0.1".to_string), mut st)
  test.eq!(rh.status_code, 200)

  ru = chttp.handle_raw_http_request("GET /telemetry HTTP/1.1\r\nHost: localhost\r\n\r\n", Some("10.0.0.8".to_string), mut st)
  test.eq!(ru.status_code, 403)

  ra = chttp.handle_raw_http_request("GET /telemetry HTTP/1.1\r\nX-InfiniGPU-Secret: http-sec\r\n\r\n", Some("10.0.0.8".to_string), mut st)
  test.eq!(ra.status_code, 200)

  d1 = chttp.dispatch_http_request("POST", "/vm/vm-9/attach", Some("127.0.0.1".to_string), None, r#"{"rfb_addr":"127.0.0.1:5909","width":1920,"height":1080}"#, mut st)
  test.eq!(d1.status_code, 200)
  d2 = chttp.dispatch_http_request("POST", "/vm/vm-9/vram-policy", Some("127.0.0.1".to_string), None, r#"{"vram_min_mb":512,"vram_max_mb":4096}"#, mut st)
  test.eq!(d2.status_code, 200)
  d3 = chttp.dispatch_http_request("GET", "/vm/vm-9/thumbnail", Some("127.0.0.1".to_string), None, "", mut st)
  test.eq!(d3.status_code, 404)
  d4 = chttp.dispatch_http_request("DELETE", "/vm/vm-9/attach", Some("127.0.0.1".to_string), None, "", mut st)
  test.eq!(d4.status_code, 200)

  listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  port = match listener.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  mut response_str = String.new
  task_scope do |scope|
    scope.spawn do
      match listener.accept!
      when Ok((conn, peer))
        mut sc = take conn
        mut server_st = hs.HostState.create(make_test_gpus, 512_u64, Some("http-sec".to_string), false)
        chttp.serve_http_connection!(mut sc, peer, mut server_st)
        sc.close!
      when Err(_)
        ()
      end
    end

    mut client = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    _ = client.write_all_str!("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    response_str = match client.read_all_str!
    when Ok(s)  then s
    when Err(_) then ""
    end
    client.close!
  end

  assert(response_str.starts_with?("HTTP/1.1 200 OK\r\n"))
  assert(response_str.contains?(r#""status":"ok""#))

  # Direct telemetry_json + multi-vendor GPU discovery & vendor_id lookup verification
  mut direct_st = hs.HostState.create(make_test_gpus, 512_u64, Some("http-sec".to_string), false)
  test.eq!(direct_st.gpu_vendor_id(0_u32), vram.PCI_VENDOR_NVIDIA)
  test.eq!(direct_st.gpu_vendor_id(1_u32), vram.PCI_VENDOR_AMD)
  test.eq!(direct_st.gpu_vendor_id(99_u32), 0_u32)
  assert(gpudisc.vk_device_is_hardware?(vram.VK_DEV_TYPE_DISCRETE))
  assert(gpudisc.vk_device_is_hardware?(vram.VK_DEV_TYPE_INTEGRATED))
  assert(!(gpudisc.vk_device_is_hardware?(vram.VK_DEV_TYPE_CPU)))
  test.eq!(gpudisc.format_pci_bus_bdf(0_u32, 0x41_u32, 0_u32, 0_u32), "0000:41:00.0")
  test.eq!(gpudisc.format_pci_bus_bdf(0_u32, 0x0A_u32, 0x1F_u32, 3_u32), "0000:0a:1f.3")
  probed_gpus = gpudisc.discover_host_gpus
  assert(probed_gpus.size >= 1_u64)
  assert(probed_gpus[0].vram_total_mb >= 256_u64)
  h_json = telem.format_health_json(direct_st.gpus, 0_u64, 512_u64)
  assert(h_json.contains?(r#""status":"ok""#))
  t_json = telem.format_telemetry_json(direct_st.gpus, direct_st.sessions, direct_st.bridges, direct_st.encoder_stats, direct_st.helios_present)
  assert(t_json.contains?(r#""helios_present""#))

  # HPRS linear surface readback bounds & invalid-fd validation (prevents stale UEFI HFB0 thumbnails!)
  assert(nhprs.readback_hprs_linear_pixels(-1_i32, 1920_u32, 1080_u32, 7680_u32, 0_u64, 8_294_400_u64).err?)
  assert(nhprs.readback_hprs_linear_pixels(3_i32, 0_u32, 1080_u32, 0_u32, 0_u64, 4096_u64).err?)
  assert(nhprs.readback_hprs_linear_pixels(3_i32, 9000_u32, 1080_u32, 36000_u32, 0_u64, 64_000_000_u64).err?)
  assert(nhprs.readback_hprs_linear_pixels(3_i32, 1920_u32, 1080_u32, 7680_u32, 4096_u64, 8_294_400_u64).err?)
  assert(nhprs.readback_hprs_linear_pixels(3_i32, 1920_u32, 1080_u32, 7680_u32, 16_000_000_u64, 8_294_400_u64).err?)
  # POST /vm/:id/thumbnail without active HPRS or HFB0 returns clean HTTP 404/503 (never crashes!)
  d_thumb = chttp.dispatch_http_request("POST", "/vm/vm-missing/thumbnail", Some("127.0.0.1".to_string), None, r#"{"width":320,"height":180,"privacy_mode":"none"}"#, mut direct_st)
  assert(d_thumb.status_code == 404 || d_thumb.status_code == 503)
end

def main
  puts("=== InfiniGPU Host HW FFI, State & Control HTTP Test Suite ===")
  test_hw_dynlib_and_sockets!
  test_hw_dmabuf_and_encoder!
  test_hw_shm_rfb_and_discovery!
  test_host_state_complete!
  test_control_http_and_live_tcp!
  assert(messages.MonitorLayoutMsg.from_json(r#"{"monitors":[]}"#).ok?)
  puts("PASS: hw_http_state_test")
end
