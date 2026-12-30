# InfiniGPU Client Core — `--headless-diag` Unit, Loopback Mock Server & Zero-PII Tests

module HeadlessDiagTest

import std.data.json as json
import std.net as net
import std.net.tls as tls
import std.os.time as time
import std.test as test

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages

import src.headless_diag as hdiag
import src.headless_diag_io as dio
import src.session_controller as sctl

# Test-only self-signed Ed25519 localhost certificate & private key (NEVER used in production)
const TEST_TLS_CERT_PEM: StrView = "-----BEGIN CERTIFICATE-----\nMIIBNzCB6qADAgECAhRG16CQOXjVxEf5JUaBGmECzYEQ6DAFBgMrZXAwFDESMBAG\nA1UEAwwJbG9jYWxob3N0MB4XDTI2MTIyOTE2MjIyM1oXDTM2MTIyNjE2MjIyM1ow\nFDESMBAGA1UEAwwJbG9jYWxob3N0MCowBQYDK2VwAyEA86yEYVAs11qUFoXqeKOC\n4iuhv3ax7QcpX5fbv3EpsYKjTjBMMB0GA1UdDgQWBBT9Mcglv35xISbnRFNBGjNK\nxP5QvTAPBgNVHRMBAf8EBTADAQH/MBoGA1UdEQQTMBGCCWxvY2FsaG9zdIcEfwAA\nATAFBgMrZXADQQBVDogXO6MdWo5/3wB6iQuzscvoSwp/cYwN+qaUH8BgYtsAE626\nwREkogddYVc4FTeQZwOY9y/XIgLJTnPjCuYG\n-----END CERTIFICATE-----\n"
const TEST_TLS_KEY_PEM: StrView = "-----BEGIN PRIVATE KEY-----\nMC4CAQAwBQYDK2VwBCIEIILzsi+AC6XhG/UBHJQ6a9hIvwQfXuTc7h1NeyygbCKY\n-----END PRIVATE KEY-----\n"

def test_verified_contracts_args_and_sanitizers!
  # Verified clamp & TLS policy contracts
  test.eq!(hdiag.diag_clamp_frames(0), 10)
  test.eq!(hdiag.diag_clamp_frames(1), 1)
  test.eq!(hdiag.diag_clamp_frames(500), 120)
  test.eq!(hdiag.diag_clamp_timeout_ms(0), 5_000)
  test.eq!(hdiag.diag_clamp_timeout_ms(100), 500)
  test.eq!(hdiag.diag_clamp_timeout_ms(99_999), 30_000)
  assert(!hdiag.diag_use_tls?(true, false, false))
  assert(hdiag.diag_use_tls?(true, true, false))
  assert(hdiag.diag_use_tls?(false, false, false))
  assert(!hdiag.diag_use_tls?(false, false, true))
  assert(hdiag.diag_use_tls?(false, true, true))

  # Verified exit code classifier
  test.eq!(hdiag.diag_classify_exit_code(true, true, false, 0_u64, 0_u64), 3_u8)
  test.eq!(hdiag.diag_classify_exit_code(false, true, false, 0_u64, 0_u64), 2_u8)
  test.eq!(hdiag.diag_classify_exit_code(false, false, false, 10_u64, 2_u64), 2_u8)
  test.eq!(hdiag.diag_classify_exit_code(false, false, true, 0_u64, 0_u64), 1_u8)
  test.eq!(hdiag.diag_classify_exit_code(false, false, true, 5_u64, 0_u64), 1_u8)
  test.eq!(hdiag.diag_classify_exit_code(false, false, true, 5_u64, 1_u64), 0_u8)

  # CLI arg parsing (both `--k v` and `--k=v`)
  d = hdiag.DiagOptions.defaults
  test.eq!(d.port, 9443_u16)
  test.eq!(d.frames, 10_u32)
  opts = hdiag.parse_diag_args([
    "infinigpu-client-core".to_string, "--headless-diag".to_string,
    "--host".to_string, "127.0.0.1".to_string, "--port=9555".to_string,
    "--vm".to_string, "vm-secret-id".to_string, "--ticket".to_string, "CANARY_SECRET_TICKET_999".to_string,
    "--frames".to_string, "3".to_string, "--timeout-ms=2000".to_string,
    "--tls".to_string, "--probe-input".to_string
  ])
  assert(opts.host == "127.0.0.1")
  test.eq!(opts.port, 9555_u16)
  assert(opts.vm_id == "vm-secret-id")
  assert(opts.ticket == "CANARY_SECRET_TICKET_999")
  test.eq!(opts.frames, 3_u32)
  test.eq!(opts.timeout_ms, 2000)
  assert(opts.tls && opts.probe_input)

  # Zero-PII error sanitizer (NEVER echoes raw input)
  test.eq!(hdiag.sanitize_auth_error_code("Unsupported protocol version 2 for user alice"), "version_mismatch")
  test.eq!(hdiag.sanitize_auth_error_code("ticket expired for CANARY_SECRET"), "expired_ticket")
  test.eq!(hdiag.sanitize_auth_error_code("replayed jti=12345"), "replay_detected")
  test.eq!(hdiag.sanitize_auth_error_code("bad hmac signature on ticket"), "invalid_ticket")
  test.eq!(hdiag.sanitize_auth_error_code("wrong scope on guest listener"), "scope_denied")
  test.eq!(hdiag.sanitize_auth_error_code("vm_id mismatch"), "vm_mismatch")
  test.eq!(hdiag.sanitize_auth_error_code("GPU VRAM capacity exceeded"), "gpu_capacity")
  test.eq!(hdiag.sanitize_auth_error_code("arbitrary secret leak xyz"), "auth_rejected")

  # Annex-B SPS + PPS inspection (H.264 NAL 7+8, HEVC NAL 33+34)
  h264_sps_pps_idr = [
    0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x64_u8, 0x00_u8,
    0_u8, 0_u8, 0_u8, 1_u8, 0x68_u8, 0xEB_u8,
    0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8, 0x88_u8
  ]
  h264_idr_only = [0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8, 0x88_u8]
  hevc_sps_pps = [
    0_u8, 0_u8, 0_u8, 1_u8, 0x42_u8, 0x01_u8,
    0_u8, 0_u8, 0_u8, 1_u8, 0x44_u8, 0x01_u8
  ]
  assert(hdiag.annex_b_has_sps_pps?(h264_sps_pps_idr.as_bytes, frame.VideoCodec::H264))
  assert(!hdiag.annex_b_has_sps_pps?(h264_idr_only.as_bytes, frame.VideoCodec::H264))
  assert(hdiag.annex_b_has_sps_pps?(hevc_sps_pps.as_bytes, frame.VideoCodec::Hevc))
  assert(!hdiag.annex_b_has_sps_pps?(h264_sps_pps_idr.as_bytes, frame.VideoCodec::RawBgra))

  # Zero-PII `--diag-snapshot` JSON helper
  snap = hdiag.build_diag_snapshot_json("0.1.0-dm", true)
  assert(json.valid?(snap))
  assert((json.get_str(snap, "client_type") ?? "".to_string) == "native_dm")
  assert((json.get_str(snap, "decoder_backend") ?? "".to_string) == "openh264")
  assert((json.get_str(snap, "abi_version_hex") ?? "".to_string) == "0x10000")
  test.eq!(json.get_i64(snap, "protocol_version") ?? 0, 1)
  assert((json.get_bool(snap, "pacer_wired") ?? false) && (json.get_bool(snap, "self_test_ok") ?? false))
  assert(!(json.get_bool(snap, "hwdec_active") ?? true))
end

def test_loopback_ok_with_probe_and_zero_pii!
  listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false, "bind failed"); return
  end
  port = match listener.local_port
  when Ok(p)  then p.to_u16
  when Err(_) then assert(false); return
  end

  canary_ticket = "CANARY_SECRET_TICKET_DO_NOT_LEAK_777"
  canary_vm = "vm-canary-private-888"

  mut rep_out = hdiag.DiagOptions.defaults
  rep_out.port = port
  rep_out.vm_id = canary_vm.to_string
  rep_out.ticket = canary_ticket.to_string
  rep_out.frames = 3_u32
  rep_out.timeout_ms = 3_000
  rep_out.probe_input = true

  mut got_rep: Option[hdiag.DiagReport] = None
  task_scope do |scope|
    scope.spawn(take listener) do |srv|
      match srv.accept!
      when Ok((conn0, _peer))
        mut s = take conn0
        _ = s.set_nodelay!(true)
        _ = s.set_timeouts!(2000, 2000)
        # 1. Read AuthHello
        match sctl.client_read_frame_tcp!(mut s)
        when Ok(_hello)
          ack = messages.AuthAck.new(
            ok: true, session_id: "sess-priv-999".to_string, gpu_index: 0_u32,
            gpu_name: "NVIDIA RTX A5000".to_string, render_node: "/dev/dri/renderD128".to_string,
            vram_quota_mb: 8192_u64, vram_min_mb: 2048_u64, vram_max_mb: 8192_u64, vram_current_mb: 2048_u64,
            codec: frame.VideoCodec::H264, width: 1280_u16, height: 720_u16, fps: 60_u16,
            error: None, session_token: Some("SECRET_SESSION_TOKEN_NEVER_LEAK".to_string)
          )
          _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))
          # 2. Read Ping -> reply Pong
          match sctl.client_read_frame_tcp!(mut s)
          when Ok(pf)
            mut ps = String.with_capacity(pf.payload.size.to_i64)
            for bi in 0...pf.payload.size.to_i64
              ps.push_byte!(pf.payload[bi])
            end
            match messages.PingPong.from_json(ps)
            when Ok(pp)
              pong = messages.PingPong.new(client_ts_us: pp.client_ts_us, server_ts_us: (time.monotonic_ns / 1000).to_u64)
              _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::Pong, pf.seq, pong.to_json))
            when Err(_) then ()
            end
          when Err(_) then ()
          end
          # 3. Read synthetic InputEvent probe
          _ = sctl.client_read_frame_tcp!(mut s)
          # 4. Send 1 CursorShape + 1 AudioPacket + 3 VideoFrames (1 IDR with SPS/PPS + 2 P-frames)
          cur = messages.CursorShapePacket.new(width: 1_u16, height: 1_u16, hotspot_x: 0_u16, hotspot_y: 0_u16, visible: true, rgba: [255_u8, 255_u8, 255_u8, 255_u8])
          _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::CursorShape, 10_u32, cur.encode))
          aud = messages.AudioPacket.new(codec: frame.AudioCodec::PcmS16Le, channels: 2_u8, sample_rate: 48_000_u32, timestamp_us: 1000_u64, data: [0_u8, 0_u8, 0_u8, 0_u8])
          _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::AudioPacket, 11_u32, aud.encode))
          idr_data = [
            0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x64_u8, 0x00_u8,
            0_u8, 0_u8, 0_u8, 1_u8, 0x68_u8, 0xEB_u8,
            0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8, 0x88_u8
          ]
          p_data = [0_u8, 0_u8, 0_u8, 1_u8, 0x41_u8, 0x9A_u8]
          v1 = messages.VideoFramePacket.new(frame_id: 1_u64, timestamp_us: 10_000_u64, encode_us: 300_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: true, data: idr_data)
          v2 = messages.VideoFramePacket.new(frame_id: 2_u64, timestamp_us: 26_666_u64, encode_us: 600_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: false, data: p_data)
          v3 = messages.VideoFramePacket.new(frame_id: 3_u64, timestamp_us: 43_333_u64, encode_us: 900_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: false, data: p_data)
          _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::VideoFrame, 12_u32, v1.encode))
          _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::VideoFrame, 13_u32, v2.encode))
          _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::VideoFrame, 14_u32, v3.encode))
        when Err(_) then ()
        end
        s.close!
      when Err(_) then ()
      end
    end
    got_rep = Some(hdiag.run_headless_diag(rep_out, "0.1.0-dm"))
  end

  rep = match got_rep
  when Some(r) then r
  when None    then assert(false); return
  end
  test.eq!(rep.exit_code, 0_u8)
  assert(rep.status == "ok")
  assert(rep.auth_ok && !rep.tls_used && rep.input_probe_sent)
  assert(rep.gpu_name == "NVIDIA RTX A5000")
  assert(rep.codec == "H264" && rep.width == 1280_u16 && rep.height == 720_u16 && rep.negotiated_fps == 60_u16)
  assert(rep.ping_rtt_ms.some?)
  test.eq!(rep.frames_received, 3_u64)
  test.eq!(rep.idr_frames, 1_u64)
  assert(rep.has_sps_pps && rep.first_frame_ms.some?)
  test.eq!(rep.min_encode_us, 300_u32)
  test.eq!(rep.max_encode_us, 900_u32)
  test.eq!(rep.avg_encode_us, 600_u32)
  test.eq!(rep.audio_packets, 1_u64)
  test.eq!(rep.cursor_updates, 1_u64)

  out_json = rep.to_zero_pii_json
  assert(json.valid?(out_json))
  # Strict Zero-PII assertions: ticket, session_token, vm_id, and host NEVER appear in JSON!
  assert(!out_json.contains?(canary_ticket))
  assert(!out_json.contains?(canary_vm))
  assert(!out_json.contains?("SECRET_SESSION_TOKEN"))
  assert(!out_json.contains?("127.0.0.1"))
end

def test_loopback_version_mismatch_auth_rejected_warn_and_connect_fail!
  # 1. Wire header version mismatch -> exit_code = 3, status = "version_mismatch", protocol_version_server = 99
  l1 = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p1 = match l1.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end
  mut o1 = hdiag.DiagOptions.defaults
  o1.port = p1; o1.vm_id = "vm-v".to_string; o1.ticket = "CANARY_VER_SECRET".to_string; o1.timeout_ms = 2000
  mut r1_opt: Option[hdiag.DiagReport] = None
  task_scope do |sc|
    sc.spawn(take l1) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        _ = sctl.client_read_frame_tcp!(mut s)
        # Send 16-byte IGPU frame header with version = 99 (0x63)
        bad_ver_hdr = [
          0x49_u8, 0x47_u8, 0x50_u8, 0x55_u8, 99_u8, 0x02_u8, 0_u8, 0_u8,
          0_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0_u8, 0_u8, 0_u8
        ]
        _ = s.write_all!(bad_ver_hdr.as_bytes)
        s.close!
      when Err(_) then ()
      end
    end
    r1_opt = Some(hdiag.run_headless_diag(o1, "0.1.0-dm"))
  end
  match r1_opt
  when Some(r1)
    test.eq!(r1.exit_code, 3_u8)
    assert(r1.status == "version_mismatch")
    test.eq!(r1.protocol_version_server ?? 0_u8, 99_u8)
    j1 = r1.to_zero_pii_json
    assert(json.valid?(j1) && !j1.contains?("CANARY_VER_SECRET"))
  when None then assert(false)
  end

  # 2. AuthAck(ok=false) echoing secret ticket -> exit_code = 2, sanitized error_code, ZERO leak of ticket!
  l2 = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p2 = match l2.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end
  mut o2 = hdiag.DiagOptions.defaults
  o2.port = p2; o2.vm_id = "vm-r".to_string; o2.ticket = "CANARY_REJECT_SECRET_42".to_string; o2.timeout_ms = 2000
  mut r2_opt: Option[hdiag.DiagReport] = None
  task_scope do |sc|
    sc.spawn(take l2) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        _ = sctl.client_read_frame_tcp!(mut s)
        ack = messages.AuthAck.new(
          ok: false, session_id: "".to_string, gpu_index: 0_u32, gpu_name: "".to_string,
          render_node: "".to_string, vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
          codec: frame.VideoCodec::H264, width: 0_u16, height: 0_u16, fps: 0_u16,
          error: Some("bad ticket CANARY_REJECT_SECRET_42 for alice".to_string), session_token: None
        )
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))
        s.close!
      when Err(_) then ()
      end
    end
    r2_opt = Some(hdiag.run_headless_diag(o2, "0.1.0-dm"))
  end
  match r2_opt
  when Some(r2)
    test.eq!(r2.exit_code, 2_u8)
    assert(r2.status == "fail" && !r2.auth_ok)
    assert((r2.auth_error_code ?? "".to_string) == "invalid_ticket")
    j2 = r2.to_zero_pii_json
    assert(json.valid?(j2) && !j2.contains?("CANARY_REJECT_SECRET_42") && !j2.contains?("alice"))
  when None then assert(false)
  end

  # 3. AuthAck(ok=true) but 0 frames before EOF -> exit_code = 1 ("warn")
  l3 = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p3 = match l3.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end
  mut o3 = hdiag.DiagOptions.defaults
  o3.port = p3; o3.vm_id = "vm-w".to_string; o3.ticket = "tok".to_string; o3.timeout_ms = 600
  mut r3_opt: Option[hdiag.DiagReport] = None
  task_scope do |sc|
    sc.spawn(take l3) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        _ = sctl.client_read_frame_tcp!(mut s)
        ack = messages.AuthAck.new(
          ok: true, session_id: "s3".to_string, gpu_index: 0_u32, gpu_name: "GPU".to_string,
          render_node: "".to_string, vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
          codec: frame.VideoCodec::H264, width: 1280_u16, height: 720_u16, fps: 60_u16, error: None, session_token: None
        )
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))
        s.close!
      when Err(_) then ()
      end
    end
    r3_opt = Some(hdiag.run_headless_diag(o3, "0.1.0-dm"))
  end
  match r3_opt
  when Some(r3)
    test.eq!(r3.exit_code, 1_u8)
    assert(r3.status == "warn" && r3.auth_ok && r3.frames_received == 0_u64)
  when None then assert(false)
  end

  # 4. Connection refused -> exit_code = 2, auth_error_code = "connect_failed"
  mut o4 = hdiag.DiagOptions.defaults
  o4.port = 1_u16; o4.timeout_ms = 500
  r4 = hdiag.run_headless_diag(o4, "0.1.0-dm")
  test.eq!(r4.exit_code, 2_u8)
  assert((r4.auth_error_code ?? "".to_string) == "connect_failed")
  assert(dio.connect_diag_tcp("127.0.0.1", 1_u16, 500).err?)
  assert(dio.connect_diag_tls("127.0.0.1", 1_u16, true, 500).err?)

  # 5. Direct headless_diag_io TCP + TLS connect/write/read coverage
  l5 = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p5 = match l5.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end
  task_scope do |sc|
    sc.spawn(take l5) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        match sctl.client_read_frame_tcp!(mut s)
        when Ok(f) then _ = sctl.client_write_frame_tcp!(mut s, f)
        when Err(_) then ()
        end
        s.close!
      when Err(_) then ()
      end
    end
    match dio.connect_diag_tcp("127.0.0.1", p5, 1000)
    when Ok(ds0)
      mut ds = take ds0
      pf = messages.Frame.from_json_str(frame.MsgType::Ping, 7_u32, messages.PingPong.new(client_ts_us: 100_u64, server_ts_us: 0_u64).to_json)
      assert(dio.write_frame_tcp!(mut ds, pf).ok?)
      match dio.read_frame_tcp!(mut ds, 1000)
      when dio.DiagReadResult::FrameOk(rf) then test.eq!(rf.seq, 7_u32)
      when _                               then assert(false)
      end
      ds.close!
    when Err(_) then assert(false)
    end
  end
  # 6. Live loopback TLS 1.3 handshake + AuthAck + VideoFrame via `--tls`
  tls_cfg = tls.TlsServerConfig.from_pem_memory(TEST_TLS_CERT_PEM, TEST_TLS_KEY_PEM)
  tls_acc = match tls.TlsAcceptor.bind(tls_cfg)
  when Ok(a)  then a
  when Err(_) then assert(false, "tls acceptor failed"); return
  end
  l6 = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p6 = match l6.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end
  mut o_tls = hdiag.DiagOptions.defaults
  o_tls.port = p6; o_tls.vm_id = "vm-tls".to_string; o_tls.ticket = "CANARY_TLS_SECRET".to_string
  o_tls.frames = 1_u32; o_tls.tls = true; o_tls.tls_skip_verify = true; o_tls.probe_input = true; o_tls.timeout_ms = 3000
  mut r_tls_opt: Option[hdiag.DiagReport] = None
  task_scope do |sc|
    sc.spawn(take l6, take tls_acc) do |srv, acc|
      match srv.accept!
      when Ok((c0, _))
        match acc.accept(take c0)
        when Ok(ts0)
          mut ts = take ts0
          _ = dio.read_frame_tls!(mut ts, 2000)
          ack = messages.AuthAck.new(
            ok: true, session_id: "s-tls".to_string, gpu_index: 0_u32, gpu_name: "TLS GPU".to_string,
            render_node: "".to_string, vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
            codec: frame.VideoCodec::H264, width: 1280_u16, height: 720_u16, fps: 60_u16, error: None, session_token: None
          )
          _ = dio.write_frame_tls!(mut ts, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))
          _ = dio.read_frame_tls!(mut ts, 2000)
          _ = dio.read_frame_tls!(mut ts, 2000)
          idr = [0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x64_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0x68_u8, 0xEB_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8, 0x88_u8]
          v1 = messages.VideoFramePacket.new(frame_id: 1_u64, timestamp_us: 1000_u64, encode_us: 250_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: true, data: idr)
          _ = dio.write_frame_tls!(mut ts, messages.Frame.create(frame.MsgType::VideoFrame, 5_u32, v1.encode))
          ts.close!
        when Err(_) then ()
        end
      when Err(_) then ()
      end
    end
    r_tls_opt = Some(hdiag.run_headless_diag(o_tls, "0.1.0-dm"))
  end
  match r_tls_opt
  when Some(rt)
    test.eq!(rt.exit_code, 0_u8)
    assert(rt.tls_used && rt.auth_ok && rt.has_sps_pps && rt.input_probe_sent)
    jt = rt.to_zero_pii_json
    assert(json.valid?(jt) && !jt.contains?("CANARY_TLS_SECRET"))
  when None then assert(false)
  end
end

def main
  puts("=== InfiniGPU Client Core Headless Diagnostics (`--headless-diag`) Test Suite ===")
  test_verified_contracts_args_and_sanitizers!
  test_loopback_ok_with_probe_and_zero_pii!
  test_loopback_version_mismatch_auth_rejected_warn_and_connect_fail!
  puts("PASS: headless_diag_test")
end
