# InfiniGPU Client Core — `--headless-diag` Unit, Loopback Mock Server & Zero-PII Tests

module HeadlessDiagTest

import std.core.endian as endian
import std.data.json as json
import std.net as net
import std.net.tls as tls
import std.os.time as time
import std.test as test

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages

import src.headless_diag as hdiag
import src.headless_diag_io as dio
import src.headless_diag_usb as diag_usb
import src.headless_diag_audio as diag_audio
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

  # Verified usbredir 0.7 framing contracts & `--usb-probe` / `--usb-slot` CLI parsing
  test.eq!(diag_usb.diag_clamp_usb_slot(0), 0_u8)
  test.eq!(diag_usb.diag_clamp_usb_slot(2), 2_u8)
  test.eq!(diag_usb.diag_clamp_usb_slot(3), 3_u8)
  test.eq!(diag_usb.diag_clamp_usb_slot(-1), 3_u8)
  test.eq!(diag_usb.diag_clamp_usb_slot(99), 3_u8)
  test.eq!(diag_usb.usbredir_header_len(false), 12_u64)
  test.eq!(diag_usb.usbredir_header_len(true), 16_u64)
  test.eq!(diag_usb.usbredir_frame_total_len(12_u64, 68_u64), 80_u64)
  test.eq!(diag_usb.usbredir_frame_total_len(16_u64, 132_u64), 148_u64)
  assert(diag_usb.usbredir_packet_ready?(80_u64, 12_u64, 68_u64), "ready 80")
  assert(!diag_usb.usbredir_packet_ready?(79_u64, 12_u64, 68_u64), "not ready 79")
  assert(!diag_usb.usbredir_packet_ready?(200_000_u64, 16_u64, 100_000_u64), "oversize")
  test.eq!(diag_usb.usbredir_clamp_control_reply_len(18_u16, 64_u16), 18_u16)
  test.eq!(diag_usb.usbredir_clamp_control_reply_len(25_u16, 9_u16), 9_u16)

  test.eq!(d.usb_slot, 3_u8)
  assert(!d.usb_probe, "default usb_probe false")
  uopts = hdiag.parse_diag_args([
    "infinigpu-client-core".to_string, "--headless-diag".to_string,
    "--usb-probe".to_string, "--usb-slot".to_string, "2".to_string
  ])
  assert(uopts.usb_probe, "uopts usb_probe true")
  test.eq!(uopts.usb_slot, 2_u8)
  uopts_oob = hdiag.parse_diag_args([
    "infinigpu-client-core".to_string, "--headless-diag".to_string,
    "--usb-probe".to_string, "--usb-slot=9".to_string
  ])
  assert(uopts_oob.usb_probe, "uopts_oob usb_probe true")
  test.eq!(uopts_oob.usb_slot, 3_u8)

  ec1 = diag_usb.classify_usb_attach_error("USB redir connect /run/infinigpu-dbus/vm-usb3.sock failed: ENOENT")
  test.eq!(ec1, "socket_missing")
  test.eq!(diag_usb.usb_failure_stage_for_attach_error(ec1), "socket_missing")
  ec2 = diag_usb.classify_usb_attach_error("slot 3 busy / already in use")
  test.eq!(ec2, "slot_busy")
  test.eq!(diag_usb.usb_failure_stage_for_attach_error(ec2), "attach_rejected")
  ec3 = diag_usb.classify_usb_attach_error("policy denied")
  test.eq!(ec3, "attach_rejected")
  test.eq!(diag_usb.usb_failure_stage_for_attach_error(ec3), "attach_rejected")

  # Verified audio contracts & `--audio-probe` / `--audio-window-ms` CLI parsing
  test.eq!(diag_audio.diag_clamp_audio_window_ms(0), 900)
  test.eq!(diag_audio.diag_clamp_audio_window_ms(-10), 900)
  test.eq!(diag_audio.diag_clamp_audio_window_ms(50), 200)
  test.eq!(diag_audio.diag_clamp_audio_window_ms(800), 800)
  test.eq!(diag_audio.diag_clamp_audio_window_ms(99_999), 5_000)

  assert(!diag_audio.audio_pcm_frame_aligned?(4_u64, 0_u8), "0 ch")
  assert(!diag_audio.audio_pcm_frame_aligned?(18_u64, 9_u8), "9 ch")
  assert(diag_audio.audio_pcm_frame_aligned?(0_u64, 2_u8), "0 bytes 2 ch")
  assert(diag_audio.audio_pcm_frame_aligned?(4_u64, 2_u8), "4 bytes 2 ch")
  assert(!diag_audio.audio_pcm_frame_aligned?(6_u64, 2_u8), "6 bytes 2 ch")
  assert(!diag_audio.audio_pcm_frame_aligned?(7_u64, 2_u8), "7 bytes 2 ch")
  assert(diag_audio.audio_pcm_frame_aligned?(2_u64, 1_u8), "2 bytes 1 ch")
  assert(diag_audio.audio_pcm_frame_aligned?(16_u64, 8_u8), "16 bytes 8 ch")

  test.eq!(diag_audio.audio_sample_step_abs(0_i16, 0_i16), 0_u32)
  test.eq!(diag_audio.audio_sample_step_abs(-32_768_i16, 32_767_i16), 65_535_u32)
  test.eq!(diag_audio.audio_sample_step_abs(32_767_i16, -32_768_i16), 65_535_u32)
  test.eq!(diag_audio.audio_sample_step_abs(-1_000_i16, 1_500_i16), 2_500_u32)

  test.eq!(diag_audio.audio_packet_duration_us(0_u64, 48_000_u32, 2_u8), 0_u64)
  test.eq!(diag_audio.audio_packet_duration_us(1_920_u64, 48_000_u32, 2_u8), 10_000_u64)
  test.eq!(diag_audio.audio_packet_duration_us(768_u64, 48_000_u32, 2_u8), 4_000_u64)

  test.eq!(diag_audio.audio_classify_health(10_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64, true), 0_u8)
  test.eq!(diag_audio.audio_classify_health(0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64, false), 1_u8)
  test.eq!(diag_audio.audio_classify_health(10_u64, 0_u64, 0_u64, 0_u64, 1_u64, 0_u64, 0_u64, true), 2_u8)
  test.eq!(diag_audio.audio_classify_health(10_u64, 0_u64, 0_u64, 0_u64, 0_u64, 2_u64, 0_u64, true), 2_u8)
  test.eq!(diag_audio.audio_classify_health(10_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64, 1_u64, true), 2_u8)
  test.eq!(diag_audio.audio_classify_health(10_u64, 1_u64, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64, true), 3_u8)
  test.eq!(diag_audio.audio_classify_health(10_u64, 0_u64, 1_u64, 0_u64, 0_u64, 0_u64, 0_u64, true), 3_u8)
  test.eq!(diag_audio.audio_classify_health(10_u64, 0_u64, 0_u64, 1_u64, 0_u64, 0_u64, 0_u64, true), 3_u8)
  test.eq!(diag_audio.audio_classify_health(10_u64, 0_u64, 0_u64, 0_u64, 0_u64, 3_u64, 0_u64, true), 3_u8)

  assert(!d.audio_probe, "default audio_probe false")
  test.eq!(d.audio_window_ms, 900)
  aopts = hdiag.parse_diag_args([
    "infinigpu-client-core".to_string, "--headless-diag".to_string,
    "--audio-probe".to_string, "--audio-window-ms".to_string, "800".to_string
  ])
  assert(aopts.audio_probe, "aopts audio_probe true")
  test.eq!(aopts.audio_window_ms, 800)
  aopts_oob = hdiag.parse_diag_args([
    "infinigpu-client-core".to_string, "--headless-diag".to_string,
    "--audio-probe".to_string, "--audio-window-ms=99999".to_string
  ])
  assert(aopts_oob.audio_probe, "aopts_oob audio_probe true")
  test.eq!(aopts_oob.audio_window_ms, 5_000)

  assert(diag_audio.run_synthetic_audio_self_test, "synthetic 440 Hz + SPMC audio self-test")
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

def build_test_control_req(pkt_id: UInt64, desc_type: UInt8, desc_idx: UInt8, req_len: UInt16) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity(26_u64)
  t = endian.write_le_u32(diag_usb.USBREDIR_CONTROL_PACKET)
  l = endian.write_le_u32(10_u32)
  idb = endian.write_le_u64(pkt_id)
  for i in 0...4
    out.push!(t[i])
  end
  for i in 0...4
    out.push!(l[i])
  end
  for i in 0...8
    out.push!(idb[i])
  end
  out.push!(0x80_u8) # EP0 IN
  out.push!(6_u8)    # GET_DESCRIPTOR
  out.push!(0x80_u8) # Device-to-Host Standard Device
  out.push!(0_u8)    # status
  val = (desc_type.to_u16 << 8_u16) | desc_idx.to_u16
  vb = endian.write_le_u16(val)
  out.push!(vb[0]); out.push!(vb[1])
  out.push!(0_u8); out.push!(0_u8) # index = 0
  lb = endian.write_le_u16(req_len)
  out.push!(lb[0]); out.push!(lb[1])
  out
end

def test_loopback_mock_usb_probe_ok_and_socket_missing!
  # Case A: Full mock USB 2.0 attach -> usbredir_hello -> interface/ep/connect -> GET_DESCRIPTOR (Device + Config) -> disconnect -> detach
  l_ok = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p_ok = match l_ok.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end

  mut opts_ok = hdiag.DiagOptions.defaults
  opts_ok.port = p_ok
  opts_ok.vm_id = "vm-usb-ok".to_string
  opts_ok.ticket = "CANARY_USB_OK_SECRET".to_string
  opts_ok.frames = 1_u32
  opts_ok.timeout_ms = 4_000
  opts_ok.usb_probe = true
  opts_ok.usb_slot = 3_u8

  mut rep_ok_opt: Option[hdiag.DiagReport] = None

  task_scope do |sc|
    sc.spawn(take l_ok) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        _ = s.set_nodelay!(true)
        _ = s.set_timeouts!(2500, 2500)
        # 1. AuthHello -> AuthAck
        _ = sctl.client_read_frame_tcp!(mut s)
        ack = messages.AuthAck.new(
          ok: true, session_id: "s-usb-ok".to_string, gpu_index: 0_u32, gpu_name: "USB Test GPU".to_string,
          render_node: "".to_string, vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
          codec: frame.VideoCodec::H264, width: 1280_u16, height: 720_u16, fps: 60_u16, error: None, session_token: None
        )
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))

        # 2. Read Ping -> Pong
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

        # 3. Read UsbRedirControl(Attach, slot=3) -> reply UsbAck
        match sctl.client_read_frame_tcp!(mut s)
        when Ok(af)
          u_ack = messages.UsbRedirControl.new(
            slot: 3_u8, action: frame.UsbRedirAction::UsbAck,
            vendor_id: Some(diag_usb.MOCK_USB_VENDOR_ID), product_id: Some(diag_usb.MOCK_USB_PRODUCT_ID),
            label: Some(diag_usb.MOCK_USB_DEVICE_NAME.to_string)
          )
          _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, af.seq, u_ack.to_json))
        when Err(_) then ()
        end

        # 4. Read client usb_redir_hello -> reply host usb_redir_hello with 64-bit IDs
        match sctl.client_read_frame_tcp!(mut s)
        when Ok(hf)
          match messages.UsbRedirDataPacket.decode(hf.payload.as_bytes)
          when Ok(ud)
            mut hb = ud.data
            match diag_usb.try_pop_usbredir_packet!(mut hb, false)
            when Some((ht, _hid, _hpl))
              if ht == diag_usb.USBREDIR_HELLO
                host_hello = diag_usb.encode_usbredir_hello("qemu-usbredir-host 0.7", diag_usb.USBREDIR_MOCK_CAPS)
                h_pkt = messages.UsbRedirDataPacket.new(slot: 3_u8, data: host_hello).encode
                _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::UsbRedirData, 20_u32, h_pkt))
              end
            when None then ()
            end
          when Err(_) then ()
          end
        when Err(_) then ()
        end

        # 5. Read interface_info (4), ep_info (5), device_connect (1)
        mut rx_usb = Array[UInt8].new
        for _ in 0...3
          match sctl.client_read_frame_tcp!(mut s)
          when Ok(df)
            match messages.UsbRedirDataPacket.decode(df.payload.as_bytes)
            when Ok(ud)
              for bi in 0...ud.data.size.to_i64
                rx_usb.push!(ud.data[bi])
              end
            when Err(_) then ()
            end
          when Err(_) then ()
          end
        end
        mut saw_conn = false
        for _ in 0...4
          match diag_usb.try_pop_usbredir_packet!(mut rx_usb, true)
          when Some((pt, _pid, ppl))
            if pt == diag_usb.USBREDIR_DEVICE_CONNECT && ppl.size >= 8_u64
              vid = endian.read_le_u16(ppl.as_bytes, 4_u64)
              pid = endian.read_le_u16(ppl.as_bytes, 6_u64)
              if vid == diag_usb.MOCK_USB_VENDOR_ID && pid == diag_usb.MOCK_USB_PRODUCT_ID
                saw_conn = true
              end
            end
          when None then break
          end
        end

        # 6. Send GET_DESCRIPTOR(Device, 18B) + GET_DESCRIPTOR(Config, 25B) and validate replies
        if saw_conn
          dreq = build_test_control_req(77_u64, 1_u8, 0_u8, 18_u16)
          _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::UsbRedirData, 21_u32, messages.UsbRedirDataPacket.new(slot: 3_u8, data: dreq).encode))
          match sctl.client_read_frame_tcp!(mut s)
          when Ok(rf)
            match messages.UsbRedirDataPacket.decode(rf.payload.as_bytes)
            when Ok(ud)
              mut rb = ud.data
              match diag_usb.try_pop_usbredir_packet!(mut rb, true)
              when Some((pt, pid, ppl))
                if pt == diag_usb.USBREDIR_CONTROL_PACKET && pid == 77_u64 && ppl.size == 28_u64 && ppl[3] == 0_u8 && ppl[10] == 18_u8 && ppl[11] == 1_u8
                  # 18-byte USB 2.0 Device Descriptor verified
                  creq = build_test_control_req(78_u64, 2_u8, 0_u8, 25_u16)
                  _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::UsbRedirData, 22_u32, messages.UsbRedirDataPacket.new(slot: 3_u8, data: creq).encode))
                  match sctl.client_read_frame_tcp!(mut s)
                  when Ok(rf2)
                    match messages.UsbRedirDataPacket.decode(rf2.payload.as_bytes)
                    when Ok(ud2)
                      mut rb2 = ud2.data
                      _ = diag_usb.try_pop_usbredir_packet!(mut rb2, true)
                    when Err(_) then ()
                    end
                  when Err(_) then ()
                  end
                end
              when None then ()
              end
            when Err(_) then ()
            end
          when Err(_) then ()
          end
        end

        # 7. Read device_disconnect + UsbDetach -> reply UsbAck + send 1 IDR VideoFrame
        mut detached = false
        for _ in 0...4
          break if detached
          match sctl.client_read_frame_tcp!(mut s)
          when Ok(f)
            match f.msg_type
            when frame.MsgType::UsbRedirControl
              u_dack = messages.UsbRedirControl.new(
                slot: 3_u8, action: frame.UsbRedirAction::UsbAck,
                vendor_id: None, product_id: None, label: None
              )
              _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, f.seq, u_dack.to_json))
              detached = true
            when _ then ()
            end
          when Err(_) then break
          end
        end

        idr = [0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x64_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0x68_u8, 0xEB_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8, 0x88_u8]
        v1 = messages.VideoFramePacket.new(frame_id: 1_u64, timestamp_us: 1000_u64, encode_us: 200_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: true, data: idr)
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::VideoFrame, 30_u32, v1.encode))
        s.close!
      when Err(_) then ()
      end
    end
    rep_ok_opt = Some(hdiag.run_headless_diag(opts_ok, "0.1.0-dm"))
  end

  match rep_ok_opt
  when Some(r)
    test.eq!(r.exit_code, 0_u8)
    assert(r.status == "ok" && r.auth_ok && r.frames_received == 1_u64)
    assert(r.usb_probe_attempted)
    test.eq!(r.usb_slot, 3_u8)
    assert(r.usb_attach_ok)
    assert(r.usb_attach_error == "none")
    assert(r.usb_hello_ok)
    assert(r.usb_descriptor_ok)
    assert(r.usb_rtt_ms.some?)
    assert(r.usb_detach_ok)
    assert(r.usb_failure_stage == "ok")
    js = r.to_zero_pii_json
    assert(json.valid?(js))
    assert(!js.contains?("CANARY_USB_OK_SECRET"))
    assert(!js.contains?("vm-usb-ok"))
    assert((json.get_bool(js, "usb_probe_attempted") ?? false))
    assert((json.get_bool(js, "usb_attach_ok") ?? false))
    assert((json.get_bool(js, "usb_hello_ok") ?? false))
    assert((json.get_bool(js, "usb_descriptor_ok") ?? false))
    assert((json.get_bool(js, "usb_detach_ok") ?? false))
    assert((json.get_str(js, "usb_failure_stage") ?? "".to_string) == "ok")
  when None then assert(false)
  end

  # Case B: Missing USB socket (UsbError mentioning connect/failed/ENOENT) -> usb_failure_stage == "socket_missing", video probe STILL succeeds!
  l_miss = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p_miss = match l_miss.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end

  mut opts_miss = hdiag.DiagOptions.defaults
  opts_miss.port = p_miss
  opts_miss.vm_id = "vm-usb-missing-canary".to_string
  opts_miss.ticket = "CANARY_USB_MISS_SECRET".to_string
  opts_miss.frames = 1_u32
  opts_miss.timeout_ms = 3_000
  opts_miss.usb_probe = true
  opts_miss.usb_slot = 3_u8

  mut rep_miss_opt: Option[hdiag.DiagReport] = None
  task_scope do |sc|
    sc.spawn(take l_miss) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        _ = s.set_nodelay!(true)
        _ = s.set_timeouts!(2000, 2000)
        _ = sctl.client_read_frame_tcp!(mut s)
        ack = messages.AuthAck.new(
          ok: true, session_id: "s-usb-miss".to_string, gpu_index: 0_u32, gpu_name: "USB Test GPU".to_string,
          render_node: "".to_string, vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
          codec: frame.VideoCodec::H264, width: 1280_u16, height: 720_u16, fps: 60_u16, error: None, session_token: None
        )
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))
        # Read Ping -> Pong
        _ = sctl.client_read_frame_tcp!(mut s)
        # Read UsbRedirControl(Attach, slot=3) -> reply UsbError with ENOENT path
        match sctl.client_read_frame_tcp!(mut s)
        when Ok(af)
          u_err = messages.UsbRedirControl.new(
            slot: 3_u8, action: frame.UsbRedirAction::UsbError,
            vendor_id: None, product_id: None,
            label: Some("USB redir connect /run/infinigpu-dbus/vm-usb-missing-canary-usb3.sock failed: ENOENT".to_string)
          )
          _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, af.seq, u_err.to_json))
        when Err(_) then ()
        end
        # Video probe continues cleanly!
        idr = [0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x64_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0x68_u8, 0xEB_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8, 0x88_u8]
        v1 = messages.VideoFramePacket.new(frame_id: 1_u64, timestamp_us: 1000_u64, encode_us: 200_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: true, data: idr)
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::VideoFrame, 10_u32, v1.encode))
        s.close!
      when Err(_) then ()
      end
    end
    rep_miss_opt = Some(hdiag.run_headless_diag(opts_miss, "0.1.0-dm"))
  end

  match rep_miss_opt
  when Some(r)
    test.eq!(r.exit_code, 0_u8)
    assert(r.status == "ok" && r.auth_ok && r.frames_received == 1_u64)
    assert(r.usb_probe_attempted)
    test.eq!(r.usb_slot, 3_u8)
    assert(!r.usb_attach_ok)
    assert(r.usb_attach_error == "socket_missing")
    assert(!r.usb_hello_ok)
    assert(!r.usb_descriptor_ok)
    assert(!r.usb_detach_ok)
    assert(r.usb_failure_stage == "socket_missing")
    js = r.to_zero_pii_json
    assert(json.valid?(js))
    # Strict Zero-PII: raw error path and VM ID must NEVER leak into JSON!
    assert(!js.contains?("CANARY_USB_MISS_SECRET"))
    assert(!js.contains?("vm-usb-missing-canary"))
    assert(!js.contains?("/run/infinigpu-dbus"))
    assert(!js.contains?("ENOENT"))
    assert((json.get_str(js, "usb_attach_error") ?? "".to_string) == "socket_missing")
    assert((json.get_str(js, "usb_failure_stage") ?? "".to_string) == "socket_missing")
  when None then assert(false)
  end
end

def test_loopback_audio_probe_clean_spmc_misaligned_and_idle!
  idr = [0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x64_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0x68_u8, 0xEB_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8, 0x88_u8]

  # Case A: Clean 440 Hz stereo PCM stream over loopback TCP -> health="ok", est_freq ~ 440 Hz, 0 underruns
  l_clean = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p_clean = match l_clean.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end
  mut o_clean = hdiag.DiagOptions.defaults
  o_clean.port = p_clean
  o_clean.vm_id = "vm-aud-clean".to_string
  o_clean.ticket = "CANARY_AUD_CLEAN_SECRET".to_string
  o_clean.frames = 1_u32
  o_clean.timeout_ms = 3_000
  o_clean.audio_probe = true
  o_clean.audio_window_ms = 220

  mut r_clean_opt: Option[hdiag.DiagReport] = None
  task_scope do |sc|
    sc.spawn(take l_clean) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        _ = s.set_nodelay!(true)
        _ = s.set_timeouts!(2500, 2500)
        _ = sctl.client_read_frame_tcp!(mut s)
        ack = messages.AuthAck.new(
          ok: true, session_id: "s-aud-clean".to_string, gpu_index: 0_u32, gpu_name: "Audio Test GPU".to_string,
          render_node: "".to_string, vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
          codec: frame.VideoCodec::H264, width: 1280_u16, height: 720_u16, fps: 60_u16, error: None, session_token: None
        )
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))
        _ = sctl.client_read_frame_tcp!(mut s) # Ping
        v1 = messages.VideoFramePacket.new(frame_id: 1_u64, timestamp_us: 1_000_u64, encode_us: 250_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: true, data: idr)
        # Send first audio packet BEFORE video frame so audio_packets > 0 triggers extended audio window
        a0 = diag_audio.generate_sine_pcm_packet(440.0, 16000.0, 48_000_u32, 2_u8, 0_u64, 480_u64, 0_u64)
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::AudioPacket, 10_u32, a0.encode))
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::VideoFrame, 11_u32, v1.encode))
        for pi in 1...20
          time.sleep_ms(10)
          ap = diag_audio.generate_sine_pcm_packet(440.0, 16000.0, 48_000_u32, 2_u8, pi.to_u64 * 480_u64, 480_u64, pi.to_u64 * 10_000_u64)
          break if sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::AudioPacket, (11 + pi).to_u32, ap.encode)).err?
        end
        s.close!
      when Err(_) then ()
      end
    end
    r_clean_opt = Some(hdiag.run_headless_diag(o_clean, "0.1.0-dm"))
  end

  match r_clean_opt
  when Some(r)
    test.eq!(r.exit_code, 0_u8)
    assert(r.audio_probe_enabled)
    assert(r.audio_packets >= 10_u64, "expected >=10 audio packets")
    assert(r.audio_codec == "pcm_s16le")
    test.eq!(r.audio_sample_rate, 48_000_u32)
    test.eq!(r.audio_channels, 2_u8)
    test.eq!(r.audio_decode_errors, 0_u64)
    test.eq!(r.audio_alignment_errors, 0_u64)
    test.eq!(r.audio_ts_regressions, 0_u64)
    test.eq!(r.audio_discontinuity_events, 0_u64)
    test.eq!(r.audio_playout_underruns, 0_u64)
    assert(!r.audio_silence_only)
    assert(r.audio_est_freq_hz >= 420.0 && r.audio_est_freq_hz <= 460.0, "est_freq near 440 Hz")
    assert(r.audio_rms_dbfs >= -12.0 && r.audio_rms_dbfs <= -7.0, "rms_dbfs near -9.2 dBFS")
    assert(r.audio_health_status == "ok")
    js = r.to_zero_pii_json
    assert(json.valid?(js))
    assert(!js.contains?("CANARY_AUD_CLEAN_SECRET"))
    assert(!js.contains?("vm-aud-clean"))
    assert(!js.contains?("\"samples\""))
    assert(!js.contains?("\"pcm\""))
    assert((json.get_bool(js, "audio_probe_enabled") ?? false))
    assert((json.get_str(js, "audio_health_status") ?? "".to_string) == "ok")
    assert((json.get_str(js, "audio_codec") ?? "".to_string) == "pcm_s16le")
  when None then assert(false)
  end

  # Case B: SPMC alternating 4ms slice-drop fault injection over loopback TCP -> discontinuity_events >= 3 & corrupt
  l_spmc = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p_spmc = match l_spmc.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end
  mut o_spmc = hdiag.DiagOptions.defaults
  o_spmc.port = p_spmc
  o_spmc.vm_id = "vm-aud-spmc".to_string
  o_spmc.ticket = "CANARY_AUD_SPMC_SECRET".to_string
  o_spmc.frames = 1_u32
  o_spmc.timeout_ms = 3_000
  o_spmc.audio_probe = true
  o_spmc.audio_window_ms = 200

  mut r_spmc_opt: Option[hdiag.DiagReport] = None
  task_scope do |sc|
    sc.spawn(take l_spmc) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        _ = s.set_nodelay!(true)
        _ = s.set_timeouts!(2000, 2000)
        _ = sctl.client_read_frame_tcp!(mut s)
        ack = messages.AuthAck.new(
          ok: true, session_id: "s-aud-spmc".to_string, gpu_index: 0_u32, gpu_name: "Audio Test GPU".to_string,
          render_node: "".to_string, vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
          codec: frame.VideoCodec::H264, width: 1280_u16, height: 720_u16, fps: 60_u16, error: None, session_token: None
        )
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))
        _ = sctl.client_read_frame_tcp!(mut s) # Ping
        # Send even 4ms slices only (dropping odd 4ms slices = exact SPMC 2-viewer race!)
        for si in 0...40
          if (si % 2) == 0
            ap = diag_audio.generate_sine_pcm_packet(440.0, 16000.0, 48_000_u32, 2_u8, si.to_u64 * 192_u64, 192_u64, si.to_u64 * 4_000_u64)
            _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::AudioPacket, (10 + si).to_u32, ap.encode))
          end
        end
        v1 = messages.VideoFramePacket.new(frame_id: 1_u64, timestamp_us: 1_000_u64, encode_us: 250_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: true, data: idr)
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::VideoFrame, 100_u32, v1.encode))
        s.close!
      when Err(_) then ()
      end
    end
    r_spmc_opt = Some(hdiag.run_headless_diag(o_spmc, "0.1.0-dm"))
  end

  match r_spmc_opt
  when Some(r)
    test.eq!(r.exit_code, 0_u8) # Video probe exit_code stays 0
    assert(r.audio_discontinuity_events >= 3_u64, "SPMC slice-drop must trigger >=3 discontinuities")
    assert(r.audio_boundary_max_step > r.audio_intra_max_step * 2_u32, "boundary jump > 2x intra step")
    assert(r.audio_health_status == "corrupt" || r.audio_health_status == "degraded")
    assert(r.audio_health_status == "corrupt")
  when None then assert(false)
  end

  # Case C: Misaligned PCM payload (odd 7 bytes) -> audio_alignment_errors >= 1, audio_health_status == "corrupt"
  l_align = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p_align = match l_align.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end
  mut o_align = hdiag.DiagOptions.defaults
  o_align.port = p_align
  o_align.vm_id = "vm-aud-align".to_string
  o_align.ticket = "CANARY_AUD_ALIGN_SECRET".to_string
  o_align.frames = 1_u32
  o_align.timeout_ms = 2_000
  o_align.audio_probe = true

  mut r_align_opt: Option[hdiag.DiagReport] = None
  task_scope do |sc|
    sc.spawn(take l_align) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        _ = s.set_nodelay!(true)
        _ = s.set_timeouts!(2000, 2000)
        _ = sctl.client_read_frame_tcp!(mut s)
        ack = messages.AuthAck.new(
          ok: true, session_id: "s-aud-align".to_string, gpu_index: 0_u32, gpu_name: "Audio Test GPU".to_string,
          render_node: "".to_string, vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
          codec: frame.VideoCodec::H264, width: 1280_u16, height: 720_u16, fps: 60_u16, error: None, session_token: None
        )
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))
        _ = sctl.client_read_frame_tcp!(mut s) # Ping
        bad_aud = messages.AudioPacket.new(
          codec: frame.AudioCodec::PcmS16Le, channels: 2_u8, sample_rate: 48_000_u32,
          timestamp_us: 1_000_u64, data: [1_u8, 2_u8, 3_u8, 4_u8, 5_u8, 6_u8, 7_u8]
        )
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::AudioPacket, 10_u32, bad_aud.encode))
        v1 = messages.VideoFramePacket.new(frame_id: 1_u64, timestamp_us: 1_000_u64, encode_us: 250_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: true, data: idr)
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::VideoFrame, 11_u32, v1.encode))
        s.close!
      when Err(_) then ()
      end
    end
    r_align_opt = Some(hdiag.run_headless_diag(o_align, "0.1.0-dm"))
  end

  match r_align_opt
  when Some(r)
    test.eq!(r.exit_code, 0_u8)
    assert(r.audio_alignment_errors >= 1_u64)
    assert(r.audio_health_status == "corrupt")
  when None then assert(false)
  end

  # Case D: Idle desktop (0 audio packets) -> audio_health_status == "idle_silence", exit_code == 0
  l_idle = match net.TcpListener.bind("127.0.0.1", 0) when Ok(l) then l when Err(_) then assert(false); return end
  p_idle = match l_idle.local_port when Ok(p) then p.to_u16 when Err(_) then assert(false); return end
  mut o_idle = hdiag.DiagOptions.defaults
  o_idle.port = p_idle
  o_idle.vm_id = "vm-aud-idle".to_string
  o_idle.ticket = "CANARY_AUD_IDLE_SECRET".to_string
  o_idle.frames = 1_u32
  o_idle.timeout_ms = 2_000
  o_idle.audio_probe = true

  mut r_idle_opt: Option[hdiag.DiagReport] = None
  task_scope do |sc|
    sc.spawn(take l_idle) do |srv|
      match srv.accept!
      when Ok((c0, _))
        mut s = take c0
        _ = s.set_nodelay!(true)
        _ = s.set_timeouts!(2000, 2000)
        _ = sctl.client_read_frame_tcp!(mut s)
        ack = messages.AuthAck.new(
          ok: true, session_id: "s-aud-idle".to_string, gpu_index: 0_u32, gpu_name: "Audio Test GPU".to_string,
          render_node: "".to_string, vram_quota_mb: 0_u64, vram_min_mb: 0_u64, vram_max_mb: 0_u64, vram_current_mb: 0_u64,
          codec: frame.VideoCodec::H264, width: 1280_u16, height: 720_u16, fps: 60_u16, error: None, session_token: None
        )
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.from_json_str(frame.MsgType::AuthAck, 1_u32, ack.to_json))
        _ = sctl.client_read_frame_tcp!(mut s) # Ping
        v1 = messages.VideoFramePacket.new(frame_id: 1_u64, timestamp_us: 1_000_u64, encode_us: 250_u32, width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: true, data: idr)
        _ = sctl.client_write_frame_tcp!(mut s, messages.Frame.create(frame.MsgType::VideoFrame, 11_u32, v1.encode))
        s.close!
      when Err(_) then ()
      end
    end
    r_idle_opt = Some(hdiag.run_headless_diag(o_idle, "0.1.0-dm"))
  end

  match r_idle_opt
  when Some(r)
    test.eq!(r.exit_code, 0_u8)
    test.eq!(r.audio_packets, 0_u64)
    assert(r.audio_codec == "none")
    assert(r.audio_silence_only)
    assert(r.audio_health_status == "idle_silence")
    js = r.to_zero_pii_json
    assert(json.valid?(js))
    assert(!js.contains?("CANARY_AUD_IDLE_SECRET"))
    assert(!js.contains?("vm-aud-idle"))
    assert((json.get_str(js, "audio_health_status") ?? "".to_string) == "idle_silence")
  when None then assert(false)
  end
end

def main
  puts("=== InfiniGPU Client Core Headless Diagnostics (`--headless-diag`) Test Suite ===")
  test_verified_contracts_args_and_sanitizers!
  test_loopback_ok_with_probe_and_zero_pii!
  test_loopback_version_mismatch_auth_rejected_warn_and_connect_fail!
  test_loopback_mock_usb_probe_ok_and_socket_missing!
  test_loopback_audio_probe_clean_spmc_misaligned_and_idle!
  puts("PASS: headless_diag_test")
end
