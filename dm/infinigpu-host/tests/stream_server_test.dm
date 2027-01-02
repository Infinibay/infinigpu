# Unit & Live Loopback TCP + Pure-Demantoid TLS 1.3 Tests for `stream_server.dm` (24/24) & `main.dm` (10/10)

module StreamServerMainTest

import std.test as test
import std.net as net
import std.net.tls as tls
import std.os.time as time
import std.sync.mutex as sync

import infinigpu_proto.frame as frame
import infinigpu_proto.packets as packets
import infinigpu_proto.messages as messages
import infinigpu_proto.auth_uri as auth_uri
import infinigpu_proto.rpc as rpc

import src.vram_budget as vram
import src.hw_ffi as hw
import src.host_state as hs
import src.control_http as chttp
import src.stream_server as sserv
import src.main as hmain
import src.gpu_discovery as gpudisc
import src.stream_auth as sauth
import src.stream_dispatch as sdisp
import src.stream_rx as srx
import src.stream_tx as stx
import src.nvenc_ffi as nvenc
import src.viewer_pipeline as vpipe
import src.hyperion_bridge as hyp
import src.hyperion_ctl as hctl
import src.rfb_client as rfbc
import src.peripheral_bridges as periph

# Test-only self-signed Ed25519 localhost certificate & private key (NEVER used in production)
const TEST_TLS_CERT_PEM: StrView = "-----BEGIN CERTIFICATE-----\nMIIBNzCB6qADAgECAhRG16CQOXjVxEf5JUaBGmECzYEQ6DAFBgMrZXAwFDESMBAG\nA1UEAwwJbG9jYWxob3N0MB4XDTI2MTIyOTE2MjIyM1oXDTM2MTIyNjE2MjIyM1ow\nFDESMBAGA1UEAwwJbG9jYWxob3N0MCowBQYDK2VwAyEA86yEYVAs11qUFoXqeKOC\n4iuhv3ax7QcpX5fbv3EpsYKjTjBMMB0GA1UdDgQWBBT9Mcglv35xISbnRFNBGjNK\nxP5QvTAPBgNVHRMBAf8EBTADAQH/MBoGA1UdEQQTMBGCCWxvY2FsaG9zdIcEfwAA\nATAFBgMrZXADQQBVDogXO6MdWo5/3wB6iQuzscvoSwp/cYwN+qaUH8BgYtsAE626\nwREkogddYVc4FTeQZwOY9y/XIgLJTnPjCuYG\n-----END CERTIFICATE-----\n"

const TEST_TLS_KEY_PEM: StrView = "-----BEGIN PRIVATE KEY-----\nMC4CAQAwBQYDK2VwBCIEIILzsi+AC6XhG/UBHJQ6a9hIvwQfXuTc7h1NeyygbCKY\n-----END PRIVATE KEY-----\n"

def make_single_gpu -> Array[gpudisc.DiscoveredGpu]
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
  g
end

def bytes_to_str(arr: Array[UInt8]) -> String
  mut s = String.with_capacity(arr.size.to_i64)
  mut i: Size = 0_u64
  while i < arr.size
    s.push_byte!(arr[i.to_i64])
    i += 1_u64
  end
  s
end

def test_stream_kernels_and_tls_env!
  assert(sauth.auth_scope_permitted?(0_u8, 0_u8, false))
  assert(!(sauth.auth_scope_permitted?(0_u8, 0_u8, true)))
  assert(!(sauth.auth_scope_permitted?(0_u8, 1_u8, false)))
  assert(sauth.auth_scope_permitted?(1_u8, 1_u8, true))
  assert(sauth.auth_scope_permitted?(2_u8, 1_u8, true))
  assert(sauth.auth_scope_permitted?(3_u8, 2_u8, true))

  test.eq!(sauth.negotiate_fps(0_u16), 60_u16)
  test.eq!(sauth.negotiate_fps(144_u16), 144_u16)
  test.eq!(sauth.negotiate_fps(999_u16), 240_u16)
  assert(sauth.pre_auth_frame_allowed?(16_384_u64))
  assert(!(sauth.pre_auth_frame_allowed?(16_385_u64)))
  assert(sauth.post_auth_frame_allowed?(67_108_864_u64))
  assert(!(sauth.post_auth_frame_allowed?(67_108_865_u64)))

  assert(sauth.safe_rel_path_byte?(65_u8))
  assert(!(sauth.safe_rel_path_byte?(0_u8)))
  assert(!(sauth.safe_rel_path_byte?(92_u8)))
  assert(sauth.safe_file_transfer_path?("docs/report.pdf"))
  assert(!(sauth.safe_file_transfer_path?("../etc/passwd")))
  assert(!(sauth.safe_file_transfer_path?("/etc/passwd")))
  assert(!(sauth.safe_file_transfer_path?("C:\\Windows\\win.ini")))
  assert(!(sauth.safe_file_transfer_path?("")))

  assert(sauth.env_flag_truthy?("1"))
  assert(sauth.env_flag_truthy?("true"))
  assert(!(sauth.env_flag_truthy?("0")))
  assert(sauth.resolve_tls_mode(None, None, false).ok?)
  assert(sauth.resolve_tls_mode(None, None, true).err?)
  assert(sauth.resolve_tls_mode(Some("/cert.pem".to_string), Some("/key.pem".to_string), true).ok?)
  assert(sauth.load_tls_acceptor_from_env.ok?)
end

def test_stream_opcode_dispatch!
  secret = "unit-stream-secret"
  now_s: UInt64 = 1_750_000_000_u64
  now_us: UInt64 = now_s * 1_000_000_u64
  mut st = hs.HostState.create(make_single_gpu, 512_u64, Some(secret.to_string), false)

  t_view = auth_uri.sign_ticket_with_scope(secret, "vm-1", now_s + 300_u64, frame.TicketScope::ScopeViewer)
  bad_hello = messages.AuthHello.new(
    ticket: t_view.clone, client_kind: frame.ClientKind::Viewer, vm_id: "vm-1",
    preferred_gpu: None, preferred_codec: Some(frame.VideoCodec::H264),
    width: Some(1280_u16), height: Some(720_u16), fps: Some(60_u16),
    vram_min_mb: None, vram_max_mb: None, session_token: None
  )
  out_bad = sauth.authenticate_hello!(mut st, bad_hello, true, now_s)
  assert(!(out_bad.ack.ok))

  ok_hello = messages.AuthHello.new(
    ticket: t_view, client_kind: frame.ClientKind::Viewer, vm_id: "vm-1",
    preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
    width: Some(1281_u16), height: Some(721_u16), fps: Some(60_u16),
    vram_min_mb: Some(512_u64), vram_max_mb: Some(4096_u64), session_token: None
  )
  out_ok = sauth.authenticate_hello!(mut st, ok_hello, false, now_s)
  assert(out_ok.ack.ok)
  test.eq!(out_ok.ack.width, 1280_u16)
  test.eq!(out_ok.ack.height, 720_u16)
  assert(out_ok.ack.session_token.some?)
  mut sess = match out_ok.session
  when Some(s) then s
  when None    then assert(false); return
  end
  seq0 = sess.next_seq!
  test.eq!(seq0, 1_u32)

  init_f = sdisp.build_initial_viewer_frames!(mut sess, mut st, now_us)
  test.eq!(init_f.size, 3_u64)
  vf = sdisp.build_video_frame!(mut sess, mut st, now_us + 16_000_u64, false)
  assert(messages.VideoFramePacket.decode(vf.payload.as_bytes).ok?)

  r_ping = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::Ping, 10_u32, messages.PingPong.new(client_ts_us: 999_u64, server_ts_us: 0_u64).to_json
  ), now_us)
  test.eq!(r_ping.size, 1_u64)

  _ = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::InputEvent, 11_u32, messages.input_event_to_json(messages.InputEvent::MouseMove(500_i32, 300_i32, true))
  ), now_us)
  _ = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::InputEvent, 12_u32, messages.input_event_to_json(messages.InputEvent::MouseMove(10_i32, -5_i32, false))
  ), now_us)
  r_res = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::InputEvent, 13_u32, messages.input_event_to_json(messages.InputEvent::Resize(1920_u16, 1080_u16))
  ), now_us)
  test.eq!(r_res.size, 2_u64)
  _ = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::InputEvent, 14_u32, messages.input_event_to_json(messages.InputEvent::SelectDisplay(1_u8))
  ), now_us)
  _ = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::InputEvent, 15_u32, messages.input_event_to_json(messages.InputEvent::Clipboard("hello".to_string))
  ), now_us)
  _ = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::InputEvent, 16_u32, messages.input_event_to_json(messages.InputEvent::Key(30_u32, true))
  ), now_us)
  _ = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::BitrateFeedback, 17_u32, messages.BitrateFeedback.new(target_kbps: 8000_u32, dropped_frames: 2_u32, rtt_us: 15_000_u64).to_json
  ), now_us + 2_000_000_u64)

  r_ft_ok = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::FileTransferStart, 18_u32,
    messages.FileTransferStart.new(transfer_id: 1_u32, rel_path: "hello.txt".to_string, total_bytes: 5_u64, delete: false).to_json
  ), now_us)
  assert(bytes_to_str(r_ft_ok[0].payload).contains?(r#""ok":true"#))

  r_ft_bad = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::FileTransferStart, 19_u32,
    messages.FileTransferStart.new(transfer_id: 2_u32, rel_path: "../etc/shadow".to_string, total_bytes: 5_u64, delete: false).to_json
  ), now_us)
  assert(bytes_to_str(r_ft_bad[0].payload).contains?(r#""ok":false"#))

  r_usb_ok = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::UsbRedirControl, 20_u32,
    messages.UsbRedirControl.new(slot: 0_u8, action: frame.UsbRedirAction::UsbAttach, vendor_id: Some(0x1234_u16), product_id: Some(0x5678_u16), label: None).to_json
  ), now_us)
  assert(bytes_to_str(r_usb_ok[0].payload).contains?(r#""action":"ack""#))

  r_usb_err = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.from_json_str(
    frame.MsgType::UsbRedirControl, 21_u32,
    messages.UsbRedirControl.new(slot: 9_u8, action: frame.UsbRedirAction::UsbAttach, vendor_id: None, product_id: None, label: None).to_json
  ), now_us)
  assert(bytes_to_str(r_usb_err[0].payload).contains?(r#""action":"error""#))

  creq = match rpc.encode_cuda_req(rpc.CudaRpcReq::DeviceGetName(0_i32))
  when Ok(b)  then b
  when Err(_) then assert(false); return
  end
  r_cuda = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.create(frame.MsgType::CudaRpcReq, 22_u32, creq), now_us)
  match rpc.decode_cuda_resp(r_cuda[0].payload.as_bytes)
  when Ok(rpc.CudaRpcResp::DeviceName(nm)) then test.eq!(nm, "NVIDIA RTX A5000")
  when _                                   then assert(false)
  end

  # Verify DeviceTotalMem returns exact non-zero bytes (24576 MiB * 1048576)
  creq_mem = match rpc.encode_cuda_req(rpc.CudaRpcReq::DeviceTotalMem(0_i32))
  when Ok(b)  then b
  when Err(_) then assert(false); return
  end
  r_mem = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.create(frame.MsgType::CudaRpcReq, 24_u32, creq_mem), now_us)
  match rpc.decode_cuda_resp(r_mem[0].payload.as_bytes)
  when Ok(rpc.CudaRpcResp::DeviceTotalMemResp(bytes)) then test.eq!(bytes, 24_576_u64 * 1_048_576_u64)
  when _                                              then assert(false)
  end

  vhdr = rpc.encode_vk_rpc_header(0x0001_u16)
  vk_pl: Array[UInt8] = [vhdr[0], vhdr[1], vhdr[2]]
  r_vk = sdisp.handle_client_frame!(mut sess, mut st, messages.Frame.create(frame.MsgType::GpuVkBinReq, 23_u32, vk_pl), now_us)
  test.eq!(r_vk.size, 1_u64)

  _ = st.release_session!(sess.session_id)
end

def test_live_tcp_session!
  secret = "live-tcp-secret"
  listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  port = match listener.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  mut got_ack_ok = false
  mut got_video_kf = false
  mut got_pong_ts: UInt64 = 0_u64
  mut exact_magic_ok = false

  task_scope do |scope|
    scope.spawn do
      match listener.accept!
      when Ok((conn, _peer))
        mut sc = take conn
        mut server_st = hs.HostState.create(make_single_gpu, 512_u64, Some(secret.to_string), false)
        _ = sserv.serve_tcp_connection!(mut sc, mut server_st, false)
        sc.close!
      when Err(_)
        ()
      end
    end

    mut client = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    now_s = time.now_ms.to_u64 / 1000_u64
    ticket = auth_uri.sign_ticket_with_scope(secret, "vm-tcp-live", now_s + 300_u64, frame.TicketScope::ScopeViewer)
    hello = messages.AuthHello.new(
      ticket: ticket, client_kind: frame.ClientKind::Viewer, vm_id: "vm-tcp-live",
      preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
      width: Some(640_u16), height: Some(480_u16), fps: Some(60_u16),
      vram_min_mb: Some(512_u64), vram_max_mb: Some(2048_u64), session_token: None
    )
    _ = sauth.write_frame_tcp!(mut client, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, hello.to_json))

    # Exercise direct `read_exact_tcp!` on the 16-byte AuthAck frame header
    raw_hdr = match sauth.read_exact_tcp!(mut client, frame.HEADER_LEN)
    when Ok(b)  then b
    when Err(_) then assert(false); return
    end
    hdr = match frame.decode_frame_header_limited(raw_hdr.as_bytes, frame.MAX_PAYLOAD_LEN)
    when Ok(h)  then h
    when Err(_) then assert(false); return
    end
    exact_magic_ok = hdr.version == 1_u8
    ack_pl = match sauth.read_exact_tcp!(mut client, hdr.payload_len.to_u64)
    when Ok(b)  then b
    when Err(_) then assert(false); return
    end
    match messages.AuthAck.from_json(bytes_to_str(ack_pl))
    when Ok(a)  then got_ack_ok = a.ok
    when Err(_) then ()
    end

    _ = sauth.read_frame_tcp_limited!(mut client, frame.MAX_PAYLOAD_LEN) # MonitorLayout
    _ = sauth.read_frame_tcp_limited!(mut client, frame.MAX_PAYLOAD_LEN) # CursorShape
    f_vid = match sauth.read_frame_tcp_limited!(mut client, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then assert(false); return
    end
    match messages.VideoFramePacket.decode(f_vid.payload.as_bytes)
    when Ok(vp) then got_video_kf = vp.is_keyframe && vp.width == 640_u16 && vp.height == 480_u16
    when Err(_) then ()
    end

    # Regression: out-of-range relative MouseMove deltas MUST clamp cleanly (never abort contracts)
    _ = sauth.write_frame_tcp!(mut client, messages.Frame.from_json_str(
      frame.MsgType::InputEvent, 40_u32, messages.input_event_to_json(messages.InputEvent::MouseMove(50_000_i32, -50_000_i32, false))
    ))
    _ = sauth.write_frame_tcp!(mut client, messages.Frame.from_json_str(
      frame.MsgType::InputEvent, 41_u32, messages.input_event_to_json(messages.InputEvent::MouseMove(50_000_i32, -50_000_i32, false))
    ))
    _ = sauth.write_frame_tcp!(mut client, messages.Frame.from_json_str(
      frame.MsgType::Ping, 42_u32, messages.PingPong.new(client_ts_us: 77777_u64, server_ts_us: 0_u64).to_json
    ))
    f_pong = match sauth.read_frame_tcp_limited!(mut client, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then assert(false); return
    end
    match messages.PingPong.from_json(bytes_to_str(f_pong.payload))
    when Ok(pp) then got_pong_ts = pp.client_ts_us
    when Err(_) then ()
    end

    _ = sauth.write_video_frame_tcp!(mut client, 99_u32, 1_u64, 1000_u64, 100_u32, 64_u16, 64_u16, frame.VideoCodec::H264, true, [0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8].as_bytes)
    client.close!
  end

  assert(exact_magic_ok)
  assert(got_ack_ok)
  assert(got_video_kf)
  test.eq!(got_pong_ts, 77777_u64)
end

def test_live_tls13_session!
  secret = "live-tls-secret"
  listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  port = match listener.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  mut tls_ack_ok = false
  mut tls_pong_ts: UInt64 = 0_u64
  mut tls_exact_ok = false

  task_scope do |scope|
    scope.spawn do
      # Accept 2 TLS connections: 1 via serve_tls_connection_locked!, 1 via serve_tls_connection!
      match listener.accept!
      when Ok((conn, _peer))
        acc = match tls.TlsAcceptor.from_pem_memory(TEST_TLS_CERT_PEM, TEST_TLS_KEY_PEM)
        when Ok(a)  then a
        when Err(_) then return
        end
        match acc.accept(take conn)
        when Ok(ts)
          mut tstream = take ts
          init_st = hs.HostState.create(make_single_gpu, 512_u64, Some(secret.to_string), false)
          mut shared_st = sync.Locked[hs.HostState].new(take init_st)
          _ = sserv.serve_tls_connection_locked!(mut tstream, mut shared_st, false)
          tstream.close!
        when Err(_)
          ()
        end
        match listener.accept!
        when Ok((conn2, _peer2))
          match acc.accept(take conn2)
          when Ok(ts2)
            mut tstream2 = take ts2
            mut server_st2 = hs.HostState.create(make_single_gpu, 512_u64, Some(secret.to_string), false)
            _ = sserv.serve_tls_connection!(mut tstream2, mut server_st2, false)
            tstream2.close!
          when Err(_)
            ()
          end
        when Err(_)
          ()
        end
      when Err(_)
        ()
      end
    end

    cfg = tls.TlsConfig.insecure("localhost")
    mut client = match tls.TlsStream.connect("127.0.0.1", port, cfg)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end

    now_s = time.now_ms.to_u64 / 1000_u64
    ticket = auth_uri.sign_ticket_with_scope(secret, "vm-tls-live", now_s + 300_u64, frame.TicketScope::ScopeGuestIcd)
    hello = messages.AuthHello.new(
      ticket: ticket, client_kind: frame.ClientKind::GuestIcd, vm_id: "vm-tls-live",
      preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
      width: Some(640_u16), height: Some(480_u16), fps: Some(60_u16),
      vram_min_mb: Some(512_u64), vram_max_mb: Some(2048_u64), session_token: None
    )
    _ = sauth.write_frame_tls!(mut client, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, hello.to_json))

    # Exercise direct `read_exact_tls!` on AuthAck frame
    raw_hdr = match sauth.read_exact_tls!(mut client, frame.HEADER_LEN)
    when Ok(b)  then b
    when Err(_) then assert(false); return
    end
    hdr = match frame.decode_frame_header_limited(raw_hdr.as_bytes, frame.MAX_PAYLOAD_LEN)
    when Ok(h)  then h
    when Err(_) then assert(false); return
    end
    tls_exact_ok = hdr.version == 1_u8
    ack_pl = match sauth.read_exact_tls!(mut client, hdr.payload_len.to_u64)
    when Ok(b)  then b
    when Err(_) then assert(false); return
    end
    match messages.AuthAck.from_json(bytes_to_str(ack_pl))
    when Ok(a)  then tls_ack_ok = a.ok
    when Err(_) then ()
    end

    _ = sauth.write_frame_tls!(mut client, messages.Frame.from_json_str(
      frame.MsgType::Ping, 7_u32, messages.PingPong.new(client_ts_us: 88888_u64, server_ts_us: 0_u64).to_json
    ))
    f_pong = match sauth.read_frame_tls_limited!(mut client, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then assert(false); return
    end
    match messages.PingPong.from_json(bytes_to_str(f_pong.payload))
    when Ok(pp) then tls_pong_ts = pp.client_ts_us
    when Err(_) then ()
    end

    _ = sauth.write_video_frame_tls!(mut client, 8_u32, 1_u64, 1000_u64, 100_u32, 64_u16, 64_u16, frame.VideoCodec::H264, true, [0_u8, 0_u8, 0_u8, 1_u8, 0x65_u8].as_bytes)
    client.close!

    # Second TLS connection exercises direct `serve_tls_connection!`
    mut client2 = match tls.TlsStream.connect("127.0.0.1", port, tls.TlsConfig.insecure("localhost"))
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    tk2 = auth_uri.sign_ticket_with_scope(secret, "vm-tls-live2", now_s + 300_u64, frame.TicketScope::ScopeGuestAgent)
    hello2 = messages.AuthHello.new(
      ticket: tk2, client_kind: frame.ClientKind::GuestAgent, vm_id: "vm-tls-live2",
      preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
      width: Some(640_u16), height: Some(480_u16), fps: Some(60_u16),
      vram_min_mb: Some(512_u64), vram_max_mb: Some(2048_u64), session_token: None
    )
    _ = sauth.write_frame_tls!(mut client2, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, hello2.to_json))
    _ = sauth.read_frame_tls_limited!(mut client2, frame.MAX_PAYLOAD_LEN)
    client2.close!
  end

  assert(tls_exact_ok)
  assert(tls_ack_ok)
  test.eq!(tls_pong_ts, 88888_u64)
end

def test_main_composition_and_cli!
  test.eq!(hmain.host_vram_policy_headroom_mb(24_576_u64, 512_u64, 1_024_u64, 4_096_u64), 23_040_u64)
  assert(!(hmain.host_fail_closed_auth_check(true, true, 0_u8, 1_u8, false)))
  assert(!(hmain.host_fail_closed_auth_check(false, true, 0_u8, 0_u8, true)))
  assert(hmain.host_fail_closed_auth_check(true, false, 0_u8, 0_u8, false))

  init_k = hmain.host_negotiated_initial_bitrate_kbps(1920_u16, 1080_u16, 60_u16)
  assert(init_k >= 1_000_u64 && init_k <= 50_000_u64)
  step_k = hmain.host_negotiated_abr_step(init_k, 25_000_u64, 0_u32, 5_000_u64, 0_u64, 2_000_u64)
  assert(step_k >= init_k)

  test.eq!(hmain.host_dmabuf_readback_verified(0_u64, 1080_u64, true), 1079_u64)
  test.eq!(hmain.host_dmabuf_readback_verified(5_u64, 1080_u64, false), 5_u64)
  test.eq!(hmain.host_coalesce_relative_batch(10_u32, 20_i32), 200_i32)
  assert(hmain.host_protocol_bounds_ok?(10, 1024, 1024_u64, 4096_u64, 512_u64, 4096_u64))

  match hmain.parse_bind_addr("[::1]:9443")
  when Ok((h, p))
    test.eq!(h, "::1")
    test.eq!(p, 9443)
  when Err(_)
    assert(false)
  end
  assert(hmain.parse_bind_addr("bad-no-port").err?)

  mut argv = Array[String].new
  argv.push!("infinigpu-host")
  argv.push!("--self-test")
  argv.push!("--version")
  argv.push!("--dev-no-auth")
  cfg = hmain.HostConfig.from_env_and_args(argv)
  assert(cfg.self_test)
  assert(cfg.show_version)

  match hmain.run_self_test
  when Ok(summary) then assert(summary.contains?("self-test PASS"))
  when Err(_)      then assert(false)
  end
end

def test_concurrent_viewers_http_and_internal_listener!
  secret = "concurrent-live-secret"
  ext_listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  ext_port = match ext_listener.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  int_listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  int_port = match int_listener.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  http_listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  http_port = match http_listener.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  mut init_st = hs.HostState.create(make_single_gpu, 512_u64, Some(secret.to_string), false)
  init_st.dedicated_guest_listener = true
  mut shared_state = sync.Locked[hs.HostState].new(take init_st)

  mut health1 = String.new
  mut health2 = String.new
  mut v1_ok = false
  mut v2_ok = false
  mut v2_pong: UInt64 = 0_u64
  mut int_viewer_rejected = false
  mut int_guest_ok = false
  mut http_ci_post_ok = false

  task_scope do |scope|
    # Accept 2 concurrent external TCP viewers
    scope.spawn do
      task_scope do |s_ext|
        mut n = 0
        while n < 2
          match ext_listener.accept!
          when Ok((conn, _peer))
            _ = s_ext.spawn(take conn) do |mut c|
              _ = sserv.serve_tcp_connection_locked!(mut c, mut shared_state, false)
              c.close!
            end
          when Err(_)
            break
          end
          n += 1
        end
      end
    end

    # Accept 2 internal guest-listener clients (1 rejected Viewer, 1 accepted GuestIcd)
    scope.spawn do
      task_scope do |s_int|
        mut n = 0
        while n < 2
          match int_listener.accept!
          when Ok((conn, _peer))
            _ = s_int.spawn(take conn) do |mut c|
              _ = sserv.serve_tcp_connection_locked!(mut c, mut shared_state, true)
              c.close!
            end
          when Err(_)
            break
          end
          n += 1
        end
      end
    end

    # Accept 3 HTTP requests concurrently while viewers stay connected
    scope.spawn do
      task_scope do |s_http|
        mut n = 0
        while n < 3
          match http_listener.accept!
          when Ok((conn, peer))
            _ = s_http.spawn(take conn, take peer) do |mut c, p|
              chttp.serve_http_connection_locked!(mut c, p, mut shared_state)
              c.close!
            end
          when Err(_)
            break
          end
          n += 1
        end
      end
    end

    now_s = time.now_ms.to_u64 / 1000_u64

    # 1. Connect Viewer 1 and KEEP IT OPEN while serving HTTP + Viewer 2!
    mut v1 = match net.TcpStream.connect("127.0.0.1", ext_port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    tk1 = auth_uri.sign_ticket_with_scope(secret, "vm-c1", now_s + 300_u64, frame.TicketScope::ScopeViewer)
    h1 = messages.AuthHello.new(
      ticket: tk1, client_kind: frame.ClientKind::Viewer, vm_id: "vm-c1",
      preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
      width: Some(640_u16), height: Some(480_u16), fps: Some(60_u16),
      vram_min_mb: Some(512_u64), vram_max_mb: Some(2048_u64), session_token: None
    )
    _ = sauth.write_frame_tcp!(mut v1, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, h1.to_json))
    match sauth.read_frame_tcp_limited!(mut v1, frame.MAX_PAYLOAD_LEN)
    when Ok(f)
      match messages.AuthAck.from_json(bytes_to_str(f.payload))
      when Ok(a)  then v1_ok = a.ok
      when Err(_) then ()
      end
    when Err(_) then ()
    end
    _ = sauth.read_frame_tcp_limited!(mut v1, frame.MAX_PAYLOAD_LEN)
    _ = sauth.read_frame_tcp_limited!(mut v1, frame.MAX_PAYLOAD_LEN)
    _ = sauth.read_frame_tcp_limited!(mut v1, frame.MAX_PAYLOAD_LEN)

    # 2. HTTP /health MUST NOT DEADLOCK while Viewer 1 stays open!
    mut hc1 = match net.TcpStream.connect("127.0.0.1", http_port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    _ = hc1.write_all_str!("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    health1 = match hc1.read_all_str!
    when Ok(s)  then s
    when Err(_) then ""
    end
    hc1.close!

    # 3. Connect Viewer 2 concurrently while Viewer 1 is STILL open!
    mut v2 = match net.TcpStream.connect("127.0.0.1", ext_port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    tk2 = auth_uri.sign_ticket_with_scope(secret, "vm-c2", now_s + 300_u64, frame.TicketScope::ScopeViewer)
    h2 = messages.AuthHello.new(
      ticket: tk2, client_kind: frame.ClientKind::Viewer, vm_id: "vm-c2",
      preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
      width: Some(640_u16), height: Some(480_u16), fps: Some(60_u16),
      vram_min_mb: Some(512_u64), vram_max_mb: Some(2048_u64), session_token: None
    )
    _ = sauth.write_frame_tcp!(mut v2, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, h2.to_json))
    match sauth.read_frame_tcp_limited!(mut v2, frame.MAX_PAYLOAD_LEN)
    when Ok(f)
      match messages.AuthAck.from_json(bytes_to_str(f.payload))
      when Ok(a)  then v2_ok = a.ok
      when Err(_) then ()
      end
    when Err(_) then ()
    end
    _ = sauth.read_frame_tcp_limited!(mut v2, frame.MAX_PAYLOAD_LEN)
    _ = sauth.read_frame_tcp_limited!(mut v2, frame.MAX_PAYLOAD_LEN)
    _ = sauth.read_frame_tcp_limited!(mut v2, frame.MAX_PAYLOAD_LEN)
    _ = sauth.write_frame_tcp!(mut v2, messages.Frame.from_json_str(
      frame.MsgType::Ping, 5_u32, messages.PingPong.new(client_ts_us: 55555_u64, server_ts_us: 0_u64).to_json
    ))
    match sauth.read_frame_tcp_limited!(mut v2, frame.MAX_PAYLOAD_LEN)
    when Ok(f)
      match messages.PingPong.from_json(bytes_to_str(f.payload))
      when Ok(pp) then v2_pong = pp.client_ts_us
      when Err(_) then ()
      end
    when Err(_) then ()
    end

    # 4. HTTP /health sees BOTH active sessions concurrently!
    mut hc2 = match net.TcpStream.connect("127.0.0.1", http_port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    _ = hc2.write_all_str!("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    health2 = match hc2.read_all_str!
    when Ok(s)  then s
    when Err(_) then ""
    end
    hc2.close!

    # 5. Case-insensitive Content-Length header on live HTTP POST
    mut hc3 = match net.TcpStream.connect("127.0.0.1", http_port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    post_body = r#"{"vram_min_mb":512,"vram_max_mb":4096}"#
    _ = hc3.write_all_str!("POST /vm/vm-c1/vram-policy HTTP/1.1\r\nHost: 127.0.0.1\r\ncOnTeNt-LeNgTh: #{post_body.byte_len}\r\n\r\n#{post_body}")
    post_resp = match hc3.read_all_str!
    when Ok(s)  then s
    when Err(_) then ""
    end
    http_ci_post_ok = post_resp.starts_with?("HTTP/1.1 200 OK\r\n")
    hc3.close!

    # 6. Dedicated internal guest listener: rejects Viewer, accepts GuestIcd
    mut iv = match net.TcpStream.connect("127.0.0.1", int_port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    tk_iv = auth_uri.sign_ticket_with_scope(secret, "vm-int", now_s + 300_u64, frame.TicketScope::ScopeViewer)
    hv = messages.AuthHello.new(
      ticket: tk_iv, client_kind: frame.ClientKind::Viewer, vm_id: "vm-int",
      preferred_gpu: None, preferred_codec: None, width: None, height: None, fps: None,
      vram_min_mb: None, vram_max_mb: None, session_token: None
    )
    _ = sauth.write_frame_tcp!(mut iv, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, hv.to_json))
    match sauth.read_frame_tcp_limited!(mut iv, frame.MAX_PAYLOAD_LEN)
    when Ok(f)
      match messages.AuthAck.from_json(bytes_to_str(f.payload))
      when Ok(a)  then int_viewer_rejected = !a.ok
      when Err(_) then ()
      end
    when Err(_) then ()
    end
    iv.close!

    mut ig = match net.TcpStream.connect("127.0.0.1", int_port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    tk_ig = auth_uri.sign_ticket_with_scope(secret, "vm-int", now_s + 300_u64, frame.TicketScope::ScopeGuestIcd)
    hg = messages.AuthHello.new(
      ticket: tk_ig, client_kind: frame.ClientKind::GuestIcd, vm_id: "vm-int",
      preferred_gpu: Some(0_u32), preferred_codec: None, width: None, height: None, fps: None,
      vram_min_mb: Some(512_u64), vram_max_mb: Some(2048_u64), session_token: None
    )
    _ = sauth.write_frame_tcp!(mut ig, messages.Frame.from_json_str(frame.MsgType::AuthHello, 1_u32, hg.to_json))
    match sauth.read_frame_tcp_limited!(mut ig, frame.MAX_PAYLOAD_LEN)
    when Ok(f)
      match messages.AuthAck.from_json(bytes_to_str(f.payload))
      when Ok(a)  then int_guest_ok = a.ok
      when Err(_) then ()
      end
    when Err(_) then ()
    end
    ig.close!

    # Close Viewer 1 and Viewer 2 cleanly
    v2.close!
    v1.close!
  end

  assert(v1_ok)
  assert(v2_ok)
  test.eq!(v2_pong, 55555_u64)
  assert(health1.starts_with?("HTTP/1.1 200 OK\r\n"))
  assert(health1.contains?(r#""active_sessions":1"#))
  assert(health2.starts_with?("HTTP/1.1 200 OK\r\n"))
  assert(health2.contains?(r#""active_sessions":2"#))
  assert(http_ci_post_ok)
  assert(int_viewer_rejected)
  assert(int_guest_ok)
end

def test_pre_auth_graceful_auth_ack_and_warn_logging!
  secret = "pre-auth-hardening-secret"
  sauth.log_pre_auth_warn("127.0.0.1:54321", "unit-test pre-auth warning check")

  tcp_l = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  tcp_port = match tcp_l.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  tls_l = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  tls_port = match tls_l.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  mut bad_json_ack_ok = false
  mut bad_json_err_has_json = false
  mut wrong_first_ack_ok = false
  mut tls_bad_json_ack_ok = false

  task_scope do |scope|
    scope.spawn do
      init_st = hs.HostState.create(make_single_gpu, 512_u64, Some(secret.to_string), false)
      mut shared_st = sync.Locked[hs.HostState].new(take init_st)

      # 1. Malformed AuthHello JSON over TCP -> graceful AuthAck { ok: false }
      match tcp_l.accept!
      when Ok((c1, p1))
        mut s1 = take c1
        _ = sserv.serve_tcp_connection_locked_peer!(mut s1, p1.to_s, mut shared_st, false)
        s1.close!
      when Err(_) then ()
      end

      # 2. Non-AuthHello first frame over TCP -> graceful AuthAck { ok: false }
      match tcp_l.accept!
      when Ok((c2, p2))
        mut s2 = take c2
        _ = sserv.serve_tcp_connection_locked_peer!(mut s2, p2.to_s, mut shared_st, false)
        s2.close!
      when Err(_) then ()
      end
    end

    scope.spawn do
      init_st2 = hs.HostState.create(make_single_gpu, 512_u64, Some(secret.to_string), false)
      mut shared_st2 = sync.Locked[hs.HostState].new(take init_st2)
      acc = match tls.TlsAcceptor.from_pem_memory(TEST_TLS_CERT_PEM, TEST_TLS_KEY_PEM)
      when Ok(a)  then a
      when Err(_) then return
      end
      match tls_l.accept!
      when Ok((c3, p3))
        match acc.accept(take c3)
        when Ok(ts3)
          mut tstream3 = take ts3
          _ = sserv.serve_tls_connection_locked_peer!(mut tstream3, p3.to_s, mut shared_st2, false)
          tstream3.close!
        when Err(_) then ()
        end
      when Err(_) then ()
      end
    end

    # Client 1: valid IGPU AuthHello framing, malformed JSON body
    mut cli1 = match net.TcpStream.connect("127.0.0.1", tcp_port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    _ = sauth.write_frame_tcp!(mut cli1, messages.Frame.from_json_str(frame.MsgType::AuthHello, 7_u32, "{\"broken\":"))
    match sauth.read_frame_tcp_limited!(mut cli1, frame.MAX_PAYLOAD_LEN)
    when Ok(f)
      match messages.AuthAck.from_json(bytes_to_str(f.payload))
      when Ok(a)
        bad_json_ack_ok = !a.ok && f.seq == 7_u32
        match a.error
        when Some(em) then bad_json_err_has_json = em.contains?("invalid AuthHello JSON")
        when None     then ()
        end
      when Err(_) then ()
      end
    when Err(_) then ()
    end
    cli1.close!

    # Client 2: valid IGPU framing, wrong first msg type (Ping instead of AuthHello)
    mut cli2 = match net.TcpStream.connect("127.0.0.1", tcp_port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    _ = sauth.write_frame_tcp!(mut cli2, messages.Frame.from_json_str(
      frame.MsgType::Ping, 9_u32, messages.PingPong.new(client_ts_us: 1_u64, server_ts_us: 0_u64).to_json
    ))
    match sauth.read_frame_tcp_limited!(mut cli2, frame.MAX_PAYLOAD_LEN)
    when Ok(f)
      match messages.AuthAck.from_json(bytes_to_str(f.payload))
      when Ok(a)  then wrong_first_ack_ok = !a.ok && f.seq == 9_u32
      when Err(_) then ()
      end
    when Err(_) then ()
    end
    cli2.close!

    # Client 3: valid TLS IGPU AuthHello framing, malformed JSON body
    mut cli3 = match tls.TlsStream.connect("127.0.0.1", tls_port, tls.TlsConfig.insecure("localhost"))
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    _ = sauth.write_frame_tls!(mut cli3, messages.Frame.from_json_str(frame.MsgType::AuthHello, 11_u32, "{bad"))
    match sauth.read_frame_tls_limited!(mut cli3, frame.MAX_PAYLOAD_LEN)
    when Ok(f)
      match messages.AuthAck.from_json(bytes_to_str(f.payload))
      when Ok(a)  then tls_bad_json_ack_ok = !a.ok && f.seq == 11_u32
      when Err(_) then ()
      end
    when Err(_) then ()
    end
    cli3.close!
  end

  assert(bad_json_ack_ok)
  assert(bad_json_err_has_json)
  assert(wrong_first_ack_ok)
  assert(tls_bad_json_ack_ok)
end

def test_stream_modular_helpers_and_rx_wake_pipe!
  # 1. bytes_to_utf8_string valid + invalid UTF-8
  mut ok_b = Array[UInt8].new
  ok_b.push!(104_u8); ok_b.push!(105_u8)
  match sauth.bytes_to_utf8_string(ok_b)
  when Ok(s)  then test.eq!(s, "hi")
  when Err(_) then assert(false)
  end
  mut bad_b = Array[UInt8].new
  bad_b.push!(0xFF_u8); bad_b.push!(0xFE_u8)
  assert(sauth.bytes_to_utf8_string(bad_b).err?)

  # 2. stream_dispatch layout & cursor builders
  ml_f = sdisp.build_monitor_layout_for_size(3_u32, 1920_u16, 1080_u16)
  test.eq!(ml_f.seq, 3_u32)
  cur_snap = hyp.Hfb0CursorSnapshot.new(
    cursor_seq: 1_u32, visible: true, width: 1_u16, height: 1_u16, hotspot_x: 0_u16, hotspot_y: 0_u16,
    rgba: [255_u8, 255_u8, 255_u8, 255_u8]
  )
  cs_f = sdisp.build_cursor_snapshot_frame(4_u32, cur_snap)
  test.eq!(cs_f.seq, 4_u32)

  mut st = hs.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false)
  now_s: UInt64 = 1_750_000_000_u64
  ticket = auth_uri.sign_ticket_with_scope("sec", "vm-mod", now_s + 300_u64, frame.TicketScope::ScopeViewer)
  hello = messages.AuthHello.new(
    ticket: ticket, client_kind: frame.ClientKind::Viewer, vm_id: "vm-mod",
    preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::RawBgra),
    width: Some(64_u16), height: Some(64_u16), fps: Some(60_u16),
    vram_min_mb: Some(512_u64), vram_max_mb: Some(4096_u64), session_token: None
  )
  mut sess = match sauth.authenticate_hello!(mut st, hello, false, now_s).session
  when Some(s) then s
  when None    then assert(false); return
  end
  ml2 = sdisp.build_monitor_layout_frame!(mut sess)
  dc2 = sdisp.build_default_cursor_frame!(mut sess)
  assert(ml2.payload.size > 0_u64 && dc2.payload.size > 0_u64)

  # 3. viewer_pipeline.capture_and_encode_live! + create_for_gpu direct unit check
  mut pipe = vpipe.ViewerLivePipeline.create("vm-mod", 0_u32, 64_u16, 64_u16, 60_u16, frame.VideoCodec::RawBgra, 4000_u64, None)
  live_opt = pipe.capture_and_encode_live!(mut sess, now_s * 1_000_000_u64, 0_u64)
  assert(live_opt.some?)
  pipe.close!
  mut pipe_amd = vpipe.ViewerLivePipeline.create_for_gpu("vm-mod", 1_u32, vram.PCI_VENDOR_AMD, "/dev/dri/renderD129", 64_u16, 64_u16, 60_u16, frame.VideoCodec::RawBgra, 4000_u64, None)
  assert(!pipe_amd.using_nvenc?)
  pipe_amd.close!

  # 4. stream_rx wake-pipe + send_gate_frame! + run_viewer_tcp_rx_loop! immediate clean exit
  (wr, ww) = srx.create_wake_pipe
  assert(wr >= 0_i32 && ww >= 0_i32)
  srx.signal_wake_pipe(ww)
  srx.drain_wake_pipe(wr)
  mut wg = sync.Locked[srx.TcpWriteGate].new(srx.TcpWriteGate.new(fd: -1_i32, tx_seq: 1_u32))
  assert(!srx.send_gate_frame!(mut wg, ml_f))
  mut ctrl = sync.Locked[srx.ViewerSharedCtrl].new(srx.ViewerSharedCtrl.new(
    alive: false, width: 64_u16, height: 64_u16, need_idr: false,
    resize_dirty: false, req_width: 64_u16, req_height: 64_u16,
    bitrate_dirty: false, desired_bitrate_kbps: 4000_u64, any_usb_active: false
  ))
  mut hau0_l = sync.Locked[hyp.MappedHau0].new(hyp.MappedHau0.empty)
  mut usb_l = sync.Locked[periph.VmUsbRedirBridge].new(periph.VmUsbRedirBridge.create("vm-mod", "/tmp/infinigpu-dbus"))
  mut rfb_l = sync.Locked[Option[rfbc.RfbTcpClient]].new(None)
  mut rx_o = srx.ViewerRxOwned.new(
    raw_fd: -1_i32, wake_w: ww, has_hfb0: false, has_hau0: false,
    ctl: hctl.HyperionCtlClient.empty,
    file_bridge: periph.VmFileShareBridge.create("vm-mod", "/tmp/infinigpu-dbus", periph.DEFAULT_VM_SHARE_QUOTA_BYTES),
    sess: take sess
  )
  srx.run_viewer_tcp_rx_loop!(mut rx_o, mut ctrl, mut wg, mut hau0_l, mut usb_l, mut rfb_l)
  mut tx_enc = nvenc.LiveVideoEncoder.create_for_gpu(1_u32, vram.PCI_VENDOR_AMD, "", 64_u16, 64_u16, 60_u16, frame.VideoCodec::RawBgra, 4000_u64)
  mut tx_hfb0 = hyp.MappedHfb0.empty
  mut tx_shared = sync.Locked[hs.HostState].new(hs.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false))
  mut tx_state = stx.TxLoopState.new(
    tx_w: 64_u16, tx_h: 64_u16, last_layout_w: 64_u16, last_layout_h: 64_u16,
    frame_iv_us: 16_666_u64, next_frame_us: 0_u64, last_sent_ms: 0_u64,
    tx_frame_id: 0_u64, last_hprs_seq: 0_u64, tx_need_idr: false, tx_alive: true,
    encoded_this_tick: false, tx_codec: frame.VideoCodec::RawBgra, has_live_source: false,
    hprs_was_active: false
  )
  stx.run_viewer_tx_tick!(mut tx_state, mut ctrl, mut wg, mut tx_enc, mut tx_hfb0, mut hau0_l, mut usb_l, mut rfb_l, mut tx_shared, "vm-mod", "", -1_i32, wr, false, false)
  assert(!tx_state.tx_alive)
  tx_enc.close!
  srx.close_wake_pipe!(wr, ww)

  # 5. Direct loopback send_auth_error_tcp!, send_auth_error_tls!, and drain_viewer_incoming_tls!
  tcp_l = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  tcp_p = match tcp_l.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end
  task_scope do |sc|
    sc.spawn do
      match tcp_l.accept!
      when Ok((srv0, _peer_tcp))
        mut srv = take srv0
        sauth.send_auth_error_tcp!(mut srv, 42_u32, "direct-tcp-err")
        srv.close!
      when Err(_) then ()
      end
    end
    match net.TcpStream.connect("127.0.0.1", tcp_p)
    when Ok(c0)
      mut cli = take c0
      match sauth.read_frame_tcp_limited!(mut cli, frame.MAX_PAYLOAD_LEN)
      when Ok(frm) then test.eq!(frm.seq, 42_u32)
      when Err(_)  then assert(false)
      end
      cli.close!
    when Err(_) then assert(false)
    end
  end

  tls_l = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  tls_p = match tls_l.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end
  acc = match tls.TlsAcceptor.from_pem_memory(TEST_TLS_CERT_PEM, TEST_TLS_KEY_PEM)
  when Ok(a)  then a
  when Err(_) then assert(false); return
  end
  mut shared_tls = sync.Locked[hs.HostState].new(hs.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false))
  task_scope do |sc|
    sc.spawn do
      match tls_l.accept!
      when Ok((conn, _peer))
        match acc.accept(take conn)
        when Ok(ts0)
          mut ts = take ts0
          sauth.send_auth_error_tls!(mut ts, 43_u32, "direct-tls-err")
          mut dummy_pipe = vpipe.ViewerLivePipeline.create("vm-mod", 0_u32, 64_u16, 64_u16, 60_u16, frame.VideoCodec::RawBgra, 4000_u64, None)
          mut st2 = hs.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false)
          t2 = auth_uri.sign_ticket_with_scope("sec", "vm-mod", now_s + 300_u64, frame.TicketScope::ScopeViewer)
          h2 = messages.AuthHello.new(
            ticket: t2, client_kind: frame.ClientKind::Viewer, vm_id: "vm-mod",
            preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::RawBgra),
            width: Some(64_u16), height: Some(64_u16), fps: Some(60_u16),
            vram_min_mb: Some(512_u64), vram_max_mb: Some(4096_u64), session_token: None
          )
          match sauth.authenticate_hello!(mut st2, h2, false, now_s).session
          when Some(s20)
            mut s2 = take s20
            _ = vpipe.drain_viewer_incoming_tls!(mut ts, mut dummy_pipe, mut s2, mut shared_tls, 10_i32)
          when None then ()
          end
          dummy_pipe.close!
          ts.close!
        when Err(_) then ()
        end
      when Err(_) then ()
      end
    end
    match tls.TlsStream.connect("127.0.0.1", tls_p, tls.TlsConfig.insecure("localhost"))
    when Ok(c0)
      mut cli = take c0
      match sauth.read_frame_tls_limited!(mut cli, frame.MAX_PAYLOAD_LEN)
      when Ok(frm) then test.eq!(frm.seq, 43_u32)
      when Err(_)  then assert(false)
      end
      cli.close!
    when Err(_) then assert(false)
    end
  end
end

def test_rfc0001_clipboard_and_pipeline_conformance!
  now_s = (time.now_ms / 1000).to_u64
  mut cb_state = hs.HostState.create(make_single_gpu, 512_u64, Some("sec".to_string), false)
  t_cb = auth_uri.sign_ticket_with_scope("sec", "vm-cb", now_s + 300_u64, frame.TicketScope::ScopeViewer)
  h_cb = messages.AuthHello.new(
    ticket: t_cb, client_kind: frame.ClientKind::Viewer, vm_id: "vm-cb",
    preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
    width: Some(640_u16), height: Some(480_u16), fps: Some(60_u16),
    vram_min_mb: Some(512_u64), vram_max_mb: Some(4096_u64), session_token: None
  )
  mut cb_sess = match sauth.authenticate_hello!(mut cb_state, h_cb, false, now_s).session
  when Some(s0) then take s0
  when None     then assert(false, "cb auth failed"); return
  end
  # ClipboardUpdate (0x13 legacy raw UTF-8 text without 2-byte mime_len prefix)
  raw_cb = messages.Frame.create(frame.MsgType::ClipboardUpdate, 1_u32, "hello-utf8-clip".as_bytes.to_array)
  _r1 = sdisp.handle_client_frame!(mut cb_sess, mut cb_state, raw_cb, 1000_u64)
  assert(cb_sess.clipboard_mime == "text/plain;charset=utf-8")
  test.eq!(cb_sess.clipboard_data.size, 15_u64)
  # Invalid UTF-8 on ClipboardUpdate (0x13) is ignored (preserves previous clipboard)
  bad_cb = messages.Frame.create(frame.MsgType::ClipboardUpdate, 2_u32, [0xFF_u8, 0xFE_u8])
  _r2 = sdisp.handle_client_frame!(mut cb_sess, mut cb_state, bad_cb, 2000_u64)
  test.eq!(cb_sess.clipboard_data.size, 15_u64)
  # ClipboardData (0x14 MIME-framed payload)
  mime_pl = match messages.ClipboardPayload.new(mime: "text/html".to_string, data: "<b>hi</b>".as_bytes.to_array).encode
  when Ok(b)  then b
  when Err(_) then assert(false); Array[UInt8].new
  end
  mime_cb = messages.Frame.create(frame.MsgType::ClipboardData, 3_u32, mime_pl)
  _r3 = sdisp.handle_client_frame!(mut cb_sess, mut cb_state, mime_cb, 3000_u64)
  assert(cb_sess.clipboard_mime == "text/html")
  test.eq!(cb_sess.clipboard_data.size, 9_u64)
  # ViewerLivePipeline pacing/input accessors coverage
  mut vp_chk = vpipe.ViewerLivePipeline.create("vm-cb", 0_u32, 64_u16, 64_u16, 60_u16, frame.VideoCodec::RawBgra, 2000_u64, None)
  assert(vp_chk.needs_idr?)
  assert(!vp_chk.has_new_hfb0_frame?)
  assert(!vp_chk.has_hau0?)
  mut mm_rep = Array[messages.Frame].new
  vp_chk.forward_viewer_input_event!(mut cb_sess, messages.InputEvent::MouseMove(10_i32, 20_i32, true), mut mm_rep)
  vp_chk.close!

  # Regression: viewer session_token MUST NOT authenticate guest_icd, guest_agent, or dedicated_guest_listener
  mut st_tok = hs.HostState.create(make_single_gpu, 512_u64, Some("tok-sec".to_string), false)
  t_viewer = auth_uri.sign_ticket_with_scope("tok-sec", "vm-tok", now_s + 300_u64, frame.TicketScope::ScopeViewer)
  h_init = messages.AuthHello.new(
    ticket: t_viewer, client_kind: frame.ClientKind::Viewer, vm_id: "vm-tok",
    preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
    width: Some(640_u16), height: Some(480_u16), fps: Some(60_u16),
    vram_min_mb: Some(512_u64), vram_max_mb: Some(2048_u64), session_token: None
  )
  out_v = sauth.authenticate_hello!(mut st_tok, h_init, false, now_s)
  assert(out_v.ack.ok)
  v_tok = match out_v.ack.session_token
  when Some(t) then t
  when None    then assert(false, "expected viewer session_token"); return
  end
  # GuestIcd attempting to steal viewer session_token MUST fail AND must not consume the token
  h_guest_steal = messages.AuthHello.new(
    ticket: "", client_kind: frame.ClientKind::GuestIcd, vm_id: "vm-tok",
    preferred_gpu: None, preferred_codec: None, width: None, height: None, fps: None,
    vram_min_mb: None, vram_max_mb: None, session_token: Some(v_tok.clone)
  )
  assert(!sauth.authenticate_hello!(mut st_tok, h_guest_steal, false, now_s).ack.ok)
  # Viewer attempting to use session_token on dedicated internal guest listener MUST fail
  h_viewer_int = messages.AuthHello.new(
    ticket: "", client_kind: frame.ClientKind::Viewer, vm_id: "vm-tok",
    preferred_gpu: None, preferred_codec: None, width: None, height: None, fps: None,
    vram_min_mb: None, vram_max_mb: None, session_token: Some(v_tok.clone)
  )
  assert(!sauth.authenticate_hello!(mut st_tok, h_viewer_int, true, now_s).ack.ok)
  # Legitimate Viewer reconnect on external listener succeeds with the still-unconsumed token
  h_viewer_ok = messages.AuthHello.new(
    ticket: "", client_kind: frame.ClientKind::Viewer, vm_id: "vm-tok",
    preferred_gpu: None, preferred_codec: None, width: None, height: None, fps: None,
    vram_min_mb: None, vram_max_mb: None, session_token: Some(v_tok.clone)
  )
  assert(sauth.authenticate_hello!(mut st_tok, h_viewer_ok, false, now_s).ack.ok)

  # Regression: HTTP attach rejects negative width/height and raw HTTP enforces 256 KiB body cap even without Content-Length
  r_neg = chttp.dispatch_http_request("POST", "/vm/vm-tok/attach", Some("127.0.0.1".to_string), Some("tok-sec".to_string), r#"{"rfb_addr":"127.0.0.1:5900","width":-10,"height":720}"#, mut st_tok)
  test.eq!(r_neg.status_code, 400)
  mut big_body = String.with_capacity(262_200)
  big_body << "POST /vm/vm-tok/attach HTTP/1.1\r\nHost: localhost\r\n\r\n"
  for _bi in 0...262_145
    big_body.push_byte!(65_u8)
  end
  r_big = chttp.handle_raw_http_request(big_body, Some("127.0.0.1".to_string), mut st_tok)
  test.eq!(r_big.status_code, 413)

  # Regression: force_idr must re-query latest HPRS surface (after_seq = 0) even on static desktop
  test.eq!(stx.hprs_query_after_seq(42_u64, true), 0_u64)
  test.eq!(stx.hprs_query_after_seq(42_u64, false), 42_u64)
  test.eq!(stx.hprs_query_after_seq(0_u64, false), 0_u64)
end

def main
  puts("=== InfiniGPU Host Stream Server (TCP + TLS 1.3) & Main Test Suite ===")
  test_stream_kernels_and_tls_env!
  test_stream_modular_helpers_and_rx_wake_pipe!
  test_rfc0001_clipboard_and_pipeline_conformance!
  test_stream_opcode_dispatch!
  test_live_tcp_session!
  test_live_tls13_session!
  test_concurrent_viewers_http_and_internal_listener!
  test_pre_auth_graceful_auth_ack_and_warn_logging!
  test_main_composition_and_cli!
  puts("PASS: stream_server_test")
end
