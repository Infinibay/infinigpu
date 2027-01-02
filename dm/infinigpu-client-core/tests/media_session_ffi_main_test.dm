# Unit & Live Loopback Wire Tests for `media_devices.dm` (27/27), `session_controller.dm` (19/19),
# `ffi_exports.dm` (29/29) & `main.dm` (7/7)

module MediaSessionFfiMainTest

import std.test as test
import std.net as net
import std.sync.atomic as atomic

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages

import src.video_decoder as vdec
import src.media_devices as mdev
import src.session_controller as sctl
import src.ffi_exports as ffi_exp
import src.main as cmain

def bytes_to_str(arr: Array[UInt8]) -> String
  mut s = String.with_capacity(arr.size.to_i64)
  mut i: Size = 0_u64
  while i < arr.size
    s.push_byte!(arr[i.to_i64])
    i += 1_u64
  end
  s
end

def test_media_devices_audio_cursor_file_usb!
  # Audio channel-aligned SPSC playout ring math
  test.eq!(mdev.audio_align_down(1025_u64, 2_u64), 1024_u64)
  test.eq!(mdev.audio_align_down(1025_u64, 4_u64), 1024_u64)
  test.eq!(mdev.audio_ms_to_samples(48_000_u32, 2_u8, 24_u64), 2_304_u64)

  mut aud = mdev.AudioPlayoutController.create(48_000_u32, 2_u8)
  test.eq!(aud.prebuffering, 1_u8)
  # While prebuffering, pop returns 0
  test.eq!(aud.pop_samples!(512_u64), 0_u64)
  # Push below prebuffer threshold -> stays prebuffering
  test.eq!(aud.push_samples!(1001_u64), 1000_u64) # aligned to stereo!
  test.eq!(aud.prebuffering, 1_u8)
  # Push past 24 ms (2304 samples) -> exits prebuffering
  test.eq!(aud.push_samples!(2000_u64), 2000_u64)
  test.eq!(aud.prebuffering, 0_u8)
  # Pop normal frame
  test.eq!(aud.pop_samples!(1000_u64), 1000_u64)
  test.eq!(aud.ring_len, 2000_u64)
  # Push past max_samples (70 ms = 6720) -> trim_overrun! brings back to target (36 ms = 3456)
  _ = aud.push_samples!(8000_u64)
  trimmed = aud.trim_overrun!
  assert(trimmed > 0_u64)
  assert(aud.ring_len <= aud.max_samples)
  # Pop more than available -> underrun triggers prebuffering + 64-sample fade
  _ = aud.pop_samples!(50_000_u64)
  test.eq!(aud.prebuffering, 1_u8)
  test.eq!(aud.fade_remaining, 64_u32)
  test.eq!(aud.underrun_count, 1_u64)
  aud.reset!
  test.eq!(aud.ring_len, 0_u64)
  test.eq!(aud.fade_remaining, 0_u32)

  # Cursor surface validator
  c_ok = mdev.validate_cursor_surface(16_u16, 16_u16, 99_u16, 99_u16, 1024_u64)
  test.eq!(c_ok.valid, 1_u8)
  test.eq!(c_ok.clamped_hot_x, 15_u16)
  test.eq!(c_ok.clamped_hot_y, 15_u16)
  c_bad = mdev.validate_cursor_surface(300_u16, 16_u16, 0_u16, 0_u16, 19_200_u64)
  test.eq!(c_bad.valid, 0_u8)

  # File-transfer chunking, budget, path-safety & tracker
  test.eq!(mdev.file_next_chunk_len(0_u64, 100_000_u64), 65_536_u64)
  test.eq!(mdev.file_next_chunk_len(65_536_u64, 100_000_u64), 34_464_u64)
  test.eq!(mdev.file_next_chunk_len(100_000_u64, 100_000_u64), 0_u64)
  test.eq!(mdev.file_progress_pct(50_000_u64, 100_000_u64), 50_u64)
  test.eq!(mdev.file_progress_pct(0_u64, 0_u64), 100_u64)
  assert(mdev.file_share_budget_ok?(500_u64, 536_870_912_u64))
  assert(!mdev.file_share_budget_ok?(501_u64, 100_u64))
  assert(mdev.file_should_emit_progress?(100_u64, 10_u64, 10_u64, 100_u64, 1000_u64))
  assert(!mdev.file_should_emit_progress?(50_u64, 10_u64, 10_u64, 100_u64, 1000_u64))
  assert(mdev.file_rel_path_safe_bytes?("docs/a.txt".as_bytes))
  assert(!mdev.file_rel_path_safe_bytes?("../etc/passwd".as_bytes))
  assert(!mdev.file_rel_path_safe_bytes?("/etc/passwd".as_bytes))

  mut fx = mdev.FileTransferTracker.idle
  fx.begin!(7_u32, 100_000_u64, 1000_u64)
  assert(fx.advance_chunk!(65_536_u64, 1050_u64))
  test.eq!(fx.bytes_sent, 65_536_u64)
  fx.finish!
  test.eq!(fx.active, 0_u8)
  fx.begin!(8_u32, 100_000_u64, 2000_u64)
  fx.cancel!
  test.eq!(fx.cancelled, 1_u8)

  # USB redirection 4-slot session state machine & 8 MiB lossless overflow auto-detach
  assert(mdev.usb_rx_can_enqueue?(4096_u64, 4096_u64))
  assert(!mdev.usb_rx_can_enqueue?(8_388_608_u64, 1_u64))
  mut usb = mdev.UsbRedirSessionState.empty
  test.eq!(usb.active_count, 0_u8)
  test.eq!(usb.find_free_slot, 0_i32)
  test.eq!(usb.attach_slot!(0_u8, 0x045E_u16, 0x02EA_u16), mdev.USB_STATUS_OK)
  test.eq!(usb.attach_slot!(0_u8, 0x045E_u16, 0x02EA_u16), mdev.USB_STATUS_SLOT_IN_USE)
  test.eq!(usb.active_count, 1_u8)
  test.eq!(usb.push_rx_bytes!(0_u8, 4096_u64), mdev.USB_STATUS_OK)
  test.eq!(usb.consume_rx_bytes!(0_u8, 1024_u64), 1024_u64)
  # Overflow > 8 MiB auto-detaches slot cleanly
  test.eq!(usb.push_rx_bytes!(0_u8, 9_000_000_u64), mdev.USB_STATUS_OVERFLOW_DETACHED)
  test.eq!(usb.active_count, 0_u8)
  test.eq!(usb.overflow_detaches, 1_u64)
  test.eq!(usb.attach_slot!(1_u8, 0x1234_u16, 0x5678_u16), mdev.USB_STATUS_OK)
  test.eq!(usb.detach_slot!(1_u8), mdev.USB_STATUS_OK)
  test.eq!(usb.attach_slot!(2_u8, 0x1111_u16, 0x2222_u16), mdev.USB_STATUS_OK)
  usb.detach_all!
  test.eq!(usb.active_count, 0_u8)
end

def test_session_controller_and_live_tcp_wire!
  # Fail-closed TLS & auto-reconnect policy
  assert(sctl.client_requires_tls?(false, true))
  assert(sctl.client_requires_tls?(true, false))
  assert(!sctl.client_requires_tls?(true, true))
  assert(sctl.should_auto_reconnect?(true, true))
  assert(!sctl.should_auto_reconnect?(false, true))

  # VID:PID parser
  match sctl.parse_vid_pid("0x045e:0x02ea")
  when Ok((vid, pid))
    test.eq!(vid, 0x045E_u16)
    test.eq!(pid, 0x02EA_u16)
  when Err(_)
    assert(false)
  end
  assert(sctl.parse_vid_pid("bad").err?)

  # ConnectionFile JSON & 1-click URI planner (including fail-closed validation)
  cf_json = r#"{"version":1,"type":"infinigpu-connect","host":"127.0.0.1","port":9443,"vm_id":"vm-cf","ticket":"tk-123"}"#
  match sctl.ClientConnectionPlan.from_connection_file_json(cf_json, true)
  when Ok(p)
    test.eq!(p.vm_id, "vm-cf")
    assert(!p.use_tls)
  when Err(_)
    assert(false)
  end
  assert(sctl.ClientConnectionPlan.from_connection_file_json(r#"{"version":2,"type":"infinigpu-connect","host":"127.0.0.1","port":9443,"vm_id":"vm-cf","ticket":"tk-123"}"#, true).err?)
  assert(sctl.ClientConnectionPlan.from_connection_file_json(r#"{"version":1,"type":"infinigpu-connect","host":"-bad","port":9443,"vm_id":"vm-cf","ticket":"tk-123"}"#, true).err?)
  assert(sctl.ClientConnectionPlan.from_connection_file_json(r#"{"version":1,"type":"infinigpu-connect","host":"127.0.0.1","port":9443,"vm_id":"../escape","ticket":"tk-123"}"#, true).err?)
  assert(sctl.ClientConnectionPlan.from_connection_file_json(r#"{"version":1,"type":"infinigpu-connect","server_url":"https://app.example.com"}"#, true).err?)

  # Validate video packet helper
  good_pkt = messages.VideoFramePacket.new(
    frame_id: 1_u64, timestamp_us: 1000_u64, encode_us: 200_u32, width: 640_u16, height: 480_u16,
    codec: frame.VideoCodec::H264, is_keyframe: true,
    data: [0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x42_u8]
  )
  assert(sctl.validate_video_frame_packet(good_pkt).ok?)

  # Live loopback TCP client <-> mock server wire exchange!
  listener = match net.TcpListener.bind("127.0.0.1", 0)
  when Ok(l)  then l
  when Err(_) then assert(false); return
  end
  port = match listener.local_port
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end

  uri = "infinibay://connect?host=127.0.0.1&port=#{port}&vm=vm-live&ticket=tk-live"
  plan = match sctl.ClientConnectionPlan.from_uri(uri, true, frame.VideoCodec::H264, 640_u16, 480_u16, 60_u16)
  when Ok(p)  then p
  when Err(_) then assert(false); return
  end
  mut ctrl = sctl.ClientSessionController.create(plan, vdec.HWDEC_MODE_OFF, 1000_u64)

  mut server_got_hello = atomic.AtomicI64.new(0)
  mut server_got_fb = atomic.AtomicI64.new(0)

  task_scope do |scope|
    scope.spawn do
      match listener.accept!
      when Ok((conn, _peer))
        mut sc = take conn
        match sctl.client_read_frame_tcp!(mut sc)
        when Ok(f_hello)
          if frame.msg_type_to_u8(f_hello.msg_type) == frame.MSG_AUTH_HELLO
            server_got_hello.store!(1)
          end
          ack = messages.AuthAck.new(
            ok: true, session_id: "sess-live".to_string, gpu_index: 0_u32, gpu_name: "RTX A5000".to_string,
            render_node: "/dev/dri/renderD128".to_string, vram_quota_mb: 8192_u64, vram_min_mb: 2048_u64,
            vram_max_mb: 8192_u64, vram_current_mb: 2048_u64, codec: frame.VideoCodec::H264,
            width: 640_u16, height: 480_u16, fps: 60_u16, error: None, session_token: Some("tok-r1".to_string)
          )
          _ = sctl.client_write_frame_tcp!(mut sc, messages.Frame.from_json_str(frame.MsgType::AuthAck, f_hello.seq, ack.to_json))
          # Push 1 IDR video frame
          _ = sctl.client_write_frame_tcp!(mut sc, messages.Frame.create(frame.MsgType::VideoFrame, 2_u32, good_pkt.encode))
          # Read Ping -> reply Pong
          match sctl.client_read_frame_tcp!(mut sc)
          when Ok(f_ping)
            match messages.PingPong.from_json(bytes_to_str(f_ping.payload))
            when Ok(pp)
              pong = messages.PingPong.new(client_ts_us: pp.client_ts_us, server_ts_us: pp.client_ts_us + 2500_u64)
              _ = sctl.client_write_frame_tcp!(mut sc, messages.Frame.from_json_str(frame.MsgType::Pong, f_ping.seq, pong.to_json))
            when Err(_) then ()
            end
          when Err(_) then ()
          end
          # Read BitrateFeedback
          match sctl.client_read_frame_tcp!(mut sc)
          when Ok(f_fb)
            if frame.msg_type_to_u8(f_fb.msg_type) == frame.MSG_BITRATE_FEEDBACK
              server_got_fb.store!(1)
            end
          when Err(_) then ()
          end
        when Err(_) then ()
        end
        sc.close!
      when Err(_) then ()
      end
    end

    mut sock = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c)  then c
    when Err(_) then assert(false); return
    end
    _ = sctl.client_write_frame_tcp!(mut sock, ctrl.build_auth_hello_frame!)
    f_ack = match sctl.client_read_frame_tcp!(mut sock)
    when Ok(f)  then f
    when Err(_) then assert(false); return
    end
    ack = match messages.AuthAck.from_json(bytes_to_str(f_ack.payload))
    when Ok(a)  then a
    when Err(_) then assert(false); return
    end
    assert(ctrl.on_auth_ack!(ack).ok?)

    f_vid = match sctl.client_read_frame_tcp!(mut sock)
    when Ok(f)  then f
    when Err(_) then assert(false); return
    end
    vpkt = match messages.VideoFramePacket.decode(f_vid.payload.as_bytes)
    when Ok(v)  then v
    when Err(_) then assert(false); return
    end
    test.eq!(ctrl.on_video_frame!(vpkt, 2000_u64, 0_u32), vdec.PACKET_ACTION_DECODE)

    _ = sctl.client_write_frame_tcp!(mut sock, ctrl.build_ping_frame!(10_000_u64))
    f_pong = match sctl.client_read_frame_tcp!(mut sock)
    when Ok(f)  then f
    when Err(_) then assert(false); return
    end
    pong = match messages.PingPong.from_json(bytes_to_str(f_pong.payload))
    when Ok(p)  then p
    when Err(_) then assert(false); return
    end
    test.eq!(ctrl.on_pong!(pong, 15_000_u64), 5_000_u64)

    match ctrl.poll_bitrate_feedback_frame!(2000_u64, 0_u64)
    when Some(fb_f)
      _ = sctl.client_write_frame_tcp!(mut sock, fb_f)
    when None
      assert(false)
    end
    sock.close!
  end

  test.eq!(server_got_hello.load, 1)
  test.eq!(server_got_fb.load, 1)
  assert(ctrl.reconnect_token.some?)

  # Monitor layout, cursor shape & disconnect backoff
  mut mons = Array[messages.MonitorInfo].new
  mons.push!(messages.MonitorInfo.new(id: 0_u8, name: "M0".to_string, width: 1920_u16, height: 1080_u16, x: 0_i32, y: 0_i32, primary: true))
  mons.push!(messages.MonitorInfo.new(id: 1_u8, name: "M1".to_string, width: 1920_u16, height: 1080_u16, x: 1920_i32, y: 0_i32, primary: false))
  test.eq!(ctrl.on_monitor_layout!(messages.MonitorLayoutMsg.new(monitors: mons)), 0_u8)

  cur = messages.CursorShapePacket.new(width: 1_u16, height: 1_u16, hotspot_x: 5_u16, hotspot_y: 5_u16, visible: true, rgba: [255_u8, 255_u8, 255_u8, 255_u8])
  assert(ctrl.on_cursor_shape!(cur))
  test.eq!(ctrl.last_cursor_hot_x, 0_u16)
  test.eq!(ctrl.next_seq!, 4_u32)
  assert(ctrl.on_disconnect!("eof", true).some?)
  assert(ctrl.on_disconnect!("auth rejected", false).none?)
end

def test_ffi_exports_and_main!
  # Direct test of all 29 C-ABI exported functions in `ffi_exports.dm`
  test.eq!(ffi_exp.igpu_client_abi_version, 0x0001_0000_u32)
  test.eq!(ffi_exp.igpu_client_is_valid_video_dims(1920_u16, 1080_u16), 1_u8)
  test.eq!(ffi_exp.igpu_client_is_valid_video_dims(0_u16, 1080_u16), 0_u8)
  test.eq!(ffi_exp.igpu_client_raw_bgra_bytes(1920_u16, 1080_u16), 8_294_400_u64)
  test.eq!(ffi_exp.igpu_client_select_decoder_backend(0_u8, 0_u8, 1_u8, 1_u8, 1_u8, 1_u8), 1_u8)
  test.eq!(ffi_exp.igpu_client_select_decoder_backend(0_u8, 2_u8, 1_u8, 1_u8, 1_u8, 1_u8), 2_u8)
  test.eq!(ffi_exp.igpu_client_jitter_ewma_step(0_u64, 16_000_u64), 1_000_u64)
  test.eq!(ffi_exp.igpu_client_nv12_full_bt709_bgra(255_u8, 128_u8, 128_u8), 0xFFFF_FFFF_u32)

  annex: Array[UInt8] = [0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x42_u8]
  test.eq!(ffi_exp.igpu_client_has_valid_annex_b(annex.as_ptr, 6_u64), 1_u8)
  test.eq!(ffi_exp.igpu_client_has_valid_annex_b(Ffi.null, 6_u64), 0_u8)

  test.eq!(ffi_exp.igpu_client_ewma_u64(8000_u64, 16000_u64, 10_000_000_u64, 1_u8), 9000_u64)
  test.eq!(ffi_exp.igpu_client_next_backoff_ms(250_u64), 500_u64)
  test.eq!(ffi_exp.igpu_client_compute_fps_x10(60_u64, 1000_u64), 600_u64)
  test.eq!(ffi_exp.igpu_client_compute_bitrate_kbps(1_250_000_u64, 1000_u64), 10_000_u64)

  test.eq!(ffi_exp.igpu_client_clamp_even_width(1921_u32), 1920_u32)
  test.eq!(ffi_exp.igpu_client_clamp_even_height(1081_u32), 1080_u32)
  test.eq!(ffi_exp.igpu_client_normalize_coord(960_i32, 1920_u32, 1920_u16), 960_u64)
  test.eq!(ffi_exp.igpu_client_clamp_mouse_delta(99_999_i32), 32_767_i32)
  test.eq!(ffi_exp.igpu_client_clamp_wheel_delta(9_999_i16), 1_200_i16)
  test.eq!(ffi_exp.igpu_client_clamp_stylus_pressure_q15(99_999_i32), 32_767_i32)
  test.eq!(ffi_exp.igpu_client_clamp_stylus_tilt_q15(-99_999_i32), -32_767_i32)
  test.eq!(ffi_exp.igpu_client_adaptive_mouse_interval_us(101_i32, 100_i32, 1_u8, 1_u8, 100_i32, 100_i32), 2_000_u64)
  test.eq!(ffi_exp.igpu_client_clamp_monitor_id(9_u8, 4_u8), 0_u8)

  test.eq!(ffi_exp.igpu_client_audio_align_down(1025_u64, 2_u64), 1024_u64)
  test.eq!(ffi_exp.igpu_client_audio_ms_to_samples(48_000_u32, 2_u8, 24_u64), 2_304_u64)
  mut hx: FixedArray[UInt16, 1] = FixedArray.filled(0_u16)
  mut hy: FixedArray[UInt16, 1] = FixedArray.filled(0_u16)
  test.eq!(ffi_exp.igpu_client_validate_cursor(16_u16, 16_u16, 99_u16, 99_u16, 1024_u64, hx.as_mut_ptr, hy.as_mut_ptr), 1_u8)
  test.eq!(hx[0], 15_u16)
  test.eq!(hy[0], 15_u16)
  test.eq!(ffi_exp.igpu_client_file_next_chunk_len(0_u64, 100_000_u64), 65_536_u64)
  test.eq!(ffi_exp.igpu_client_file_progress_pct(50_u64, 100_u64), 50_u64)
  test.eq!(ffi_exp.igpu_client_file_share_budget_ok(500_u64, 1000_u64), 1_u8)
  test.eq!(ffi_exp.igpu_client_file_should_emit_progress(100_u64, 5_u64, 5_u64, 10_u64, 100_u64), 1_u8)

  good_path: Array[UInt8] = [97_u8, 47_u8, 98_u8, 46_u8, 99_u8] # "a/b.c"
  bad_path: Array[UInt8] = [46_u8, 46_u8, 47_u8, 97_u8]        # "../a"
  test.eq!(ffi_exp.igpu_client_file_rel_path_safe(good_path.as_ptr, 5_u64), 1_u8)
  test.eq!(ffi_exp.igpu_client_file_rel_path_safe(bad_path.as_ptr, 4_u64), 0_u8)
  test.eq!(ffi_exp.igpu_client_usb_rx_can_enqueue(8_388_608_u64, 1_u64), 0_u8)

  # Direct test of all 9 `main.dm` pub defs + new verified loop kernels
  test.eq!(cmain.client_decoder_and_surface_policy(1920_u16, 1080_u16, false), 8_294_400_u64)
  test.eq!(cmain.client_transport_security_and_backoff(false, false, true, true, 250_u64), 500_u64)
  test.eq!(cmain.client_input_pipeline_bounded(960_i32, 1920_u32, 1920_u16, true), 960_u64)
  test.eq!(cmain.client_file_chunk_transfer_completes(200_000_u64, 16_u64), 200_000_u64)
  test.eq!(cmain.client_backoff_converges(8_u32), 5_000_u64)
  assert(cmain.client_media_and_abi_sound(1025_u64, 0_u64, 4096_u64))
  assert(vdec.jitter_ewma_window(0_u64, 20_000_u64, 8_u32) <= 1_000_000_u64)
  assert(cmain.client_jitter_window_bounded(0_u64, 20_000_u64, 8_u32) <= 1_000_000_u64)
  mut zhdr: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  zhdr[3] = 1_u8
  assert(vdec.fixed16_all_zero_prefix?(zhdr, 3))
  assert(!vdec.fixed16_all_zero_prefix?(zhdr, 4))
  mut idle_usb: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  assert(cmain.client_usb_slots_all_idle?(idle_usb))
  idle_usb[2] = 1_u8
  assert(!cmain.client_usb_slots_all_idle?(idle_usb))
  match cmain.run_self_test
  when Ok(s)  then assert(s.contains?("self-test PASS"))
  when Err(_) then assert(false)
  end
end

def main
  puts("=== InfiniGPU Client Core Media, Session, C-ABI & Main Test Suite ===")
  test_media_devices_audio_cursor_file_usb!
  test_session_controller_and_live_tcp_wire!
  test_ffi_exports_and_main!
  puts("PASS: media_session_ffi_main_test")
end
