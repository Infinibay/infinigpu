# InfiniGPU Host — Concurrent TCP & TLS 1.3 Streaming Server & Full-Duplex TX Driver
# Owns:    `serve_tcp_connection*!`, `serve_tls_connection*!`, pre-auth handshakes, and zero-copy NVENC TX loop.
# Flow:    TCP/TLS accept -> pre-auth (`stream_auth`) -> full-duplex RX (`stream_rx`) + TX (HPRS/HFB0/NVENC/`sendmsg`)
# Failure: Fail-closed pre-auth; deterministic teardown (wake_fd -> pipe -> unpin HFB0 -> unbind CUDA -> close encoder/SHM).
# Debug:   INFINIGPU_DEBUG=video|net|auth; logs structured errors via `debug_trace` with 0 ns overhead when off.

module InfiniGpuHostStreamServer

import std.net as net
import std.net.tls as tls
import std.os as os
import std.os.time as time
import std.sync.mutex as sync

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages
import infinigpu_proto.debug_trace as dtrace

import hw_ffi as hw
import host_state as hstate
import telemetry_json as telem
import nvenc_ffi as nvenc
import hyperion_bridge as hyp
import hyperion_ctl as hctl
import rfb_client as rfbc
import peripheral_bridges as periph
import stream_auth as sauth
import stream_dispatch as sdisp
import viewer_pipeline as vpipe
import stream_rx as srx
import stream_tx as stx

# ============================================================================
# Pre-Auth Handshake Helpers (Shared by TCP & TLS Connection Drivers)
# ============================================================================

def parse_pre_auth_hello(hello_frame: messages.Frame, proto: StrView) -> Result[messages.AuthHello, String]
  match hello_frame.msg_type
  when frame.MsgType::AuthHello
    ()
  when other
    return Err("expected AuthHello as first #{proto} frame (got #{dtrace.msg_type_name(other)})")
  end
  hello_str = match sauth.bytes_to_utf8_string(hello_frame.payload)
  when Ok(s)  then s
  when Err(e) then return Err("invalid #{proto} AuthHello UTF-8: #{e}")
  end
  match messages.AuthHello.from_json(hello_str)
  when Ok(h)  then Ok(h)
  when Err(e) then Err("invalid AuthHello JSON: #{e}")
  end
end

def pre_auth_tcp_locked!(
  mut stream: net.TcpStream,
  peer_addr: StrView,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[(sauth.StreamSession, Option[String]), String]
  mut slot_ok = false
  shared_state.lock! do |mut st| slot_ok = st.try_acquire_connection! end
  if !slot_ok
    sauth.log_pre_auth_warn(peer_addr, "connection limit reached")
    return Err("connection limit reached")
  end
  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  hello_frame = match sauth.read_frame_tcp_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f) then f
  when Err(e)
    sauth.log_pre_auth_warn(peer_addr, "pre-auth frame read failed: #{e}")
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(e)
  end
  hello = match parse_pre_auth_hello(hello_frame, "TCP")
  when Ok(h) then h
  when Err(msg)
    sauth.log_pre_auth_warn(peer_addr, msg)
    sauth.send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  mut outcome_opt: Option[sauth.AuthOutcome] = None
  mut rfb_addr_opt: Option[String] = None
  shared_state.lock! do |mut st|
    outcome_opt = Some(sauth.authenticate_hello!(mut st, hello, dedicated_guest_listener, now_s))
    rfb_addr_opt = st.find_vm_rfb_addr(hello.vm_id)
  end
  outcome = match outcome_opt
  when Some(o) then o
  when None
    msg = "authentication internal error"
    sauth.log_pre_auth_warn(peer_addr, msg)
    sauth.send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end
  _ = sauth.write_frame_tcp!(mut stream, messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json))
  match outcome.session
  when Some(s) then Ok((s, rfb_addr_opt))
  when None
    reason = outcome.ack.error ?? "authentication rejected"
    sauth.log_pre_auth_warn(peer_addr, reason)
    shared_state.lock! do |mut st| st.release_connection! end
    Err(reason)
  end
end

def pre_auth_tls_locked!(
  mut stream: tls.TlsStream,
  peer_addr: StrView,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[(sauth.StreamSession, Option[String]), String]
  mut slot_ok = false
  shared_state.lock! do |mut st| slot_ok = st.try_acquire_connection! end
  if !slot_ok
    sauth.log_pre_auth_warn(peer_addr, "TLS connection limit reached")
    return Err("connection limit reached")
  end
  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  hello_frame = match sauth.read_frame_tls_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f) then f
  when Err(e)
    sauth.log_pre_auth_warn(peer_addr, "pre-auth TLS frame read failed: #{e}")
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(e)
  end
  hello = match parse_pre_auth_hello(hello_frame, "TLS")
  when Ok(h) then h
  when Err(msg)
    sauth.log_pre_auth_warn(peer_addr, msg)
    sauth.send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  mut outcome_opt: Option[sauth.AuthOutcome] = None
  mut rfb_addr_opt: Option[String] = None
  shared_state.lock! do |mut st|
    outcome_opt = Some(sauth.authenticate_hello!(mut st, hello, dedicated_guest_listener, now_s))
    rfb_addr_opt = st.find_vm_rfb_addr(hello.vm_id)
  end
  outcome = match outcome_opt
  when Some(o) then o
  when None
    msg = "authentication internal error"
    sauth.log_pre_auth_warn(peer_addr, msg)
    sauth.send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    shared_state.lock! do |mut st| st.release_connection! end
    return Err(msg)
  end
  _ = sauth.write_frame_tls!(mut stream, messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json))
  match outcome.session
  when Some(s) then Ok((s, rfb_addr_opt))
  when None
    reason = outcome.ack.error ?? "authentication rejected"
    sauth.log_pre_auth_warn(peer_addr, reason)
    shared_state.lock! do |mut st| st.release_connection! end
    Err(reason)
  end
end

# ============================================================================
# Public TCP & TLS 1.3 Connection Drivers (TX Loop Lives in `stream_tx.dm`)
# ============================================================================

pub def serve_tcp_connection!(
  mut stream: net.TcpStream,
  mut state: hstate.HostState,
  dedicated_guest_listener: Bool
) -> Result[String, String]
  if !state.try_acquire_connection!
    sauth.log_pre_auth_warn("tcp", "connection limit reached")
    return Err("connection limit reached")
  end
  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  hello_frame = match sauth.read_frame_tcp_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f)  then f
  when Err(e) then sauth.log_pre_auth_warn("tcp", "pre-auth frame read failed: #{e}"); state.release_connection!; return Err(e)
  end
  hello = match parse_pre_auth_hello(hello_frame, "TCP")
  when Ok(h) then h
  when Err(msg)
    sauth.log_pre_auth_warn("tcp", msg)
    sauth.send_auth_error_tcp!(mut stream, hello_frame.seq, msg)
    state.release_connection!
    return Err(msg)
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  outcome = sauth.authenticate_hello!(mut state, hello, dedicated_guest_listener, now_s)
  _ = sauth.write_frame_tcp!(mut stream, messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json))
  mut sess = match outcome.session
  when Some(s) then s
  when None
    reason = outcome.ack.error ?? "authentication rejected"
    sauth.log_pre_auth_warn("tcp", reason); state.release_connection!; return Err(reason)
  end

  match sess.client_kind
  when frame.ClientKind::Viewer
    init_frames = sdisp.build_initial_viewer_frames!(mut sess, mut state, time.now_ms.to_u64 * 1000_u64)
    for ii in 0_u64...init_frames.size
      _ = sauth.write_frame_tcp!(mut stream, init_frames[ii.to_i64])
    end
  when _ then ()
  end

  while true
    frm = match sauth.read_frame_tcp_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then break
    end
    replies = sdisp.handle_client_frame!(mut sess, mut state, frm, time.now_ms.to_u64 * 1000_u64)
    for ri in 0_u64...replies.size
      match sauth.write_frame_tcp!(mut stream, replies[ri.to_i64])
      when Ok(_)  then ()
      when Err(_) then break
      end
    end
  end

  sid = sess.session_id.clone
  _ = state.release_session!(sess.session_id)
  state.release_connection!
  Ok(sid)
end

pub def serve_tcp_connection_locked!(
  mut stream: net.TcpStream,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  serve_tcp_connection_locked_peer!(mut stream, "unknown", mut shared_state, dedicated_guest_listener)
end

def connect_viewer_media_sources!(
  vm_id_tx: StrView,
  rfb_addr_opt: Option[String],
  run_dir: StrView,
  mut ctl: hctl.HyperionCtlClient,
  mut hfb0: hyp.MappedHfb0,
  mut hau0: hyp.MappedHau0,
  mut rfb_opt: Option[rfbc.RfbTcpClient],
  mut fb_path: String,
  mut au_path: String
) -> Bool
  mut has_live_source = false
  mut ctl_sock_opt: Option[String] = None
  mut tcp_rfb_opt: Option[String] = None
  match rfb_addr_opt
  when Some(addr)
    if addr.starts_with?("hyperion:") then ctl_sock_opt = Some(addr.slice_bytes(9, addr.byte_len).to_string)
    elsif !addr.starts_with?("dbus:") then tcp_rfb_opt = Some(addr)
    end
  when None then ctl_sock_opt = Some("#{run_dir}/#{vm_id_tx}.ctl")
  end
  match ctl_sock_opt
  when Some(sock_p)
    # Try standard /dev/shm/hyperion/<vm>.{fb,audio} directly first (0.05ms, zero .ctl roundtrips);
    # only query HyperionCtl for custom SHM paths if default HFB0 was not found.
    match hyp.MappedHfb0.open_readonly(fb_path) when Ok(m) then hfb0 = take m; has_live_source = true when Err(_) then () end
    match hyp.MappedHau0.open_rw(au_path) when Ok(a) then hau0 = take a when Err(_) then () end
    match ctl.connect_in_place!(sock_p)
    when Ok(_)
      if !hfb0.active?
        match ctl.query_framebuffer_shm_path! when Ok(p) then fb_path = p when Err(_) then () end
        match ctl.query_audio_shm_path! when Ok(ap) then au_path = ap when Err(_) then () end
        match hyp.MappedHfb0.open_readonly(fb_path) when Ok(m) then hfb0 = take m; has_live_source = true when Err(_) then () end
        if !hau0.active?
          match hyp.MappedHau0.open_rw(au_path) when Ok(a) then hau0 = take a when Err(_) then () end
        end
      end
      _ = ctl.drain_incoming!
    when Err(_) then ()
    end
  when None
    match tcp_rfb_opt
    when Some(addr)
      match rfbc.RfbTcpClient.connect(addr) when Ok(r) then rfb_opt = Some(take r); has_live_source = true when Err(_) then () end
    when None then ()
    end
  end
  has_live_source
end

def run_non_viewer_tcp_loop!(
  mut stream: net.TcpStream,
  mut sess: sauth.StreamSession,
  mut shared_state: sync.Locked[hstate.HostState]
)
  while true
    frm = match sauth.read_frame_tcp_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then break
    end
    mut replies = Array[messages.Frame].new
    shared_state.lock! do |mut st|
      replies = sdisp.handle_client_frame!(mut sess, mut st, frm, time.now_ms.to_u64 * 1000_u64)
    end
    for ri in 0_u64...replies.size
      match sauth.write_frame_tcp!(mut stream, replies[ri.to_i64])
      when Ok(_)  then ()
      when Err(_) then break
      end
    end
  end
end

def run_tcp_viewer_session!(
  mut stream: net.TcpStream,
  mut sess: sauth.StreamSession,
  rfb_addr_opt: Option[String],
  mut shared_state: sync.Locked[hstate.HostState]
)
  _ = sauth.write_frame_tcp!(mut stream, sdisp.build_monitor_layout_frame!(mut sess))
  _ = sauth.write_frame_tcp!(mut stream, sdisp.build_default_cursor_frame!(mut sess))
  vm_id_tx = sess.vm_id.clone
  gpu_idx = sess.gpu_index; gpu_vendor = sess.gpu_vendor_id; gpu_rnode = sess.render_node.clone
  init_w = sess.width; init_h = sess.height
  tx_fps = sess.fps; tx_codec = sess.codec; init_kbps = sess.abr.current_kbps
  init_seq = sess.tx_seq; raw_fd = stream.fd
  dbus_dir = os.env_or("INFINIGPU_HOST_DBUS_DIR", "/tmp/infinigpu-dbus")
  fb_dir = os.env_or("INFINIBAY_HYPERION_FB_DIR", "/dev/shm/hyperion")
  run_dir = os.env_or("INFINIBAY_HYPERION_RUN_DIR", "/run/hyperion")

  mut hfb0 = hyp.MappedHfb0.empty; mut hau0 = hyp.MappedHau0.empty; mut ctl = hctl.HyperionCtlClient.empty
  mut rfb_opt: Option[rfbc.RfbTcpClient] = None
  mut fb_path = "#{fb_dir}/#{vm_id_tx}.fb"; mut au_path = "#{fb_dir}/#{vm_id_tx}.audio"
  has_live_source = connect_viewer_media_sources!(vm_id_tx, rfb_addr_opt, run_dir, mut ctl, mut hfb0, mut hau0, mut rfb_opt, mut fb_path, mut au_path)
  has_hfb0 = hfb0.active?; has_hau0 = hau0.active?; has_ctl = ctl.active?
  (wake_r, wake_w) = srx.create_wake_pipe
  shared_state.lock! do |mut st|
    if wake_w >= 0_i32 then st.register_vm_wake_fd!(vm_id_tx, wake_w) end
  end

  mut write_gate = sync.Locked[srx.TcpWriteGate].new(srx.TcpWriteGate.new(fd: raw_fd, tx_seq: init_seq))
  mut ctrl = sync.Locked[srx.ViewerSharedCtrl].new(srx.ViewerSharedCtrl.new(
    alive: true, width: init_w, height: init_h, need_idr: true,
    resize_dirty: false, req_width: init_w, req_height: init_h,
    bitrate_dirty: false, desired_bitrate_kbps: init_kbps, any_usb_active: false
  ))
  mut hau0_lock = sync.Locked[hyp.MappedHau0].new(take hau0)
  mut usb_lock = sync.Locked[periph.VmUsbRedirBridge].new(periph.VmUsbRedirBridge.create(vm_id_tx, dbus_dir))
  mut rfb_lock = sync.Locked[Option[rfbc.RfbTcpClient]].new(take rfb_opt)
  rx_owned = srx.ViewerRxOwned.new(
    raw_fd: raw_fd, wake_w: wake_w, has_hfb0: has_hfb0, has_hau0: has_hau0,
    ctl: take ctl, file_bridge: periph.VmFileShareBridge.create(vm_id_tx, dbus_dir, periph.DEFAULT_VM_SHARE_QUOTA_BYTES), sess: take sess
  )
  mut ts = stx.TxLoopState.new(
    tx_w: init_w, tx_h: init_h, last_layout_w: init_w, last_layout_h: init_h,
    frame_iv_us: sauth.viewer_frame_interval_us(tx_fps), next_frame_us: 0_u64, last_sent_ms: 0_u64,
    tx_frame_id: 0_u64, last_hprs_seq: 0_u64, tx_need_idr: true, tx_alive: true,
    encoded_this_tick: false, tx_codec: tx_codec, has_live_source: has_live_source, hprs_was_active: false
  )

  task_scope do |vscope|
    rx_task = vscope.spawn(take rx_owned) do |mut rx|
      srx.run_viewer_tcp_rx_loop!(mut rx, mut ctrl, mut write_gate, mut hau0_lock, mut usb_lock, mut rfb_lock)
    end
    _ = rx_task
    # Initialize NVENC/CUDA concurrently AFTER spawning RX so Ping->Pong is <1ms from t=0!
    mut encoder = nvenc.LiveVideoEncoder.create_for_gpu(gpu_idx, gpu_vendor, gpu_rnode, init_w, init_h, tx_fps, tx_codec, init_kbps)
    used_nvenc = encoder.using_nvenc?
    shared_state.lock! do |mut st| st.register_live_encoder!(used_nvenc) end
    _ = encoder.bind_thread_ctx!
    if hfb0.active? then _ = encoder.register_host_region!(hfb0.base_ptr, hfb0.mapped_len) end
    while ts.tx_alive
      stx.run_viewer_tx_tick!(
        mut ts, mut ctrl, mut write_gate, mut encoder, mut hfb0,
        mut hau0_lock, mut usb_lock, mut rfb_lock, mut shared_state,
        vm_id_tx, fb_path, raw_fd, wake_r, has_hau0, has_ctl
      )
    end
    ctrl.lock! do |mut c| c.alive = false end
    encoder.unregister_host_region!; encoder.unbind_thread_ctx!; encoder.close!
    shared_state.lock! do |mut st| st.unregister_live_encoder!(used_nvenc) end
  end

  # Teardown order: wake_fd -> close wake pipe -> munmap HFB0/HAU0 -> close peripherals
  shared_state.lock! do |mut st| if wake_w >= 0_i32 then st.unregister_vm_wake_fd!(wake_w) end end
  srx.close_wake_pipe!(wake_r, wake_w)
  hfb0.close!
  hau0_lock.lock! do |mut au| au.close! end
  usb_lock.lock! do |mut ub| ub.close_all! end
  rfb_lock.lock! do |mut r| r = None end
end

pub def serve_tcp_connection_locked_peer!(
  mut stream: net.TcpStream,
  peer_addr: StrView,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  (sess0, rfb_addr_opt) = match pre_auth_tcp_locked!(mut stream, peer_addr, mut shared_state, dedicated_guest_listener)
  when Ok(pair) then pair
  when Err(e)   then return Err(e)
  end
  mut sess = take sess0
  sid = sess.session_id.clone
  match sess.client_kind
  when frame.ClientKind::Viewer
    run_tcp_viewer_session!(mut stream, mut sess, rfb_addr_opt, mut shared_state)
  when _
    run_non_viewer_tcp_loop!(mut stream, mut sess, mut shared_state)
  end
  shared_state.lock! do |mut st|
    _ = st.release_session!(sid)
    st.release_connection!
  end
  Ok(sid)
end

pub def serve_tls_connection_locked!(
  mut stream: tls.TlsStream,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  serve_tls_connection_locked_peer!(mut stream, "unknown", mut shared_state, dedicated_guest_listener)
end

def run_tls_viewer_session!(
  mut stream: tls.TlsStream,
  mut sess: sauth.StreamSession,
  rfb_addr_opt: Option[String],
  mut shared_state: sync.Locked[hstate.HostState]
)
  _ = sauth.write_frame_tls!(mut stream, sdisp.build_monitor_layout_frame!(mut sess))
  _ = sauth.write_frame_tls!(mut stream, sdisp.build_default_cursor_frame!(mut sess))
  mut pipe = vpipe.ViewerLivePipeline.create_for_gpu(
    sess.vm_id, sess.gpu_index, sess.gpu_vendor_id, sess.render_node, sess.width, sess.height, sess.fps, sess.codec, sess.abr.current_kbps, rfb_addr_opt
  )
  used_nvenc = pipe.using_nvenc?
  shared_state.lock! do |mut st| st.register_live_encoder!(used_nvenc) end

  frame_iv_us = sauth.viewer_frame_interval_us(sess.fps)
  mut next_frame_us: UInt64 = 0_u64
  mut alive = true
  while alive
    alive = vpipe.drain_viewer_incoming_tls!(mut stream, mut pipe, mut sess, mut shared_state, 0_i32)
    break if !alive
    now_mono_us = (time.monotonic_ns / 1000).to_u64
    now_ms = time.now_ms.to_u64
    now_us = now_ms * 1000_u64
    mut encoded_this_tick = false
    force_idr = pipe.needs_idr? || sess.frame_id == 0_u64
    mut hprs_lease_active = false
    mut hprs_opt: Option[telem.HprsLatestPresent] = None
    shared_state.lock! do |st|
      hprs_lease_active = st.hprs_present_lease_active?(sess.vm_id, now_ms)
      hprs_opt = st.latest_hprs_present(sess.vm_id, pipe.last_hprs_seq)
    end
    has_new_hprs = hprs_opt.some?
    hfb0_new = !hprs_lease_active && pipe.has_new_hfb0_frame?
    if force_idr || stx.tx_frame_due?(now_mono_us, next_frame_us, frame_iv_us, has_new_hprs || hfb0_new)
      unsent = hw.socket_unsent_bytes(stream.fd) ?? 0_u64
      mut encoded_opt: Option[vpipe.EncodedLiveFrame] = None
      mut encoded_from_hprs = false
      if !sauth.should_skip_frame_backpressure?(unsent, force_idr)
        match hprs_opt
        when Some(hp)
          encoded_opt = pipe.try_capture_hprs_live!(mut sess, hp, now_us, now_ms, force_idr)
          encoded_from_hprs = encoded_opt.some?
        when None then ()
        end
      end
      if encoded_opt.none? && !hprs_lease_active
        encoded_opt = pipe.capture_and_encode_live!(mut sess, now_us, unsent)
      end
      match encoded_opt
      when Some(ef)
        encoded_this_tick = true
        next_frame_us = stx.advance_next_frame_us(next_frame_us, now_mono_us, frame_iv_us)
        shared_state.lock! do |mut st|
          st.encoder_stats.record_frame!(ef.encode_us, ef.data.size)
          if encoded_from_hprs then st.helios_present.last_encode_us = ef.encode_us end
          if ef.got_live then st.mark_bridge_frame!(sess.vm_id, ef.width, ef.height) end
        end
        if ef.width != pipe.last_layout_w || ef.height != pipe.last_layout_h
          pipe.last_layout_w = ef.width; pipe.last_layout_h = ef.height
          _ = sauth.write_frame_tls!(mut stream, sdisp.build_monitor_layout_frame!(mut sess))
        end
        alive = sauth.write_video_frame_tls!(
          mut stream, sess.next_seq!, ef.frame_id, ef.timestamp_us, ef.encode_us,
          ef.width, ef.height, sess.codec, ef.is_keyframe, ef.data.as_bytes
        ).ok?
      when None then ()
      end
    end
    if alive
      match pipe.poll_cursor_frame!(mut sess)
      when Some(cfrm) then alive = sauth.write_frame_tls!(mut stream, cfrm).ok?
      when None       then ()
      end
    end
    if alive then alive = vpipe.drain_viewer_incoming_tls!(mut stream, mut pipe, mut sess, mut shared_state, 0_i32) end
    if alive
      match pipe.poll_audio_frame!(mut sess, now_us)
      when Some(afrm) then alive = sauth.write_frame_tls!(mut stream, afrm).ok?
      when None       then ()
      end
    end
    if alive
      usb_frames = pipe.poll_usb_frames!(mut sess)
      for ui in 0_u64...usb_frames.size
        break if !alive
        alive = sauth.write_frame_tls!(mut stream, usb_frames[ui.to_i64]).ok?
      end
    end
    break if !alive
    cur_us = (time.monotonic_ns / 1000).to_u64
    want_usb = sess.active_usb_slots[0] || sess.active_usb_slots[1] || sess.active_usb_slots[2] || sess.active_usb_slots[3]
    has_pending = pipe.needs_idr? || (!hprs_lease_active && pipe.has_new_hfb0_frame?)
    raw_w = stx.tx_pacing_wait_ms(cur_us, next_frame_us, encoded_this_tick, pipe.has_hau0?, want_usb, pipe.ctl_active?, has_pending)
    wait_ms = if raw_w > 4_u64 then 4_i32 else raw_w.to_i32 end
    alive = vpipe.drain_viewer_incoming_tls!(mut stream, mut pipe, mut sess, mut shared_state, wait_ms)
  end
  pipe.close!
  shared_state.lock! do |mut st| st.unregister_live_encoder!(used_nvenc) end
end

pub def serve_tls_connection_locked_peer!(
  mut stream: tls.TlsStream,
  peer_addr: StrView,
  mut shared_state: sync.Locked[hstate.HostState],
  dedicated_guest_listener: Bool
) -> Result[String, String]
  (sess0, rfb_addr_opt) = match pre_auth_tls_locked!(mut stream, peer_addr, mut shared_state, dedicated_guest_listener)
  when Ok(pair) then pair
  when Err(e)   then return Err(e)
  end
  mut sess = take sess0

  match sess.client_kind
  when frame.ClientKind::Viewer
    run_tls_viewer_session!(mut stream, mut sess, rfb_addr_opt, mut shared_state)
  when _
    while true
      frm = match sauth.read_frame_tls_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
      when Ok(f)  then f
      when Err(_) then break
      end
      mut replies = Array[messages.Frame].new
      shared_state.lock! do |mut st|
        replies = sdisp.handle_client_frame!(mut sess, mut st, frm, time.now_ms.to_u64 * 1000_u64)
      end
      for ri in 0_u64...replies.size
        match sauth.write_frame_tls!(mut stream, replies[ri.to_i64])
        when Ok(_)  then ()
        when Err(_) then break
        end
      end
    end
  end

  sid = sess.session_id.clone
  shared_state.lock! do |mut st|
    _ = st.release_session!(sess.session_id)
    st.release_connection!
  end
  Ok(sid)
end

pub def serve_tls_connection!(
  mut stream: tls.TlsStream,
  mut state: hstate.HostState,
  dedicated_guest_listener: Bool
) -> Result[String, String]
  if !state.try_acquire_connection!
    sauth.log_pre_auth_warn("tls", "connection limit reached")
    return Err("connection limit reached")
  end
  _ = hw.tune_viewer_socket!(stream.fd)
  _ = stream.set_timeouts!(10000, 10000)

  hello_frame = match sauth.read_frame_tls_limited!(mut stream, frame.PRE_AUTH_MAX_PAYLOAD_LEN)
  when Ok(f)  then f
  when Err(e) then sauth.log_pre_auth_warn("tls", "pre-auth TLS frame read failed: #{e}"); state.release_connection!; return Err(e)
  end
  hello = match parse_pre_auth_hello(hello_frame, "TLS")
  when Ok(h) then h
  when Err(msg)
    sauth.log_pre_auth_warn("tls", msg)
    sauth.send_auth_error_tls!(mut stream, hello_frame.seq, msg)
    state.release_connection!
    return Err(msg)
  end

  now_s = time.now_ms.to_u64 / 1000_u64
  outcome = sauth.authenticate_hello!(mut state, hello, dedicated_guest_listener, now_s)
  _ = sauth.write_frame_tls!(mut stream, messages.Frame.from_json_str(frame.MsgType::AuthAck, hello_frame.seq, outcome.ack.to_json))
  mut sess = match outcome.session
  when Some(s) then s
  when None
    reason = outcome.ack.error ?? "authentication rejected"
    sauth.log_pre_auth_warn("tls", reason); state.release_connection!; return Err(reason)
  end

  match sess.client_kind
  when frame.ClientKind::Viewer
    init_frames = sdisp.build_initial_viewer_frames!(mut sess, mut state, time.now_ms.to_u64 * 1000_u64)
    for ii in 0_u64...init_frames.size
      _ = sauth.write_frame_tls!(mut stream, init_frames[ii.to_i64])
    end
  when _ then ()
  end

  while true
    frm = match sauth.read_frame_tls_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
    when Ok(f)  then f
    when Err(_) then break
    end
    replies = sdisp.handle_client_frame!(mut sess, mut state, frm, time.now_ms.to_u64 * 1000_u64)
    for ri in 0_u64...replies.size
      match sauth.write_frame_tls!(mut stream, replies[ri.to_i64])
      when Ok(_)  then ()
      when Err(_) then break
      end
    end
  end

  sid = sess.session_id.clone
  _ = state.release_session!(sess.session_id)
  state.release_connection!
  Ok(sid)
end
