# InfiniGPU Host — Concurrent TCP & TLS 1.3 Streaming Server & Full-Duplex TX Driver
# Owns:    `serve_tcp_connection*!`, `serve_tls_connection*!`, pre-auth handshakes, and zero-copy NVENC TX loop.
# Flow:    TCP/TLS accept -> pre-auth (`stream_auth`) -> full-duplex RX (`stream_rx`) + TX (HPRS/HFB0/NVENC/`sendmsg`)
# Failure: Fail-closed pre-auth; deterministic teardown (wake_fd -> pipe -> unpin HFB0 -> unbind CUDA -> close encoder/SHM).
# Debug:   INFINIGPU_DEBUG=video|net|auth; logs structured errors via `debug_trace` with 0 ns overhead when off.

module InfiniGpuHostStreamServer

import std.net as net
import std.net.tls as tls
import std.os as os
import std.os.sys as sys
import std.os.time as time
import std.sync.mutex as sync

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages
import infinigpu_proto.debug_trace as dtrace

import abr_arbiter as abr_arb
import hw_ffi as hw
import host_state as hstate
import telemetry_json as telem
import nvenc_cuda_interop as interop
import nvenc_ffi as nvenc
import hyperion_bridge as hyp
import hyperion_ctl as hctl
import rfb_client as rfbc
import peripheral_bridges as periph
import stream_auth as sauth
import stream_dispatch as sdisp
import viewer_pipeline as vpipe
import stream_rx as srx

struct TxLoopState
  tx_w: UInt16
  tx_h: UInt16
  last_layout_w: UInt16
  last_layout_h: UInt16
  frame_iv_us: UInt64
  next_frame_us: UInt64
  last_sent_ms: UInt64
  tx_frame_id: UInt64
  last_hprs_seq: UInt64
  tx_need_idr: Bool
  tx_alive: Bool
  encoded_this_tick: Bool
  tx_codec: frame.VideoCodec
  has_live_source: Bool
end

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
# Full-Duplex TCP Viewer TX Helpers (Zero-Copy HPRS / HFB0 -> NVENC -> sendmsg)
# ============================================================================

def emit_layout_and_locked_bs!(
  mut ts: TxLoopState,
  mut ctrl: sync.Locked[srx.ViewerSharedCtrl],
  mut write_gate: sync.Locked[srx.TcpWriteGate],
  mut encoder: nvenc.LiveVideoEncoder,
  mut shared_state: sync.Locked[hstate.HostState],
  vm_id: StrView,
  fw: UInt16,
  fh: UInt16,
  now_mono_us: UInt64,
  now_ms: UInt64,
  now_us: UInt64,
  locked: interop.LockedNvencBitstream,
  is_hprs: Bool
) -> Bool
  ts.tx_need_idr = false
  ts.last_sent_ms = now_ms
  ts.tx_frame_id += 1_u64
  ts.encoded_this_tick = true
  ts.next_frame_us = now_mono_us + ts.frame_iv_us
  if fw != ts.last_layout_w || fh != ts.last_layout_h
    ts.last_layout_w = fw
    ts.last_layout_h = fh
    ctrl.lock! do |mut c| c.width = fw; c.height = fh end
    mut layout_ok = true
    write_gate.lock! do |mut wg|
      layout_ok = sauth.send_frame_fd!(wg.fd, sdisp.build_monitor_layout_for_size(wg.next_seq!, fw, fh)).ok?
    end
    if !layout_ok
      encoder.unlock_bitstream!(locked.slot)
      ts.tx_alive = false
      return false
    end
  end
  mut send_ok = true
  write_gate.lock! do |mut wg|
    send_ok = sauth.send_video_frame_iov_fd!(
      wg.fd, wg.next_seq!, ts.tx_frame_id, now_us, locked.encode_us, fw, fh,
      ts.tx_codec, locked.is_keyframe, locked.bs_ptr, locked.bs_len
    ).ok?
  end
  encoder.unlock_bitstream!(locked.slot)
  shared_state.lock! do |mut st|
    st.encoder_stats.record_frame!(locked.encode_us, locked.bs_len)
    if is_hprs then st.helios_present.last_encode_us = locked.encode_us end
    st.mark_bridge_frame!(vm_id, fw, fh)
  end
  if !send_ok then ts.tx_alive = false end
  send_ok
end

def try_tx_hprs_frame!(
  mut ts: TxLoopState,
  mut ctrl: sync.Locked[srx.ViewerSharedCtrl],
  mut write_gate: sync.Locked[srx.TcpWriteGate],
  mut encoder: nvenc.LiveVideoEncoder,
  mut shared_state: sync.Locked[hstate.HostState],
  vm_id: StrView,
  force_idr: Bool,
  now_mono_us: UInt64,
  now_ms: UInt64,
  now_us: UInt64
) -> Bool
  return false if !encoder.using_nvenc?
  mut hprs_opt: Option[telem.HprsLatestPresent] = None
  shared_state.lock! do |st| hprs_opt = st.latest_hprs_present(vm_id, ts.last_hprs_seq) end
  hp = match hprs_opt
  when Some(v) then v
  when None    then return false
  end
  fw = abr_arb.clamp_negotiated_width(hp.width.to_u16)
  fh = abr_arb.clamp_negotiated_height(hp.height.to_u16)
  if fw != ts.tx_w || fh != ts.tx_h
    ts.tx_w = fw; ts.tx_h = fh
    encoder.resize!(fw, fh)
    ts.tx_need_idr = true
  end
  match encoder.encode_hprs_lock_bs!(
    hp.surface_id, hp.image_index, hp.dmabuf_fd, hp.width, hp.height, hp.stride,
    hp.vk_format, hp.offset, hp.allocation_size, ts.tx_need_idr || force_idr || hp.force_idr, now_us
  )
  when Ok(locked)
    ts.last_hprs_seq = hp.present_seq
    _ = emit_layout_and_locked_bs!(mut ts, mut ctrl, mut write_gate, mut encoder, mut shared_state, vm_id, fw, fh, now_mono_us, now_ms, now_us, locked, true)
    true
  when Err(_)
    false
  end
end

def try_tx_hfb0_frame!(
  mut ts: TxLoopState,
  mut ctrl: sync.Locked[srx.ViewerSharedCtrl],
  mut write_gate: sync.Locked[srx.TcpWriteGate],
  mut encoder: nvenc.LiveVideoEncoder,
  mut hfb0: hyp.MappedHfb0,
  mut shared_state: sync.Locked[hstate.HostState],
  vm_id: StrView,
  fb_path: StrView,
  force_idr: Bool,
  keepalive_due: Bool,
  now_mono_us: UInt64,
  now_ms: UInt64,
  now_us: UInt64
) -> Option[vpipe.EncodedLiveFrame]
  match hfb0.peek_frame_view!(force_idr || keepalive_due)
  when Ok(opt_v)
    view = match opt_v
    when Some(v) then v
    when None    then return None
    end
    fw = abr_arb.clamp_negotiated_width(view.width)
    fh = abr_arb.clamp_negotiated_height(view.height)
    if fw != ts.tx_w || fh != ts.tx_h
      ts.tx_w = fw; ts.tx_h = fh
      encoder.resize!(fw, fh)
      ts.tx_need_idr = true
    end
    if encoder.using_nvenc?
      match encoder.encode_raw_ptr_lock_bs!(view.src_ptr, view.stride, view.byte_len, view.is_rgba, ts.tx_need_idr || force_idr, now_us)
      when Ok(locked)
        _ = emit_layout_and_locked_bs!(mut ts, mut ctrl, mut write_gate, mut encoder, mut shared_state, vm_id, fw, fh, now_mono_us, now_ms, now_us, locked, false)
        return None
      when Err(_)
        ()
      end
    end
    out = encoder.encode_raw_ptr!(view.src_ptr, view.stride, view.byte_len, view.is_rgba, ts.tx_need_idr || force_idr, now_us)
    ts.tx_need_idr = false
    ts.last_sent_ms = now_ms
    ts.tx_frame_id += 1_u64
    Some(vpipe.EncodedLiveFrame.new(
      frame_id: ts.tx_frame_id, timestamp_us: now_us, encode_us: out.encode_us,
      width: fw, height: fh, is_keyframe: out.is_keyframe, data: out.data, got_live: true
    ))
  when Err(_)
    if fb_path.byte_len > 0
      encoder.unregister_host_region!
      match hyp.MappedHfb0.open_readonly(fb_path)
      when Ok(m)
        hfb0 = take m
        _ = encoder.register_host_region!(hfb0.base_ptr, hfb0.mapped_len)
      when Err(_) then ()
      end
    end
    None
  end
end

def try_tx_rfb_or_synth_frame!(
  mut ts: TxLoopState,
  mut encoder: nvenc.LiveVideoEncoder,
  mut rfb_lock: sync.Locked[Option[rfbc.RfbTcpClient]],
  force_idr: Bool,
  now_ms: UInt64,
  now_us: UInt64
) -> Option[vpipe.EncodedLiveFrame]
  mut pixels = Array[UInt8].new
  mut fw: UInt16 = ts.tx_w
  mut fh: UInt16 = ts.tx_h
  mut got_live = false
  rfb_lock.lock! do |mut rfb_slot|
    mut rfb_opt = take rfb_slot
    match rfb_opt
    when Some(rfb0)
      mut rfb_c = take rfb0
      match rfb_c.capture_frame!(ts.tx_frame_id > 0_u64)
      when Ok(updated)
        if updated || force_idr
          fw = abr_arb.clamp_negotiated_width(rfb_c.width)
          fh = abr_arb.clamp_negotiated_height(rfb_c.height)
          pixels = rfb_c.fb_bgra.as_bytes.to_array
          got_live = true
        end
      when Err(_) then ()
      end
      rfb_slot = Some(take rfb_c)
    when None then ()
    end
  end
  return None if !got_live && ts.has_live_source && !force_idr
  if !got_live
    pixels = hw.generate_test_frame_bgra(ts.tx_w, ts.tx_h, ts.tx_frame_id)
    fw = ts.tx_w; fh = ts.tx_h
  end
  if fw != ts.tx_w || fh != ts.tx_h
    ts.tx_w = fw; ts.tx_h = fh
    encoder.resize!(fw, fh)
    ts.tx_need_idr = true
  end
  stride = fw.to_u32 * 4_u32
  if pixels.size < fw.to_u64 * fh.to_u64 * 4_u64
    pixels = hw.generate_test_frame_bgra(fw, fh, ts.tx_frame_id)
  end
  out = encoder.encode_frame!(pixels.as_bytes, stride, false, ts.tx_need_idr || force_idr, now_us)
  ts.tx_need_idr = false
  ts.last_sent_ms = now_ms
  ts.tx_frame_id += 1_u64
  Some(vpipe.EncodedLiveFrame.new(
    frame_id: ts.tx_frame_id, timestamp_us: now_us, encode_us: out.encode_us,
    width: fw, height: fh, is_keyframe: out.is_keyframe, data: out.data, got_live: got_live
  ))
end

def send_encoded_live_frame!(
  mut ts: TxLoopState,
  mut ctrl: sync.Locked[srx.ViewerSharedCtrl],
  mut write_gate: sync.Locked[srx.TcpWriteGate],
  mut shared_state: sync.Locked[hstate.HostState],
  vm_id: StrView,
  ef: vpipe.EncodedLiveFrame,
  now_mono_us: UInt64
) -> Bool
  ts.encoded_this_tick = true
  ts.next_frame_us = now_mono_us + ts.frame_iv_us
  shared_state.lock! do |mut st|
    st.encoder_stats.record_frame!(ef.encode_us, ef.data.size)
    if ef.got_live then st.mark_bridge_frame!(vm_id, ef.width, ef.height) end
  end
  if ef.width != ts.last_layout_w || ef.height != ts.last_layout_h
    ts.last_layout_w = ef.width; ts.last_layout_h = ef.height
    ctrl.lock! do |mut c| c.width = ef.width; c.height = ef.height end
    mut layout_ok = true
    write_gate.lock! do |mut wg|
      layout_ok = sauth.send_frame_fd!(wg.fd, sdisp.build_monitor_layout_for_size(wg.next_seq!, ef.width, ef.height)).ok?
    end
    if !layout_ok then ts.tx_alive = false; return false end
  end
  mut send_ok = true
  write_gate.lock! do |mut wg|
    send_ok = sauth.send_video_frame_fd!(
      wg.fd, wg.next_seq!, ef.frame_id, ef.timestamp_us, ef.encode_us,
      ef.width, ef.height, ts.tx_codec, ef.is_keyframe, ef.data.as_bytes
    ).ok?
  end
  if !send_ok then ts.tx_alive = false end
  send_ok
end

def tx_poll_audio_and_usb!(
  mut write_gate: sync.Locked[srx.TcpWriteGate],
  mut hau0_lock: sync.Locked[hyp.MappedHau0],
  mut usb_lock: sync.Locked[periph.VmUsbRedirBridge],
  has_hau0: Bool,
  want_usb: Bool,
  now_us: UInt64
) -> Bool
  if has_hau0
    mut pcm = Array[UInt8].new
    mut pb_ch: UInt8 = 2_u8
    mut pb_sr: UInt32 = 48_000_u32
    hau0_lock.lock! do |mut au|
      if au.active?
        pcm = au.read_playback_pcm!(8192_u64)
        pb_ch = au.pb_channels; pb_sr = au.pb_sample_rate
      end
    end
    if pcm.size > 0_u64
      apkt = messages.AudioPacket.new(codec: frame.AudioCodec::PcmS16Le, channels: pb_ch, sample_rate: pb_sr, timestamp_us: now_us, data: pcm)
      mut ok = true
      write_gate.lock! do |mut wg|
        ok = sauth.send_frame_fd!(wg.fd, messages.Frame.create(frame.MsgType::AudioPacket, wg.next_seq!, apkt.encode)).ok?
      end
      return false if !ok
    end
  end
  if want_usb
    mut usb_payloads = Array[(UInt8, Array[UInt8])].new
    usb_lock.lock! do |mut ub|
      for slot_i in 0...4
        slot = slot_i.to_u8
        match ub.poll_slot_data!(slot)
        when Some(bytes) then usb_payloads.push!((slot, bytes))
        when None        then ()
        end
      end
    end
    for ui in 0_u64...usb_payloads.size
      (slot, bytes) = usb_payloads[ui.to_i64]
      enc_u = messages.UsbRedirDataPacket.new(slot: slot, data: bytes).encode
      mut ok = true
      write_gate.lock! do |mut wg|
        ok = sauth.send_frame_fd!(wg.fd, messages.Frame.create(frame.MsgType::UsbRedirData, wg.next_seq!, enc_u)).ok?
      end
      return false if !ok
    end
  end
  true
end

def tx_wait_pacing!(wake_r: Int32, encoded_this_tick: Bool, next_frame_us: UInt64, has_hau0: Bool, want_usb: Bool, has_ctl: Bool)
  mut wait_ms: Int32 = 0_i32
  if encoded_this_tick
    cur_us = (time.monotonic_ns / 1000).to_u64
    if cur_us < next_frame_us
      rem_ms = (next_frame_us - cur_us) / 1000_u64
      max_w: UInt64 = if has_hau0 || want_usb then 4_u64 else 16_u64 end
      wait_ms = if rem_ms > max_w then max_w.to_i32 else rem_ms.to_i32 end
    end
  else
    wait_ms = if has_hau0 || want_usb then 4_i32 elsif has_ctl then 16_i32 else 2_i32 end
  end
  return if wait_ms <= 0_i32
  if wake_r >= 0_i32
    match sys.poll_fd(wake_r, sys.POLLIN, wait_ms)
    when Ok(rev)
      if (rev & sys.POLLIN) != 0_i32 then srx.drain_wake_pipe(wake_r) end
    when Err(_) then time.sleep_ms(1)
    end
  else
    time.sleep_ms(wait_ms.to_i64)
  end
end

def run_viewer_tx_tick!(
  mut ts: TxLoopState,
  mut ctrl: sync.Locked[srx.ViewerSharedCtrl],
  mut write_gate: sync.Locked[srx.TcpWriteGate],
  mut encoder: nvenc.LiveVideoEncoder,
  mut hfb0: hyp.MappedHfb0,
  mut hau0_lock: sync.Locked[hyp.MappedHau0],
  mut usb_lock: sync.Locked[periph.VmUsbRedirBridge],
  mut rfb_lock: sync.Locked[Option[rfbc.RfbTcpClient]],
  mut shared_state: sync.Locked[hstate.HostState],
  vm_id: StrView,
  fb_path: StrView,
  raw_fd: Int32,
  wake_r: Int32,
  has_hau0: Bool,
  has_ctl: Bool
)
  mut want_resize = false; mut rw = ts.tx_w; mut rh = ts.tx_h
  mut want_bitrate = false; mut new_kbps: UInt64 = 0_u64
  mut want_idr = false; mut want_usb = false
  ctrl.lock! do |mut c|
    ts.tx_alive = c.alive
    if c.resize_dirty then want_resize = true; rw = c.req_width; rh = c.req_height; c.resize_dirty = false end
    if c.bitrate_dirty then want_bitrate = true; new_kbps = c.desired_bitrate_kbps; c.bitrate_dirty = false end
    if c.need_idr then want_idr = true; c.need_idr = false end
    want_usb = c.any_usb_active
  end
  return if !ts.tx_alive
  if want_resize
    ts.tx_w = rw; ts.tx_h = rh; ts.last_layout_w = rw; ts.last_layout_h = rh
    encoder.resize!(rw, rh); ts.tx_need_idr = true
  end
  if want_bitrate then _ = encoder.set_bitrate!(new_kbps, false) end
  if want_idr then ts.tx_need_idr = true end

  if hfb0.active?
    match hfb0.poll_cursor!
    when Some(cur)
      mut ok = true
      write_gate.lock! do |mut wg|
        ok = sauth.send_frame_fd!(wg.fd, sdisp.build_cursor_snapshot_frame(wg.next_seq!, cur)).ok?
      end
      if !ok then ts.tx_alive = false; return end
    when None then ()
    end
  end

  now_mono_us = (time.monotonic_ns / 1000).to_u64
  now_ms = time.now_ms.to_u64
  now_us = now_ms * 1000_u64
  ts.encoded_this_tick = false

  if now_mono_us >= ts.next_frame_us
    force_idr = ts.tx_need_idr || ts.tx_frame_id == 0_u64
    unsent = hw.socket_unsent_bytes(raw_fd) ?? 0_u64
    if !sauth.should_skip_frame_backpressure?(unsent, force_idr)
      sent_hprs = try_tx_hprs_frame!(mut ts, mut ctrl, mut write_gate, mut encoder, mut shared_state, vm_id, force_idr, now_mono_us, now_ms, now_us)
      if !sent_hprs && ts.tx_alive
        keepalive_due = ts.has_live_source && sauth.idle_keepalive_due?(now_ms, ts.last_sent_ms)
        hfb0_ready = if hfb0.active? then force_idr || keepalive_due || hfb0.has_new_frame? else true end
        if hfb0_ready
          enc_opt = if hfb0.active?
            try_tx_hfb0_frame!(mut ts, mut ctrl, mut write_gate, mut encoder, mut hfb0, mut shared_state, vm_id, fb_path, force_idr, keepalive_due, now_mono_us, now_ms, now_us)
          else
            try_tx_rfb_or_synth_frame!(mut ts, mut encoder, mut rfb_lock, force_idr, now_ms, now_us)
          end
          match enc_opt
          when Some(ef) then _ = send_encoded_live_frame!(mut ts, mut ctrl, mut write_gate, mut shared_state, vm_id, ef, now_mono_us)
          when None     then ()
          end
        end
      end
    end
  end

  if ts.tx_alive && !tx_poll_audio_and_usb!(mut write_gate, mut hau0_lock, mut usb_lock, has_hau0, want_usb, now_us)
    ts.tx_alive = false
  end
  if ts.tx_alive
    tx_wait_pacing!(wake_r, ts.encoded_this_tick, ts.next_frame_us, has_hau0, want_usb, has_ctl)
  end
end

# ============================================================================
# Public TCP & TLS 1.3 Connection Drivers
# ============================================================================

pub def serve_tcp_connection!(
  mut stream: net.TcpStream,
  mut state: hstate.HostState,
  dedicated_guest_listener: Bool
) -> Result[String, String]
  return Err("connection limit reached") if !state.try_acquire_connection!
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
    match ctl.connect_in_place!(sock_p)
    when Ok(_)
      match ctl.query_framebuffer_shm_path! when Ok(p) then fb_path = p when Err(_) then () end
      match ctl.query_audio_shm_path! when Ok(ap) then au_path = ap when Err(_) then () end
      _ = ctl.drain_incoming!
    when Err(_) then ()
    end
    match hyp.MappedHfb0.open_readonly(fb_path) when Ok(m) then hfb0 = take m; has_live_source = true when Err(_) then () end
    match hyp.MappedHau0.open_rw(au_path) when Ok(a) then hau0 = take a when Err(_) then () end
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
  is_viewer = match sess.client_kind
  when frame.ClientKind::Viewer then true
  when _                        then false
  end

  if is_viewer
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

    mut encoder = nvenc.LiveVideoEncoder.create_for_gpu(gpu_idx, gpu_vendor, gpu_rnode, init_w, init_h, tx_fps, tx_codec, init_kbps)
    used_nvenc = encoder.using_nvenc?; has_hfb0 = hfb0.active?; has_hau0 = hau0.active?; has_ctl = ctl.active?
    (wake_r, wake_w) = srx.create_wake_pipe
    shared_state.lock! do |mut st|
      st.register_live_encoder!(used_nvenc)
      if wake_w >= 0_i32 then st.register_vm_wake_fd!(vm_id_tx, wake_w) end
    end
    _ = encoder.bind_thread_ctx!
    if hfb0.active? then _ = encoder.register_host_region!(hfb0.base_ptr, hfb0.mapped_len) end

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
    mut ts = TxLoopState.new(
      tx_w: init_w, tx_h: init_h, last_layout_w: init_w, last_layout_h: init_h,
      frame_iv_us: sauth.viewer_frame_interval_us(tx_fps), next_frame_us: 0_u64, last_sent_ms: 0_u64,
      tx_frame_id: 0_u64, last_hprs_seq: 0_u64, tx_need_idr: true, tx_alive: true,
      encoded_this_tick: false, tx_codec: tx_codec, has_live_source: has_live_source
    )

    task_scope do |vscope|
      rx_task = vscope.spawn(take rx_owned) do |mut rx|
        srx.run_viewer_tcp_rx_loop!(mut rx, mut ctrl, mut write_gate, mut hau0_lock, mut usb_lock, mut rfb_lock)
      end
      _ = rx_task
      while ts.tx_alive
        run_viewer_tx_tick!(
          mut ts, mut ctrl, mut write_gate, mut encoder, mut hfb0,
          mut hau0_lock, mut usb_lock, mut rfb_lock, mut shared_state,
          vm_id_tx, fb_path, raw_fd, wake_r, has_hau0, has_ctl
        )
      end
      ctrl.lock! do |mut c| c.alive = false end
    end

    # Teardown order: wake_fd -> close wake pipe -> unpin HFB0 -> unbind CUDA -> close encoder -> munmap HFB0
    shared_state.lock! do |mut st| if wake_w >= 0_i32 then st.unregister_vm_wake_fd!(wake_w) end end
    srx.close_wake_pipe!(wake_r, wake_w)
    encoder.unregister_host_region!; encoder.unbind_thread_ctx!; encoder.close!; hfb0.close!
    hau0_lock.lock! do |mut au| au.close! end
    usb_lock.lock! do |mut ub| ub.close_all! end
    rfb_lock.lock! do |mut r| r = None end
    shared_state.lock! do |mut st| st.unregister_live_encoder!(used_nvenc) end
  else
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

  frame_iv_ms = sauth.viewer_frame_interval_ms(sess.fps)
  mut next_frame_ms: UInt64 = 0_u64
  mut alive = true
  while alive
    alive = vpipe.drain_viewer_incoming_tls!(mut stream, mut pipe, mut sess, mut shared_state, 0_i32)
    break if !alive
    now_ms = time.now_ms.to_u64
    now_us = now_ms * 1000_u64
    if now_ms >= next_frame_ms
      unsent = hw.socket_unsent_bytes(stream.fd) ?? 0_u64
      match pipe.capture_and_encode_live!(mut sess, now_us, unsent)
      when Some(ef)
        next_frame_ms = now_ms + frame_iv_ms
        shared_state.lock! do |mut st|
          st.encoder_stats.record_frame!(ef.encode_us, ef.data.size)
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
    cur_ms = time.now_ms.to_u64
    wait_ms = if cur_ms < next_frame_ms
      diff = next_frame_ms - cur_ms
      if diff > 4_u64 then 4_i32 else diff.to_i32 end
    else
      1_i32
    end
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
  return Err("connection limit reached") if !state.try_acquire_connection!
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
