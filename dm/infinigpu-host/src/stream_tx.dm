# InfiniGPU Host — Full-Duplex Viewer TCP TX Loop (HPRS / HFB0 / RFB -> NVENC -> Zero-Copy `sendmsg`)
# Owns:    `TxLoopState` and `run_viewer_tx_tick!` (cursor/HPRS/HFB0/RFB encode, audio/USB poll, wake-pipe pacing).
# Flow:    stream_server -> stream_tx.run_viewer_tx_tick! -> LiveVideoEncoder -> stream_auth.send_video_frame_iov_fd!
# Failure: Unlocks NVENC bitstreams before returning on socket write error and sets `ts.tx_alive = false`.
# Debug:   INFINIGPU_DEBUG=video|net; zero-copy scatter-gather `sendmsg` avoids per-frame bitstream copies.

module InfiniGpuHostStreamTx

import std.os.sys as sys
import std.os.time as time
import std.sync.mutex as sync

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages

import abr_arbiter as abr_arb
import hw_ffi as hw
import host_state as hstate
import telemetry_json as telem
import nvenc_cuda_interop as interop
import nvenc_ffi as nvenc
import hyperion_bridge as hyp
import rfb_client as rfbc
import peripheral_bridges as periph
import stream_auth as sauth
import stream_dispatch as sdisp
import viewer_pipeline as vpipe
import stream_rx as srx

pub struct TxLoopState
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
  hprs_was_active: Bool
end

# ============================================================================
# Formally Verified Phase-Locked TX Frame Pacing & Wake-Pipe Timeout Contracts
# ============================================================================

# Allows immediate encode when scheduled time is reached OR when a fresh guest
# frame arrives within 25% lead of `next_frame_us` (eliminates 60 -> 30-45 FPS phase slip).
pub verified total def tx_frame_due?(
  now_mono_us: UInt64,
  next_frame_us: UInt64,
  frame_iv_us: UInt64,
  has_new_frame: Bool
) -> res: Bool
  requires frame_iv_us >= 4_166_u64 && frame_iv_us <= 1_000_000_u64
  ensures  (next_frame_us == 0_u64 || now_mono_us >= next_frame_us ==> res)
  ensures  (!has_new_frame && next_frame_us > now_mono_us ==> !res)

  if next_frame_us == 0_u64 || now_mono_us >= next_frame_us
    true
  elsif has_new_frame
    (next_frame_us - now_mono_us) <= (frame_iv_us / 4_u64)
  else
    false
  end
end

# Phase-locked next deadline: advances by `frame_iv_us` from `prev_next_us` when
# within 1 frame (or <= 25% early lead) so average FPS stays locked to target FPS.
pub verified total def advance_next_frame_us(
  prev_next_us: UInt64,
  now_mono_us: UInt64,
  frame_iv_us: UInt64
) -> res: UInt64
  requires frame_iv_us >= 4_166_u64 && frame_iv_us <= 1_000_000_u64
  requires now_mono_us <= 0x7FFF_FFFF_FFFF_FFFF_u64
  requires prev_next_us <= 0x7FFF_FFFF_FFFF_FFFF_u64
  ensures  res >= now_mono_us
  ensures  res <= now_mono_us + frame_iv_us + frame_iv_us / 4_u64

  if prev_next_us == 0_u64
    now_mono_us + frame_iv_us
  elsif now_mono_us >= prev_next_us
    if now_mono_us - prev_next_us < frame_iv_us
      prev_next_us + frame_iv_us
    else
      now_mono_us + frame_iv_us
    end
  else
    if prev_next_us - now_mono_us <= frame_iv_us / 4_u64
      prev_next_us + frame_iv_us
    else
      now_mono_us + frame_iv_us
    end
  end
end

# Caps wake-pipe poll timeout strictly to remaining time until `next_frame_us`
# whenever a frame was encoded OR is already pending (never oversleeps 16 ms!).
pub verified total def tx_pacing_wait_ms(
  cur_us: UInt64,
  next_frame_us: UInt64,
  encoded_this_tick: Bool,
  has_hau0: Bool,
  want_usb: Bool,
  has_ctl: Bool,
  has_pending_frame: Bool
) -> res: UInt64
  ensures res <= 16_u64

  max_w: UInt64 = if has_hau0 || want_usb then 4_u64 elsif has_ctl then 16_u64 else 2_u64 end
  if encoded_this_tick || has_pending_frame
    if cur_us < next_frame_us
      diff_us = next_frame_us - cur_us
      rem_ms = if diff_us >= 16_000_u64 then 16_u64 else (diff_us + 999_u64) / 1_000_u64 end
      if rem_ms > max_w then max_w elsif rem_ms == 0_u64 then 1_u64 else rem_ms end
    else
      0_u64
    end
  else
    max_w
  end
end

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
  ts.next_frame_us = advance_next_frame_us(ts.next_frame_us, now_mono_us, ts.frame_iv_us)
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

pub def hprs_query_after_seq(last_hprs_seq: UInt64, force_idr: Bool) -> UInt64
  if force_idr then 0_u64 else last_hprs_seq end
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
  want_idr = ts.tx_need_idr || force_idr
  after_seq = hprs_query_after_seq(ts.last_hprs_seq, want_idr)
  mut hprs_opt: Option[telem.HprsLatestPresent] = None
  shared_state.lock! do |st| hprs_opt = st.latest_hprs_present(vm_id, after_seq) end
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
    hp.surface_id, hp.image_index, hp.dmabuf_fd, hp.reg_generation, hp.width, hp.height, hp.stride,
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
      hfb0.close!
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
  ts.next_frame_us = advance_next_frame_us(ts.next_frame_us, now_mono_us, ts.frame_iv_us)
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
        pcm = au.read_playback_pcm!(16384_u64)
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

def tx_wait_pacing!(
  wake_r: Int32,
  encoded_this_tick: Bool,
  next_frame_us: UInt64,
  has_hau0: Bool,
  want_usb: Bool,
  has_ctl: Bool,
  has_pending_frame: Bool
)
  cur_us = (time.monotonic_ns / 1000).to_u64
  wait_ms = tx_pacing_wait_ms(cur_us, next_frame_us, encoded_this_tick, has_hau0, want_usb, has_ctl, has_pending_frame).to_i32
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

pub def run_viewer_tx_tick!(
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
  if want_bitrate && abr_arb.abr_should_reconfigure?(encoder.current_bitrate_kbps.to_u32, new_kbps.to_u32)
    _ = encoder.set_bitrate!(new_kbps, false)
  end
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

  mut hprs_lease_active = false
  if encoder.using_nvenc?
    shared_state.lock! do |st| hprs_lease_active = st.hprs_present_lease_active?(vm_id, now_ms) end
  end
  if ts.hprs_was_active && !hprs_lease_active
    ts.hprs_was_active = false
    ts.tx_need_idr = true
  end

  force_idr = ts.tx_need_idr || ts.tx_frame_id == 0_u64
  hfb0_has_new = if hfb0.active? && !hprs_lease_active then hfb0.has_new_frame? else false end
  frame_due = force_idr || tx_frame_due?(now_mono_us, ts.next_frame_us, ts.frame_iv_us, hfb0_has_new || hprs_lease_active)
  if frame_due
    unsent = hw.socket_unsent_bytes(raw_fd) ?? 0_u64
    if !sauth.should_skip_frame_backpressure?(unsent, force_idr)
      sent_hprs = try_tx_hprs_frame!(mut ts, mut ctrl, mut write_gate, mut encoder, mut shared_state, vm_id, force_idr, now_mono_us, now_ms, now_us)
      if sent_hprs || hprs_lease_active
        ts.hprs_was_active = true
      elsif ts.tx_alive
        keepalive_due = ts.has_live_source && sauth.idle_keepalive_due?(now_ms, ts.last_sent_ms)
        hfb0_ready = if hfb0.active? then force_idr || keepalive_due || hfb0_has_new else true end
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
    has_pending = ts.tx_need_idr || (!hprs_lease_active && (if hfb0.active? then hfb0.has_new_frame? else false end))
    tx_wait_pacing!(wake_r, ts.encoded_this_tick, ts.next_frame_us, has_hau0, want_usb, has_ctl, has_pending)
  end
end
