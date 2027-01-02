# InfiniGPU Host — Per-Viewer Live Capture, Encoding & Peripheral Pipeline (TLS & Shared Helpers)
# Owns:    `EncodedLiveFrame`, `ViewerLivePipeline` (HFB0/HAU0/HyperionCtl/RFB/File/USB), `drain_viewer_incoming_tls!`.
# Flow:    stream_server (TLS viewer) / tests -> ViewerLivePipeline -> LiveVideoEncoder / Hyperion / RFB / Peripherals
# Failure: Graceful fallback from HFB0 -> RFB -> test pattern; `close!` deterministically releases all FDs/encoder.
# Debug:   INFINIGPU_DEBUG=video|input; reports `using_nvenc?` and `ctl_active?` status.

module InfiniGpuHostViewerPipeline

import std.net.tls as tls
import std.os as os
import std.os.ffi as ffi
import std.os.sys as sys
import std.os.time as time
import std.sync.mutex as sync

import infinigpu_proto.frame as frame
import infinigpu_proto.packets as packets
import infinigpu_proto.messages as messages
import infinigpu_proto.validation as val

import abr_arbiter as abr_arb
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

pub struct EncodedLiveFrame
  frame_id: UInt64
  timestamp_us: UInt64
  encode_us: UInt32
  width: UInt16
  height: UInt16
  is_keyframe: Bool
  data: Array[UInt8]
  got_live: Bool
end

pub struct ViewerLivePipeline
  encoder: nvenc.LiveVideoEncoder
  hfb0: hyp.MappedHfb0
  hau0: hyp.MappedHau0
  ctl: hctl.HyperionCtlClient
  rfb: Option[rfbc.RfbTcpClient]
  file_bridge: periph.VmFileShareBridge
  usb_bridge: periph.VmUsbRedirBridge
  fb_path: String
  need_idr: Bool
  has_live_source: Bool
  last_sent_ms: UInt64
  last_layout_w: UInt16
  last_layout_h: UInt16
  last_hprs_seq: UInt64
end

impl ViewerLivePipeline
  pub def create(
    vm_id: StrView,
    gpu_index: UInt32,
    width: UInt16,
    height: UInt16,
    fps: UInt16,
    codec: frame.VideoCodec,
    bitrate_kbps: UInt64,
    rfb_addr_opt: Option[String]
  ) -> ViewerLivePipeline
    ViewerLivePipeline.create_for_gpu(vm_id, gpu_index, 0_u32, "", width, height, fps, codec, bitrate_kbps, rfb_addr_opt)
  end

  pub def create_for_gpu(
    vm_id: StrView,
    gpu_index: UInt32,
    gpu_vendor_id: UInt32,
    render_node: StrView,
    width: UInt16,
    height: UInt16,
    fps: UInt16,
    codec: frame.VideoCodec,
    bitrate_kbps: UInt64,
    rfb_addr_opt: Option[String]
  ) -> ViewerLivePipeline
    enc = if gpu_vendor_id != 0_u32 || render_node.byte_len > 0
      nvenc.LiveVideoEncoder.create_for_gpu(gpu_index, gpu_vendor_id, render_node, width, height, fps, codec, bitrate_kbps)
    else
      nvenc.LiveVideoEncoder.create(gpu_index, width, height, fps, codec, bitrate_kbps)
    end
    dbus_dir = os.env_or("INFINIGPU_HOST_DBUS_DIR", "/tmp/infinigpu-dbus")
    fb_dir = os.env_or("INFINIBAY_HYPERION_FB_DIR", "/dev/shm/hyperion")
    run_dir = os.env_or("INFINIBAY_HYPERION_RUN_DIR", "/run/hyperion")

    mut hfb0 = hyp.MappedHfb0.empty
    mut hau0 = hyp.MappedHau0.empty
    mut ctl = hctl.HyperionCtlClient.empty
    mut rfb_opt: Option[rfbc.RfbTcpClient] = None
    mut live_src = false
    mut fb_p = "#{fb_dir}/#{vm_id}.fb"
    mut au_p = "#{fb_dir}/#{vm_id}.audio"

    mut ctl_sock_opt: Option[String] = None
    mut tcp_rfb_opt: Option[String] = None
    match rfb_addr_opt
    when Some(addr)
      if addr.starts_with?("hyperion:")
        ctl_sock_opt = Some(addr.slice_bytes(9, addr.byte_len).to_string)
      elsif !addr.starts_with?("dbus:")
        tcp_rfb_opt = Some(addr)
      end
    when None
      ctl_sock_opt = Some("#{run_dir}/#{vm_id}.ctl")
    end

    match ctl_sock_opt
    when Some(sock_p)
      # Direct SHM open first (0.05ms, zero .ctl roundtrips); query HyperionCtl only if default HFB0 missing.
      match hyp.MappedHfb0.open_readonly(fb_p) when Ok(m) then hfb0 = take m; live_src = true when Err(_) then () end
      match hyp.MappedHau0.open_rw(au_p) when Ok(a) then hau0 = take a when Err(_) then () end
      match ctl.connect_in_place!(sock_p)
      when Ok(_)
        if !hfb0.active?
          match ctl.query_framebuffer_shm_path! when Ok(p) then fb_p = p when Err(_) then () end
          match ctl.query_audio_shm_path! when Ok(ap) then au_p = ap when Err(_) then () end
          match hyp.MappedHfb0.open_readonly(fb_p) when Ok(m) then hfb0 = take m; live_src = true when Err(_) then () end
          if !hau0.active?
            match hyp.MappedHau0.open_rw(au_p) when Ok(a) then hau0 = take a when Err(_) then () end
          end
        end
        _ = ctl.drain_incoming!
      when Err(_) then ()
      end
    when None
      match tcp_rfb_opt
      when Some(addr)
        match rfbc.RfbTcpClient.connect(addr)
        when Ok(r)  then rfb_opt = Some(take r); live_src = true
        when Err(_) then ()
        end
      when None then ()
      end
    end

    ViewerLivePipeline.new(
      encoder: take enc, hfb0: take hfb0, hau0: take hau0, ctl: take ctl, rfb: take rfb_opt,
      file_bridge: periph.VmFileShareBridge.create(vm_id, dbus_dir, periph.DEFAULT_VM_SHARE_QUOTA_BYTES),
      usb_bridge: periph.VmUsbRedirBridge.create(vm_id, dbus_dir),
      fb_path: fb_p, need_idr: true, has_live_source: live_src,
      last_sent_ms: 0_u64, last_layout_w: width, last_layout_h: height, last_hprs_seq: 0_u64
    )
  end

  pub def using_nvenc? -> Bool = @encoder.using_nvenc?
  pub def ctl_active? -> Bool = @ctl.active?
  pub def needs_idr? -> Bool = @need_idr
  pub def has_new_hfb0_frame? -> Bool = if @hfb0.active? then @hfb0.has_new_frame? else false end
  pub def has_hau0? -> Bool = @hau0.active?

  pub def try_capture_hprs_live!(
    mut sess: sauth.StreamSession,
    hp: telem.HprsLatestPresent,
    now_us: UInt64,
    now_ms: UInt64,
    force_idr: Bool
  ) -> Option[EncodedLiveFrame]
    return None if !@encoder.using_nvenc?
    fw = abr_arb.clamp_negotiated_width(hp.width.to_u16)
    fh = abr_arb.clamp_negotiated_height(hp.height.to_u16)
    if fw != sess.width || fh != sess.height
      sess.width = fw; sess.height = fh
      @encoder.resize!(fw, fh)
      @need_idr = true
    end
    match @encoder.encode_hprs_lock_bs!(
      hp.surface_id, hp.image_index, hp.dmabuf_fd, hp.reg_generation, hp.width, hp.height, hp.stride,
      hp.vk_format, hp.offset, hp.allocation_size, @need_idr || force_idr || hp.force_idr, now_us
    )
    when Ok(locked)
      mut payload = Array[UInt8].with_capacity(locked.bs_len)
      payload.resize!(locked.bs_len)
      if locked.bs_len > 0_u64 && !ffi.null?(locked.bs_ptr)
        trusted(reason: "copy locked NVENC HPRS bitstream for TLS viewer frame") do
          ffi.memmove!(payload.as_mut_ptr, locked.bs_ptr, locked.bs_len)
        end
      end
      enc_us = locked.encode_us
      is_kf = locked.is_keyframe
      @encoder.unlock_bitstream!(locked.slot)
      @last_hprs_seq = hp.present_seq
      @need_idr = false
      @last_sent_ms = now_ms
      sess.frame_id += 1_u64
      Some(EncodedLiveFrame.new(
        frame_id: sess.frame_id, timestamp_us: now_us, encode_us: enc_us,
        width: fw, height: fh, is_keyframe: is_kf, data: payload, got_live: true
      ))
    when Err(_)
      None
    end
  end

  def capture_hfb0_live!(mut sess: sauth.StreamSession, now_us: UInt64, now_ms: UInt64, force_idr: Bool, keepalive_due: Bool) -> Option[EncodedLiveFrame]
    match @hfb0.peek_frame_view!(force_idr || keepalive_due)
    when Ok(opt_v)
      match opt_v
      when Some(view)
        fw = abr_arb.clamp_negotiated_width(view.width)
        fh = abr_arb.clamp_negotiated_height(view.height)
        if fw != sess.width || fh != sess.height
          sess.width = fw; sess.height = fh
          @encoder.resize!(fw, fh)
          @need_idr = true
        end
        out = @encoder.encode_raw_ptr!(view.src_ptr, view.stride, view.byte_len, view.is_rgba, @need_idr || force_idr, now_us)
        @need_idr = false
        @last_sent_ms = now_ms
        sess.frame_id += 1_u64
        Some(EncodedLiveFrame.new(
          frame_id: sess.frame_id, timestamp_us: now_us, encode_us: out.encode_us,
          width: fw, height: fh, is_keyframe: out.is_keyframe, data: out.data, got_live: true
        ))
      when None
        None
      end
    when Err(_)
      if @fb_path.byte_len > 0
        match hyp.MappedHfb0.open_readonly(@fb_path)
        when Ok(m)  then @hfb0 = take m
        when Err(_) then ()
        end
      end
      None
    end
  end

  pub def capture_and_encode_live!(mut sess: sauth.StreamSession, now_us: UInt64, unsent_bytes: UInt64) -> Option[EncodedLiveFrame]
    _ = @ctl.drain_incoming!
    force_idr = @need_idr || sess.frame_id == 0_u64
    return None if sauth.should_skip_frame_backpressure?(unsent_bytes, force_idr)
    now_ms = now_us / 1000_u64
    keepalive_due = @has_live_source && sauth.idle_keepalive_due?(now_ms, @last_sent_ms)

    if @hfb0.active?
      match self.capture_hfb0_live!(mut sess, now_us, now_ms, force_idr, keepalive_due)
      when Some(ef) then return Some(ef)
      when None     then return None if !force_idr
      end
    end

    mut pixels = Array[UInt8].new
    mut fw = sess.width
    mut fh = sess.height
    mut got_live = false
    mut rfb_opt = take @rfb
    match rfb_opt
    when Some(rfb0)
      mut rfb_c = take rfb0
      match rfb_c.capture_frame!(sess.frame_id > 0_u64)
      when Ok(updated)
        if updated || force_idr
          fw = abr_arb.clamp_negotiated_width(rfb_c.width)
          fh = abr_arb.clamp_negotiated_height(rfb_c.height)
          pixels = rfb_c.fb_bgra.as_bytes.to_array
          got_live = true
        end
      when Err(_) then ()
      end
      @rfb = Some(take rfb_c)
    when None then ()
    end

    if !got_live
      return None if @has_live_source && !force_idr
      pixels = hw.generate_test_frame_bgra(sess.width, sess.height, sess.frame_id)
      fw = sess.width; fh = sess.height
    end
    if fw != sess.width || fh != sess.height
      sess.width = fw; sess.height = fh
      @encoder.resize!(fw, fh)
      @need_idr = true
    end
    stride = fw.to_u32 * 4_u32
    if pixels.size < fw.to_u64 * fh.to_u64 * 4_u64
      pixels = hw.generate_test_frame_bgra(fw, fh, sess.frame_id)
    end
    out = @encoder.encode_frame!(pixels.as_bytes, stride, false, @need_idr || force_idr, now_us)
    @need_idr = false
    @last_sent_ms = now_ms
    sess.frame_id += 1_u64
    Some(EncodedLiveFrame.new(
      frame_id: sess.frame_id, timestamp_us: now_us, encode_us: out.encode_us,
      width: fw, height: fh, is_keyframe: out.is_keyframe, data: out.data, got_live: got_live
    ))
  end

  pub def capture_and_encode!(mut sess: sauth.StreamSession, now_us: UInt64, unsent_bytes: UInt64) -> Option[(messages.Frame, UInt32, UInt64, UInt16, UInt16, Bool)]
    match self.capture_and_encode_live!(mut sess, now_us, unsent_bytes)
    when Some(ef)
      enc_len = ef.data.size
      pkt = messages.VideoFramePacket.new(
        frame_id: ef.frame_id, timestamp_us: ef.timestamp_us, encode_us: ef.encode_us,
        width: ef.width, height: ef.height, codec: sess.codec,
        is_keyframe: ef.is_keyframe, data: ef.data
      )
      Some((messages.Frame.create(frame.MsgType::VideoFrame, sess.next_seq!, pkt.encode), ef.encode_us, enc_len, ef.width, ef.height, ef.got_live))
    when None
      None
    end
  end

  pub def poll_cursor_frame!(mut sess: sauth.StreamSession) -> Option[messages.Frame]
    return None if !@hfb0.active?
    match @hfb0.poll_cursor!
    when Some(cur) then Some(sdisp.build_cursor_snapshot_frame(sess.next_seq!, cur))
    when None      then None
    end
  end

  pub def poll_audio_frame!(mut sess: sauth.StreamSession, now_us: UInt64) -> Option[messages.Frame]
    return None if !@hau0.active?
    pcm = @hau0.read_playback_pcm!(16384_u64)
    return None if pcm.size == 0_u64
    pkt = messages.AudioPacket.new(
      codec: frame.AudioCodec::PcmS16Le, channels: @hau0.pb_channels,
      sample_rate: @hau0.pb_sample_rate, timestamp_us: now_us, data: pcm
    )
    Some(messages.Frame.create(frame.MsgType::AudioPacket, sess.next_seq!, pkt.encode))
  end

  pub def poll_usb_frames!(mut sess: sauth.StreamSession) -> Array[messages.Frame]
    mut out = Array[messages.Frame].new
    for slot_i in 0...4
      slot = slot_i.to_u8
      match @usb_bridge.poll_slot_data!(slot)
      when Some(bytes)
        enc = messages.UsbRedirDataPacket.new(slot: slot, data: bytes).encode
        out.push!(messages.Frame.create(frame.MsgType::UsbRedirData, sess.next_seq!, enc))
      when None then ()
      end
    end
    out
  end

  pub def forward_viewer_input_event!(mut sess: sauth.StreamSession, ev: messages.InputEvent, mut replies: Array[messages.Frame])
    _ = @ctl.forward_input!(ev, sess.width, sess.height)
    mut rfb_opt = take @rfb
    match rfb_opt
    when Some(r0)
      mut r = take r0
      match ev
      when messages.InputEvent::MouseMove(x, y, abs)
        if abs
          px = if x < 0_i32 then 0_u16 elsif x >= r.width.to_i32 then r.width - 1_u16 else x.to_u16 end
          py = if y < 0_i32 then 0_u16 elsif y >= r.height.to_i32 then r.height - 1_u16 else y.to_u16 end
          _ = r.send_pointer_event!(px, py, r.button_mask)
        end
      when messages.InputEvent::Key(sc, pressed) then _ = r.send_key_event!(sc, pressed)
      when _                                     then ()
      end
      @rfb = Some(take r)
    when None then ()
    end
    match ev
    when messages.InputEvent::Resize(w, h)
      nw = abr_arb.clamp_negotiated_width(w)
      nh = abr_arb.clamp_negotiated_height(h)
      sess.width = nw; sess.height = nh
      @last_layout_w = nw; @last_layout_h = nh
      sess.abr.on_resize!(nw, nh)
      @encoder.resize!(nw, nh)
      @need_idr = true
      replies.push!(sdisp.build_monitor_layout_frame!(mut sess))
    when _ then ()
    end
    sess.input_events_forwarded += 1_u64
  end

  def handle_viewer_input!(mut sess: sauth.StreamSession, payload: Array[UInt8], mut replies: Array[messages.Frame])
    s = match sauth.bytes_to_utf8_string(payload)
    when Ok(v)  then v
    when Err(_) then return
    end
    ev = match messages.input_event_from_json(s)
    when Ok(e)  then e
    when Err(_) then return
    end
    self.forward_viewer_input_event!(mut sess, ev, mut replies)
  end

  def handle_viewer_peripherals!(mut sess: sauth.StreamSession, frm: messages.Frame, mut replies: Array[messages.Frame])
    match frm.msg_type
    when frame.MsgType::FileTransferStart
      match sauth.bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.FileTransferStart.from_json(s)
        when Ok(ft)
          ack = @file_bridge.start_upload!(ft.transfer_id, ft.rel_path, ft.total_bytes, ft.delete)
          replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
        when Err(_) then ()
        end
      when Err(_) then ()
      end
    when frame.MsgType::FileTransferChunk
      match messages.FileTransferChunkPacket.decode(frm.payload.as_bytes)
      when Ok(ch) then _ = @file_bridge.append_chunk!(ch.transfer_id, ch.data.as_bytes)
      when Err(_) then ()
      end
    when frame.MsgType::FileTransferEnd
      match sauth.bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.FileTransferEnd.from_json(s)
        when Ok(fe)
          ack = @file_bridge.finish_upload!(fe.transfer_id)
          if ack.ok then sess.file_transfers_completed += 1_u32 end
          replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
        when Err(_) then ()
        end
      when Err(_) then ()
      end
    when frame.MsgType::FileTransferCancel
      match sauth.bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.FileTransferCancel.from_json(s)
        when Ok(fc)
          ack = @file_bridge.cancel_upload!(fc.transfer_id)
          replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
        when Err(_) then ()
        end
      when Err(_) then ()
      end
    when frame.MsgType::UsbRedirControl
      match sauth.bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.UsbRedirControl.from_json(s)
        when Ok(uc)
          resp_act = if !packets.valid_usb_slot?(uc.slot)
            frame.UsbRedirAction::UsbError
          else
            match uc.action
            when frame.UsbRedirAction::UsbAttach
              match @usb_bridge.attach_slot!(uc.slot)
              when Ok(_)  then sess.active_usb_slots[uc.slot.to_i64] = true; frame.UsbRedirAction::UsbAck
              when Err(_) then sess.active_usb_slots[uc.slot.to_i64] = false; frame.UsbRedirAction::UsbError
              end
            when frame.UsbRedirAction::UsbDetach
              _ = @usb_bridge.detach_slot!(uc.slot)
              sess.active_usb_slots[uc.slot.to_i64] = false
              frame.UsbRedirAction::UsbAck
            when _ then frame.UsbRedirAction::UsbAck
            end
          end
          ack = messages.UsbRedirControl.new(slot: uc.slot, action: resp_act, vendor_id: uc.vendor_id, product_id: uc.product_id, label: uc.label)
          replies.push!(messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, sess.next_seq!, ack.to_json))
        when Err(_) then ()
        end
      when Err(_) then ()
      end
    when frame.MsgType::UsbRedirData
      match messages.UsbRedirDataPacket.decode(frm.payload.as_bytes)
      when Ok(ud) then _ = @usb_bridge.write_slot_data!(ud.slot, ud.data.as_bytes)
      when Err(_) then ()
      end
    when _
      ()
    end
  end

  pub def handle_viewer_frame!(
    mut sess: sauth.StreamSession,
    mut shared_state: sync.Locked[hstate.HostState],
    frm: messages.Frame,
    now_us: UInt64,
    sock_fd: Int32
  ) -> Array[messages.Frame]
    mut replies = Array[messages.Frame].new
    match frm.msg_type
    when frame.MsgType::Ping
      match sauth.bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.PingPong.from_json(s)
        when Ok(pp)
          pong = messages.PingPong.new(client_ts_us: pp.client_ts_us, server_ts_us: now_us)
          replies.push!(messages.Frame.from_json_str(frame.MsgType::Pong, frm.seq, pong.to_json))
        when Err(_) then ()
        end
      when Err(_) then ()
      end
    when frame.MsgType::InputEvent
      self.handle_viewer_input!(mut sess, frm.payload, mut replies)
    when frame.MsgType::BitrateFeedback
      match sauth.bytes_to_utf8_string(frm.payload)
      when Ok(s)
        match messages.BitrateFeedback.from_json(s)
        when Ok(fb)
          unsent = hw.socket_unsent_bytes(sock_fd) ?? 0_u64
          step_kbps = sess.abr.on_feedback_at!(fb.dropped_frames, fb.rtt_us, unsent, now_us / 1000_u64)
          new_kbps = abr_arb.abr_apply_client_cap_kbps(step_kbps, fb.target_kbps, sess.abr.max_kbps)
          if abr_arb.abr_should_reconfigure?(@encoder.current_bitrate_kbps.to_u32, new_kbps.to_u32)
            _ = @encoder.set_bitrate!(new_kbps, false)
          end
          if fb.dropped_frames > 0_u32 then @need_idr = true end
        when Err(_) then ()
        end
      when Err(_) then ()
      end
    when frame.MsgType::AudioInPacket
      match messages.AudioPacket.decode(frm.payload.as_bytes)
      when Ok(ap)
        sess.audio_packets_seen += 1_u64
        match ap.codec
        when frame.AudioCodec::PcmS16Le
          if @hau0.active? then _ = @hau0.write_capture_pcm!(ap.data.as_bytes) end
        when _ then ()
        end
      when Err(_) then ()
      end
    when frame.MsgType::FileTransferStart, frame.MsgType::FileTransferChunk,
         frame.MsgType::FileTransferEnd, frame.MsgType::FileTransferCancel,
         frame.MsgType::UsbRedirControl, frame.MsgType::UsbRedirData
      self.handle_viewer_peripherals!(mut sess, frm, mut replies)
    when _
      shared_state.lock! do |mut st|
        replies = sdisp.handle_client_frame!(mut sess, mut st, frm, now_us)
      end
    end
    replies
  end

  pub def close!
    @encoder.close!
    @hfb0.close!
    @hau0.close!
    @ctl.close!
    @rfb = None
    @usb_bridge.close_all!
  end
end

def flush_pending_tls_mm!(
  mut pipe: ViewerLivePipeline,
  mut sess: sauth.StreamSession,
  mut has_mm: Bool,
  pm_x: Int32,
  pm_y: Int32,
  pm_abs: Bool
)
  if has_mm
    mut dummy_replies = Array[messages.Frame].new
    pipe.forward_viewer_input_event!(mut sess, messages.InputEvent::MouseMove(pm_x, pm_y, pm_abs), mut dummy_replies)
    has_mm = false
  end
end

pub def drain_viewer_incoming_tls!(
  mut stream: tls.TlsStream,
  mut pipe: ViewerLivePipeline,
  mut sess: sauth.StreamSession,
  mut shared_state: sync.Locked[hstate.HostState],
  first_timeout_ms: Int32
) -> Bool
  mut timeout = first_timeout_ms
  mut has_mm = false
  mut pm_x: Int32 = 0_i32
  mut pm_y: Int32 = 0_i32
  mut pm_abs = true
  for _step in 0...64
    match sys.poll_fd(stream.fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, timeout)
    when Ok(revents)
      if (revents & sys.POLLERR) != 0_i32
        flush_pending_tls_mm!(mut pipe, mut sess, mut has_mm, pm_x, pm_y, pm_abs)
        return false
      end
      if (revents & sys.POLLIN) != 0_i32
        frm = match sauth.read_frame_tls_limited!(mut stream, frame.MAX_PAYLOAD_LEN)
        when Ok(f)  then f
        when Err(_)
          flush_pending_tls_mm!(mut pipe, mut sess, mut has_mm, pm_x, pm_y, pm_abs)
          return false
        end
        mut coalesced = false
        match frm.msg_type
        when frame.MsgType::InputEvent
          match sauth.bytes_to_utf8_string(frm.payload)
          when Ok(s)
            match messages.input_event_from_json(s)
            when Ok(messages.InputEvent::MouseMove(x, y, abs))
              cx = if abs then x else val.clamp_coalesced_delta(x) end
              cy = if abs then y else val.clamp_coalesced_delta(y) end
              if has_mm && (abs != pm_abs)
                flush_pending_tls_mm!(mut pipe, mut sess, mut has_mm, pm_x, pm_y, pm_abs)
              end
              if !abs && has_mm
                pm_x = sauth.clamp_rel_mouse_delta(pm_x, cx)
                pm_y = sauth.clamp_rel_mouse_delta(pm_y, cy)
              else
                pm_x = cx; pm_y = cy; pm_abs = abs; has_mm = true
              end
              coalesced = true
            when _ then ()
            end
          when Err(_) then ()
          end
        when _ then ()
        end
        if !coalesced
          flush_pending_tls_mm!(mut pipe, mut sess, mut has_mm, pm_x, pm_y, pm_abs)
          t_us = time.now_ms.to_u64 * 1000_u64
          replies = pipe.handle_viewer_frame!(mut sess, mut shared_state, frm, t_us, stream.fd)
          for ri in 0_u64...replies.size
            return false if sauth.write_frame_tls!(mut stream, replies[ri.to_i64]).err?
          end
        end
        timeout = 0_i32
      elsif (revents & sys.POLLHUP) != 0_i32
        flush_pending_tls_mm!(mut pipe, mut sess, mut has_mm, pm_x, pm_y, pm_abs)
        return false
      else
        flush_pending_tls_mm!(mut pipe, mut sess, mut has_mm, pm_x, pm_y, pm_abs)
        return true
      end
    when Err(_)
      flush_pending_tls_mm!(mut pipe, mut sess, mut has_mm, pm_x, pm_y, pm_abs)
      return false
    end
  end
  flush_pending_tls_mm!(mut pipe, mut sess, mut has_mm, pm_x, pm_y, pm_abs)
  true
end
