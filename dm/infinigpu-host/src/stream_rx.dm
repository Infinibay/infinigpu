# InfiniGPU Host — Full-Duplex Viewer TCP RX Engine & Wake-Pipe Signaling
# Owns:    `TcpWriteGate`, `ViewerSharedCtrl`, `ViewerRxOwned`, wake-pipe primitives, and decoupled RX loop.
# Flow:    TCP fd + HyperionCtl fd -> unified `poll` -> burst `MouseMove` coalescing / Ping / File / USB -> TX wake pipe
# Failure: Poll/read/write errors set `ctrl.alive = false`, wake TX loop, and cleanly close `HyperionCtlClient`.
# Debug:   INFINIGPU_DEBUG=input|net; `run_viewer_tcp_rx_loop!` decouples sub-ms Ping/Input from NVENC TX.

module InfiniGpuHostStreamRx

import std.os.sys as sys
import std.os.time as time
import std.sync.mutex as sync

import infinigpu_proto.frame as frame
import infinigpu_proto.packets as packets
import infinigpu_proto.messages as messages
import infinigpu_proto.validation as val

import abr_arbiter as abr_arb
import hw_ffi as hw
import hyperion_bridge as hyp
import hyperion_ctl as hctl
import rfb_client as rfbc
import peripheral_bridges as periph
import stream_auth as sauth
import stream_dispatch as sdisp

#[repr(C)]
struct StreamPollFd
  fd: Int32
  events: Int16
  revents: Int16
end

extern_spec("stream_rx_libc")
  def c_pipe2(fds: RawPtr, flags: Int32) -> Int32 as "pipe2"
  def c_read(fd: Int32, buf: RawPtr, count: Size) -> Int64 as "read"
  def c_write(fd: Int32, buf: RawPtr, count: Size) -> Int64 as "write"
  def c_close(fd: Int32) -> Int32 as "close"
  def c_poll(fds: RawPtr, nfds: UInt64, timeout: Int32) -> Int32 as "poll"
end

const STREAM_O_NONBLOCK: Int32 = 2048_i32
const STREAM_O_CLOEXEC: Int32  = 524_288_i32
const STREAM_POLLIN: Int16     = 1_i16
const STREAM_POLLERR: Int16    = 8_i16
const STREAM_POLLHUP: Int16    = 16_i16

pub struct TcpWriteGate
  fd: Int32
  tx_seq: UInt32
end

impl TcpWriteGate
  pub def next_seq! -> UInt32
    s = @tx_seq
    @tx_seq = @tx_seq + 1_u32
    s
  end
end

pub struct ViewerSharedCtrl
  alive: Bool
  width: UInt16
  height: UInt16
  need_idr: Bool
  resize_dirty: Bool
  req_width: UInt16
  req_height: UInt16
  bitrate_dirty: Bool
  desired_bitrate_kbps: UInt64
  any_usb_active: Bool
end

pub struct ViewerRxOwned
  raw_fd: Int32
  wake_w: Int32
  has_hfb0: Bool
  has_hau0: Bool
  ctl: hctl.HyperionCtlClient
  file_bridge: periph.VmFileShareBridge
  sess: sauth.StreamSession
end

pub def create_wake_pipe -> (Int32, Int32)
  mut fds: FixedArray[Int32, 2] = FixedArray.filled(-1_i32)
  rc = trusted(reason: "create non-blocking CLOEXEC wakeup pipe for TX event-driven frame_ready/HPRS signaling") do
    stream_rx_libc.c_pipe2(fds.as_mut_ptr, STREAM_O_NONBLOCK | STREAM_O_CLOEXEC)
  end
  if rc == 0_i32 then (fds[0], fds[1]) else (-1_i32, -1_i32) end
end

pub def signal_wake_pipe(wake_w: Int32)
  return if wake_w < 0_i32
  mut b: FixedArray[UInt8, 1] = FixedArray.filled(1_u8)
  _ = trusted(reason: "non-blocking 1-byte wake signal to TX loop") do
    stream_rx_libc.c_write(wake_w, b.as_ptr, 1_u64)
  end
end

pub def drain_wake_pipe(wake_r: Int32)
  return if wake_r < 0_i32
  mut scratch: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  for _i in 0...8
    n = trusted(reason: "non-blocking drain of wakeup pipe bytes") do
      stream_rx_libc.c_read(wake_r, scratch.as_mut_ptr, 64_u64)
    end
    break if n < 64
  end
end

pub def close_wake_pipe!(wake_r: Int32, wake_w: Int32)
  if wake_r >= 0_i32
    trusted(reason: "close wakeup pipe read fd once") do _ = stream_rx_libc.c_close(wake_r) end
  end
  if wake_w >= 0_i32
    trusted(reason: "close wakeup pipe write fd once") do _ = stream_rx_libc.c_close(wake_w) end
  end
end

pub def send_gate_frame!(mut write_gate: sync.Locked[TcpWriteGate], frm: messages.Frame) -> Bool
  mut ok = true
  write_gate.lock! do |wg|
    ok = sauth.send_frame_fd!(wg.fd, frm).ok?
  end
  ok
end

def forward_input_event_now!(
  mut rx: ViewerRxOwned,
  mut ctrl: sync.Locked[ViewerSharedCtrl],
  mut rfb_lock: sync.Locked[Option[rfbc.RfbTcpClient]],
  ev: messages.InputEvent
)
  mut cur_w: UInt16 = rx.sess.width
  mut cur_h: UInt16 = rx.sess.height
  ctrl.lock! do |c|
    cur_w = c.width
    cur_h = c.height
  end
  _ = rx.ctl.forward_input!(ev, cur_w, cur_h)
  if rx.ctl.active? && rx.ctl.drain_incoming_frame_ready!
    signal_wake_pipe(rx.wake_w)
  end
  if !rx.has_hfb0
    rfb_lock.lock! do |mut rfb_slot|
      mut rfb_opt = take rfb_slot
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
        when messages.InputEvent::Key(sc, pressed)
          _ = r.send_key_event!(sc, pressed)
        when _
          ()
        end
        rfb_slot = Some(take r)
      when None
        ()
      end
    end
  end
  rx.sess.input_events_forwarded += 1_u64
end

def handle_rx_input_frame!(
  mut rx: ViewerRxOwned,
  mut ctrl: sync.Locked[ViewerSharedCtrl],
  mut write_gate: sync.Locked[TcpWriteGate],
  mut rfb_lock: sync.Locked[Option[rfbc.RfbTcpClient]],
  payload: Array[UInt8],
  mut has_pending_mm: Bool,
  mut pm_x: Int32,
  mut pm_y: Int32,
  mut pm_abs: Bool
) -> Bool
  s = match sauth.bytes_to_utf8_string(payload)
  when Ok(v)  then v
  when Err(_) then return true
  end
  ev = match messages.input_event_from_json(s)
  when Ok(v)  then v
  when Err(_) then return true
  end
  match ev
  when messages.InputEvent::MouseMove(mx, my, mabs)
    cx = if mabs then mx else val.clamp_coalesced_delta(mx) end
    cy = if mabs then my else val.clamp_coalesced_delta(my) end
    if has_pending_mm && pm_abs == mabs
      if mabs
        pm_x = cx
        pm_y = cy
      else
        pm_x = sauth.clamp_rel_mouse_delta(pm_x, cx)
        pm_y = sauth.clamp_rel_mouse_delta(pm_y, cy)
      end
    else
      if has_pending_mm
        forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, messages.InputEvent::MouseMove(pm_x, pm_y, pm_abs))
      end
      has_pending_mm = true
      pm_x = cx
      pm_y = cy
      pm_abs = mabs
    end
    true
  when _
    if has_pending_mm
      forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, messages.InputEvent::MouseMove(pm_x, pm_y, pm_abs))
      has_pending_mm = false
    end
    forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, ev)
    match ev
    when messages.InputEvent::Resize(w, h)
      nw = abr_arb.clamp_negotiated_width(w)
      nh = abr_arb.clamp_negotiated_height(h)
      rx.sess.width = nw
      rx.sess.height = nh
      rx.sess.abr.on_resize!(nw, nh)
      ctrl.lock! do |mut c|
        c.width = nw; c.height = nh
        c.req_width = nw; c.req_height = nh
        c.resize_dirty = true; c.need_idr = true
      end
      signal_wake_pipe(rx.wake_w)
      mut send_ok = true
      write_gate.lock! do |mut wg|
        ml = sdisp.build_monitor_layout_for_size(wg.next_seq!, nw, nh)
        send_ok = sauth.send_frame_fd!(wg.fd, ml).ok?
      end
      send_ok
    when _
      true
    end
  end
end

def handle_rx_file_transfer!(
  mut rx: ViewerRxOwned,
  mut write_gate: sync.Locked[TcpWriteGate],
  frm: messages.Frame
) -> Bool
  match frm.msg_type
  when frame.MsgType::FileTransferStart
    s = match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(v)  then v
    when Err(_) then return true
    end
    ft = match messages.FileTransferStart.from_json(s)
    when Ok(v)  then v
    when Err(_) then return true
    end
    ack = rx.file_bridge.start_upload!(ft.transfer_id, ft.rel_path, ft.total_bytes, ft.delete)
    mut ok = true
    write_gate.lock! do |mut wg|
      ok = sauth.send_frame_fd!(wg.fd, messages.Frame.from_json_str(frame.MsgType::FileTransferAck, wg.next_seq!, ack.to_json)).ok?
    end
    ok
  when frame.MsgType::FileTransferChunk
    match messages.FileTransferChunkPacket.decode(frm.payload.as_bytes)
    when Ok(ch) then _ = rx.file_bridge.append_chunk!(ch.transfer_id, ch.data.as_bytes)
    when Err(_) then ()
    end
    true
  when frame.MsgType::FileTransferEnd
    s = match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(v)  then v
    when Err(_) then return true
    end
    fe = match messages.FileTransferEnd.from_json(s)
    when Ok(v)  then v
    when Err(_) then return true
    end
    ack = rx.file_bridge.finish_upload!(fe.transfer_id)
    if ack.ok then rx.sess.file_transfers_completed += 1_u32 end
    mut ok = true
    write_gate.lock! do |mut wg|
      ok = sauth.send_frame_fd!(wg.fd, messages.Frame.from_json_str(frame.MsgType::FileTransferAck, wg.next_seq!, ack.to_json)).ok?
    end
    ok
  when frame.MsgType::FileTransferCancel
    s = match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(v)  then v
    when Err(_) then return true
    end
    fc = match messages.FileTransferCancel.from_json(s)
    when Ok(v)  then v
    when Err(_) then return true
    end
    ack = rx.file_bridge.cancel_upload!(fc.transfer_id)
    mut ok = true
    write_gate.lock! do |mut wg|
      ok = sauth.send_frame_fd!(wg.fd, messages.Frame.from_json_str(frame.MsgType::FileTransferAck, wg.next_seq!, ack.to_json)).ok?
    end
    ok
  when _
    true
  end
end

def handle_rx_usb_control!(
  mut rx: ViewerRxOwned,
  mut ctrl: sync.Locked[ViewerSharedCtrl],
  mut write_gate: sync.Locked[TcpWriteGate],
  mut usb_lock: sync.Locked[periph.VmUsbRedirBridge],
  payload: Array[UInt8]
) -> Bool
  s = match sauth.bytes_to_utf8_string(payload)
  when Ok(v)  then v
  when Err(_) then return true
  end
  uc = match messages.UsbRedirControl.from_json(s)
  when Ok(v)  then v
  when Err(_) then return true
  end
  mut resp_act = frame.UsbRedirAction::UsbError
  if packets.valid_usb_slot?(uc.slot)
    usb_lock.lock! do |mut ub|
      resp_act = match uc.action
      when frame.UsbRedirAction::UsbAttach
        match ub.attach_slot!(uc.slot)
        when Ok(_)  then rx.sess.active_usb_slots[uc.slot.to_i64] = true; frame.UsbRedirAction::UsbAck
        when Err(_) then rx.sess.active_usb_slots[uc.slot.to_i64] = false; frame.UsbRedirAction::UsbError
        end
      when frame.UsbRedirAction::UsbDetach
        _ = ub.detach_slot!(uc.slot)
        rx.sess.active_usb_slots[uc.slot.to_i64] = false
        frame.UsbRedirAction::UsbAck
      when _
        frame.UsbRedirAction::UsbAck
      end
    end
    any_u = rx.sess.active_usb_slots[0] || rx.sess.active_usb_slots[1] ||
      rx.sess.active_usb_slots[2] || rx.sess.active_usb_slots[3]
    ctrl.lock! do |mut c| c.any_usb_active = any_u end
  end
  ack = messages.UsbRedirControl.new(
    slot: uc.slot, action: resp_act, vendor_id: uc.vendor_id, product_id: uc.product_id, label: uc.label
  )
  mut ok = true
  write_gate.lock! do |mut wg|
    ok = sauth.send_frame_fd!(wg.fd, messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, wg.next_seq!, ack.to_json)).ok?
  end
  ok
end

def dispatch_rx_non_input_frame!(
  mut rx: ViewerRxOwned,
  mut ctrl: sync.Locked[ViewerSharedCtrl],
  mut write_gate: sync.Locked[TcpWriteGate],
  mut hau0_lock: sync.Locked[hyp.MappedHau0],
  mut usb_lock: sync.Locked[periph.VmUsbRedirBridge],
  frm: messages.Frame,
  now_us: UInt64
) -> Bool
  match frm.msg_type
  when frame.MsgType::Ping
    match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.PingPong.from_json(s)
      when Ok(pp)
        pong = messages.PingPong.new(client_ts_us: pp.client_ts_us, server_ts_us: now_us)
        send_gate_frame!(mut write_gate, messages.Frame.from_json_str(frame.MsgType::Pong, frm.seq, pong.to_json))
      when Err(_) then true
      end
    when Err(_) then true
    end
  when frame.MsgType::BitrateFeedback
    match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.BitrateFeedback.from_json(s)
      when Ok(fb)
        unsent = hw.socket_unsent_bytes(rx.raw_fd) ?? 0_u64
        step_kbps = rx.sess.abr.on_feedback_at!(fb.dropped_frames, fb.rtt_us, unsent, now_us / 1000_u64)
        new_kbps = abr_arb.abr_apply_client_cap_kbps(step_kbps, fb.target_kbps, rx.sess.abr.max_kbps)
        need_idr_now = fb.dropped_frames > 0_u32
        ctrl.lock! do |mut c|
          c.desired_bitrate_kbps = new_kbps
          c.bitrate_dirty = true
          if need_idr_now then c.need_idr = true end
        end
        if need_idr_now then signal_wake_pipe(rx.wake_w) end
      when Err(_) then ()
      end
    when Err(_) then ()
    end
    true
  when frame.MsgType::AudioInPacket
    match messages.AudioPacket.decode(frm.payload.as_bytes)
    when Ok(ap)
      rx.sess.audio_packets_seen += 1_u64
      match ap.codec
      when frame.AudioCodec::PcmS16Le
        if rx.has_hau0
          hau0_lock.lock! do |mut au|
            if au.active? then _ = au.write_capture_pcm!(ap.data.as_bytes) end
          end
        end
      when _ then ()
      end
    when Err(_) then ()
    end
    true
  when frame.MsgType::FileTransferStart, frame.MsgType::FileTransferChunk,
       frame.MsgType::FileTransferEnd, frame.MsgType::FileTransferCancel
    handle_rx_file_transfer!(mut rx, mut write_gate, frm)
  when frame.MsgType::UsbRedirControl
    handle_rx_usb_control!(mut rx, mut ctrl, mut write_gate, mut usb_lock, frm.payload)
  when frame.MsgType::UsbRedirData
    match messages.UsbRedirDataPacket.decode(frm.payload.as_bytes)
    when Ok(ud) then usb_lock.lock! do |mut ub| _ = ub.write_slot_data!(ud.slot, ud.data.as_bytes) end
    when Err(_) then ()
    end
    true
  when frame.MsgType::ClipboardUpdate
    if frm.payload.size <= 1_048_576_u64 && sauth.bytes_to_utf8_string(frm.payload).ok?
      rx.sess.clipboard_mime = "text/plain;charset=utf-8"
      rx.sess.clipboard_data = frm.payload
    end
    true
  when frame.MsgType::ClipboardData
    match messages.ClipboardPayload.decode(frm.payload.as_bytes)
    when Ok(cp) then rx.sess.clipboard_mime = cp.mime; rx.sess.clipboard_data = cp.data
    when Err(_) then ()
    end
    true
  when frame.MsgType::CursorShape
    match messages.CursorShapePacket.decode(frm.payload.as_bytes)
    when Ok(cur)
      rx.sess.last_cursor_w = cur.width; rx.sess.last_cursor_h = cur.height
      rx.sess.last_cursor_visible = cur.visible
    when Err(_) then ()
    end
    true
  when frame.MsgType::MonitorLayout
    match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(s)  then _ = messages.MonitorLayoutMsg.from_json(s)
    when Err(_) then ()
    end
    true
  when frame.MsgType::VramReclaimAck
    match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(s)  then _ = messages.VramReclaimAck.from_json(s)
    when Err(_) then ()
    end
    true
  when _
    true
  end
end

# Runs the dedicated concurrent TCP Viewer RX task:
#   - Unified `poll([raw_fd, ctl.fd])`: wakes TX in `< 50 us` on Hyperion `frame_ready`!
#   - Services Ping->Pong in sub-millisecond time completely decoupled from NVENC TX.
#   - Burst-coalesces consecutive `MouseMove` events before any button/key/wheel/resize or end-of-burst.
pub def run_viewer_tcp_rx_loop!(
  mut rx: ViewerRxOwned,
  mut ctrl: sync.Locked[ViewerSharedCtrl],
  mut write_gate: sync.Locked[TcpWriteGate],
  mut hau0_lock: sync.Locked[hyp.MappedHau0],
  mut usb_lock: sync.Locked[periph.VmUsbRedirBridge],
  mut rfb_lock: sync.Locked[Option[rfbc.RfbTcpClient]]
)
  mut running = true
  while running
    ctrl.lock! do |c| running = c.alive end
    break if !running

    ctl_fd = rx.ctl.fd
    nfds: UInt64 = if ctl_fd >= 0_i32 then 2_u64 else 1_u64 end
    mut pfds: FixedArray[StreamPollFd, 2] = FixedArray.filled(StreamPollFd.new(fd: -1_i32, events: 0_i16, revents: 0_i16))
    pfds[0] = StreamPollFd.new(fd: rx.raw_fd, events: STREAM_POLLIN | STREAM_POLLERR | STREAM_POLLHUP, revents: 0_i16)
    pfds[1] = StreamPollFd.new(fd: ctl_fd, events: STREAM_POLLIN | STREAM_POLLERR | STREAM_POLLHUP, revents: 0_i16)
    pr = trusted(reason: "unified poll on viewer TCP fd and HyperionCtl fd") do
      stream_rx_libc.c_poll(pfds.as_mut_ptr, nfds, 10_i32)
    end
    if pr < 0_i32 then running = false; break end

    if nfds == 2_u64 && pfds[1].revents != 0_i16
      if rx.ctl.drain_incoming_frame_ready!
        signal_wake_pipe(rx.wake_w)
      end
    end
    next if pfds[0].revents == 0_i16
    if (pfds[0].revents & STREAM_POLLERR) != 0_i16 then running = false; break end
    if (pfds[0].revents & STREAM_POLLIN) == 0_i16
      if (pfds[0].revents & STREAM_POLLHUP) != 0_i16 then running = false end
      next
    end

    mut has_pending_mm = false
    mut pm_x: Int32 = 0_i32
    mut pm_y: Int32 = 0_i32
    mut pm_abs = true
    for burst_i in 0...64
      if burst_i > 0
        match sys.poll_fd(rx.raw_fd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, 0_i32)
        when Ok(revents)
          if (revents & sys.POLLERR) != 0_i32 then running = false; break end
          if (revents & sys.POLLIN) == 0_i32
            if (revents & sys.POLLHUP) != 0_i32 then running = false end
            break
          end
        when Err(_) then running = false; break
        end
      end
      frm = match sauth.read_frame_fd_limited!(rx.raw_fd, frame.MAX_PAYLOAD_LEN)
      when Ok(f)  then f
      when Err(_) then running = false; break
      end
      now_us = time.now_ms.to_u64 * 1000_u64
      match frm.msg_type
      when frame.MsgType::InputEvent
        if !handle_rx_input_frame!(mut rx, mut ctrl, mut write_gate, mut rfb_lock, frm.payload, mut has_pending_mm, mut pm_x, mut pm_y, mut pm_abs)
          running = false; break
        end
      when _
        if has_pending_mm
          forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, messages.InputEvent::MouseMove(pm_x, pm_y, pm_abs))
          has_pending_mm = false
        end
        if !dispatch_rx_non_input_frame!(mut rx, mut ctrl, mut write_gate, mut hau0_lock, mut usb_lock, frm, now_us)
          running = false; break
        end
      end
    end
    if has_pending_mm
      forward_input_event_now!(mut rx, mut ctrl, mut rfb_lock, messages.InputEvent::MouseMove(pm_x, pm_y, pm_abs))
    end
  end
  ctrl.lock! do |mut c| c.alive = false end
  signal_wake_pipe(rx.wake_w)
  rx.ctl.close!
end
