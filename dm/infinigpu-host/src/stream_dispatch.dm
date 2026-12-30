# InfiniGPU Host — Wire Protocol Opcode Dispatcher & Initial Viewer Frame Builders
# Owns:    Initial viewer frame constructors (`MonitorLayout`, `CursorShape`, `VideoFrame`) and `handle_client_frame!`.
# Flow:    stream_server/viewer_pipeline -> stream_dispatch.handle_client_frame! -> protocol reply frames
# Failure: Malformed JSON/binary payloads are ignored or return structured error frames (never panic).
# Debug:   INFINIGPU_DEBUG=input|net; decodes message types via `debug_trace.msg_type_name`.

module InfiniGpuHostStreamDispatch

import infinigpu_proto.frame as frame
import infinigpu_proto.packets as packets
import infinigpu_proto.messages as messages
import infinigpu_proto.validation as val
import infinigpu_proto.rpc as rpc
import abr_arbiter as abr_arb
import hw_ffi as hw
import host_state as hstate
import hyperion_bridge as hyp
import stream_auth as sauth

pub def build_monitor_layout_for_size(seq: UInt32, width: UInt16, height: UInt16) -> messages.Frame
  mut mons = Array[messages.MonitorInfo].new
  mons.push!(messages.MonitorInfo.new(
    id: 0_u8, name: "InfiniGPU-0", width: width, height: height, x: 0_i32, y: 0_i32, primary: true
  ))
  layout = messages.MonitorLayoutMsg.new(monitors: mons)
  messages.Frame.from_json_str(frame.MsgType::MonitorLayout, seq, layout.to_json)
end

pub def build_monitor_layout_frame!(mut sess: sauth.StreamSession) -> messages.Frame
  build_monitor_layout_for_size(sess.next_seq!, sess.width, sess.height)
end

pub def build_cursor_snapshot_frame(seq: UInt32, cur: hyp.Hfb0CursorSnapshot) -> messages.Frame
  pkt = messages.CursorShapePacket.new(
    width: cur.width, height: cur.height, hotspot_x: cur.hotspot_x, hotspot_y: cur.hotspot_y,
    visible: cur.visible, rgba: cur.rgba
  )
  messages.Frame.create(frame.MsgType::CursorShape, seq, pkt.encode)
end

pub def build_default_cursor_frame!(mut sess: sauth.StreamSession) -> messages.Frame
  mut rgba = Array[UInt8].with_capacity(1024_u64)
  for y in 0...16
    for x in 0...16
      if x <= y && x < 12 && y < 12
        rgba.push!(255_u8); rgba.push!(255_u8); rgba.push!(255_u8); rgba.push!(255_u8)
      else
        rgba.push!(0_u8); rgba.push!(0_u8); rgba.push!(0_u8); rgba.push!(0_u8)
      end
    end
  end
  cur = messages.CursorShapePacket.new(width: 16_u16, height: 16_u16, hotspot_x: 0_u16, hotspot_y: 0_u16, visible: true, rgba: rgba)
  messages.Frame.create(frame.MsgType::CursorShape, sess.next_seq!, cur.encode)
end

pub def build_video_frame!(
  mut sess: sauth.StreamSession,
  mut state: hstate.HostState,
  now_us: UInt64,
  force_keyframe: Bool
) -> messages.Frame
  sess.frame_id = sess.frame_id + 1_u64
  gen_w: UInt16 = if sess.width > 128_u16 && frame.video_codec_to_u8(sess.codec) != 2_u8 then 64_u16 else sess.width end
  gen_h: UInt16 = if sess.height > 128_u16 && frame.video_codec_to_u8(sess.codec) != 2_u8 then 64_u16 else sess.height end
  bgra = hw.generate_test_frame_bgra(gen_w, gen_h, sess.frame_id)
  encoded = hw.encode_frame_payload(sess.codec, sess.width, sess.height, force_keyframe, bgra.as_bytes)
  encode_us: UInt32 = 250_u32
  sess.enc_stats.record_frame!(encode_us, encoded.size)
  state.encoder_stats.record_frame!(encode_us, encoded.size)
  pkt = messages.VideoFramePacket.new(
    frame_id: sess.frame_id, timestamp_us: now_us, encode_us: encode_us,
    width: sess.width, height: sess.height, codec: sess.codec,
    is_keyframe: force_keyframe, data: encoded
  )
  messages.Frame.create(frame.MsgType::VideoFrame, sess.next_seq!, pkt.encode)
end

pub def build_initial_viewer_frames!(
  mut sess: sauth.StreamSession,
  mut state: hstate.HostState,
  now_us: UInt64
) -> Array[messages.Frame]
  mut out = Array[messages.Frame].new
  out.push!(build_monitor_layout_frame!(mut sess))
  out.push!(build_default_cursor_frame!(mut sess))
  out.push!(build_video_frame!(mut sess, mut state, now_us, true))
  out
end

# ============================================================================
# Modular Per-Opcode Dispatch Helpers
# ============================================================================

def handle_cuda_rpc!(mut sess: sauth.StreamSession, state: hstate.HostState, payload: Bytes) -> messages.Frame
  req = match rpc.decode_cuda_req(payload)
  when Ok(r)  then r
  when Err(_)
    eb = match rpc.encode_cuda_resp(rpc.CudaRpcResp::CudaError(1_i32, "invalid CUDA RPC request"))
    when Ok(b)  then b
    when Err(_) then Array[UInt8].new
    end
    return messages.Frame.create(frame.MsgType::CudaRpcResp, sess.next_seq!, eb)
  end

  resp = match req
  when rpc.CudaRpcReq::CudaInit(_)          then rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::DriverGetVersion     then rpc.CudaRpcResp::DriverVersion(12040_i32)
  when rpc.CudaRpcReq::DeviceGetCount       then rpc.CudaRpcResp::DeviceCount(state.gpus.size.to_i32)
  when rpc.CudaRpcReq::DeviceGetName(ord)
    if ord >= 0_i32 && ord.to_u64 < state.gpus.size then rpc.CudaRpcResp::DeviceName(state.gpus[ord.to_i64].info.name.clone)
    else rpc.CudaRpcResp::CudaError(101_i32, "invalid CUDA device ordinal") end
  when rpc.CudaRpcReq::DeviceTotalMem(ord)
    if ord >= 0_i32 && ord.to_u64 < state.gpus.size then rpc.CudaRpcResp::DeviceTotalMemResp(state.gpus[ord.to_i64].ledger.total_mb * 1_048_576_u64)
    else rpc.CudaRpcResp::CudaError(101_i32, "invalid CUDA device ordinal") end
  when rpc.CudaRpcReq::DeviceGetAttribute(ord, _attr)
    if ord >= 0_i32 && ord.to_u64 < state.gpus.size then rpc.CudaRpcResp::DeviceAttribute(1_i32)
    else rpc.CudaRpcResp::CudaError(101_i32, "invalid CUDA device ordinal") end
  when rpc.CudaRpcReq::CtxCreate(_, _)
    h = sess.cuda_next_handle; sess.cuda_next_handle = h + 1_u64; rpc.CudaRpcResp::CtxCreated(h)
  when rpc.CudaRpcReq::CtxDestroy(_), rpc.CudaRpcReq::CtxSynchronize(_),
       rpc.CudaRpcReq::MemFree(_, _), rpc.CudaRpcReq::StreamDestroy(_, _),
       rpc.CudaRpcReq::StreamSynchronize(_, _), rpc.CudaRpcReq::EventDestroy(_, _),
       rpc.CudaRpcReq::EventRecord(_, _, _), rpc.CudaRpcReq::EventSynchronize(_, _)
    rpc.CudaRpcResp::CudaOk
  when rpc.CudaRpcReq::MemAlloc(_, bytes)
    if bytes > 0_u64
      h = sess.cuda_next_handle; sess.cuda_next_handle = h + 1_u64; rpc.CudaRpcResp::MemAllocated(h * 4096_u64)
    else
      rpc.CudaRpcResp::CudaError(1_i32, "zero-sized allocation")
    end
  when rpc.CudaRpcReq::StreamCreate(_, _)
    h = sess.cuda_next_handle; sess.cuda_next_handle = h + 1_u64; rpc.CudaRpcResp::StreamCreated(h)
  when rpc.CudaRpcReq::EventCreate(_, _)
    h = sess.cuda_next_handle; sess.cuda_next_handle = h + 1_u64; rpc.CudaRpcResp::EventCreated(h)
  when rpc.CudaRpcReq::EventElapsedTime(_, _, _)
    rpc.CudaRpcResp::EventElapsedBits(0_u32)
  when _
    rpc.CudaRpcResp::CudaError(801_i32, "CUDA operation requires active host CUDA context")
  end

  encoded = match rpc.encode_cuda_resp(resp)
  when Ok(b)  then b
  when Err(_) then Array[UInt8].new
  end
  messages.Frame.create(frame.MsgType::CudaRpcResp, sess.next_seq!, encoded)
end

def handle_client_input!(
  mut sess: sauth.StreamSession,
  mut state: hstate.HostState,
  payload: Array[UInt8],
  now_us: UInt64,
  mut replies: Array[messages.Frame]
)
  s = match sauth.bytes_to_utf8_string(payload)
  when Ok(v)  then v
  when Err(_) then return
  end
  ev = match messages.input_event_from_json(s)
  when Ok(e)  then e
  when Err(_) then return
  end
  match ev
  when messages.InputEvent::MouseMove(x, y, abs)
    if abs
      _ = sess.coalescer.push_absolute!(val.clamp_coord(x, sess.width), val.clamp_coord(y, sess.height))
    else
      rx = if x < -4096_i32 then -4096_i32 elsif x > 4096_i32 then 4096_i32 else x end
      ry = if y < -4096_i32 then -4096_i32 elsif y > 4096_i32 then 4096_i32 else y end
      _ = sess.coalescer.push_relative!(rx, ry)
    end
  when messages.InputEvent::Resize(w, h)
    sess.coalescer.clear!
    nw = abr_arb.clamp_negotiated_width(w)
    nh = abr_arb.clamp_negotiated_height(h)
    sess.width = nw; sess.height = nh
    sess.abr.on_resize!(nw, nh)
    replies.push!(build_monitor_layout_frame!(mut sess))
    replies.push!(build_video_frame!(mut sess, mut state, now_us, true))
  when messages.InputEvent::SelectDisplay(did)
    sess.coalescer.clear!
    sess.active_display = abr_arb.clamp_display_selection(did, 4_u8)
  when messages.InputEvent::Clipboard(txt)
    sess.coalescer.clear!
    sess.clipboard_mime = "text/plain;charset=utf-8"
    sess.clipboard_data = txt.as_bytes.to_array
  when _
    sess.coalescer.clear!
  end
  sess.input_events_forwarded = sess.input_events_forwarded + 1_u64
end

def handle_client_file_transfer!(
  mut sess: sauth.StreamSession,
  frm: messages.Frame,
  mut replies: Array[messages.Frame]
)
  match frm.msg_type
  when frame.MsgType::FileTransferStart
    match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.FileTransferStart.from_json(s)
      when Ok(ft)
        ack = if sauth.safe_file_transfer_path?(ft.rel_path)
          messages.FileTransferAck.new(transfer_id: ft.transfer_id, ok: true, message: "accepted", guest_path: Some("/infinibay/shared/#{ft.rel_path}"))
        else
          messages.FileTransferAck.new(transfer_id: ft.transfer_id, ok: false, message: "rejected unsafe rel_path", guest_path: None)
        end
        replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
      when Err(_) then ()
      end
    when Err(_) then ()
    end
  when frame.MsgType::FileTransferChunk
    _ = messages.FileTransferChunkPacket.decode(frm.payload.as_bytes)
  when frame.MsgType::FileTransferEnd
    match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.FileTransferEnd.from_json(s)
      when Ok(fe)
        sess.file_transfers_completed = sess.file_transfers_completed + 1_u32
        ack = messages.FileTransferAck.new(transfer_id: fe.transfer_id, ok: true, message: "completed", guest_path: None)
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
        ack = messages.FileTransferAck.new(transfer_id: fc.transfer_id, ok: true, message: "cancelled", guest_path: None)
        replies.push!(messages.Frame.from_json_str(frame.MsgType::FileTransferAck, sess.next_seq!, ack.to_json))
      when Err(_) then ()
      end
    when Err(_) then ()
    end
  when _
    ()
  end
end

def handle_client_usb_control!(mut sess: sauth.StreamSession, payload: Array[UInt8], mut replies: Array[messages.Frame])
  s = match sauth.bytes_to_utf8_string(payload)
  when Ok(v)  then v
  when Err(_) then return
  end
  uc = match messages.UsbRedirControl.from_json(s)
  when Ok(u)  then u
  when Err(_) then return
  end
  resp_act = if !packets.valid_usb_slot?(uc.slot)
    frame.UsbRedirAction::UsbError
  else
    match uc.action
    when frame.UsbRedirAction::UsbAttach then sess.active_usb_slots[uc.slot.to_i64] = true; frame.UsbRedirAction::UsbAck
    when frame.UsbRedirAction::UsbDetach then sess.active_usb_slots[uc.slot.to_i64] = false; frame.UsbRedirAction::UsbAck
    when _                               then frame.UsbRedirAction::UsbAck
    end
  end
  ack = messages.UsbRedirControl.new(slot: uc.slot, action: resp_act, vendor_id: uc.vendor_id, product_id: uc.product_id, label: uc.label)
  replies.push!(messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, sess.next_seq!, ack.to_json))
end

pub def handle_client_frame!(
  mut sess: sauth.StreamSession,
  mut state: hstate.HostState,
  frm: messages.Frame,
  now_us: UInt64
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
    handle_client_input!(mut sess, mut state, frm.payload, now_us, mut replies)
  when frame.MsgType::BitrateFeedback
    match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(s)
      match messages.BitrateFeedback.from_json(s)
      when Ok(fb) then _ = sess.abr.on_feedback_at!(fb.dropped_frames, fb.rtt_us, 0_u64, now_us / 1000_u64)
      when Err(_) then ()
      end
    when Err(_) then ()
    end
  when frame.MsgType::ClipboardUpdate
    if frm.payload.size <= 1_048_576_u64 && sauth.bytes_to_utf8_string(frm.payload).ok?
      sess.clipboard_mime = "text/plain;charset=utf-8"
      sess.clipboard_data = frm.payload
    end
  when frame.MsgType::ClipboardData
    match messages.ClipboardPayload.decode(frm.payload.as_bytes)
    when Ok(cp) then sess.clipboard_mime = cp.mime; sess.clipboard_data = cp.data
    when Err(_) then ()
    end
  when frame.MsgType::CursorShape
    match messages.CursorShapePacket.decode(frm.payload.as_bytes)
    when Ok(cur)
      sess.last_cursor_w = cur.width; sess.last_cursor_h = cur.height; sess.last_cursor_visible = cur.visible
    when Err(_) then ()
    end
  when frame.MsgType::AudioPacket, frame.MsgType::AudioInPacket
    match messages.AudioPacket.decode(frm.payload.as_bytes)
    when Ok(_)  then sess.audio_packets_seen = sess.audio_packets_seen + 1_u64
    when Err(_) then ()
    end
  when frame.MsgType::MonitorLayout
    match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(s)  then _ = messages.MonitorLayoutMsg.from_json(s)
    when Err(_) then ()
    end
  when frame.MsgType::FileTransferStart, frame.MsgType::FileTransferChunk,
       frame.MsgType::FileTransferEnd, frame.MsgType::FileTransferCancel
    handle_client_file_transfer!(mut sess, frm, mut replies)
  when frame.MsgType::UsbRedirControl
    handle_client_usb_control!(mut sess, frm.payload, mut replies)
  when frame.MsgType::UsbRedirData
    _ = messages.UsbRedirDataPacket.decode(frm.payload.as_bytes)
  when frame.MsgType::VramReclaimAck
    match sauth.bytes_to_utf8_string(frm.payload)
    when Ok(s)  then _ = messages.VramReclaimAck.from_json(s)
    when Err(_) then ()
    end
  when frame.MsgType::CudaRpcReq
    replies.push!(handle_cuda_rpc!(mut sess, state, frm.payload.as_bytes))
  when frame.MsgType::GpuVkBinReq
    match rpc.decode_vk_rpc_header(frm.payload.as_bytes)
    when Ok(vh)
      hdr = rpc.encode_vk_rpc_header(vh.opcode)
      mut pl = Array[UInt8].with_capacity(4_u64)
      pl.push!(hdr[0]); pl.push!(hdr[1]); pl.push!(hdr[2]); pl.push!(0_u8)
      replies.push!(messages.Frame.create(frame.MsgType::GpuVkBinResp, sess.next_seq!, pl))
    when Err(_) then ()
    end
  when _
    ()
  end
  replies
end
