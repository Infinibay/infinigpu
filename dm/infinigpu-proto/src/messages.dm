# InfiniGPU Wire Protocol — Owned Frame/Packet Codecs & JSON Control Messages
#
# Full wire-format parity with Rust `infinigpu-proto/src/lib.rs`:
#   - Owned `Frame`, `VideoFramePacket`, `AudioPacket`, `CursorShapePacket`,
#     `ClipboardPayload`, `FileTransferChunkPacket`, `UsbRedirDataPacket`
#   - Serde-compatible JSON codecs for `AuthHello`, `AuthAck`, `VramReclaimRequest`,
#     `VramReclaimAck`, `MonitorInfo`, `MonitorLayoutMsg`, `BitrateFeedback`,
#     `InputEvent` (all 8 variants), `PingPong`, `FileTransferStart/End/Ack/Cancel`,
#     `UsbRedirControl`, and `GpuTelemetryEntry`.

module InfiniGpuMessages

import std.core.endian as endian
import std.data.json as json
import std.text.unicode as unicode
import frame as frame
import packets as packets

# ============================================================================
# Owned Frame Codec
# ============================================================================

pub struct Frame
  msg_type: frame.MsgType
  flags: UInt16
  seq: UInt32
  payload: Array[UInt8]
end

impl Frame
  pub def create(msg_type: frame.MsgType, seq: UInt32, payload: Array[UInt8]) -> Frame
    Frame.new(msg_type: msg_type, flags: 0_u16, seq: seq, payload: payload)
  end

  pub def from_json_str(msg_type: frame.MsgType, seq: UInt32, json_str: StrView) -> Frame
    Frame.new(msg_type: msg_type, flags: 0_u16, seq: seq, payload: json_str.as_bytes.to_array)
  end

  pub def encode_wire -> Result[Array[UInt8], frame.WireError]
    plen = @payload.size
    hdr = try frame.encode_frame_header(@msg_type, @flags, plen, @seq)
    total = frame.frame_wire_len(plen)
    mut out = Array[UInt8].with_capacity(total)
    i = 0
    while i < 16
      out.push!(hdr[i])
      i += 1
    end
    mut j: Size = 0_u64
    while j < plen
      out.push!(@payload[j.to_i64])
      j += 1_u64
    end
    Ok(out)
  end
end

pub def decode_frame_limited(buf: Bytes, max_payload: UInt64) -> Result[Frame, frame.WireError]
  span = try frame.parse_frame_span_limited(buf, max_payload)
  mt = try span.header.message_type
  pl = span.payload_bytes(buf).to_array
  Ok(Frame.new(msg_type: mt, flags: span.header.flags, seq: span.header.seq, payload: pl))
end

pub def decode_frame(buf: Bytes) -> Result[Frame, frame.WireError]
  decode_frame_limited(buf, frame.MAX_PAYLOAD_LEN)
end

# ============================================================================
# Owned Binary Streaming & Control Packets
# ============================================================================

pub struct VideoFramePacket
  frame_id: UInt64
  timestamp_us: UInt64
  encode_us: UInt32
  width: UInt16
  height: UInt16
  codec: frame.VideoCodec
  is_keyframe: Bool
  data: Array[UInt8]
end

impl VideoFramePacket
  pub def encode -> Array[UInt8]
    meta = packets.VideoFrameMeta.create(@frame_id, @timestamp_us, @encode_us, @width, @height, @codec, @is_keyframe)
    mb = meta.encode_meta
    dlen = @data.size
    mut out = Array[UInt8].with_capacity(packets.VIDEO_META_LEN + dlen)
    i = 0
    while i < 26
      out.push!(mb[i])
      i += 1
    end
    mut j: Size = 0_u64
    while j < dlen
      out.push!(@data[j.to_i64])
      j += 1_u64
    end
    out
  end

  pub def decode(buf: Bytes) -> Result[VideoFramePacket, frame.WireError]
    span = try packets.decode_video_span(buf)
    codec = try span.meta.video_codec
    Ok(VideoFramePacket.new(
      frame_id: span.meta.frame_id,
      timestamp_us: span.meta.timestamp_us,
      encode_us: span.meta.encode_us,
      width: span.meta.width,
      height: span.meta.height,
      codec: codec,
      is_keyframe: span.meta.keyframe?,
      data: span.data_bytes(buf).to_array
    ))
  end
end

pub struct AudioPacket
  codec: frame.AudioCodec
  channels: UInt8
  sample_rate: UInt32
  timestamp_us: UInt64
  data: Array[UInt8]
end

impl AudioPacket
  pub def encode -> Array[UInt8]
    meta = packets.AudioPacketMeta.create(@codec, @channels, @sample_rate, @timestamp_us)
    mb = meta.encode_meta
    dlen = @data.size
    mut out = Array[UInt8].with_capacity(packets.AUDIO_META_LEN + dlen)
    i = 0
    while i < 16
      out.push!(mb[i])
      i += 1
    end
    mut j: Size = 0_u64
    while j < dlen
      out.push!(@data[j.to_i64])
      j += 1_u64
    end
    out
  end

  pub def decode(buf: Bytes) -> Result[AudioPacket, frame.WireError]
    span = try packets.decode_audio_span(buf)
    codec = try span.meta.audio_codec
    Ok(AudioPacket.new(
      codec: codec,
      channels: span.meta.channels,
      sample_rate: span.meta.sample_rate,
      timestamp_us: span.meta.timestamp_us,
      data: span.data_bytes(buf).to_array
    ))
  end
end

pub struct CursorShapePacket
  width: UInt16
  height: UInt16
  hotspot_x: UInt16
  hotspot_y: UInt16
  visible: Bool
  rgba: Array[UInt8]
end

impl CursorShapePacket
  pub def encode -> Array[UInt8]
    meta = packets.CursorShapeMeta.create(@width, @height, @hotspot_x, @hotspot_y, @visible)
    mb = meta.encode_meta
    dlen = @rgba.size
    mut out = Array[UInt8].with_capacity(packets.CURSOR_META_LEN + dlen)
    i = 0
    while i < 12
      out.push!(mb[i])
      i += 1
    end
    mut j: Size = 0_u64
    while j < dlen
      out.push!(@rgba[j.to_i64])
      j += 1_u64
    end
    out
  end

  pub def decode(buf: Bytes) -> Result[CursorShapePacket, frame.WireError]
    span = try packets.decode_cursor_span(buf)
    Ok(CursorShapePacket.new(
      width: span.meta.width,
      height: span.meta.height,
      hotspot_x: span.meta.hotspot_x,
      hotspot_y: span.meta.hotspot_y,
      visible: span.meta.visible?,
      rgba: span.rgba_bytes(buf).to_array
    ))
  end
end

pub struct ClipboardPayload
  mime: String
  data: Array[UInt8]
end

impl ClipboardPayload
  pub def encode -> Result[Array[UInt8], frame.WireError]
    mlen = @mime.byte_len.to_u64
    if mlen > 65_535_u64
      return Err(frame.WireError::PayloadTooLarge(mlen))
    end
    dlen = @data.size
    if dlen > frame.MAX_CLIPBOARD_BYTES
      return Err(frame.WireError::PayloadTooLarge(dlen))
    end
    total = packets.clipboard_wire_len(mlen, dlen)
    mut out = Array[UInt8].with_capacity(total)
    ml = endian.write_le_u16(mlen.to_u16)
    out.push!(ml[0])
    out.push!(ml[1])
    i = 0
    while i < @mime.byte_len
      out.push!(@mime[i])
      i += 1
    end
    mut j: Size = 0_u64
    while j < dlen
      out.push!(@data[j.to_i64])
      j += 1_u64
    end
    Ok(out)
  end

  pub def decode(buf: Bytes) -> Result[ClipboardPayload, frame.WireError]
    view = try packets.decode_clipboard_view(buf)
    mut mime = String.with_capacity(view.mime.size.to_i64)
    mut i: Size = 0_u64
    while i < view.mime.size
      mime.push_byte!(view.mime.byte_at(i))
      i += 1_u64
    end
    if !unicode.valid?(mime)
      return Err(frame.WireError::InvalidData(frame.ERR_CODE_INVALID_UTF8))
    end
    Ok(ClipboardPayload.new(mime: mime, data: view.data.to_array))
  end
end

pub struct FileTransferChunkPacket
  transfer_id: UInt32
  data: Array[UInt8]
end

impl FileTransferChunkPacket
  pub def encode -> Array[UInt8]
    hdr = packets.encode_file_chunk_header(@transfer_id)
    dlen = @data.size
    mut out = Array[UInt8].with_capacity(4_u64 + dlen)
    out.push!(hdr[0])
    out.push!(hdr[1])
    out.push!(hdr[2])
    out.push!(hdr[3])
    mut j: Size = 0_u64
    while j < dlen
      out.push!(@data[j.to_i64])
      j += 1_u64
    end
    out
  end

  pub def decode(buf: Bytes) -> Result[FileTransferChunkPacket, frame.WireError]
    view = try packets.decode_file_chunk_view(buf)
    Ok(FileTransferChunkPacket.new(transfer_id: view.transfer_id, data: view.data.to_array))
  end
end

pub struct UsbRedirDataPacket
  slot: UInt8
  data: Array[UInt8]
end

impl UsbRedirDataPacket
  pub def encode -> Array[UInt8]
    dlen = @data.size
    mut out = Array[UInt8].with_capacity(1_u64 + dlen)
    out.push!(@slot)
    mut j: Size = 0_u64
    while j < dlen
      out.push!(@data[j.to_i64])
      j += 1_u64
    end
    out
  end

  pub def decode(buf: Bytes) -> Result[UsbRedirDataPacket, frame.WireError]
    view = try packets.decode_usb_data_view(buf)
    Ok(UsbRedirDataPacket.new(slot: view.slot, data: view.data.to_array))
  end
end

# ============================================================================
# Serde-Compatible JSON Control Payloads
# ============================================================================

def video_codec_json_str(c: frame.VideoCodec) -> StrView
  match c
  when frame.VideoCodec::H264    then "H264"
  when frame.VideoCodec::Hevc    then "Hevc"
  when frame.VideoCodec::RawBgra then "RawBgra"
  when frame.VideoCodec::Av1     then "Av1"
  end
end

def parse_video_codec_json(s: StrView) -> Option[frame.VideoCodec]
  if s == "H264" then Some(frame.VideoCodec::H264)
  elsif s == "Hevc" then Some(frame.VideoCodec::Hevc)
  elsif s == "RawBgra" then Some(frame.VideoCodec::RawBgra)
  elsif s == "Av1" then Some(frame.VideoCodec::Av1)
  else None
  end
end

def parse_client_kind_json(s: StrView) -> Option[frame.ClientKind]
  if s == "viewer" then Some(frame.ClientKind::Viewer)
  elsif s == "guest_icd" then Some(frame.ClientKind::GuestIcd)
  elsif s == "guest_agent" then Some(frame.ClientKind::GuestAgent)
  else None
  end
end

def parse_usb_action_json(s: StrView) -> Option[frame.UsbRedirAction]
  if s == "attach" then Some(frame.UsbRedirAction::UsbAttach)
  elsif s == "detach" then Some(frame.UsbRedirAction::UsbDetach)
  elsif s == "ack" then Some(frame.UsbRedirAction::UsbAck)
  elsif s == "error" then Some(frame.UsbRedirAction::UsbError)
  else None
  end
end

pub struct AuthHello
  ticket: String
  client_kind: frame.ClientKind
  vm_id: String
  preferred_gpu: Option[UInt32]
  preferred_codec: Option[frame.VideoCodec]
  width: Option[UInt16]
  height: Option[UInt16]
  fps: Option[UInt16]
  vram_min_mb: Option[UInt64]
  vram_max_mb: Option[UInt64]
  session_token: Option[String]
end

impl AuthHello
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_str!("ticket", @ticket)
    jb.kv_str!("client_kind", frame.client_kind_str(@client_kind))
    jb.kv_str!("vm_id", @vm_id)
    match @preferred_gpu
    when Some(v) then jb.kv_i64!("preferred_gpu", v.to_i64)
    when None    then jb.kv_null!("preferred_gpu")
    end
    match @preferred_codec
    when Some(c) then jb.kv_str!("preferred_codec", video_codec_json_str(c))
    when None    then jb.kv_null!("preferred_codec")
    end
    match @width
    when Some(v) then jb.kv_i64!("width", v.to_i64)
    when None    then jb.kv_null!("width")
    end
    match @height
    when Some(v) then jb.kv_i64!("height", v.to_i64)
    when None    then jb.kv_null!("height")
    end
    match @fps
    when Some(v) then jb.kv_i64!("fps", v.to_i64)
    when None    then jb.kv_null!("fps")
    end
    match @vram_min_mb
    when Some(v) then jb.kv_i64!("vram_min_mb", v.to_i64)
    when None    then jb.kv_null!("vram_min_mb")
    end
    match @vram_max_mb
    when Some(v) then jb.kv_i64!("vram_max_mb", v.to_i64)
    when None    then jb.kv_null!("vram_max_mb")
    end
    match @session_token
    when Some(t) then jb.kv_str!("session_token", t)
    when None    then ()
    end
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[AuthHello, String]
    return Err("invalid JSON") if !json.valid?(raw)
    ticket = match json.get_str(raw, "ticket")
    when Some(v) then v
    when None    then return Err("missing ticket")
    end
    ck_s = match json.get_str(raw, "client_kind")
    when Some(v) then v
    when None    then return Err("missing client_kind")
    end
    ck = match parse_client_kind_json(ck_s)
    when Some(v) then v
    when None    then return Err("invalid client_kind")
    end
    vm_id = match json.get_str(raw, "vm_id")
    when Some(v) then v
    when None    then return Err("missing vm_id")
    end
    pgpu = match json.get_i64(raw, "preferred_gpu")
    when Some(v) then if v >= 0 then Some(v.to_u32) else None end
    when None    then None
    end
    pcodec = match json.get_str(raw, "preferred_codec")
    when Some(s) then parse_video_codec_json(s)
    when None    then None
    end
    w = match json.get_i64(raw, "width")
    when Some(v) then if v >= 0 && v <= 65535 then Some(v.to_u16) else None end
    when None    then None
    end
    h = match json.get_i64(raw, "height")
    when Some(v) then if v >= 0 && v <= 65535 then Some(v.to_u16) else None end
    when None    then None
    end
    fps = match json.get_i64(raw, "fps")
    when Some(v) then if v >= 0 && v <= 65535 then Some(v.to_u16) else None end
    when None    then None
    end
    vmin = match json.get_i64(raw, "vram_min_mb")
    when Some(v) then if v >= 0 then Some(v.to_u64) else None end
    when None    then None
    end
    vmax = match json.get_i64(raw, "vram_max_mb")
    when Some(v) then if v >= 0 then Some(v.to_u64) else None end
    when None    then None
    end
    stok = json.get_str(raw, "session_token")
    Ok(AuthHello.new(
      ticket: ticket,
      client_kind: ck,
      vm_id: vm_id,
      preferred_gpu: pgpu,
      preferred_codec: pcodec,
      width: w,
      height: h,
      fps: fps,
      vram_min_mb: vmin,
      vram_max_mb: vmax,
      session_token: stok
    ))
  end
end

pub struct AuthAck
  ok: Bool
  session_id: String
  gpu_index: UInt32
  gpu_name: String
  render_node: String
  vram_quota_mb: UInt64
  vram_min_mb: UInt64
  vram_max_mb: UInt64
  vram_current_mb: UInt64
  codec: frame.VideoCodec
  width: UInt16
  height: UInt16
  fps: UInt16
  error: Option[String]
  session_token: Option[String]
end

impl AuthAck
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_bool!("ok", @ok)
    jb.kv_str!("session_id", @session_id)
    jb.kv_i64!("gpu_index", @gpu_index.to_i64)
    jb.kv_str!("gpu_name", @gpu_name)
    jb.kv_str!("render_node", @render_node)
    jb.kv_i64!("vram_quota_mb", @vram_quota_mb.to_i64)
    jb.kv_i64!("vram_min_mb", @vram_min_mb.to_i64)
    jb.kv_i64!("vram_max_mb", @vram_max_mb.to_i64)
    jb.kv_i64!("vram_current_mb", @vram_current_mb.to_i64)
    jb.kv_str!("codec", video_codec_json_str(@codec))
    jb.kv_i64!("width", @width.to_i64)
    jb.kv_i64!("height", @height.to_i64)
    jb.kv_i64!("fps", @fps.to_i64)
    match @error
    when Some(e) then jb.kv_str!("error", e)
    when None    then jb.kv_null!("error")
    end
    match @session_token
    when Some(t) then jb.kv_str!("session_token", t)
    when None    then ()
    end
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[AuthAck, String]
    return Err("invalid JSON") if !json.valid?(raw)
    ok = match json.get_bool(raw, "ok") when Some(v) then v when None then return Err("missing ok") end
    sid = match json.get_str(raw, "session_id") when Some(v) then v when None then return Err("missing session_id") end
    gidx = match json.get_i64(raw, "gpu_index") when Some(v) then v.to_u32 when None then return Err("missing gpu_index") end
    gname = match json.get_str(raw, "gpu_name") when Some(v) then v when None then return Err("missing gpu_name") end
    rnode = match json.get_str(raw, "render_node") when Some(v) then v when None then return Err("missing render_node") end
    vq = match json.get_i64(raw, "vram_quota_mb") when Some(v) then v.to_u64 when None then return Err("missing vram_quota_mb") end
    vmin = (json.get_i64(raw, "vram_min_mb") ?? 0).to_u64
    vmax = (json.get_i64(raw, "vram_max_mb") ?? 0).to_u64
    vcur = (json.get_i64(raw, "vram_current_mb") ?? 0).to_u64
    cs = match json.get_str(raw, "codec") when Some(v) then v when None then return Err("missing codec") end
    codec = match parse_video_codec_json(cs) when Some(v) then v when None then return Err("invalid codec") end
    w = match json.get_i64(raw, "width") when Some(v) then v.to_u16 when None then return Err("missing width") end
    h = match json.get_i64(raw, "height") when Some(v) then v.to_u16 when None then return Err("missing height") end
    fps = match json.get_i64(raw, "fps") when Some(v) then v.to_u16 when None then return Err("missing fps") end
    err_opt = json.get_str(raw, "error")
    tok_opt = json.get_str(raw, "session_token")
    Ok(AuthAck.new(
      ok: ok, session_id: sid, gpu_index: gidx, gpu_name: gname, render_node: rnode,
      vram_quota_mb: vq, vram_min_mb: vmin, vram_max_mb: vmax, vram_current_mb: vcur,
      codec: codec, width: w, height: h, fps: fps, error: err_opt, session_token: tok_opt
    ))
  end
end

pub struct VramReclaimRequest
  context_id: UInt64
  current_mb: UInt64
  target_mb: UInt64
  reclaim_mb: UInt64
  urgency: UInt8
end

impl VramReclaimRequest
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("context_id", @context_id.to_i64)
    jb.kv_i64!("current_mb", @current_mb.to_i64)
    jb.kv_i64!("target_mb", @target_mb.to_i64)
    jb.kv_i64!("reclaim_mb", @reclaim_mb.to_i64)
    jb.kv_i64!("urgency", @urgency.to_i64)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[VramReclaimRequest, String]
    return Err("invalid JSON") if !json.valid?(raw)
    cid = match json.get_i64(raw, "context_id") when Some(v) then v.to_u64 when None then return Err("missing context_id") end
    cur = match json.get_i64(raw, "current_mb") when Some(v) then v.to_u64 when None then return Err("missing current_mb") end
    tgt = match json.get_i64(raw, "target_mb") when Some(v) then v.to_u64 when None then return Err("missing target_mb") end
    rec = match json.get_i64(raw, "reclaim_mb") when Some(v) then v.to_u64 when None then return Err("missing reclaim_mb") end
    urg = match json.get_i64(raw, "urgency") when Some(v) then v.to_u8 when None then return Err("missing urgency") end
    Ok(VramReclaimRequest.new(context_id: cid, current_mb: cur, target_mb: tgt, reclaim_mb: rec, urgency: urg))
  end
end

pub struct VramReclaimAck
  context_id: UInt64
  released_mb: UInt64
  new_current_mb: UInt64
end

impl VramReclaimAck
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("context_id", @context_id.to_i64)
    jb.kv_i64!("released_mb", @released_mb.to_i64)
    jb.kv_i64!("new_current_mb", @new_current_mb.to_i64)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[VramReclaimAck, String]
    return Err("invalid JSON") if !json.valid?(raw)
    cid = match json.get_i64(raw, "context_id") when Some(v) then v.to_u64 when None then return Err("missing context_id") end
    rel = match json.get_i64(raw, "released_mb") when Some(v) then v.to_u64 when None then return Err("missing released_mb") end
    nc = match json.get_i64(raw, "new_current_mb") when Some(v) then v.to_u64 when None then return Err("missing new_current_mb") end
    Ok(VramReclaimAck.new(context_id: cid, released_mb: rel, new_current_mb: nc))
  end
end

pub struct BitrateFeedback
  target_kbps: UInt32
  dropped_frames: UInt32
  rtt_us: UInt64
end

impl BitrateFeedback
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("target_kbps", @target_kbps.to_i64)
    jb.kv_i64!("dropped_frames", @dropped_frames.to_i64)
    jb.kv_i64!("rtt_us", @rtt_us.to_i64)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[BitrateFeedback, String]
    return Err("invalid JSON") if !json.valid?(raw)
    tk = match json.get_i64(raw, "target_kbps") when Some(v) then v.to_u32 when None then return Err("missing target_kbps") end
    df = match json.get_i64(raw, "dropped_frames") when Some(v) then v.to_u32 when None then return Err("missing dropped_frames") end
    rt = match json.get_i64(raw, "rtt_us") when Some(v) then v.to_u64 when None then return Err("missing rtt_us") end
    Ok(BitrateFeedback.new(target_kbps: tk, dropped_frames: df, rtt_us: rt))
  end
end

pub struct MonitorInfo
  id: UInt8
  name: String
  width: UInt16
  height: UInt16
  x: Int32
  y: Int32
  primary: Bool
end

impl MonitorInfo
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("id", @id.to_i64)
    jb.kv_str!("name", @name)
    jb.kv_i64!("width", @width.to_i64)
    jb.kv_i64!("height", @height.to_i64)
    jb.kv_i64!("x", @x.to_i64)
    jb.kv_i64!("y", @y.to_i64)
    jb.kv_bool!("primary", @primary)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[MonitorInfo, String]
    return Err("invalid JSON") if !json.valid?(raw)
    id = match json.get_i64(raw, "id") when Some(v) then v.to_u8 when None then return Err("missing id") end
    nm = match json.get_str(raw, "name") when Some(v) then v when None then return Err("missing name") end
    w = match json.get_i64(raw, "width") when Some(v) then v.to_u16 when None then return Err("missing width") end
    h = match json.get_i64(raw, "height") when Some(v) then v.to_u16 when None then return Err("missing height") end
    x = match json.get_i64(raw, "x") when Some(v) then v.to_i32 when None then return Err("missing x") end
    y = match json.get_i64(raw, "y") when Some(v) then v.to_i32 when None then return Err("missing y") end
    pri = match json.get_bool(raw, "primary") when Some(v) then v when None then return Err("missing primary") end
    Ok(MonitorInfo.new(id: id, name: nm, width: w, height: h, x: x, y: y, primary: pri))
  end
end

pub struct MonitorLayoutMsg
  monitors: Array[MonitorInfo]
end

impl MonitorLayoutMsg
  pub def to_json -> String
    mut arr = String.with_capacity(128)
    arr << "["
    mut i: Size = 0_u64
    while i < @monitors.size
      arr << "," if i > 0_u64
      arr << @monitors[i.to_i64].to_json
      i += 1_u64
    end
    arr << "]"
    mut jb = json.JsonBuilder.object
    jb.kv_raw!("monitors", arr)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[MonitorLayoutMsg, String]
    return Err("invalid JSON") if !json.valid?(raw)
    mons_raw = match json.get_raw(raw, "monitors")
    when Some(v) then v
    when None    then return Err("missing monitors")
    end
    n = json.array_len(mons_raw)
    return Err("invalid monitors array") if n < 0
    mut out = Array[MonitorInfo].with_capacity(n.to_size)
    mut i = 0
    while i < n
      elem = match json.array_get(mons_raw, i)
      when Some(v) then v
      when None    then return Err("missing monitor element")
      end
      m = try MonitorInfo.from_json(elem)
      out.push!(m)
      i += 1
    end
    Ok(MonitorLayoutMsg.new(monitors: out))
  end
end

pub struct PingPong
  client_ts_us: UInt64
  server_ts_us: UInt64
end

impl PingPong
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("client_ts_us", @client_ts_us.to_i64)
    jb.kv_i64!("server_ts_us", @server_ts_us.to_i64)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[PingPong, String]
    return Err("invalid JSON") if !json.valid?(raw)
    c = match json.get_i64(raw, "client_ts_us") when Some(v) then v.to_u64 when None then return Err("missing client_ts_us") end
    s = match json.get_i64(raw, "server_ts_us") when Some(v) then v.to_u64 when None then return Err("missing server_ts_us") end
    Ok(PingPong.new(client_ts_us: c, server_ts_us: s))
  end
end

pub struct FileTransferStart
  transfer_id: UInt32
  rel_path: String
  total_bytes: UInt64
  delete: Bool
end

impl FileTransferStart
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("transfer_id", @transfer_id.to_i64)
    jb.kv_str!("rel_path", @rel_path)
    jb.kv_i64!("total_bytes", @total_bytes.to_i64)
    jb.kv_bool!("delete", @delete)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[FileTransferStart, String]
    return Err("invalid JSON") if !json.valid?(raw)
    tid = match json.get_i64(raw, "transfer_id") when Some(v) then v.to_u32 when None then return Err("missing transfer_id") end
    rp = match json.get_str(raw, "rel_path") when Some(v) then v when None then return Err("missing rel_path") end
    tb = match json.get_i64(raw, "total_bytes") when Some(v) then v.to_u64 when None then return Err("missing total_bytes") end
    del = json.get_bool(raw, "delete") ?? false
    Ok(FileTransferStart.new(transfer_id: tid, rel_path: rp, total_bytes: tb, delete: del))
  end
end

pub struct FileTransferEnd
  transfer_id: UInt32
end

impl FileTransferEnd
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("transfer_id", @transfer_id.to_i64)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[FileTransferEnd, String]
    return Err("invalid JSON") if !json.valid?(raw)
    tid = match json.get_i64(raw, "transfer_id") when Some(v) then v.to_u32 when None then return Err("missing transfer_id") end
    Ok(FileTransferEnd.new(transfer_id: tid))
  end
end

pub struct FileTransferCancel
  transfer_id: UInt32
end

impl FileTransferCancel
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("transfer_id", @transfer_id.to_i64)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[FileTransferCancel, String]
    return Err("invalid JSON") if !json.valid?(raw)
    tid = match json.get_i64(raw, "transfer_id") when Some(v) then v.to_u32 when None then return Err("missing transfer_id") end
    Ok(FileTransferCancel.new(transfer_id: tid))
  end
end

pub struct FileTransferAck
  transfer_id: UInt32
  ok: Bool
  message: String
  guest_path: Option[String]
end

impl FileTransferAck
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("transfer_id", @transfer_id.to_i64)
    jb.kv_bool!("ok", @ok)
    jb.kv_str!("message", @message)
    match @guest_path
    when Some(gp) then jb.kv_str!("guest_path", gp)
    when None     then jb.kv_null!("guest_path")
    end
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[FileTransferAck, String]
    return Err("invalid JSON") if !json.valid?(raw)
    tid = match json.get_i64(raw, "transfer_id") when Some(v) then v.to_u32 when None then return Err("missing transfer_id") end
    ok = match json.get_bool(raw, "ok") when Some(v) then v when None then return Err("missing ok") end
    msg = match json.get_str(raw, "message") when Some(v) then v when None then return Err("missing message") end
    gp = json.get_str(raw, "guest_path")
    Ok(FileTransferAck.new(transfer_id: tid, ok: ok, message: msg, guest_path: gp))
  end
end

pub struct UsbRedirControl
  slot: UInt8
  action: frame.UsbRedirAction
  vendor_id: Option[UInt16]
  product_id: Option[UInt16]
  label: Option[String]
end

impl UsbRedirControl
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("slot", @slot.to_i64)
    jb.kv_str!("action", frame.usb_action_str(@action))
    match @vendor_id
    when Some(v) then jb.kv_i64!("vendor_id", v.to_i64)
    when None    then jb.kv_null!("vendor_id")
    end
    match @product_id
    when Some(v) then jb.kv_i64!("product_id", v.to_i64)
    when None    then jb.kv_null!("product_id")
    end
    match @label
    when Some(l) then jb.kv_str!("label", l)
    when None    then jb.kv_null!("label")
    end
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[UsbRedirControl, String]
    return Err("invalid JSON") if !json.valid?(raw)
    slot = match json.get_i64(raw, "slot") when Some(v) then v.to_u8 when None then return Err("missing slot") end
    act_s = match json.get_str(raw, "action") when Some(v) then v when None then return Err("missing action") end
    act = match parse_usb_action_json(act_s) when Some(v) then v when None then return Err("invalid action") end
    vid = match json.get_i64(raw, "vendor_id") when Some(v) then Some(v.to_u16) when None then None end
    pid = match json.get_i64(raw, "product_id") when Some(v) then Some(v.to_u16) when None then None end
    lbl = json.get_str(raw, "label")
    Ok(UsbRedirControl.new(slot: slot, action: act, vendor_id: vid, product_id: pid, label: lbl))
  end
end

pub enum InputEvent =
  | MouseMove(Int32, Int32, Bool)
  | MouseButton(UInt8, Bool)
  | MouseWheel(Int16, Int16)
  | Key(UInt32, Bool)
  | Clipboard(String)
  | Resize(UInt16, UInt16)
  | SelectDisplay(UInt8)
  | Stylus(Int32, Int32, Float64, Float64, Float64, UInt32, Bool)

pub def input_event_to_json(ev: InputEvent) -> String
  mut jb = json.JsonBuilder.object
  match ev
  when InputEvent::MouseMove(x, y, abs)
    jb.kv_str!("type", "mouse_move")
    jb.kv_i64!("x", x.to_i64)
    jb.kv_i64!("y", y.to_i64)
    jb.kv_bool!("absolute", abs)
  when InputEvent::MouseButton(btn, pressed)
    jb.kv_str!("type", "mouse_button")
    jb.kv_i64!("button", btn.to_i64)
    jb.kv_bool!("pressed", pressed)
  when InputEvent::MouseWheel(dx, dy)
    jb.kv_str!("type", "mouse_wheel")
    jb.kv_i64!("dx", dx.to_i64)
    jb.kv_i64!("dy", dy.to_i64)
  when InputEvent::Key(scancode, pressed)
    jb.kv_str!("type", "key")
    jb.kv_i64!("scancode", scancode.to_i64)
    jb.kv_bool!("pressed", pressed)
  when InputEvent::Clipboard(text)
    jb.kv_str!("type", "clipboard")
    jb.kv_str!("text", text)
  when InputEvent::Resize(w, h)
    jb.kv_str!("type", "resize")
    jb.kv_i64!("width", w.to_i64)
    jb.kv_i64!("height", h.to_i64)
  when InputEvent::SelectDisplay(id)
    jb.kv_str!("type", "select_display")
    jb.kv_i64!("display_id", id.to_i64)
  when InputEvent::Stylus(x, y, pressure, tx, ty, buttons, in_range)
    jb.kv_str!("type", "stylus")
    jb.kv_i64!("x", x.to_i64)
    jb.kv_i64!("y", y.to_i64)
    jb.kv_f64!("pressure", pressure)
    jb.kv_f64!("tilt_x", tx)
    jb.kv_f64!("tilt_y", ty)
    jb.kv_i64!("buttons", buttons.to_i64)
    jb.kv_bool!("in_range", in_range)
  end
  jb.finish_object!
end

pub def input_event_from_json(raw: StrView) -> Result[InputEvent, String]
  return Err("invalid JSON") if !json.valid?(raw)
  ty = match json.get_str(raw, "type")
  when Some(v) then v
  when None    then return Err("missing type")
  end
  if ty == "mouse_move"
    x = match json.get_i64(raw, "x") when Some(v) then v.to_i32 when None then return Err("missing x") end
    y = match json.get_i64(raw, "y") when Some(v) then v.to_i32 when None then return Err("missing y") end
    abs = match json.get_bool(raw, "absolute") when Some(v) then v when None then return Err("missing absolute") end
    Ok(InputEvent::MouseMove(x, y, abs))
  elsif ty == "mouse_button"
    btn = match json.get_i64(raw, "button") when Some(v) then v.to_u8 when None then return Err("missing button") end
    pr = match json.get_bool(raw, "pressed") when Some(v) then v when None then return Err("missing pressed") end
    Ok(InputEvent::MouseButton(btn, pr))
  elsif ty == "mouse_wheel"
    dx = match json.get_i64(raw, "dx") when Some(v) then v.to_i16 when None then return Err("missing dx") end
    dy = match json.get_i64(raw, "dy") when Some(v) then v.to_i16 when None then return Err("missing dy") end
    Ok(InputEvent::MouseWheel(dx, dy))
  elsif ty == "key"
    sc = match json.get_i64(raw, "scancode") when Some(v) then v.to_u32 when None then return Err("missing scancode") end
    pr = match json.get_bool(raw, "pressed") when Some(v) then v when None then return Err("missing pressed") end
    Ok(InputEvent::Key(sc, pr))
  elsif ty == "clipboard"
    txt = match json.get_str(raw, "text") when Some(v) then v when None then return Err("missing text") end
    Ok(InputEvent::Clipboard(txt))
  elsif ty == "resize"
    w = match json.get_i64(raw, "width") when Some(v) then v.to_u16 when None then return Err("missing width") end
    h = match json.get_i64(raw, "height") when Some(v) then v.to_u16 when None then return Err("missing height") end
    Ok(InputEvent::Resize(w, h))
  elsif ty == "select_display"
    did = match json.get_i64(raw, "display_id") when Some(v) then v.to_u8 when None then return Err("missing display_id") end
    Ok(InputEvent::SelectDisplay(did))
  elsif ty == "stylus"
    x = match json.get_i64(raw, "x") when Some(v) then v.to_i32 when None then return Err("missing x") end
    y = match json.get_i64(raw, "y") when Some(v) then v.to_i32 when None then return Err("missing y") end
    p = match json.get_f64(raw, "pressure") when Some(v) then v when None then return Err("missing pressure") end
    tx = match json.get_f64(raw, "tilt_x") when Some(v) then v when None then return Err("missing tilt_x") end
    ty_v = match json.get_f64(raw, "tilt_y") when Some(v) then v when None then return Err("missing tilt_y") end
    btns = match json.get_i64(raw, "buttons") when Some(v) then v.to_u32 when None then return Err("missing buttons") end
    ir = match json.get_bool(raw, "in_range") when Some(v) then v when None then return Err("missing in_range") end
    Ok(InputEvent::Stylus(x, y, p, tx, ty_v, btns, ir))
  else
    Err("unknown input event type")
  end
end

pub struct GpuTelemetryEntry
  gpu_index: UInt32
  name: String
  pci_bus: String
  render_node: String
  vram_total_mb: UInt64
  vram_used_mb: UInt64
  vram_usable_mb: UInt64
  vram_reserved_min_mb: UInt64
  vram_allocated_current_mb: UInt64
  vram_burst_free_mb: UInt64
  utilization_pct: UInt32
  temperature_c: UInt32
  active_vms: UInt32
  max_vms: UInt32
end

impl GpuTelemetryEntry
  pub def to_json -> String
    mut jb = json.JsonBuilder.object
    jb.kv_i64!("gpu_index", @gpu_index.to_i64)
    jb.kv_str!("name", @name)
    jb.kv_str!("pci_bus", @pci_bus)
    jb.kv_str!("render_node", @render_node)
    jb.kv_i64!("vram_total_mb", @vram_total_mb.to_i64)
    jb.kv_i64!("vram_used_mb", @vram_used_mb.to_i64)
    jb.kv_i64!("vram_usable_mb", @vram_usable_mb.to_i64)
    jb.kv_i64!("vram_reserved_min_mb", @vram_reserved_min_mb.to_i64)
    jb.kv_i64!("vram_allocated_current_mb", @vram_allocated_current_mb.to_i64)
    jb.kv_i64!("vram_burst_free_mb", @vram_burst_free_mb.to_i64)
    jb.kv_i64!("utilization_pct", @utilization_pct.to_i64)
    jb.kv_i64!("temperature_c", @temperature_c.to_i64)
    jb.kv_i64!("active_vms", @active_vms.to_i64)
    jb.kv_i64!("max_vms", @max_vms.to_i64)
    jb.finish_object!
  end

  pub def from_json(raw: StrView) -> Result[GpuTelemetryEntry, String]
    return Err("invalid JSON") if !json.valid?(raw)
    idx = match json.get_i64(raw, "gpu_index") when Some(v) then v.to_u32 when None then return Err("missing gpu_index") end
    nm = match json.get_str(raw, "name") when Some(v) then v when None then return Err("missing name") end
    pci = match json.get_str(raw, "pci_bus") when Some(v) then v when None then return Err("missing pci_bus") end
    rn = match json.get_str(raw, "render_node") when Some(v) then v when None then return Err("missing render_node") end
    vt = match json.get_i64(raw, "vram_total_mb") when Some(v) then v.to_u64 when None then return Err("missing vram_total_mb") end
    vu = match json.get_i64(raw, "vram_used_mb") when Some(v) then v.to_u64 when None then return Err("missing vram_used_mb") end
    v_usable = (json.get_i64(raw, "vram_usable_mb") ?? 0).to_u64
    v_res = (json.get_i64(raw, "vram_reserved_min_mb") ?? 0).to_u64
    v_alloc = (json.get_i64(raw, "vram_allocated_current_mb") ?? 0).to_u64
    v_burst = (json.get_i64(raw, "vram_burst_free_mb") ?? 0).to_u64
    util = match json.get_i64(raw, "utilization_pct") when Some(v) then v.to_u32 when None then return Err("missing utilization_pct") end
    temp = match json.get_i64(raw, "temperature_c") when Some(v) then v.to_u32 when None then return Err("missing temperature_c") end
    avms = match json.get_i64(raw, "active_vms") when Some(v) then v.to_u32 when None then return Err("missing active_vms") end
    mvms = match json.get_i64(raw, "max_vms") when Some(v) then v.to_u32 when None then return Err("missing max_vms") end
    Ok(GpuTelemetryEntry.new(
      gpu_index: idx, name: nm, pci_bus: pci, render_node: rn,
      vram_total_mb: vt, vram_used_mb: vu, vram_usable_mb: v_usable,
      vram_reserved_min_mb: v_res, vram_allocated_current_mb: v_alloc,
      vram_burst_free_mb: v_burst, utilization_pct: util,
      temperature_c: temp, active_vms: avms, max_vms: mvms
    ))
  end
end
