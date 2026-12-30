# InfiniGPU Client Core — Synthetic Mock Virtual USB 2.0 Self-Debug Probe (`--usb-probe`)
# Owns:    Formally verified usbredir 0.7 framing bounds, mock USB 2.0 descriptors, and UsbProbeSession state machine.
# Flow:    headless_diag -> UsbProbeSession (Attach -> usbredir_hello -> interface/ep/connect -> GET_DESCRIPTOR -> disconnect -> Detach)
# Failure: Bounded timeouts & closed-vocabulary Zero-PII error classification; NEVER fails video/audio probe or leaks raw errors.
# Debug:   Run `infinigpu-client-core --headless-diag --usb-probe --usb-slot 3 ...`.

module InfiniGpuClientHeadlessDiagUsb

import std.core.endian as endian
import std.data.json as json

import infinigpu_proto.frame as frame
import infinigpu_proto.messages as messages

pub const DIAG_DEFAULT_USB_SLOT: UInt8 = 3_u8
pub const USB_ATTACH_TIMEOUT_NS: Int64 = 1_500_000_000
pub const USB_HELLO_TIMEOUT_NS: Int64 = 1_500_000_000
pub const USB_CONTROL_WINDOW_NS: Int64 = 500_000_000
pub const USB_CONTROL_QUIET_DONE_NS: Int64 = 120_000_000
pub const USB_DETACH_TIMEOUT_NS: Int64 = 500_000_000

pub const USBREDIR_MAX_PKT_DATA: UInt64 = 65_536_u64
pub const USBREDIR_RX_BUF_CAP: UInt64 = 131_072_u64

# usbredir 0.7 packet type constants (usbredirproto.h)
pub const USBREDIR_HELLO: UInt32 = 0_u32
pub const USBREDIR_DEVICE_CONNECT: UInt32 = 1_u32
pub const USBREDIR_DEVICE_DISCONNECT: UInt32 = 2_u32
pub const USBREDIR_INTERFACE_INFO: UInt32 = 4_u32
pub const USBREDIR_EP_INFO: UInt32 = 5_u32
pub const USBREDIR_SET_CONFIGURATION: UInt32 = 6_u32
pub const USBREDIR_GET_CONFIGURATION: UInt32 = 7_u32
pub const USBREDIR_CONFIGURATION_STATUS: UInt32 = 8_u32
pub const USBREDIR_CONTROL_PACKET: UInt32 = 100_u32

# usbredir 0.7 capability bits
pub const USBREDIR_CAP_CONNECT_DEVICE_VERSION_BIT: UInt32 = 0x02_u32
pub const USBREDIR_CAP_DEVICE_DISCONNECT_ACK_BIT: UInt32 = 0x08_u32
pub const USBREDIR_CAP_EP_INFO_MAX_PACKET_SIZE_BIT: UInt32 = 0x10_u32
pub const USBREDIR_CAP_64BITS_IDS_BIT: UInt32 = 0x20_u32
pub const USBREDIR_MOCK_CAPS: UInt32 = 0x3A_u32

# Synthetic Linux Foundation diagnostic mock USB 2.0 device constants
pub const MOCK_USB_VENDOR_ID: UInt16 = 0x1D6B_u16
pub const MOCK_USB_PRODUCT_ID: UInt16 = 0x0104_u16
pub const MOCK_USB_DEVICE_NAME: StrView = "Infinibay Diagnostic Mock USB Gamepad"
pub const MOCK_USB_HELLO_VERSION: StrView = "infinigpu-diag-mock-usb 0.7"

const USB_STAGE_WAIT_ATTACH: UInt8 = 1_u8
const USB_STAGE_WAIT_HELLO: UInt8 = 2_u8
const USB_STAGE_CONTROL_WINDOW: UInt8 = 3_u8
const USB_STAGE_WAIT_DETACH: UInt8 = 4_u8
const USB_STAGE_DONE: UInt8 = 5_u8

# ============================================================================
# Formally Verified usbredir 0.7 Framing & Slot Bounds Contracts
# ============================================================================

# Diagnostic USB slot is always strictly in `0..=3`, defaulting to `3` so probes
# never collide with user devices on slots `0..=2`.
pub verified total def diag_clamp_usb_slot(slot: Int64) -> res: UInt8
  ensures res <= 3_u8
  ensures (slot == 0 ==> res == 0_u8)
  ensures (slot == 1 ==> res == 1_u8)
  ensures (slot == 2 ==> res == 2_u8)
  ensures (slot < 0 || slot >= 3 ==> res == 3_u8)

  if slot == 0
    0_u8
  elsif slot == 1
    1_u8
  elsif slot == 2
    2_u8
  else
    3_u8
  end
end

# usbredir header size: 12 bytes (32-bit id, mandatory for initial hello) or 16 bytes (64-bit id).
pub verified total def usbredir_header_len(use_64bit_ids: Bool) -> res: UInt64
  ensures (use_64bit_ids ==> res == 16_u64)
  ensures (!use_64bit_ids ==> res == 12_u64)
  ensures res >= 12_u64 && res <= 16_u64

  if use_64bit_ids
    16_u64
  else
    12_u64
  end
end

# Overflow-free total wire length of a single usbredir packet (header + bounded data payload).
pub verified total def usbredir_frame_total_len(hdr_len: UInt64, data_len: UInt64) -> res: UInt64
  requires hdr_len == 12_u64 || hdr_len == 16_u64
  requires data_len <= 65_536_u64
  ensures  res == hdr_len + data_len
  ensures  res >= 12_u64 && res <= 65_552_u64

  hdr_len + data_len
end

# Safe stream framing predicate: true iff data_len is within cap and buffer holds full header + payload.
pub verified total def usbredir_packet_ready?(buf_len: UInt64, hdr_len: UInt64, data_len: UInt64) -> res: Bool
  requires hdr_len == 12_u64 || hdr_len == 16_u64
  ensures  res == (data_len <= 65_536_u64 && buf_len >= hdr_len + data_len)

  if data_len <= 65_536_u64
    buf_len >= hdr_len + data_len
  else
    false
  end
end

# Clamps USB control descriptor reply length to min(desc_len, wLength) without overflow.
pub verified total def usbredir_clamp_control_reply_len(desc_len: UInt16, requested_len: UInt16) -> res: UInt16
  requires desc_len <= 255_u16
  ensures  res <= desc_len && res <= requested_len
  ensures  res <= 255_u16

  if desc_len <= requested_len
    desc_len
  else
    requested_len
  end
end

# ============================================================================
# Closed-Vocabulary Zero-PII USB Error Classifier
# ============================================================================

def ascii_lower_contains?(haystack: StrView, needle_lower: StrView) -> Bool
  return true if needle_lower.byte_len == 0
  return false if haystack.byte_len < needle_lower.byte_len
  lim = haystack.byte_len - needle_lower.byte_len + 1
  for i in 0...lim
    mut ok = true
    for j in 0...needle_lower.byte_len
      hb = haystack[i + j]
      lb = if hb >= 65_u8 && hb <= 90_u8 then hb + 32_u8 else hb end
      if lb != needle_lower[j]
        ok = false
        break
      end
    end
    return true if ok
  end
  false
end

# Maps arbitrary server error text to closed-vocabulary Zero-PII usb_attach_error.
pub def classify_usb_attach_error(raw_err: StrView) -> StrView
  if raw_err == MOCK_USB_DEVICE_NAME || raw_err.byte_len == 0
    return "attach_rejected"
  end
  if ascii_lower_contains?(raw_err, "connect") ||
     ascii_lower_contains?(raw_err, "failed") ||
     ascii_lower_contains?(raw_err, "enoent") ||
     ascii_lower_contains?(raw_err, "no such file") ||
     ascii_lower_contains?(raw_err, "missing") ||
     ascii_lower_contains?(raw_err, "socket")
    "socket_missing"
  elsif ascii_lower_contains?(raw_err, "busy") || ascii_lower_contains?(raw_err, "in use")
    "slot_busy"
  else
    "attach_rejected"
  end
end

pub def usb_failure_stage_for_attach_error(attach_err: StrView) -> StrView
  if attach_err == "socket_missing"
    "socket_missing"
  elsif attach_err == "timeout"
    "status_timeout"
  else
    "attach_rejected"
  end
end

# ============================================================================
# Pure-Demantoid usbredir 0.7 Binary Packet Encoders & Decoders
# ============================================================================

def push_le_u16!(mut out: Array[UInt8], v: UInt16)
  b = endian.write_le_u16(v)
  out.push!(b[0]); out.push!(b[1])
end

def push_le_u32!(mut out: Array[UInt8], v: UInt32)
  b = endian.write_le_u32(v)
  out.push!(b[0]); out.push!(b[1]); out.push!(b[2]); out.push!(b[3])
end

def push_le_u64!(mut out: Array[UInt8], v: UInt64)
  b = endian.write_le_u64(v)
  for i in 0...8
    out.push!(b[i])
  end
end

def push_usbredir_header!(mut out: Array[UInt8], pkt_type: UInt32, data_len: UInt32, pkt_id: UInt64, use_64bit_ids: Bool)
  push_le_u32!(mut out, pkt_type)
  push_le_u32!(mut out, data_len)
  if use_64bit_ids
    push_le_u64!(mut out, pkt_id)
  else
    push_le_u32!(mut out, (pkt_id & 0xFFFF_FFFF_u64).to_u32)
  end
end

# Initial usbredir_hello ALWAYS uses the 12-byte (32-bit id) header + 64B version + 4B caps.
pub def encode_usbredir_hello(version_str: StrView, caps: UInt32) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity(80_u64)
  push_usbredir_header!(mut out, USBREDIR_HELLO, 68_u32, 0_u64, false)
  vlen = if version_str.byte_len > 63 then 63 else version_str.byte_len end
  for i in 0...vlen
    out.push!(version_str[i])
  end
  for _ in vlen...64
    out.push!(0_u8)
  end
  push_le_u32!(mut out, caps)
  out
end

# usb_redir_interface_info_header (132 bytes): 1 Vendor-specific (0xFF) interface on interface 0.
pub def encode_usbredir_interface_info(use_64bit_ids: Bool, pkt_id: UInt64) -> Array[UInt8]
  hdr_len = usbredir_header_len(use_64bit_ids)
  total = usbredir_frame_total_len(hdr_len, 132_u64)
  mut out = Array[UInt8].with_capacity(total)
  push_usbredir_header!(mut out, USBREDIR_INTERFACE_INFO, 132_u32, pkt_id, use_64bit_ids)
  # interface_count = 1
  push_le_u32!(mut out, 1_u32)
  # interface[32]: [0] = 0
  for _ in 0...32
    out.push!(0_u8)
  end
  # interface_class[32]: [0] = 0xFF (Vendor-specific so guest OS never injects spurious HID input)
  out.push!(0xFF_u8)
  for _ in 1...32
    out.push!(0_u8)
  end
  # interface_subclass[32] + interface_protocol[32] = 64 zero bytes
  for _ in 0...64
    out.push!(0_u8)
  end
  out
end

# usb_redir_ep_info_header: EP0 control (idx 0 & 16) + EP1 IN interrupt 64B (idx 17).
pub def encode_usbredir_ep_info(use_64bit_ids: Bool, include_mps: Bool, pkt_id: UInt64) -> Array[UInt8]
  hdr_len = usbredir_header_len(use_64bit_ids)
  dlen = if include_mps then 160_u64 else 96_u64 end
  total = usbredir_frame_total_len(hdr_len, dlen)
  mut out = Array[UInt8].with_capacity(total)
  push_usbredir_header!(mut out, USBREDIR_EP_INFO, dlen.to_u32, pkt_id, use_64bit_ids)
  # type[32]: 0=control, 3=interrupt, 255=invalid
  for i in 0...32
    ep_t = if i == 0 || i == 16 then 0_u8 elsif i == 17 then 3_u8 else 255_u8 end
    out.push!(ep_t)
  end
  # interval[32]: EP1 IN (idx 17) = 8 ms
  for i in 0...32
    out.push!(if i == 17 then 8_u8 else 0_u8 end)
  end
  # interface[32]: all 0
  for _ in 0...32
    out.push!(0_u8)
  end
  # max_packet_size[32] (u16 LE each) when cap_ep_info_max_packet_size negotiated
  if include_mps
    for i in 0...32
      mps = if i == 0 || i == 16 || i == 17 then 64_u16 else 0_u16 end
      push_le_u16!(mut out, mps)
    end
  end
  out
end

# usb_redir_device_connect_header: High-Speed USB 2.0 VID=0x1D6B PID=0x0104.
pub def encode_usbredir_device_connect(use_64bit_ids: Bool, include_dev_ver: Bool, pkt_id: UInt64) -> Array[UInt8]
  hdr_len = usbredir_header_len(use_64bit_ids)
  dlen = if include_dev_ver then 10_u64 else 8_u64 end
  total = usbredir_frame_total_len(hdr_len, dlen)
  mut out = Array[UInt8].with_capacity(total)
  push_usbredir_header!(mut out, USBREDIR_DEVICE_CONNECT, dlen.to_u32, pkt_id, use_64bit_ids)
  out.push!(2_u8) # usb_redir_speed_high
  out.push!(0_u8) # device_class (interface-defined)
  out.push!(0_u8) # device_subclass
  out.push!(0_u8) # device_protocol
  push_le_u16!(mut out, MOCK_USB_VENDOR_ID)
  push_le_u16!(mut out, MOCK_USB_PRODUCT_ID)
  if include_dev_ver
    push_le_u16!(mut out, 0x0100_u16) # bcdDevice 1.00
  end
  out
end

pub def encode_usbredir_device_disconnect(use_64bit_ids: Bool, pkt_id: UInt64) -> Array[UInt8]
  hdr_len = usbredir_header_len(use_64bit_ids)
  mut out = Array[UInt8].with_capacity(hdr_len)
  push_usbredir_header!(mut out, USBREDIR_DEVICE_DISCONNECT, 0_u32, pkt_id, use_64bit_ids)
  out
end

pub def encode_usbredir_config_status(use_64bit_ids: Bool, pkt_id: UInt64, cfg: UInt8) -> Array[UInt8]
  hdr_len = usbredir_header_len(use_64bit_ids)
  mut out = Array[UInt8].with_capacity(hdr_len + 2_u64)
  push_usbredir_header!(mut out, USBREDIR_CONFIGURATION_STATUS, 2_u32, pkt_id, use_64bit_ids)
  out.push!(0_u8) # usb_redir_success
  out.push!(cfg)
  out
end

# Valid USB 2.0 Device (18B), Config (25B), and String Descriptors for GET_DESCRIPTOR.
pub def build_mock_usb_descriptor(desc_type: UInt8, desc_idx: UInt8) -> Array[UInt8]
  if desc_type == 1_u8
    # 18-byte USB 2.0 Device Descriptor (VID=0x1D6B, PID=0x0104, bMaxPacketSize0=64)
    [
      18_u8, 1_u8, 0x00_u8, 0x02_u8, 0x00_u8, 0x00_u8, 0x00_u8, 64_u8,
      0x6B_u8, 0x1D_u8, 0x04_u8, 0x01_u8, 0x00_u8, 0x01_u8, 1_u8, 2_u8, 0_u8, 1_u8
    ]
  elsif desc_type == 2_u8
    # 25-byte USB 2.0 Configuration Descriptor (9B Config + 9B Interface + 7B EP1 IN Interrupt 64B)
    [
      # Config (9B)
      9_u8, 2_u8, 25_u8, 0_u8, 1_u8, 1_u8, 0_u8, 0x80_u8, 50_u8,
      # Interface 0 (9B): Vendor class 0xFF, 1 endpoint
      9_u8, 4_u8, 0_u8, 0_u8, 1_u8, 0xFF_u8, 0_u8, 0_u8, 0_u8,
      # Endpoint 0x81 IN Interrupt 64B, interval 8ms (7B)
      7_u8, 5_u8, 0x81_u8, 0x03_u8, 64_u8, 0_u8, 8_u8
    ]
  elsif desc_type == 3_u8
    if desc_idx == 0_u8
      # LANGID en-US (0x0409)
      [4_u8, 3_u8, 0x09_u8, 0x04_u8]
    else
      # UTF-16LE "Infinibay" (2 + 18 = 20 bytes)
      [
        20_u8, 3_u8,
        73_u8, 0_u8, 110_u8, 0_u8, 102_u8, 0_u8, 105_u8, 0_u8, 110_u8, 0_u8,
        105_u8, 0_u8, 98_u8, 0_u8, 97_u8, 0_u8, 121_u8, 0_u8
      ]
    end
  else
    Array[UInt8].new
  end
end

# Answers an incoming host usb_redir_control_packet (type 100). Returns (reply_bytes, descriptor_ok).
pub def build_control_packet_reply(use_64bit_ids: Bool, pkt_id: UInt64, payload: Bytes) -> (Option[Array[UInt8]], Bool)
  return (None, false) if payload.size < 10_u64
  ep = payload.byte_at(0_u64)
  req = payload.byte_at(1_u64)
  req_type = payload.byte_at(2_u64)
  val = endian.read_le_u16(payload, 4_u64)
  idx = endian.read_le_u16(payload, 6_u64)
  req_len = endian.read_le_u16(payload, 8_u64)

  hdr_len = usbredir_header_len(use_64bit_ids)
  if req == 6_u8
    desc_type = (val >> 8_u16).to_u8
    desc_idx = (val & 0xFF_u16).to_u8
    desc = build_mock_usb_descriptor(desc_type, desc_idx)
    if desc.size > 0_u64 && desc.size <= 255_u64
      n = usbredir_clamp_control_reply_len(desc.size.to_u16, req_len)
      dlen = 10_u64 + n.to_u64
      total = usbredir_frame_total_len(hdr_len, dlen)
      mut out = Array[UInt8].with_capacity(total)
      push_usbredir_header!(mut out, USBREDIR_CONTROL_PACKET, dlen.to_u32, pkt_id, use_64bit_ids)
      out.push!(ep); out.push!(req); out.push!(req_type); out.push!(0_u8) # status = usb_redir_success
      push_le_u16!(mut out, val); push_le_u16!(mut out, idx); push_le_u16!(mut out, n)
      for i in 0...n.to_i64
        out.push!(desc[i])
      end
      return (Some(out), true)
    else
      # Unknown descriptor type -> usb_redir_stall (4)
      mut out = Array[UInt8].with_capacity(hdr_len + 10_u64)
      push_usbredir_header!(mut out, USBREDIR_CONTROL_PACKET, 10_u32, pkt_id, use_64bit_ids)
      out.push!(ep); out.push!(req); out.push!(req_type); out.push!(4_u8)
      push_le_u16!(mut out, val); push_le_u16!(mut out, idx); push_le_u16!(mut out, 0_u16)
      return (Some(out), false)
    end
  end

  # Acknowledge non-descriptor standard control requests (SET_ADDRESS / SET_CONFIGURATION / etc.)
  mut out = Array[UInt8].with_capacity(hdr_len + 10_u64)
  push_usbredir_header!(mut out, USBREDIR_CONTROL_PACKET, 10_u32, pkt_id, use_64bit_ids)
  out.push!(ep); out.push!(req); out.push!(req_type); out.push!(0_u8)
  push_le_u16!(mut out, val); push_le_u16!(mut out, idx); push_le_u16!(mut out, 0_u16)
  (Some(out), false)
end

# Pops one complete usbredir packet from a byte-stream buffer using verified framing bounds.
pub def try_pop_usbredir_packet!(mut rx_buf: Array[UInt8], use_64bit_ids: Bool) -> Option[(UInt32, UInt64, Array[UInt8])]
  hdr_len = usbredir_header_len(use_64bit_ids)
  return None if rx_buf.size < hdr_len
  b = rx_buf.as_bytes
  ptype = endian.read_le_u32(b, 0_u64)
  dlen = endian.read_le_u32(b, 4_u64).to_u64
  if dlen > USBREDIR_MAX_PKT_DATA
    # Corrupt / oversized length -> drop buffer safely
    rx_buf.clear!
    return None
  end
  return None if !usbredir_packet_ready?(rx_buf.size, hdr_len, dlen)
  pid = if use_64bit_ids
    endian.read_le_u64(b, 8_u64)
  else
    endian.read_le_u32(b, 8_u64).to_u64
  end
  total = usbredir_frame_total_len(hdr_len, dlen)
  mut payload = Array[UInt8].with_capacity(dlen)
  for i in 0...dlen.to_i64
    payload.push!(rx_buf[hdr_len.to_i64 + i])
  end
  mut rem = Array[UInt8].with_capacity(rx_buf.size - total)
  for i in total.to_i64...rx_buf.size.to_i64
    rem.push!(rx_buf[i])
  end
  rx_buf = rem
  Some((ptype, pid, payload))
end

# ============================================================================
# Transport-Agnostic Synthetic Mock USB Probe State Machine
# ============================================================================

def bytes_to_str(data: Array[UInt8]) -> String
  mut s = String.with_capacity(data.size.to_i64)
  for i in 0...data.size.to_i64
    s.push_byte!(data[i])
  end
  s
end

pub struct UsbProbeSession
  slot: UInt8
  stage: UInt8
  stage_deadline_ns: Int64
  hello_sent_ns: Int64
  last_ctrl_ns: Int64
  next_seq: UInt32
  next_pkt_id: UInt64
  use_64bit_ids: Bool
  peer_has_dev_ver: Bool
  peer_has_ep_mps: Bool
  rx_buf: Array[UInt8]
  attach_ok: Bool
  attach_error: String
  hello_ok: Bool
  descriptor_ok: Bool
  rtt_ms: Option[Float64]
  detach_ok: Bool
  failure_stage: String
end

impl UsbProbeSession
  pub def create(slot: UInt8) -> UsbProbeSession
    UsbProbeSession.new(
      slot: diag_clamp_usb_slot(slot.to_i64),
      stage: USB_STAGE_DONE,
      stage_deadline_ns: 0,
      hello_sent_ns: 0,
      last_ctrl_ns: 0,
      next_seq: 100_u32,
      next_pkt_id: 1_u64,
      use_64bit_ids: false,
      peer_has_dev_ver: true,
      peer_has_ep_mps: true,
      rx_buf: Array[UInt8].new,
      attach_ok: false,
      attach_error: "none".to_string,
      hello_ok: false,
      descriptor_ok: false,
      rtt_ms: None,
      detach_ok: false,
      failure_stage: "skipped".to_string
    )
  end

  pub def done? -> Bool
    @stage == USB_STAGE_DONE
  end

  pub def remaining_wait_ms(now_ns: Int64) -> Int64
    return 0 if @stage == USB_STAGE_DONE
    rem = (@stage_deadline_ns - now_ns) / 1_000_000
    if rem <= 0 then 0 elsif rem > 150 then 150 else rem end
  end

  def alloc_seq! -> UInt32
    s = @next_seq
    @next_seq += 1_u32
    s
  end

  def alloc_pkt_id! -> UInt64
    id = @next_pkt_id
    @next_pkt_id += 1_u64
    id
  end

  def wrap_usb_data_frame!(raw: Array[UInt8]) -> messages.Frame
    pkt = messages.UsbRedirDataPacket.new(slot: @slot, data: raw)
    messages.Frame.create(frame.MsgType::UsbRedirData, self.alloc_seq!, pkt.encode)
  end

  pub def start!(now_ns: Int64) -> Array[messages.Frame]
    @stage = USB_STAGE_WAIT_ATTACH
    @stage_deadline_ns = now_ns + USB_ATTACH_TIMEOUT_NS
    ctrl = messages.UsbRedirControl.new(
      slot: @slot,
      action: frame.UsbRedirAction::UsbAttach,
      vendor_id: Some(MOCK_USB_VENDOR_ID),
      product_id: Some(MOCK_USB_PRODUCT_ID),
      label: Some(MOCK_USB_DEVICE_NAME.to_string)
    )
    [messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, self.alloc_seq!, ctrl.to_json)]
  end

  # Handles one inbound IGPU frame. Returns (consumed_as_usb, outbound_frames_to_send).
  pub def on_frame!(frm: messages.Frame, now_ns: Int64) -> (Bool, Array[messages.Frame])
    mut out = Array[messages.Frame].new
    match frm.msg_type
    when frame.MsgType::UsbRedirControl
      raw_s = bytes_to_str(frm.payload)
      uc = match messages.UsbRedirControl.from_json(raw_s)
      when Ok(v)  then v
      when Err(_) then return (true, out)
      end
      return (false, out) if uc.slot != @slot
      if @stage == USB_STAGE_WAIT_ATTACH
        match uc.action
        when frame.UsbRedirAction::UsbAck
          @attach_ok = true
          @attach_error = "none".to_string
          @hello_sent_ns = now_ns
          @stage = USB_STAGE_WAIT_HELLO
          @stage_deadline_ns = now_ns + USB_HELLO_TIMEOUT_NS
          hello_bytes = encode_usbredir_hello(MOCK_USB_HELLO_VERSION, USBREDIR_MOCK_CAPS)
          out.push!(self.wrap_usb_data_frame!(hello_bytes))
        when _
          err_hint = match json.get_str(raw_s, "error")
          when Some(es) then es
          when None     then uc.label ?? "".to_string
          end
          ec = classify_usb_attach_error(err_hint)
          fst = usb_failure_stage_for_attach_error(ec)
          @attach_ok = false
          @attach_error = ec.to_string
          @failure_stage = fst.to_string
          @stage = USB_STAGE_DONE
        end
      elsif @stage == USB_STAGE_WAIT_DETACH
        match uc.action
        when frame.UsbRedirAction::UsbAck
          @detach_ok = true
          if @failure_stage == "skipped" then @failure_stage = "ok".to_string end
          @stage = USB_STAGE_DONE
        when _
          @detach_ok = false
          if @failure_stage == "skipped" then @failure_stage = "detach_failed".to_string end
          @stage = USB_STAGE_DONE
        end
      end
      (true, out)

    when frame.MsgType::UsbRedirData
      pkt = match messages.UsbRedirDataPacket.decode(frm.payload.as_bytes)
      when Ok(v)  then v
      when Err(_) then return (true, out)
      end
      return (false, out) if pkt.slot != @slot
      if @rx_buf.size + pkt.data.size <= USBREDIR_RX_BUF_CAP
        for i in 0...pkt.data.size.to_i64
          @rx_buf.push!(pkt.data[i])
        end
      end
      # Drain all complete usbredir packets currently buffered
      mut keep_draining = true
      while keep_draining
        cur_64 = if @stage == USB_STAGE_WAIT_HELLO then false else @use_64bit_ids end
        match try_pop_usbredir_packet!(mut @rx_buf, cur_64)
        when Some((ptype, pid, pdata))
          if @stage == USB_STAGE_WAIT_HELLO && ptype == USBREDIR_HELLO && pdata.size >= 64_u64
            @hello_ok = true
            dt_ns = now_ns - @hello_sent_ns
            @rtt_ms = Some(if dt_ns > 0 then dt_ns.to_f64 / 1_000_000.0 else 0.0 end)
            if pdata.size >= 68_u64
              peer_caps = endian.read_le_u32(pdata.as_bytes, 64_u64)
              @use_64bit_ids = (peer_caps & USBREDIR_CAP_64BITS_IDS_BIT) != 0_u32
              @peer_has_dev_ver = (peer_caps & USBREDIR_CAP_CONNECT_DEVICE_VERSION_BIT) != 0_u32
              @peer_has_ep_mps = (peer_caps & USBREDIR_CAP_EP_INFO_MAX_PACKET_SIZE_BIT) != 0_u32
            else
              @use_64bit_ids = false
              @peer_has_dev_ver = false
              @peer_has_ep_mps = false
            end
            @stage = USB_STAGE_CONTROL_WINDOW
            @stage_deadline_ns = now_ns + USB_CONTROL_WINDOW_NS
            @last_ctrl_ns = now_ns
            out.push!(self.wrap_usb_data_frame!(encode_usbredir_interface_info(@use_64bit_ids, self.alloc_pkt_id!)))
            out.push!(self.wrap_usb_data_frame!(encode_usbredir_ep_info(@use_64bit_ids, @peer_has_ep_mps, self.alloc_pkt_id!)))
            out.push!(self.wrap_usb_data_frame!(encode_usbredir_device_connect(@use_64bit_ids, @peer_has_dev_ver, self.alloc_pkt_id!)))
          elsif @stage == USB_STAGE_CONTROL_WINDOW
            if ptype == USBREDIR_CONTROL_PACKET
              (reply_opt, is_desc_ok) = build_control_packet_reply(@use_64bit_ids, pid, pdata.as_bytes)
              if is_desc_ok
                @descriptor_ok = true
                @last_ctrl_ns = now_ns
              end
              match reply_opt
              when Some(rb) then out.push!(self.wrap_usb_data_frame!(rb))
              when None     then ()
              end
            elsif ptype == USBREDIR_SET_CONFIGURATION
              cfg = if pdata.size >= 1_u64 then pdata[0] else 1_u8 end
              out.push!(self.wrap_usb_data_frame!(encode_usbredir_config_status(@use_64bit_ids, pid, cfg)))
            elsif ptype == USBREDIR_GET_CONFIGURATION
              out.push!(self.wrap_usb_data_frame!(encode_usbredir_config_status(@use_64bit_ids, pid, 1_u8)))
            end
          end
        when None
          keep_draining = false
        end
      end
      (true, out)

    when _
      (false, out)
    end
  end

  # Advances timeout-based transitions (control window expiry -> disconnect + detach; attach/hello/detach timeouts).
  pub def on_tick!(now_ns: Int64) -> Array[messages.Frame]
    mut out = Array[messages.Frame].new
    return out if @stage == USB_STAGE_DONE

    if @stage == USB_STAGE_WAIT_ATTACH && now_ns >= @stage_deadline_ns
      @attach_ok = false
      @attach_error = "timeout".to_string
      @failure_stage = "status_timeout".to_string
      @stage = USB_STAGE_DONE
    elsif @stage == USB_STAGE_WAIT_HELLO && now_ns >= @stage_deadline_ns
      @hello_ok = false
      @failure_stage = "hello_timeout".to_string
      @stage = USB_STAGE_WAIT_DETACH
      @stage_deadline_ns = now_ns + USB_DETACH_TIMEOUT_NS
      ctrl = messages.UsbRedirControl.new(
        slot: @slot, action: frame.UsbRedirAction::UsbDetach,
        vendor_id: None, product_id: None, label: None
      )
      out.push!(messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, self.alloc_seq!, ctrl.to_json))
    elsif @stage == USB_STAGE_CONTROL_WINDOW &&
          (now_ns >= @stage_deadline_ns || (@descriptor_ok && now_ns >= @last_ctrl_ns + USB_CONTROL_QUIET_DONE_NS))
      @stage = USB_STAGE_WAIT_DETACH
      @stage_deadline_ns = now_ns + USB_DETACH_TIMEOUT_NS
      out.push!(self.wrap_usb_data_frame!(encode_usbredir_device_disconnect(@use_64bit_ids, self.alloc_pkt_id!)))
      ctrl = messages.UsbRedirControl.new(
        slot: @slot, action: frame.UsbRedirAction::UsbDetach,
        vendor_id: None, product_id: None, label: None
      )
      out.push!(messages.Frame.from_json_str(frame.MsgType::UsbRedirControl, self.alloc_seq!, ctrl.to_json))
    elsif @stage == USB_STAGE_WAIT_DETACH && now_ns >= @stage_deadline_ns
      @detach_ok = false
      if @failure_stage == "skipped" then @failure_stage = "detach_failed".to_string end
      @stage = USB_STAGE_DONE
    end
    out
  end
end
