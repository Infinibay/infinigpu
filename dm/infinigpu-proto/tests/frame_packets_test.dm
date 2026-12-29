# InfiniGPU Wire Protocol — Frame, Hot-Path Packets, Validation & Golden-Vector Test Suite

module InfiniGpuFramePacketsTest

import std.test as test
import src.frame as frame
import src.packets as packets
import src.validation as validation

def assert_bytes_eq!(actual: Array[UInt8], expected: Array[UInt8])
  test.eq!(actual.size, expected.size)
  mut i: Size = 0_u64
  while i < actual.size
    test.eq!(actual[i.to_i64], expected[i.to_i64])
    i += 1_u64
  end
end

def test_msg_types_codecs_and_scopes!
  # Exhaustive check of all 28 MsgType opcodes + round-trip & category theorems
  valid_tags = [
    0x01_u8, 0x02_u8,
    0x10_u8, 0x11_u8, 0x12_u8, 0x13_u8, 0x14_u8, 0x15_u8,
    0x20_u8, 0x21_u8, 0x22_u8,
    0x30_u8, 0x31_u8, 0x32_u8, 0x33_u8, 0x34_u8, 0x35_u8, 0x36_u8, 0x37_u8,
    0x40_u8, 0x41_u8,
    0x50_u8, 0x51_u8, 0x52_u8, 0x53_u8, 0x54_u8,
    0x60_u8, 0x61_u8
  ]
  test.eq!(valid_tags.size, 28_u64)
  mut idx: Size = 0_u64
  while idx < valid_tags.size
    tag = valid_tags[idx.to_i64]
    assert(frame.valid_msg_tag?(tag))
    assert(frame.msg_tag_category(tag) > 0)
    ord = frame.msg_tag_to_ordinal(tag)
    test.eq!(ord, idx.to_i64)
    test.eq!(frame.ordinal_to_msg_tag_i64(ord), tag.to_i64)
    test.eq!(frame.msg_tag_roundtrip_code(tag), tag.to_i64)
    mt = match frame.msg_type_from_u8(tag)
    when Ok(m) then m
    when Err(_) then assert(false); return
    end
    test.eq!(frame.msg_type_to_u8(mt), tag)
    idx += 1_u64
  end

  # Invalid tags rejected across gaps & boundaries
  invalid_tags = [0x00_u8, 0x03_u8, 0x0F_u8, 0x16_u8, 0x23_u8, 0x38_u8, 0x42_u8, 0x55_u8, 0x62_u8, 0xFE_u8, 0xFF_u8]
  mut j: Size = 0_u64
  while j < invalid_tags.size
    bad = invalid_tags[j.to_i64]
    assert(!frame.valid_msg_tag?(bad))
    test.eq!(frame.msg_tag_category(bad), 0)
    test.eq!(frame.msg_tag_to_ordinal(bad), -1)
    test.eq!(frame.msg_tag_roundtrip_code(bad), -1)
    assert(frame.msg_type_from_u8(bad).err?)
    j += 1_u64
  end

  # VideoCodec & AudioCodec round-trip + rejection
  mut vc: UInt8 = 0_u8
  while vc <= 3_u8
    assert(frame.valid_video_codec_byte?(vc))
    c = match frame.video_codec_from_u8(vc)
    when Ok(v) then v
    when Err(_) then assert(false); return
    end
    test.eq!(frame.video_codec_to_u8(c), vc)
    vc += 1_u8
  end
  assert(!frame.valid_video_codec_byte?(4_u8))
  assert(frame.video_codec_from_u8(0xFE_u8).err?)

  assert(frame.valid_audio_codec_byte?(0_u8))
  assert(frame.valid_audio_codec_byte?(1_u8))
  assert(!frame.valid_audio_codec_byte?(2_u8))
  test.eq!(frame.audio_codec_to_u8(frame.AudioCodec::PcmS16Le), 0_u8)
  test.eq!(frame.audio_codec_to_u8(frame.AudioCodec::Opus), 1_u8)
  assert(frame.audio_codec_from_u8(0_u8).ok?)
  assert(frame.audio_codec_from_u8(1_u8).ok?)
  assert(frame.audio_codec_from_u8(99_u8).err?)

  # TicketScope x ClientKind isolation matrix (all 12 combinations)
  assert(frame.ticket_scope_allows?(frame.TicketScope::ScopeViewer, frame.ClientKind::Viewer))
  assert(!frame.ticket_scope_allows?(frame.TicketScope::ScopeViewer, frame.ClientKind::GuestIcd))
  assert(!frame.ticket_scope_allows?(frame.TicketScope::ScopeViewer, frame.ClientKind::GuestAgent))

  assert(!frame.ticket_scope_allows?(frame.TicketScope::ScopeGuest, frame.ClientKind::Viewer))
  assert(frame.ticket_scope_allows?(frame.TicketScope::ScopeGuest, frame.ClientKind::GuestIcd))
  assert(frame.ticket_scope_allows?(frame.TicketScope::ScopeGuest, frame.ClientKind::GuestAgent))

  assert(!frame.ticket_scope_allows?(frame.TicketScope::ScopeGuestIcd, frame.ClientKind::Viewer))
  assert(frame.ticket_scope_allows?(frame.TicketScope::ScopeGuestIcd, frame.ClientKind::GuestIcd))
  assert(!frame.ticket_scope_allows?(frame.TicketScope::ScopeGuestIcd, frame.ClientKind::GuestAgent))

  assert(!frame.ticket_scope_allows?(frame.TicketScope::ScopeGuestAgent, frame.ClientKind::Viewer))
  assert(!frame.ticket_scope_allows?(frame.TicketScope::ScopeGuestAgent, frame.ClientKind::GuestIcd))
  assert(frame.ticket_scope_allows?(frame.TicketScope::ScopeGuestAgent, frame.ClientKind::GuestAgent))

  test.eq!(frame.client_kind_to_u8(frame.ClientKind::Viewer), frame.CLIENT_KIND_VIEWER)
  test.eq!(frame.client_kind_to_u8(frame.ClientKind::GuestIcd), frame.CLIENT_KIND_GUEST_ICD)
  test.eq!(frame.client_kind_to_u8(frame.ClientKind::GuestAgent), frame.CLIENT_KIND_GUEST_AGENT)
  assert(frame.scope_allows_client_code?(frame.SCOPE_VIEWER, frame.CLIENT_KIND_VIEWER))
  assert(!frame.scope_allows_client_code?(frame.SCOPE_VIEWER, frame.CLIENT_KIND_GUEST_ICD))
  assert(!frame.scope_allows_client_code?(frame.SCOPE_VIEWER, frame.CLIENT_KIND_GUEST_AGENT))
  assert(!frame.scope_allows_client_code?(frame.SCOPE_GUEST, frame.CLIENT_KIND_VIEWER))
  assert(frame.scope_allows_client_code?(frame.SCOPE_GUEST, frame.CLIENT_KIND_GUEST_ICD))
  assert(frame.scope_allows_client_code?(frame.SCOPE_GUEST, frame.CLIENT_KIND_GUEST_AGENT))
  assert(frame.scope_allows_client_code?(frame.SCOPE_GUEST_ICD, frame.CLIENT_KIND_GUEST_ICD))
  assert(!frame.scope_allows_client_code?(frame.SCOPE_GUEST_ICD, frame.CLIENT_KIND_GUEST_AGENT))
  assert(frame.scope_allows_client_code?(frame.SCOPE_GUEST_AGENT, frame.CLIENT_KIND_GUEST_AGENT))
  assert(!frame.scope_allows_client_code?(frame.SCOPE_GUEST_AGENT, frame.CLIENT_KIND_GUEST_ICD))

  test.eq!(frame.ticket_scope_str(frame.TicketScope::ScopeViewer), "viewer")
  test.eq!(frame.ticket_scope_str(frame.TicketScope::ScopeGuest), "guest")
  test.eq!(frame.ticket_scope_str(frame.TicketScope::ScopeGuestIcd), "guest_icd")
  test.eq!(frame.ticket_scope_str(frame.TicketScope::ScopeGuestAgent), "guest_agent")
  test.eq!(frame.client_kind_str(frame.ClientKind::Viewer), "viewer")
  test.eq!(frame.client_kind_str(frame.ClientKind::GuestIcd), "guest_icd")
  test.eq!(frame.client_kind_str(frame.ClientKind::GuestAgent), "guest_agent")
  test.eq!(frame.usb_action_str(frame.UsbRedirAction::UsbAttach), "attach")
  test.eq!(frame.usb_action_str(frame.UsbRedirAction::UsbDetach), "detach")
  test.eq!(frame.usb_action_str(frame.UsbRedirAction::UsbAck), "ack")
  test.eq!(frame.usb_action_str(frame.UsbRedirAction::UsbError), "error")
  puts("  [ok] msg_types, codecs & ticket scope isolation")
end

def test_frame_header_golden_and_errors!
  # ABI layout size verification for #[repr(C)] hot-path headers
  test.eq!(Mem.size_of[frame.FrameHeader](), 16_u64)
  test.eq!(Mem.size_of[packets.AudioPacketMeta](), 16_u64)
  test.eq!(Mem.size_of[packets.CursorShapeMeta](), 12_u64)

  # Golden vector: IGPU, v1, VideoFrame(0x10), flags=0xA55A, payload_len=32, seq=0x12345678
  hdr_arr = match frame.encode_frame_header(frame.MsgType::VideoFrame, 0xA55A_u16, 32_u64, 0x1234_5678_u32)
  when Ok(h) then h
  when Err(_) then assert(false); return
  end
  expected = [73_u8, 71_u8, 80_u8, 85_u8, 1_u8, 16_u8, 90_u8, 165_u8, 32_u8, 0_u8, 0_u8, 0_u8, 120_u8, 86_u8, 52_u8, 18_u8]
  mut actual = Array[UInt8].new
  i = 0
  while i < 16
    actual.push!(hdr_arr[i])
    i += 1
  end
  assert_bytes_eq!(actual, expected)

  dec = match frame.decode_frame_header(actual.as_bytes)
  when Ok(h) then h
  when Err(_) then assert(false); return
  end
  test.eq!(dec.version, 1_u8)
  test.eq!(dec.msg_type, 0x10_u8)
  test.eq!(dec.flags, 0xA55A_u16)
  test.eq!(dec.payload_len, 32_u32)
  test.eq!(dec.seq, 0x1234_5678_u32)
  assert(dec.message_type.ok?)

  # Exact limit boundary succeeds; boundary + 1 fails
  assert(frame.decode_frame_header_limited(actual.as_bytes, 32_u64).ok?)
  assert(frame.decode_frame_header_limited(actual.as_bytes, 31_u64).err?)

  # Truncated header
  short_buf = [73_u8, 71_u8, 80_u8]
  assert(frame.decode_frame_header(short_buf.as_bytes).err?)

  # Invalid magic
  mut bad_magic = actual.as_bytes.to_array
  bad_magic[0] = 88_u8 # 'X'
  assert(frame.decode_frame_header(bad_magic.as_bytes).err?)

  # Unsupported version
  mut bad_ver = actual.as_bytes.to_array
  bad_ver[4] = 2_u8
  assert(frame.decode_frame_header(bad_ver.as_bytes).err?)

  # Unknown message type
  mut bad_mt = actual.as_bytes.to_array
  bad_mt[5] = 0xFE_u8
  assert(frame.decode_frame_header(bad_mt.as_bytes).err?)

  # Oversized payload rejected on encode & decode (even with max_payload = UInt64::MAX)
  assert(frame.encode_frame_header(frame.MsgType::VideoFrame, 0_u16, frame.MAX_PAYLOAD_LEN + 1_u64, 1_u32).err?)
  assert(frame.FrameHeader.create(frame.MsgType::VideoFrame, 0_u16, (frame.MAX_PAYLOAD_LEN + 1_u64).to_u32, 1_u32).err?)
  mut huge_hdr = actual.as_bytes.to_array
  huge_hdr[8] = 1_u8
  huge_hdr[9] = 0_u8
  huge_hdr[10] = 0_u8
  huge_hdr[11] = 4_u8 # 0x0400_0001 = 64 MiB + 1
  assert(frame.decode_frame_header_limited(huge_hdr.as_bytes, UInt64::MAX).err?)

  # FrameSpan: header claiming 32 bytes with 0 payload bytes -> Truncated
  assert(frame.parse_frame_span(actual.as_bytes).err?)
  # Append 32 payload bytes -> succeeds zero-copy
  mut full_frame = actual.as_bytes.to_array
  k = 0
  while k < 32
    full_frame.push!(0x55_u8)
    k += 1
  end
  span = match frame.parse_frame_span(full_frame.as_bytes)
  when Ok(s) then s
  when Err(_) then assert(false); return
  end
  test.eq!(span.payload_len, 32_u64)
  test.eq!(span.total_len, 48_u64)
  test.eq!(span.payload_bytes(full_frame.as_bytes).size, 32_u64)
  test.eq!(span.payload_bytes(full_frame.as_bytes).byte_at(0_u64), 0x55_u8)
  # Direct parse_frame_span_limited boundary checks
  assert(frame.parse_frame_span_limited(full_frame.as_bytes, 32_u64).ok?)
  assert(frame.parse_frame_span_limited(full_frame.as_bytes, 31_u64).err?)
  assert(frame.parse_frame_span_limited(full_frame.as_bytes.slice(0_u64, 47_u64), 32_u64).err?)

  # Framing & TLS chunk theorems
  test.eq!(frame.effective_max_payload(16_384_u64), 16_384_u64)
  test.eq!(frame.effective_max_payload(UInt64::MAX), frame.MAX_PAYLOAD_LEN)
  test.eq!(frame.frame_wire_len(0_u64), 16_u64)
  test.eq!(frame.frame_wire_len(100_u64), 116_u64)
  test.eq!(frame.incremental_read_chunk(0_u64), 0_u64)
  test.eq!(frame.incremental_read_chunk(1024_u64), 1024_u64)
  test.eq!(frame.incremental_read_chunk(1_000_000_u64), 65_536_u64)
  test.eq!(frame.tls_record_count(0_u64), 0_u64)
  test.eq!(frame.tls_record_count(1_u64), 1_u64)
  test.eq!(frame.tls_record_count(16_384_u64), 1_u64)
  test.eq!(frame.tls_record_count(16_385_u64), 2_u64)
  puts("  [ok] frame header golden vector, bounds & malformed rejections")
end

def test_hot_packets_golden_and_simd!
  # 1. VideoFramePacket 42-byte combined framed header golden vector (matches Rust VideoFramePacket::encode_framed_header)
  vf_hdr = match packets.encode_video_framed_header(
    55_u32, 9001_u64, 1_234_567_u64, 420_u32,
    1920_u16, 1080_u16, frame.VideoCodec::Av1, true, 13_u64
  )
  when Ok(h) then h
  when Err(_) then assert(false); return
  end
  expected_vf = [
    73_u8, 71_u8, 80_u8, 85_u8, 1_u8, 16_u8, 0_u8, 0_u8, 39_u8, 0_u8, 0_u8, 0_u8, 55_u8, 0_u8, 0_u8, 0_u8,
    41_u8, 35_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    135_u8, 214_u8, 18_u8, 0_u8, 0_u8, 0_u8, 0_u8, 0_u8,
    164_u8, 1_u8, 0_u8, 0_u8,
    128_u8, 7_u8, 56_u8, 4_u8, 3_u8, 1_u8
  ]
  mut got_vf = Array[UInt8].new
  i = 0
  while i < 42
    got_vf.push!(vf_hdr[i])
    i += 1
  end
  assert_bytes_eq!(got_vf, expected_vf)

  # Oversized video frame header rejected
  assert(packets.encode_video_framed_header(
    1_u32, 1_u64, 0_u64, 0_u32, 16_u16, 16_u16, frame.VideoCodec::H264, false, frame.MAX_PAYLOAD_LEN
  ).err?)

  # Decode video span from meta + payload
  mut vf_payload = Array[UInt8].new
  k = 16
  while k < 42
    vf_payload.push!(vf_hdr[k])
    k += 1
  end
  vf_payload.push!(0xAA_u8)
  vf_payload.push!(0xBB_u8)
  vspan = match packets.decode_video_span(vf_payload.as_bytes)
  when Ok(s) then s
  when Err(_) then assert(false); return
  end
  test.eq!(vspan.meta.frame_id, 9001_u64)
  test.eq!(vspan.meta.timestamp_us, 1_234_567_u64)
  test.eq!(vspan.meta.encode_us, 420_u32)
  test.eq!(vspan.meta.width, 1920_u16)
  test.eq!(vspan.meta.height, 1080_u16)
  assert(vspan.meta.keyframe?)
  assert(vspan.meta.video_codec.ok?)
  test.eq!(vspan.data_len, 2_u64)
  test.eq!(vspan.data_bytes(vf_payload.as_bytes).byte_at(1_u64), 0xBB_u8)

  # Truncated & invalid codec video rejection
  assert(packets.decode_video_meta([0_u8, 1_u8].as_bytes).err?)
  mut bad_v = vf_payload.as_bytes.to_array
  bad_v[24] = 0xFE_u8
  assert(packets.decode_video_meta(bad_v.as_bytes).err?)

  # 2. AudioPacket golden vector
  ameta = packets.AudioPacketMeta.create(frame.AudioCodec::Opus, 2_u8, 48_000_u32, 123_456_789_u64)
  ab = ameta.encode_meta
  mut aud_raw = Array[UInt8].new
  a_i = 0
  while a_i < 16
    aud_raw.push!(ab[a_i])
    a_i += 1
  end
  aud_raw.push!(0xDE_u8)
  aud_raw.push!(0xAD_u8)
  aud_raw.push!(0xBE_u8)
  aud_raw.push!(0xEF_u8)
  expected_aud = [1_u8, 2_u8, 0_u8, 0_u8, 128_u8, 187_u8, 0_u8, 0_u8, 21_u8, 205_u8, 91_u8, 7_u8, 0_u8, 0_u8, 0_u8, 0_u8, 222_u8, 173_u8, 190_u8, 239_u8]
  assert_bytes_eq!(aud_raw, expected_aud)
  aspan = match packets.decode_audio_span(aud_raw.as_bytes)
  when Ok(s) then s
  when Err(_) then assert(false); return
  end
  test.eq!(aspan.meta.channels, 2_u8)
  test.eq!(aspan.meta.sample_rate, 48_000_u32)
  test.eq!(aspan.meta.timestamp_us, 123_456_789_u64)
  assert(aspan.meta.audio_codec.ok?)
  test.eq!(aspan.data_bytes(aud_raw.as_bytes).size, 4_u64)
  assert(packets.decode_audio_meta([0_u8, 1_u8].as_bytes).err?)
  mut bad_aud = aud_raw.as_bytes.to_array
  bad_aud[0] = 99_u8
  assert(packets.decode_audio_meta(bad_aud.as_bytes).err?)

  # 3. CursorShapePacket golden vector & bounds checks
  cmeta = packets.CursorShapeMeta.create(2_u16, 2_u16, 1_u16, 0_u16, true)
  cb = cmeta.encode_meta
  mut cur_raw = Array[UInt8].new
  c_i = 0
  while c_i < 12
    cur_raw.push!(cb[c_i])
    c_i += 1
  end
  expected_cur_hdr = [2_u8, 0_u8, 2_u8, 0_u8, 1_u8, 0_u8, 0_u8, 0_u8, 1_u8, 0_u8, 0_u8, 0_u8]
  assert_bytes_eq!(cur_raw, expected_cur_hdr)
  p_i = 0
  while p_i < 16
    cur_raw.push!(255_u8)
    p_i += 1
  end
  cspan = match packets.decode_cursor_span(cur_raw.as_bytes)
  when Ok(s) then s
  when Err(_) then assert(false); return
  end
  test.eq!(cspan.meta.width, 2_u16)
  test.eq!(cspan.meta.height, 2_u16)
  test.eq!(cspan.meta.hotspot_x, 1_u16)
  test.eq!(cspan.meta.hotspot_y, 0_u16)
  assert(cspan.meta.visible?)
  test.eq!(cspan.rgba_bytes(cur_raw.as_bytes).size, 16_u64)

  # Malformed cursor: truncated, dim > 256, RGBA length mismatch
  assert(packets.decode_cursor_span([0_u8, 0_u8, 0_u8].as_bytes).err?)
  huge_c = packets.CursorShapeMeta.create(257_u16, 1_u16, 0_u16, 0_u16, false).encode_meta
  mut huge_c_arr = Array[UInt8].new
  hi = 0
  while hi < 12
    huge_c_arr.push!(huge_c[hi])
    hi += 1
  end
  assert(packets.decode_cursor_span(huge_c_arr.as_bytes).err?)
  assert(packets.decode_cursor_span(cur_raw.as_bytes.slice(0_u64, 27_u64)).err?)

  # 4. ClipboardView, FileTransferChunkView, UsbRedirDataView
  clip_golden = [9_u8, 0_u8, 105_u8, 109_u8, 97_u8, 103_u8, 101_u8, 47_u8, 112_u8, 110_u8, 103_u8, 137_u8, 80_u8, 78_u8, 71_u8, 1_u8, 2_u8, 3_u8, 4_u8]
  cview = match packets.decode_clipboard_view(clip_golden.as_bytes)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(cview.mime.size, 9_u64)
  test.eq!(cview.data.size, 8_u64)
  assert(packets.decode_clipboard_view([5_u8].as_bytes).err?)
  assert(packets.decode_clipboard_view([5_u8, 0_u8, 97_u8].as_bytes).err?)

  ftc_golden = [77_u8, 0_u8, 0_u8, 0_u8, 104_u8, 101_u8, 108_u8, 108_u8, 111_u8]
  fview = match packets.decode_file_chunk_view(ftc_golden.as_bytes)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(fview.transfer_id, 77_u32)
  test.eq!(fview.data.size, 5_u64)
  assert(packets.decode_file_chunk_view([1_u8, 2_u8, 3_u8].as_bytes).err?)
  fch = packets.encode_file_chunk_header(0x1234_5678_u32)
  test.eq!(fch[0], 0x78_u8)
  test.eq!(fch[1], 0x56_u8)
  test.eq!(fch[2], 0x34_u8)
  test.eq!(fch[3], 0x12_u8)

  usb_golden = [2_u8, 222_u8, 173_u8, 190_u8, 239_u8]
  uview = match packets.decode_usb_data_view(usb_golden.as_bytes)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(uview.slot, 2_u8)
  test.eq!(uview.data.size, 4_u64)
  u_empty = Array[UInt8].new
  assert(packets.decode_usb_data_view(u_empty.as_bytes).err?)
  assert(packets.valid_usb_slot?(0_u8))
  assert(packets.valid_usb_slot?(3_u8))
  assert(!packets.valid_usb_slot?(4_u8))
  uh = packets.encode_usb_data_header(2_u8)
  test.eq!(uh[0], 2_u8)

  # Packet wire length theorems
  test.eq!(packets.video_payload_len(100_u64), 126_u64)
  test.eq!(packets.video_framed_wire_len(100_u64), 142_u64)
  test.eq!(packets.audio_payload_len(100_u64), 116_u64)
  test.eq!(packets.cursor_rgba_bytes(32_u16, 32_u16), 4096_u64)
  test.eq!(packets.cursor_wire_len(32_u16, 32_u16), 4108_u64)
  test.eq!(packets.clipboard_wire_len(9_u64, 8_u64), 19_u64)
  test.eq!(packets.file_chunk_wire_len(5_u64), 9_u64)
  test.eq!(packets.usb_data_wire_len(4_u64), 5_u64)

  # 5. SIMD scanner (`u8x16`) & fast byte search
  clean_long = "infinibay://connect?host=gpu.example.com&port=9443&vm=vm-01"
  assert(!packets.has_ascii_ctrl_or_space_simd?(clean_long.as_bytes))
  # >=16-byte UTF-8 non-control string (bytes >= 0x80) must NOT be misclassified as <= 0x20
  utf8_long = "café-résumé-日本語-über-gpu-01"
  assert(utf8_long.byte_len >= 16)
  assert(!packets.has_ascii_ctrl_or_space_simd?(utf8_long.as_bytes))
  ctrl_in_simd = "infinibay://con\nect?host=gpu.example.com"
  assert(packets.has_ascii_ctrl_or_space_simd?(ctrl_in_simd.as_bytes))
  del_in_simd = "0123456789\x7F123456789"
  assert(packets.has_ascii_ctrl_or_space_simd?(del_in_simd.as_bytes))
  space_in_tail = "0123456789abcdef tail"
  assert(packets.has_ascii_ctrl_or_space_simd?(space_in_tail.as_bytes))
  assert(packets.has_ascii_ctrl_or_space_simd?("a b".as_bytes))
  assert(!packets.has_ascii_ctrl_or_space_simd?("clean".as_bytes))
  match packets.find_byte_fast("vm-01.1800000000.sig".as_bytes, 46_u8)
  when Some(pos) then test.eq!(pos, 5)
  when None      then assert(false)
  end
  assert(packets.find_byte_fast("nodots".as_bytes, 46_u8).none?)
  puts("  [ok] hot packets golden vectors, malformed rejections & SIMD scanner")
end

def test_validation_and_coalescing!
  # Resolution & surface sizing
  assert(validation.valid_resolution?(1920_u16, 1080_u16))
  assert(!validation.valid_resolution?(32_u16, 1080_u16))
  assert(!validation.valid_resolution?(8000_u16, 1080_u16))
  test.eq!(validation.clamp_display_width(0_u16), 64_u16)
  test.eq!(validation.clamp_display_width(1921_u16), 1920_u16)
  test.eq!(validation.clamp_display_width(10000_u16), 7680_u16)
  test.eq!(validation.clamp_display_height(10_u16), 64_u16)
  test.eq!(validation.clamp_display_height(1081_u16), 1080_u16)
  test.eq!(validation.clamp_display_height(9000_u16), 4320_u16)
  test.eq!(validation.bgra_surface_bytes(1920_u16, 1080_u16), 8_294_400_u64)
  test.eq!(validation.nv12_surface_bytes(1920_u16, 1080_u16), 3_110_400_u64)

  # FPS, pacing & adaptive bitrate
  assert(validation.valid_fps?(60_u16))
  assert(!validation.valid_fps?(0_u16))
  assert(!validation.valid_fps?(300_u16))
  test.eq!(validation.clamp_fps(0_u16), 1_u16)
  test.eq!(validation.clamp_fps(60_u16), 60_u16)
  test.eq!(validation.clamp_fps(500_u16), 240_u16)
  test.eq!(validation.frame_interval_us(60_u16), 16_666_u64)
  test.eq!(validation.frame_interval_us(240_u16), 4_166_u64)
  test.eq!(validation.clamp_bitrate_kbps(100_u32), 500_u32)
  test.eq!(validation.clamp_bitrate_kbps(10_000_u32), 10_000_u32)
  test.eq!(validation.clamp_bitrate_kbps(999_999_u32), 250_000_u32)
  test.eq!(validation.frame_byte_budget(12_000_u32, 60_u16), 25_000_u64)
  test.eq!(validation.frame_byte_budget_60fps(12_000_u32), 25_000_u64)
  test.eq!(validation.adapt_bitrate_kbps(10_000_u32, 3_u32, 10_000_u64), 7_500_u32)
  test.eq!(validation.adapt_bitrate_kbps(10_000_u32, 1_u32, 10_000_u64), 9_000_u32)
  test.eq!(validation.adapt_bitrate_kbps(10_000_u32, 0_u32, 10_000_u64), 10_500_u32)
  test.eq!(validation.adapt_bitrate_kbps(10_000_u32, 0_u32, 30_000_u64), 10_000_u32)
  test.eq!(validation.adapt_bitrate_kbps(500_u32, 5_u32, 100_000_u64), 500_u32)
  test.eq!(validation.adapt_bitrate_kbps(250_000_u32, 0_u32, 1_000_u64), 250_000_u32)

  # Mouse, wheel, stylus & monitor containment
  test.eq!(validation.clamp_coord(-50_i32, 1920_u16), 0_i32)
  test.eq!(validation.clamp_coord(500_i32, 1920_u16), 500_i32)
  test.eq!(validation.clamp_coord(5000_i32, 1920_u16), 1919_i32)
  test.eq!(validation.normalize_coord_u16(-10_i32, 1920_u16), 0_u16)
  test.eq!(validation.normalize_coord_u16(1919_i32, 1920_u16), 65_535_u16)
  test.eq!(validation.normalize_coord_u16(1920_i32, 1920_u16), 65_535_u16)
  mid = validation.normalize_coord_u16(960_i32, 1921_u16)
  assert(mid >= 32_760_u16 && mid <= 32_775_u16)
  test.eq!(validation.normalize_coord_u16(10_i32, 1_u16), 0_u16)
  test.eq!(validation.normalize_coord_i32(-5_i32, 1920_u16), 0_i32)
  test.eq!(validation.normalize_coord_i32(1919_i32, 1920_u16), 65_535_i32)
  mid_i32 = validation.normalize_coord_i32(960_i32, 1921_u16)
  assert(mid_i32 >= 32_760_i32 && mid_i32 <= 32_775_i32)
  test.eq!(validation.clamp_coalesced_delta(-50_000_i32), -32_767_i32)
  test.eq!(validation.clamp_coalesced_delta(0_i32), 0_i32)
  test.eq!(validation.clamp_coalesced_delta(50_000_i32), 32_767_i32)
  test.eq!(validation.clamp_wheel_delta(-5000_i16), -1200_i16)
  test.eq!(validation.clamp_wheel_delta(5000_i16), 1200_i16)
  test.eq!(validation.clamp_wheel_delta(120_i16), 120_i16)
  test.eq!(validation.clamp_stylus_pressure_q15(-5_i32), 0_i32)
  test.eq!(validation.clamp_stylus_pressure_q15(40_000_i32), 32_767_i32)
  test.eq!(validation.clamp_stylus_pressure_q15(16_384_i32), 16_384_i32)
  test.eq!(validation.clamp_stylus_tilt_q15(-50_000_i32), -32_767_i32)
  test.eq!(validation.clamp_stylus_tilt_q15(50_000_i32), 32_767_i32)
  test.eq!(validation.clamp_stylus_tilt_q15(-100_i32), -100_i32)
  assert(validation.monitor_contains_point?(0_i32, 0_i32, 1920_u16, 1080_u16, 1919_i32, 1079_i32))
  assert(!validation.monitor_contains_point?(0_i32, 0_i32, 1920_u16, 1080_u16, 1920_i32, 0_i32))

  # MouseCoalescer & batch count
  mut mc = validation.MouseCoalescer.empty
  assert(!mc.push_relative!(10_i32, -5_i32))
  assert(!mc.push_relative!(20_i32, 15_i32))
  test.eq!(mc.dx, 30_i32)
  test.eq!(mc.dy, 10_i32)
  test.eq!(mc.pending_events, 2_u32)
  mut n = 2
  while n < 63
    assert(!mc.push_relative!(1000_i32, -1000_i32))
    n += 1
  end
  # 64th event triggers flush signal
  assert(mc.push_relative!(1000_i32, -1000_i32))
  test.eq!(mc.pending_events, 64_u32)
  test.eq!(mc.dx, 32_767_i32)
  test.eq!(mc.dy, -32_767_i32)
  # Further push while full stays capped at 64 and signals flush
  assert(mc.push_relative!(1_i32, 1_i32))
  test.eq!(mc.pending_events, 64_u32)
  mc.reset!
  test.eq!(mc.dx, 0_i32)
  test.eq!(mc.dy, 0_i32)
  test.eq!(mc.pending_events, 0_u32)
  test.eq!(validation.coalesce_batch_count(10_u32), 10_u32)
  test.eq!(validation.coalesce_batch_count(200_u32), 64_u32)

  # VRAM balloon reclaim
  test.eq!(validation.vram_reclaim_amount(8192_u64, 4096_u64, 2048_u64), 4096_u64)
  test.eq!(validation.vram_reclaim_amount(8192_u64, 512_u64, 2048_u64), 6144_u64)
  test.eq!(validation.vram_reclaim_amount(4096_u64, 8192_u64, 2048_u64), 0_u64)
  puts("  [ok] streaming validation, pacing, clamping, coalescing & VRAM reclaim")
end

def main
  puts("=== InfiniGPU Frame, Hot Packets & Validation Test Suite ===")
  test_msg_types_codecs_and_scopes!
  test_frame_header_golden_and_errors!
  test_hot_packets_golden_and_simd!
  test_validation_and_coalescing!
  puts("PASS: frame_packets_test")
end
