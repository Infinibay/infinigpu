# InfiniGPU Wire Protocol — Auth/HMAC Tickets, URI Validation, Owned Messages & Main Theorems Test Suite

module InfiniGpuAuthUriMessagesTest

import std.test as test
import src.frame as frame
import src.auth_uri as auth_uri
import src.messages as messages
import src.main as proto_main

def test_hmac_tickets_golden_vectors!
  # Golden vector 1: legacy sign_ticket("super-secret", "vm-abc", 1800000000)
  t1 = auth_uri.sign_ticket("super-secret", "vm-abc", 1_800_000_000_u64)
  test.eq!(t1, "vm-abc.1800000000.79059b41bac9f8f29e13cdb71924aa994ee157ed0ba2c4706fb95c9a433a072c")
  c1 = match auth_uri.verify_ticket_claims_at("super-secret", t1, 1_700_000_000_u64)
  when Some(c) then c
  when None    then assert(false); return
  end
  test.eq!(c1.vm_id, "vm-abc")
  test.eq!(c1.exp_s, 1_800_000_000_u64)
  assert(c1.jti.none?)
  test.eq!(frame.ticket_scope_to_u8(c1.scope), frame.SCOPE_VIEWER)
  # Wrong secret & expired rejection
  assert(auth_uri.verify_ticket_claims_at("wrong-secret", t1, 1_700_000_000_u64).none?)
  assert(auth_uri.verify_ticket_claims_at("super-secret", t1, 1_800_000_001_u64).none?)
  # Exact expiry boundary succeeds
  assert(auth_uri.verify_ticket_claims_at("super-secret", t1, 1_800_000_000_u64).some?)

  # Golden vector 2: scoped sign_ticket_with_scope("test-scope-secret", "vm-1", 1800000000, ScopeGuest)
  t2 = auth_uri.sign_ticket_with_scope("test-scope-secret", "vm-1", 1_800_000_000_u64, frame.TicketScope::ScopeGuest)
  test.eq!(t2, "vm-1.1800000000.guest.473d9d3a9a49ca577552e62f0c50e85764fb981bf3e1a6cbe1d2ceb9f234c4cf")
  c2 = match auth_uri.verify_ticket_claims_at("test-scope-secret", t2, 1_700_000_000_u64)
  when Some(c) then c
  when None    then assert(false); return
  end
  test.eq!(c2.vm_id, "vm-1")
  test.eq!(frame.ticket_scope_to_u8(c2.scope), frame.SCOPE_GUEST)
  assert(!frame.ticket_scope_allows?(c2.scope, frame.ClientKind::Viewer))
  assert(frame.ticket_scope_allows?(c2.scope, frame.ClientKind::GuestIcd))
  assert(frame.ticket_scope_allows?(c2.scope, frame.ClientKind::GuestAgent))

  # Live wall-clock verify_ticket_claims & verify_ticket with far-future expiry (year 2100)
  t_live = auth_uri.sign_ticket_with_scope("live-sec", "vm-live", 4_102_444_800_u64, frame.TicketScope::ScopeGuestAgent)
  assert(auth_uri.verify_ticket_claims("live-sec", t_live).some?)
  match auth_uri.verify_ticket("live-sec", t_live)
  when Some((vid, exp))
    test.eq!(vid, "vm-live")
    test.eq!(exp, 4_102_444_800_u64)
  when None
    assert(false)
  end
  t_expired = auth_uri.sign_ticket_with_scope("live-sec", "vm-old", 1_u64, frame.TicketScope::ScopeGuestIcd)
  assert(auth_uri.verify_ticket_claims("live-sec", t_expired).none?)

  # Golden vector 3: Backend 2-part base64url JSON + base64url HMAC-SHA256 (epoch ms -> s, default Viewer, jti)
  backend_tkt = "eyJtaWQiOiJ2bS11dWlkLTEyMyIsImp0aSI6Imp0aS1hYmMtMTIzIiwiZXhwIjoxODAwMDAwMDAwMDAwfQ.ZwHxbFuqtD_nuS4_JecDsfrzk6qMFvh2DRBs9-w2tFo"
  bc = match auth_uri.verify_ticket_claims_at("super-secret-key", backend_tkt, 1_700_000_000_u64)
  when Some(c) then c
  when None    then assert(false); return
  end
  test.eq!(bc.vm_id, "vm-uuid-123")
  test.eq!(bc.exp_s, 1_800_000_000_u64)
  match bc.jti
  when Some(j) then test.eq!(j, "jti-abc-123")
  when None    then assert(false)
  end
  test.eq!(frame.ticket_scope_to_u8(bc.scope), frame.SCOPE_VIEWER)
  assert(auth_uri.verify_ticket_claims_at("wrong-key", backend_tkt, 1_700_000_000_u64).none?)
  assert(auth_uri.verify_ticket_claims_at("super-secret-key", "eyJtaWQiOiJ2bSJ9.AAAA", 1_700_000_000_u64).none?)

  # Golden vector 4: Backend conflicting scope & kind MUST be rejected
  bad_scope_tkt = "eyJtaWQiOiJ2bS1iYWNrZW5kIiwiZXhwIjoxODAwMDAwMDAwMDAwLCJzY29wZSI6InZpZXdlciIsImtpbmQiOiJndWVzdCJ9.td_XGQo6AQmXVemBzYgabAiRmUCjyokPddgk2ocK-sU"
  assert(auth_uri.verify_ticket_claims_at("super-secret-key", bad_scope_tkt, 1_700_000_000_u64).none?)

  # Golden vector 5: Backend explicit guest_icd scope with epoch seconds
  gicd_tkt = "eyJtaWQiOiJ2bS1ncHUiLCJleHAiOjE4MDAwMDAwMDAsInNjb3BlIjoiZ3Vlc3RfaWNkIn0.R4QsVtOEI_0eMWwvr6f0uekiGG9P_IDzVjSM-78cNAw"
  gc = match auth_uri.verify_ticket_claims_at("super-secret-key", gicd_tkt, 1_700_000_000_u64)
  when Some(c) then c
  when None    then assert(false); return
  end
  test.eq!(gc.vm_id, "vm-gpu")
  test.eq!(frame.ticket_scope_to_u8(gc.scope), frame.SCOPE_GUEST_ICD)

  # Scope parser & expiry kernels
  assert(auth_uri.parse_ticket_scope("  VIEWER ").some?)
  assert(auth_uri.parse_ticket_scope("guest").some?)
  assert(auth_uri.parse_ticket_scope("guest_icd").some?)
  assert(auth_uri.parse_ticket_scope("guest_agent").some?)
  assert(auth_uri.parse_ticket_scope("admin").none?)
  test.eq!(auth_uri.normalize_exp_secs(1_800_000_000_000_u64), 1_800_000_000_u64)
  test.eq!(auth_uri.normalize_exp_secs(1_800_000_000_u64), 1_800_000_000_u64)
  assert(auth_uri.ticket_expired?(10_u64, 11_u64))
  assert(!auth_uri.ticket_expired?(10_u64, 10_u64))
  puts("  [ok] HMAC-SHA256 ticket golden vectors & scope isolation")
end

def test_uri_host_vm_and_connection_file!
  # Host, loopback, VM ID, ticket & control char validation
  assert(auth_uri.is_valid_host?("gpu.example.com"))
  assert(auth_uri.is_valid_host?("10.0.0.5"))
  assert(auth_uri.is_valid_host?("[::1]"))
  assert(auth_uri.is_valid_host?("[2001:db8::1]"))
  assert(!auth_uri.is_valid_host?(""))
  assert(!auth_uri.is_valid_host?("[not-an-ip]"))
  assert(!auth_uri.is_valid_host?("[::1"))
  assert(!auth_uri.is_valid_host?("-bad-host"))
  assert(!auth_uri.is_valid_host?("bad-host-"))
  assert(!auth_uri.is_valid_host?("a..b"))

  assert(auth_uri.is_loopback_host?("localhost"))
  assert(auth_uri.is_loopback_host?("  LOCALHOST "))
  assert(auth_uri.is_loopback_host?("127.0.0.1"))
  assert(auth_uri.is_loopback_host?("[::1]"))
  assert(!auth_uri.is_loopback_host?("10.0.0.1"))
  assert(!auth_uri.is_loopback_host?(""))

  assert(auth_uri.is_valid_vm_id?("vm-01_prod.eu"))
  assert(!auth_uri.is_valid_vm_id?(""))
  assert(!auth_uri.is_valid_vm_id?(".hidden"))
  assert(!auth_uri.is_valid_vm_id?(".."))
  assert(!auth_uri.is_valid_vm_id?("vm..escape"))
  assert(!auth_uri.is_valid_vm_id?("vm/01"))

  assert(auth_uri.is_valid_ticket?("abc_123.def-456"))
  assert(!auth_uri.is_valid_ticket?("bad ticket!"))

  # Direct coverage of port, URI length, codepoint & ASCII whitespace helpers
  assert(!auth_uri.valid_tcp_port?(0_u16))
  assert(auth_uri.valid_tcp_port?(1_u16))
  assert(auth_uri.valid_tcp_port?(65_535_u16))
  assert(!auth_uri.uri_len_allowed?(-1))
  assert(auth_uri.uri_len_allowed?(0))
  assert(auth_uri.uri_len_allowed?(2048))
  assert(!auth_uri.uri_len_allowed?(2049))
  assert(auth_uri.is_disallowed_cp?(0x00))
  assert(auth_uri.is_disallowed_cp?(0x1F))
  assert(auth_uri.is_disallowed_cp?(0x7F))
  assert(auth_uri.is_disallowed_cp?(0x85))
  assert(auth_uri.is_disallowed_cp?(0x202E))
  assert(auth_uri.is_disallowed_cp?(0x2066))
  assert(auth_uri.is_disallowed_cp?(0x200E))
  assert(auth_uri.is_disallowed_cp?(0x200F))
  assert(!auth_uri.is_disallowed_cp?(0x20))
  assert(!auth_uri.is_disallowed_cp?(0x41))
  assert(!auth_uri.is_disallowed_cp?(0x00E9))
  assert(auth_uri.has_ascii_whitespace?("a b"))
  assert(auth_uri.has_ascii_whitespace?("a\tb"))
  assert(auth_uri.has_ascii_whitespace?("a\nb"))
  assert(!auth_uri.has_ascii_whitespace?("gpu.example.com"))

  assert(!auth_uri.has_disallowed_control_chars?("Workstation 01"))
  assert(auth_uri.has_disallowed_control_chars?("bad\nline"))
  assert(auth_uri.has_disallowed_control_chars?("bad\x07bell"))
  # Bidi RLO U+202E (UTF-8: E2 80 AE)
  mut bidi = String.new
  bidi << "  "
  bidi.push_byte!(0xE2_u8)
  bidi.push_byte!(0x80_u8)
  bidi.push_byte!(0xAE_u8)
  bidi << "VM"
  bidi.push_byte!(0x07_u8)
  bidi << "01  "
  assert(auth_uri.has_disallowed_control_chars?(bidi))
  cleaned = auth_uri.sanitize_display_name(bidi)
  test.eq!(cleaned, "VM01")

  # Percent decode
  match auth_uri.percent_decode("Workstation%2001+GPU")
  when Ok(s) then test.eq!(s, "Workstation 01 GPU")
  when Err(_) then assert(false)
  end
  assert(auth_uri.percent_decode("bad%2").err?)
  assert(auth_uri.percent_decode("bad%ZZ").err?)
  assert(auth_uri.percent_decode("%FF%FE").err?)

  # Canonical infinibay:// URI (case-insensitive scheme + connect/? + all params)
  u = match auth_uri.parse_connection_uri(
    "InFiNiBaY://CONNECT/?host=gpu.miestudio.com&port=9444&vm=vm_01&ticket=abc.def&name=Workstation%2001&tls=0&api=https%3A%2F%2Fapp.example.com&token=jwt_xyz"
  )
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(u.host, "gpu.miestudio.com")
  test.eq!(u.port, 9444_u16)
  test.eq!(u.ticket, "abc.def")
  assert(!u.is_legacy)
  match u.vm_id when Some(v) then test.eq!(v, "vm_01") when None then assert(false) end
  match u.name when Some(v) then test.eq!(v, "Workstation 01") when None then assert(false) end
  match u.tls when Some(v) then assert(!v) when None then assert(false) end
  match u.api_url when Some(v) then test.eq!(v, "https://app.example.com") when None then assert(false) end
  match u.auth_token when Some(v) then test.eq!(v, "jwt_xyz") when None then assert(false) end
  dbg = u.debug_redacted
  assert(dbg.find("[REDACTED]").some?)
  assert(dbg.find("abc.def").none?)
  assert(dbg.find("jwt_xyz").none?)

  # Legacy infinigpu:// URI (IPv4 & IPv6)
  leg = match auth_uri.parse_connection_uri("infinigpu://tok.123@10.0.0.5:9443/vm-2")
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  assert(leg.is_legacy)
  test.eq!(leg.host, "10.0.0.5")
  test.eq!(leg.port, 9443_u16)
  test.eq!(leg.ticket, "tok.123")
  match leg.vm_id when Some(v) then test.eq!(v, "vm-2") when None then assert(false) end

  ipv6 = match auth_uri.parse_infinigpu_uri("infinigpu://tok@[::1]:9444/vm1")
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(ipv6.host, "[::1]")
  test.eq!(ipv6.port, 9444_u16)
  test.eq!(ipv6.ticket, "tok")
  test.eq!(ipv6.path, "/vm1")

  # Malformed URI rejections
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4&vm=x&ticket=t&--share-dir=/etc").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4&vm=-evil&ticket=t").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4&vm=x&ticket=-evil").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4&vm=x&ticket=t&token=--evil").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4&vm=x&ticket=t&name=%2Dflag").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4\r\n&vm=x").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4&port=0&vm=x").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4&vm=x&tls=maybe").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4&vm=x&api=ftp://bad").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4&vm=x&unknown=1").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?vm=x").err?)
  assert(auth_uri.parse_connection_uri("infinibay://connect?host=1.2.3.4").err?)
  assert(auth_uri.parse_connection_uri("http://example.com").err?)
  assert(auth_uri.parse_infinigpu_uri("infinigpu://[::1").err?)
  assert(auth_uri.parse_infinigpu_uri("infinigpu://:9443").err?)

  # URI redaction
  test.eq!(
    auth_uri.redact_uri("infinibay://connect?host=a.com&ticket=secret123&token=jwt999&vm=x"),
    "infinibay://connect?host=a.com&ticket=[REDACTED]&token=[REDACTED]&vm=x"
  )
  test.eq!(
    auth_uri.redact_uri("infinigpu://secret123@10.0.0.1:9443/vm-1"),
    "infinigpu://[REDACTED]@10.0.0.1:9443/vm-1"
  )
  test.eq!(auth_uri.redact_uri("infinigpu://10.0.0.1:9443/vm-1"), "infinigpu://10.0.0.1:9443/vm-1")

  # .infinibay ConnectionFile parsing & validation
  cf_json = r#"{"version":1,"type":"infinigpu-connect","host":"gpu.local","port":9443,"vm_id":"vm-1","ticket":"a.b"}"#
  mut cf = match auth_uri.ConnectionFile.from_json(cf_json)
  when Ok(c) then c
  when Err(_) then assert(false); return
  end
  assert(cf.tls)
  assert(cf.delete_after_open)
  assert(cf.validate.ok?)
  cf.version = 2_u32
  assert(cf.validate.err?)
  cf.version = 1_u32
  cf.file_type = "other"
  assert(cf.validate.err?)
  cf.file_type = "infinigpu-connect"
  cf.port = 0_u16
  assert(cf.validate.err?)
  cf.port = 9443_u16
  cf.host = "-bad"
  assert(cf.validate.err?)
  cf.host = "gpu.local"
  cf.vm_id = "../escape"
  assert(cf.validate.err?)
  cf.vm_id = "vm-1"
  cf.ticket = "bad ticket!"
  assert(cf.validate.err?)

  shortcut_json = r#"{"version":1,"type":"infinigpu-connect","server_url":"https://app.example.com"}"#
  sc = match auth_uri.ConnectionFile.from_json(shortcut_json)
  when Ok(c) then c
  when Err(_) then assert(false); return
  end
  assert(sc.validate.ok?)
  assert(auth_uri.ConnectionFile.from_json("{bad").err?)
  puts("  [ok] URI validation, redaction & .infinibay ConnectionFile")
end

def test_owned_messages_and_json_codecs!
  # Owned Frame round-trip with flags preserved
  mut f = messages.Frame.create(frame.MsgType::Pong, 123_u32, [1_u8, 2_u8, 3_u8])
  f.flags = 0xA55A_u16
  wire = match f.encode_wire
  when Ok(w) then w
  when Err(_) then assert(false); return
  end
  test.eq!(wire.size, 19_u64)
  fdec = match messages.decode_frame(wire.as_bytes)
  when Ok(d) then d
  when Err(_) then assert(false); return
  end
  test.eq!(frame.msg_type_to_u8(fdec.msg_type), frame.MSG_PONG)
  test.eq!(fdec.flags, 0xA55A_u16)
  test.eq!(fdec.seq, 123_u32)
  test.eq!(fdec.payload.size, 3_u64)
  assert(messages.decode_frame_limited(wire.as_bytes, 2_u64).err?)

  # Owned VideoFramePacket, AudioPacket, CursorShapePacket, ClipboardPayload, FileTransferChunkPacket, UsbRedirDataPacket
  vp = messages.VideoFramePacket.new(
    frame_id: 42_u64, timestamp_us: 123_456_789_u64, encode_us: 2300_u32,
    width: 1280_u16, height: 720_u16, codec: frame.VideoCodec::H264, is_keyframe: true,
    data: [0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8, 0x42_u8]
  )
  vp_raw = vp.encode
  vp_dec = match messages.VideoFramePacket.decode(vp_raw.as_bytes)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(vp_dec.frame_id, 42_u64)
  test.eq!(vp_dec.data.size, 6_u64)
  assert(vp_dec.is_keyframe)

  ap = messages.AudioPacket.new(
    codec: frame.AudioCodec::PcmS16Le, channels: 2_u8, sample_rate: 48_000_u32,
    timestamp_us: 55_000_u64, data: [1_u8, 2_u8, 3_u8, 4_u8]
  )
  ap_dec = match messages.AudioPacket.decode(ap.encode.as_bytes)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(ap_dec.sample_rate, 48_000_u32)
  test.eq!(ap_dec.data.size, 4_u64)

  cp = messages.CursorShapePacket.new(
    width: 1_u16, height: 1_u16, hotspot_x: 0_u16, hotspot_y: 0_u16, visible: true,
    rgba: [255_u8, 0_u8, 0_u8, 255_u8]
  )
  cp_dec = match messages.CursorShapePacket.decode(cp.encode.as_bytes)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(cp_dec.width, 1_u16)
  test.eq!(cp_dec.rgba.size, 4_u64)

  clip = messages.ClipboardPayload.new(mime: "image/png", data: [137_u8, 80_u8, 78_u8, 71_u8])
  clip_enc = match clip.encode
  when Ok(b) then b
  when Err(_) then assert(false); return
  end
  clip_dec = match messages.ClipboardPayload.decode(clip_enc.as_bytes)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(clip_dec.mime, "image/png")
  test.eq!(clip_dec.data.size, 4_u64)
  # Invalid UTF-8 MIME rejected
  assert(messages.ClipboardPayload.decode([2_u8, 0_u8, 0xFF_u8, 0xFE_u8, 120_u8].as_bytes).err?)

  ftc = messages.FileTransferChunkPacket.new(transfer_id: 77_u32, data: [104_u8, 105_u8])
  ftc_dec = match messages.FileTransferChunkPacket.decode(ftc.encode.as_bytes)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(ftc_dec.transfer_id, 77_u32)
  test.eq!(ftc_dec.data.size, 2_u64)

  usb = messages.UsbRedirDataPacket.new(slot: 2_u8, data: [0xDE_u8, 0xAD_u8])
  usb_dec = match messages.UsbRedirDataPacket.decode(usb.encode.as_bytes)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(usb_dec.slot, 2_u8)
  test.eq!(usb_dec.data.size, 2_u64)

  # JSON control payloads round-trip
  hello = messages.AuthHello.new(
    ticket: "t1", client_kind: frame.ClientKind::Viewer, vm_id: "vm-01",
    preferred_gpu: Some(0_u32), preferred_codec: Some(frame.VideoCodec::H264),
    width: Some(1920_u16), height: Some(1080_u16), fps: Some(60_u16),
    vram_min_mb: Some(2048_u64), vram_max_mb: Some(8192_u64),
    session_token: Some("tok-reconnect")
  )
  h_frame = messages.Frame.from_json_str(frame.MsgType::AuthHello, 7_u32, hello.to_json)
  test.eq!(h_frame.seq, 7_u32)
  h_dec = match messages.AuthHello.from_json(hello.to_json)
  when Ok(v) then v
  when Err(_) then assert(false); return
  end
  test.eq!(h_dec.vm_id, "vm-01")
  match h_dec.session_token when Some(s) then test.eq!(s, "tok-reconnect") when None then assert(false) end

  ack = messages.AuthAck.new(
    ok: true, session_id: "sess-1", gpu_index: 0_u32, gpu_name: "RTX A5000",
    render_node: "/dev/dri/renderD128", vram_quota_mb: 8192_u64, vram_min_mb: 2048_u64,
    vram_max_mb: 8192_u64, vram_current_mb: 4096_u64, codec: frame.VideoCodec::Hevc,
    width: 1920_u16, height: 1080_u16, fps: 60_u16, error: None, session_token: Some("st-99")
  )
  ack_d = match messages.AuthAck.from_json(ack.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  assert(ack_d.ok)
  test.eq!(ack_d.session_id, "sess-1")
  test.eq!(ack_d.vram_current_mb, 4096_u64)

  vreq = messages.VramReclaimRequest.new(context_id: 7_u64, current_mb: 8192_u64, target_mb: 4096_u64, reclaim_mb: 4096_u64, urgency: 2_u8)
  vreq_d = match messages.VramReclaimRequest.from_json(vreq.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(vreq_d.reclaim_mb, 4096_u64)

  vack = messages.VramReclaimAck.new(context_id: 7_u64, released_mb: 4096_u64, new_current_mb: 4096_u64)
  vack_d = match messages.VramReclaimAck.from_json(vack.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(vack_d.released_mb, 4096_u64)

  fb = messages.BitrateFeedback.new(target_kbps: 8000_u32, dropped_frames: 2_u32, rtt_us: 12_500_u64)
  fb_d = match messages.BitrateFeedback.from_json(fb.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(fb_d.target_kbps, 8000_u32)

  mon = messages.MonitorInfo.new(id: 0_u8, name: "DP-1", width: 1920_u16, height: 1080_u16, x: 0_i32, y: 0_i32, primary: true)
  mon_d = match messages.MonitorInfo.from_json(mon.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(mon_d.name, "DP-1")
  assert(mon_d.primary)

  mlayout = messages.MonitorLayoutMsg.new(monitors: [mon, messages.MonitorInfo.new(id: 1_u8, name: "DP-2", width: 2560_u16, height: 1440_u16, x: 1920_i32, y: 0_i32, primary: false)])
  ml_d = match messages.MonitorLayoutMsg.from_json(mlayout.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(ml_d.monitors.size, 2_u64)
  test.eq!(ml_d.monitors[1].name, "DP-2")

  pp = messages.PingPong.new(client_ts_us: 1000_u64, server_ts_us: 2000_u64)
  pp_d = match messages.PingPong.from_json(pp.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(pp_d.server_ts_us, 2000_u64)

  fts = messages.FileTransferStart.new(transfer_id: 77_u32, rel_path: "docs/report.pdf", total_bytes: 1024_u64, delete: false)
  fts_d = match messages.FileTransferStart.from_json(fts.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(fts_d.rel_path, "docs/report.pdf")

  fte = messages.FileTransferEnd.new(transfer_id: 77_u32)
  fte_d = match messages.FileTransferEnd.from_json(fte.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(fte_d.transfer_id, 77_u32)

  ftc_cancel = messages.FileTransferCancel.new(transfer_id: 99_u32)
  ftc_c_d = match messages.FileTransferCancel.from_json(ftc_cancel.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(ftc_c_d.transfer_id, 99_u32)

  fta = messages.FileTransferAck.new(transfer_id: 77_u32, ok: true, message: "ok", guest_path: Some("/mnt/share/docs/report.pdf"))
  fta_d = match messages.FileTransferAck.from_json(fta.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  assert(fta_d.ok)

  uctrl = messages.UsbRedirControl.new(slot: 2_u8, action: frame.UsbRedirAction::UsbAttach, vendor_id: Some(0x046D_u16), product_id: Some(0xC52B_u16), label: Some("Logitech"))
  uctrl_d = match messages.UsbRedirControl.from_json(uctrl.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(uctrl_d.slot, 2_u8)
  assert(messages.UsbRedirControl.from_json(messages.UsbRedirControl.new(slot: 0_u8, action: frame.UsbRedirAction::UsbDetach, vendor_id: None, product_id: None, label: None).to_json).ok?)
  assert(messages.UsbRedirControl.from_json(messages.UsbRedirControl.new(slot: 1_u8, action: frame.UsbRedirAction::UsbAck, vendor_id: None, product_id: None, label: None).to_json).ok?)
  assert(messages.UsbRedirControl.from_json(messages.UsbRedirControl.new(slot: 3_u8, action: frame.UsbRedirAction::UsbError, vendor_id: None, product_id: None, label: Some("busy")).to_json).ok?)

  # Malformed JSON rejection paths for AuthHello, AuthAck, BitrateFeedback, MonitorLayoutMsg, UsbRedirControl
  assert(messages.AuthHello.from_json("{bad").err?)
  assert(messages.AuthHello.from_json(r#"{"ticket":"t","vm_id":"v"}"#).err?)
  assert(messages.AuthHello.from_json(r#"{"ticket":"t","client_kind":"bogus","vm_id":"v"}"#).err?)
  assert(messages.AuthAck.from_json("{bad").err?)
  assert(messages.AuthAck.from_json(r#"{"ok":true}"#).err?)
  assert(messages.AuthAck.from_json(r#"{"ok":true,"session_id":"s","gpu_index":0,"gpu_name":"g","render_node":"r","vram_quota_mb":1,"codec":"Bogus","width":64,"height":64,"fps":60}"#).err?)
  assert(messages.BitrateFeedback.from_json("{bad").err?)
  assert(messages.BitrateFeedback.from_json(r#"{"target_kbps":8000}"#).err?)
  assert(messages.MonitorLayoutMsg.from_json("{bad").err?)
  assert(messages.MonitorLayoutMsg.from_json(r#"{}"#).err?)
  assert(messages.MonitorLayoutMsg.from_json(r#"{"monitors":[{"id":0}]}"#).err?)
  assert(messages.UsbRedirControl.from_json("{bad").err?)
  assert(messages.UsbRedirControl.from_json(r#"{"slot":0}"#).err?)
  assert(messages.UsbRedirControl.from_json(r#"{"slot":0,"action":"bogus"}"#).err?)
  # Negative & out-of-range unsigned JSON integers MUST be rejected (no silent wrap)
  assert(messages.BitrateFeedback.from_json(r#"{"target_kbps":-1,"dropped_frames":0,"rtt_us":1000}"#).err?)
  assert(messages.PingPong.from_json(r#"{"client_ts_us":-5,"server_ts_us":100}"#).err?)
  assert(messages.FileTransferStart.from_json(r#"{"transfer_id":-1,"rel_path":"a.txt","total_bytes":10,"delete":false}"#).err?)
  assert(messages.UsbRedirControl.from_json(r#"{"slot":-1,"action":"attach"}"#).err?)
  assert(messages.UsbRedirControl.from_json(r#"{"slot":0,"action":"attach","vendor_id":70000}"#).err?)
  assert(messages.input_event_from_json(r#"{"type":"mouse_button","button":300,"pressed":true}"#).err?)
  assert(messages.input_event_from_json(r#"{"type":"resize","width":-1,"height":1080}"#).err?)
  assert(messages.input_event_from_json(r#"{"type":"mouse_wheel","dx":40000,"dy":0}"#).err?)

  # All 8 InputEvent variants JSON round-trip + unknown type rejection
  events = [
    messages.InputEvent::MouseMove(100_i32, 200_i32, true),
    messages.InputEvent::MouseButton(1_u8, true),
    messages.InputEvent::MouseWheel(0_i16, -120_i16),
    messages.InputEvent::Key(30_u32, true),
    messages.InputEvent::Clipboard("hello"),
    messages.InputEvent::Resize(1920_u16, 1080_u16),
    messages.InputEvent::SelectDisplay(1_u8),
    messages.InputEvent::Stylus(100_i32, 200_i32, 0.75, -0.1, 0.2, 1_u32, true)
  ]
  mut ei: Size = 0_u64
  while ei < events.size
    j = messages.input_event_to_json(events[ei.to_i64])
    assert(messages.input_event_from_json(j).ok?)
    ei += 1_u64
  end
  assert(messages.input_event_from_json(r#"{"type":"bogus"}"#).err?)

  tel = messages.GpuTelemetryEntry.new(
    gpu_index: 0_u32, name: "RTX A5000", pci_bus: "0000:21:00.0", render_node: "/dev/dri/renderD128",
    vram_total_mb: 24564_u64, vram_used_mb: 1024_u64, vram_usable_mb: 22000_u64,
    vram_reserved_min_mb: 2048_u64, vram_allocated_current_mb: 4096_u64, vram_burst_free_mb: 17904_u64,
    utilization_pct: 15_u32, temperature_c: 42_u32, active_vms: 1_u32, max_vms: 8_u32
  )
  tel_d = match messages.GpuTelemetryEntry.from_json(tel.to_json) when Ok(v) then v when Err(_) then assert(false); return end
  test.eq!(tel_d.name, "RTX A5000")
  test.eq!(tel_d.vram_usable_mb, 22000_u64)
  puts("  [ok] owned Frame/packets & serde-compatible JSON codecs")
end

def test_main_entry_verified_theorems!
  test.eq!(proto_main.proto_frame_total_bytes(100_u64, 16_384_u64), 116_u64)
  test.eq!(proto_main.proto_video_frame_wire_size(13_u64), 55_u64)
  test.eq!(proto_main.proto_audio_frame_wire_size(4_u64), 36_u64)
  test.eq!(proto_main.proto_cursor_frame_wire_size(2_u16, 2_u16), 44_u64)
  test.eq!(proto_main.proto_clipboard_frame_wire_size(9_u64, 8_u64), 35_u64)
  test.eq!(proto_main.proto_msg_tag_roundtrip_code(0x10_u8), 0x10)
  test.eq!(proto_main.proto_msg_tag_roundtrip_code(0xFF_u8), -1)
  assert(proto_main.proto_codec_tag_bounds?(3_u8, 1_u8))
  assert(!proto_main.proto_codec_tag_bounds?(4_u8, 0_u8))
  assert(proto_main.proto_ticket_scope_isolated?(0_u8, 0_u8))
  assert(!proto_main.proto_ticket_scope_isolated?(0_u8, 1_u8))
  assert(proto_main.proto_clamped_dims_valid?(1921_u16, 1081_u16))
  test.eq!(proto_main.proto_bgra_surface_bytes(1920_u16, 1080_u16), 8_294_400_u64)
  test.eq!(proto_main.proto_nv12_surface_bytes(1920_u16, 1080_u16), 3_110_400_u64)
  assert(proto_main.proto_paced_frame_budget(10_000_u32, 0_u32, 10_000_u64, 60_u16) > 20_000_u64)
  test.eq!(proto_main.proto_clamped_frame_interval_us(60_u16), 16_666_u64)
  test.eq!(proto_main.proto_mouse_norm_x(-5_i32, 1920_u16), 0_i32)
  test.eq!(proto_main.proto_mouse_norm_y(9999_i32, 1080_u16), 65_535_i32)
  test.eq!(proto_main.proto_coalesce_delta_loop(10_u32, 5_i32), 50_i32)
  assert(proto_main.proto_tls_and_rpc_bounds_ok?(100_000_u64, 16_u64))
  test.eq!(proto_main.proto_vram_reclaim_safe(8192_u64, 4096_u64, 2048_u64), 4096_u64)
  assert(proto_main.proto_ticket_active?(1_800_000_000_000_u64, 1_700_000_000_u64))
  assert(!proto_main.proto_ticket_active?(1_600_000_000_u64, 1_700_000_000_u64))
  puts("  [ok] main.dm top-level verified protocol theorems")
end

def main
  puts("=== InfiniGPU Auth, URI, Messages & Main Theorems Test Suite ===")
  test_hmac_tickets_golden_vectors!
  test_uri_host_vm_and_connection_file!
  test_owned_messages_and_json_codecs!
  test_main_entry_verified_theorems!
  puts("PASS: auth_uri_messages_test")
end
