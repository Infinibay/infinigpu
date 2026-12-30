# InfiniGPU Wire Protocol — Package Entry & End-to-End Formally Verified Protocol Theorems
# Owns:    Root module wiring for all 7 protocol submodules + cross-module verified protocol invariants
# Flow:    frame + packets + validation + rpc + auth_uri + messages + debug_trace -> locked specs.lock theorems
# Failure: All top-level theorems are `verified total` (infallible, zero overflow, zero panic)
# Debug:   Run `dm verify --check-lock specs.lock src/main.dm` and `DM_ALLOC_DEBUG=1 dm test`
#
# Imports all `infinigpu-proto` modules (ensuring `dm check`, `dm audit`, and
# `dm build --verified -O3` cover the entire crate) and proves the top-level
# protocol safety invariants locked by `specs.lock`.

module InfiniGpuProtoMain

import frame as frame
import packets as packets
import validation as validation
import rpc as rpc
import auth_uri as auth_uri
import messages as messages
import debug_trace as debug_trace

# ============================================================================
# End-to-End Verified Wire Protocol Theorems (Locked in specs.lock)
# ============================================================================

# 1. Wire header framing & payload length bounds (zero-overflow, <= 64 MiB + 16B)
pub verified total def proto_frame_total_bytes(payload_len: UInt64, requested_cap: UInt64) -> res: UInt64
  requires payload_len <= requested_cap
  requires requested_cap <= 67_108_864_u64
  ensures  res == payload_len + 16_u64
  ensures  res >= 16_u64 && res <= 67_108_880_u64

  cap = frame.effective_max_payload(requested_cap)
  bounded = if payload_len <= cap then payload_len else cap end
  frame.frame_wire_len(bounded)
end

# 2. Zero-overflow combined VideoFramePacket wire sizing (16B Frame + 26B Meta + bitstream)
pub verified total def proto_video_frame_wire_size(bitstream_len: UInt64) -> res: UInt64
  requires bitstream_len <= 67_108_838_u64
  ensures  res == 42_u64 + bitstream_len
  ensures  res >= 42_u64 && res <= 67_108_880_u64

  payload = packets.video_payload_len(bitstream_len)
  frame.frame_wire_len(payload)
end

# 3. Zero-overflow AudioPacket & CursorShapePacket wire sizing
pub verified total def proto_audio_frame_wire_size(audio_len: UInt64) -> res: UInt64
  requires audio_len <= 67_108_848_u64
  ensures  res == 32_u64 + audio_len
  ensures  res >= 32_u64 && res <= 67_108_880_u64

  payload = packets.audio_payload_len(audio_len)
  frame.frame_wire_len(payload)
end

pub verified total def proto_cursor_frame_wire_size(width: UInt16, height: UInt16) -> res: UInt64
  requires width <= 256_u16 && height <= 256_u16
  ensures  res == 28_u64 + width.to_u64 * height.to_u64 * 4_u64
  ensures  res >= 28_u64 && res <= 262_172_u64

  payload = packets.cursor_wire_len(width, height)
  frame.frame_wire_len(payload)
end

# 4. Zero-overflow Clipboard, FileTransferChunk & UsbRedirData wire sizing
pub verified total def proto_clipboard_frame_wire_size(mime_len: UInt64, data_len: UInt64) -> res: UInt64
  requires mime_len <= 65_535_u64 && data_len <= 16_777_216_u64
  ensures  res == 18_u64 + mime_len + data_len
  ensures  res >= 18_u64 && res <= 16_842_769_u64

  payload = packets.clipboard_wire_len(mime_len, data_len)
  frame.frame_wire_len(payload)
end

# 5. Message tag round-trip bijection invariant across all 28 wire opcodes
pub verified total def proto_msg_tag_roundtrip_code(tag: UInt8) -> res: Int64
  ensures res == -1 || res == tag.to_i64
  ensures (tag == 0x00_u8 || tag > 0x61_u8) ==> res == -1

  frame.msg_tag_roundtrip_code(tag)
end

pub verified total def proto_codec_tag_bounds?(v_codec: UInt8, a_codec: UInt8) -> res: Bool
  ensures res == (v_codec <= 3_u8 && a_codec <= 1_u8)

  frame.valid_video_codec_byte?(v_codec) && frame.valid_audio_codec_byte?(a_codec)
end

# 6. Ticket scope security isolation theorem (Viewer <-> Guest strict separation)
pub verified total def proto_ticket_scope_isolated?(scope_code: UInt8, client_code: UInt8) -> res: Bool
  requires scope_code <= 3_u8 && client_code <= 2_u8
  ensures  (scope_code == 0_u8 && client_code != 0_u8 ==> !res)
  ensures  (scope_code != 0_u8 && client_code == 0_u8 ==> !res)

  frame.scope_allows_client_code?(scope_code, client_code)
end

# 7. Display resolution clamping + even NVENC alignment + zero-overflow surface budget
pub verified total def proto_clamped_dims_valid?(raw_w: UInt16, raw_h: UInt16) -> res: Bool
  ensures res

  w = validation.clamp_display_width(raw_w)
  h = validation.clamp_display_height(raw_h)
  validation.valid_resolution?(w, h) && (w % 2_u16) == 0_u16 && (h % 2_u16) == 0_u16
end

pub verified total def proto_bgra_surface_bytes(w: UInt16, h: UInt16) -> res: UInt64
  requires w >= 64_u16 && w <= 7680_u16
  requires h >= 64_u16 && h <= 4320_u16
  ensures  res == w.to_u64 * h.to_u64 * 4_u64
  ensures  res >= 16_384_u64 && res <= 132_710_400_u64
  ensures  (res % 4_u64) == 0_u64

  w.to_u64 * h.to_u64 * 4_u64
end

pub verified total def proto_nv12_surface_bytes(w: UInt16, h: UInt16) -> res: UInt64
  requires w >= 64_u16 && w <= 7680_u16 && (w % 2_u16) == 0_u16
  requires h >= 64_u16 && h <= 4320_u16 && (h % 2_u16) == 0_u16
  ensures  res >= 6_144_u64 && res <= 49_766_400_u64

  pixels = w.to_u64 * h.to_u64
  pixels + (pixels / 2_u64)
end

# 8. Bitrate, FPS & frame pacing arithmetic safety (zero divide-by-zero / overflow)
pub verified total def proto_paced_frame_budget(raw_kbps: UInt32, dropped: UInt32, rtt_us: UInt64, raw_fps: UInt16) -> res: UInt64
  ensures res >= 260_u64 && res <= 31_250_000_u64

  kbps0 = validation.clamp_bitrate_kbps(raw_kbps)
  kbps1 = validation.adapt_bitrate_kbps(kbps0, dropped, rtt_us)
  fps = validation.clamp_fps(raw_fps)
  validation.frame_byte_budget(kbps1, fps)
end

pub verified total def proto_clamped_frame_interval_us(raw_fps: UInt16) -> res: UInt64
  ensures res >= 4_166_u64 && res <= 1_000_000_u64

  fps = validation.clamp_fps(raw_fps)
  validation.frame_interval_us(fps)
end

# 9. Mouse & display coordinate clamping + HID normalization bounds
pub verified total def proto_mouse_norm_x(raw_x: Int32, raw_w: UInt16) -> res: Int32
  ensures res >= 0_i32 && res <= 65_535_i32
  ensures (raw_x <= 0_i32 ==> res == 0_i32)

  w = validation.clamp_display_width(raw_w)
  validation.normalize_coord_i32(raw_x, w)
end

pub verified total def proto_mouse_norm_y(raw_y: Int32, raw_h: UInt16) -> res: Int32
  ensures res >= 0_i32 && res <= 65_535_i32
  ensures (raw_y <= 0_i32 ==> res == 0_i32)

  h = validation.clamp_display_height(raw_h)
  validation.normalize_coord_i32(raw_y, h)
end

# 10. Input coalescing batch & delta accumulation bounds (loop + invariant + decreases)
pub verified total def proto_coalesce_delta_loop(n_steps: UInt32, step_dx: Int32) -> res: Int32
  requires n_steps <= 64_u32
  requires step_dx >= -512_i32 && step_dx <= 512_i32
  ensures  res >= -32_767_i32 && res <= 32_767_i32

  mut acc: Int32 = 0_i32
  mut i: UInt32 = 0_u32
  while i < n_steps
    invariant i <= n_steps
    invariant acc >= -32_767_i32 && acc <= 32_767_i32
    decreases n_steps - i

    acc = validation.clamp_coalesced_delta(acc + step_dx)
    i += 1_u32
  end
  acc
end

# 11. Incremental read, TLS record chunking, RPC & VRAM reclaim bounds
pub verified total def proto_tls_and_rpc_bounds_ok?(payload_len: UInt64, param_count: UInt64) -> res: Bool
  requires payload_len <= 67_108_864_u64
  requires param_count <= 256_u64
  ensures  res

  recs = frame.tls_record_count(payload_len)
  step = frame.incremental_read_chunk(payload_len)
  pmin = rpc.cuda_params_min_bytes(param_count)
  recs <= 4096_u64 && step <= 65_536_u64 && pmin <= 1024_u64
end

pub verified total def proto_vram_reclaim_safe(current_mb: UInt64, target_mb: UInt64, min_mb: UInt64) -> res: UInt64
  requires min_mb <= current_mb && current_mb <= 1_048_576_u64
  requires target_mb <= 1_048_576_u64
  ensures  res >= min_mb && res <= current_mb

  reclaim = validation.vram_reclaim_amount(current_mb, target_mb, min_mb)
  current_mb - reclaim
end

# 12. Ticket expiry normalization & URI/port bounds
pub verified total def proto_ticket_active?(raw_exp: UInt64, now_s: UInt64) -> res: Bool
  ensures res == (auth_uri.normalize_exp_secs(raw_exp) >= now_s)

  exp_s = auth_uri.normalize_exp_secs(raw_exp)
  !auth_uri.ticket_expired?(exp_s, now_s)
end

# 13. Verified `forall` + `invariant` + `decreases` composition theorems:
pub verified total def proto_monitor_batch_valid?(
  widths: FixedArray[UInt16, 8],
  heights: FixedArray[UInt16, 8],
  count: Int64
) -> res: Bool
  requires count >= 0 && count <= 8
  ensures  res ==> (forall k in 0...count: validation.valid_resolution?(widths[k], heights[k]))

  mut i: Int64 = 0
  while i < count
    invariant i >= 0 && i <= count
    invariant forall k in 0...i: validation.valid_resolution?(widths[k], heights[k])
    decreases count - i

    if !validation.valid_resolution?(widths[i], heights[i])
      return false
    end
    i += 1
  end
  true
end

pub verified total def proto_cuda_param_frame_safe(
  lens: FixedArray[UInt64, 16],
  count: Int64
) -> res: UInt64
  requires count >= 0 && count <= 16
  requires forall k in 0...count: lens[k] <= 65_536_u64
  ensures  res >= 16_u64 && res <= 1_048_656_u64

  mut payload_bytes: UInt64 = 0_u64
  mut i: Int64 = 0
  while i < count
    invariant i >= 0 && i <= count
    invariant payload_bytes <= 1_048_640_u64
    decreases count - i

    if payload_bytes <= 1_048_640_u64 - 65_540_u64
      payload_bytes += 4_u64 + lens[i]
    end
    i += 1
  end
  frame.frame_wire_len(payload_bytes)
end

pub verified total def proto_bitrate_trajectory_safe(
  raw_kbps: UInt32,
  dropped: UInt32,
  rtt_us: UInt64,
  steps: UInt32
) -> res: UInt32
  requires steps <= 64_u32
  ensures  res >= 500_u32 && res <= 250_000_u32

  mut cur: UInt32 = validation.clamp_bitrate_kbps(raw_kbps)
  mut i: UInt32 = 0_u32
  while i < steps
    invariant i <= steps
    invariant cur >= 500_u32 && cur <= 250_000_u32
    decreases steps - i

    cur = validation.adapt_bitrate_kbps(cur, dropped, rtt_us)
    i += 1_u32
  end
  cur
end

pub verified total def proto_fixed32_mac_and_ascii_verified?(
  mac_a: FixedArray[UInt8, 32],
  mac_b: FixedArray[UInt8, 32],
  blk: FixedArray[UInt8, 16]
) -> res: Bool
  ensures res ==> ((forall k in 0...32: mac_a[k] == mac_b[k]) && (forall k in 0...16: blk[k] > 0x20_u8 && blk[k] != 0x7F_u8))

  mut i: Int64 = 0
  while i < 32
    invariant i >= 0 && i <= 32
    invariant forall k in 0...i: mac_a[k] == mac_b[k]
    decreases 32 - i

    if mac_a[i] != mac_b[i]
      return false
    end
    i += 1
  end
  mut j: Int64 = 0
  while j < 16
    invariant j >= 0 && j <= 16
    invariant forall k in 0...j: blk[k] > 0x20_u8 && blk[k] != 0x7F_u8
    decreases 16 - j

    if blk[j] <= 0x20_u8 || blk[j] == 0x7F_u8
      return false
    end
    j += 1
  end
  true
end

# ============================================================================
# Executable Self-Check Entry Point (`dm build --verified -O3`)
# ============================================================================

#[cfg(not(test))]
def main
  # Smoke-verify wire framing, binary packet codecs, HMAC tickets, and CUDA RPC at runtime
  hdr = match packets.encode_video_framed_header(
    1_u32, 42_u64, 123_456_789_u64, 2300_u32,
    1920_u16, 1080_u16, frame.VideoCodec::H264, true, 6_u64
  )
  when Ok(h) then h
  when Err(_) then assert(false); return
  end
  assert(hdr[0] == frame.FRAME_MAGIC_0)
  assert(hdr[1] == frame.FRAME_MAGIC_1)
  assert(hdr[2] == frame.FRAME_MAGIC_2)
  assert(hdr[3] == frame.FRAME_MAGIC_3)
  assert(hdr[4] == frame.PROTOCOL_VERSION)
  assert(hdr[5] == frame.MSG_VIDEO_FRAME)

  tkt = auth_uri.sign_ticket_with_scope("smoke-secret", "vm-01", 4_102_444_800_u64, frame.TicketScope::ScopeViewer)
  claims = auth_uri.verify_ticket_claims_at("smoke-secret", tkt, 1_700_000_000_u64)
  assert(claims.some?)

  req_bytes = match rpc.encode_cuda_req(rpc.CudaRpcReq::DriverGetVersion)
  when Ok(b) then b
  when Err(_) then assert(false); return
  end
  assert(req_bytes.size == 3_u64)

  fb = messages.BitrateFeedback.new(target_kbps: 12_000_u32, dropped_frames: 0_u32, rtt_us: 8_500_u64)
  fb_json = fb.to_json
  assert(messages.BitrateFeedback.from_json(fb_json).ok?)

  puts("infinigpu-proto (Demantoid v0.3.0) — verified wire protocol OK")
end
