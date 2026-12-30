# Unit & Property Tests for `video_decoder.dm` (15/15), `telemetry_abr.dm` (12/12) & `input_state.dm` (19/19)

module VideoTelemetryInputTest

import std.test as test
import src.video_decoder as vdec
import src.telemetry_abr as tabr
import src.input_state as inp

def test_video_decoder_policy_and_pacer!
  assert(vdec.is_valid_video_dims?(1920_u16, 1080_u16))
  assert(!vdec.is_valid_video_dims?(0_u16, 1080_u16))
  assert(!vdec.is_valid_video_dims?(8000_u16, 1080_u16))
  test.eq!(vdec.raw_bgra_expected_bytes(1920_u16, 1080_u16), 8_294_400_u64)

  # OpenH264 0-frame delay default when HWDEC is off; opt-in HWDEC selects native/ffmpeg HW
  test.eq!(vdec.select_decoder_backend(vdec.CODEC_H264, vdec.HWDEC_MODE_OFF, true, true, true, true), vdec.DEC_BACKEND_OPENH264)
  test.eq!(vdec.select_decoder_backend(vdec.CODEC_H264, vdec.HWDEC_MODE_FORCE, true, true, true, true), vdec.DEC_BACKEND_NATIVE_HW)
  test.eq!(vdec.select_decoder_backend(vdec.CODEC_H264, vdec.HWDEC_MODE_FORCE, false, true, true, true), vdec.DEC_BACKEND_FFMPEG_HW)
  test.eq!(vdec.select_decoder_backend(vdec.CODEC_RAW_BGRA, vdec.HWDEC_MODE_OFF, false, false, false, false), vdec.DEC_BACKEND_RAW_BGRA)
  test.eq!(vdec.select_decoder_backend(vdec.CODEC_HEVC, vdec.HWDEC_MODE_AUTO, false, true, true, true), vdec.DEC_BACKEND_FFMPEG_HW)
  test.eq!(vdec.select_decoder_backend(vdec.CODEC_AV1, vdec.HWDEC_MODE_OFF, false, true, true, true), vdec.DEC_BACKEND_FFMPEG_SW)

  # RFC 3550 jitter EWMA
  j1 = vdec.jitter_ewma_step(0_u64, 16_000_u64)
  test.eq!(j1, 1_000_u64)
  j2 = vdec.jitter_ewma_step(j1, 0_u64)
  assert(j2 < j1)

  # Annex-B start-code scanner (4-byte, 3-byte, leading padding, malformed)
  assert(vdec.has_valid_annex_b_bytes?([0_u8, 0_u8, 0_u8, 1_u8, 0x67_u8].as_bytes))
  assert(vdec.has_valid_annex_b_bytes?([0_u8, 0_u8, 1_u8, 0x65_u8].as_bytes))
  assert(vdec.has_valid_annex_b_bytes?([0xFF_u8, 0_u8, 0_u8, 1_u8, 0x41_u8].as_bytes))
  assert(!vdec.has_valid_annex_b_bytes?([0_u8, 0_u8, 0_u8, 1_u8].as_bytes))
  assert(!vdec.has_valid_annex_b_bytes?([1_u8, 2_u8, 3_u8, 4_u8, 5_u8].as_bytes))

  # NV12 full-range BT.709 color clamping (pure white Y=255, U=128, V=128 -> 255,255,255)
  test.eq!(vdec.clamp_channel_u8(-10_i32), 0_u8)
  test.eq!(vdec.clamp_channel_u8(300_i32), 255_u8)
  test.eq!(vdec.clamp_channel_i32(-5_i32), 0_i32)
  test.eq!(vdec.clamp_channel_i32(400_i32), 255_i32)
  test.eq!(vdec.nv12_full_bt709_r(255_u8, 128_u8), 255_i32)
  test.eq!(vdec.nv12_full_bt709_g(255_u8, 128_u8, 128_u8), 255_i32)
  test.eq!(vdec.nv12_full_bt709_b(255_u8, 128_u8), 255_i32)

  # VideoJitterPacer IDR recovery & stale-frame drop invariants
  mut p = vdec.VideoJitterPacer.create(60_u16, vdec.CODEC_H264)
  test.eq!(p.waiting_for_idr, 1_u8)
  # Invalid dims -> DROP_INVALID
  test.eq!(p.decide_packet!(1_u64, 0_u64, 0_u64, 0_u16, 1080_u16, vdec.CODEC_H264, true, 0_u32), vdec.PACKET_ACTION_DROP_INVALID)
  # Non-IDR before first IDR -> DROP_WAIT_IDR
  test.eq!(p.decide_packet!(1_u64, 16_666_u64, 16_666_u64, 1920_u16, 1080_u16, vdec.CODEC_H264, false, 0_u32), vdec.PACKET_ACTION_DROP_WAIT_IDR)
  # First IDR clears waiting_for_idr even with queue backlog
  test.eq!(p.decide_packet!(2_u64, 33_332_u64, 33_332_u64, 1920_u16, 1080_u16, vdec.CODEC_H264, true, 5_u32), vdec.PACKET_ACTION_DECODE)
  test.eq!(p.waiting_for_idr, 0_u8)
  p.record_decode_success!
  test.eq!(p.frames_decoded, 1_u64)
  # Normal P-frame with queue_depth 0 -> DECODE
  test.eq!(p.decide_packet!(3_u64, 49_998_u64, 51_000_u64, 1920_u16, 1080_u16, vdec.CODEC_H264, false, 0_u32), vdec.PACKET_ACTION_DECODE)
  # Compressed H.264 P-frame under queue backlog (>= 2) MUST NEVER be dropped as stale (preserves reference chain)
  test.eq!(p.decide_packet!(4_u64, 66_664_u64, 70_000_u64, 1920_u16, 1080_u16, vdec.CODEC_H264, false, 2_u32), vdec.PACKET_ACTION_DECODE)
  test.eq!(p.waiting_for_idr, 0_u8)
  # Uncompressed RawBgra non-keyframe under backlog (>= 2) IS safely dropped as stale
  mut p_raw = vdec.VideoJitterPacer.create(60_u16, vdec.CODEC_RAW_BGRA)
  test.eq!(p_raw.decide_packet!(1_u64, 16_666_u64, 16_666_u64, 1920_u16, 1080_u16, vdec.CODEC_RAW_BGRA, false, 0_u32), vdec.PACKET_ACTION_DECODE)
  test.eq!(p_raw.decide_packet!(2_u64, 33_332_u64, 35_000_u64, 1920_u16, 1080_u16, vdec.CODEC_RAW_BGRA, false, 2_u32), vdec.PACKET_ACTION_DROP_STALE)
  test.eq!(p_raw.waiting_for_idr, 0_u8)
  # Dimension change on H.264 P-frame forces IDR recovery
  test.eq!(p.decide_packet!(5_u64, 83_330_u64, 83_400_u64, 1280_u16, 720_u16, vdec.CODEC_H264, false, 0_u32), vdec.PACKET_ACTION_DROP_WAIT_IDR)
  test.eq!(p.waiting_for_idr, 1_u8)
  # Next IDR recovers cleanly
  test.eq!(p.decide_packet!(6_u64, 99_996_u64, 100_000_u64, 1280_u16, 720_u16, vdec.CODEC_H264, true, 0_u32), vdec.PACKET_ACTION_DECODE)
  # 15 consecutive decode errors trigger IDR recovery reset
  mut e = 0
  mut tripped = false
  while e < 15
    tripped = p.record_decode_error!(vdec.OPENH264_ERR_RECOVERY_THRESHOLD)
    e += 1
  end
  assert(tripped)
  test.eq!(p.waiting_for_idr, 1_u8)
  p.force_idr_recovery!
  test.eq!(p.waiting_for_idr, 1_u8)
end

def test_telemetry_abr_and_backoff!
  test.eq!(tabr.ewma_update_u64(0_u64, 8000_u64, 10_000_000_u64, false), 8000_u64)
  test.eq!(tabr.ewma_update_u64(8000_u64, 16000_u64, 10_000_000_u64, true), 9000_u64)

  test.eq!(tabr.next_reconnect_backoff_ms(250_u64), 500_u64)
  test.eq!(tabr.next_reconnect_backoff_ms(2_500_u64), 5_000_u64)
  test.eq!(tabr.next_reconnect_backoff_ms(5_000_u64), 5_000_u64)

  test.eq!(tabr.compute_fps_x10(60_u64, 1000_u64), 600_u64)
  test.eq!(tabr.compute_fps_x10(60_u64, 0_u64), 0_u64)
  test.eq!(tabr.compute_measured_bitrate_kbps(1_250_000_u64, 1000_u64), 10_000_u64)
  test.eq!(tabr.compute_measured_bitrate_kbps(100_u64, 0_u64), 0_u64)

  mut st = tabr.ClientTelemetryState.create(1000_u64)
  st.set_target_bitrate_kbps!(15_000_u32)
  test.eq!(st.target_bitrate_kbps, 15_000_u32)
  st.record_frame!(4096_u64, 500_u32, true, true)
  st.record_ping_sent!
  st.record_rtt!(8_000_u64)
  st.record_rtt!(16_000_u64)
  test.eq!(st.min_rtt_us, 8_000_u64)
  test.eq!(st.max_rtt_us, 16_000_u64)
  test.eq!(st.rtt_us_ewma, 9_000_u64)

  # Before 500 ms -> not due; at +500 ms -> due with exact dropped delta
  s0 = st.poll_bitrate_feedback!(1200_u64, 3_u64)
  test.eq!(s0.due, 0_u8)
  s1 = st.poll_bitrate_feedback!(1600_u64, 3_u64)
  test.eq!(s1.due, 1_u8)
  test.eq!(s1.dropped_delta, 3_u32)
  test.eq!(s1.target_kbps, 15_000_u32)
  test.eq!(s1.rtt_us, 16_000_u64)

  # Backoff progression & reset
  test.eq!(st.record_reconnect_attempt!, 250_u64)
  test.eq!(st.record_reconnect_attempt!, 500_u64)
  test.eq!(st.record_reconnect_attempt!, 1000_u64)
  st.reset_backoff!
  test.eq!(st.backoff_ms, 250_u64)
end

def test_input_normalization_and_coalescing!
  test.eq!(inp.clamp_even_width(1921_u32), 1920_u32)
  test.eq!(inp.clamp_even_width(100_u32), 640_u32)
  test.eq!(inp.clamp_even_height(1081_u32), 1080_u32)
  test.eq!(inp.clamp_even_height(5000_u32), 2160_u32)

  test.eq!(inp.normalize_viewport_coord(0_i32, 1920_u32, 1920_u16), 0_u64)
  test.eq!(inp.normalize_viewport_coord(-50_i32, 1920_u32, 1920_u16), 0_u64)
  test.eq!(inp.normalize_viewport_coord(960_i32, 1920_u32, 1920_u16), 960_u64)
  test.eq!(inp.normalize_viewport_coord(9999_i32, 1920_u32, 1920_u16), 1919_u64)

  test.eq!(inp.clamp_mouse_delta_i32(50_000_i32), 32_767_i32)
  test.eq!(inp.clamp_mouse_delta_i32(-50_000_i32), -32_767_i32)
  test.eq!(inp.clamp_wheel_delta_i16(5_000_i16), 1_200_i16)
  test.eq!(inp.clamp_stylus_pressure_q15(40_000_i32), 32_767_i32)
  test.eq!(inp.clamp_stylus_tilt_q15(-40_000_i32), -32_767_i32)

  # Adaptive 1000 Hz gaming/relative vs 500 Hz micro adjustment
  test.eq!(inp.adaptive_mouse_interval_us(1_i32, 0_i32, false, true, 100_i32, 100_i32), 1_000_u64)
  test.eq!(inp.adaptive_mouse_interval_us(101_i32, 101_i32, true, true, 100_i32, 100_i32), 2_000_u64)
  test.eq!(inp.adaptive_mouse_interval_us(110_i32, 100_i32, true, true, 100_i32, 100_i32), 1_000_u64)
  test.eq!(inp.clamp_monitor_id(2_u8, 4_u8), 2_u8)
  test.eq!(inp.clamp_monitor_id(9_u8, 4_u8), 0_u8)

  # Stateful deferred mouse move coalescer + mode switch flush
  mut st = inp.ClientInputState.create(1920_u16, 1080_u16, 2_u8)
  f0 = st.merge_deferred_move!(10_i32, -5_i32, false)
  test.eq!(f0.has_move, 0_u8)
  f1 = st.merge_deferred_move!(20_i32, 15_i32, false)
  test.eq!(f1.has_move, 0_u8)
  test.eq!(st.pending_x, 30_i32)
  test.eq!(st.pending_y, 10_i32)
  # Mode switch (relative -> absolute) returns previous relative sum immediately!
  f2 = st.merge_deferred_move!(500_i32, 400_i32, true)
  test.eq!(f2.has_move, 1_u8)
  test.eq!(f2.absolute, 0_u8)
  test.eq!(f2.x, 30_i32)
  test.eq!(f2.y, 10_i32)
  assert(st.flush_due?(5_000_u64))
  mv = st.take_pending_move!(5_000_u64)
  test.eq!(mv.has_move, 1_u8)
  test.eq!(mv.absolute, 1_u8)
  test.eq!(mv.x, 500_i32)
  test.eq!(mv.y, 400_i32)
  assert(!st.flush_due?(5_500_u64))

  # Monitors, stream resize, mouse buttons, modifiers, stylus
  test.eq!(st.select_monitor!(1_u8), 1_u8)
  st.set_monitor_count!(1_u8)
  test.eq!(st.selected_monitor, 0_u8)
  st.update_stream_size!(2560_u16, 1440_u16)
  test.eq!(st.stream_w, 2560_u16)
  st.update_mouse_button!(0_u8, true)
  st.update_mouse_button!(2_u8, true)
  test.eq!(st.mouse_buttons, 5_u8)
  st.update_mouse_button!(0_u8, false)
  test.eq!(st.mouse_buttons, 4_u8)
  st.update_modifiers!(inp.MOD_CTRL | inp.MOD_SHIFT, true)
  test.eq!(st.modifiers, 3_u8)
  st.set_stylus!(16_384_i32, -1000_i32, 1000_i32, true)
  test.eq!(st.stylus_in_range, 1_u8)
  test.eq!(st.stylus_pressure_q15, 16_384_i32)
end

def main
  puts("=== InfiniGPU Client Core Video, Telemetry & Input Test Suite ===")
  test_video_decoder_policy_and_pacer!
  test_telemetry_abr_and_backoff!
  test_input_normalization_and_coalescing!
  puts("PASS: video_telemetry_input_test")
end
