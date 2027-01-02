# Regression Tests: NVENC 12.1 RC_PARAMS Layout, 1080p60 Bitrate/VBV Clamp (Anti-64Mbps Overshoot),
# and Multi-Vendor VA-API (AMD VCN / Intel QSV) + Software Encoder Bitrate Parity.

module NvencBitrateClampTest

import std.test as test
import std.core.endian as endian
import infinigpu_proto.frame as frame
import src.nvenc_abi as abi
import src.abr_arbiter as abr
import src.nvenc_cuda_interop as interop
import src.vram_budget as vram

def find_flag_value(args: Array[String], flag: StrView) -> Option[String]
  mut i: Int64 = 0
  while i + 1 < args.size.to_i64
    if args[i] == flag
      return Some(args[i + 1].clone)
    end
    i += 1
  end
  None
end

def test_nvenc_rc_params_layout_and_values!
  mut preset_cfg = abi.alloc_zero_buf(abi.SZ_PRESET_CFG)
  abi.write_preset_config_versions!(mut preset_cfg)
  # Seed non-zero targetQuality in preset_cfg to verify configure_ull_vbr_enc_cfg! clears it
  preset_cfg[8_i64 + 128_i64] = 24_u8
  preset_cfg[8_i64 + 129_i64] = 128_u8
  preset_cfg[8_i64 + 132_i64] = 1_u8

  kbps = abr.abr_initial_bitrate_kbps(1920_u16, 1080_u16)
  avg_bps = abi.nvenc_avg_bitrate_bps(kbps).to_u32
  max_bps = abi.nvenc_max_bitrate_bps(kbps).to_u32
  vbv_bits = abi.nvenc_vbv_bits(kbps, 60_u16).to_u32
  gop = abi.nvenc_gop_length(60_u16)

  mut enc_cfg = abi.alloc_zero_buf(abi.SZ_ENC_CFG)
  abi.configure_ull_vbr_enc_cfg!(
    mut enc_cfg, preset_cfg, 0_u8,
    abi.GUID_H264_HIGH_LO, abi.GUID_H264_HIGH_HI,
    avg_bps, max_bps, vbv_bits, gop
  )

  # Exact NV_ENC_RC_PARAMS offsets inside LP64 NV_ENC_CONFIG
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 40_u64), abi.VER_RC_PARAMS)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 44_u64), abi.NV_ENC_PARAMS_RC_VBR)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 60_u64), 12_000_000_u32) # averageBitRate = 12 Mbps
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 64_u64), 13_200_000_u32) # maxBitRate = 13.2 Mbps (1.1x)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 68_u64), 3_000_000_u32)  # vbvBufferSize = 3 Mbits (0.25 s)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 72_u64), 3_000_000_u32)  # vbvInitialDelay = 3 Mbits
  rc_bf = endian.read_le_u32(enc_cfg.as_bytes, 76_u64)
  assert((rc_bf & abi.RC_BITFLAG_ENABLE_AQ) != 0_u32, "Spatial AQ must stay enabled")
  assert((rc_bf & abi.RC_BITFLAG_ZERO_REORDER_DELAY) != 0_u32, "zeroReorderDelay must stay enabled")
  test.eq!(enc_cfg[128], 0_u8) # targetQuality cleared
  test.eq!(enc_cfg[129], 0_u8) # targetQualityLSB cleared
  test.eq!(enc_cfg[132], 0_u8) # lowDelayKeyFrameScale = 0 (preserve crisp IDRs)

  # Reconfigure at 1080p ABR max (24 Mbps) updates all 4 RC rate/VBV fields atomically
  mut init_p = abi.alloc_zero_buf(abi.SZ_INIT_PARAMS)
  abi.write_init_params!(mut init_p, enc_cfg.as_ptr, abi.GUID_H264_LO, abi.GUID_H264_HI, 1920_u16, 1080_u16, 60_u16)
  max_1080 = abr.abr_max_bitrate_kbps(1920_u16, 1080_u16)
  mut reconfig = abi.alloc_zero_buf(abi.SZ_RECONFIG)
  abi.write_reconfig_params!(
    mut reconfig, mut enc_cfg, mut init_p,
    abi.nvenc_avg_bitrate_bps(max_1080).to_u32,
    abi.nvenc_max_bitrate_bps(max_1080).to_u32,
    abi.nvenc_vbv_bits(max_1080, 60_u16).to_u32,
    false
  )
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 60_u64), 24_000_000_u32)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 64_u64), 26_400_000_u32)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 68_u64), 6_000_000_u32)
  test.eq!(endian.read_le_u32(enc_cfg.as_bytes, 72_u64), 6_000_000_u32)
end

def test_1080p60_anti_64mbps_overshoot_invariants!
  # 1080p60 initial & LAN-ramped ABR ceiling can NEVER approach 64 Mbps!
  init_1080 = abr.abr_initial_bitrate_kbps(1920_u16, 1080_u16)
  max_1080 = abr.abr_max_bitrate_kbps(1920_u16, 1080_u16)
  test.eq!(init_1080, 12_000_u64)
  test.eq!(max_1080, 24_000_u64)

  # Simulate 5 minutes (300 s) of zero-loss 0.1 ms LAN feedback on 1080p60
  mut st = abr.AbrState.create(1920_u16, 1080_u16, 0_u64)
  for sec in 1_u64...301_u64
    _ = st.on_feedback_at!(0_u32, 100_u64, 0_u64, sec * 1_000_u64)
  end
  test.eq!(st.current_kbps, 24_000_u64)

  # Peak NVENC bitrate + 1-second VBV burst for 1080p60 must stay strictly <= 32.4 Mbps (never 64.3 Mbps!)
  peak_bps = abi.nvenc_max_bitrate_bps(st.current_kbps)
  vbv_bits = abi.nvenc_vbv_bits(st.current_kbps, 60_u16)
  test.eq!(peak_bps, 26_400_000_u64)
  test.eq!(vbv_bits, 6_000_000_u64)
  assert(peak_bps + vbv_bits <= 33_000_000_u64, "1080p60 worst-case 1s burst must stay far below 64 Mbps")

  # Even at 4K global cap (50_000 kbps), maxBitRate MUST NOT overshoot 50 Mbps (old 1.5x bug gave 75 Mbps!)
  test.eq!(abr.abr_max_bitrate_kbps(3840_u16, 2160_u16), 50_000_u64)
  test.eq!(abi.nvenc_max_bitrate_kbps(50_000_u64), 50_000_u64)
  test.eq!(abi.nvenc_max_bitrate_bps(50_000_u64), 50_000_000_u64)
  test.eq!(abi.nvenc_vbv_bits(50_000_u64, 60_u16), 12_500_000_u64)

  # Client HUD explicit target_kbps cap is strictly respected
  test.eq!(abr.abr_apply_client_cap_kbps(24_000_u64, 0_u32, 24_000_u64), 24_000_u64)
  test.eq!(abr.abr_apply_client_cap_kbps(24_000_u64, 10_000_u32, 24_000_u64), 10_000_u64)
  test.eq!(abr.abr_apply_client_cap_kbps(8_000_u64, 15_000_u32, 24_000_u64), 8_000_u64)
  test.eq!(abr.abr_apply_client_cap_kbps(12_000_u64, 500_u32, 24_000_u64), 1_000_u64)
end

def test_multivendor_vaapi_and_sw_bitrate_parity!
  # AMD VCN VA-API (0x1002) at 1080p60 12 Mbps & 24 Mbps
  amd_12 = interop.build_ffmpeg_encoder_args(true, vram.PCI_VENDOR_AMD, "/dev/dri/renderD128", 1920_u16, 1080_u16, 60_u16, frame.VideoCodec::H264, 12_000_u64)
  test.eq!(find_flag_value(amd_12, "-c:v") ?? "", "h264_vaapi")
  test.eq!(find_flag_value(amd_12, "-b:v") ?? "", "12000k")
  test.eq!(find_flag_value(amd_12, "-maxrate") ?? "", "13200k")
  test.eq!(find_flag_value(amd_12, "-bufsize") ?? "", "3000k")
  assert(find_flag_value(amd_12, "-low_power").none?, "AMD VA-API must not pass Intel -low_power")

  # Intel QSV / ANV VA-API (0x8086) at 1080p60 24 Mbps + -low_power 1
  intel_24 = interop.build_ffmpeg_encoder_args(true, vram.PCI_VENDOR_INTEL, "/dev/dri/renderD128", 1920_u16, 1080_u16, 60_u16, frame.VideoCodec::Hevc, 24_000_u64)
  test.eq!(find_flag_value(intel_24, "-c:v") ?? "", "hevc_vaapi")
  test.eq!(find_flag_value(intel_24, "-low_power") ?? "", "1")
  test.eq!(find_flag_value(intel_24, "-b:v") ?? "", "24000k")
  test.eq!(find_flag_value(intel_24, "-maxrate") ?? "", "26400k")
  test.eq!(find_flag_value(intel_24, "-bufsize") ?? "", "6000k")

  # Over-cap input (e.g. 80_000 kbps) clamps cleanly to 50_000k / 50_000k / 12_500k on VA-API & SW
  sw_over = interop.build_ffmpeg_encoder_args(false, 0_u32, "", 3840_u16, 2160_u16, 60_u16, frame.VideoCodec::H264, 80_000_u64)
  test.eq!(find_flag_value(sw_over, "-c:v") ?? "", "libx264")
  test.eq!(find_flag_value(sw_over, "-b:v") ?? "", "50000k")
  test.eq!(find_flag_value(sw_over, "-maxrate") ?? "", "50000k")
  test.eq!(find_flag_value(sw_over, "-bufsize") ?? "", "12500k")
end

def main
  test_nvenc_rc_params_layout_and_values!
  test_1080p60_anti_64mbps_overshoot_invariants!
  test_multivendor_vaapi_and_sw_bitrate_parity!
  puts("PASS: nvenc_bitrate_clamp_test")
end
