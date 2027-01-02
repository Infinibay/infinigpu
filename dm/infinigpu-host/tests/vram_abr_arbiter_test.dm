# Unit & Property Tests for `vram_budget.dm` (17/17 pub defs) & `abr_arbiter.dm` (27/27 pub defs)

module VramAbrArbiterTest

import std.test as test
import src.vram_budget as vram
import src.abr_arbiter as abr

def test_vram_auth_rank_and_vendors!
  # INFINIGPU_SECRET ALWAYS overrides --dev-no-auth
  test.eq!(vram.resolve_dev_no_auth(true, true), false)
  test.eq!(vram.resolve_dev_no_auth(true, false), false)
  test.eq!(vram.resolve_dev_no_auth(false, true), true)
  test.eq!(vram.resolve_dev_no_auth(false, false), false)

  # Vulkan device type ranking: Discrete(0) < Integrated(1) < Virtual(2) < Other(3) < Cpu(4)
  test.eq!(vram.device_type_rank(vram.VK_DEV_TYPE_DISCRETE), 0_u8)
  test.eq!(vram.device_type_rank(vram.VK_DEV_TYPE_INTEGRATED), 1_u8)
  test.eq!(vram.device_type_rank(vram.VK_DEV_TYPE_VIRTUAL), 2_u8)
  test.eq!(vram.device_type_rank(vram.VK_DEV_TYPE_OTHER), 3_u8)
  test.eq!(vram.device_type_rank(vram.VK_DEV_TYPE_CPU), 4_u8)

  # Multi-vendor encoder capability predicates (NVIDIA, AMD, Intel)
  assert(vram.vendor_supports_nvenc?(vram.PCI_VENDOR_NVIDIA))
  assert(!(vram.vendor_supports_nvenc?(vram.PCI_VENDOR_AMD)))
  assert(!(vram.vendor_supports_nvenc?(vram.PCI_VENDOR_INTEL)))
  assert(vram.vendor_supports_vaapi?(vram.PCI_VENDOR_AMD))
  assert(vram.vendor_supports_vaapi?(vram.PCI_VENDOR_INTEL))
  assert(!(vram.vendor_supports_vaapi?(vram.PCI_VENDOR_NVIDIA)))
end

def test_vram_reserve_and_policy!
  # Large 24 GiB GPU uses full 512 MiB host reserve
  test.eq!(vram.effective_host_vram_reserve_mb(24_576_u64, 512_u64), 512_u64)
  test.eq!(vram.usable_vram_mb(24_576_u64, 512_u64), 24_064_u64)

  # Small <= 4096 MiB GPU caps reserve to total / 4
  test.eq!(vram.effective_host_vram_reserve_mb(2_048_u64, 1_024_u64), 512_u64)
  test.eq!(vram.usable_vram_mb(2_048_u64, 1_024_u64), 1_536_u64)

  # Effective session min: explicit vs default 2048 MiB (clamped to max(usable, 64) on small GPU)
  test.eq!(vram.effective_session_min_vram_mb(true, 1_024_u64, 24_064_u64), 1_024_u64)
  test.eq!(vram.effective_session_min_vram_mb(false, 0_u64, 24_064_u64), 2_048_u64)
  test.eq!(vram.effective_session_min_vram_mb(false, 0_u64, 600_u64), 600_u64)

  # Policy max normalization: clamps raw_max into [min_mb, usable_mb]
  test.eq!(vram.normalize_vram_policy_max(512_u64, 0_u64, 24_064_u64), 512_u64)
  test.eq!(vram.normalize_vram_policy_max(1_024_u64, 256_u64, 24_064_u64), 1_024_u64)
  test.eq!(vram.normalize_vram_policy_max(1_024_u64, 99_999_u64, 24_064_u64), 24_064_u64)
  test.eq!(vram.normalize_vram_policy_max(1_024_u64, 4_096_u64, 24_064_u64), 4_096_u64)
end

def test_vram_ledger_conservation!
  mut l = vram.GpuVramLedger.create(24_576_u64, 512_u64, 2_u32)
  test.eq!(l.usable_mb, 24_064_u64)
  test.eq!(l.min_headroom_mb, 24_064_u64)
  test.eq!(l.burst_free_mb, 24_064_u64)
  assert(l.can_admit?(1_024_u64, 1_024_u64))

  # Admit 2 sessions
  assert(l.admit_session!(1_024_u64, 1_024_u64))
  test.eq!(l.active_vms, 1_u32)
  test.eq!(l.reserved_min_mb, 1_024_u64)
  test.eq!(l.allocated_current_mb, 1_024_u64)
  test.eq!(l.min_headroom_mb, 23_040_u64)
  test.eq!(l.burst_free_mb, 23_040_u64)

  # Burst grant & reclaim
  test.eq!(l.grant_burst!(2_048_u64), 2_048_u64)
  test.eq!(l.allocated_current_mb, 3_072_u64)
  test.eq!(l.burst_free_mb, 20_992_u64)
  test.eq!(l.grant_burst!(0_u64), 0_u64)

  reclaimed = l.reclaim_burst!(1_000_u64)
  test.eq!(reclaimed, 1_000_u64)
  test.eq!(l.allocated_current_mb, 2_072_u64)

  # Reclaim beyond burst caps at reserved_min_mb
  reclaimed2 = l.reclaim_burst!(5_000_u64)
  test.eq!(reclaimed2, 1_048_u64)
  test.eq!(l.allocated_current_mb, 1_024_u64)

  # Second session fills max_vms == 2; third rejected
  assert(l.admit_session!(512_u64, 512_u64))
  assert(!(l.can_admit?(512_u64, 512_u64)))
  assert(!(l.admit_session!(512_u64, 512_u64)))

  # Release both sessions -> exact starting conservation
  l.release_session!(512_u64, 512_u64)
  l.release_session!(1_024_u64, 1_024_u64)
  test.eq!(l.active_vms, 0_u32)
  test.eq!(l.reserved_min_mb, 0_u64)
  test.eq!(l.allocated_current_mb, 0_u64)
  test.eq!(l.burst_free_mb, 24_064_u64)

  # Least-loaded GPU candidate ordering (more burst free > fewer VMs > lower device_type_rank)
  assert(vram.gpu_candidate_better?(20_000_u64, 0_u32, 0_u8, 10_000_u64, 1_u32, 0_u8))
  assert(vram.gpu_candidate_better?(20_000_u64, 1_u32, 0_u8, 20_000_u64, 2_u32, 0_u8))
  assert(vram.gpu_candidate_better?(20_000_u64, 1_u32, 0_u8, 20_000_u64, 1_u32, 1_u8))
  assert(!(vram.gpu_candidate_better?(10_000_u64, 0_u32, 0_u8, 20_000_u64, 0_u32, 0_u8)))
end

def test_abr_aimd_and_state!
  test.eq!(abr.abr_clamp_kbps(500_u64, 25_000_u64), 1_000_u64)
  test.eq!(abr.abr_clamp_kbps(60_000_u64, 25_000_u64), 25_000_u64)
  test.eq!(abr.abr_clamp_kbps(12_000_u64, 25_000_u64), 12_000_u64)

  test.eq!(abr.ABR_BASE_1080P_KBPS, 12_000_u32)
  init_1080 = abr.abr_initial_bitrate_kbps(1920_u16, 1080_u16)
  max_1080 = abr.abr_max_bitrate_kbps(1920_u16, 1080_u16)
  test.eq!(init_1080, 12_000_u64)
  test.eq!(max_1080, 24_000_u64)
  test.eq!(abr.abr_initial_bitrate_kbps(0_u16, 0_u16), 12_000_u64)
  test.eq!(abr.abr_initial_bitrate_kbps(1280_u16, 720_u16), 5_333_u64)
  assert(init_1080 >= 1_000_u64 && init_1080 <= max_1080)
  assert(max_1080 >= 10_000_u64 && max_1080 <= 50_000_u64)

  # 8% hysteresis threshold
  assert(!(abr.abr_should_reconfigure?(10_000_u32, 10_500_u32)))
  assert(abr.abr_should_reconfigure?(10_000_u32, 11_000_u32))
  assert(abr.abr_should_reconfigure?(10_000_u32, 9_000_u32))

  # Congestion & frame drop predicates
  assert(!(abr.abr_is_congested?(0_u32, 10_000_u64, 0_u64)))
  assert(abr.abr_is_congested?(1_u32, 10_000_u64, 0_u64))
  assert(abr.abr_is_congested?(0_u32, 120_000_u64, 0_u64))
  assert(abr.abr_is_congested?(0_u32, 10_000_u64, 600_000_u64))

  assert(abr.should_drop_video_frame?(1_000_000_u64))
  assert(!(abr.should_drop_video_frame?(10_000_u64)))

  # Direct AIMD step: congestion backs off, clean link ramps up
  backed = abr.abr_step_kbps(10_000_u64, 25_000_u64, 2_u32, 10_000_u64, 0_u64, 1_000_u64)
  assert(backed < 10_000_u64)
  ramped = abr.abr_step_kbps(10_000_u64, 25_000_u64, 0_u32, 5_000_u64, 0_u64, 2_000_u64)
  assert(ramped > 10_000_u64)

  # AbrState stateful controller
  mut st = abr.AbrState.create(1920_u16, 1080_u16, 1000_u64)
  before_k = st.current_kbps
  after_drop = st.on_feedback_at!(3_u32, 12_000_u64, 0_u64, 2000_u64)
  assert(after_drop < before_k)
  after_clean = st.on_feedback_at!(0_u32, 5_000_u64, 0_u64, 5000_u64)
  assert(after_clean >= after_drop)
  st.on_resize!(3840_u16, 2160_u16)
  test.eq!(st.width, 3840_u16)
  test.eq!(st.height, 2160_u16)

  st2 = abr.AbrState.with_initial(15_000_u64, 500_u64)
  test.eq!(st2.current_kbps, 15_000_u64)
  test.eq!(st2.max_kbps, 50_000_u64)
end

def test_arbiter_and_coalescer!
  assert(abr.vk_format_is_rgba?(37_i32))
  assert(abr.vk_format_is_rgba?(43_i32))
  assert(!(abr.vk_format_is_rgba?(44_i32)))
  match abr.pixel_format_from_vk(37_i32)
  when abr.FramePixelFormat::Rgba then assert(true)
  when abr.FramePixelFormat::Bgra then assert(false)
  end
  match abr.pixel_format_from_vk(44_i32)
  when abr.FramePixelFormat::Bgra then assert(true)
  when abr.FramePixelFormat::Rgba then assert(false)
  end

  # HPRS 10s override lease state machine
  mut fa = abr.FrameArbiterState.empty
  assert(!(fa.hprs_override_active?(100_u64)))
  assert(!(fa.should_skip_desktop_capture?(100_u64)))
  r1 = fa.push_desktop!(1920_u16, 1080_u16, 100_u64)
  assert(r1.published_to_viewers)
  assert(!(r1.request_idr))

  # HPRS takes over -> requests IDR, suppresses desktop
  r2 = fa.push_hprs!(1_u64, 42_u64, 200_u64)
  assert(r2.published_to_viewers)
  assert(r2.request_idr)
  assert(fa.hprs_override_active?(500_u64))
  assert(fa.should_skip_desktop_capture?(500_u64))
  r3 = fa.push_desktop!(1920_u16, 1080_u16, 500_u64)
  assert(!(r3.published_to_viewers))

  # Release mismatched surface -> ignored; matching surface -> releases & forces IDR
  r_miss = fa.release_hprs!(true, 9_u64, 9_u64)
  assert(!(r_miss.released_hprs))
  r_rel = fa.release_hprs!(true, 1_u64, 42_u64)
  assert(r_rel.released_hprs)
  assert(r_rel.request_idr)
  assert(r_rel.published_to_viewers)

  # Re-acquire HPRS and test lease expiry after 10_000 ms
  _ = fa.push_hprs!(2_u64, 99_u64, 1_000_u64)
  r_no_exp = fa.check_expiry!(5_000_u64)
  assert(!(r_no_exp.released_hprs))
  r_exp = fa.check_expiry!(12_000_u64)
  assert(r_exp.released_hprs)
  assert(r_exp.request_idr)

  # Persistent desktop HPRS (0xFFFF_0001 + HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP = 32):
  # holds indefinitely across > 30 s idle desktop ticks, demoting ONLY on explicit release!
  assert(abr.hprs_is_persistent_desktop?(abr.HPRS_PERSISTENT_DESKTOP_SURFACE_ID, abr.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP))
  assert(!abr.hprs_is_persistent_desktop?(42_u64, abr.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP))
  assert(!abr.hprs_is_persistent_desktop?(abr.HPRS_PERSISTENT_DESKTOP_SURFACE_ID, 0_u16))
  assert(abr.hprs_lease_valid?(true, true, 999_999_u64, 1_000_u64))
  assert(!abr.hprs_lease_valid?(false, true, 0_u64, UInt64::MAX))
  assert(abr.hprs_lease_expiry_ms(1_000_u64, true) == UInt64::MAX)
  assert(abr.hprs_lease_expiry_ms(1_000_u64, false) == 11_000_u64)

  r_p = fa.push_hprs_persistent!(3_u64, abr.HPRS_PERSISTENT_DESKTOP_SURFACE_ID, 1_000_u64, true)
  assert(r_p.published_to_viewers && r_p.request_idr)
  assert(fa.hprs_override_active?(1_000_u64 + 35_000_u64))
  assert(fa.should_skip_desktop_capture?(1_000_u64 + 35_000_u64))
  r_p_idle_exp = fa.check_expiry!(1_000_u64 + 60_000_u64)
  assert(!r_p_idle_exp.released_hprs)
  r_p_desk = fa.push_desktop!(1920_u16, 1080_u16, 1_000_u64 + 60_000_u64)
  assert(!r_p_desk.published_to_viewers && !r_p_desk.released_hprs)
  r_p_rel = fa.release_hprs!(true, 3_u64, abr.HPRS_PERSISTENT_DESKTOP_SURFACE_ID)
  assert(r_p_rel.released_hprs && r_p_rel.request_idr && r_p_rel.published_to_viewers)
  assert(!fa.hprs_override_active?(1_000_u64 + 60_001_u64))

  # Display & negotiated resolution clamping (even alignment)
  test.eq!(abr.clamp_display_selection(2_u8, 4_u8), 2_u8)
  test.eq!(abr.clamp_display_selection(9_u8, 4_u8), 0_u8)
  test.eq!(abr.clamp_negotiated_width(1921_u16), 1920_u16)
  test.eq!(abr.clamp_negotiated_width(10_u16), 64_u16)
  test.eq!(abr.clamp_negotiated_height(1081_u16), 1080_u16)
  test.eq!(abr.clamp_negotiated_height(9999_u16), 2160_u16)

  # Mouse-move coalescer (absolute latest-wins + relative delta sum + clear!)
  mut mc = abr.InputMouseCoalescer.empty
  assert(!(mc.has_pending))
  _ = mc.push_absolute!(100_i32, 200_i32)
  _ = mc.push_absolute!(350_i32, 420_i32)
  assert(mc.has_pending)
  assert(mc.is_absolute)
  test.eq!(mc.abs_x, 350_i32)
  test.eq!(mc.abs_y, 420_i32)
  mc.clear!
  assert(!(mc.has_pending))
  _ = mc.push_relative!(10_i32, -5_i32)
  _ = mc.push_relative!(25_i32, 15_i32)
  assert(mc.has_pending)
  assert(!(mc.is_absolute))
  test.eq!(mc.rel_dx, 35_i32)
  test.eq!(mc.rel_dy, 10_i32)
end

def main
  puts("=== InfiniGPU Host VRAM Budget & ABR/Arbiter Test Suite ===")
  test_vram_auth_rank_and_vendors!
  test_vram_reserve_and_policy!
  test_vram_ledger_conservation!
  test_abr_aimd_and_state!
  test_arbiter_and_coalescer!
  puts("PASS: vram_abr_arbiter_test")
end
