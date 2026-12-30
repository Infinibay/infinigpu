# InfiniGPU Host — Thumbnail Privacy Window Cards, Base64 PNG Icons & 3-Pass Blur Tests

module ThumbnailPrivacyTest

import std.core.checksum as checksum
import std.core.endian as endian
import std.crypto.encoding as enc
import std.io.compress as compress
import std.io.fs as fs
import std.test as test

import src.png_icon_decode as pngdec
import src.thumbnail_privacy as priv
import src.thumbnail_png as thumb
import src.control_http as chttp
import src.host_state as hstate
import src.gpu_discovery as gpudisc
import src.hw_ffi as hw
import src.vram_budget as vram

def push_be32!(mut out: Array[UInt8], v: UInt32)
  out.push!(((v >> 24_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 16_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 8_u32) & 0xFF_u32).to_u8)
  out.push!((v & 0xFF_u32).to_u8)
end

def push_chunk!(mut out: Array[UInt8], t0: UInt8, t1: UInt8, t2: UInt8, t3: UInt8, data: Bytes)
  push_be32!(mut out, data.size.to_u32)
  mut crc_b = Array[UInt8].with_capacity(4_u64 + data.size)
  crc_b.push!(t0); crc_b.push!(t1); crc_b.push!(t2); crc_b.push!(t3)
  for i in 0...data.size.to_i64
    crc_b.push!(data.byte_at(i.to_u64))
  end
  crc = checksum.crc32_ieee(crc_b.as_bytes)
  for j in 0...crc_b.size.to_i64
    out.push!(crc_b[j])
  end
  push_be32!(mut out, crc)
end

def build_test_png(
  w: UInt32,
  h: UInt32,
  color_type: UInt8,
  raw_scanlines: Array[UInt8],
  plte: Array[UInt8],
  trns: Array[UInt8]
) -> Array[UInt8]
  z = compress.zlib_compress(raw_scanlines)
  mut png = Array[UInt8].with_capacity(z.size + 128_u64)
  png.push!(137_u8); png.push!(80_u8); png.push!(78_u8); png.push!(71_u8)
  png.push!(13_u8); png.push!(10_u8); png.push!(26_u8); png.push!(10_u8)
  mut ihdr = Array[UInt8].with_capacity(13_u64)
  push_be32!(mut ihdr, w); push_be32!(mut ihdr, h)
  ihdr.push!(8_u8); ihdr.push!(color_type); ihdr.push!(0_u8); ihdr.push!(0_u8); ihdr.push!(0_u8)
  push_chunk!(mut png, 73_u8, 72_u8, 68_u8, 82_u8, ihdr.as_bytes)
  if plte.size > 0_u64
    push_chunk!(mut png, 80_u8, 76_u8, 84_u8, 69_u8, plte.as_bytes)
  end
  if trns.size > 0_u64
    push_chunk!(mut png, 116_u8, 82_u8, 78_u8, 83_u8, trns.as_bytes)
  end
  push_chunk!(mut png, 73_u8, 68_u8, 65_u8, 84_u8, z.as_bytes)
  push_chunk!(mut png, 73_u8, 69_u8, 78_u8, 68_u8, Array[UInt8].new.as_bytes)
  png
end

def make_solid_rgba_icon_b64(w: UInt32, h: UInt32, r: UInt8, g: UInt8, b: UInt8, a: UInt8) -> String
  mut raw = Array[UInt8].with_capacity((h * (1_u32 + w * 4_u32)).to_u64)
  for _y in 0...h.to_i64
    raw.push!(0_u8)
    for _x in 0...w.to_i64
      raw.push!(r); raw.push!(g); raw.push!(b); raw.push!(a)
    end
  end
  png = build_test_png(w, h, 6_u8, raw, Array[UInt8].new, Array[UInt8].new)
  enc.base64_encode(png.as_bytes)
end

def make_checkerboard_rgb(w: Int64, h: Int64) -> Array[UInt8]
  mut rgb = Array[UInt8].with_capacity((w * h * 3).to_u64)
  rgb.resize!((w * h * 3).to_u64)
  for y in 0...h
    for x in 0...w
      o = (y * w + x) * 3
      v: UInt8 = if (((x / 2) + (y / 2)) % 2) == 0 then 240_u8 else 15_u8 end
      rgb[o] = v; rgb[o + 1] = v; rgb[o + 2] = v
    end
  end
  rgb
end

def make_checkerboard_bgra(w: Int64, h: Int64) -> Array[UInt8]
  mut bgra = Array[UInt8].with_capacity((w * h * 4).to_u64)
  bgra.resize!((w * h * 4).to_u64)
  for y in 0...h
    for x in 0...w
      o = (y * w + x) * 4
      v: UInt8 = if (((x / 2) + (y / 2)) % 2) == 0 then 240_u8 else 15_u8 end
      bgra[o] = v; bgra[o + 1] = v; bgra[o + 2] = v; bgra[o + 3] = 255_u8
    end
  end
  bgra
end

def region_luma_variance(rgb: Array[UInt8], w: Int64, x0: Int64, y0: Int64, x1: Int64, y1: Int64) -> Float64
  mut sum: Float64 = 0.0
  mut sq_sum: Float64 = 0.0
  mut n: Float64 = 0.0
  for y in y0...y1
    for x in x0...x1
      o = (y * w + x) * 3
      luma = 0.299 * rgb[o].to_f64 + 0.587 * rgb[o + 1].to_f64 + 0.114 * rgb[o + 2].to_f64
      sum += luma
      sq_sum += luma * luma
      n += 1.0
    end
  end
  return 0.0 if n == 0.0
  mean = sum / n
  (sq_sum / n) - mean * mean
end

def write_le32!(mut dst: Array[UInt8], off: UInt64, v: UInt32)
  b = endian.write_le_u32(v)
  o = off.to_i64
  dst[o] = b[0]; dst[o + 1] = b[1]; dst[o + 2] = b[2]; dst[o + 3] = b[3]
end

def write_le64!(mut dst: Array[UInt8], off: UInt64, v: UInt64)
  b = endian.write_le_u64(v)
  o = off.to_i64
  for i in 0...8
    dst[o + i] = b[i]
  end
end

def test_png_icon_decoder_all_formats_and_filters!
  assert(pngdec.png_icon_dims_ok?(1_u32, 1_u32))
  assert(pngdec.png_icon_dims_ok?(128_u32, 128_u32))
  assert(!pngdec.png_icon_dims_ok?(0_u32, 32_u32))
  assert(!pngdec.png_icon_dims_ok?(129_u32, 32_u32))
  test.eq!(pngdec.png_paeth_predictor(10_u8, 20_u8, 20_u8), 10_u8)
  test.eq!(pngdec.png_paeth_predictor(20_u8, 10_u8, 20_u8), 10_u8)
  test.eq!(pngdec.png_paeth_predictor(10_u8, 10_u8, 10_u8), 10_u8)

  # 1. RGBA (color_type=6) using all 5 scanline filters (0=None, 1=Sub, 2=Up, 3=Avg, 4=Paeth) on 2x5 image
  mut raw_f = Array[UInt8].new
  # Row 0 (None): px0=(10,20,30,255), px1=(20,40,60,255)
  raw_f.push!(0_u8)
  raw_f.push!(10_u8); raw_f.push!(20_u8); raw_f.push!(30_u8); raw_f.push!(255_u8)
  raw_f.push!(20_u8); raw_f.push!(40_u8); raw_f.push!(60_u8); raw_f.push!(255_u8)
  # Row 1 (Sub): px0=(10,20,30,255), px1=px0+(10,20,30,0)=(20,40,60,255)
  raw_f.push!(1_u8)
  raw_f.push!(10_u8); raw_f.push!(20_u8); raw_f.push!(30_u8); raw_f.push!(255_u8)
  raw_f.push!(10_u8); raw_f.push!(20_u8); raw_f.push!(30_u8); raw_f.push!(0_u8)
  # Row 2 (Up): identical to Row 1 -> delta 0
  raw_f.push!(2_u8)
  for _z in 0...8
    raw_f.push!(0_u8)
  end
  # Row 3 (Avg): px0=(10,20,30,255) -> avg(0,10)=5 so delta=5; px1=avg(10,20)=15 so delta=5
  raw_f.push!(3_u8)
  raw_f.push!(5_u8); raw_f.push!(10_u8); raw_f.push!(15_u8); raw_f.push!(128_u8)
  raw_f.push!(5_u8); raw_f.push!(10_u8); raw_f.push!(15_u8); raw_f.push!(0_u8)
  # Row 4 (Paeth): identical to Row 3 -> delta 0
  raw_f.push!(4_u8)
  for _z2 in 0...8
    raw_f.push!(0_u8)
  end
  png_f = build_test_png(2_u32, 5_u32, 6_u8, raw_f, Array[UInt8].new, Array[UInt8].new)
  match pngdec.decode_png_rgba(png_f.as_bytes)
  when Some(ic)
    test.eq!(ic.width, 2_u64); test.eq!(ic.height, 5_u64)
    # Row 4 px1 = index (4*2 + 1)*4 = 36
    test.eq!(ic.rgba[36], 20_u8); test.eq!(ic.rgba[37], 40_u8); test.eq!(ic.rgba[38], 60_u8); test.eq!(ic.rgba[39], 255_u8)
  when None
    assert(false, "failed to decode 5-filter RGBA PNG")
  end

  # 2. Indexed (color_type=3) + PLTE + tRNS alpha
  plte = [255_u8, 0_u8, 0_u8, 0_u8, 255_u8, 0_u8]
  trns_idx = [128_u8]
  raw_idx = [0_u8, 0_u8, 1_u8]
  png_idx = build_test_png(2_u32, 1_u32, 3_u8, raw_idx, plte, trns_idx)
  match pngdec.decode_png_rgba(png_idx.as_bytes)
  when Some(ic)
    test.eq!(ic.rgba[0], 255_u8); test.eq!(ic.rgba[3], 128_u8)
    test.eq!(ic.rgba[5], 255_u8); test.eq!(ic.rgba[7], 255_u8)
  when None
    assert(false, "failed to decode Indexed PNG")
  end

  # 3. RGB (2) + tRNS key, Gray (0) + tRNS key, GrayAlpha (4)
  png_rgb = build_test_png(1_u32, 1_u32, 2_u8, [0_u8, 10_u8, 20_u8, 30_u8], Array[UInt8].new, [0_u8, 10_u8, 0_u8, 20_u8, 0_u8, 30_u8])
  match pngdec.decode_png_rgba(png_rgb.as_bytes)
  when Some(ic) then test.eq!(ic.rgba[0], 10_u8); test.eq!(ic.rgba[3], 0_u8)
  when None     then assert(false, "RGB+tRNS failed")
  end
  png_g = build_test_png(1_u32, 1_u32, 0_u8, [0_u8, 77_u8], Array[UInt8].new, [0_u8, 77_u8])
  match pngdec.decode_png_rgba(png_g.as_bytes)
  when Some(ic) then test.eq!(ic.rgba[0], 77_u8); test.eq!(ic.rgba[3], 0_u8)
  when None     then assert(false, "Gray+tRNS failed")
  end
  png_ga = build_test_png(1_u32, 1_u32, 4_u8, [0_u8, 99_u8, 180_u8], Array[UInt8].new, Array[UInt8].new)
  match pngdec.decode_png_rgba(png_ga.as_bytes)
  when Some(ic) then test.eq!(ic.rgba[0], 99_u8); test.eq!(ic.rgba[3], 180_u8)
  when None     then assert(false, "GrayAlpha failed")
  end

  # 4. Base64 wrapper + negative rejections
  b64_ok = make_solid_rgba_icon_b64(32_u32, 32_u32, 20_u8, 235_u8, 90_u8, 255_u8)
  match pngdec.decode_icon_png_b64(b64_ok)
  when Some(ic) then test.eq!(ic.width, 32_u64); test.eq!(ic.height, 32_u64); test.eq!(ic.rgba[1], 235_u8)
  when None     then assert(false, "decode_icon_png_b64 failed")
  end
  assert(pngdec.decode_icon_png_b64("").none?)
  assert(pngdec.decode_icon_png_b64("not-valid-base64!!!").none?)
  assert(pngdec.decode_png_rgba([0_u8, 1_u8, 2_u8].as_bytes).none?)
end

def test_harbor_privacy_cards_icons_dock_and_fail_closed!
  # Verified kernels & parsers
  test.eq!(priv.privacy_blur_radius(160_u64), 6_u64)
  test.eq!(priv.privacy_blur_radius(640_u64), 15_u64)
  test.eq!(priv.privacy_blur_radius(1280_u64), 18_u64)
  test.eq!(priv.privacy_card_radius(10_u64, 10_u64), 4)
  test.eq!(priv.privacy_card_radius(60_u64, 80_u64), 6)
  test.eq!(priv.privacy_card_radius(200_u64, 200_u64), 8)
  assert(priv.privacy_should_fail_closed?(true, true, true, 1920_u32, 1080_u32))
  assert(priv.privacy_should_fail_closed?(false, false, true, 1920_u32, 1080_u32))
  assert(priv.privacy_should_fail_closed?(false, true, false, 1920_u32, 1080_u32))
  assert(!priv.privacy_should_fail_closed?(false, true, true, 1920_u32, 1080_u32))
  test.eq!(priv.privacy_applied_header(priv.PrivacyApplied::Windows), "windows")
  test.eq!(priv.privacy_applied_header(priv.PrivacyApplied::Full), "full")
  test.eq!(priv.privacy_applied_header(priv.PrivacyApplied::FullFallback), "full_fallback")
  test.eq!(priv.privacy_applied_header(priv.PrivacyApplied::None), "none")
  match priv.parse_privacy_mode("none") when priv.PrivacyMode::None then () when _ then assert(false) end
  match priv.parse_privacy_mode("full") when priv.PrivacyMode::Full then () when _ then assert(false) end
  match priv.parse_privacy_mode("windows") when priv.PrivacyMode::Windows then () when _ then assert(false) end

  # 1. Selective window cards blur app window (>95% variance drop) while preserving desktop & dock 100%
  w = 320; h = 180
  mut rgb = make_checkerboard_rgb(w, h)
  pre_app = region_luma_variance(rgb, w, 90, 40, 230, 140)
  pre_desk = region_luma_variance(rgb, w, 5, 5, 50, 50)
  pre_dock = region_luma_variance(rgb, w, 10, 165, 310, 178)
  assert(pre_app > 5000.0)
  geo_json = r#"{"screen_width":1920,"screen_height":1080,"reliable":true,"rects":[{"x":480,"y":180,"width":960,"height":900,"kind":"app"},{"x":0,"y":960,"width":1920,"height":120,"kind":"dock"}]}"#
  geo_opt = priv.parse_window_geometry_json(geo_json)
  assert(geo_opt.some?)
  applied = priv.apply_privacy_rgb!(mut rgb, w.to_u64, h.to_u64, priv.PrivacyMode::Windows, geo_opt, false)
  test.eq!(priv.privacy_applied_header(applied), "windows")
  post_app = region_luma_variance(rgb, w, 100, 50, 220, 130)
  post_desk = region_luma_variance(rgb, w, 5, 5, 50, 50)
  post_dock = region_luma_variance(rgb, w, 10, 165, 310, 178)
  assert(post_app < pre_app * 0.05, "expected >95% variance drop inside frosted card")
  assert(post_desk - pre_desk < 0.0001 && pre_desk - post_desk < 0.0001)
  assert(post_dock - pre_dock < 0.0001 && pre_dock - post_dock < 0.0001)

  # 2. Centered app icon compositing + reverse z-order layering (foreground wins!)
  emerald_b64 = make_solid_rgba_icon_b64(32_u32, 32_u32, 20_u8, 235_u8, 90_u8, 255_u8)
  red_b64 = make_solid_rgba_icon_b64(32_u32, 32_u32, 235_u8, 20_u8, 20_u8, 255_u8)
  icon_geo_json = "{\"screen_width\":1920,\"screen_height\":1080,\"reliable\":true,\"rects\":[{\"x\":480,\"y\":120,\"width\":960,\"height\":780,\"kind\":\"app\",\"icon_id\":\"fg.exe\"},{\"x\":480,\"y\":120,\"width\":960,\"height\":780,\"kind\":\"app\",\"icon_id\":\"bg.exe\"}],\"icons\":{\"fg.exe\":\"#{emerald_b64}\",\"bg.exe\":\"#{red_b64}\"}}"
  mut rgb_ic = make_checkerboard_rgb(w, h)
  applied_ic = priv.apply_privacy_rgb!(mut rgb_ic, w.to_u64, h.to_u64, priv.PrivacyMode::Windows, priv.parse_window_geometry_json(icon_geo_json), false)
  test.eq!(priv.privacy_applied_header(applied_ic), "windows")
  # Center of card body: cx=160, cy=92 -> foreground emerald icon painted last on top!
  c_off = (92 * w + 160) * 3
  assert(rgb_ic[c_off + 1] > 200_u8 && rgb_ic[c_off] < 40_u8 && rgb_ic[c_off + 2] < 120_u8, "icon center mismatch")

  # 3. Missing/unreliable/HPRS geometry returns `full_fallback` with ZERO full-screen blur (crisp frame, fast caller refresh)
  mut rgb_fb1 = make_checkerboard_rgb(240, 135)
  pre_fb1 = region_luma_variance(rgb_fb1, 240, 5, 5, 50, 50)
  a1 = priv.apply_privacy_rgb!(mut rgb_fb1, 240_u64, 135_u64, priv.PrivacyMode::Windows, None, false)
  test.eq!(priv.privacy_applied_header(a1), "full_fallback")
  fb1_var = region_luma_variance(rgb_fb1, 240, 5, 5, 50, 50)
  assert(fb1_var - pre_fb1 < 0.0001 && pre_fb1 - fb1_var < 0.0001, "expected zero blur on full_fallback")

  unrel_json = r#"{"screen_width":1920,"screen_height":1080,"reliable":false,"rects":[]}"#
  mut rgb_fb2 = make_checkerboard_rgb(240, 135)
  a2 = priv.apply_privacy_rgb!(mut rgb_fb2, 240_u64, 135_u64, priv.PrivacyMode::Windows, priv.parse_window_geometry_json(unrel_json), false)
  test.eq!(priv.privacy_applied_header(a2), "full_fallback")
  fb2_var = region_luma_variance(rgb_fb2, 240, 5, 5, 50, 50)
  assert(fb2_var - pre_fb1 < 0.0001 && pre_fb1 - fb2_var < 0.0001)

  rel_empty_json = r#"{"screen_width":1920,"screen_height":1080,"reliable":true,"rects":[]}"#
  mut rgb_fb3 = make_checkerboard_rgb(240, 135)
  a3 = priv.apply_privacy_rgb!(mut rgb_fb3, 240_u64, 135_u64, priv.PrivacyMode::Windows, priv.parse_window_geometry_json(rel_empty_json), true)
  test.eq!(priv.privacy_applied_header(a3), "full_fallback")
  fb3_var = region_luma_variance(rgb_fb3, 240, 5, 5, 50, 50)
  assert(fb3_var - pre_fb1 < 0.0001 && pre_fb1 - fb3_var < 0.0001)

  # Clean desktop (reliable=true, 0 app windows, hprs_active=false) -> windows mode, wallpaper untouched
  mut rgb_clean = make_checkerboard_rgb(240, 135)
  pre_clean = region_luma_variance(rgb_clean, 240, 5, 5, 50, 50)
  a_clean = priv.apply_privacy_rgb!(mut rgb_clean, 240_u64, 135_u64, priv.PrivacyMode::Windows, priv.parse_window_geometry_json(rel_empty_json), false)
  test.eq!(priv.privacy_applied_header(a_clean), "windows")
  post_clean = region_luma_variance(rgb_clean, 240, 5, 5, 50, 50)
  assert(post_clean - pre_clean < 0.0001 && pre_clean - post_clean < 0.0001)

  # Hostile extreme i64 x/y coordinates must clamp safely without signed Int64 overflow
  hostile_json = r#"{"screen_width":1920,"screen_height":1080,"reliable":true,"rects":[{"x":9223372036854775807,"y":-9223372036854775808,"width":960,"height":780,"kind":"app"},{"x":-9223372036854775808,"y":9223372036854775807,"width":1920,"height":120,"kind":"dock"}]}"#
  match priv.parse_window_geometry_json(hostile_json)
  when Some(hg)
    test.eq!(hg.rects[0].x, 32_768)
    test.eq!(hg.rects[0].y, -32_768)
    test.eq!(hg.rects[1].x, -32_768)
    test.eq!(hg.rects[1].y, 32_768)
    mut rgb_hostile = make_checkerboard_rgb(240, 135)
    a_h = priv.apply_privacy_rgb!(mut rgb_hostile, 240_u64, 135_u64, priv.PrivacyMode::Windows, Some(hg), false)
    test.eq!(priv.privacy_applied_header(a_h), "windows")
  when None
    assert(false, "hostile_json parse failed")
  end

  # Full & None modes both return crisp unblurred images (`none`) — zero full-screen blur anywhere!
  mut rgb_full = make_checkerboard_rgb(240, 135)
  a_full = priv.apply_privacy_rgb!(mut rgb_full, 240_u64, 135_u64, priv.PrivacyMode::Full, None, false)
  test.eq!(priv.privacy_applied_header(a_full), "none")
  full_var = region_luma_variance(rgb_full, 240, 5, 5, 50, 50)
  assert(full_var - pre_clean < 0.0001 && pre_clean - full_var < 0.0001, "expected zero blur on Full mode")
  mut rgb_none = make_checkerboard_rgb(240, 135)
  a_none = priv.apply_privacy_rgb!(mut rgb_none, 240_u64, 135_u64, priv.PrivacyMode::None, None, false)
  test.eq!(priv.privacy_applied_header(a_none), "none")
  none_var = region_luma_variance(rgb_none, 240, 5, 5, 50, 50)
  assert(none_var - pre_clean < 0.0001 && pre_clean - none_var < 0.0001)
  # Standalone box_blur_3pass_rgb! helper still directly verified
  mut rgb_blur_u = make_checkerboard_rgb(240, 135)
  priv.box_blur_3pass_rgb!(mut rgb_blur_u, 240_u64, 135_u64)
  assert(region_luma_variance(rgb_blur_u, 240, 10, 10, 60, 60) < 200.0)
end

def test_http_thumbnail_privacy_end_to_end!
  (fw1, fh1) = thumb.fit_thumbnail_dims(1920_u16, 1080_u16, 640_u16, 360_u16)
  test.eq!(fw1, 640_u16); test.eq!(fh1, 360_u16)
  (fw2, fh2) = thumb.fit_thumbnail_dims(1280_u16, 1024_u16, 640_u16, 360_u16)
  test.eq!(fw2, 450_u16); test.eq!(fh2, 360_u16)
  (fw3, fh3) = thumb.fit_thumbnail_dims(320_u16, 180_u16, 640_u16, 360_u16)
  test.eq!(fw3, 320_u16); test.eq!(fh3, 180_u16)

  # Build a real HFB0 SHM file in /tmp with 320x180 checkerboard
  fb_path = "/tmp/test-igpu-dm-priv-thumb.fb"
  _ = fs.remove_file(fb_path)
  w = 320; h = 180
  bgra = make_checkerboard_bgra(w, h)
  slot_sz = (w * h * 4).to_u64
  mut shm = Array[UInt8].with_capacity(4096_u64 + slot_sz)
  shm.resize!(4096_u64 + slot_sz)
  write_le32!(mut shm, 0x00_u64, hw.HFB0_MAGIC)
  write_le32!(mut shm, 0x04_u64, 1_u32)
  write_le32!(mut shm, 0x08_u64, w.to_u32)
  write_le32!(mut shm, 0x0C_u64, h.to_u32)
  write_le32!(mut shm, 0x10_u64, (w * 4).to_u32)
  write_le32!(mut shm, 0x14_u64, 1_u32)
  write_le32!(mut shm, 0x18_u64, 1_u32)
  write_le32!(mut shm, 0x1C_u64, 0_u32)
  write_le64!(mut shm, 0x20_u64, 11_u64)
  write_le64!(mut shm, 0x28_u64, 4096_u64)
  write_le64!(mut shm, 0x38_u64, slot_sz)
  write_le32!(mut shm, 0x50_u64, 1_u32)
  for pi in 0...bgra.size.to_i64
    shm[4096 + pi] = bgra[pi]
  end
  assert(fs.write_bytes(fb_path, shm.as_bytes).ok?)

  gpus = [gpudisc.DiscoveredGpu.new(
    gpu_index: 0_u32, name: "TestGPU".to_string, vendor_id: vram.PCI_VENDOR_NVIDIA,
    device_type: 2_u32, pci_bus: "0000:01:00.0".to_string,
    render_node: "/dev/dri/renderD128".to_string, vram_total_mb: 8192_u64
  )]
  mut st = hstate.HostState.create(gpus, 512_u64, Some("sec".to_string), false)
  emerald_b64 = make_solid_rgba_icon_b64(32_u32, 32_u32, 20_u8, 235_u8, 90_u8, 255_u8)

  # A. POST /vm/vm-priv/thumbnail with windows + icon -> X-Infinibay-Privacy-Applied: windows
  body_win = "{\"width\":320,\"height\":180,\"privacy_mode\":\"windows\",\"shm_path\":\"#{fb_path}\",\"windows\":{\"screen_width\":1920,\"screen_height\":1080,\"reliable\":true,\"rects\":[{\"x\":480,\"y\":120,\"width\":960,\"height\":780,\"kind\":\"app\",\"icon_id\":\"app1\"}],\"icons\":{\"app1\":\"#{emerald_b64}\"}}}"
  r_win = chttp.dispatch_http_request("POST", "/vm/vm-priv/thumbnail", Some("127.0.0.1".to_string), None, body_win, mut st)
  test.eq!(r_win.status_code, 200)
  assert(r_win.extra_headers.contains?("X-Infinibay-Privacy-Applied: windows\r\n"))
  assert(r_win.extra_headers.contains?("X-Infinibay-Frame-Seq: 11\r\n"))

  # B. Default privacy_mode (omitted) with no windows -> fails closed to full_fallback
  body_def = "{\"width\":320,\"height\":180,\"shm_path\":\"#{fb_path}\"}"
  r_def = chttp.dispatch_http_request("POST", "/vm/vm-priv/thumbnail", Some("127.0.0.1".to_string), None, body_def, mut st)
  test.eq!(r_def.status_code, 200)
  assert(r_def.extra_headers.contains?("X-Infinibay-Privacy-Applied: full_fallback\r\n"))

  # C. Active HPRS lease on HostState -> windows mode fails closed to full_fallback!
  _ = st.publish_hprs_present!("vm-priv", 77_u64, 0_u32, 1_u64, 1920_u32, 1080_u32, 7680_u32, 44_i32, 0_u64, 8_294_400_u64, 0_i32, false)
  r_hprs = chttp.dispatch_http_request("POST", "/vm/vm-priv/thumbnail", Some("127.0.0.1".to_string), None, body_win, mut st)
  test.eq!(r_hprs.status_code, 200)
  assert(r_hprs.extra_headers.contains?("X-Infinibay-Privacy-Applied: full_fallback\r\n"))

  # D. Direct render_thumbnail_png_with_privacy + PNG round-trip check (zero full-screen blur!)
  match thumb.render_thumbnail_png_with_privacy(bgra.as_bytes, w.to_u16, h.to_u16, false, 160_u16, 160_u16, priv.PrivacyMode::Full, None, false)
  when Ok((png_b, app))
    assert(png_b.size > 100_u64 && png_b[0] == 137_u8 && png_b[1] == 80_u8)
    test.eq!(priv.privacy_applied_header(app), "none")
  when Err(e)
    assert(false, "render_thumbnail_png_with_privacy failed: #{e}")
  end

  _ = fs.remove_file(fb_path)
end

def main
  puts("=== InfiniGPU Host Thumbnail Privacy Cards, PNG Icon Decoder & 3-Pass Blur Tests ===")
  test_png_icon_decoder_all_formats_and_filters!
  test_harbor_privacy_cards_icons_dock_and_fail_closed!
  test_http_thumbnail_privacy_end_to_end!
  puts("PASS: thumbnail_privacy_test")
end
