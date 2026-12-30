# InfiniGPU Host — Harbor Frosted Blue Privacy Window Cards & Centered App Icon Compositor
# Owns:    `WindowGeometry` JSON parser, window-card privacy policy, Harbor blue cards + icons, dock mask.
# Flow:    control_http -> thumbnail_png -> thumbnail_privacy.apply_privacy_rgb! -> PrivacyApplied header
# Failure: Zero full-screen blur; signals `full_fallback` (crisp frame, fast caller retry) when geometry unavailable/HPRS active.
# Debug:   Inspect `X-Infinibay-Privacy-Applied` (`windows` | `full_fallback` | `none`) on `/vm/:id/thumbnail`.

module InfiniGpuHostThumbnailPrivacy

import std.data.json as json
import png_icon_decode as pngdec

pub const MAX_PRIVACY_ICONS: Int64 = 16
pub const MAX_PRIVACY_RECTS: Int64 = 128

pub enum PrivacyMode =
  | Windows
  | Full
  | None

pub enum PrivacyApplied =
  | Windows
  | Full
  | FullFallback
  | None

pub enum WindowKind =
  | App
  | Dock
  | Desktop
  | Unknown

pub struct WindowRect
  x: Int64
  y: Int64
  width: UInt32
  height: UInt32
  kind: WindowKind
  icon_id: Option[String]
end

pub struct IconEntry
  id: String
  b64: String
end

struct DecodedIconEntry
  id: String
  icon: pngdec.DecodedIcon
end

pub struct WindowGeometry
  screen_width: UInt32
  screen_height: UInt32
  reliable: Bool
  rects: Array[WindowRect]
  icons: Array[IconEntry]
end

# ============================================================================
# Formally Verified Privacy Policy, Blur Radius & Card Geometry Contracts
# ============================================================================

pub verified total def privacy_blur_radius(w: UInt64) -> res: UInt64
  ensures res >= 6_u64 && res <= 18_u64

  raw = w / 42_u64
  if raw < 6_u64 then 6_u64 elsif raw > 18_u64 then 18_u64 else raw end
end

pub verified total def privacy_card_radius(rw: UInt64, rh: UInt64) -> res: Int64
  requires rw <= 1280_u64 && rh <= 1280_u64
  ensures  res >= 4 && res <= 8

  m = if rw < rh then rw else rh end
  raw = (m / 10_u64).to_i64
  if raw < 4 then 4 elsif raw > 8 then 8 else raw end
end

pub verified total def privacy_should_fail_closed?(
  hprs_active: Bool,
  has_windows: Bool,
  reliable: Bool,
  sw: UInt32,
  sh: UInt32
) -> res: Bool
  ensures res == (hprs_active || !has_windows || !reliable || sw == 0_u32 || sh == 0_u32)

  hprs_active || !has_windows || !reliable || sw == 0_u32 || sh == 0_u32
end

pub def parse_privacy_mode(s: StrView) -> PrivacyMode
  if s == "none"
    PrivacyMode::None
  elsif s == "full"
    PrivacyMode::Full
  else
    PrivacyMode::Windows
  end
end

pub def privacy_applied_header(p: PrivacyApplied) -> StrView
  match p
  when PrivacyApplied::Windows      then "windows"
  when PrivacyApplied::Full         then "full"
  when PrivacyApplied::FullFallback then "full_fallback"
  when PrivacyApplied::None         then "none"
  end
end

# ============================================================================
# `windows` JSON Geometry & Icon Map Parser
# ============================================================================

def parse_window_kind(s: StrView) -> WindowKind
  if s == "dock"
    WindowKind::Dock
  elsif s == "desktop"
    WindowKind::Desktop
  elsif s == "unknown"
    WindowKind::Unknown
  else
    WindowKind::App
  end
end

def window_kind_is_occluded?(k: WindowKind) -> Bool
  match k
  when WindowKind::App, WindowKind::Unknown then true
  when _                                    then false
  end
end

def window_kind_is_dock?(k: WindowKind) -> Bool
  match k
  when WindowKind::Dock then true
  when _                then false
  end
end

pub def parse_window_geometry_json(raw_windows: StrView) -> Option[WindowGeometry]
  return None if raw_windows.byte_len == 0 || !json.valid?(raw_windows)
  sw_i = json.get_i64(raw_windows, "screen_width") ?? 0
  sh_i = json.get_i64(raw_windows, "screen_height") ?? 0
  sw = if sw_i > 0 && sw_i <= 16_384 then sw_i.to_u32 else 0_u32 end
  sh = if sh_i > 0 && sh_i <= 16_384 then sh_i.to_u32 else 0_u32 end
  reliable = json.get_bool(raw_windows, "reliable") ?? false

  mut rects = Array[WindowRect].new
  match json.get_raw(raw_windows, "rects")
  when Some(arr_raw)
    n_raw = json.array_len(arr_raw)
    n = if n_raw > MAX_PRIVACY_RECTS then MAX_PRIVACY_RECTS else n_raw end
    for i in 0...n
      match json.array_get(arr_raw, i)
      when Some(item)
        rx = clamp_i64(json.get_i64(item, "x") ?? 0, -32_768, 32_768)
        ry = clamp_i64(json.get_i64(item, "y") ?? 0, -32_768, 32_768)
        rw_i = json.get_i64(item, "width") ?? 0
        rh_i = json.get_i64(item, "height") ?? 0
        rw = if rw_i > 0 && rw_i <= 32_768 then rw_i.to_u32 else 0_u32 end
        rh = if rh_i > 0 && rh_i <= 32_768 then rh_i.to_u32 else 0_u32 end
        kind = match json.get_str(item, "kind")
        when Some(ks) then parse_window_kind(ks)
        when None     then WindowKind::App
        end
        icon_id = match json.get_str(item, "icon_id")
        when Some(id_s) then if id_s.byte_len > 0 then Some(id_s) else None end
        when None       then None
        end
        rects.push!(WindowRect.new(x: rx, y: ry, width: rw, height: rh, kind: kind, icon_id: icon_id))
      when None then ()
      end
    end
  when None then ()
  end

  mut icons = Array[IconEntry].new
  match json.get_raw(raw_windows, "icons")
  when Some(icons_raw)
    ks = json.keys(icons_raw)
    lim = if ks.size.to_i64 > MAX_PRIVACY_ICONS then MAX_PRIVACY_ICONS else ks.size.to_i64 end
    for ki in 0...lim
      k = ks[ki]
      match json.get_str(icons_raw, k)
      when Some(b64)
        if b64.byte_len > 0
          icons.push!(IconEntry.new(id: k.clone, b64: b64))
        end
      when None then ()
      end
    end
  when None then ()
  end

  Some(WindowGeometry.new(screen_width: sw, screen_height: sh, reliable: reliable, rects: rects, icons: icons))
end

# ============================================================================
# Real 3-Pass Separable O(1) Running-Sum Box Blur
# ============================================================================

def box_blur_pass_rgb!(src: Array[UInt8], mut tmp: Array[UInt8], mut dst: Array[UInt8], w: Int64, h: Int64, rad: Int64)
  win = (rad * 2 + 1).to_u32
  rad_p1 = (rad + 1).to_u32
  # Horizontal pass: src -> tmp
  for y in 0...h
    row_off = y * w * 3
    mut r_acc = src[row_off].to_u32 * rad_p1
    mut g_acc = src[row_off + 1].to_u32 * rad_p1
    mut b_acc = src[row_off + 2].to_u32 * rad_p1
    for i in 1..(rad)
      sx = if i < w - 1 then i else w - 1 end
      o = row_off + sx * 3
      r_acc += src[o].to_u32; g_acc += src[o + 1].to_u32; b_acc += src[o + 2].to_u32
    end
    for x in 0...w
      out = row_off + x * 3
      tmp[out] = (r_acc / win).to_u8
      tmp[out + 1] = (g_acc / win).to_u8
      tmp[out + 2] = (b_acc / win).to_u8
      add_x = if x + rad + 1 < w - 1 then x + rad + 1 else w - 1 end
      sub_x = if x > rad then x - rad else 0 end
      ao = row_off + add_x * 3; so = row_off + sub_x * 3
      r_acc = r_acc + src[ao].to_u32 - src[so].to_u32
      g_acc = g_acc + src[ao + 1].to_u32 - src[so + 1].to_u32
      b_acc = b_acc + src[ao + 2].to_u32 - src[so + 2].to_u32
    end
  end
  # Vertical pass: tmp -> dst
  stride = w * 3
  for x in 0...w
    col_off = x * 3
    mut r_acc = tmp[col_off].to_u32 * rad_p1
    mut g_acc = tmp[col_off + 1].to_u32 * rad_p1
    mut b_acc = tmp[col_off + 2].to_u32 * rad_p1
    for i in 1..(rad)
      sy = if i < h - 1 then i else h - 1 end
      o = sy * stride + col_off
      r_acc += tmp[o].to_u32; g_acc += tmp[o + 1].to_u32; b_acc += tmp[o + 2].to_u32
    end
    for y in 0...h
      out = y * stride + col_off
      dst[out] = (r_acc / win).to_u8
      dst[out + 1] = (g_acc / win).to_u8
      dst[out + 2] = (b_acc / win).to_u8
      add_y = if y + rad + 1 < h - 1 then y + rad + 1 else h - 1 end
      sub_y = if y > rad then y - rad else 0 end
      ao = add_y * stride + col_off; so = sub_y * stride + col_off
      r_acc = r_acc + tmp[ao].to_u32 - tmp[so].to_u32
      g_acc = g_acc + tmp[ao + 1].to_u32 - tmp[so + 1].to_u32
      b_acc = b_acc + tmp[ao + 2].to_u32 - tmp[so + 2].to_u32
    end
  end
end

pub def box_blur_3pass_rgb!(mut rgb: Array[UInt8], w: UInt64, h: UInt64)
  return if w == 0_u64 || h == 0_u64 || rgb.size < w * h * 3_u64
  rad = privacy_blur_radius(w).to_i64
  wi = w.to_i64; hi = h.to_i64
  mut cur = rgb.as_bytes.to_array
  mut tmp = Array[UInt8].with_capacity(rgb.size)
  tmp.resize!(rgb.size)
  mut nxt = Array[UInt8].with_capacity(rgb.size)
  nxt.resize!(rgb.size)
  for _pass in 0...3
    box_blur_pass_rgb!(cur, mut tmp, mut nxt, wi, hi, rad)
    swap_buf = take cur
    cur = take nxt
    nxt = take swap_buf
  end
  for i in 0...rgb.size.to_i64
    rgb[i] = cur[i]
  end
end

# ============================================================================
# Harbor Frosted Blue Privacy Window Card Renderer (Exact Pixel Parity)
# ============================================================================

def clamp_i64(v: Int64, lo: Int64, hi: Int64) -> Int64
  if v < lo then lo elsif v > hi then hi else v end
end

def inside_rounded_rect?(lx: Int64, ly: Int64, rw: Int64, rh: Int64, r: Int64) -> Bool
  dx = if lx < r then r - 1 - lx elsif lx >= rw - r then lx - (rw - r) else 0 end
  dy = if ly < r then r - 1 - ly elsif ly >= rh - r then ly - (rh - r) else 0 end
  dx * dx + dy * dy <= r * r
end

def blend_rgb_px!(mut rgb: Array[UInt8], o: Int64, sr: UInt32, sg: UInt32, sb: UInt32, alpha: UInt32)
  inv = 255_u32 - alpha
  rgb[o]     = ((rgb[o].to_u32     * inv + sr * alpha) / 255_u32).to_u8
  rgb[o + 1] = ((rgb[o + 1].to_u32 * inv + sg * alpha) / 255_u32).to_u8
  rgb[o + 2] = ((rgb[o + 2].to_u32 * inv + sb * alpha) / 255_u32).to_u8
end

def draw_card_icon_badge!(
  mut rgb: Array[UInt8], w: Int64, h: Int64,
  x0: Int64, rw: Int64, body_y0: Int64, body_h: Int64,
  dock_mask: Array[UInt8], icon: pngdec.DecodedIcon
)
  return if rw < 56 || body_h < 48
  min_d = if rw < body_h then rw else body_h end
  badge_sz = clamp_i64(min_d * 3 / 5, 36, 56)
  icon_sz = clamp_i64(badge_sz - 16, 20, 32)
  bx0 = x0 + (rw - badge_sz) / 2
  by0 = body_y0 + (body_h - badge_sz) / 2
  br = 10
  for ly in 0...badge_sz
    py = by0 + ly
    next if py >= h
    for lx in 0...badge_sz
      next if !inside_rounded_rect?(lx, ly, badge_sz, badge_sz, br)
      px_x = bx0 + lx
      next if px_x >= w
      px = py * w + px_x
      next if dock_mask[px] != 0_u8
      lx_m1 = if lx > 0 then lx - 1 else 0 end
      lx_p1 = if lx + 1 < badge_sz then lx + 1 else badge_sz - 1 end
      ly_m1 = if ly > 0 then ly - 1 else 0 end
      ly_p1 = if ly + 1 < badge_sz then ly + 1 else badge_sz - 1 end
      is_ring = lx == 0 || ly == 0 || lx + 1 == badge_sz || ly + 1 == badge_sz ||
        !inside_rounded_rect?(lx_m1, ly, badge_sz, badge_sz, br) ||
        !inside_rounded_rect?(lx_p1, ly, badge_sz, badge_sz, br) ||
        !inside_rounded_rect?(lx, ly_m1, badge_sz, badge_sz, br) ||
        !inside_rounded_rect?(lx, ly_p1, badge_sz, badge_sz, br)
      if is_ring
        blend_rgb_px!(mut rgb, px * 3, 132_u32, 168_u32, 222_u32, 95_u32)
      else
        blend_rgb_px!(mut rgb, px * 3, 36_u32, 52_u32, 82_u32, 195_u32)
      end
    end
  end
  ix0 = bx0 + (badge_sz - icon_sz) / 2
  iy0 = by0 + (badge_sz - icon_sz) / 2
  iw = icon.width.to_i64; ih = icon.height.to_i64
  for dy in 0...icon_sz
    py = iy0 + dy
    next if py >= h
    sy = (dy * ih) / icon_sz
    for dx in 0...icon_sz
      px_x = ix0 + dx
      next if px_x >= w
      px = py * w + px_x
      next if dock_mask[px] != 0_u8
      sx = (dx * iw) / icon_sz
      so = (sy * iw + sx) * 4
      a = icon.rgba[so + 3].to_u32
      if a > 0_u32
        blend_rgb_px!(mut rgb, px * 3, icon.rgba[so].to_u32, icon.rgba[so + 1].to_u32, icon.rgba[so + 2].to_u32, a)
      end
    end
  end
end

def draw_card_skeleton_bars!(
  mut rgb: Array[UInt8], w: Int64,
  x0: Int64, x1: Int64, y0: Int64, y1: Int64,
  rw: Int64, rh: Int64, title_h: Int64, dock_mask: Array[UInt8]
)
  return if rw < 90 || rh < 72
  pad_x = clamp_i64(rw / 12, 10, 22)
  body_top = y0 + title_h + 12
  inner_w = rw - pad_x * 2
  y_lim = if y1 > 10 then y1 - 10 else 0 end
  x_lim = if x1 > pad_x then x1 - pad_x else 0 end
  for bi in 0...3
    dy_off = if bi == 0 then 0 elsif bi == 1 then 12 else 22 end
    bw = if bi == 0 then inner_w * 38 / 100 elsif bi == 1 then inner_w * 65 / 100 else inner_w * 50 / 100 end
    bh = if bi == 0 then 4 else 3 end
    br: UInt32 = if bi == 0 then 110_u32 else 120_u32 end
    bg: UInt32 = if bi == 0 then 152_u32 else 148_u32 end
    bb: UInt32 = if bi == 0 then 210_u32 else 188_u32 end
    al: UInt32 = if bi == 0 then 95_u32 elsif bi == 1 then 60_u32 else 45_u32 end
    by0 = body_top + dy_off
    by1 = if by0 + bh < y_lim then by0 + bh else y_lim end
    bx0 = x0 + pad_x
    bx1 = if bx0 + bw < x_lim then bx0 + bw else x_lim end
    for y in by0...by1
      for x in bx0...bx1
        px = y * w + x
        if dock_mask[px] == 0_u8
          blend_rgb_px!(mut rgb, px * 3, br, bg, bb, al)
        end
      end
    end
  end
end

def draw_card_chrome!(
  mut rgb: Array[UInt8], w: Int64, h: Int64,
  x0: Int64, y0: Int64, x1: Int64, y1: Int64,
  rw: Int64, rh: Int64, title_h: Int64,
  dock_mask: Array[UInt8], opt_icon_idx: Int64, decoded_icons: Array[DecodedIconEntry]
)
  return if title_h <= 0 || rw < 48
  # 3 subtle 2x2 titlebar dots on top-left
  for dot_i in 0...3
    cx = x0 + 8 + dot_i * 6
    cy = y0 + title_h / 2
    for dy in 0...2
      for dx in 0...2
        px_x = cx + dx; px_y = cy + dy
        if px_x < x1 - 2 && px_y < y1 - 2
          px = px_y * w + px_x
          if dock_mask[px] == 0_u8
            blend_rgb_px!(mut rgb, px * 3, 148_u32, 178_u32, 218_u32, 130_u32)
          end
        end
      end
    end
  end
  body_y0 = y0 + title_h + 1
  body_h = if y1 > body_y0 then y1 - body_y0 else 0 end
  if opt_icon_idx >= 0 && opt_icon_idx < decoded_icons.size.to_i64
    draw_card_icon_badge!(mut rgb, w, h, x0, rw, body_y0, body_h, dock_mask, decoded_icons[opt_icon_idx].icon)
  else
    draw_card_skeleton_bars!(mut rgb, w, x0, x1, y0, y1, rw, rh, title_h, dock_mask)
  end
end

def draw_privacy_window_card!(
  mut rgb: Array[UInt8], w: Int64, h: Int64,
  x0: Int64, y0: Int64, x1: Int64, y1: Int64,
  dock_mask: Array[UInt8], opt_icon_idx: Int64, decoded_icons: Array[DecodedIconEntry]
)
  rw = if x1 > x0 then x1 - x0 else 0 end
  rh = if y1 > y0 then y1 - y0 else 0 end
  return if rw < 6 || rh < 6

  # Single mean RGB color of occluded window (mathematically zero spatial info leaks)
  mut r_sum: UInt64 = 0_u64; mut g_sum: UInt64 = 0_u64; mut b_sum: UInt64 = 0_u64; mut cnt: UInt64 = 0_u64
  for y in y0...y1
    row = y * w * 3
    for x in x0...x1
      o = row + x * 3
      r_sum += rgb[o].to_u64; g_sum += rgb[o + 1].to_u64; b_sum += rgb[o + 2].to_u64; cnt += 1_u64
    end
  end
  denom = if cnt > 0_u64 then cnt else 1_u64 end
  base_r = (17_u64 * 86_u64 + (r_sum / denom) * 14_u64) / 100_u64
  base_g = (27_u64 * 86_u64 + (g_sum / denom) * 14_u64) / 100_u64
  base_b = (46_u64 * 86_u64 + (b_sum / denom) * 14_u64) / 100_u64
  rad = privacy_card_radius(if rw <= 1280 then rw.to_u64 else 1280_u64 end, if rh <= 1280 then rh.to_u64 else 1280_u64 end)
  title_h = if rh >= 40 then 14 else 0 end

  # 2px soft right/bottom drop shadow
  sh_x0 = if x0 + 2 < w then x0 + 2 else w end
  sh_y0 = if y0 + 2 < h then y0 + 2 else h end
  sh_x1 = if x1 + 3 < w then x1 + 3 else w end
  sh_y1 = if y1 + 3 < h then y1 + 3 else h end
  for y in sh_y0...sh_y1
    for x in sh_x0...sh_x1
      next if x >= x0 && x < x1 && y >= y0 && y < y1
      px = y * w + x
      blend_rgb_px!(mut rgb, px * 3, 4_u32, 8_u32, 16_u32, 110_u32) if dock_mask[px] == 0_u8
    end
  end

  # Rounded frosted card body, 1px translucent border, and titlebar band
  for ly in 0...rh
    y = y0 + ly
    grad = (ly * 8) / rh
    for lx in 0...rw
      next if !inside_rounded_rect?(lx, ly, rw, rh, rad)
      px = y * w + (x0 + lx)
      next if dock_mask[px] != 0_u8
      o = px * 3
      lx_m1 = if lx > 0 then lx - 1 else 0 end
      lx_p1 = if lx + 1 < rw then lx + 1 else rw - 1 end
      ly_m1 = if ly > 0 then ly - 1 else 0 end
      ly_p1 = if ly + 1 < rh then ly + 1 else rh - 1 end
      is_border = lx == 0 || ly == 0 || lx + 1 == rw || ly + 1 == rh ||
        !inside_rounded_rect?(lx_m1, ly, rw, rh, rad) || !inside_rounded_rect?(lx_p1, ly, rw, rh, rad) ||
        !inside_rounded_rect?(lx, ly_m1, rw, rh, rad) || !inside_rounded_rect?(lx, ly_p1, rw, rh, rad)
      if is_border
        rgb[o] = 74_u8; rgb[o + 1] = 104_u8; rgb[o + 2] = 148_u8
      elsif title_h > 0 && ly < title_h
        rgb[o]     = clamp_i64(base_r.to_i64 + 12, 0, 255).to_u8
        rgb[o + 1] = clamp_i64(base_g.to_i64 + 16, 0, 255).to_u8
        rgb[o + 2] = clamp_i64(base_b.to_i64 + 24, 0, 255).to_u8
      elsif title_h > 0 && ly == title_h
        rgb[o] = 52_u8; rgb[o + 1] = 76_u8; rgb[o + 2] = 112_u8
      else
        rgb[o]     = clamp_i64(base_r.to_i64 + 4 - grad, 10, 240).to_u8
        rgb[o + 1] = clamp_i64(base_g.to_i64 + 5 - grad, 16, 245).to_u8
        rgb[o + 2] = clamp_i64(base_b.to_i64 + 8 - grad, 28, 255).to_u8
      end
    end
  end
  draw_card_chrome!(mut rgb, w, h, x0, y0, x1, y1, rw, rh, title_h, dock_mask, opt_icon_idx, decoded_icons)
end

def build_dock_and_app_presence(geo: WindowGeometry, dw: Int64, dh: Int64) -> (Array[UInt8], Bool)
  sw = geo.screen_width.to_i64
  sh = geo.screen_height.to_i64
  mut dock_mask = Array[UInt8].with_capacity((dw * dh).to_u64)
  dock_mask.resize!((dw * dh).to_u64)
  mut app_mask = Array[UInt8].with_capacity((dw * dh).to_u64)
  app_mask.resize!((dw * dh).to_u64)
  for ri in 0...geo.rects.size.to_i64
    r = geo.rects[ri]
    next if r.width == 0_u32 || r.height == 0_u32
    if window_kind_is_occluded?(r.kind)
      x0 = clamp_i64((r.x * dw) / sw - 2, 0, dw)
      y0 = clamp_i64((r.y * dh) / sh - 2, 0, dh)
      x1 = clamp_i64(((r.x + r.width.to_i64) * dw + sw - 1) / sw + 2, 0, dw)
      y1 = clamp_i64(((r.y + r.height.to_i64) * dh + sh - 1) / sh + 2, 0, dh)
      for y in y0...y1
        for x in x0...x1
          app_mask[y * dw + x] = 1_u8
        end
      end
    elsif window_kind_is_dock?(r.kind)
      x0 = clamp_i64((r.x * dw) / sw, 0, dw)
      y0 = clamp_i64((r.y * dh) / sh, 0, dh)
      x1 = clamp_i64(((r.x + r.width.to_i64) * dw + sw - 1) / sw, 0, dw)
      y1 = clamp_i64(((r.y + r.height.to_i64) * dh + sh - 1) / sh, 0, dh)
      for y in y0...y1
        for x in x0...x1
          dock_mask[y * dw + x] = 1_u8
        end
      end
    end
  end
  mut any_visible_app = false
  for p in 0...(dw * dh)
    if app_mask[p] != 0_u8 && dock_mask[p] == 0_u8
      any_visible_app = true
      break
    end
  end
  (dock_mask, any_visible_app)
end

def find_decoded_icon_idx(icons: Array[DecodedIconEntry], opt_id: Option[String]) -> Int64
  want = match opt_id
  when Some(s) then s
  when None    then return -1
  end
  for i in 0...icons.size.to_i64
    return i if icons[i].id == want
  end
  -1
end

pub def apply_privacy_rgb!(
  mut rgb: Array[UInt8],
  w: UInt64,
  h: UInt64,
  mode: PrivacyMode,
  windows_opt: Option[WindowGeometry],
  hprs_active: Bool
) -> PrivacyApplied
  return PrivacyApplied::None if w == 0_u64 || h == 0_u64
  match mode
  when PrivacyMode::None
    return PrivacyApplied::None
  when PrivacyMode::Full
    # Product policy: zero full-screen blur anywhere; return crisp frame.
    return PrivacyApplied::None
  when PrivacyMode::Windows
    has_w = windows_opt.some?
    (rel, sw, sh) = match windows_opt
    when Some(g) then (g.reliable, g.screen_width, g.screen_height)
    when None    then (false, 0_u32, 0_u32)
    end
    if privacy_should_fail_closed?(hprs_active, has_w, rel, sw, sh)
      # Zero full-screen blur: keep pixels crisp while signaling `full_fallback` so callers refresh quickly.
      return PrivacyApplied::FullFallback
    end
    geo = match windows_opt
    when Some(g) then g
    when None    then return PrivacyApplied::FullFallback
    end
    dw = w.to_i64; dh = h.to_i64
    (dock_mask, any_visible_app) = build_dock_and_app_presence(geo, dw, dh)
    return PrivacyApplied::Windows if !any_visible_app

    mut decoded_icons = Array[DecodedIconEntry].new
    ic_lim = if geo.icons.size.to_i64 > MAX_PRIVACY_ICONS then MAX_PRIVACY_ICONS else geo.icons.size.to_i64 end
    for ii in 0...ic_lim
      entry = geo.icons[ii]
      match pngdec.decode_icon_png_b64(entry.b64)
      when Some(ic) then decoded_icons.push!(DecodedIconEntry.new(id: entry.id.clone, icon: ic))
      when None     then ()
      end
    end

    sw_i = geo.screen_width.to_i64; sh_i = geo.screen_height.to_i64
    mut ri = geo.rects.size.to_i64 - 1
    while ri >= 0
      r = geo.rects[ri]
      if window_kind_is_occluded?(r.kind) && r.width > 0_u32 && r.height > 0_u32
        x0 = clamp_i64((r.x * dw) / sw_i - 1, 0, dw)
        y0 = clamp_i64((r.y * dh) / sh_i - 1, 0, dh)
        x1 = clamp_i64(((r.x + r.width.to_i64) * dw + sw_i - 1) / sw_i + 1, 0, dw)
        y1 = clamp_i64(((r.y + r.height.to_i64) * dh + sh_i - 1) / sh_i + 1, 0, dh)
        ic_idx = find_decoded_icon_idx(decoded_icons, r.icon_id)
        draw_privacy_window_card!(mut rgb, dw, dh, x0, y0, x1, y1, dock_mask, ic_idx, decoded_icons)
      end
      ri -= 1
    end
    PrivacyApplied::Windows
  end
end
