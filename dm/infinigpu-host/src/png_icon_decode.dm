# InfiniGPU Host — Pure-Demantoid PNG App Icon Decoder (RFC 2083, <= 128x128 RGBA)
# Owns:    Base64 + PNG chunk parsing (IHDR/PLTE/tRNS/IDAT/IEND), zlib inflate, scanline unfiltering, RGBA expansion.
# Flow:    thumbnail_privacy -> png_icon_decode.decode_icon_png_b64 -> DecodedIcon RGBA -> card icon badge
# Failure: Fail-closed `None` on malformed base64/PNG, unsupported depth/interlace, or dimensions > 128x128.
# Debug:   Pure data module (zero FFI/I/O); test with synthetic PNGs in `tests/hw_http_state_test.dm`.

module InfiniGpuHostPngIconDecode

import std.crypto.encoding as enc
import std.io.compress as compress

pub const MAX_ICON_B64_BYTES: Int64 = 16_384
pub const MAX_ICON_IDAT_BYTES: UInt64 = 262_144_u64
pub const MAX_ICON_DIM: UInt32 = 128_u32

pub struct DecodedIcon
  width: UInt64
  height: UInt64
  rgba: Array[UInt8]
end

# ============================================================================
# Formally Verified PNG Bounds & RFC 2083 Paeth Filter Predictor
# ============================================================================

pub verified total def png_icon_dims_ok?(w: UInt32, h: UInt32) -> res: Bool
  ensures res == (w >= 1_u32 && w <= 128_u32 && h >= 1_u32 && h <= 128_u32)

  w >= 1_u32 && w <= 128_u32 && h >= 1_u32 && h <= 128_u32
end

pub verified total def png_paeth_predictor(a: UInt8, b: UInt8, c: UInt8) -> res: UInt8
  ensures res == a || res == b || res == c

  ai = a.to_i32
  bi = b.to_i32
  ci = c.to_i32
  p = ai + bi - ci
  pa = if p >= ai then p - ai else ai - p end
  pb = if p >= bi then p - bi else bi - p end
  pc = if p >= ci then p - ci else ci - p end
  if pa <= pb && pa <= pc
    a
  elsif pb <= pc
    b
  else
    c
  end
end

# ============================================================================
# PNG Chunk Walking, Scanline Unfiltering & Color Expansion
# ============================================================================

def read_be_u32(b: Bytes, off: UInt64) -> UInt32
  (b.byte_at(off).to_u32 << 24_u32) |
  (b.byte_at(off + 1_u64).to_u32 << 16_u32) |
  (b.byte_at(off + 2_u64).to_u32 << 8_u32) |
  b.byte_at(off + 3_u64).to_u32
end

def bytes_per_pixel(color_type: UInt8) -> UInt64
  if color_type == 0_u8 || color_type == 3_u8
    1_u64
  elsif color_type == 4_u8
    2_u64
  elsif color_type == 2_u8
    3_u64
  elsif color_type == 6_u8
    4_u64
  else
    0_u64
  end
end

def unfilter_scanlines(raw: Array[UInt8], w: UInt64, h: UInt64, bpp: UInt64) -> Option[Array[UInt8]]
  row_bytes = w * bpp
  stride_in = 1_u64 + row_bytes
  return None if raw.size < stride_in * h
  mut out = Array[UInt8].with_capacity(row_bytes * h)
  out.resize!(row_bytes * h)
  rb_i = row_bytes.to_i64
  bpp_i = bpp.to_i64
  for y in 0...h.to_i64
    src_row = y * stride_in.to_i64
    dst_row = y * rb_i
    ft = raw[src_row]
    return None if ft > 4_u8
    for x in 0...rb_i
      xval = raw[src_row + 1 + x]
      a: UInt8 = if x >= bpp_i then out[dst_row + x - bpp_i] else 0_u8 end
      b: UInt8 = if y > 0 then out[(y - 1) * rb_i + x] else 0_u8 end
      c: UInt8 = if x >= bpp_i && y > 0 then out[(y - 1) * rb_i + x - bpp_i] else 0_u8 end
      recon = if ft == 0_u8
        xval
      elsif ft == 1_u8
        ((xval.to_u32 + a.to_u32) & 0xFF_u32).to_u8
      elsif ft == 2_u8
        ((xval.to_u32 + b.to_u32) & 0xFF_u32).to_u8
      elsif ft == 3_u8
        avg = ((a.to_u32 + b.to_u32) >> 1_u32)
        ((xval.to_u32 + avg) & 0xFF_u32).to_u8
      else
        ((xval.to_u32 + png_paeth_predictor(a, b, c).to_u32) & 0xFF_u32).to_u8
      end
      out[dst_row + x] = recon
    end
  end
  Some(out)
end

def expand_to_rgba(
  pix: Array[UInt8],
  w: UInt64,
  h: UInt64,
  color_type: UInt8,
  plte: Array[UInt8],
  trns: Array[UInt8]
) -> Option[Array[UInt8]]
  px_count = (w * h).to_i64
  mut rgba = Array[UInt8].with_capacity(w * h * 4_u64)
  rgba.resize!(w * h * 4_u64)
  if color_type == 6_u8
    return Some(pix) if pix.size == w * h * 4_u64
    return None
  elsif color_type == 2_u8
    has_key = trns.size >= 6_u64
    kr: UInt8 = if has_key then trns[1] else 0_u8 end
    kg: UInt8 = if has_key then trns[3] else 0_u8 end
    kb: UInt8 = if has_key then trns[5] else 0_u8 end
    for i in 0...px_count
      r = pix[i * 3]; g = pix[i * 3 + 1]; b = pix[i * 3 + 2]
      a: UInt8 = if has_key && r == kr && g == kg && b == kb then 0_u8 else 255_u8 end
      rgba[i * 4] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = a
    end
    Some(rgba)
  elsif color_type == 0_u8
    has_key = trns.size >= 2_u64
    kg: UInt8 = if has_key then trns[1] else 0_u8 end
    for i in 0...px_count
      v = pix[i]
      a: UInt8 = if has_key && v == kg then 0_u8 else 255_u8 end
      rgba[i * 4] = v; rgba[i * 4 + 1] = v; rgba[i * 4 + 2] = v; rgba[i * 4 + 3] = a
    end
    Some(rgba)
  elsif color_type == 4_u8
    for i in 0...px_count
      v = pix[i * 2]; a = pix[i * 2 + 1]
      rgba[i * 4] = v; rgba[i * 4 + 1] = v; rgba[i * 4 + 2] = v; rgba[i * 4 + 3] = a
    end
    Some(rgba)
  elsif color_type == 3_u8
    return None if plte.size < 3_u64 || (plte.size % 3_u64) != 0_u64
    n_entries = (plte.size / 3_u64).to_i64
    for i in 0...px_count
      idx = pix[i].to_i64
      return None if idx >= n_entries
      rgba[i * 4]     = plte[idx * 3]
      rgba[i * 4 + 1] = plte[idx * 3 + 1]
      rgba[i * 4 + 2] = plte[idx * 3 + 2]
      rgba[i * 4 + 3] = if idx < trns.size.to_i64 then trns[idx] else 255_u8 end
    end
    Some(rgba)
  else
    None
  end
end

pub def decode_png_rgba(png: Bytes) -> Option[DecodedIcon]
  return None if png.size < 33_u64
  if png.byte_at(0_u64) != 137_u8 || png.byte_at(1_u64) != 80_u8 ||
     png.byte_at(2_u64) != 78_u8  || png.byte_at(3_u64) != 71_u8 ||
     png.byte_at(4_u64) != 13_u8  || png.byte_at(5_u64) != 10_u8 ||
     png.byte_at(6_u64) != 26_u8  || png.byte_at(7_u64) != 10_u8
    return None
  end
  mut pos: UInt64 = 8_u64
  mut got_ihdr = false
  mut w: UInt32 = 0_u32
  mut h: UInt32 = 0_u32
  mut color_type: UInt8 = 0_u8
  mut plte = Array[UInt8].new
  mut trns = Array[UInt8].new
  mut idat = Array[UInt8].new

  while pos + 12_u64 <= png.size
    clen = read_be_u32(png, pos).to_u64
    return None if clen > png.size - (pos + 12_u64)
    c0 = png.byte_at(pos + 4_u64); c1 = png.byte_at(pos + 5_u64)
    c2 = png.byte_at(pos + 6_u64); c3 = png.byte_at(pos + 7_u64)
    doff = pos + 8_u64
    if c0 == 73_u8 && c1 == 72_u8 && c2 == 68_u8 && c3 == 82_u8 # IHDR
      return None if clen != 13_u64 || got_ihdr
      w = read_be_u32(png, doff)
      h = read_be_u32(png, doff + 4_u64)
      bit_depth = png.byte_at(doff + 8_u64)
      color_type = png.byte_at(doff + 9_u64)
      comp = png.byte_at(doff + 10_u64)
      filt = png.byte_at(doff + 11_u64)
      interlace = png.byte_at(doff + 12_u64)
      return None if !png_icon_dims_ok?(w, h)
      return None if bit_depth != 8_u8 || comp != 0_u8 || filt != 0_u8 || interlace != 0_u8
      return None if bytes_per_pixel(color_type) == 0_u64
      got_ihdr = true
    elsif c0 == 80_u8 && c1 == 76_u8 && c2 == 84_u8 && c3 == 69_u8 # PLTE
      return None if clen > 768_u64 || (clen % 3_u64) != 0_u64
      plte.clear!
      for pi in 0...clen.to_i64
        plte.push!(png.byte_at(doff + pi.to_u64))
      end
    elsif c0 == 116_u8 && c1 == 82_u8 && c2 == 78_u8 && c3 == 83_u8 # tRNS
      return None if clen > 256_u64
      trns.clear!
      for ti in 0...clen.to_i64
        trns.push!(png.byte_at(doff + ti.to_u64))
      end
    elsif c0 == 73_u8 && c1 == 68_u8 && c2 == 65_u8 && c3 == 84_u8 # IDAT
      return None if !got_ihdr || idat.size + clen > MAX_ICON_IDAT_BYTES
      for di in 0...clen.to_i64
        idat.push!(png.byte_at(doff + di.to_u64))
      end
    elsif c0 == 73_u8 && c1 == 69_u8 && c2 == 78_u8 && c3 == 68_u8 # IEND
      break
    end
    pos = doff + clen + 4_u64
  end

  return None if !got_ihdr || idat.size == 0_u64
  bpp = bytes_per_pixel(color_type)
  raw_max = (h.to_u64 * (1_u64 + w.to_u64 * bpp)).to_i64
  raw = match compress.zlib_decompress(idat, raw_max)
  when Ok(v)  then v
  when Err(_) then return None
  end
  pix = match unfilter_scanlines(raw, w.to_u64, h.to_u64, bpp)
  when Some(v) then v
  when None    then return None
  end
  rgba = match expand_to_rgba(pix, w.to_u64, h.to_u64, color_type, plte, trns)
  when Some(v) then v
  when None    then return None
  end
  Some(DecodedIcon.new(width: w.to_u64, height: h.to_u64, rgba: rgba))
end

pub def decode_icon_png_b64(b64: StrView) -> Option[DecodedIcon]
  t = b64.trim
  return None if t.byte_len == 0 || t.byte_len > MAX_ICON_B64_BYTES
  raw_png = match enc.base64_decode(t)
  when Ok(v)  then v
  when Err(_) then return None
  end
  decode_png_rgba(raw_png.as_bytes)
end
