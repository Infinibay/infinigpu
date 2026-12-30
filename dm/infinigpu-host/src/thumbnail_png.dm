# InfiniGPU Host — Pure-Demantoid RAM-Only PNG Thumbnail Encoder
# Owns:    Verified downscale/zlib block math and standards-compliant `image/png` encoding with optional privacy blur.
# Flow:    control_http -> thumbnail_png.render_thumbnail_png -> HTTP `image/png` response (zero disk I/O)
# Failure: Rejects zero/oversized dimensions or truncated source buffers via `Err(reason)`.
# Debug:   Inspect live PNG output via `GET /vm/:id/thumbnail` (`X-Infinibay-Frame-Seq` / `X-Infinibay-Privacy-Applied`).

module InfiniGpuHostThumbnailPng

import std.core.checksum as checksum

pub const THUMB_MIN_DIM: UInt16 = 160_u16
pub const THUMB_MAX_DIM: UInt16 = 1280_u16
pub const THUMB_DEFAULT_W: UInt16 = 640_u16
pub const THUMB_DEFAULT_H: UInt16 = 360_u16

const ZLIB_STORED_MAX_BLOCK: UInt64 = 65_535_u64
const ADLER32_MOD: UInt32 = 65_521_u32

# ============================================================================
# Formally Verified Downscale & RFC 1950 Zlib Stored-Block Bounds Contracts
# ============================================================================

pub verified total def thumb_dim_clamp(dim: UInt16, fallback: UInt16) -> res: UInt16
  requires fallback >= 160_u16 && fallback <= 1280_u16
  ensures  res >= 160_u16 && res <= 1280_u16

  if dim == 0_u16
    fallback
  elsif dim < 160_u16
    160_u16
  elsif dim > 1280_u16
    1280_u16
  else
    dim
  end
end

pub verified total def thumb_src_coord(dst_i: UInt64, dst_dim: UInt64, src_dim: UInt64) -> res: UInt64
  requires dst_dim >= 1_u64 && dst_dim <= 1280_u64
  requires src_dim >= 1_u64 && src_dim <= 7680_u64
  requires dst_i < dst_dim
  ensures  res < src_dim

  mapped = (dst_i * src_dim) / dst_dim
  if mapped >= src_dim then src_dim - 1_u64 else mapped end
end

pub verified total def png_zlib_stored_block_count(raw_len: UInt64) -> res: UInt64
  requires raw_len <= 16_777_216_u64
  ensures  (raw_len == 0_u64 ==> res == 0_u64)
  ensures  res <= 257_u64

  mut off: UInt64 = 0_u64
  mut blocks: UInt64 = 0_u64
  while off < raw_len && blocks < 257_u64
    invariant off <= raw_len
    invariant blocks <= 257_u64
    invariant (raw_len == 0_u64 ==> blocks == 0_u64)
    decreases 257_u64 - blocks

    rem = raw_len - off
    blk = if rem > 65_535_u64 then 65_535_u64 else rem end
    off = off + blk
    blocks = blocks + 1_u64
  end
  blocks
end

# ============================================================================
# Modular PNG Pipeline Stages (Downscale -> Privacy Blur -> Zlib -> PNG Chunks)
# ============================================================================

def push_be_u32!(mut out: Array[UInt8], v: UInt32)
  out.push!(((v >> 24_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 16_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 8_u32) & 0xFF_u32).to_u8)
  out.push!((v & 0xFF_u32).to_u8)
end

def push_png_chunk!(mut out: Array[UInt8], tag0: UInt8, tag1: UInt8, tag2: UInt8, tag3: UInt8, data: Bytes)
  push_be_u32!(mut out, data.size.to_u32)
  mut crc_buf = Array[UInt8].with_capacity(4_u64 + data.size)
  crc_buf.push!(tag0); crc_buf.push!(tag1); crc_buf.push!(tag2); crc_buf.push!(tag3)
  for i in 0...data.size.to_i64
    crc_buf.push!(data.byte_at(i.to_u64))
  end
  crc = checksum.crc32_ieee(crc_buf.as_bytes)
  for j in 0...crc_buf.size.to_i64
    out.push!(crc_buf[j])
  end
  push_be_u32!(mut out, crc)
end

def downscale_to_rgb24(
  src_pixels: Bytes,
  src_w: UInt16,
  src_h: UInt16,
  is_rgba: Bool,
  dw: UInt16,
  dh: UInt16
) -> Array[UInt8]
  dw_u64 = dw.to_u64
  dh_u64 = dh.to_u64
  sw_u64 = src_w.to_u64
  sh_u64 = src_h.to_u64
  rgb_len = dw_u64 * dh_u64 * 3_u64
  mut rgb = Array[UInt8].with_capacity(rgb_len)
  rgb.resize!(rgb_len)
  for y_i in 0...dh.to_i64
    y = y_i.to_u64
    sy = thumb_src_coord(y, dh_u64, sh_u64)
    for x_i in 0...dw.to_i64
      x = x_i.to_u64
      sx = thumb_src_coord(x, dw_u64, sw_u64)
      soff = (sy * sw_u64 + sx) * 4_u64
      doff = ((y * dw_u64 + x) * 3_u64).to_i64
      b0 = src_pixels.byte_at(soff)
      b1 = src_pixels.byte_at(soff + 1_u64)
      b2 = src_pixels.byte_at(soff + 2_u64)
      if is_rgba
        rgb[doff] = b0; rgb[doff + 1] = b1; rgb[doff + 2] = b2
      else
        rgb[doff] = b2; rgb[doff + 1] = b1; rgb[doff + 2] = b0
      end
    end
  end
  rgb
end

def apply_privacy_box_blur!(mut rgb: Array[UInt8], dw: UInt16, dh: UInt16)
  return if dw < 4_u16 || dh < 4_u16
  dw_u64 = dw.to_u64
  for by_i in 0...dh.to_i64
    by = by_i.to_u64
    for bx_i in 1...(dw.to_i64 - 1)
      bx = bx_i.to_u64
      p0 = ((by * dw_u64 + (bx - 1_u64)) * 3_u64).to_i64
      p1 = ((by * dw_u64 + bx) * 3_u64).to_i64
      p2 = ((by * dw_u64 + (bx + 1_u64)) * 3_u64).to_i64
      rgb[p1]     = ((rgb[p0].to_u32     + rgb[p1].to_u32     + rgb[p2].to_u32)     / 3_u32).to_u8
      rgb[p1 + 1] = ((rgb[p0 + 1].to_u32 + rgb[p1 + 1].to_u32 + rgb[p2 + 1].to_u32) / 3_u32).to_u8
      rgb[p1 + 2] = ((rgb[p0 + 2].to_u32 + rgb[p1 + 2].to_u32 + rgb[p2 + 2].to_u32) / 3_u32).to_u8
    end
  end
end

def encode_zlib_stored_scanlines(rgb: Array[UInt8], dw: UInt16, dh: UInt16) -> Array[UInt8]
  dw_u64 = dw.to_u64
  dh_u64 = dh.to_u64
  row_stride = 1_u64 + dw_u64 * 3_u64
  raw_len = row_stride * dh_u64
  mut raw = Array[UInt8].with_capacity(raw_len)
  mut s1: UInt32 = 1_u32
  mut s2: UInt32 = 0_u32
  row_rgb_bytes = (dw_u64 * 3_u64).to_i64
  for ry_i in 0...dh.to_i64
    raw.push!(0_u8) # PNG filter type 0 (None)
    s2 = (s2 + s1) % ADLER32_MOD
    row_base = (ry_i.to_u64 * dw_u64 * 3_u64).to_i64
    for rx in 0...row_rgb_bytes
      v = rgb[row_base + rx]
      raw.push!(v)
      s1 = (s1 + v.to_u32) % ADLER32_MOD
      s2 = (s2 + s1) % ADLER32_MOD
    end
  end
  adler = (s2 << 16_u32) | s1

  mut zstream = Array[UInt8].with_capacity(raw_len + 64_u64)
  zstream.push!(0x78_u8) # CMF: deflate, 32K window
  zstream.push!(0x01_u8) # FLG: valid FCHECK
  mut off: Size = 0_u64
  while off < raw.size
    rem = raw.size - off
    blk = if rem > ZLIB_STORED_MAX_BLOCK then ZLIB_STORED_MAX_BLOCK else rem end
    zstream.push!(if off + blk >= raw.size then 1_u8 else 0_u8 end)
    blen = blk.to_u16
    nlen = blen ^ 0xFFFF_u16
    zstream.push!((blen & 0xFF_u16).to_u8)
    zstream.push!(((blen >> 8_u16) & 0xFF_u16).to_u8)
    zstream.push!((nlen & 0xFF_u16).to_u8)
    zstream.push!(((nlen >> 8_u16) & 0xFF_u16).to_u8)
    for bi in 0...blk.to_i64
      zstream.push!(raw[off.to_i64 + bi])
    end
    off += blk
  end
  push_be_u32!(mut zstream, adler)
  zstream
end

# Encodes BGRA/RGBA source pixels into a downscaled `image/png` thumbnail (`160..=1280`),
# optionally applying a horizontal privacy box blur across the frame (`full_blur = true`).
pub def render_thumbnail_png(
  src_pixels: Bytes,
  src_w: UInt16,
  src_h: UInt16,
  is_rgba: Bool,
  req_w: UInt16,
  req_h: UInt16,
  full_blur: Bool
) -> Result[Array[UInt8], String]
  return Err("invalid source dimensions") if src_w == 0_u16 || src_h == 0_u16 || src_w > 7680_u16 || src_h > 4320_u16
  expected_src = src_w.to_u64 * src_h.to_u64 * 4_u64
  return Err("source buffer too small") if src_pixels.size < expected_src

  dw = thumb_dim_clamp(req_w, THUMB_DEFAULT_W)
  dh = thumb_dim_clamp(req_h, THUMB_DEFAULT_H)
  mut rgb = downscale_to_rgb24(src_pixels, src_w, src_h, is_rgba, dw, dh)
  if full_blur
    apply_privacy_box_blur!(mut rgb, dw, dh)
  end
  zstream = encode_zlib_stored_scanlines(rgb, dw, dh)

  mut png = Array[UInt8].with_capacity(zstream.size + 128_u64)
  png.push!(137_u8); png.push!(80_u8); png.push!(78_u8); png.push!(71_u8)
  png.push!(13_u8); png.push!(10_u8); png.push!(26_u8); png.push!(10_u8)
  mut ihdr = Array[UInt8].with_capacity(13_u64)
  push_be_u32!(mut ihdr, dw.to_u32)
  push_be_u32!(mut ihdr, dh.to_u32)
  ihdr.push!(8_u8); ihdr.push!(2_u8); ihdr.push!(0_u8); ihdr.push!(0_u8); ihdr.push!(0_u8)
  push_png_chunk!(mut png, 73_u8, 72_u8, 68_u8, 82_u8, ihdr.as_bytes) # IHDR
  push_png_chunk!(mut png, 73_u8, 68_u8, 65_u8, 84_u8, zstream.as_bytes) # IDAT
  empty_iend = Array[UInt8].new
  push_png_chunk!(mut png, 73_u8, 69_u8, 78_u8, 68_u8, empty_iend.as_bytes) # IEND
  Ok(png)
end
