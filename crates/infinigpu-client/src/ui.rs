//! Lightweight software 2D rendering primitives and 5x7 ASCII bitmap font
//! for `softbuffer` (`0x00RRGGBB`) pixel buffers. Zero external dependencies.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    pub fn contains(&self, px: f64, py: f64) -> bool {
        px >= self.x as f64
            && px < (self.x + self.w) as f64
            && py >= self.y as f64
            && py < (self.y + self.h) as f64
    }
}

#[inline]
pub fn blend_pixel(dst: u32, src: u32, alpha: u8) -> u32 {
    if alpha == 255 {
        return src & 0x00FF_FFFF;
    }
    if alpha == 0 {
        return dst;
    }
    let a = alpha as u32;
    let inv = 255 - a;
    let sr = (src >> 16) & 0xFF;
    let sg = (src >> 8) & 0xFF;
    let sb = src & 0xFF;
    let dr = (dst >> 16) & 0xFF;
    let dg = (dst >> 8) & 0xFF;
    let db = dst & 0xFF;
    let r = (sr * a + dr * inv) / 255;
    let g = (sg * a + dg * inv) / 255;
    let b = (sb * a + db * inv) / 255;
    (r << 16) | (g << 8) | b
}

pub fn fill_rect(buf: &mut [u32], bw: usize, bh: usize, rect: Rect, color: u32) {
    fill_rect_alpha(buf, bw, bh, rect, color, 255);
}

pub fn fill_rect_alpha(buf: &mut [u32], bw: usize, bh: usize, rect: Rect, color: u32, alpha: u8) {
    if rect.w <= 0 || rect.h <= 0 || bw == 0 || bh == 0 {
        return;
    }
    let x0 = rect.x.max(0) as usize;
    let y0 = rect.y.max(0) as usize;
    let x1 = (rect.x + rect.w).min(bw as i32).max(0) as usize;
    let y1 = (rect.y + rect.h).min(bh as i32).max(0) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let c = color & 0x00FF_FFFF;
    for y in y0..y1 {
        let row = y * bw;
        if alpha == 255 {
            buf[row + x0..row + x1].fill(c);
        } else {
            for x in x0..x1 {
                let idx = row + x;
                buf[idx] = blend_pixel(buf[idx], c, alpha);
            }
        }
    }
}

pub fn fill_rounded_rect(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    rect: Rect,
    radius: i32,
    color: u32,
) {
    fill_rounded_rect_alpha(buf, bw, bh, rect, radius, color, 255);
}

pub fn fill_rounded_rect_alpha(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    rect: Rect,
    radius: i32,
    color: u32,
    alpha: u8,
) {
    if rect.w <= 0 || rect.h <= 0 || bw == 0 || bh == 0 {
        return;
    }
    let r = radius.min(rect.w / 2).min(rect.h / 2).max(0);
    if r == 0 {
        fill_rect_alpha(buf, bw, bh, rect, color, alpha);
        return;
    }
    let x0 = rect.x.max(0);
    let y0 = rect.y.max(0);
    let x1 = (rect.x + rect.w).min(bw as i32);
    let y1 = (rect.y + rect.h).min(bh as i32);
    let r2 = r * r;
    let c = color & 0x00FF_FFFF;

    for y in y0..y1 {
        let dy = if y < rect.y + r {
            (rect.y + r) - y - 1
        } else if y >= rect.y + rect.h - r {
            y - (rect.y + rect.h - r)
        } else {
            0
        };
        let row = (y as usize) * bw;
        for x in x0..x1 {
            let dx = if x < rect.x + r {
                (rect.x + r) - x - 1
            } else if x >= rect.x + rect.w - r {
                x - (rect.x + rect.w - r)
            } else {
                0
            };
            if dx * dx + dy * dy <= r2 {
                let idx = row + x as usize;
                buf[idx] = blend_pixel(buf[idx], c, alpha);
            }
        }
    }
}

pub fn stroke_rect(buf: &mut [u32], bw: usize, bh: usize, rect: Rect, color: u32) {
    if rect.w <= 0 || rect.h <= 0 {
        return;
    }
    fill_rect(buf, bw, bh, Rect::new(rect.x, rect.y, rect.w, 1), color);
    fill_rect(
        buf,
        bw,
        bh,
        Rect::new(rect.x, rect.y + rect.h - 1, rect.w, 1),
        color,
    );
    fill_rect(buf, bw, bh, Rect::new(rect.x, rect.y, 1, rect.h), color);
    fill_rect(
        buf,
        bw,
        bh,
        Rect::new(rect.x + rect.w - 1, rect.y, 1, rect.h),
        color,
    );
}

/// Measures text width and height in pixels for the built-in 5x7 bitmap font.
pub fn measure_text(text: &str, scale: i32) -> (i32, i32) {
    let s = scale.max(1);
    let count = text.chars().count() as i32;
    if count == 0 {
        return (0, 7 * s);
    }
    ((count * 6 - 1) * s, 7 * s)
}

/// Draws ASCII text using a crisp 5x7 bitmap font scaled by `scale`.
#[allow(clippy::too_many_arguments)]
pub fn draw_text(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    x: i32,
    y: i32,
    text: &str,
    color: u32,
    scale: i32,
) {
    let s = scale.max(1);
    let c = color & 0x00FF_FFFF;
    let mut cx = x;
    for ch in text.chars() {
        let glyph = glyph_5x7(ch);
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits >> (4 - col)) & 1 != 0 {
                    let px = cx + col * s;
                    let py = y + (row_idx as i32) * s;
                    fill_rect(buf, bw, bh, Rect::new(px, py, s, s), c);
                }
            }
        }
        cx += 6 * s;
    }
}

/// Draws text clipped to `max_width` pixels (adding `..` if truncated).
#[allow(clippy::too_many_arguments)]
pub fn draw_text_clipped(
    buf: &mut [u32],
    bw: usize,
    bh: usize,
    x: i32,
    y: i32,
    text: &str,
    color: u32,
    scale: i32,
    max_width: i32,
) {
    let s = scale.max(1);
    let max_chars = ((max_width + s) / (6 * s)).max(0) as usize;
    if text.chars().count() <= max_chars {
        draw_text(buf, bw, bh, x, y, text, color, s);
    } else if max_chars >= 3 {
        let mut s_trunc: String = text.chars().take(max_chars - 2).collect();
        s_trunc.push_str("..");
        draw_text(buf, bw, bh, x, y, &s_trunc, color, s);
    } else if max_chars > 0 {
        let s_trunc: String = text.chars().take(max_chars).collect();
        draw_text(buf, bw, bh, x, y, &s_trunc, color, s);
    }
}

/// 5x7 bitmap glyphs for printable ASCII (`0x20..=0x7E`).
/// Each byte encodes 5 horizontal pixels in bits 4..0 (MSB = left).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        '\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        _ => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_contains_and_blend_pixel_edges() {
        let r = Rect::new(10, 20, 30, 40);
        assert!(r.contains(10.0, 20.0));
        assert!(r.contains(39.9, 59.9));
        assert!(!r.contains(9.9, 20.0));
        assert!(!r.contains(40.0, 20.0));
        assert!(!r.contains(10.0, 60.0));

        assert_eq!(blend_pixel(0x0011_2233, 0xFFAA_BBCC, 255), 0x00AA_BBCC);
        assert_eq!(blend_pixel(0x0011_2233, 0x00AA_BBCC, 0), 0x0011_2233);
        let mid = blend_pixel(0x0000_0000, 0x00FF_FF00, 128);
        assert_eq!((mid >> 16) & 0xFF, 128);
        assert_eq!((mid >> 8) & 0xFF, 128);
        assert_eq!(mid & 0xFF, 0);
    }

    #[test]
    fn fill_stroke_rounded_and_text_primitives_clip_safely() {
        let (bw, bh) = (64, 32);
        let mut buf = vec![0u32; bw * bh];

        // Out-of-bounds / negative rects clip safely without panicking
        fill_rect(&mut buf, bw, bh, Rect::new(-5, -5, 10, 10), 0x00FF_0000);
        assert_eq!(buf[0], 0x00FF_0000);
        assert_eq!(buf[4 * bw + 4], 0x00FF_0000);
        assert_eq!(buf[5 * bw + 5], 0);

        // Zero-sized rect is a no-op
        fill_rect(&mut buf, bw, bh, Rect::new(0, 0, 0, 10), 0x0000_FF00);
        assert_eq!(buf[0], 0x00FF_0000);

        // Rounded rect leaves extreme corner pixel untouched while filling center
        buf.fill(0);
        fill_rounded_rect(&mut buf, bw, bh, Rect::new(10, 4, 20, 20), 6, 0x0012_3456);
        assert_eq!(buf[4 * bw + 10], 0); // top-left rounded corner clipped
        assert_eq!(buf[14 * bw + 20], 0x0012_3456); // center filled

        // Stroke rect draws border only
        buf.fill(0);
        stroke_rect(&mut buf, bw, bh, Rect::new(2, 2, 6, 6), 0x00AA_BBCC);
        assert_eq!(buf[2 * bw + 2], 0x00AA_BBCC);
        assert_eq!(buf[7 * bw + 7], 0x00AA_BBCC);
        assert_eq!(buf[4 * bw + 4], 0);

        // Text measurement & drawing + clipping
        assert_eq!(measure_text("", 1), (0, 7));
        assert_eq!(measure_text("A", 2), (10, 14));
        assert_eq!(measure_text("AB", 1), (11, 7));

        buf.fill(0);
        draw_text(&mut buf, bw, bh, 0, 0, "Hi!", 0x00FF_FFFF, 1);
        assert!(buf.iter().any(|&px| px == 0x00FF_FFFF));

        buf.fill(0);
        draw_text_clipped(&mut buf, bw, bh, 0, 0, "VeryLongLabelText", 0x0000_FF00, 1, 24);
        assert!(buf.iter().any(|&px| px == 0x0000_FF00));
        // Tiny max_width (1 char) and zero max_width never panic
        draw_text_clipped(&mut buf, bw, bh, 0, 0, "Hello", 0x0000_FF00, 1, 6);
        draw_text_clipped(&mut buf, bw, bh, 0, 0, "Hello", 0x0000_FF00, 1, 0);

        // Printable ASCII + non-ASCII fallback glyph
        for ch in ' '..='~' {
            let _ = glyph_5x7(ch);
        }
        assert_eq!(glyph_5x7('🚀'), glyph_5x7('\u{FFFD}'));
    }
}
