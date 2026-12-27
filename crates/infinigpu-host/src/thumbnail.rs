//! Zero-disk, RAM-only VM thumbnail renderer with server-side privacy blur.
//!
//! Captures frames from an active `ExternalFrameSlot` or directly from Hyperion's
//! double-buffered `HFB0` shared-memory framebuffer (`/dev/shm/hyperion/<vm_id>.fb`) with
//! zero guest VM-exits and zero disk writes, downscales to a dashboard card thumbnail
//! (default `640x360`), applies server-side privacy blur over application windows using
//! HyperBus window geometry (failing closed to full-frame blur when geometry is missing,
//! unreliable, or superseded by an HPRS 3D surface), and caches the encoded JPEG/WebP
//! bytes in a bounded in-RAM table.

use crate::nvenc_encoder::{ExternalFrameSlot, FramePixelFormat};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ColorType, ImageEncoder};
use serde::{Deserialize, Serialize};
use sha1::{Digest, Sha1};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_THUMB_WIDTH: u16 = 640;
pub const DEFAULT_THUMB_HEIGHT: u16 = 360;
pub const MIN_THUMB_DIM: u16 = 160;
pub const MAX_THUMB_DIM: u16 = 1280;
pub const DEFAULT_JPEG_QUALITY: u8 = 78;
pub const DEFAULT_CACHE_TTL_SECS: u64 = 25;
pub const MAX_CACHED_THUMBNAILS: usize = 256;

/// Requested server-side privacy policy for a VM preview thumbnail.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrivacyMode {
    /// Blur application windows while keeping the desktop wallpaper and taskbar crisp.
    /// Automatically fails closed to full-frame blur when window geometry is unavailable
    /// or marked unreliable.
    #[default]
    Windows,
    /// Blur the entire thumbnail unconditionally.
    Full,
    /// Do not apply blur (explicitly authorized callers only).
    None,
}

/// Actual privacy transformation applied to the returned thumbnail bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrivacyApplied {
    Windows,
    Full,
    FullFallback,
    None,
}

impl PrivacyApplied {
    pub const fn as_header_value(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::Full => "full",
            Self::FullFallback => "full_fallback",
            Self::None => "none",
        }
    }
}

/// Output image encoding for thumbnails.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThumbnailFormat {
    #[default]
    Jpeg,
    Webp,
}

impl ThumbnailFormat {
    pub const fn content_type(self) -> &'static str {
        match self {
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
        }
    }
}

/// Semantic window role matching `agent/src/hyperbus/window_geometry.rs`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowKind {
    #[default]
    App,
    Dock,
    Desktop,
    Unknown,
}

/// Top-level window bounding box in guest display coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub kind: WindowKind,
    #[serde(default)]
    pub icon_id: Option<String>,
}

/// Window geometry snapshot supplied by the backend from HyperBus introspection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowGeometryInput {
    pub screen_width: u32,
    pub screen_height: u32,
    pub reliable: bool,
    #[serde(default)]
    pub rects: Vec<WindowRect>,
    /// Deduplicated `icon_id -> base64(32x32 RGBA PNG)` app icon map from guest agent.
    #[serde(default)]
    pub icons: HashMap<String, String>,
}

/// Request payload for `POST /vm/:id/thumbnail` (all fields optional with safe defaults).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ThumbnailRequest {
    /// Optional explicit Hyperion `HFB0` SHM path (validated against allowed prefixes).
    #[serde(default)]
    pub shm_path: Option<String>,
    #[serde(default)]
    pub width: Option<u16>,
    #[serde(default)]
    pub height: Option<u16>,
    #[serde(default)]
    pub format: Option<ThumbnailFormat>,
    #[serde(default)]
    pub quality: Option<u8>,
    #[serde(default)]
    pub privacy_mode: Option<PrivacyMode>,
    #[serde(default)]
    pub windows: Option<WindowGeometryInput>,
    #[serde(default)]
    pub force_refresh: Option<bool>,
}

/// Rendered thumbnail stored in RAM and served over HTTP.
#[derive(Debug, Clone)]
pub struct RenderedThumbnail {
    pub bytes: Arc<Vec<u8>>,
    pub format: ThumbnailFormat,
    pub width: u16,
    pub height: u16,
    pub frame_seq: u64,
    pub etag: String,
    pub privacy_applied: PrivacyApplied,
    pub captured_at_ms: u64,
    pub cache_hit: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    vm_id: String,
    width: u16,
    height: u16,
    format: ThumbnailFormat,
    quality: u8,
    privacy_mode: PrivacyMode,
    geometry_digest: [u8; 20],
}

#[derive(Debug, Clone)]
struct CacheEntry {
    thumbnail: RenderedThumbnail,
    stored_at: Instant,
    last_accessed: Instant,
}

/// Bounded in-RAM thumbnail cache preventing redundant downscale/blur/encode work
/// when multiple dashboard viewers poll the same VM.
pub struct ThumbnailCache {
    ttl: Duration,
    max_entries: usize,
    entries: Mutex<HashMap<CacheKey, CacheEntry>>,
}

impl Default for ThumbnailCache {
    fn default() -> Self {
        Self::from_env()
    }
}

impl ThumbnailCache {
    pub fn new(ttl: Duration, max_entries: usize) -> Self {
        Self {
            ttl,
            max_entries: max_entries.max(1),
            entries: Mutex::new(HashMap::new()),
        }
    }

    pub fn from_env() -> Self {
        let ttl_secs = std::env::var("INFINIGPU_THUMBNAIL_TTL_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .map(|s| s.clamp(2, 300))
            .unwrap_or(DEFAULT_CACHE_TTL_SECS);
        Self::new(Duration::from_secs(ttl_secs), MAX_CACHED_THUMBNAILS)
    }

    fn get_fresh(&self, key: &CacheKey, now: Instant) -> Option<RenderedThumbnail> {
        let mut map = self.entries.lock().ok()?;
        let entry = map.get_mut(key)?;
        if now.duration_since(entry.stored_at) > self.ttl {
            return None;
        }
        entry.last_accessed = now;
        let mut thumb = entry.thumbnail.clone();
        thumb.cache_hit = true;
        Some(thumb)
    }

    /// Returns the last cached `frame_seq` for `key` (even if TTL expired) so we can
    /// skip pixel copy/re-encode when the framebuffer sequence number has not changed.
    fn peek_entry(&self, key: &CacheKey) -> Option<RenderedThumbnail> {
        let map = self.entries.lock().ok()?;
        map.get(key).map(|e| e.thumbnail.clone())
    }

    fn touch(&self, key: &CacheKey, now: Instant) -> Option<RenderedThumbnail> {
        let mut map = self.entries.lock().ok()?;
        let entry = map.get_mut(key)?;
        entry.stored_at = now;
        entry.last_accessed = now;
        let mut thumb = entry.thumbnail.clone();
        thumb.cache_hit = true;
        Some(thumb)
    }

    fn insert(&self, key: CacheKey, thumbnail: RenderedThumbnail, now: Instant) {
        let Ok(mut map) = self.entries.lock() else {
            return;
        };
        if !map.contains_key(&key) && map.len() >= self.max_entries {
            if let Some(evict_key) = map
                .iter()
                .min_by_key(|(_, v)| v.last_accessed)
                .map(|(k, _)| k.clone())
            {
                map.remove(&evict_key);
            }
        }
        map.insert(
            key,
            CacheEntry {
                thumbnail,
                stored_at: now,
                last_accessed: now,
            },
        );
    }

    pub fn invalidate_vm(&self, vm_id: &str) {
        if let Ok(mut map) = self.entries.lock() {
            map.retain(|k, _| k.vm_id != vm_id);
        }
    }

    pub fn len(&self) -> usize {
        self.entries.lock().map(|m| m.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn hash_geometry(windows: Option<&WindowGeometryInput>) -> [u8; 20] {
    let mut hasher = Sha1::new();
    match windows {
        None => hasher.update([0u8]),
        Some(w) => {
            hasher.update([1u8, u8::from(w.reliable)]);
            hasher.update(w.screen_width.to_le_bytes());
            hasher.update(w.screen_height.to_le_bytes());
            for r in &w.rects {
                hasher.update(r.x.to_le_bytes());
                hasher.update(r.y.to_le_bytes());
                hasher.update(r.width.to_le_bytes());
                hasher.update(r.height.to_le_bytes());
                hasher.update([r.kind as u8]);
                if let Some(ref id) = r.icon_id {
                    hasher.update(id.as_bytes());
                    if let Some(b64) = w.icons.get(id) {
                        hasher.update((b64.len() as u32).to_le_bytes());
                        hasher.update(&b64.as_bytes()[..b64.len().min(64)]);
                    }
                }
            }
        }
    }
    hasher.finalize().into()
}

fn compute_etag(
    vm_id: &str,
    frame_seq: u64,
    format: ThumbnailFormat,
    privacy: PrivacyApplied,
    image_bytes: &[u8],
) -> String {
    let mut hasher = Sha1::new();
    hasher.update(vm_id.as_bytes());
    hasher.update(frame_seq.to_le_bytes());
    hasher.update([format as u8, privacy as u8]);
    hasher.update(image_bytes);
    let digest = hasher.finalize();
    format!(
        "\"thumb-{}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}\"",
        frame_seq,
        digest[0],
        digest[1],
        digest[2],
        digest[3],
        digest[4],
        digest[5],
        digest[6],
        digest[7]
    )
}

/// Compute aspect-preserving destination dimensions bounded within `(max_w, max_h)`.
pub fn fit_dimensions(src_w: u16, src_h: u16, max_w: u16, max_h: u16) -> (u16, u16) {
    if src_w == 0 || src_h == 0 {
        return (DEFAULT_THUMB_WIDTH, DEFAULT_THUMB_HEIGHT);
    }
    let mw = max_w.clamp(MIN_THUMB_DIM, MAX_THUMB_DIM) as u32;
    let mh = max_h.clamp(MIN_THUMB_DIM, MAX_THUMB_DIM) as u32;
    let sw = src_w as u32;
    let sh = src_h as u32;

    if sw <= mw && sh <= mh {
        return (src_w, src_h);
    }

    // Scale to fit inside (mw, mh) while preserving aspect ratio.
    let by_w_h = (sh * mw).div_ceil(sw);
    if by_w_h <= mh {
        (mw as u16, by_w_h.max(1) as u16)
    } else {
        let by_h_w = (sw * mh).div_ceil(sh);
        (by_h_w.max(1) as u16, mh as u16)
    }
}

/// Box-area downscale from packed 32-bit BGRA/RGBA into tightly packed 24-bit RGB.
pub fn downscale_to_rgb(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    format: FramePixelFormat,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>, String> {
    let expected = src_w
        .checked_mul(src_h)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "source frame size overflow".to_string())?;
    if src.len() < expected || src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(format!(
            "invalid source frame buffer (len={}, expected>={}, {}x{} -> {}x{})",
            src.len(),
            expected,
            src_w,
            src_h,
            dst_w,
            dst_h
        ));
    }

    let mut dst = vec![0u8; dst_w * dst_h * 3];
    let (r_off, g_off, b_off) = match format {
        FramePixelFormat::Bgra => (2usize, 1usize, 0usize),
        FramePixelFormat::Rgba => (0usize, 1usize, 2usize),
    };

    for dy in 0..dst_h {
        let sy0 = dy * src_h / dst_h;
        let sy1 = ((dy + 1) * src_h / dst_h).max(sy0 + 1).min(src_h);
        for dx in 0..dst_w {
            let sx0 = dx * src_w / dst_w;
            let sx1 = ((dx + 1) * src_w / dst_w).max(sx0 + 1).min(src_w);

            let mut r_sum: u32 = 0;
            let mut g_sum: u32 = 0;
            let mut b_sum: u32 = 0;
            let mut count: u32 = 0;

            for sy in sy0..sy1 {
                let row_base = sy * src_w * 4;
                for sx in sx0..sx1 {
                    let off = row_base + sx * 4;
                    r_sum += src[off + r_off] as u32;
                    g_sum += src[off + g_off] as u32;
                    b_sum += src[off + b_off] as u32;
                    count += 1;
                }
            }

            let out_off = (dy * dst_w + dx) * 3;
            dst[out_off] = (r_sum / count) as u8;
            dst[out_off + 1] = (g_sum / count) as u8;
            dst[out_off + 2] = (b_sum / count) as u8;
        }
    }

    Ok(dst)
}

/// Build the per-pixel blur mask in thumbnail space (`dst_w * dst_h`) and return
/// `(PrivacyApplied, Option<Vec<u8>>)`. `None` mask means either no blur (`None`) or
/// unconditional full-frame blur (`Full` / `FullFallback`).
fn resolve_privacy_mask(
    privacy_mode: PrivacyMode,
    windows: Option<&WindowGeometryInput>,
    hprs_active: bool,
    dst_w: usize,
    dst_h: usize,
) -> (PrivacyApplied, Option<Vec<u8>>) {
    match privacy_mode {
        PrivacyMode::None => (PrivacyApplied::None, None),
        PrivacyMode::Full => (PrivacyApplied::Full, None),
        PrivacyMode::Windows => {
            if hprs_active {
                // Fullscreen 3D/HPRS surface owns the display; fail closed to full blur.
                return (PrivacyApplied::FullFallback, None);
            }
            let Some(geo) = windows else {
                return (PrivacyApplied::FullFallback, None);
            };
            if !geo.reliable || geo.screen_width == 0 || geo.screen_height == 0 {
                return (PrivacyApplied::FullFallback, None);
            }

            let mut mask = vec![0u8; dst_w * dst_h];
            let sw = geo.screen_width as i64;
            let sh = geo.screen_height as i64;
            let dw = dst_w as i64;
            let dh = dst_h as i64;
            // Safety padding so text near window borders never leaks unblurred.
            const PAD_PX: i64 = 2;

            // Pass 1: mark every application / unknown window for blurring.
            for rect in &geo.rects {
                if !matches!(rect.kind, WindowKind::App | WindowKind::Unknown) {
                    continue;
                }
                if rect.width == 0 || rect.height == 0 {
                    continue;
                }
                let x0 = ((rect.x as i64 * dw) / sw - PAD_PX).clamp(0, dw) as usize;
                let y0 = ((rect.y as i64 * dh) / sh - PAD_PX).clamp(0, dh) as usize;
                let x1 = (((rect.x as i64 + rect.width as i64) * dw + sw - 1) / sw + PAD_PX)
                    .clamp(0, dw) as usize;
                let y1 = (((rect.y as i64 + rect.height as i64) * dh + sh - 1) / sh + PAD_PX)
                    .clamp(0, dh) as usize;
                for y in y0..y1 {
                    let row = &mut mask[y * dst_w..(y + 1) * dst_w];
                    for cell in &mut row[x0..x1] {
                        *cell = 1;
                    }
                }
            }

            // Pass 2: carve out docks / taskbars so the taskbar stays crisp even when a
            // maximized window touches or sits behind it.
            for rect in &geo.rects {
                if rect.kind != WindowKind::Dock || rect.width == 0 || rect.height == 0 {
                    continue;
                }
                let x0 = ((rect.x as i64 * dw) / sw).clamp(0, dw) as usize;
                let y0 = ((rect.y as i64 * dh) / sh).clamp(0, dh) as usize;
                let x1 = (((rect.x as i64 + rect.width as i64) * dw + sw - 1) / sw)
                    .clamp(0, dw) as usize;
                let y1 = (((rect.y as i64 + rect.height as i64) * dh + sh - 1) / sh)
                    .clamp(0, dh) as usize;
                for y in y0..y1 {
                    let row = &mut mask[y * dst_w..(y + 1) * dst_w];
                    for cell in &mut row[x0..x1] {
                        *cell = 0;
                    }
                }
            }

            (PrivacyApplied::Windows, Some(mask))
        }
    }
}

/// Single separable box blur pass (horizontal then vertical) over an RGB buffer using
/// O(1)-per-pixel sliding window accumulators.
fn box_blur_pass_rgb(src: &[u8], tmp: &mut [u8], dst: &mut [u8], w: usize, h: usize, radius: usize) {
    let rad = radius.max(1);
    let win = (rad * 2 + 1) as u32;

    // Horizontal pass: src -> tmp
    for y in 0..h {
        let row_off = y * w * 3;
        let first_r = src[row_off] as u32;
        let first_g = src[row_off + 1] as u32;
        let first_b = src[row_off + 2] as u32;

        let mut r_acc = first_r * (rad as u32 + 1);
        let mut g_acc = first_g * (rad as u32 + 1);
        let mut b_acc = first_b * (rad as u32 + 1);

        for i in 1..=rad {
            let sx = i.min(w - 1);
            let o = row_off + sx * 3;
            r_acc += src[o] as u32;
            g_acc += src[o + 1] as u32;
            b_acc += src[o + 2] as u32;
        }

        for x in 0..w {
            let out = row_off + x * 3;
            tmp[out] = (r_acc / win) as u8;
            tmp[out + 1] = (g_acc / win) as u8;
            tmp[out + 2] = (b_acc / win) as u8;

            let add_x = (x + rad + 1).min(w - 1);
            let sub_x = x.saturating_sub(rad);
            let ao = row_off + add_x * 3;
            let so = row_off + sub_x * 3;
            r_acc = r_acc + src[ao] as u32 - src[so] as u32;
            g_acc = g_acc + src[ao + 1] as u32 - src[so + 1] as u32;
            b_acc = b_acc + src[ao + 2] as u32 - src[so + 2] as u32;
        }
    }

    // Vertical pass: tmp -> dst
    let stride = w * 3;
    for x in 0..w {
        let col_off = x * 3;
        let first_r = tmp[col_off] as u32;
        let first_g = tmp[col_off + 1] as u32;
        let first_b = tmp[col_off + 2] as u32;

        let mut r_acc = first_r * (rad as u32 + 1);
        let mut g_acc = first_g * (rad as u32 + 1);
        let mut b_acc = first_b * (rad as u32 + 1);

        for i in 1..=rad {
            let sy = i.min(h - 1);
            let o = sy * stride + col_off;
            r_acc += tmp[o] as u32;
            g_acc += tmp[o + 1] as u32;
            b_acc += tmp[o + 2] as u32;
        }

        for y in 0..h {
            let out = y * stride + col_off;
            dst[out] = (r_acc / win) as u8;
            dst[out + 1] = (g_acc / win) as u8;
            dst[out + 2] = (b_acc / win) as u8;

            let add_y = (y + rad + 1).min(h - 1);
            let sub_y = y.saturating_sub(rad);
            let ao = add_y * stride + col_off;
            let so = sub_y * stride + col_off;
            r_acc = r_acc + tmp[ao] as u32 - tmp[so] as u32;
            g_acc = g_acc + tmp[ao + 1] as u32 - tmp[so + 1] as u32;
            b_acc = b_acc + tmp[ao + 2] as u32 - tmp[so + 2] as u32;
        }
    }
}

/// Decoded `32x32` (or bounded `<= 64x64`) RGBA application icon ready for compositing.
struct DecodedIcon {
    width: usize,
    height: usize,
    rgba: Vec<u8>,
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() || bytes.len() > 8192 || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Some(out)
}

fn decode_icon_png_b64(b64: &str) -> Option<DecodedIcon> {
    let png = decode_base64(b64.trim())?;
    let img = image::load_from_memory_with_format(&png, image::ImageFormat::Png).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 || w > 64 || h > 64 {
        return None;
    }
    Some(DecodedIcon {
        width: w as usize,
        height: h as usize,
        rgba: rgba.into_raw(),
    })
}

/// Paint a clean, zero-leak Harbor-styled frosted privacy window card over `[x0..x1, y0..y1]`.
/// Uses only the single average RGB color of the occluded region (zero spatial detail survives),
/// blended into a sleek dark frosted glass panel with rounded corners, a crisp translucent
/// border, subtle titlebar chrome, and (when provided by the guest agent) the real application
/// icon centered inside a soft frosted badge.
#[allow(clippy::too_many_arguments)]
fn draw_privacy_window_card(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    dock_mask: &[u8],
    app_icon: Option<&DecodedIcon>,
) {
    let rw = x1.saturating_sub(x0);
    let rh = y1.saturating_sub(y0);
    if rw < 6 || rh < 6 {
        return;
    }

    // Compute a single average RGB color for the entire window (mathematically zero spatial info).
    let mut r_sum: u64 = 0;
    let mut g_sum: u64 = 0;
    let mut b_sum: u64 = 0;
    let mut count: u64 = 0;
    for y in y0..y1 {
        let row = y * w * 3;
        for x in x0..x1 {
            let o = row + x * 3;
            r_sum += rgb[o] as u64;
            g_sum += rgb[o + 1] as u64;
            b_sum += rgb[o + 2] as u64;
            count += 1;
        }
    }
    let avg_r = (r_sum / count.max(1)) as u16;
    let avg_g = (g_sum / count.max(1)) as u16;
    let avg_b = (b_sum / count.max(1)) as u16;

    // Base Harbor dark-slate glass tinted very subtly (14%) by the window's mean color.
    let base_r = (17u16 * 86 + avg_r * 14) / 100;
    let base_g = (27u16 * 86 + avg_g * 14) / 100;
    let base_b = (46u16 * 86 + avg_b * 14) / 100;

    let radius: i32 = (rw.min(rh) / 10).clamp(4, 8) as i32;
    let r2 = radius * radius;
    let title_h = if rh >= 40 { 14usize } else { 0usize };

    let inside_rounded = |lx: usize, ly: usize| -> bool {
        let ix = lx as i32;
        let iy = ly as i32;
        let irw = rw as i32;
        let irh = rh as i32;
        let dx = if ix < radius {
            radius - 1 - ix
        } else if ix >= irw - radius {
            ix - (irw - radius)
        } else {
            0
        };
        let dy = if iy < radius {
            radius - 1 - iy
        } else if iy >= irh - radius {
            iy - (irh - radius)
        } else {
            0
        };
        dx * dx + dy * dy <= r2
    };

    let blend_px = |dst: &mut [u8], o: usize, sr: u16, sg: u16, sb: u16, alpha: u16| {
        let inv = 255 - alpha;
        dst[o] = ((dst[o] as u16 * inv + sr * alpha) / 255) as u8;
        dst[o + 1] = ((dst[o + 1] as u16 * inv + sg * alpha) / 255) as u8;
        dst[o + 2] = ((dst[o + 2] as u16 * inv + sb * alpha) / 255) as u8;
    };

    // Subtle soft drop shadow (2px right/bottom) so stacked windows read with crisp depth.
    let shadow_x1 = (x1 + 3).min(w);
    let shadow_y1 = (y1 + 3).min(h);
    for y in (y0 + 2).min(h)..shadow_y1 {
        for x in (x0 + 2).min(w)..shadow_x1 {
            if x >= x0 && x < x1 && y >= y0 && y < y1 {
                continue;
            }
            let px = y * w + x;
            if dock_mask[px] != 0 {
                continue;
            }
            blend_px(rgb, px * 3, 4, 8, 16, 110);
        }
    }

    // Fill rounded frosted privacy card + subtle vertical gradient + 1px translucent border.
    for ly in 0..rh {
        let y = y0 + ly;
        let grad = ((ly as u16 * 8) / rh.max(1) as u16) as i16;
        for lx in 0..rw {
            if !inside_rounded(lx, ly) {
                continue;
            }
            let x = x0 + lx;
            let px = y * w + x;
            if dock_mask[px] != 0 {
                continue;
            }
            let o = px * 3;

            let is_border = lx == 0
                || ly == 0
                || lx + 1 == rw
                || ly + 1 == rh
                || !inside_rounded(lx.saturating_sub(1), ly)
                || !inside_rounded((lx + 1).min(rw - 1), ly)
                || !inside_rounded(lx, ly.saturating_sub(1))
                || !inside_rounded(lx, (ly + 1).min(rh - 1));

            if is_border {
                rgb[o] = 74;
                rgb[o + 1] = 104;
                rgb[o + 2] = 148;
                continue;
            }

            if title_h > 0 && ly < title_h {
                // Slightly brighter top titlebar band
                let tr = (base_r + 12).min(255);
                let tg = (base_g + 16).min(255);
                let tb = (base_b + 24).min(255);
                rgb[o] = tr as u8;
                rgb[o + 1] = tg as u8;
                rgb[o + 2] = tb as u8;
            } else if title_h > 0 && ly == title_h {
                // Crisp 1px titlebar divider
                rgb[o] = 52;
                rgb[o + 1] = 76;
                rgb[o + 2] = 112;
            } else {
                // Smooth dark gradient body (zero leaked source pixels)
                let cr = (base_r as i16 + 4 - grad).clamp(10, 240) as u8;
                let cg = (base_g as i16 + 5 - grad).clamp(16, 245) as u8;
                let cb = (base_b as i16 + 8 - grad).clamp(28, 255) as u8;
                rgb[o] = cr;
                rgb[o + 1] = cg;
                rgb[o + 2] = cb;
            }
        }
    }

    // Minimalist window chrome inside the privacy card (matches Harbor mockup style).
    if title_h > 0 && rw >= 48 {
        // 3 subtle titlebar dots on top-left
        for dot_i in 0..3usize {
            let cx = x0 + 8 + dot_i * 6;
            let cy = y0 + title_h / 2;
            for dy in 0..2usize {
                for dx in 0..2usize {
                    let px_x = cx + dx;
                    let px_y = cy + dy;
                    if px_x < x1 - 2 && px_y < y1 - 2 {
                        let px = px_y * w + px_x;
                        if dock_mask[px] == 0 {
                            blend_px(rgb, px * 3, 148, 178, 218, 130);
                        }
                    }
                }
            }
        }

        // Centered application icon badge when the real app icon was provided via HyperBus;
        // otherwise fall back to subtle skeleton bars inside large windows.
        let body_y0 = y0 + title_h + 1;
        let body_h = y1.saturating_sub(body_y0);
        if let Some(icon) = app_icon {
            if rw >= 56 && body_h >= 48 {
                let badge_sz = (rw.min(body_h) * 3 / 5).clamp(36, 56);
                let icon_sz = (badge_sz - 16).clamp(20, 32);
                let bx0 = x0 + (rw - badge_sz) / 2;
                let by0 = body_y0 + (body_h - badge_sz) / 2;
                let br: i32 = 10;
                let br2 = br * br;
                let in_badge = |lx: usize, ly: usize| -> bool {
                    let ix = lx as i32;
                    let iy = ly as i32;
                    let sz = badge_sz as i32;
                    let dx = if ix < br {
                        br - 1 - ix
                    } else if ix >= sz - br {
                        ix - (sz - br)
                    } else {
                        0
                    };
                    let dy = if iy < br {
                        br - 1 - iy
                    } else if iy >= sz - br {
                        iy - (sz - br)
                    } else {
                        0
                    };
                    dx * dx + dy * dy <= br2
                };

                // Draw subtle rounded frosted glass pill behind the centered icon
                for ly in 0..badge_sz {
                    let py = by0 + ly;
                    if py >= h {
                        continue;
                    }
                    for lx in 0..badge_sz {
                        if !in_badge(lx, ly) {
                            continue;
                        }
                        let px_x = bx0 + lx;
                        if px_x >= w {
                            continue;
                        }
                        let px = py * w + px_x;
                        if dock_mask[px] != 0 {
                            continue;
                        }
                        let is_ring = lx == 0
                            || ly == 0
                            || lx + 1 == badge_sz
                            || ly + 1 == badge_sz
                            || !in_badge(lx.saturating_sub(1), ly)
                            || !in_badge((lx + 1).min(badge_sz - 1), ly)
                            || !in_badge(lx, ly.saturating_sub(1))
                            || !in_badge(lx, (ly + 1).min(badge_sz - 1));
                        if is_ring {
                            blend_px(rgb, px * 3, 132, 168, 222, 95);
                        } else {
                            blend_px(rgb, px * 3, 36, 52, 82, 195);
                        }
                    }
                }

                // Alpha-composite the real app icon centered inside the badge (bilinear sample).
                let ix0 = bx0 + (badge_sz - icon_sz) / 2;
                let iy0 = by0 + (badge_sz - icon_sz) / 2;
                for dy in 0..icon_sz {
                    let py = iy0 + dy;
                    if py >= h {
                        continue;
                    }
                    let sy = dy * icon.height / icon_sz;
                    for dx in 0..icon_sz {
                        let px_x = ix0 + dx;
                        if px_x >= w {
                            continue;
                        }
                        let px = py * w + px_x;
                        if dock_mask[px] != 0 {
                            continue;
                        }
                        let sx = dx * icon.width / icon_sz;
                        let so = (sy * icon.width + sx) * 4;
                        let a = icon.rgba[so + 3] as u16;
                        if a > 0 {
                            blend_px(
                                rgb,
                                px * 3,
                                icon.rgba[so] as u16,
                                icon.rgba[so + 1] as u16,
                                icon.rgba[so + 2] as u16,
                                a,
                            );
                        }
                    }
                }
            }
        } else if rw >= 90 && rh >= 72 {
            let pad_x = (rw / 12).clamp(10, 22);
            let body_top = y0 + title_h + 12;
            let bar_specs: [(usize, usize, usize, u16, u16, u16, u16); 3] = [
                (0, (rw - pad_x * 2) * 38 / 100, 4, 110, 152, 210, 95),
                (12, (rw - pad_x * 2) * 65 / 100, 3, 120, 148, 188, 60),
                (22, (rw - pad_x * 2) * 50 / 100, 3, 120, 148, 188, 45),
            ];
            for (dy_off, bw, bh, br, bg, bb, alpha) in bar_specs {
                let by0 = body_top + dy_off;
                let by1 = (by0 + bh).min(y1.saturating_sub(10));
                let bx0 = x0 + pad_x;
                let bx1 = (bx0 + bw).min(x1.saturating_sub(pad_x));
                for y in by0..by1 {
                    for x in bx0..bx1 {
                        let px = y * w + x;
                        if dock_mask[px] == 0 {
                            blend_px(rgb, px * 3, br, bg, bb, alpha);
                        }
                    }
                }
            }
        }
    }
}

/// Apply server-side privacy obfuscation:
/// - `PrivacyMode::Windows`: replaces every open application window with a sleek, zero-leak
///   Harbor frosted privacy card (drawn back-to-front in z-order, keeping the desktop wallpaper
///   and taskbar 100% crisp). Automatically fails closed to full-frame blur if window geometry
///   is missing, unreliable, or superseded by an HPRS 3D surface.
/// - `PrivacyMode::Full` / `FullFallback`: applies a smooth 3-pass full-frame blur + subtle dim.
pub fn apply_privacy_blur_rgb(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    privacy_mode: PrivacyMode,
    windows: Option<&WindowGeometryInput>,
    hprs_active: bool,
) -> PrivacyApplied {
    let (applied, mask_opt) = resolve_privacy_mask(privacy_mode, windows, hprs_active, w, h);
    if applied == PrivacyApplied::None || w == 0 || h == 0 {
        return applied;
    }

    if applied == PrivacyApplied::Windows {
        let Some(geo) = windows else {
            return PrivacyApplied::FullFallback;
        };
        if let Some(ref mask) = mask_opt {
            if !mask.iter().any(|&m| m != 0) {
                // Verified reliable geometry with zero visible app windows (clean desktop).
                return PrivacyApplied::Windows;
            }
        }

        let sw = geo.screen_width as i64;
        let sh = geo.screen_height as i64;
        let dw = w as i64;
        let dh = h as i64;
        const PAD_PX: i64 = 1;

        // Build dock exclusion mask so the taskbar always remains crisp on top.
        let mut dock_mask = vec![0u8; w * h];
        for rect in &geo.rects {
            if rect.kind != WindowKind::Dock || rect.width == 0 || rect.height == 0 {
                continue;
            }
            let x0 = ((rect.x as i64 * dw) / sw).clamp(0, dw) as usize;
            let y0 = ((rect.y as i64 * dh) / sh).clamp(0, dh) as usize;
            let x1 = (((rect.x as i64 + rect.width as i64) * dw + sw - 1) / sw).clamp(0, dw) as usize;
            let y1 = (((rect.y as i64 + rect.height as i64) * dh + sh - 1) / sh).clamp(0, dh) as usize;
            for y in y0..y1 {
                for cell in &mut dock_mask[y * w + x0..y * w + x1] {
                    *cell = 1;
                }
            }
        }

        // Decode each unique app icon PNG once per render.
        let mut decoded_icons: HashMap<&str, DecodedIcon> = HashMap::new();
        for (id, b64) in geo.icons.iter().take(16) {
            if let Some(icon) = decode_icon_png_b64(b64) {
                decoded_icons.insert(id.as_str(), icon);
            }
        }

        // `EnumWindows` / stacking lists often place foreground windows first; iterate in
        // reverse so back windows paint first and foreground windows layer cleanly on top.
        for rect in geo.rects.iter().rev() {
            if !matches!(rect.kind, WindowKind::App | WindowKind::Unknown) {
                continue;
            }
            if rect.width == 0 || rect.height == 0 {
                continue;
            }
            let x0 = ((rect.x as i64 * dw) / sw - PAD_PX).clamp(0, dw) as usize;
            let y0 = ((rect.y as i64 * dh) / sh - PAD_PX).clamp(0, dh) as usize;
            let x1 = (((rect.x as i64 + rect.width as i64) * dw + sw - 1) / sw + PAD_PX)
                .clamp(0, dw) as usize;
            let y1 = (((rect.y as i64 + rect.height as i64) * dh + sh - 1) / sh + PAD_PX)
                .clamp(0, dh) as usize;
            let icon = rect
                .icon_id
                .as_deref()
                .and_then(|id| decoded_icons.get(id));
            draw_privacy_window_card(rgb, w, h, x0, y0, x1, y1, &dock_mask, icon);
        }

        return PrivacyApplied::Windows;
    }

    // Full / FullFallback: smooth 3-pass blur across entire frame with subtle dark veil.
    let radius = (w / 42).clamp(6, 18);
    let mut blurred = rgb.to_vec();
    let mut scratch = vec![0u8; rgb.len()];
    let mut next = vec![0u8; rgb.len()];
    for _ in 0..3 {
        box_blur_pass_rgb(&blurred, &mut scratch, &mut next, w, h, radius);
        std::mem::swap(&mut blurred, &mut next);
    }
    rgb.copy_from_slice(&blurred);

    applied
}

/// Encode an RGB24 buffer into JPEG or WebP bytes entirely in RAM.
pub fn encode_rgb_thumbnail(
    rgb: &[u8],
    width: u16,
    height: u16,
    format: ThumbnailFormat,
    quality: u8,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(32 * 1024);
    match format {
        ThumbnailFormat::Jpeg => {
            let mut enc = JpegEncoder::new_with_quality(&mut out, quality.clamp(40, 95));
            enc.encode(rgb, width as u32, height as u32, ColorType::Rgb8.into())
                .map_err(|e| format!("JPEG encode failed: {e}"))?;
        }
        ThumbnailFormat::Webp => {
            let enc = WebPEncoder::new_lossless(&mut out);
            enc.write_image(rgb, width as u32, height as u32, ColorType::Rgb8.into())
                .map_err(|e| format!("WebP encode failed: {e}"))?;
        }
    }
    Ok(out)
}

/// Full pipeline: downscale -> server-side privacy blur -> in-RAM image encode.
pub fn render_thumbnail_from_raw(
    vm_id: &str,
    frame_seq: u64,
    src: &[u8],
    src_w: u16,
    src_h: u16,
    pixel_format: FramePixelFormat,
    req: &ThumbnailRequest,
    hprs_active: bool,
) -> Result<RenderedThumbnail, String> {
    let max_w = req.width.unwrap_or(DEFAULT_THUMB_WIDTH);
    let max_h = req.height.unwrap_or(DEFAULT_THUMB_HEIGHT);
    let (dst_w, dst_h) = fit_dimensions(src_w, src_h, max_w, max_h);
    let format = req.format.unwrap_or_default();
    let quality = req.quality.unwrap_or(DEFAULT_JPEG_QUALITY).clamp(40, 95);
    let privacy_mode = req.privacy_mode.unwrap_or_default();

    let mut rgb = downscale_to_rgb(
        src,
        src_w as usize,
        src_h as usize,
        pixel_format,
        dst_w as usize,
        dst_h as usize,
    )?;
    let privacy_applied = apply_privacy_blur_rgb(
        &mut rgb,
        dst_w as usize,
        dst_h as usize,
        privacy_mode,
        req.windows.as_ref(),
        hprs_active,
    );
    let encoded = encode_rgb_thumbnail(&rgb, dst_w, dst_h, format, quality)?;
    let etag = compute_etag(vm_id, frame_seq, format, privacy_applied, &encoded);

    Ok(RenderedThumbnail {
        bytes: Arc::new(encoded),
        format,
        width: dst_w,
        height: dst_h,
        frame_seq,
        etag,
        privacy_applied,
        captured_at_ms: now_epoch_ms(),
        cache_hit: false,
    })
}

/// Resolve the default Hyperion `HFB0` shared-memory framebuffer path for `vm_id`.
pub fn default_hyperion_fb_path(vm_id: &str) -> String {
    let fb_dir = std::env::var("INFINIBAY_HYPERION_FB_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "/dev/shm/hyperion".to_string());
    let trimmed = fb_dir.trim_end_matches('/');
    format!("{trimmed}/{vm_id}.fb")
}

/// Capture (or serve from RAM cache) a privacy-blurred thumbnail for `vm_id`.
///
/// Frame source priority:
/// 1. In-RAM cache hit (within TTL, unless `force_refresh: true`).
/// 2. Active `ExternalFrameSlot` cached desktop frame (if attached and populated).
/// 3. Direct read-only `mmap` of Hyperion's `HFB0` SHM framebuffer (`/dev/shm/hyperion/<vm_id>.fb`
///    or explicit `req.shm_path`) — zero VM-exits, skips copy when `frame_seq` is unchanged.
pub fn capture_or_cached_thumbnail(
    vm_id: &str,
    slot: Option<&ExternalFrameSlot>,
    cache: &ThumbnailCache,
    req: &ThumbnailRequest,
) -> Result<RenderedThumbnail, String> {
    let now = Instant::now();
    let format = req.format.unwrap_or_default();
    let quality = req.quality.unwrap_or(DEFAULT_JPEG_QUALITY).clamp(40, 95);
    let privacy_mode = req.privacy_mode.unwrap_or_default();
    let max_w = req
        .width
        .unwrap_or(DEFAULT_THUMB_WIDTH)
        .clamp(MIN_THUMB_DIM, MAX_THUMB_DIM);
    let max_h = req
        .height
        .unwrap_or(DEFAULT_THUMB_HEIGHT)
        .clamp(MIN_THUMB_DIM, MAX_THUMB_DIM);

    let key = CacheKey {
        vm_id: vm_id.to_string(),
        width: max_w,
        height: max_h,
        format,
        quality,
        privacy_mode,
        geometry_digest: hash_geometry(req.windows.as_ref()),
    };

    let force_refresh = req.force_refresh.unwrap_or(false);
    if !force_refresh {
        if let Some(hit) = cache.get_fresh(&key, now) {
            return Ok(hit);
        }
    }

    let prior = cache.peek_entry(&key);
    let prior_seq = prior.as_ref().map(|t| t.frame_seq);

    // Priority 1: live ExternalFrameSlot if already attached (works for QEMU D-Bus/RFB & Hyperion).
    if let Some(slot) = slot {
        if let Some((gen, w, h, fmt, data, hprs_active)) = slot.latest_with_format() {
            if !force_refresh && prior_seq == Some(gen) && !hprs_active {
                if let Some(touched) = cache.touch(&key, now) {
                    return Ok(touched);
                }
            }
            let rendered =
                render_thumbnail_from_raw(vm_id, gen, &data, w, h, fmt, req, hprs_active)?;
            cache.insert(key, rendered.clone(), now);
            return Ok(rendered);
        }
    }

    // Priority 2: direct zero-VM-exit read-only snapshot from Hyperion HFB0 SHM in RAM.
    #[cfg(unix)]
    {
        let shm_path = req
            .shm_path
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| default_hyperion_fb_path(vm_id));

        let skip_seq = if force_refresh { None } else { prior_seq };
        match crate::hyperion_bridge::snapshot_hfb0_frame(&shm_path, skip_seq) {
            Ok(crate::hyperion_bridge::Hfb0Snapshot::Unchanged(_seq)) => {
                if let Some(touched) = cache.touch(&key, now) {
                    return Ok(touched);
                }
                // Rare race: entry evicted between peek and touch; re-capture unconditionally.
                match crate::hyperion_bridge::snapshot_hfb0_frame(&shm_path, None)? {
                    crate::hyperion_bridge::Hfb0Snapshot::Frame {
                        frame_seq,
                        width,
                        height,
                        format: px_fmt,
                        data,
                    } => {
                        let rendered = render_thumbnail_from_raw(
                            vm_id, frame_seq, &data, width, height, px_fmt, req, false,
                        )?;
                        cache.insert(key, rendered.clone(), now);
                        return Ok(rendered);
                    }
                    crate::hyperion_bridge::Hfb0Snapshot::Unchanged(_) => {
                        return Err("unexpected Unchanged HFB0 snapshot".into());
                    }
                }
            }
            Ok(crate::hyperion_bridge::Hfb0Snapshot::Frame {
                frame_seq,
                width,
                height,
                format: px_fmt,
                data,
            }) => {
                let rendered = render_thumbnail_from_raw(
                    vm_id, frame_seq, &data, width, height, px_fmt, req, false,
                )?;
                cache.insert(key, rendered.clone(), now);
                return Ok(rendered);
            }
            Err(e) => {
                return Err(format!("no live frame available for vm '{vm_id}': {e}"));
            }
        }
    }

    #[cfg(not(unix))]
    Err(format!("no live frame available for vm '{vm_id}'"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_checkerboard_bgra(w: usize, h: usize) -> Vec<u8> {
        let mut buf = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                // High-contrast 2px checkerboard in top-center app area, crisp blue/green stripes elsewhere
                let checker = ((x / 2) + (y / 2)) % 2 == 0;
                if checker {
                    buf[off] = 240; // B
                    buf[off + 1] = 240; // G
                    buf[off + 2] = 240; // R
                } else {
                    buf[off] = 15;
                    buf[off + 1] = 15;
                    buf[off + 2] = 15;
                }
                buf[off + 3] = 255;
            }
        }
        buf
    }

    fn region_luma_variance(rgb: &[u8], w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
        let mut sum = 0.0;
        let mut sq_sum = 0.0;
        let mut n = 0.0;
        for y in y0..y1 {
            for x in x0..x1 {
                let o = (y * w + x) * 3;
                let y_val = 0.299 * rgb[o] as f64 + 0.587 * rgb[o + 1] as f64 + 0.114 * rgb[o + 2] as f64;
                sum += y_val;
                sq_sum += y_val * y_val;
                n += 1.0;
            }
        }
        let mean = sum / n;
        (sq_sum / n) - mean * mean
    }

    #[test]
    fn selective_window_blur_blurs_app_and_preserves_desktop_and_taskbar() {
        let w = 320;
        let h = 180;
        let raw = make_checkerboard_bgra(w, h);
        let mut rgb = downscale_to_rgb(&raw, w, h, FramePixelFormat::Bgra, w, h).unwrap();

        let pre_app_var = region_luma_variance(&rgb, w, 90, 40, 230, 140);
        let pre_desk_var = region_luma_variance(&rgb, w, 5, 5, 50, 50);
        let pre_dock_var = region_luma_variance(&rgb, w, 10, 165, 310, 178);
        assert!(pre_app_var > 5000.0);

        let geo = WindowGeometryInput {
            screen_width: 1920,
            screen_height: 1080,
            reliable: true,
            rects: vec![
                // App window covering center and touching bottom taskbar
                WindowRect {
                    x: 480,
                    y: 180,
                    width: 960,
                    height: 900,
                    kind: WindowKind::App,
                    icon_id: None,
                },
                // Bottom taskbar (must stay crisp even though app touches y=1080)
                WindowRect {
                    x: 0,
                    y: 960,
                    width: 1920,
                    height: 120,
                    kind: WindowKind::Dock,
                    icon_id: None,
                },
            ],
            icons: HashMap::new(),
        };

        let applied = apply_privacy_blur_rgb(&mut rgb, w, h, PrivacyMode::Windows, Some(&geo), false);
        assert_eq!(applied, PrivacyApplied::Windows);

        let post_app_var = region_luma_variance(&rgb, w, 100, 50, 220, 130);
        let post_desk_var = region_luma_variance(&rgb, w, 5, 5, 50, 50);
        let post_dock_var = region_luma_variance(&rgb, w, 10, 165, 310, 178);

        // App window high-frequency detail must be nearly eliminated (>95% variance drop).
        assert!(
            post_app_var < pre_app_var * 0.05,
            "expected strong blur inside app window: pre={pre_app_var:.1}, post={post_app_var:.1}"
        );
        // Desktop wallpaper & taskbar must remain pixel-identical.
        assert!((post_desk_var - pre_desk_var).abs() < 1e-6);
        assert!((post_dock_var - pre_dock_var).abs() < 1e-6);
    }

    #[test]
    fn windows_mode_fails_closed_when_geometry_missing_unreliable_or_hprs_active() {
        let w = 240;
        let h = 135;
        let raw = make_checkerboard_bgra(w, h);

        // 1. Missing geometry -> FullFallback
        let mut rgb1 = downscale_to_rgb(&raw, w, h, FramePixelFormat::Bgra, w, h).unwrap();
        let a1 = apply_privacy_blur_rgb(&mut rgb1, w, h, PrivacyMode::Windows, None, false);
        assert_eq!(a1, PrivacyApplied::FullFallback);
        assert!(region_luma_variance(&rgb1, w, 5, 5, 50, 50) < 200.0);

        // 2. Unreliable geometry (e.g. Wayland or Windows Session 0) -> FullFallback
        let mut rgb2 = downscale_to_rgb(&raw, w, h, FramePixelFormat::Bgra, w, h).unwrap();
        let unreliable = WindowGeometryInput {
            screen_width: 1920,
            screen_height: 1080,
            reliable: false,
            rects: Vec::new(),
            icons: HashMap::new(),
        };
        let a2 = apply_privacy_blur_rgb(&mut rgb2, w, h, PrivacyMode::Windows, Some(&unreliable), false);
        assert_eq!(a2, PrivacyApplied::FullFallback);

        // 3. HPRS fullscreen 3D app active -> FullFallback even if desktop geometry was reliable
        let mut rgb3 = downscale_to_rgb(&raw, w, h, FramePixelFormat::Bgra, w, h).unwrap();
        let reliable = WindowGeometryInput {
            screen_width: 1920,
            screen_height: 1080,
            reliable: true,
            rects: Vec::new(),
            icons: HashMap::new(),
        };
        let a3 = apply_privacy_blur_rgb(&mut rgb3, w, h, PrivacyMode::Windows, Some(&reliable), true);
        assert_eq!(a3, PrivacyApplied::FullFallback);
    }

    #[test]
    fn renders_centered_app_icon_inside_privacy_card() {
        use image::codecs::png::PngEncoder;

        let w = 320;
        let h = 180;
        let raw = make_checkerboard_bgra(w, h);
        let mut rgb = downscale_to_rgb(&raw, w, h, FramePixelFormat::Bgra, w, h).unwrap();

        // Build a solid bright-emerald 32x32 RGBA PNG icon and base64-encode it.
        let mut icon_rgba = vec![0u8; 32 * 32 * 4];
        for px in icon_rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[20, 235, 90, 255]);
        }
        let mut png_bytes = Vec::new();
        PngEncoder::new(&mut png_bytes)
            .write_image(&icon_rgba, 32, 32, ColorType::Rgba8.into())
            .unwrap();

        const B64: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64 = String::new();
        let mut i = 0;
        while i < png_bytes.len() {
            let b0 = png_bytes[i];
            let b1 = if i + 1 < png_bytes.len() { png_bytes[i + 1] } else { 0 };
            let b2 = if i + 2 < png_bytes.len() { png_bytes[i + 2] } else { 0 };
            b64.push(B64[(b0 >> 2) as usize] as char);
            b64.push(B64[(((b0 & 3) << 4) | (b1 >> 4)) as usize] as char);
            b64.push(if i + 1 < png_bytes.len() {
                B64[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char
            } else {
                '='
            });
            b64.push(if i + 2 < png_bytes.len() {
                B64[(b2 & 0x3f) as usize] as char
            } else {
                '='
            });
            i += 3;
        }

        let mut icons = HashMap::new();
        icons.insert("demo.exe".to_string(), b64);

        let geo = WindowGeometryInput {
            screen_width: 1920,
            screen_height: 1080,
            reliable: true,
            rects: vec![WindowRect {
                x: 480,
                y: 120,
                width: 960,
                height: 780,
                kind: WindowKind::App,
                icon_id: Some("demo.exe".to_string()),
            }],
            icons,
        };

        let applied =
            apply_privacy_blur_rgb(&mut rgb, w, h, PrivacyMode::Windows, Some(&geo), false);
        assert_eq!(applied, PrivacyApplied::Windows);

        // Center of the card body: x0=79..x1=241 -> cx=160; y0=19..y1=151, body_y0=34..151 -> cy=92.
        let center_off = (92 * w + 160) * 3;
        let (r, g, b) = (rgb[center_off], rgb[center_off + 1], rgb[center_off + 2]);
        assert!(
            g > 200 && r < 40 && b < 120,
            "expected composited green icon at card center, got rgb=({r}, {g}, {b})"
        );
    }

    #[test]
    fn renders_valid_jpeg_and_webp_and_caches_in_ram() {
        let slot = ExternalFrameSlot::default();
        let raw = make_checkerboard_bgra(640, 360);
        slot.push_with_format(640, 360, FramePixelFormat::Bgra, raw);

        let cache = ThumbnailCache::new(Duration::from_secs(30), 8);
        let req = ThumbnailRequest {
            width: Some(320),
            height: Some(180),
            format: Some(ThumbnailFormat::Jpeg),
            quality: Some(75),
            privacy_mode: Some(PrivacyMode::Full),
            ..Default::default()
        };

        let first = capture_or_cached_thumbnail("vm-test-1", Some(&slot), &cache, &req).unwrap();
        assert!(!first.cache_hit);
        assert_eq!(first.privacy_applied, PrivacyApplied::Full);
        assert_eq!(first.width, 320);
        assert_eq!(first.height, 180);
        assert_eq!(&first.bytes[0..3], &[0xFF, 0xD8, 0xFF]); // Valid JPEG SOI

        let second = capture_or_cached_thumbnail("vm-test-1", Some(&slot), &cache, &req).unwrap();
        assert!(second.cache_hit);
        assert_eq!(second.etag, first.etag);
        assert_eq!(cache.len(), 1);

        // WebP format produces a valid RIFF....WEBP payload
        let webp_req = ThumbnailRequest {
            format: Some(ThumbnailFormat::Webp),
            ..req
        };
        let webp = capture_or_cached_thumbnail("vm-test-1", Some(&slot), &cache, &webp_req).unwrap();
        assert_eq!(&webp.bytes[0..4], b"RIFF");
        assert_eq!(&webp.bytes[8..12], b"WEBP");
    }

    #[cfg(unix)]
    #[test]
    fn captures_thumbnail_directly_from_hfb0_shm_with_seq_dedup() {
        use crate::hyperion_bridge::*;
        use std::io::Write;

        let path = format!("/tmp/infinigpu_thumb_test_{}.fb", std::process::id());
        let w: u32 = 160;
        let h: u32 = 90;
        let stride: u32 = w * 4;
        let slot_bytes = (stride * h) as usize;
        let total_len = HFB0_HEADER_SIZE + slot_bytes;
        let mut buf = vec![0u8; total_len];

        buf[OFF_MAGIC..OFF_MAGIC + 4].copy_from_slice(&HFB0_MAGIC.to_le_bytes());
        buf[OFF_VERSION..OFF_VERSION + 4].copy_from_slice(&HFB0_VERSION.to_le_bytes());
        buf[OFF_WIDTH..OFF_WIDTH + 4].copy_from_slice(&w.to_le_bytes());
        buf[OFF_HEIGHT..OFF_HEIGHT + 4].copy_from_slice(&h.to_le_bytes());
        buf[OFF_STRIDE..OFF_STRIDE + 4].copy_from_slice(&stride.to_le_bytes());
        buf[OFF_PIXEL_FORMAT..OFF_PIXEL_FORMAT + 4].copy_from_slice(&HFB0_FMT_BGRA.to_le_bytes());
        buf[OFF_BUFFER_COUNT..OFF_BUFFER_COUNT + 4].copy_from_slice(&1u32.to_le_bytes());
        buf[OFF_ACTIVE_INDEX..OFF_ACTIVE_INDEX + 4].copy_from_slice(&0u32.to_le_bytes());
        buf[OFF_FRAME_SEQ..OFF_FRAME_SEQ + 8].copy_from_slice(&7u64.to_le_bytes());
        buf[OFF_BUF0_OFFSET..OFF_BUF0_OFFSET + 8]
            .copy_from_slice(&(HFB0_HEADER_SIZE as u64).to_le_bytes());
        buf[OFF_SLOT_SIZE..OFF_SLOT_SIZE + 8].copy_from_slice(&(slot_bytes as u64).to_le_bytes());
        buf[OFF_FLAGS..OFF_FLAGS + 4].copy_from_slice(&HFB0_FLAG_DISPLAY_ENABLED.to_le_bytes());

        // Solid warm orange in BGRA (B=20, G=120, R=240, A=255)
        for px in buf[HFB0_HEADER_SIZE..].chunks_exact_mut(4) {
            px.copy_from_slice(&[20, 120, 240, 255]);
        }

        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&buf).unwrap();
        }

        let cache = ThumbnailCache::new(Duration::from_secs(0), 8); // 0s TTL forces seq check
        let req = ThumbnailRequest {
            shm_path: Some(path.clone()),
            width: Some(160),
            height: Some(90),
            format: Some(ThumbnailFormat::Jpeg),
            privacy_mode: Some(PrivacyMode::None),
            ..Default::default()
        };

        let first = capture_or_cached_thumbnail("vm-hfb0", None, &cache, &req).unwrap();
        assert_eq!(first.frame_seq, 7);
        assert!(!first.cache_hit);
        assert_eq!(&first.bytes[0..3], &[0xFF, 0xD8, 0xFF]);

        // Even with 0s TTL, unchanged frame_seq=7 returns cached bytes without re-encoding!
        let second = capture_or_cached_thumbnail("vm-hfb0", None, &cache, &req).unwrap();
        assert!(second.cache_hit);
        assert_eq!(second.etag, first.etag);

        let _ = std::fs::remove_file(&path);
    }
}
