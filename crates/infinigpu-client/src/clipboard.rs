use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder, ImageFormat};
use infinigpu_proto::{ClipboardPayload, MAX_CLIPBOARD_BYTES};
use log::debug;
use std::borrow::Cow;
use std::io::Cursor;
use std::sync::Mutex;

/// Maximum plain-text clipboard payload size for the legacy `ClipboardUpdate` path.
const MAX_CLIPBOARD_TEXT_BYTES: usize = 1024 * 1024; // 1 MiB
/// Safety cap on decoded RGBA pixel buffer size before encoding/decoding PNG (64 MiB ~ 4096x4096).
const MAX_CLIPBOARD_RGBA_BYTES: usize = 64 * 1024 * 1024;

/// Cross-platform bidirectional clipboard bridge backed by `arboard`
/// (Wayland/X11 on Linux, Win32 on Windows, NSPasteboard on macOS).
///
/// Supports both plain text (`text/plain`) and PNG images (`image/png`, up to
/// `infinigpu_proto::MAX_CLIPBOARD_BYTES` = 16 MiB). Tracks `last_text` and
/// `last_image_hash` to prevent host<->guest echo loops.
pub struct ClipboardSync {
    inner: Mutex<ClipboardState>,
}

struct ClipboardState {
    board: Option<arboard::Clipboard>,
    init_attempted: bool,
    last_text: Option<String>,
    last_image_hash: Option<u64>,
}

impl ClipboardState {
    fn ensure_board(&mut self) -> Option<&mut arboard::Clipboard> {
        if !self.init_attempted {
            self.init_attempted = true;
            match arboard::Clipboard::new() {
                Ok(cb) => self.board = Some(cb),
                Err(e) => debug!("InfiniGPU clipboard unavailable (non-fatal): {e}"),
            }
        }
        self.board.as_mut()
    }
}

/// Fast 64-bit FNV-1a fingerprint of an RGBA clipboard image (dimensions + pixel bytes)
/// so echo-loop prevention does not retain up to 64 MiB of pixels in memory and is
/// insensitive to PNG re-compression differences.
fn hash_rgba_image(width: usize, height: usize, rgba: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in (width as u64).to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    for b in (height as u64).to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    for &b in rgba {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn encode_rgba_to_png(width: usize, height: usize, rgba: &[u8]) -> Option<Vec<u8>> {
    if width == 0 || height == 0 {
        return None;
    }
    let expected = width.checked_mul(height)?.checked_mul(4)?;
    if expected > MAX_CLIPBOARD_RGBA_BYTES || rgba.len() != expected {
        return None;
    }
    let w = u32::try_from(width).ok()?;
    let h = u32::try_from(height).ok()?;
    let mut png_bytes = Vec::new();
    let encoder = PngEncoder::new(Cursor::new(&mut png_bytes));
    if let Err(e) = encoder.write_image(rgba, w, h, ExtendedColorType::Rgba8) {
        debug!("InfiniGPU clipboard PNG encode failed: {e}");
        return None;
    }
    if png_bytes.is_empty() || png_bytes.len() > MAX_CLIPBOARD_BYTES {
        debug!(
            "InfiniGPU clipboard PNG skipped (size {} exceeds {} byte limit)",
            png_bytes.len(),
            MAX_CLIPBOARD_BYTES
        );
        return None;
    }
    Some(png_bytes)
}

fn decode_png_to_rgba(png: &[u8]) -> Option<(usize, usize, Vec<u8>)> {
    if png.is_empty() || png.len() > MAX_CLIPBOARD_BYTES {
        return None;
    }
    let dyn_img = match image::load_from_memory_with_format(png, ImageFormat::Png) {
        Ok(img) => img,
        Err(e) => {
            debug!("InfiniGPU clipboard PNG decode failed: {e}");
            return None;
        }
    };
    let rgba = dyn_img.to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    let expected = w.checked_mul(h)?.checked_mul(4)?;
    if w == 0 || h == 0 || expected > MAX_CLIPBOARD_RGBA_BYTES {
        debug!("InfiniGPU clipboard decoded PNG too large ({w}x{h})");
        return None;
    }
    Some((w, h, rgba.into_raw()))
}

impl ClipboardSync {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(ClipboardState {
                board: None,
                init_attempted: false,
                last_text: None,
                last_image_hash: None,
            }),
        }
    }

    /// Reads the local host clipboard and returns `Some(text)` if it changed
    /// since the last sync (Host -> VM, legacy plain-text path).
    pub fn poll_host_change(&self) -> Option<String> {
        let mut st = self.inner.lock().ok()?;
        let board = st.ensure_board()?;
        let text = match board.get_text() {
            Ok(t) => t,
            Err(_) => return None,
        };
        if text.is_empty() || text.len() > MAX_CLIPBOARD_TEXT_BYTES {
            return None;
        }
        if st.last_text.as_deref() == Some(text.as_str()) {
            return None;
        }
        st.last_text = Some(text.clone());
        st.last_image_hash = None;
        Some(text)
    }

    /// Reads the local host clipboard and returns a rich `ClipboardPayload`
    /// (`text/plain` or `image/png`) if it changed since the last sync (Host -> VM).
    #[allow(dead_code)]
    pub fn poll_host_payload(&self) -> Option<ClipboardPayload> {
        let mut st = self.inner.lock().ok()?;
        let board = st.ensure_board()?;

        if let Ok(text) = board.get_text() {
            if !text.is_empty() && text.len() <= MAX_CLIPBOARD_TEXT_BYTES {
                if st.last_text.as_deref() != Some(text.as_str()) {
                    st.last_text = Some(text.clone());
                    st.last_image_hash = None;
                    return Some(ClipboardPayload {
                        mime: "text/plain".to_string(),
                        data: text.into_bytes(),
                    });
                }
                return None;
            }
        }

        if let Ok(img) = board.get_image() {
            let expected = img.width.checked_mul(img.height)?.checked_mul(4)?;
            if expected == 0 || expected > MAX_CLIPBOARD_RGBA_BYTES || img.bytes.len() != expected {
                return None;
            }
            let hash = hash_rgba_image(img.width, img.height, &img.bytes);
            if st.last_image_hash == Some(hash) {
                return None;
            }
            let png = encode_rgba_to_png(img.width, img.height, &img.bytes)?;
            st.last_image_hash = Some(hash);
            st.last_text = None;
            return Some(ClipboardPayload {
                mime: "image/png".to_string(),
                data: png,
            });
        }

        None
    }

    /// Applies text copied inside the guest VM to the local host clipboard (VM -> Host).
    pub fn apply_from_guest(&self, text: String) {
        if text.len() > MAX_CLIPBOARD_TEXT_BYTES {
            return;
        }
        if let Ok(mut st) = self.inner.lock() {
            if st.last_text.as_deref() == Some(text.as_str()) {
                return;
            }
            st.last_text = Some(text.clone());
            st.last_image_hash = None;
            if let Some(board) = st.ensure_board() {
                if let Err(e) = board.set_text(text) {
                    debug!("InfiniGPU clipboard set_text failed: {e}");
                }
            }
        }
    }

    /// Applies a rich `ClipboardPayload` (`text/plain` or `image/png`) copied inside the
    /// guest VM to the local host clipboard (VM -> Host). Ignores payloads exceeding
    /// `MAX_CLIPBOARD_BYTES` (16 MiB).
    pub fn apply_payload_from_guest(&self, payload: ClipboardPayload) {
        if payload.data.is_empty() || payload.data.len() > MAX_CLIPBOARD_BYTES {
            debug!(
                "InfiniGPU clipboard payload skipped (mime={}, len={})",
                payload.mime,
                payload.data.len()
            );
            return;
        }
        let mime_lower = payload.mime.trim().to_ascii_lowercase();
        if mime_lower == "text/plain" || mime_lower == "text/plain;charset=utf-8" {
            if let Ok(text) = String::from_utf8(payload.data) {
                self.apply_from_guest(text);
            }
            return;
        }
        if mime_lower == "image/png" {
            let Some((width, height, rgba)) = decode_png_to_rgba(&payload.data) else {
                return;
            };
            let hash = hash_rgba_image(width, height, &rgba);
            if let Ok(mut st) = self.inner.lock() {
                if st.last_image_hash == Some(hash) {
                    return;
                }
                st.last_image_hash = Some(hash);
                st.last_text = None;
                if let Some(board) = st.ensure_board() {
                    let img = arboard::ImageData {
                        width,
                        height,
                        bytes: Cow::Owned(rgba),
                    };
                    if let Err(e) = board.set_image(img) {
                        debug!("InfiniGPU clipboard set_image failed: {e}");
                    }
                }
            }
            return;
        }
        debug!(
            "InfiniGPU clipboard ignoring unsupported MIME type '{}'",
            payload.mime
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_roundtrip_preserves_rgba_pixels() {
        let rgba = vec![
            255, 0, 0, 255, // red
            0, 255, 0, 255, // green
            0, 0, 255, 255, // blue
            255, 255, 255, 128, // translucent white
        ];
        let png = encode_rgba_to_png(2, 2, &rgba).expect("encode 2x2 png");
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        let (w, h, decoded) = decode_png_to_rgba(&png).expect("decode 2x2 png");
        assert_eq!((w, h), (2, 2));
        assert_eq!(decoded, rgba);
        assert_eq!(hash_rgba_image(2, 2, &rgba), hash_rgba_image(w, h, &decoded));
    }

    #[test]
    fn rejects_oversized_clipboard_png() {
        let huge = vec![0u8; MAX_CLIPBOARD_BYTES + 1];
        assert!(decode_png_to_rgba(&huge).is_none());
        assert!(encode_rgba_to_png(0, 10, &[]).is_none());
        assert!(encode_rgba_to_png(2, 2, &[0u8; 4]).is_none());
    }

    #[test]
    fn clipboard_sync_tracks_dedup_state_headlessly() {
        let sync = ClipboardSync::new();
        // Prevent touching live host OS clipboard in headless unit test
        {
            let mut st = sync.inner.lock().unwrap();
            st.init_attempted = true;
            st.board = None;
        }

        // Empty, oversized, and unsupported MIME payloads are safely ignored
        sync.apply_payload_from_guest(ClipboardPayload {
            mime: "text/plain".into(),
            data: vec![],
        });
        sync.apply_payload_from_guest(ClipboardPayload {
            mime: "application/octet-stream".into(),
            data: vec![1, 2, 3],
        });
        assert!(sync.inner.lock().unwrap().last_text.is_none());

        // Plain text payload updates last_text and clears last_image_hash
        sync.apply_payload_from_guest(ClipboardPayload {
            mime: "text/plain;charset=utf-8".into(),
            data: b"hello guest".to_vec(),
        });
        assert_eq!(
            sync.inner.lock().unwrap().last_text.as_deref(),
            Some("hello guest")
        );

        // PNG payload updates last_image_hash and clears last_text
        let rgba = vec![10, 20, 30, 255, 40, 50, 60, 255];
        let png = encode_rgba_to_png(2, 1, &rgba).unwrap();
        let expected_hash = hash_rgba_image(2, 1, &rgba);
        assert_ne!(expected_hash, hash_rgba_image(1, 2, &rgba));
        sync.apply_payload_from_guest(ClipboardPayload {
            mime: "image/png".into(),
            data: png,
        });
        {
            let st = sync.inner.lock().unwrap();
            assert_eq!(st.last_image_hash, Some(expected_hash));
            assert!(st.last_text.is_none());
        }

        // Invalid PNG data does not clobber existing image hash
        sync.apply_payload_from_guest(ClipboardPayload {
            mime: "image/png".into(),
            data: b"not-a-png".to_vec(),
        });
        assert_eq!(sync.inner.lock().unwrap().last_image_hash, Some(expected_hash));
    }
}
