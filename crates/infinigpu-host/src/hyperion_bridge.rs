//! Hyperion VMM display, hardware cursor, HID input, and HAU0 audio bridge.
//!
//! Connects to a per-VM HyperionCtl Unix domain socket (`hyperion:/path/to/vm.ctl`),
//! negotiates `vm.framebuffer_info` over `hyperionctl/1.0` NDJSON to locate the VM's
//! double-buffered `HFB0` shared-memory framebuffer (`/dev/shm/hyperion/<vm_id>.fb`),
//! maps it read-only via `MAP_SHARED`, publishes frames into `ExternalFrameSlot`
//! (skipping copies while Helios HPRS owns the display), and forwards coalesced HID
//! input (`vm.inject_input`) and dynamic resize (`vm.set_display_size`) commands.
//!
//! Best-effort negotiates `vm.audio_info` to map the VM's dual SPSC `HAU0` PCM SHM
//! ring (`/dev/shm/hyperion/<vm_id>.audio`) for low-latency guest playback and
//! viewer microphone capture.

use crate::dbus_bridge::AudioPublishFn;
use crate::nvenc_encoder::{ExternalFrameSlot, FramePixelFormat};
use crate::rfb_bridge::{scale_bgra_nearest_into, CursorSlot, FrameBufPool};
use infinigpu_proto::{
    now_us, AudioCodec, AudioPacket, CursorShapePacket, InputEvent, MonitorInfo, MAX_CURSOR_DIM,
};
use log::{debug, info, warn};
use serde::Deserialize;
use std::borrow::Cow;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Canonical `HFB0` header magic (`0x48464230`, little-endian `u32`).
pub const HFB0_MAGIC: u32 = 0x4846_4230;
/// Alternate little-endian ASCII encoding of `"HFB0"` accepted for compatibility.
pub const HFB0_MAGIC_ASCII: u32 = u32::from_le_bytes(*b"HFB0");
pub const HFB0_VERSION: u32 = 1;
pub const HFB0_HEADER_SIZE: usize = 4096;

/// `pixel_format` values in the `HFB0` header.
pub const HFB0_FMT_BGRA: u32 = 1;
pub const HFB0_FMT_RGBA: u32 = 2;

/// `flags` bitmask in the `HFB0` header (`offset 0x50`).
pub const HFB0_FLAG_DISPLAY_ENABLED: u32 = 1 << 0;
pub const HFB0_FLAG_CURSOR_VISIBLE: u32 = 1 << 1;
pub const HFB0_FLAG_SHUTDOWN: u32 = 1 << 2;

// Exact byte offsets in the 4096-byte `HFB0` SHM header.
pub const OFF_MAGIC: usize = 0x00;
pub const OFF_VERSION: usize = 0x04;
pub const OFF_WIDTH: usize = 0x08;
pub const OFF_HEIGHT: usize = 0x0C;
pub const OFF_STRIDE: usize = 0x10;
pub const OFF_PIXEL_FORMAT: usize = 0x14;
pub const OFF_BUFFER_COUNT: usize = 0x18;
pub const OFF_ACTIVE_INDEX: usize = 0x1C;
pub const OFF_FRAME_SEQ: usize = 0x20;
pub const OFF_BUF0_OFFSET: usize = 0x28;
pub const OFF_BUF1_OFFSET: usize = 0x30;
pub const OFF_SLOT_SIZE: usize = 0x38;
pub const OFF_DIRTY_X: usize = 0x40;
pub const OFF_DIRTY_Y: usize = 0x44;
pub const OFF_DIRTY_W: usize = 0x48;
pub const OFF_DIRTY_H: usize = 0x4C;
pub const OFF_FLAGS: usize = 0x50;
pub const OFF_CURSOR_SEQ: usize = 0x54;
pub const OFF_CURSOR_W: usize = 0x58;
pub const OFF_CURSOR_H: usize = 0x5C;
pub const OFF_CURSOR_HOT_X: usize = 0x60;
pub const OFF_CURSOR_HOT_Y: usize = 0x64;
pub const OFF_CURSOR_OFFSET: usize = 0x68;

/// Canonical `HAU0` audio SHM header magic (`0x48415530`, `"HAU0"`).
pub const HAU0_MAGIC: u32 = 0x4841_5530;
/// Alternate little-endian ASCII encoding of `"HAU0"` accepted for compatibility.
pub const HAU0_MAGIC_ASCII: u32 = u32::from_le_bytes(*b"HAU0");
pub const HAU0_VERSION: u32 = 1;
pub const HAU0_HEADER_SIZE: usize = 4096;
pub const HAU0_FMT_PCM_S16LE: u32 = 1;
pub const HAU0_MIN_RING_BYTES: usize = 4096;
pub const HAU0_MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// `flags` bitmask in the `HAU0` header (`offset 0x08`).
pub const HAU0_FLAG_PLAYBACK_ACTIVE: u32 = 1 << 0;
pub const HAU0_FLAG_CAPTURE_ACTIVE: u32 = 1 << 1;
pub const HAU0_FLAG_SHUTDOWN: u32 = 1 << 2;

// Exact byte offsets in the 4096-byte `HAU0` SHM header (cache-line separated atomics).
pub const HAU0_OFF_MAGIC: usize = 0x00;
pub const HAU0_OFF_VERSION: usize = 0x04;
pub const HAU0_OFF_FLAGS: usize = 0x08;

pub const HAU0_OFF_PB_SAMPLE_RATE: usize = 0x10;
pub const HAU0_OFF_PB_CHANNELS: usize = 0x14;
pub const HAU0_OFF_PB_FORMAT: usize = 0x18;
pub const HAU0_OFF_PB_PERIOD_FRAMES: usize = 0x1C;
pub const HAU0_OFF_PB_RING_OFFSET: usize = 0x20;
pub const HAU0_OFF_PB_RING_SIZE: usize = 0x28;
pub const HAU0_OFF_PB_FORMAT_GEN: usize = 0x30;
pub const HAU0_OFF_PB_MUTED: usize = 0x34;
pub const HAU0_OFF_PB_WRITE_POS: usize = 0x40;
pub const HAU0_OFF_PB_READ_POS: usize = 0x80;

pub const HAU0_OFF_CAP_SAMPLE_RATE: usize = 0xC0;
pub const HAU0_OFF_CAP_CHANNELS: usize = 0xC4;
pub const HAU0_OFF_CAP_FORMAT: usize = 0xC8;
pub const HAU0_OFF_CAP_PERIOD_FRAMES: usize = 0xCC;
pub const HAU0_OFF_CAP_RING_OFFSET: usize = 0xD0;
pub const HAU0_OFF_CAP_RING_SIZE: usize = 0xD8;
pub const HAU0_OFF_CAP_FORMAT_GEN: usize = 0xE0;
pub const HAU0_OFF_CAP_WRITE_POS: usize = 0x100;
pub const HAU0_OFF_CAP_READ_POS: usize = 0x140;

const MAX_FB_WIDTH: u32 = 7680;
const MAX_FB_HEIGHT: u32 = 4320;
const MAX_SHM_FILE_BYTES: u64 = 256 * 1024 * 1024;
const RECONNECT_BACKOFF: Duration = Duration::from_millis(500);
const FRAME_POLL_INTERVAL: Duration = Duration::from_millis(4);
const AUDIO_POLL_INTERVAL: Duration = Duration::from_millis(2);
const MAX_CAPTURE_BACKLOG_MS: u64 = 160;
const MAX_PLAYBACK_CHUNK_BYTES: usize = 32 * 1024;
const MAX_PLAYBACK_CHUNKS_PER_TICK: usize = 6;
const CTL_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(2);
const CTL_WRITE_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_CTL_LINE_BYTES: usize = 64 * 1024;

#[inline]
fn pack_dims(w: u16, h: u16) -> u32 {
    ((w as u32) << 16) | (h as u32)
}

#[inline]
fn unpack_dims(v: u32) -> (u16, u16) {
    ((v >> 16) as u16, (v & 0xFFFF) as u16)
}

#[inline]
pub fn is_valid_hfb0_magic(magic: u32) -> bool {
    magic == HFB0_MAGIC || magic == HFB0_MAGIC_ASCII
}

#[inline]
pub fn is_valid_hau0_magic(magic: u32) -> bool {
    magic == HAU0_MAGIC || magic == HAU0_MAGIC_ASCII
}

/// Validates a relative path component list under an allowed directory prefix.
/// Rejects empty paths, traversal (`..`), hidden entries (`.foo`), disallowed chars, and symlinks.
pub(crate) fn validate_safe_local_path(
    path: &str,
    allowed_prefixes: &[&str],
) -> Result<String, &'static str> {
    let trimmed = path.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err("path must not be empty or contain NUL");
    }
    let matched = allowed_prefixes
        .iter()
        .find_map(|prefix| trimmed.strip_prefix(prefix).map(|rest| (*prefix, rest)));
    let Some((prefix, rest)) = matched else {
        return Err("path is outside allowed directories");
    };
    if rest.is_empty() || rest.len() > 256 || rest.ends_with('/') {
        return Err("path tail is empty or too long");
    }
    let segments: Vec<&str> = rest.split('/').collect();
    if segments.is_empty() || segments.len() > 4 {
        return Err("path depth exceeds allowed limit");
    }
    for seg in &segments {
        if seg.is_empty()
            || seg.starts_with('.')
            || seg.contains("..")
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err("path segment contains disallowed characters");
        }
    }
    let prefix_dir = prefix.trim_end_matches('/');
    if let Ok(meta) = std::fs::symlink_metadata(prefix_dir) {
        if meta.file_type().is_symlink() {
            return Err("base directory must not be a symbolic link");
        }
    }
    let mut cur = std::path::PathBuf::from(prefix_dir);
    for seg in &segments {
        cur.push(seg);
        if let Ok(meta) = std::fs::symlink_metadata(&cur) {
            if meta.file_type().is_symlink() {
                return Err("path component must not be a symbolic link");
            }
        }
    }
    Ok(trimmed.to_string())
}

/// Validates a `hyperion:<ctl_socket_path>` target address for `validate_rfb_addr`.
pub fn validate_hyperion_ctl_path(sock_path: &str) -> Result<String, &'static str> {
    validate_safe_local_path(
        sock_path,
        &["/run/hyperion/", "/tmp/", "/var/lib/infinibay/"],
    )
}

/// Result of a one-shot read-only snapshot from a Hyperion `HFB0` shared-memory framebuffer.
#[cfg(unix)]
pub enum Hfb0Snapshot {
    /// `frame_seq` matched `skip_if_seq`; no pixel copy was performed.
    Unchanged(u64),
    /// Tightly packed 32-bit RGBX/BGRA frame read from RAM.
    Frame {
        frame_seq: u64,
        width: u16,
        height: u16,
        format: FramePixelFormat,
        data: Vec<u8>,
    },
}

/// Read-only, zero-VM-exit snapshot of a Hyperion `HFB0` SHM framebuffer in RAM.
/// Validates `path` against allowed SHM directories, checks `frame_seq` atomically before
/// copying any pixels, and unmaps immediately on drop.
#[cfg(unix)]
pub fn snapshot_hfb0_frame(
    shm_path: &str,
    skip_if_seq: Option<u64>,
) -> Result<Hfb0Snapshot, String> {
    let validated = validate_hyperion_shm_path(shm_path)?;
    let mapped = MappedHfb0::open(Path::new(&validated))?;
    if mapped.is_shutdown() {
        return Err("HFB0 framebuffer is shut down".into());
    }
    let seq = mapped.load_atomic_u64(OFF_FRAME_SEQ, Ordering::Acquire);
    if seq == 0 {
        return Err("HFB0 framebuffer has no published frames yet".into());
    }
    if skip_if_seq == Some(seq) {
        return Ok(Hfb0Snapshot::Unchanged(seq));
    }
    let w = mapped.read_u32(OFF_WIDTH);
    let h = mapped.read_u32(OFF_HEIGHT);
    if w == 0 || h == 0 || w > MAX_FB_WIDTH || h > MAX_FB_HEIGHT {
        return Err(format!("invalid HFB0 dimensions {w}x{h}"));
    }
    let stride = mapped.read_u32(OFF_STRIDE) as usize;
    let row_bytes = (w as usize)
        .checked_mul(4)
        .ok_or_else(|| "HFB0 row_bytes overflow".to_string())?;
    if stride < row_bytes {
        return Err(format!("invalid HFB0 stride {stride} < {row_bytes}"));
    }
    let format = match mapped.read_u32(OFF_PIXEL_FORMAT) {
        HFB0_FMT_RGBA => FramePixelFormat::Rgba,
        _ => FramePixelFormat::Bgra,
    };
    let buf_count = mapped.read_u32(OFF_BUFFER_COUNT);
    let active_idx = mapped.load_atomic_u32(OFF_ACTIVE_INDEX, Ordering::Acquire);
    let buf0_off = mapped.read_u64(OFF_BUF0_OFFSET);
    let buf1_off = mapped.read_u64(OFF_BUF1_OFFSET);
    let slot_size = mapped.read_u64(OFF_SLOT_SIZE);

    let buf_off = if buf_count >= 2 && (active_idx & 1) == 1 && buf1_off >= HFB0_HEADER_SIZE as u64
    {
        buf1_off
    } else if buf0_off >= HFB0_HEADER_SIZE as u64 {
        buf0_off
    } else {
        HFB0_HEADER_SIZE as u64
    };

    let needed_bytes = (h as usize - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or_else(|| "HFB0 needed_bytes overflow".to_string())?;
    if slot_size > 0 && (needed_bytes as u64) > slot_size {
        return Err("HFB0 frame exceeds slot_size".into());
    }
    let start = usize::try_from(buf_off).map_err(|_| "HFB0 buf_off overflow".to_string())?;
    if start
        .checked_add(needed_bytes)
        .is_none_or(|end| end > mapped.len)
    {
        return Err("HFB0 frame out of mapped SHM bounds".into());
    }

    let tight_bytes = row_bytes
        .checked_mul(h as usize)
        .ok_or_else(|| "HFB0 tight_bytes overflow".to_string())?;
    let mut data = vec![0u8; tight_bytes];
    if stride == row_bytes {
        // SAFETY: `start + tight_bytes <= mapped.len` verified above.
        unsafe {
            std::ptr::copy_nonoverlapping(
                mapped.base.add(start),
                data.as_mut_ptr(),
                tight_bytes,
            );
        }
    } else {
        for row in 0..(h as usize) {
            let src_off = start + row * stride;
            let dst_off = row * row_bytes;
            // SAFETY: `src_off + row_bytes <= start + needed_bytes <= mapped.len` verified above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    mapped.base.add(src_off),
                    data.as_mut_ptr().add(dst_off),
                    row_bytes,
                );
            }
        }
    }

    Ok(Hfb0Snapshot::Frame {
        frame_seq: seq,
        width: w as u16,
        height: h as u16,
        format,
        data,
    })
}

/// Validates the `shm_path` returned by `vm.framebuffer_info` before opening/mapping.
pub fn validate_hyperion_shm_path(shm_path: &str) -> Result<String, &'static str> {
    validate_safe_local_path(shm_path, &["/dev/shm/hyperion/", "/run/hyperion/", "/tmp/"])
}

#[derive(Debug, Deserialize)]
struct CtlEnvelope {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    ok: Option<bool>,
    #[serde(default)]
    result: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    event: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FramebufferInfoResult {
    shm_path: String,
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
    #[serde(default)]
    #[allow(dead_code)]
    stride: u32,
    #[serde(default)]
    #[allow(dead_code)]
    pixel_format: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    enabled: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct AudioInfoResult {
    #[serde(default)]
    enabled: bool,
    #[serde(default)]
    shm_path: String,
}

#[cfg(unix)]
type SharedAudioShm = Arc<Mutex<Option<Arc<MappedHau0>>>>;

/// Active Hyperion VMM display, HID input, and HAU0 audio bridge for one VM.
pub struct HyperionBridge {
    addr: String,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    frames_captured: Arc<AtomicU64>,
    fb_size: Arc<AtomicU32>,
    target_size: Arc<AtomicU32>,
    cursor_slot: Arc<CursorSlot>,
    input_tx: mpsc::Sender<(InputEvent, Option<(u16, u16)>)>,
    frame_wake: Arc<(Mutex<bool>, Condvar)>,
    #[cfg(unix)]
    audio_shm: SharedAudioShm,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl HyperionBridge {
    pub fn spawn(
        ctl_sock_path: String,
        slot: ExternalFrameSlot,
        target_width: u16,
        target_height: u16,
        audio_publish: Option<AudioPublishFn>,
    ) -> Arc<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let connected = Arc::new(AtomicBool::new(false));
        let frames_captured = Arc::new(AtomicU64::new(0));
        let fb_size = Arc::new(AtomicU32::new(0));
        let target_size = Arc::new(AtomicU32::new(pack_dims(target_width, target_height)));
        let cursor_slot = Arc::new(CursorSlot::new());
        let (input_tx, input_rx) = mpsc::channel::<(InputEvent, Option<(u16, u16)>)>();
        let frame_wake = Arc::new((Mutex::new(false), Condvar::new()));
        #[cfg(unix)]
        let audio_shm: SharedAudioShm = Arc::new(Mutex::new(None));

        let ctl_for_thread = ctl_sock_path.clone();
        let stop_t = Arc::clone(&stop);
        let conn_t = Arc::clone(&connected);
        let frames_t = Arc::clone(&frames_captured);
        let fb_t = Arc::clone(&fb_size);
        let tgt_t = Arc::clone(&target_size);
        let cur_t = Arc::clone(&cursor_slot);
        let wake_t = Arc::clone(&frame_wake);
        #[cfg(unix)]
        let audio_t = Arc::clone(&audio_shm);

        let handle = thread::Builder::new()
            .name("hyperion-bridge".into())
            .spawn(move || {
                #[cfg(unix)]
                run_hyperion_loop(
                    ctl_for_thread,
                    slot,
                    stop_t,
                    conn_t,
                    frames_t,
                    fb_t,
                    tgt_t,
                    cur_t,
                    input_rx,
                    wake_t,
                    audio_publish,
                    audio_t,
                );
                #[cfg(not(unix))]
                run_hyperion_loop(
                    ctl_for_thread,
                    slot,
                    stop_t,
                    conn_t,
                    frames_t,
                    fb_t,
                    tgt_t,
                    cur_t,
                    input_rx,
                    wake_t,
                    audio_publish,
                );
            })
            .expect("failed to spawn hyperion bridge thread");

        Arc::new(Self {
            addr: format!("hyperion:{ctl_sock_path}"),
            stop,
            connected,
            frames_captured,
            fb_size,
            target_size,
            cursor_slot,
            input_tx,
            frame_wake,
            #[cfg(unix)]
            audio_shm,
            worker: Mutex::new(Some(handle)),
        })
    }

    pub fn addr(&self) -> &str {
        &self.addr
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Relaxed)
    }

    pub fn frames_captured(&self) -> u64 {
        self.frames_captured.load(Ordering::Relaxed)
    }

    pub fn fb_size(&self) -> (u16, u16) {
        unpack_dims(self.fb_size.load(Ordering::Relaxed))
    }

    pub fn cursor_slot(&self) -> &Arc<CursorSlot> {
        &self.cursor_slot
    }

    pub fn monitor_layout(&self) -> Vec<MonitorInfo> {
        let (w, h) = self.fb_size();
        if w > 0 && h > 0 {
            vec![MonitorInfo {
                id: 0,
                name: "Hyperion Display 0".into(),
                width: w,
                height: h,
                x: 0,
                y: 0,
                primary: true,
            }]
        } else {
            Vec::new()
        }
    }

    pub fn set_target_size(&self, width: u16, height: u16) {
        self.target_size
            .store(pack_dims(width, height), Ordering::Relaxed);
    }

    pub fn send_input(&self, event: &InputEvent) {
        self.send_input_with_source_size(event, None);
    }

    pub fn send_input_with_source_size(&self, event: &InputEvent, src_size: Option<(u16, u16)>) {
        if let InputEvent::Resize { width, height } = event {
            let w = (*width).clamp(640, 3840) & !1;
            let h = (*height).clamp(480, 2160) & !1;
            self.set_target_size(w, h);
        }
        let _ = self.input_tx.send((event.clone(), src_size));
        let (lock, cvar) = &*self.frame_wake;
        if let Ok(mut woken) = lock.lock() {
            *woken = true;
            cvar.notify_one();
        }
    }

    /// Writes client microphone PCM S16LE into the VM's `HAU0` capture ring.
    /// Non-blocking; returns `true` when `HAU0` audio is attached, `false` otherwise.
    pub fn push_audio_in(&self, pkt: &AudioPacket) -> bool {
        #[cfg(unix)]
        {
            let shm = self.audio_shm.lock().ok().and_then(|g| g.clone());
            match shm {
                Some(audio) => audio.push_capture_pcm(pkt),
                None => false,
            }
        }
        #[cfg(not(unix))]
        {
            let _ = pkt;
            false
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        {
            let (lock, cvar) = &*self.frame_wake;
            if let Ok(mut g) = lock.lock() {
                *g = true;
                cvar.notify_all();
            }
        }
        if let Ok(mut h) = self.worker.lock() {
            if let Some(handle) = h.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for HyperionBridge {
    fn drop(&mut self) {
        self.stop();
    }
}

#[derive(Default)]
struct StylusButtonState {
    tip_down: bool,
    right_down: bool,
    middle_down: bool,
}

fn map_abs_coords(
    x: i32,
    y: i32,
    fb_size: &AtomicU32,
    target_size: &AtomicU32,
    src_size: Option<(u16, u16)>,
) -> Option<(i32, i32, u16, u16)> {
    let (fb_w, fb_h) = unpack_dims(fb_size.load(Ordering::Relaxed));
    if fb_w == 0 || fb_h == 0 {
        return None;
    }
    let (tgt_w, tgt_h) = src_size
        .filter(|&(w, h)| w > 0 && h > 0)
        .unwrap_or_else(|| unpack_dims(target_size.load(Ordering::Relaxed)));
    let max_x = fb_w.saturating_sub(1) as u64;
    let max_y = fb_h.saturating_sub(1) as u64;
    let (px, py) = if tgt_w > 0 && tgt_h > 0 && (tgt_w != fb_w || tgt_h != fb_h) {
        (
            (x.max(0) as u64 * fb_w as u64 / tgt_w as u64).min(max_x),
            (y.max(0) as u64 * fb_h as u64 / tgt_h as u64).min(max_y),
        )
    } else {
        (
            (x.max(0) as u64).min(max_x),
            (y.max(0) as u64).min(max_y),
        )
    };
    let abs_x = (px * 32_767)
        .checked_div(max_x)
        .map_or(0, |v| v.min(32_767) as u16);
    let abs_y = (py * 32_767)
        .checked_div(max_y)
        .map_or(0, |v| v.min(32_767) as u16);
    Some((px as i32, py as i32, abs_x, abs_y))
}

fn coalesce_input_batch(
    pending_batch: &mut Vec<(InputEvent, Option<(u16, u16)>)>,
    ev: InputEvent,
    src_sz: Option<(u16, u16)>,
) {
    if let (
        Some((
            InputEvent::MouseMove {
                x: px,
                y: py,
                absolute: pabs,
            },
            psrc,
        )),
        InputEvent::MouseMove { x, y, absolute },
    ) = (pending_batch.last_mut(), &ev)
    {
        if *pabs == *absolute {
            if *absolute {
                *px = *x;
                *py = *y;
                *psrc = src_sz;
            } else {
                *px = px.saturating_add(*x);
                *py = py.saturating_add(*y);
            }
            return;
        }
    }
    if let (
        Some((
            InputEvent::Stylus {
                x: px,
                y: py,
                pressure: pp,
                tilt_x: ptx,
                tilt_y: pty,
                buttons: pb,
                in_range: pr,
            },
            psrc,
        )),
        InputEvent::Stylus {
            x,
            y,
            pressure,
            tilt_x,
            tilt_y,
            buttons,
            in_range,
        },
    ) = (pending_batch.last_mut(), &ev)
    {
        if (*pp > 0.0) == (*pressure > 0.0) && *pb == *buttons && *pr == *in_range {
            *px = *x;
            *py = *y;
            *pp = *pressure;
            *ptx = *tilt_x;
            *pty = *tilt_y;
            *psrc = src_sz;
            return;
        }
    }
    pending_batch.push((ev, src_sz));
}

fn append_ndjson_for_input(
    out: &mut String,
    req_seq: &mut u64,
    ev: &InputEvent,
    src_size: Option<(u16, u16)>,
    fb_size: &AtomicU32,
    target_size: &AtomicU32,
    stylus: &mut StylusButtonState,
) {
    use std::fmt::Write as _;
    let mut next_id = || {
        *req_seq = req_seq.wrapping_add(1);
        *req_seq
    };

    match ev {
        InputEvent::Key { scancode, pressed } => {
            if *scancode > 0 && *scancode <= 0xFF {
                let id = next_id();
                let _ = writeln!(
                    out,
                    r#"{{"id":"in-{id}","op":"vm.inject_input","kind":"key","scancode":{scancode},"pressed":{pressed}}}"#
                );
            }
        }
        InputEvent::MouseMove { x, y, absolute } => {
            if *absolute {
                if let Some((px, py, abs_x, abs_y)) =
                    map_abs_coords(*x, *y, fb_size, target_size, src_size)
                {
                    let id = next_id();
                    let _ = writeln!(
                        out,
                        r#"{{"id":"in-{id}","op":"vm.inject_input","kind":"mouse_move","x":{px},"y":{py},"absolute":true,"abs_x":{abs_x},"abs_y":{abs_y}}}"#
                    );
                }
            } else if *x != 0 || *y != 0 {
                let id = next_id();
                let _ = writeln!(
                    out,
                    r#"{{"id":"in-{id}","op":"vm.inject_input","kind":"mouse_move","x":{x},"y":{y},"absolute":false,"abs_x":0,"abs_y":0}}"#
                );
            }
        }
        InputEvent::MouseButton { button, pressed } => {
            if *button <= 5 {
                let id = next_id();
                let _ = writeln!(
                    out,
                    r#"{{"id":"in-{id}","op":"vm.inject_input","kind":"mouse_button","button":{button},"pressed":{pressed}}}"#
                );
            }
        }
        InputEvent::MouseWheel { dx, dy } => {
            if *dx != 0 || *dy != 0 {
                let id = next_id();
                let _ = writeln!(
                    out,
                    r#"{{"id":"in-{id}","op":"vm.inject_input","kind":"mouse_wheel","dx":{dx},"dy":{dy}}}"#
                );
            }
        }
        InputEvent::Stylus {
            x,
            y,
            pressure,
            buttons,
            in_range,
            ..
        } => {
            if *in_range || *pressure > 0.0 {
                if let Some((px, py, abs_x, abs_y)) =
                    map_abs_coords(*x, *y, fb_size, target_size, src_size)
                {
                    let id = next_id();
                    let _ = writeln!(
                        out,
                        r#"{{"id":"in-{id}","op":"vm.inject_input","kind":"mouse_move","x":{px},"y":{py},"absolute":true,"abs_x":{abs_x},"abs_y":{abs_y}}}"#
                    );
                }
            }
            let tip_down = *in_range && (*pressure > 0.0 || (*buttons & 1) != 0);
            let right_down = *in_range && (*buttons & 2) != 0;
            let middle_down = *in_range && (*buttons & 4) != 0;
            for (btn, was_down, now_down) in [
                (1u8, &mut stylus.tip_down, tip_down),
                (3u8, &mut stylus.right_down, right_down),
                (2u8, &mut stylus.middle_down, middle_down),
            ] {
                if now_down != *was_down {
                    *was_down = now_down;
                    let id = next_id();
                    let _ = writeln!(
                        out,
                        r#"{{"id":"in-{id}","op":"vm.inject_input","kind":"mouse_button","button":{btn},"pressed":{now_down}}}"#
                    );
                }
            }
        }
        InputEvent::Resize { width, height } => {
            let w = (*width).clamp(640, 3840) & !1;
            let h = (*height).clamp(480, 2160) & !1;
            let id = next_id();
            let _ = writeln!(
                out,
                r#"{{"id":"rs-{id}","op":"vm.set_display_size","width":{w},"height":{h}}}"#
            );
        }
        InputEvent::Clipboard { .. } | InputEvent::SelectDisplay { .. } => {}
    }
}

#[cfg(unix)]
struct MappedHfb0 {
    base: *const u8,
    len: usize,
    _file: std::fs::File,
}

#[cfg(unix)]
unsafe impl Send for MappedHfb0 {}
#[cfg(unix)]
unsafe impl Sync for MappedHfb0 {}

#[cfg(unix)]
impl Drop for MappedHfb0 {
    fn drop(&mut self) {
        // SAFETY: `self.base` and `self.len` came from a successful `libc::mmap` call.
        unsafe {
            let _ = libc::munmap(self.base as *mut libc::c_void, self.len);
        }
    }
}

#[cfg(unix)]
impl MappedHfb0 {
    fn open(path: &Path) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;

        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
            .map_err(|e| format!("open HFB0 SHM '{}' failed: {e}", path.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("stat HFB0 SHM '{}' failed: {e}", path.display()))?;
        let raw_len = meta.len();
        if raw_len < HFB0_HEADER_SIZE as u64 || raw_len > MAX_SHM_FILE_BYTES {
            return Err(format!(
                "invalid HFB0 SHM size {raw_len} bytes (expected {}..={})",
                HFB0_HEADER_SIZE, MAX_SHM_FILE_BYTES
            ));
        }
        let len = raw_len as usize;
        // SAFETY: `file` is a valid open file descriptor of at least `len` bytes.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return Err(format!(
                "mmap HFB0 SHM '{}' failed: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        let mapped = Self {
            base: ptr.cast::<u8>(),
            len,
            _file: file,
        };
        mapped.validate_header()?;
        Ok(mapped)
    }

    #[inline]
    fn read_u32(&self, off: usize) -> u32 {
        debug_assert!(off + 4 <= self.len);
        // SAFETY: `off + 4 <= self.len`, `base` is page-aligned, volatile read avoids `&T` UB.
        let raw = unsafe { std::ptr::read_volatile(self.base.add(off).cast::<[u8; 4]>()) };
        u32::from_le_bytes(raw)
    }

    #[inline]
    fn read_i32(&self, off: usize) -> i32 {
        self.read_u32(off) as i32
    }

    #[inline]
    fn read_u64(&self, off: usize) -> u64 {
        debug_assert!(off + 8 <= self.len);
        // SAFETY: `off + 8 <= self.len`, volatile read avoids `&T` UB.
        let raw = unsafe { std::ptr::read_volatile(self.base.add(off).cast::<[u8; 8]>()) };
        u64::from_le_bytes(raw)
    }

    #[inline]
    fn load_atomic_u32(&self, off: usize, order: Ordering) -> u32 {
        debug_assert!(off + 4 <= self.len && off.is_multiple_of(4));
        // SAFETY: `base` is page-aligned and `off` is 4-byte aligned within `self.len`.
        unsafe { (&*self.base.add(off).cast::<AtomicU32>()).load(order) }
    }

    #[inline]
    fn load_atomic_u64(&self, off: usize, order: Ordering) -> u64 {
        debug_assert!(off + 8 <= self.len && off.is_multiple_of(8));
        // SAFETY: `base` is page-aligned and `off` is 8-byte aligned within `self.len`.
        unsafe { (&*self.base.add(off).cast::<AtomicU64>()).load(order) }
    }

    fn validate_header(&self) -> Result<(), String> {
        let magic = self.read_u32(OFF_MAGIC);
        if !is_valid_hfb0_magic(magic) {
            return Err(format!("bad HFB0 magic: 0x{magic:08x}"));
        }
        let version = self.read_u32(OFF_VERSION);
        if version != HFB0_VERSION {
            return Err(format!(
                "unsupported HFB0 version {version} (expected {HFB0_VERSION})"
            ));
        }
        Ok(())
    }

    fn is_shutdown(&self) -> bool {
        (self.load_atomic_u32(OFF_FLAGS, Ordering::Acquire) & HFB0_FLAG_SHUTDOWN) != 0
    }

    fn current_dims(&self) -> (u16, u16) {
        let w = self.read_u32(OFF_WIDTH).min(MAX_FB_WIDTH) as u16;
        let h = self.read_u32(OFF_HEIGHT).min(MAX_FB_HEIGHT) as u16;
        (w, h)
    }

    fn try_read_cursor(&self, last_cursor_seq: &mut u32) -> Option<CursorShapePacket> {
        let cseq = self.load_atomic_u32(OFF_CURSOR_SEQ, Ordering::Acquire);
        if cseq == 0 || cseq == *last_cursor_seq {
            return None;
        }
        *last_cursor_seq = cseq;
        let flags = self.load_atomic_u32(OFF_FLAGS, Ordering::Acquire);
        let visible = (flags & HFB0_FLAG_CURSOR_VISIBLE) != 0;
        let cw = self.read_u32(OFF_CURSOR_W);
        let ch = self.read_u32(OFF_CURSOR_H);
        let hot_x = self.read_i32(OFF_CURSOR_HOT_X).max(0) as u16;
        let hot_y = self.read_i32(OFF_CURSOR_HOT_Y).max(0) as u16;
        let offset = self.read_u64(OFF_CURSOR_OFFSET);

        if !visible || cw == 0 || ch == 0 || offset == 0 {
            return Some(CursorShapePacket {
                width: 0,
                height: 0,
                hotspot_x: 0,
                hotspot_y: 0,
                visible: false,
                rgba: Vec::new(),
            });
        }
        if cw > MAX_CURSOR_DIM as u32 || ch > MAX_CURSOR_DIM as u32 {
            return None;
        }
        let byte_len = (cw as usize).checked_mul(ch as usize)?.checked_mul(4)?;
        let start = usize::try_from(offset).ok()?;
        if start < HFB0_HEADER_SIZE || start.checked_add(byte_len)? > self.len {
            return None;
        }
        let mut rgba = vec![0u8; byte_len];
        // SAFETY: `start..start+byte_len` is strictly within the mapped SHM region.
        unsafe {
            std::ptr::copy_nonoverlapping(self.base.add(start), rgba.as_mut_ptr(), byte_len);
        }
        Some(CursorShapePacket {
            width: cw as u16,
            height: ch as u16,
            hotspot_x: hot_x,
            hotspot_y: hot_y,
            visible: true,
            rgba,
        })
    }

    fn try_capture_frame(
        &self,
        last_seq: &mut u64,
        skip_pixel_copy: bool,
        pool: &mut FrameBufPool,
        scratch: &mut Vec<u8>,
        target_size: (u16, u16),
    ) -> Option<CapturedFrame> {
        let seq = self.load_atomic_u64(OFF_FRAME_SEQ, Ordering::Acquire);
        if seq == 0 || seq == *last_seq {
            return None;
        }

        let w = self.read_u32(OFF_WIDTH);
        let h = self.read_u32(OFF_HEIGHT);
        if w == 0 || h == 0 || w > MAX_FB_WIDTH || h > MAX_FB_HEIGHT {
            return None;
        }
        let fb_w = w as u16;
        let fb_h = h as u16;

        if skip_pixel_copy {
            *last_seq = seq;
            return Some(CapturedFrame::DimsOnly(fb_w, fb_h));
        }

        let stride = self.read_u32(OFF_STRIDE) as usize;
        let row_bytes = (w as usize).checked_mul(4)?;
        if stride < row_bytes {
            return None;
        }
        let fmt = match self.read_u32(OFF_PIXEL_FORMAT) {
            HFB0_FMT_RGBA => FramePixelFormat::Rgba,
            _ => FramePixelFormat::Bgra,
        };
        let buf_count = self.read_u32(OFF_BUFFER_COUNT);
        let active_idx = self.load_atomic_u32(OFF_ACTIVE_INDEX, Ordering::Acquire);
        let buf0_off = self.read_u64(OFF_BUF0_OFFSET);
        let buf1_off = self.read_u64(OFF_BUF1_OFFSET);
        let slot_size = self.read_u64(OFF_SLOT_SIZE);

        let buf_off = if buf_count >= 2 && (active_idx & 1) == 1 && buf1_off >= HFB0_HEADER_SIZE as u64
        {
            buf1_off
        } else if buf0_off >= HFB0_HEADER_SIZE as u64 {
            buf0_off
        } else {
            HFB0_HEADER_SIZE as u64
        };

        let needed_bytes = (h as usize - 1)
            .checked_mul(stride)?
            .checked_add(row_bytes)?;
        if slot_size > 0 && (needed_bytes as u64) > slot_size {
            return None;
        }
        let start = usize::try_from(buf_off).ok()?;
        if start.checked_add(needed_bytes)? > self.len {
            return None;
        }

        let tight_bytes = row_bytes.checked_mul(h as usize)?;
        let (tw, th) = target_size;
        let need_scale = tw > 0 && th > 0 && (tw != fb_w || th != fb_h);

        let copy_tight_into = |dst: &mut Vec<u8>| {
            dst.resize(tight_bytes, 0);
            if stride == row_bytes {
                // SAFETY: `start + tight_bytes <= self.len`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.base.add(start),
                        dst.as_mut_ptr(),
                        tight_bytes,
                    );
                }
            } else {
                for row in 0..(h as usize) {
                    let src_off = start + row * stride;
                    let dst_off = row * row_bytes;
                    // SAFETY: `src_off + row_bytes <= start + needed_bytes <= self.len`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.base.add(src_off),
                            dst.as_mut_ptr().add(dst_off),
                            row_bytes,
                        );
                    }
                }
            }
        };

        let (out_w, out_h, arc) = if need_scale {
            copy_tight_into(scratch);
            let arc = pool.fill_and_clone(|dst| {
                scale_bgra_nearest_into(scratch, fb_w, fb_h, tw, th, dst);
            });
            (tw, th, arc)
        } else {
            let arc = pool.fill_and_clone(copy_tight_into);
            (fb_w, fb_h, arc)
        };

        *last_seq = seq;
        Some(CapturedFrame::Frame {
            fb_w,
            fb_h,
            out_w,
            out_h,
            format: fmt,
            data: arc,
        })
    }
}

#[cfg(unix)]
enum CapturedFrame {
    DimsOnly(u16, u16),
    Frame {
        fb_w: u16,
        fb_h: u16,
        out_w: u16,
        out_h: u16,
        format: FramePixelFormat,
        data: Arc<Vec<u8>>,
    },
}

#[cfg(unix)]
struct MappedHau0 {
    base: *mut u8,
    len: usize,
    pb_ring_offset: usize,
    pb_ring_size: usize,
    cap_ring_offset: usize,
    cap_ring_size: usize,
    cap_write_lock: Mutex<()>,
    _file: std::fs::File,
}

#[cfg(unix)]
unsafe impl Send for MappedHau0 {}
#[cfg(unix)]
unsafe impl Sync for MappedHau0 {}

#[cfg(unix)]
impl Drop for MappedHau0 {
    fn drop(&mut self) {
        // SAFETY: `self.base` and `self.len` came from a successful `libc::mmap` call.
        unsafe {
            let _ = libc::munmap(self.base.cast::<libc::c_void>(), self.len);
        }
    }
}

#[cfg(unix)]
impl MappedHau0 {
    fn open(path: &Path) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;

        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
            .map_err(|e| format!("open HAU0 SHM '{}' failed: {e}", path.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("stat HAU0 SHM '{}' failed: {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("HAU0 SHM '{}' is not a regular file", path.display()));
        }
        let raw_len = meta.len();
        if raw_len < HAU0_HEADER_SIZE as u64 || raw_len > HAU0_MAX_FILE_BYTES {
            return Err(format!(
                "invalid HAU0 SHM size {raw_len} bytes (expected {}..={})",
                HAU0_HEADER_SIZE, HAU0_MAX_FILE_BYTES
            ));
        }
        let len = raw_len as usize;
        // SAFETY: `file` is a valid open read-write file descriptor of at least `len` bytes.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return Err(format!(
                "mmap HAU0 SHM '{}' failed: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }

        let mut mapped = Self {
            base: ptr.cast::<u8>(),
            len,
            pb_ring_offset: 0,
            pb_ring_size: 0,
            cap_ring_offset: 0,
            cap_ring_size: 0,
            cap_write_lock: Mutex::new(()),
            _file: file,
        };
        mapped.validate_and_init_rings()?;
        Ok(mapped)
    }

    #[inline]
    fn read_u32(&self, off: usize) -> u32 {
        debug_assert!(off + 4 <= self.len);
        // SAFETY: `off + 4 <= self.len`, `base` is page-aligned.
        let raw = unsafe { std::ptr::read_volatile(self.base.add(off).cast::<[u8; 4]>()) };
        u32::from_le_bytes(raw)
    }

    #[inline]
    fn read_u64(&self, off: usize) -> u64 {
        debug_assert!(off + 8 <= self.len);
        // SAFETY: `off + 8 <= self.len`, `base` is page-aligned.
        let raw = unsafe { std::ptr::read_volatile(self.base.add(off).cast::<[u8; 8]>()) };
        u64::from_le_bytes(raw)
    }

    #[inline]
    fn load_atomic_u32(&self, off: usize, order: Ordering) -> u32 {
        debug_assert!(off + 4 <= self.len && off.is_multiple_of(4));
        // SAFETY: `base` is page-aligned and `off` is 4-byte aligned within `self.len`.
        unsafe { (&*self.base.add(off).cast::<AtomicU32>()).load(order) }
    }

    #[inline]
    fn load_atomic_u64(&self, off: usize, order: Ordering) -> u64 {
        debug_assert!(off + 8 <= self.len && off.is_multiple_of(8));
        // SAFETY: `base` is page-aligned and `off` is 8-byte aligned within `self.len`.
        unsafe { (&*self.base.add(off).cast::<AtomicU64>()).load(order) }
    }

    #[inline]
    fn store_atomic_u64(&self, off: usize, val: u64, order: Ordering) {
        debug_assert!(off + 8 <= self.len && off.is_multiple_of(8));
        // SAFETY: `base` is page-aligned, `PROT_WRITE` mapped, and `off` is 8-byte aligned.
        unsafe { (&*self.base.add(off).cast::<AtomicU64>()).store(val, order) }
    }

    fn validate_and_init_rings(&mut self) -> Result<(), String> {
        let magic = self.read_u32(HAU0_OFF_MAGIC);
        if !is_valid_hau0_magic(magic) {
            return Err(format!("bad HAU0 magic: 0x{magic:08x}"));
        }
        let version = self.read_u32(HAU0_OFF_VERSION);
        if version != HAU0_VERSION {
            return Err(format!(
                "unsupported HAU0 version {version} (expected {HAU0_VERSION})"
            ));
        }

        let pb_off = usize::try_from(self.read_u64(HAU0_OFF_PB_RING_OFFSET))
            .map_err(|_| "invalid HAU0 pb_ring_offset")?;
        let pb_size = usize::try_from(self.read_u64(HAU0_OFF_PB_RING_SIZE))
            .map_err(|_| "invalid HAU0 pb_ring_size")?;
        let cap_off = usize::try_from(self.read_u64(HAU0_OFF_CAP_RING_OFFSET))
            .map_err(|_| "invalid HAU0 cap_ring_offset")?;
        let cap_size = usize::try_from(self.read_u64(HAU0_OFF_CAP_RING_SIZE))
            .map_err(|_| "invalid HAU0 cap_ring_size")?;

        if pb_off < HAU0_HEADER_SIZE
            || pb_size < HAU0_MIN_RING_BYTES
            || !pb_size.is_power_of_two()
            || pb_off.checked_add(pb_size).is_none_or(|end| end > self.len)
        {
            return Err(format!(
                "invalid HAU0 playback ring bounds: off=0x{pb_off:x} size=0x{pb_size:x} len=0x{:x}",
                self.len
            ));
        }
        if cap_off < HAU0_HEADER_SIZE
            || cap_size < HAU0_MIN_RING_BYTES
            || !cap_size.is_power_of_two()
            || cap_off
                .checked_add(cap_size)
                .is_none_or(|end| end > self.len)
        {
            return Err(format!(
                "invalid HAU0 capture ring bounds: off=0x{cap_off:x} size=0x{cap_size:x} len=0x{:x}",
                self.len
            ));
        }
        if pb_off + pb_size > cap_off && cap_off + cap_size > pb_off {
            return Err("HAU0 playback and capture rings overlap".into());
        }

        self.pb_ring_offset = pb_off;
        self.pb_ring_size = pb_size;
        self.cap_ring_offset = cap_off;
        self.cap_ring_size = cap_size;
        Ok(())
    }

    fn is_shutdown(&self) -> bool {
        (self.load_atomic_u32(HAU0_OFF_FLAGS, Ordering::Acquire) & HAU0_FLAG_SHUTDOWN) != 0
    }

    /// Drains ready PCM S16LE playback chunks from the `HAU0` playback ring into `emit`.
    /// Tear-free even if the producer laps a paused reader.
    fn drain_playback_chunks(
        &self,
        local_read_pos: &mut u64,
        initialized: &mut bool,
        last_format_gen: &mut u32,
        last_ts_us: &mut u64,
        mut emit: impl FnMut(AudioPacket),
    ) -> usize {
        let flags = self.load_atomic_u32(HAU0_OFF_FLAGS, Ordering::Acquire);
        let wpos = self.load_atomic_u64(HAU0_OFF_PB_WRITE_POS, Ordering::Acquire);

        if !*initialized {
            *local_read_pos = wpos;
            *initialized = true;
            self.store_atomic_u64(HAU0_OFF_PB_READ_POS, wpos, Ordering::Release);
            return 0;
        }

        if (flags & HAU0_FLAG_SHUTDOWN) != 0 {
            return 0;
        }

        let muted = self.load_atomic_u32(HAU0_OFF_PB_MUTED, Ordering::Acquire) != 0;
        if (flags & HAU0_FLAG_PLAYBACK_ACTIVE) == 0 || muted {
            if *local_read_pos != wpos {
                *local_read_pos = wpos;
                self.store_atomic_u64(HAU0_OFF_PB_READ_POS, wpos, Ordering::Release);
            }
            return 0;
        }

        let fmt_gen = self.load_atomic_u32(HAU0_OFF_PB_FORMAT_GEN, Ordering::Acquire);
        let sample_rate = self.load_atomic_u32(HAU0_OFF_PB_SAMPLE_RATE, Ordering::Acquire);
        let channels = self.load_atomic_u32(HAU0_OFF_PB_CHANNELS, Ordering::Acquire);
        let fmt = self.load_atomic_u32(HAU0_OFF_PB_FORMAT, Ordering::Acquire);
        if fmt != HAU0_FMT_PCM_S16LE
            || !(8_000..=192_000).contains(&sample_rate)
            || !(1..=2).contains(&channels)
        {
            if *local_read_pos != wpos {
                *local_read_pos = wpos;
                self.store_atomic_u64(HAU0_OFF_PB_READ_POS, wpos, Ordering::Release);
            }
            return 0;
        }

        let frame_bytes = (channels as usize) * 2;
        if fmt_gen != *last_format_gen {
            *last_format_gen = fmt_gen;
        }

        // If `wpos` moved backwards (e.g. guest warm reboot reset ring cursors), resync.
        if wpos < *local_read_pos {
            *local_read_pos = wpos;
            self.store_atomic_u64(HAU0_OFF_PB_READ_POS, wpos, Ordering::Release);
            return 0;
        }

        // Smooth low-jitter draining: emit once >= 4 ms of PCM is ready, capping each
        // packet to <= 10 ms (or header `period_frames` when smaller) so packets arrive
        // continuously instead of stalling for an exact 10 ms boundary.
        let period_frames = self.load_atomic_u32(HAU0_OFF_PB_PERIOD_FRAMES, Ordering::Acquire);
        let max_10ms_frames = (sample_rate as usize / 100).max(64);
        let max_frames = if (64..=4800).contains(&period_frames) {
            (period_frames as usize).min(max_10ms_frames)
        } else {
            max_10ms_frames
        };
        let max_chunk_bytes = ((max_frames * frame_bytes)
            .min(MAX_PLAYBACK_CHUNK_BYTES)
            .min(self.pb_ring_size / 2)
            / frame_bytes)
            .max(1)
            * frame_bytes;
        let min_4ms_frames = ((sample_rate as usize * 4) / 1000).max(32);
        let min_chunk_bytes = ((min_4ms_frames * frame_bytes)
            .min(max_chunk_bytes)
            / frame_bytes)
            .max(1)
            * frame_bytes;

        let mut avail = wpos.wrapping_sub(*local_read_pos);
        if avail > self.pb_ring_size as u64 {
            // Overrun: snap forward keeping at most ~20ms of recent audio, frame-aligned.
            let keep =
                ((max_chunk_bytes * 2).min(self.pb_ring_size / 4) / frame_bytes) * frame_bytes;
            let raw_start = wpos.saturating_sub(keep as u64);
            let rem = (raw_start % (frame_bytes as u64)) as usize;
            *local_read_pos = raw_start.saturating_add(((frame_bytes - rem) % frame_bytes) as u64);
            if *local_read_pos > wpos {
                *local_read_pos = wpos;
            }
            avail = wpos.wrapping_sub(*local_read_pos);
        }

        let pb_mask = self.pb_ring_size - 1;
        let mut emitted = 0usize;
        while avail >= min_chunk_bytes as u64 && emitted < MAX_PLAYBACK_CHUNKS_PER_TICK {
            let take_bytes =
                ((avail as usize).min(max_chunk_bytes) / frame_bytes).max(1) * frame_bytes;
            let start_read = *local_read_pos;
            let ring_idx = (start_read as usize) & pb_mask;
            let first = (self.pb_ring_size - ring_idx).min(take_bytes);
            let second = take_bytes - first;

            let mut data = vec![0u8; take_bytes];
            // SAFETY: `pb_ring_offset..pb_ring_offset+pb_ring_size <= self.len` validated on open.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.base.add(self.pb_ring_offset + ring_idx),
                    data.as_mut_ptr(),
                    first,
                );
                if second > 0 {
                    std::ptr::copy_nonoverlapping(
                        self.base.add(self.pb_ring_offset),
                        data.as_mut_ptr().add(first),
                        second,
                    );
                }
            }

            // Tear-free check: confirm producer has not overwritten `start_read` while copying.
            std::sync::atomic::fence(Ordering::Acquire);
            let wpos_after = self.load_atomic_u64(HAU0_OFF_PB_WRITE_POS, Ordering::Acquire);
            if wpos_after < start_read
                || wpos_after.wrapping_sub(start_read) > self.pb_ring_size as u64
            {
                *local_read_pos = wpos_after;
                self.store_atomic_u64(HAU0_OFF_PB_READ_POS, wpos_after, Ordering::Release);
                break;
            }

            let next_pos = start_read.wrapping_add(take_bytes as u64);
            *local_read_pos = next_pos;
            self.store_atomic_u64(HAU0_OFF_PB_READ_POS, next_pos, Ordering::Release);
            avail = wpos_after.wrapping_sub(next_pos);

            // Keep timestamps strictly monotonic across multi-chunk drains while reflecting
            // remaining buffered audio time.
            let rem_frames = (avail as usize / frame_bytes) as u64;
            let rem_us = rem_frames.saturating_mul(1_000_000) / (sample_rate as u64);
            let candidate_ts = now_us().saturating_sub(rem_us);
            let ts = if *last_ts_us > 0 && candidate_ts <= *last_ts_us {
                last_ts_us.saturating_add(1)
            } else {
                candidate_ts
            };
            *last_ts_us = ts;

            emit(AudioPacket {
                codec: AudioCodec::PcmS16Le,
                channels: channels as u8,
                sample_rate,
                timestamp_us: ts,
                data,
            });
            emitted += 1;
        }
        emitted
    }

    /// Writes host microphone PCM S16LE into the `HAU0` capture ring.
    /// Non-blocking; drops excess packets if capture backlog exceeds 160ms.
    fn push_capture_pcm(&self, pkt: &AudioPacket) -> bool {
        let flags = self.load_atomic_u32(HAU0_OFF_FLAGS, Ordering::Acquire);
        if (flags & HAU0_FLAG_SHUTDOWN) != 0 {
            return false;
        }
        if pkt.codec != AudioCodec::PcmS16Le
            || pkt.data.is_empty()
            || !(1..=2).contains(&pkt.channels)
            || !(8_000..=192_000).contains(&pkt.sample_rate)
        {
            return true;
        }
        if (flags & HAU0_FLAG_CAPTURE_ACTIVE) == 0 {
            return true;
        }

        let dst_fmt = self.load_atomic_u32(HAU0_OFF_CAP_FORMAT, Ordering::Acquire);
        if dst_fmt != HAU0_FMT_PCM_S16LE {
            return true;
        }
        let raw_dst_rate = self.load_atomic_u32(HAU0_OFF_CAP_SAMPLE_RATE, Ordering::Acquire);
        let dst_rate = if (8_000..=192_000).contains(&raw_dst_rate) {
            raw_dst_rate
        } else {
            48_000
        };
        let raw_dst_ch = self.load_atomic_u32(HAU0_OFF_CAP_CHANNELS, Ordering::Acquire);
        let dst_ch = if (1..=2).contains(&raw_dst_ch) {
            raw_dst_ch as u8
        } else {
            2
        };

        let converted = convert_pcm_s16le(&pkt.data, pkt.sample_rate, pkt.channels, dst_rate, dst_ch);
        if converted.is_empty() {
            return true;
        }

        let frame_bytes = (dst_ch as usize) * 2;
        let aligned_len = (converted.len() / frame_bytes) * frame_bytes;
        if aligned_len == 0 {
            return true;
        }
        let bytes = &converted[..aligned_len];

        let Ok(_guard) = self.cap_write_lock.lock() else {
            return true;
        };
        let wpos = self.load_atomic_u64(HAU0_OFF_CAP_WRITE_POS, Ordering::Acquire);
        let rpos = self.load_atomic_u64(HAU0_OFF_CAP_READ_POS, Ordering::Acquire);

        let max_backlog = (((dst_rate as u64) * MAX_CAPTURE_BACKLOG_MS / 1000) as usize
            * frame_bytes)
            .min(self.cap_ring_size)
            .max(frame_bytes);
        let buffered = wpos.saturating_sub(rpos) as usize;
        if buffered.saturating_add(bytes.len()) > max_backlog {
            return true;
        }

        let cap_mask = self.cap_ring_size - 1;
        let ring_idx = (wpos as usize) & cap_mask;
        let first = (self.cap_ring_size - ring_idx).min(bytes.len());
        let second = bytes.len() - first;

        // SAFETY: `cap_ring_offset..cap_ring_offset+cap_ring_size <= self.len` validated on open.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.base.add(self.cap_ring_offset + ring_idx),
                first,
            );
            if second > 0 {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(first),
                    self.base.add(self.cap_ring_offset),
                    second,
                );
            }
        }

        self.store_atomic_u64(
            HAU0_OFF_CAP_WRITE_POS,
            wpos.wrapping_add(bytes.len() as u64),
            Ordering::Release,
        );
        true
    }
}

/// Converts interleaved PCM S16LE between `(src_rate, src_ch)` and `(dst_rate, dst_ch)`.
/// Zero-copy borrow when rate and channel count already match (48 kHz stereo fast path).
#[cfg(unix)]
fn convert_pcm_s16le<'a>(
    src: &'a [u8],
    src_rate: u32,
    src_ch: u8,
    dst_rate: u32,
    dst_ch: u8,
) -> Cow<'a, [u8]> {
    let in_ch = (src_ch as usize).clamp(1, 2);
    let out_ch = (dst_ch as usize).clamp(1, 2);
    let in_frame_bytes = in_ch * 2;
    let in_frames = src.len() / in_frame_bytes;
    if in_frames == 0 {
        return Cow::Borrowed(&[]);
    }
    if src_rate == dst_rate && in_ch == out_ch {
        return Cow::Borrowed(&src[..in_frames * in_frame_bytes]);
    }

    let read_sample = |frame: usize, ch: usize| -> i32 {
        let f = frame.min(in_frames - 1);
        let c = if in_ch == 1 { 0 } else { ch.min(1) };
        let off = (f * in_ch + c) * 2;
        i16::from_le_bytes([src[off], src[off + 1]]) as i32
    };

    let sample_for_out_ch = |frame: usize, ch: usize| -> i32 {
        if out_ch == 1 && in_ch == 2 {
            (read_sample(frame, 0) + read_sample(frame, 1)) / 2
        } else {
            read_sample(frame, ch)
        }
    };

    let out_frames = if src_rate == dst_rate {
        in_frames
    } else {
        (((in_frames as u64) * (dst_rate as u64) + (src_rate as u64 / 2)) / (src_rate as u64))
            .max(1) as usize
    };
    let mut out = Vec::with_capacity(out_frames * out_ch * 2);
    let ratio = (src_rate as f64) / (dst_rate as f64);

    for i in 0..out_frames {
        let pos = (i as f64) * ratio;
        let idx0 = (pos.floor() as usize).min(in_frames - 1);
        let idx1 = (idx0 + 1).min(in_frames - 1);
        let frac = pos - (idx0 as f64);
        for c in 0..out_ch {
            let s0 = sample_for_out_ch(idx0, c) as f64;
            let s1 = sample_for_out_ch(idx1, c) as f64;
            let val = (s0 + (s1 - s0) * frac)
                .round()
                .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
            out.extend_from_slice(&val.to_le_bytes());
        }
    }
    Cow::Owned(out)
}

#[cfg(unix)]
fn query_audio_info(
    stream: &mut std::os::unix::net::UnixStream,
    reader: &mut impl std::io::BufRead,
) -> Option<AudioInfoResult> {
    use std::io::Write as _;

    let req = "{\"id\":\"audio-info-1\",\"op\":\"vm.audio_info\"}\n";
    if let Err(e) = stream.write_all(req.as_bytes()).and_then(|_| stream.flush()) {
        debug!("HyperionCtl vm.audio_info write failed (continuing without audio): {e}");
        return None;
    }

    let mut line = String::new();
    for _ in 0..16 {
        match read_bounded_ctl_line(reader, &mut line) {
            Ok(0) => return None,
            Ok(_) => {
                let Ok(env) = serde_json::from_str::<CtlEnvelope>(line.trim()) else {
                    continue;
                };
                if env.id.as_deref() == Some("audio-info-1") {
                    if env.ok != Some(true) {
                        debug!(
                            "HyperionCtl vm.audio_info unavailable (continuing without audio): {}",
                            env.error.unwrap_or_else(|| "unsupported".into())
                        );
                        return None;
                    }
                    let res_val = env.result?;
                    match serde_json::from_value::<AudioInfoResult>(res_val) {
                        Ok(info) => return Some(info),
                        Err(e) => {
                            debug!("Failed to parse vm.audio_info result: {e}");
                            return None;
                        }
                    }
                }
            }
            Err(e) => {
                debug!("HyperionCtl vm.audio_info read failed (continuing without audio): {e}");
                return None;
            }
        }
    }
    None
}

#[cfg(unix)]
fn run_hyperion_audio_loop(
    mapped: Arc<MappedHau0>,
    publish: AudioPublishFn,
    stop: Arc<AtomicBool>,
    session_done: Arc<AtomicBool>,
) {
    let mut local_read_pos: u64 = 0;
    let mut initialized = false;
    let mut last_format_gen: u32 = 0;
    let mut last_ts_us: u64 = 0;

    while !stop.load(Ordering::Relaxed)
        && !session_done.load(Ordering::Acquire)
        && !mapped.is_shutdown()
    {
        mapped.drain_playback_chunks(
            &mut local_read_pos,
            &mut initialized,
            &mut last_format_gen,
            &mut last_ts_us,
            |pkt| publish(pkt),
        );
        thread::sleep(AUDIO_POLL_INTERVAL);
    }
}

#[cfg(unix)]
fn read_bounded_ctl_line(
    reader: &mut impl std::io::BufRead,
    out: &mut String,
) -> std::io::Result<usize> {
    use std::io::{BufRead as _, Read as _};
    out.clear();
    let n = reader
        .take((MAX_CTL_LINE_BYTES + 1) as u64)
        .read_line(out)?;
    if out.len() > MAX_CTL_LINE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HyperionCtl line exceeded maximum length",
        ));
    }
    Ok(n)
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn run_hyperion_loop(
    ctl_sock_path: String,
    slot: ExternalFrameSlot,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    frames_captured: Arc<AtomicU64>,
    fb_size: Arc<AtomicU32>,
    target_size: Arc<AtomicU32>,
    cursor_slot: Arc<CursorSlot>,
    input_rx: mpsc::Receiver<(InputEvent, Option<(u16, u16)>)>,
    frame_wake: Arc<(Mutex<bool>, Condvar)>,
    audio_publish: Option<AudioPublishFn>,
    audio_shm: SharedAudioShm,
) {
    if let Err(reason) = validate_hyperion_ctl_path(&ctl_sock_path) {
        warn!(
            "Refusing unsafe HyperionCtl socket path {:?}: {reason}",
            ctl_sock_path
        );
        connected.store(false, Ordering::Relaxed);
        return;
    }

    while !stop.load(Ordering::Relaxed) {
        match run_hyperion_session(
            &ctl_sock_path,
            &slot,
            &stop,
            &connected,
            &frames_captured,
            &fb_size,
            &target_size,
            &cursor_slot,
            &input_rx,
            &frame_wake,
            &audio_publish,
            &audio_shm,
        ) {
            Ok(()) => break,
            Err(e) => {
                connected.store(false, Ordering::Relaxed);
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                warn!(
                    "Hyperion display bridge ({ctl_sock_path}) disconnected: {e} — retrying in {}ms",
                    RECONNECT_BACKOFF.as_millis()
                );
                let (lock, cvar) = &*frame_wake;
                if let Ok(g) = lock.lock() {
                    let _ = cvar.wait_timeout(g, RECONNECT_BACKOFF);
                } else {
                    thread::sleep(RECONNECT_BACKOFF);
                }
            }
        }
    }
    if let Ok(mut guard) = audio_shm.lock() {
        *guard = None;
    }
    connected.store(false, Ordering::Relaxed);
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn run_hyperion_session(
    ctl_sock_path: &str,
    slot: &ExternalFrameSlot,
    stop: &Arc<AtomicBool>,
    connected: &Arc<AtomicBool>,
    frames_captured: &Arc<AtomicU64>,
    fb_size: &Arc<AtomicU32>,
    target_size: &Arc<AtomicU32>,
    cursor_slot: &Arc<CursorSlot>,
    input_rx: &mpsc::Receiver<(InputEvent, Option<(u16, u16)>)>,
    frame_wake: &Arc<(Mutex<bool>, Condvar)>,
    audio_publish: &Option<AudioPublishFn>,
    audio_shm: &SharedAudioShm,
) -> Result<(), String> {
    use std::io::{BufReader, Write as _};
    use std::net::Shutdown;
    use std::os::unix::net::UnixStream;

    let mut stream = UnixStream::connect(ctl_sock_path)
        .map_err(|e| format!("HyperionCtl connect failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(CTL_HANDSHAKE_TIMEOUT));
    let _ = stream.set_write_timeout(Some(CTL_WRITE_TIMEOUT));

    // Request framebuffer metadata over canonical `hyperionctl/1.0` NDJSON.
    let info_req = "{\"id\":\"fb-info-1\",\"op\":\"vm.framebuffer_info\"}\n";
    stream
        .write_all(info_req.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| format!("send vm.framebuffer_info failed: {e}"))?;

    let rx_clone = stream
        .try_clone()
        .map_err(|e| format!("clone HyperionCtl stream failed: {e}"))?;
    let mut reader = BufReader::new(rx_clone);
    let mut line = String::new();
    let fb_info: FramebufferInfoResult = loop {
        let n = read_bounded_ctl_line(&mut reader, &mut line)
            .map_err(|e| format!("read vm.framebuffer_info reply failed: {e}"))?;
        if n == 0 {
            return Err("HyperionCtl closed during vm.framebuffer_info handshake".into());
        }
        let env: CtlEnvelope = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(e) => {
                debug!("Ignoring non-JSON HyperionCtl line during handshake: {e}");
                continue;
            }
        };
        if env.id.as_deref() == Some("fb-info-1") {
            if env.ok != Some(true) {
                return Err(format!(
                    "vm.framebuffer_info failed: {}",
                    env.error.unwrap_or_else(|| "unknown error".into())
                ));
            }
            let res_val = env
                .result
                .ok_or_else(|| "vm.framebuffer_info missing result object".to_string())?;
            break serde_json::from_value(res_val)
                .map_err(|e| format!("parse vm.framebuffer_info result failed: {e}"))?;
        }
    };

    let valid_shm = validate_hyperion_shm_path(&fb_info.shm_path)
        .map_err(|reason| format!("unsafe HFB0 shm_path {:?}: {reason}", fb_info.shm_path))?;
    let mapped = MappedHfb0::open(Path::new(&valid_shm))?;

    let (hdr_w, hdr_h) = mapped.current_dims();
    let init_w = if hdr_w > 0 {
        hdr_w
    } else {
        fb_info.width.min(MAX_FB_WIDTH) as u16
    };
    let init_h = if hdr_h > 0 {
        hdr_h
    } else {
        fb_info.height.min(MAX_FB_HEIGHT) as u16
    };
    if init_w > 0 && init_h > 0 {
        fb_size.store(pack_dims(init_w, init_h), Ordering::Relaxed);
    }

    // Best-effort HAU0 audio discovery (`vm.audio_info`); never blocks or fails display attach.
    let session_done = Arc::new(AtomicBool::new(false));
    let mut audio_handle: Option<JoinHandle<()>> = None;
    if let Some(audio_info) = query_audio_info(&mut stream, &mut reader) {
        if audio_info.enabled && !audio_info.shm_path.is_empty() {
            match validate_hyperion_shm_path(&audio_info.shm_path) {
                Ok(valid_audio_shm) => match MappedHau0::open(Path::new(&valid_audio_shm)) {
                    Ok(mapped_audio) => {
                        let mapped_audio = Arc::new(mapped_audio);
                        if let Ok(mut guard) = audio_shm.lock() {
                            *guard = Some(Arc::clone(&mapped_audio));
                        }
                        if let Some(pub_fn) = audio_publish.clone() {
                            let audio_stop = Arc::clone(stop);
                            let audio_done = Arc::clone(&session_done);
                            let audio_ref = Arc::clone(&mapped_audio);
                            match thread::Builder::new()
                                .name("hyperion-audio".into())
                                .spawn(move || {
                                    run_hyperion_audio_loop(
                                        audio_ref, pub_fn, audio_stop, audio_done,
                                    );
                                }) {
                                Ok(h) => audio_handle = Some(h),
                                Err(e) => warn!("Failed to spawn hyperion-audio thread: {e}"),
                            }
                        }
                        info!(
                            "Hyperion HAU0 audio bridge connected (ctl={}, shm={})",
                            ctl_sock_path, valid_audio_shm
                        );
                    }
                    Err(e) => {
                        warn!(
                            "Hyperion HAU0 audio SHM open failed (continuing without audio): {e}"
                        );
                    }
                },
                Err(reason) => {
                    warn!(
                        "Refusing unsafe HAU0 shm_path {:?}: {reason}",
                        audio_info.shm_path
                    );
                }
            }
        }
    }

    // Clear handshake read timeout for long-lived async event listening; use short timeout
    // so the RX thread notices `session_done` promptly even if Shutdown::Both races.
    let _ = reader
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(250)));

    let ctl_disconnected = Arc::new(AtomicBool::new(false));
    let rx_stop = Arc::clone(stop);
    let rx_done = Arc::clone(&session_done);
    let rx_disc = Arc::clone(&ctl_disconnected);
    let rx_wake = Arc::clone(frame_wake);

    let rx_handle = thread::Builder::new()
        .name("hyperion-ctl-rx".into())
        .spawn(move || {
            let mut rx_line = String::new();
            while !rx_stop.load(Ordering::Relaxed) && !rx_done.load(Ordering::Acquire) {
                match read_bounded_ctl_line(&mut reader, &mut rx_line) {
                    Ok(0) => {
                        rx_disc.store(true, Ordering::Release);
                        let (lock, cvar) = &*rx_wake;
                        if let Ok(mut g) = lock.lock() {
                            *g = true;
                            cvar.notify_all();
                        }
                        break;
                    }
                    Ok(_) => {
                        if let Ok(env) = serde_json::from_str::<CtlEnvelope>(rx_line.trim()) {
                            match env.event.as_deref() {
                                Some("frame_ready") => {
                                    let (lock, cvar) = &*rx_wake;
                                    if let Ok(mut g) = lock.lock() {
                                        *g = true;
                                        cvar.notify_all();
                                    }
                                }
                                Some("SHUTDOWN") => {
                                    rx_disc.store(true, Ordering::Release);
                                    let (lock, cvar) = &*rx_wake;
                                    if let Ok(mut g) = lock.lock() {
                                        *g = true;
                                        cvar.notify_all();
                                    }
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                    Err(ref e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut
                            || e.kind() == std::io::ErrorKind::Interrupted =>
                    {
                        continue;
                    }
                    Err(e) => {
                        debug!("HyperionCtl RX ended: {e}");
                        rx_disc.store(true, Ordering::Release);
                        let (lock, cvar) = &*rx_wake;
                        if let Ok(mut g) = lock.lock() {
                            *g = true;
                            cvar.notify_all();
                        }
                        break;
                    }
                }
            }
        })
        .map_err(|e| format!("spawn hyperion-ctl-rx thread failed: {e}"))?;

    connected.store(true, Ordering::Relaxed);
    info!(
        "Hyperion HFB0 display bridge connected (ctl={}, shm={}, {}x{})",
        ctl_sock_path, valid_shm, init_w, init_h
    );

    let mut pool = FrameBufPool::new(4);
    let mut scratch = Vec::new();
    let mut last_frame_seq: u64 = 0;
    let mut last_cursor_seq: u32 = 0;
    let mut pending_batch: Vec<(InputEvent, Option<(u16, u16)>)> = Vec::with_capacity(16);
    let mut ndjson_buf = String::with_capacity(1024);
    let mut req_seq: u64 = 0;
    let mut stylus_state = StylusButtonState::default();

    let session_result: Result<(), String> = loop {
        if stop.load(Ordering::Relaxed) {
            break Ok(());
        }
        if ctl_disconnected.load(Ordering::Acquire) || mapped.is_shutdown() {
            break Err("Hyperion VM control socket closed or display shutdown".into());
        }

        // 1. Drain and coalesce queued viewer input events and write as one NDJSON batch.
        pending_batch.clear();
        while let Ok((ev, src_sz)) = input_rx.try_recv() {
            coalesce_input_batch(&mut pending_batch, ev, src_sz);
        }
        if !pending_batch.is_empty() {
            ndjson_buf.clear();
            for (ev, src_sz) in pending_batch.drain(..) {
                append_ndjson_for_input(
                    &mut ndjson_buf,
                    &mut req_seq,
                    &ev,
                    src_sz,
                    fb_size,
                    target_size,
                    &mut stylus_state,
                );
            }
            if !ndjson_buf.is_empty() {
                if let Err(e) = stream
                    .write_all(ndjson_buf.as_bytes())
                    .and_then(|_| stream.flush())
                {
                    break Err(format!("HyperionCtl input write failed: {e}"));
                }
            }
        }

        // 2. Poll HFB0 cursor updates.
        if let Some(cursor_pkt) = mapped.try_read_cursor(&mut last_cursor_seq) {
            cursor_slot.publish(cursor_pkt);
        }

        // 3. Capture latest double-buffered HFB0 frame (skipping pixel copy while HPRS owns screen).
        let skip_pixels = slot.should_skip_desktop_capture();
        let tgt = unpack_dims(target_size.load(Ordering::Relaxed));
        if let Some(captured) =
            mapped.try_capture_frame(&mut last_frame_seq, skip_pixels, &mut pool, &mut scratch, tgt)
        {
            match captured {
                CapturedFrame::DimsOnly(fw, fh) => {
                    fb_size.store(pack_dims(fw, fh), Ordering::Relaxed);
                }
                CapturedFrame::Frame {
                    fb_w,
                    fb_h,
                    out_w,
                    out_h,
                    format,
                    data,
                } => {
                    fb_size.store(pack_dims(fb_w, fb_h), Ordering::Relaxed);
                    slot.push_arc_with_format(out_w, out_h, format, data);
                    frames_captured.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        // 4. Wait for either `frame_ready` async event, queued input, or 4 ms fallback interval.
        let (lock, cvar) = &**frame_wake;
        if let Ok(mut woken) = lock.lock() {
            if !*woken {
                let (mut g, _) = cvar
                    .wait_timeout(woken, FRAME_POLL_INTERVAL)
                    .unwrap_or_else(|e| e.into_inner());
                *g = false;
            } else {
                *woken = false;
            }
        } else {
            thread::sleep(FRAME_POLL_INTERVAL);
        }
    };

    session_done.store(true, Ordering::Release);
    if let Ok(mut guard) = audio_shm.lock() {
        *guard = None;
    }
    let _ = stream.shutdown(Shutdown::Both);
    if let Some(h) = audio_handle {
        let _ = h.join();
    }
    let _ = rx_handle.join();
    session_result
}

#[cfg(not(unix))]
#[allow(clippy::too_many_arguments)]
fn run_hyperion_loop(
    ctl_sock_path: String,
    _slot: ExternalFrameSlot,
    _stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    _frames_captured: Arc<AtomicU64>,
    _fb_size: Arc<AtomicU32>,
    _target_size: Arc<AtomicU32>,
    _cursor_slot: Arc<CursorSlot>,
    _input_rx: mpsc::Receiver<(InputEvent, Option<(u16, u16)>)>,
    _frame_wake: Arc<(Mutex<bool>, Condvar)>,
    _audio_publish: Option<AudioPublishFn>,
) {
    warn!(
        "Hyperion display bridge ({ctl_sock_path}) is only supported on Unix hosts"
    );
    connected.store(false, Ordering::Relaxed);
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::frame_arbiter::FramePayload;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixListener;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn unique_tmp_path(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::path::PathBuf::from(format!("/tmp/hyperion-test-{}-{nanos}-{name}", std::process::id()))
    }

    fn write_u32_le(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn write_u64_le(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn path_validation_blocks_traversal_and_allows_safe_paths() {
        assert!(validate_hyperion_ctl_path("/run/hyperion/vm-1.ctl").is_ok());
        assert!(validate_hyperion_ctl_path("/tmp/hyperion/vm-1.sock").is_ok());
        assert!(validate_hyperion_ctl_path("/var/lib/infinibay/sockets/vm-1.sock").is_ok());

        assert!(validate_hyperion_ctl_path("/etc/passwd").is_err());
        assert!(validate_hyperion_ctl_path("/run/hyperion/../etc/passwd").is_err());
        assert!(validate_hyperion_ctl_path("/run/hyperion/.hidden.ctl").is_err());
        assert!(validate_hyperion_ctl_path("/run/hyperion/vm;evil.ctl").is_err());

        assert!(validate_hyperion_shm_path("/dev/shm/hyperion/vm-1.fb").is_ok());
        assert!(validate_hyperion_shm_path("/tmp/hyperion-test.fb").is_ok());
        assert!(validate_hyperion_shm_path("/etc/shadow").is_err());
        assert!(validate_hyperion_shm_path("/dev/shm/hyperion/../evil.fb").is_err());
    }

    #[test]
    fn hyperion_bridge_captures_hfb0_frames_and_forwards_coalesced_input_and_resize() {
        let fb_path = unique_tmp_path("display.fb");
        let ctl_path = unique_tmp_path("vm.ctl");

        // Create a real HFB0 double-buffered SHM file (4x2 BGRA -> RGBA flip test).
        let slot_size: usize = 4096;
        let total_size = HFB0_HEADER_SIZE + slot_size * 2;
        let mut init_bytes = vec![0u8; total_size];
        write_u32_le(&mut init_bytes, OFF_MAGIC, HFB0_MAGIC);
        write_u32_le(&mut init_bytes, OFF_VERSION, HFB0_VERSION);
        write_u32_le(&mut init_bytes, OFF_WIDTH, 4);
        write_u32_le(&mut init_bytes, OFF_HEIGHT, 2);
        write_u32_le(&mut init_bytes, OFF_STRIDE, 16);
        write_u32_le(&mut init_bytes, OFF_PIXEL_FORMAT, HFB0_FMT_BGRA);
        write_u32_le(&mut init_bytes, OFF_BUFFER_COUNT, 2);
        write_u32_le(&mut init_bytes, OFF_ACTIVE_INDEX, 0);
        write_u64_le(&mut init_bytes, OFF_FRAME_SEQ, 1);
        write_u64_le(&mut init_bytes, OFF_BUF0_OFFSET, HFB0_HEADER_SIZE as u64);
        write_u64_le(
            &mut init_bytes,
            OFF_BUF1_OFFSET,
            (HFB0_HEADER_SIZE + slot_size) as u64,
        );
        write_u64_le(&mut init_bytes, OFF_SLOT_SIZE, slot_size as u64);
        write_u32_le(&mut init_bytes, OFF_FLAGS, HFB0_FLAG_DISPLAY_ENABLED);

        // Fill buf0 with known BGRA pixels [0x11, 0x22, 0x33, 0xFF].
        for px in init_bytes[HFB0_HEADER_SIZE..HFB0_HEADER_SIZE + 32]
            .as_chunks_mut::<4>()
            .0
        {
            px.copy_from_slice(&[0x11, 0x22, 0x33, 0xFF]);
        }
        std::fs::write(&fb_path, &init_bytes).expect("write HFB0 SHM file");

        // Spawn mock HyperionCtl AF_UNIX server.
        let listener = UnixListener::bind(&ctl_path).expect("bind mock HyperionCtl");
        let fb_path_srv = fb_path.clone();
        let received_ops: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
        let received_ops_srv = Arc::clone(&received_ops);

        let srv_handle = thread::spawn(move || {
            let (mut sock, _) = listener.accept().expect("accept bridge");
            let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
            // Send async HELLO greeting first (must be skipped by handshake).
            let _ = writeln!(
                sock,
                r#"{{"protocol":"hyperionctl/1.0","event":"HELLO","data":{{"version":"0.2.0","vm_id":"test-vm"}},"ts":1}}"#
            );
            let _ = sock.flush();

            let reader_sock = sock.try_clone().expect("clone srv sock");
            let mut reader = BufReader::new(reader_sock);
            let mut line = String::new();
            while let Ok(n) = reader.read_line(&mut line) {
                if n == 0 {
                    break;
                }
                let req: serde_json::Value =
                    serde_json::from_str(line.trim()).expect("valid request JSON");
                let id = req["id"].as_str().unwrap_or("").to_string();
                let op = req["op"].as_str().unwrap_or("").to_string();
                if op == "vm.framebuffer_info" {
                    let reply = serde_json::json!({
                        "protocol": "hyperionctl/1.0",
                        "id": id,
                        "ok": true,
                        "result": {
                            "shm_path": fb_path_srv.to_string_lossy(),
                            "magic": "HFB0",
                            "version": 1,
                            "width": 4,
                            "height": 2,
                            "stride": 16,
                            "pixel_format": "bgra",
                            "dirty_seq": 1,
                            "enabled": true
                        }
                    });
                    let _ = writeln!(sock, "{reply}");
                    let _ = sock.flush();
                } else {
                    received_ops_srv.lock().unwrap().push(req);
                    let reply = serde_json::json!({
                        "protocol": "hyperionctl/1.0",
                        "id": id,
                        "ok": true,
                        "result": {}
                    });
                    let _ = writeln!(sock, "{reply}");
                    let _ = sock.flush();
                }
                line.clear();
            }
        });

        let slot = ExternalFrameSlot::default();
        let bridge = HyperionBridge::spawn(
            ctl_path.to_string_lossy().into_owned(),
            slot.clone(),
            0,
            0,
            None,
        );

        // Wait for initial frame capture from HFB0 buf0.
        let deadline = Instant::now() + Duration::from_secs(3);
        while bridge.frames_captured() < 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(bridge.is_connected(), "bridge should be connected");
        assert_eq!(bridge.fb_size(), (4, 2));
        assert!(bridge.frames_captured() >= 1);

        let payload = slot
            .wait_for_payload(0, Duration::from_millis(50))
            .expect("captured frame payload");
        match payload.1 {
            FramePayload::CpuRgbx {
                width,
                height,
                format,
                data,
            } => {
                assert_eq!((width, height), (4, 2));
                assert_eq!(format, FramePixelFormat::Bgra);
                assert_eq!(data.len(), 32);
                assert_eq!(&data[0..4], &[0x11, 0x22, 0x33, 0xFF]);
            }
            _ => panic!("expected CpuRgbx frame"),
        }

        // Flip to buf1 with RGBA pixel format and bump frame_seq to 2.
        {
            use std::io::{Seek, SeekFrom};
            let mut f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&fb_path)
                .expect("reopen HFB0");
            let buf1_pixels = [0xAAu8, 0xBB, 0xCC, 0xFF].repeat(8);
            f.seek(SeekFrom::Start((HFB0_HEADER_SIZE + slot_size) as u64))
                .unwrap();
            f.write_all(&buf1_pixels).unwrap();
            f.seek(SeekFrom::Start(OFF_PIXEL_FORMAT as u64)).unwrap();
            f.write_all(&HFB0_FMT_RGBA.to_le_bytes()).unwrap();
            f.seek(SeekFrom::Start(OFF_ACTIVE_INDEX as u64)).unwrap();
            f.write_all(&1u32.to_le_bytes()).unwrap();
            f.seek(SeekFrom::Start(OFF_FRAME_SEQ as u64)).unwrap();
            f.write_all(&2u64.to_le_bytes()).unwrap();
            f.flush().unwrap();
        }

        let deadline2 = Instant::now() + Duration::from_secs(2);
        while bridge.frames_captured() < 2 && Instant::now() < deadline2 {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(bridge.frames_captured() >= 2);
        let payload2 = slot
            .wait_for_payload(0, Duration::from_millis(50))
            .expect("second captured frame");
        match payload2.1 {
            FramePayload::CpuRgbx { format, data, .. } => {
                assert_eq!(format, FramePixelFormat::Rgba);
                assert_eq!(&data[0..4], &[0xAA, 0xBB, 0xCC, 0xFF]);
            }
            _ => panic!("expected CpuRgbx frame"),
        }

        // Send key, mouse move, button, wheel, and resize events; verify canonical NDJSON ops.
        bridge.send_input(&InputEvent::Key {
            scancode: 0x1E,
            pressed: true,
        });
        bridge.send_input_with_source_size(
            &InputEvent::MouseMove {
                x: 2,
                y: 1,
                absolute: true,
            },
            Some((4, 2)),
        );
        bridge.send_input(&InputEvent::MouseButton {
            button: 1,
            pressed: true,
        });
        bridge.send_input(&InputEvent::MouseWheel { dx: 0, dy: 120 });
        bridge.send_input(&InputEvent::Resize {
            width: 1280,
            height: 720,
        });

        let deadline3 = Instant::now() + Duration::from_secs(2);
        while received_ops.lock().unwrap().len() < 5 && Instant::now() < deadline3 {
            thread::sleep(Duration::from_millis(10));
        }

        let ops = received_ops.lock().unwrap().clone();
        assert!(
            ops.iter()
                .any(|v| v["op"] == "vm.inject_input" && v["kind"] == "key" && v["scancode"] == 0x1E),
            "expected key inject_input, got {ops:?}"
        );
        assert!(
            ops.iter().any(|v| v["op"] == "vm.inject_input"
                && v["kind"] == "mouse_move"
                && v["absolute"] == true
                && v["x"] == 2
                && v["y"] == 1
                && v["abs_y"] == 32767),
            "expected mouse_move inject_input, got {ops:?}"
        );
        assert!(
            ops.iter().any(|v| v["op"] == "vm.inject_input"
                && v["kind"] == "mouse_button"
                && v["button"] == 1
                && v["pressed"] == true),
            "expected mouse_button inject_input, got {ops:?}"
        );
        assert!(
            ops.iter().any(|v| v["op"] == "vm.inject_input"
                && v["kind"] == "mouse_wheel"
                && v["dy"] == 120),
            "expected mouse_wheel inject_input, got {ops:?}"
        );
        assert!(
            ops.iter().any(|v| v["op"] == "vm.set_display_size"
                && v["width"] == 1280
                && v["height"] == 720),
            "expected vm.set_display_size, got {ops:?}"
        );

        bridge.stop();
        let _ = srv_handle.join();
        let _ = std::fs::remove_file(&ctl_path);
        let _ = std::fs::remove_file(&fb_path);
    }

    #[test]
    fn coalesce_input_merges_consecutive_mouse_moves_and_maps_cursor() {
        let mut batch = Vec::new();
        for i in 0..10 {
            coalesce_input_batch(
                &mut batch,
                InputEvent::MouseMove {
                    x: i * 10,
                    y: i * 5,
                    absolute: true,
                },
                Some((100, 50)),
            );
        }
        assert_eq!(batch.len(), 1);
        assert!(matches!(
            batch[0].0,
            InputEvent::MouseMove {
                x: 90,
                y: 45,
                absolute: true
            }
        ));

        // Relative moves accumulate deltas.
        coalesce_input_batch(
            &mut batch,
            InputEvent::MouseMove {
                x: 3,
                y: -2,
                absolute: false,
            },
            None,
        );
        coalesce_input_batch(
            &mut batch,
            InputEvent::MouseMove {
                x: 4,
                y: 5,
                absolute: false,
            },
            None,
        );
        assert_eq!(batch.len(), 2);
        assert!(matches!(
            batch[1].0,
            InputEvent::MouseMove {
                x: 7,
                y: 3,
                absolute: false
            }
        ));

        // Verify HFB0 cursor capture from SHM.
        let fb_path = unique_tmp_path("cursor.fb");
        let cursor_off: usize = HFB0_HEADER_SIZE + 4096;
        let mut raw = vec![0u8; cursor_off + 16];
        write_u32_le(&mut raw, OFF_MAGIC, HFB0_MAGIC);
        write_u32_le(&mut raw, OFF_VERSION, HFB0_VERSION);
        write_u32_le(
            &mut raw,
            OFF_FLAGS,
            HFB0_FLAG_DISPLAY_ENABLED | HFB0_FLAG_CURSOR_VISIBLE,
        );
        write_u32_le(&mut raw, OFF_CURSOR_SEQ, 1);
        write_u32_le(&mut raw, OFF_CURSOR_W, 2);
        write_u32_le(&mut raw, OFF_CURSOR_H, 2);
        write_u32_le(&mut raw, OFF_CURSOR_HOT_X, 1);
        write_u32_le(&mut raw, OFF_CURSOR_HOT_Y, 1);
        write_u64_le(&mut raw, OFF_CURSOR_OFFSET, cursor_off as u64);
        raw[cursor_off..cursor_off + 16].fill(0xEE);
        std::fs::write(&fb_path, &raw).expect("write cursor SHM");

        let mapped = MappedHfb0::open(&fb_path).expect("open cursor SHM");
        let mut cseq = 0;
        let cur = mapped
            .try_read_cursor(&mut cseq)
            .expect("expected cursor shape");
        assert_eq!(cseq, 1);
        assert!(cur.visible);
        assert_eq!((cur.width, cur.height, cur.hotspot_x, cur.hotspot_y), (2, 2, 1, 1));
        assert_eq!(cur.rgba.len(), 16);
        assert!(mapped.try_read_cursor(&mut cseq).is_none());

        drop(mapped);
        let _ = std::fs::remove_file(&fb_path);
    }

    fn create_test_hau0_file(path: &Path, ring_size: usize) {
        let pb_off = HAU0_HEADER_SIZE;
        let cap_off = pb_off + ring_size;
        let total = cap_off + ring_size;
        let mut raw = vec![0u8; total];
        write_u32_le(&mut raw, HAU0_OFF_MAGIC, HAU0_MAGIC);
        write_u32_le(&mut raw, HAU0_OFF_VERSION, HAU0_VERSION);
        write_u32_le(&mut raw, HAU0_OFF_FLAGS, HAU0_FLAG_PLAYBACK_ACTIVE);
        write_u32_le(&mut raw, HAU0_OFF_PB_SAMPLE_RATE, 48_000);
        write_u32_le(&mut raw, HAU0_OFF_PB_CHANNELS, 2);
        write_u32_le(&mut raw, HAU0_OFF_PB_FORMAT, HAU0_FMT_PCM_S16LE);
        write_u32_le(&mut raw, HAU0_OFF_PB_PERIOD_FRAMES, 480);
        write_u64_le(&mut raw, HAU0_OFF_PB_RING_OFFSET, pb_off as u64);
        write_u64_le(&mut raw, HAU0_OFF_PB_RING_SIZE, ring_size as u64);
        write_u32_le(&mut raw, HAU0_OFF_CAP_SAMPLE_RATE, 48_000);
        write_u32_le(&mut raw, HAU0_OFF_CAP_CHANNELS, 2);
        write_u32_le(&mut raw, HAU0_OFF_CAP_FORMAT, HAU0_FMT_PCM_S16LE);
        write_u32_le(&mut raw, HAU0_OFF_CAP_PERIOD_FRAMES, 480);
        write_u64_le(&mut raw, HAU0_OFF_CAP_RING_OFFSET, cap_off as u64);
        write_u64_le(&mut raw, HAU0_OFF_CAP_RING_SIZE, ring_size as u64);
        std::fs::write(path, &raw).expect("write HAU0 SHM");
    }

    fn write_hau0_pb_bytes(mapped: &MappedHau0, bytes: &[u8]) {
        let wpos = mapped.load_atomic_u64(HAU0_OFF_PB_WRITE_POS, Ordering::Acquire);
        let mask = mapped.pb_ring_size - 1;
        let idx = (wpos as usize) & mask;
        let first = (mapped.pb_ring_size - idx).min(bytes.len());
        let second = bytes.len() - first;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                mapped.base.add(mapped.pb_ring_offset + idx),
                first,
            );
            if second > 0 {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(first),
                    mapped.base.add(mapped.pb_ring_offset),
                    second,
                );
            }
        }
        mapped.store_atomic_u64(
            HAU0_OFF_PB_WRITE_POS,
            wpos.wrapping_add(bytes.len() as u64),
            Ordering::Release,
        );
    }

    #[test]
    fn hau0_playback_drains_wraparound_recovers_overrun_and_respects_mute_and_inactive() {
        let audio_path = unique_tmp_path("playback.audio");
        let ring_size = 8192usize;
        create_test_hau0_file(&audio_path, ring_size);

        let mapped = MappedHau0::open(&audio_path).expect("open HAU0");
        let mut rpos = 0u64;
        let mut init = false;
        let mut fmt_gen = 0u32;
        let mut last_ts_us = 0u64;

        // Pre-existing audio written before attach is skipped on initial sync (no stale burst).
        let stale = vec![0xAAu8; 1920];
        write_hau0_pb_bytes(&mapped, &stale);
        let mut emitted = Vec::new();
        assert_eq!(
            mapped.drain_playback_chunks(
                &mut rpos,
                &mut init,
                &mut fmt_gen,
                &mut last_ts_us,
                |p| emitted.push(p)
            ),
            0
        );
        assert!(init);
        assert_eq!(rpos, 1920);
        assert_eq!(
            mapped.load_atomic_u64(HAU0_OFF_PB_READ_POS, Ordering::Acquire),
            1920
        );

        // 4 ms sub-10ms chunk (768 B @ 48 kHz stereo) drains immediately without stalling for 10 ms.
        write_hau0_pb_bytes(&mapped, &vec![0x11u8; 768]);
        assert_eq!(
            mapped.drain_playback_chunks(
                &mut rpos,
                &mut init,
                &mut fmt_gen,
                &mut last_ts_us,
                |p| emitted.push(p)
            ),
            1
        );
        assert_eq!(emitted.last().unwrap().data.len(), 768);
        assert_eq!(rpos, 1920 + 768);

        // Write 5 x 10 ms chunks (9600 B > 8192 B ring) one at a time, wrapping across ring boundary.
        for seq in 0u8..5 {
            let chunk = vec![seq.wrapping_add(1); 1920];
            write_hau0_pb_bytes(&mapped, &chunk);
            let n = mapped.drain_playback_chunks(
                &mut rpos,
                &mut init,
                &mut fmt_gen,
                &mut last_ts_us,
                |p| emitted.push(p),
            );
            assert_eq!(n, 1);
            let pkt = emitted.last().unwrap();
            assert_eq!(pkt.codec, AudioCodec::PcmS16Le);
            assert_eq!(pkt.sample_rate, 48_000);
            assert_eq!(pkt.channels, 2);
            assert_eq!(pkt.data.len(), 1920);
            assert!(pkt.data.iter().all(|&b| b == seq.wrapping_add(1)));
        }
        assert_eq!(rpos, 1920 + 768 + 5 * 1920);

        // Multi-chunk burst emits strictly monotonic timestamps.
        let prev_len = emitted.len();
        write_hau0_pb_bytes(&mapped, &vec![0x33u8; 1920 * 2 + 768]);
        let n_burst = mapped.drain_playback_chunks(
            &mut rpos,
            &mut init,
            &mut fmt_gen,
            &mut last_ts_us,
            |p| emitted.push(p),
        );
        assert_eq!(n_burst, 3);
        assert!(emitted[prev_len].timestamp_us < emitted[prev_len + 1].timestamp_us);
        assert!(emitted[prev_len + 1].timestamp_us < emitted[prev_len + 2].timestamp_us);

        // Mute suppresses packet publication while still advancing read_pos.
        unsafe {
            (&*mapped.base.add(HAU0_OFF_PB_MUTED).cast::<AtomicU32>())
                .store(1, Ordering::Release);
        }
        let rpos_before_mute = rpos;
        write_hau0_pb_bytes(&mapped, &vec![0x77u8; 1920]);
        let before = emitted.len();
        assert_eq!(
            mapped.drain_playback_chunks(
                &mut rpos,
                &mut init,
                &mut fmt_gen,
                &mut last_ts_us,
                |p| emitted.push(p)
            ),
            0
        );
        assert_eq!(emitted.len(), before);
        assert_eq!(rpos, rpos_before_mute + 1920);
        unsafe {
            (&*mapped.base.add(HAU0_OFF_PB_MUTED).cast::<AtomicU32>())
                .store(0, Ordering::Release);
        }

        // Overrun: advance write_pos by > ring_size without draining -> snaps forward cleanly.
        for _ in 0..6 {
            write_hau0_pb_bytes(&mapped, &vec![0x55u8; 1920]);
        }
        let n_overrun = mapped.drain_playback_chunks(
            &mut rpos,
            &mut init,
            &mut fmt_gen,
            &mut last_ts_us,
            |p| emitted.push(p),
        );
        assert!(n_overrun >= 1);
        assert!(emitted.last().unwrap().data.iter().all(|&b| b == 0x55));

        drop(mapped);
        let _ = std::fs::remove_file(&audio_path);
    }

    #[test]
    fn hau0_capture_writes_wraparound_caps_backlog_and_converts_channels_and_rate() {
        let audio_path = unique_tmp_path("capture.audio");
        let ring_size = 8192usize;
        create_test_hau0_file(&audio_path, ring_size);

        let mapped = MappedHau0::open(&audio_path).expect("open HAU0");
        let pkt = AudioPacket {
            codec: AudioCodec::PcmS16Le,
            channels: 2,
            sample_rate: 48_000,
            timestamp_us: 1,
            data: vec![0x34u8; 1920],
        };

        // Inactive capture flag: accepted (returns true) but does not write into ring.
        assert!(mapped.push_capture_pcm(&pkt));
        assert_eq!(
            mapped.load_atomic_u64(HAU0_OFF_CAP_WRITE_POS, Ordering::Acquire),
            0
        );

        // Enable CAPTURE_ACTIVE and write across ring wrap-around.
        unsafe {
            (&*mapped.base.add(HAU0_OFF_FLAGS).cast::<AtomicU32>()).store(
                HAU0_FLAG_PLAYBACK_ACTIVE | HAU0_FLAG_CAPTURE_ACTIVE,
                Ordering::Release,
            );
        }
        // Advance both read and write cursors near ring end (7680) to test wrap-around.
        mapped.store_atomic_u64(HAU0_OFF_CAP_READ_POS, 7680, Ordering::Release);
        mapped.store_atomic_u64(HAU0_OFF_CAP_WRITE_POS, 7680, Ordering::Release);
        assert!(mapped.push_capture_pcm(&pkt));
        assert_eq!(
            mapped.load_atomic_u64(HAU0_OFF_CAP_WRITE_POS, Ordering::Acquire),
            7680 + 1920
        );
        // Verify tail (512 B at end of ring) and wrapped head (1408 B at offset 0).
        let mut tail = vec![0u8; 512];
        let mut head = vec![0u8; 1408];
        unsafe {
            std::ptr::copy_nonoverlapping(
                mapped.base.add(mapped.cap_ring_offset + 7680),
                tail.as_mut_ptr(),
                512,
            );
            std::ptr::copy_nonoverlapping(
                mapped.base.add(mapped.cap_ring_offset),
                head.as_mut_ptr(),
                1408,
            );
        }
        assert!(tail.iter().all(|&b| b == 0x34));
        assert!(head.iter().all(|&b| b == 0x34));

        // Backlog cap: pushing many packets without Hyperion advancing read_pos never exceeds ring_size.
        for _ in 0..20 {
            assert!(mapped.push_capture_pcm(&pkt));
        }
        let w = mapped.load_atomic_u64(HAU0_OFF_CAP_WRITE_POS, Ordering::Acquire);
        let r = mapped.load_atomic_u64(HAU0_OFF_CAP_READ_POS, Ordering::Acquire);
        assert!(w - r <= ring_size as u64);

        // Conversion fallback: 48 kHz stereo -> 24 kHz mono halves frames and channels.
        let mut stereo_src = Vec::with_capacity(480 * 4);
        for _ in 0..480 {
            stereo_src.extend_from_slice(&1000i16.to_le_bytes());
            stereo_src.extend_from_slice(&3000i16.to_le_bytes());
        }
        let conv = convert_pcm_s16le(&stereo_src, 48_000, 2, 24_000, 1);
        assert_eq!(conv.len(), 240 * 2);
        let first_mono = i16::from_le_bytes([conv[0], conv[1]]);
        assert_eq!(first_mono, 2000);

        drop(mapped);
        let _ = std::fs::remove_file(&audio_path);
    }

    #[test]
    fn hyperion_bridge_streams_hau0_playback_and_forwards_mic_capture() {
        let fb_path = unique_tmp_path("audio-disp.fb");
        let audio_path = unique_tmp_path("audio-disp.audio");
        let ctl_path = unique_tmp_path("audio-disp.ctl");

        // Minimal valid HFB0 file.
        let mut fb_bytes = vec![0u8; HFB0_HEADER_SIZE + 4096];
        write_u32_le(&mut fb_bytes, OFF_MAGIC, HFB0_MAGIC);
        write_u32_le(&mut fb_bytes, OFF_VERSION, HFB0_VERSION);
        write_u32_le(&mut fb_bytes, OFF_WIDTH, 4);
        write_u32_le(&mut fb_bytes, OFF_HEIGHT, 2);
        write_u32_le(&mut fb_bytes, OFF_STRIDE, 16);
        write_u32_le(&mut fb_bytes, OFF_PIXEL_FORMAT, HFB0_FMT_BGRA);
        write_u32_le(&mut fb_bytes, OFF_BUFFER_COUNT, 1);
        write_u64_le(&mut fb_bytes, OFF_BUF0_OFFSET, HFB0_HEADER_SIZE as u64);
        write_u64_le(&mut fb_bytes, OFF_SLOT_SIZE, 4096);
        write_u32_le(&mut fb_bytes, OFF_FLAGS, HFB0_FLAG_DISPLAY_ENABLED);
        std::fs::write(&fb_path, &fb_bytes).expect("write HFB0");

        // Valid HAU0 file with both PLAYBACK_ACTIVE and CAPTURE_ACTIVE enabled.
        create_test_hau0_file(&audio_path, 16_384);
        let host_hau0 = MappedHau0::open(&audio_path).expect("open test HAU0");
        unsafe {
            (&*host_hau0.base.add(HAU0_OFF_FLAGS).cast::<AtomicU32>()).store(
                HAU0_FLAG_PLAYBACK_ACTIVE | HAU0_FLAG_CAPTURE_ACTIVE,
                Ordering::Release,
            );
        }

        let listener = UnixListener::bind(&ctl_path).expect("bind mock HyperionCtl");
        let fb_srv = fb_path.clone();
        let audio_srv = audio_path.clone();
        let srv_handle = thread::spawn(move || {
            let (mut sock, _) = listener.accept().expect("accept");
            let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
            let reader_sock = sock.try_clone().expect("clone");
            let mut reader = BufReader::new(reader_sock);
            let mut line = String::new();
            while let Ok(n) = reader.read_line(&mut line) {
                if n == 0 {
                    break;
                }
                let req: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
                let id = req["id"].as_str().unwrap_or("");
                let op = req["op"].as_str().unwrap_or("");
                let reply = match op {
                    "vm.framebuffer_info" => serde_json::json!({
                        "protocol": "hyperionctl/1.0",
                        "id": id,
                        "ok": true,
                        "result": {
                            "shm_path": fb_srv.to_string_lossy(),
                            "width": 4,
                            "height": 2
                        }
                    }),
                    "vm.audio_info" => serde_json::json!({
                        "protocol": "hyperionctl/1.0",
                        "id": id,
                        "ok": true,
                        "result": {
                            "enabled": true,
                            "shm_path": audio_srv.to_string_lossy(),
                            "magic": "HAU0",
                            "version": 1
                        }
                    }),
                    _ => serde_json::json!({
                        "protocol": "hyperionctl/1.0",
                        "id": id,
                        "ok": true,
                        "result": {}
                    }),
                };
                let _ = writeln!(sock, "{reply}");
                let _ = sock.flush();
                line.clear();
            }
        });

        let received_audio: Arc<Mutex<Vec<AudioPacket>>> = Arc::new(Mutex::new(Vec::new()));
        let rx_audio_cb = Arc::clone(&received_audio);
        let pub_fn: AudioPublishFn = Arc::new(move |pkt| {
            rx_audio_cb.lock().unwrap().push(pkt);
        });

        let slot = ExternalFrameSlot::default();
        let bridge = HyperionBridge::spawn(
            ctl_path.to_string_lossy().into_owned(),
            slot,
            0,
            0,
            Some(pub_fn),
        );

        let deadline = Instant::now() + Duration::from_secs(3);
        while !bridge.is_connected() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(bridge.is_connected());

        // Give the audio loop one tick to complete initial sync, then push playback PCM.
        thread::sleep(Duration::from_millis(20));
        write_hau0_pb_bytes(&host_hau0, &vec![0x2Au8; 1920]);

        let deadline = Instant::now() + Duration::from_secs(2);
        while received_audio.lock().unwrap().is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        {
            let pkts = received_audio.lock().unwrap();
            assert!(!pkts.is_empty(), "expected HAU0 playback packet");
            assert_eq!(pkts[0].sample_rate, 48_000);
            assert_eq!(pkts[0].channels, 2);
            assert_eq!(pkts[0].data.len(), 1920);
            assert!(pkts[0].data.iter().all(|&b| b == 0x2A));
        }

        // Push viewer microphone PCM through HyperionBridge -> HAU0 capture ring.
        let mic_pkt = AudioPacket {
            codec: AudioCodec::PcmS16Le,
            channels: 2,
            sample_rate: 48_000,
            timestamp_us: 99,
            data: vec![0x5Cu8; 1920],
        };
        assert!(bridge.push_audio_in(&mic_pkt));
        assert_eq!(
            host_hau0.load_atomic_u64(HAU0_OFF_CAP_WRITE_POS, Ordering::Acquire),
            1920
        );
        let mut cap_out = vec![0u8; 1920];
        unsafe {
            std::ptr::copy_nonoverlapping(
                host_hau0.base.add(host_hau0.cap_ring_offset),
                cap_out.as_mut_ptr(),
                1920,
            );
        }
        assert!(cap_out.iter().all(|&b| b == 0x5C));

        bridge.stop();
        let _ = srv_handle.join();
        drop(host_hau0);
        let _ = std::fs::remove_file(&ctl_path);
        let _ = std::fs::remove_file(&fb_path);
        let _ = std::fs::remove_file(&audio_path);
    }
}
