//! Zero-timer QEMU `-display dbus,gl=on` display, input, cursor, and audio bridge.
//!
//! Connects to a per-VM QEMU D-Bus Unix socket (`dbus:/path/to/vm.sock`), registers
//! an `org.qemu.Display1.Listener` (receiving GPU `ScanoutDMABUF` + `UpdateDMABUF`
//! notifications immediately on every `virtio-vga-gl` swap without VNC's 30ms timer),
//! imports DMA-BUF textures on the host GPU via `VulkanDmabufImporter`, and forwards
//! HID input (`Mouse`, `Keyboard`, `SetUIInfo` resize), hardware cursor shapes, and
//! `-audiodev dbus` PCM audio.
//!
//! Architecture notes:
//! - `ScanoutDMABUF` / `UpdateDMABUF` run on QEMU's P2P `zbus` listener thread (separate
//!   from the session-bus input connection). Only the GPU->staging DMA copy (~0.3ms) runs
//!   synchronously before replying to QEMU (so QEMU cannot overwrite the DMA-BUF mid-copy).
//! - CPU copy/swizzle, optional nearest-neighbor scaling, and `ExternalFrameSlot::push_arc`
//!   run asynchronously on a dedicated `FramePublisher` thread using a double-buffered
//!   wait-free-producer mailbox and a recycled `FrameBufPool` (zero per-frame 8MB malloc/free).

use crate::nvenc_encoder::{ExternalFrameSlot, FramePixelFormat};
use crate::rfb_bridge::{scale_bgra_nearest_into, CursorSlot, FrameBufPool};
use crate::vulkan_dmabuf::{copy_staged_raw, StagedFrame, VulkanDmabufImporter};
use infinigpu_proto::{
    now_us, AudioCodec, AudioPacket, CursorShapePacket, InputEvent, MonitorInfo, MAX_CURSOR_DIM,
};
use log::{debug, info, warn};
use qemu_display::{
    Audio, AudioInHandler, AudioOutHandler, Console, ConsoleListenerHandler, Cursor, MouseButton,
    MouseSet, PCMInfo, Scanout, ScanoutDMABUF, Update, UpdateDMABUF, Volume,
};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Callback invoked whenever QEMU `-audiodev dbus` emits a PCM audio chunk.
pub type AudioPublishFn = Arc<dyn Fn(AudioPacket) + Send + Sync>;

/// Maximum queued microphone PCM bytes (~1s of 48kHz stereo S16LE).
const MAX_AUDIO_IN_BUFFER_BYTES: usize = 48_000 * 2 * 2;

#[inline]
fn pack_dims(w: u16, h: u16) -> u32 {
    ((w as u32) << 16) | (h as u32)
}

#[inline]
fn unpack_dims(v: u32) -> (u16, u16) {
    ((v >> 16) as u16, (v & 0xFFFF) as u16)
}

struct PublisherMailbox {
    /// Staging slot (`0` or `1`) currently being read by the publisher worker, if any.
    active_slot: Option<usize>,
    /// Latest unstarted staged frame waiting for the worker (always `slot != active_slot`).
    pending: Option<StagedFrame>,
    stop: bool,
}

/// Wait-free-producer double-buffered worker that decouples CPU pixel copy/swizzle/scaling
/// from QEMU's `UpdateDMABUF` reply path so `virtio-vga-gl` unblocks right after the GPU DMA copy.
struct FramePublisher {
    shared: Arc<(Mutex<PublisherMailbox>, Condvar, Condvar)>, // (mailbox, work_cvar, idle_cvar)
    worker: Option<JoinHandle<()>>,
}

impl FramePublisher {
    fn spawn(
        slot: ExternalFrameSlot,
        target_size: Arc<AtomicU32>,
        frames_captured: Arc<AtomicU64>,
    ) -> Self {
        let shared = Arc::new((
            Mutex::new(PublisherMailbox {
                active_slot: None,
                pending: None,
                stop: false,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let shared_t = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("dbus-frame-pub".into())
            .spawn(move || {
                let (lock, work_cvar, idle_cvar) = &*shared_t;
                let mut pool = FrameBufPool::new(4);
                let mut scratch_fb: Vec<u8> = Vec::new();
                loop {
                    let staged = {
                        let mut mb = lock.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(frame) = mb.pending.take() {
                                mb.active_slot = Some(frame.slot);
                                break Some(frame);
                            }
                            if mb.stop {
                                break None;
                            }
                            mb = work_cvar.wait(mb).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let Some(frame) = staged else {
                        break;
                    };

                    let w = frame.width.min(7680) as u16;
                    let h = frame.height.min(4320) as u16;
                    if w > 0 && h > 0 {
                        // Preserve native channel order (RGBA for XB24/AB24, BGRA for XR24/AR24)
                        // so the encoder's ColorConvertPool converts directly without CPU swap_rb.
                        let fmt = if frame.swap_rb {
                            FramePixelFormat::Rgba
                        } else {
                            FramePixelFormat::Bgra
                        };
                        let (tw, th) = unpack_dims(target_size.load(Ordering::Relaxed));
                        let need_scale = tw > 0 && th > 0 && (tw != w || th != h);
                        if need_scale {
                            // SAFETY: `frame.slot` is marked active in `mailbox`, and the producer
                            // calls `wait_idle()` before reallocating staging buffers or dropping
                            // `VulkanDmabufImporter`.
                            unsafe { copy_staged_raw(&frame, &mut scratch_fb) };
                            let arc = pool.fill_and_clone(|dst| {
                                scale_bgra_nearest_into(&scratch_fb, w, h, tw, th, dst);
                            });
                            slot.push_arc_with_format(tw, th, fmt, arc);
                        } else {
                            let arc = pool.fill_and_clone(|dst| {
                                // SAFETY: Same lifetime/exclusivity guarantee as above.
                                unsafe { copy_staged_raw(&frame, dst) };
                            });
                            slot.push_arc_with_format(w, h, fmt, arc);
                        }
                        frames_captured.fetch_add(1, Ordering::Relaxed);
                    }

                    let mut mb = lock.lock().unwrap_or_else(|e| e.into_inner());
                    mb.active_slot = None;
                    if mb.pending.is_none() {
                        idle_cvar.notify_all();
                    }
                }
            })
            .ok();

        Self { shared, worker }
    }

    fn is_async(&self) -> bool {
        self.worker.is_some()
    }

    /// Returns a staging slot (`0` or `1`) guaranteed not to be read by the worker.
    /// Never blocks: if an older unstarted frame is still pending in the free slot,
    /// it is discarded and its slot is reused for the newer frame.
    fn acquire_slot(&self) -> usize {
        let (lock, _, _) = &*self.shared;
        let mut mb = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(stale) = mb.pending.take() {
            return stale.slot;
        }
        match mb.active_slot {
            Some(0) => 1,
            _ => 0,
        }
    }

    /// Hands a completed GPU->staging frame to the worker and wakes it immediately.
    fn submit(&self, staged: StagedFrame) {
        let (lock, work_cvar, _) = &*self.shared;
        let mut mb = lock.lock().unwrap_or_else(|e| e.into_inner());
        mb.pending = Some(staged);
        work_cvar.notify_one();
    }

    /// Discards any unstarted pending frame and waits until the worker finishes reading
    /// its active staging slot. Must be called before reallocating or dropping staging buffers.
    fn wait_idle(&self) {
        if self.worker.is_none() {
            return;
        }
        let (lock, _, idle_cvar) = &*self.shared;
        let mut mb = lock.lock().unwrap_or_else(|e| e.into_inner());
        mb.pending = None;
        while mb.active_slot.is_some() {
            mb = idle_cvar.wait(mb).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for FramePublisher {
    fn drop(&mut self) {
        if let Some(handle) = self.worker.take() {
            {
                let (lock, work_cvar, _) = &*self.shared;
                let mut mb = lock.lock().unwrap_or_else(|e| e.into_inner());
                mb.pending = None;
                mb.stop = true;
                work_cvar.notify_one();
            }
            let _ = handle.join();
        }
    }
}

struct ListenerImpl {
    display_id: u8,
    active_display: Arc<AtomicU8>,
    console_fb_sizes: Arc<Mutex<HashMap<u8, (u16, u16)>>>,
    listener_disconnected: Arc<AtomicBool>,
    slot: ExternalFrameSlot,
    cursor_slot: Arc<CursorSlot>,
    fb_size: Arc<AtomicU32>,
    target_size: Arc<AtomicU32>,
    frames_captured: Arc<AtomicU64>,
    // IMPORTANT: `publisher` MUST be declared before `importer` so Rust drops `publisher`
    // (joining its worker thread) strictly before `importer` unmaps/destroys staging buffers.
    publisher: FramePublisher,
    importer: Option<VulkanDmabufImporter>,
    // Used only for the 2D software `Scanout`/`Update` fallback (e.g. BIOS/GRUB).
    local_fb: Vec<u8>,
    sw_pool: FrameBufPool,
    fb_w: u16,
    fb_h: u16,
    dmabuf_active: bool,
    /// Set once QEMU emits `UpdateDMABUF` on this active scanout session.
    /// In QEMU `ui/dbus-listener.c`, `ScanoutDMABUF` precedes `UpdateDMABUF` on every
    /// `virtio-gpu` atomic flip, so skipping duplicate readback on same-size flips once
    /// `UpdateDMABUF` has been observed avoids double GPU->CPU copies and double encodes.
    has_seen_update_dmabuf: bool,
    /// Log-once guard so `UpdateDMABUF` arriving without an active scanout cannot spam logs.
    logged_no_active_scanout: bool,
}

impl ListenerImpl {
    #[inline]
    fn is_active_display(&self) -> bool {
        self.active_display.load(Ordering::Acquire) == self.display_id
    }

    fn record_display_fb_size(&self, w: u16, h: u16) {
        if let Ok(mut map) = self.console_fb_sizes.lock() {
            map.insert(self.display_id, (w, h));
        }
        if self.is_active_display() {
            self.fb_size.store(pack_dims(w, h), Ordering::Relaxed);
        }
    }

    fn push_bgra_slice(&mut self, bgra: &[u8], w: u16, h: u16) {
        if !self.is_active_display() {
            return;
        }
        let expected = (w as usize) * (h as usize) * 4;
        if w == 0 || h == 0 || bgra.len() < expected {
            return;
        }
        let (tw, th) = unpack_dims(self.target_size.load(Ordering::Relaxed));
        if tw > 0 && th > 0 && (tw != w || th != h) {
            let arc = self.sw_pool.fill_and_clone(|dst| {
                scale_bgra_nearest_into(bgra, w, h, tw, th, dst);
            });
            self.slot.push_arc(tw, th, arc);
        } else {
            let arc = self.sw_pool.fill_and_clone(|dst| {
                dst.clear();
                dst.extend_from_slice(&bgra[..expected]);
            });
            self.slot.push_arc(w, h, arc);
        }
        self.frames_captured.fetch_add(1, Ordering::Relaxed);
    }

    fn capture_dmabuf(&mut self, ctx: &str) {
        if !self.is_active_display() {
            return;
        }
        // Skip redundant GPU->staging->CPU readbacks while HPRS direct zero-copy owns the
        // display and a cached desktop frame is already retained for instant restoration.
        if self.slot.should_skip_desktop_capture() {
            return;
        }
        if self.publisher.is_async() {
            let slot_idx = self.publisher.acquire_slot();
            let Some(ref importer) = self.importer else {
                return;
            };
            match importer.copy_to_staging(slot_idx) {
                Ok(staged) => {
                    self.logged_no_active_scanout = false;
                    self.publisher.submit(staged);
                }
                Err(e) => {
                    if !self.logged_no_active_scanout || !e.contains("no active DMA-BUF scanout") {
                        warn!("DMA-BUF {ctx} readback error: {e}");
                        if e.contains("no active DMA-BUF scanout") {
                            self.logged_no_active_scanout = true;
                        }
                    }
                }
            }
        } else {
            let Some(ref importer) = self.importer else {
                return;
            };
            let mut tmp = std::mem::take(&mut self.local_fb);
            let res = importer.readback_bgra(&mut tmp);
            match res {
                Ok((w, h)) => {
                    self.logged_no_active_scanout = false;
                    self.push_bgra_slice(&tmp, w, h);
                }
                Err(e) => {
                    if !self.logged_no_active_scanout || !e.contains("no active DMA-BUF scanout") {
                        warn!("DMA-BUF {ctx} readback error: {e}");
                        if e.contains("no active DMA-BUF scanout") {
                            self.logged_no_active_scanout = true;
                        }
                    }
                }
            }
            self.local_fb = tmp;
        }
    }
}

#[async_trait::async_trait]
impl ConsoleListenerHandler for ListenerImpl {
    async fn scanout(&mut self, scanout: Scanout) {
        if self.dmabuf_active {
            debug!(
                "QEMU D-Bus display switched from DMA-BUF to 2D Scanout ({}x{})",
                scanout.width, scanout.height
            );
            self.publisher.wait_idle();
            if let Some(ref mut importer) = self.importer {
                importer.clear_scanout_cache();
            }
            self.dmabuf_active = false;
            self.has_seen_update_dmabuf = false;
            self.logged_no_active_scanout = false;
        }
        let w = scanout.width.min(7680) as usize;
        let h = scanout.height.min(4320) as usize;
        let stride = scanout.stride as usize;
        if w == 0 || h == 0 || stride < w * 4 {
            return;
        }
        self.fb_w = w as u16;
        self.fb_h = h as u16;
        self.record_display_fb_size(self.fb_w, self.fb_h);
        self.local_fb.resize(w * h * 4, 0);
        for row in 0..h {
            let src_off = row * stride;
            let dst_off = row * w * 4;
            if src_off + w * 4 <= scanout.data.len() {
                self.local_fb[dst_off..dst_off + w * 4]
                    .copy_from_slice(&scanout.data[src_off..src_off + w * 4]);
            }
        }
        let fb = std::mem::take(&mut self.local_fb);
        self.push_bgra_slice(&fb, self.fb_w, self.fb_h);
        self.local_fb = fb;
    }

    async fn update(&mut self, update: Update) {
        if self.dmabuf_active || self.fb_w == 0 || self.fb_h == 0 {
            return;
        }
        let fbw = self.fb_w as usize;
        let fbh = self.fb_h as usize;
        let rx = update.x.max(0) as usize;
        let ry = update.y.max(0) as usize;
        let rw = update.w.max(0) as usize;
        let rh = update.h.max(0) as usize;
        let stride = update.stride as usize;
        for row in 0..rh {
            let dst_y = ry + row;
            if dst_y >= fbh || rx >= fbw {
                break;
            }
            let copy_px = rw.min(fbw - rx);
            let src_off = row * stride;
            let dst_off = (dst_y * fbw + rx) * 4;
            if src_off + copy_px * 4 <= update.data.len()
                && dst_off + copy_px * 4 <= self.local_fb.len()
            {
                self.local_fb[dst_off..dst_off + copy_px * 4]
                    .copy_from_slice(&update.data[src_off..src_off + copy_px * 4]);
            }
        }
        let fb = std::mem::take(&mut self.local_fb);
        self.push_bgra_slice(&fb, self.fb_w, self.fb_h);
        self.local_fb = fb;
    }

    async fn scanout_dmabuf(&mut self, scanout: ScanoutDMABUF) {
        if scanout.width == 0
            || scanout.height == 0
            || scanout.width > 7680
            || scanout.height > 4320
        {
            warn!(
                "Ignoring out-of-range ScanoutDMABUF dimensions {}x{}",
                scanout.width, scanout.height
            );
            return;
        }
        let Some(ref mut importer) = self.importer else {
            warn!("Received ScanoutDMABUF but VulkanDmabufImporter is unavailable");
            return;
        };
        let staging_dims_changed = importer.staging_dims() != Some((scanout.width, scanout.height));
        if staging_dims_changed {
            // Ensure the async publisher is not reading old staging buffers before reallocation.
            self.publisher.wait_idle();
        }
        let fd0 = scanout.fd[0];
        let Some(ref mut importer) = self.importer else {
            return;
        };
        match importer.set_scanout_planes(
            fd0,
            scanout.width,
            scanout.height,
            &scanout.stride,
            &scanout.offset,
            scanout.num_planes,
            scanout.fourcc,
            scanout.modifier,
            scanout.y0_top,
        ) {
            Ok(()) => {
                let was_active = self.dmabuf_active;
                let new_w = scanout.width.min(7680) as u16;
                let new_h = scanout.height.min(4320) as u16;
                let dims_changed = new_w != self.fb_w || new_h != self.fb_h;
                self.dmabuf_active = true;
                self.logged_no_active_scanout = false;
                self.fb_w = new_w;
                self.fb_h = new_h;
                self.record_display_fb_size(self.fb_w, self.fb_h);
                if !was_active || dims_changed || !self.has_seen_update_dmabuf {
                    self.capture_dmabuf("scanout");
                }
            }
            Err(e) => {
                warn!("VulkanDmabufImporter set_scanout failed: {e}");
            }
        }
    }

    async fn update_dmabuf(&mut self, _update: UpdateDMABUF) {
        let has_scanout = self
            .importer
            .as_ref()
            .is_some_and(VulkanDmabufImporter::has_active_scanout);
        if !has_scanout {
            if !self.logged_no_active_scanout {
                debug!(
                    "Ignoring UpdateDMABUF without active DMA-BUF scanout (dmabuf_active={})",
                    self.dmabuf_active
                );
                self.logged_no_active_scanout = true;
            }
            return;
        }
        self.dmabuf_active = true;
        self.has_seen_update_dmabuf = true;
        self.capture_dmabuf("update");
    }

    async fn disable(&mut self) {
        debug!(
            "QEMU D-Bus scanout disabled (was dmabuf_active={})",
            self.dmabuf_active
        );
        self.publisher.wait_idle();
        // Do NOT clear the importer's active scanout on transient Disable: QEMU can continue
        // issuing UpdateDMABUF against the existing scanout without a preceding ScanoutDMABUF.
        // Cache is cleared on 2D Scanout, resolution change, and disconnected().
        self.dmabuf_active = false;
        self.has_seen_update_dmabuf = false;
    }

    async fn mouse_set(&mut self, _set: MouseSet) {}

    async fn cursor_define(&mut self, cursor: Cursor) {
        if !self.is_active_display() {
            return;
        }
        let w = cursor.width.max(0) as u16;
        let h = cursor.height.max(0) as u16;
        if w > MAX_CURSOR_DIM || h > MAX_CURSOR_DIM {
            return;
        }
        let expected = (w as usize) * (h as usize) * 4;
        if w == 0 || h == 0 || cursor.data.len() < expected {
            self.cursor_slot.publish(CursorShapePacket {
                width: 0,
                height: 0,
                hotspot_x: 0,
                hotspot_y: 0,
                visible: false,
                rgba: Vec::new(),
            });
            return;
        }
        // QEMU D-Bus Cursor data is ARGB8888 little-endian (BGRA bytes); convert to RGBA.
        let mut rgba = Vec::with_capacity(expected);
        for px in cursor.data[..expected].as_chunks::<4>().0 {
            rgba.push(px[2]); // R
            rgba.push(px[1]); // G
            rgba.push(px[0]); // B
            rgba.push(px[3]); // A
        }
        self.cursor_slot.publish(CursorShapePacket {
            width: w,
            height: h,
            hotspot_x: cursor.hot_x.max(0) as u16,
            hotspot_y: cursor.hot_y.max(0) as u16,
            visible: true,
            rgba,
        });
    }

    fn disconnected(&mut self) {
        debug!(
            "QEMU D-Bus display listener (display={}) disconnected",
            self.display_id
        );
        self.listener_disconnected.store(true, Ordering::Release);
        self.publisher.wait_idle();
        if let Some(ref mut importer) = self.importer {
            importer.clear_scanout_cache();
        }
        self.dmabuf_active = false;
        self.has_seen_update_dmabuf = false;
        self.logged_no_active_scanout = false;
    }

    fn interfaces(&self) -> Vec<String> {
        Vec::new()
    }
}

struct DbusAudioHandler {
    publish: AudioPublishFn,
    sample_rate: u32,
    channels: u8,
}

#[async_trait::async_trait]
impl AudioOutHandler for DbusAudioHandler {
    async fn init(&mut self, _id: u64, info: PCMInfo) {
        self.sample_rate = info.freq.max(8000);
        self.channels = info.nchannels.clamp(1, 2);
        info!(
            "QEMU D-Bus audio output initialized: {}ch {}Hz {}bit",
            self.channels, self.sample_rate, info.bits
        );
    }

    async fn fini(&mut self, _id: u64) {}
    async fn set_enabled(&mut self, _id: u64, _enabled: bool) {}
    async fn set_volume(&mut self, _id: u64, _volume: Volume) {}

    async fn write(&mut self, _id: u64, data: Vec<u8>) {
        if data.is_empty() {
            return;
        }
        let pkt = AudioPacket {
            timestamp_us: now_us(),
            sample_rate: self.sample_rate,
            channels: self.channels,
            codec: AudioCodec::PcmS16Le,
            data,
        };
        (self.publish)(pkt);
    }
}

struct DbusAudioInHandler {
    buf: Arc<Mutex<VecDeque<u8>>>,
    enabled: bool,
}

#[async_trait::async_trait]
impl AudioInHandler for DbusAudioInHandler {
    async fn init(&mut self, _id: u64, info: PCMInfo) {
        info!(
            "QEMU D-Bus audio input initialized: {}ch {}Hz {}bit",
            info.nchannels, info.freq, info.bits
        );
    }

    async fn fini(&mut self, _id: u64) {
        self.enabled = false;
        if let Ok(mut q) = self.buf.lock() {
            q.clear();
        }
    }

    async fn set_enabled(&mut self, _id: u64, enabled: bool) {
        self.enabled = enabled;
        // Always flush stale buffered PCM both on disable and right when recording starts.
        if let Ok(mut q) = self.buf.lock() {
            q.clear();
        }
    }

    async fn set_volume(&mut self, _id: u64, _volume: Volume) {}

    async fn read(&mut self, _id: u64, size: u64) -> Vec<u8> {
        let want = (size as usize).min(65_536);
        if want == 0 {
            return Vec::new();
        }
        if !self.enabled {
            if let Ok(mut q) = self.buf.lock() {
                q.clear();
            }
            return vec![0u8; want];
        }
        let mut out = Vec::with_capacity(want);
        if let Ok(mut q) = self.buf.lock() {
            let take = want.min(q.len());
            out.extend(q.drain(..take));
        }
        if out.len() < want {
            out.resize(want, 0);
        }
        out
    }
}

/// Active QEMU `-display dbus,gl=on` bridge for one VM.
pub struct DbusBridge {
    addr: String,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    frames_captured: Arc<AtomicU64>,
    fb_size: Arc<AtomicU32>,
    target_size: Arc<AtomicU32>,
    cursor_slot: Arc<CursorSlot>,
    monitors: Arc<Mutex<Vec<MonitorInfo>>>,
    input_tx: mpsc::Sender<(InputEvent, Option<(u16, u16)>)>,
    audio_in_buf: Arc<Mutex<VecDeque<u8>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl DbusBridge {
    pub fn spawn(
        socket_path: String,
        gpu_index: u32,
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
        let monitors = Arc::new(Mutex::new(Vec::<MonitorInfo>::new()));
        let (input_tx, input_rx) = mpsc::channel::<(InputEvent, Option<(u16, u16)>)>();
        let audio_in_buf = Arc::new(Mutex::new(VecDeque::with_capacity(32_768)));

        let addr_for_thread = socket_path.clone();
        let stop_t = stop.clone();
        let conn_t = connected.clone();
        let frames_t = frames_captured.clone();
        let fb_t = fb_size.clone();
        let tgt_t = target_size.clone();
        let cur_t = cursor_slot.clone();
        let mon_t = monitors.clone();
        let audio_in_t = audio_in_buf.clone();

        let handle = thread::Builder::new()
            .name("dbus-bridge".into())
            .spawn(move || {
                futures_lite::future::block_on(run_dbus_loop(
                    addr_for_thread,
                    gpu_index,
                    slot,
                    stop_t,
                    conn_t,
                    frames_t,
                    fb_t,
                    tgt_t,
                    cur_t,
                    mon_t,
                    input_rx,
                    audio_publish,
                    audio_in_t,
                ));
            })
            .expect("failed to spawn dbus bridge thread");

        Arc::new(Self {
            addr: format!("dbus:{socket_path}"),
            stop,
            connected,
            frames_captured,
            fb_size,
            target_size,
            cursor_slot,
            monitors,
            input_tx,
            audio_in_buf,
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

    /// Returns the currently discovered QEMU graphic console layout.
    pub fn monitor_layout(&self) -> Vec<MonitorInfo> {
        let mut list = self.monitors.lock().map(|g| g.clone()).unwrap_or_default();
        let (fb_w, fb_h) = self.fb_size();
        if let Some(primary) = list.first_mut() {
            if fb_w > 0 && fb_h > 0 && (primary.width != fb_w || primary.height != fb_h) {
                primary.width = fb_w;
                primary.height = fb_h;
                let mut x_cursor = fb_w as i32;
                for m in list.iter_mut().skip(1) {
                    m.x = x_cursor;
                    x_cursor = x_cursor.saturating_add(m.width as i32);
                }
            }
        } else if fb_w > 0 && fb_h > 0 {
            list.push(MonitorInfo {
                id: 0,
                name: "Display 0".into(),
                width: fb_w,
                height: fb_h,
                x: 0,
                y: 0,
                primary: true,
            });
        }
        list
    }

    pub fn set_target_size(&self, width: u16, height: u16) {
        self.target_size
            .store(pack_dims(width, height), Ordering::Relaxed);
    }

    pub fn send_input(&self, event: &InputEvent) {
        self.send_input_with_source_size(event, None);
    }

    /// Injects an `InputEvent` using the caller session's actual `(stream_w, stream_h)`
    /// coordinate space so concurrent sessions or resize transitions never misalign clicks.
    pub fn send_input_with_source_size(&self, event: &InputEvent, src_size: Option<(u16, u16)>) {
        if let InputEvent::Resize { width, height } = event {
            let w = (*width).clamp(640, 3840) & !1;
            let h = (*height).clamp(480, 2160) & !1;
            self.set_target_size(w, h);
        }
        let _ = self.input_tx.send((event.clone(), src_size));
    }

    /// Queues client microphone PCM S16LE bytes for QEMU's `-audiodev dbus` input listener.
    pub fn push_audio_in(&self, pkt: &AudioPacket) {
        if pkt.codec != AudioCodec::PcmS16Le || pkt.data.is_empty() {
            return;
        }
        if let Ok(mut q) = self.audio_in_buf.lock() {
            q.extend(&pkt.data);
            if q.len() > MAX_AUDIO_IN_BUFFER_BYTES {
                let excess = q.len() - MAX_AUDIO_IN_BUFFER_BYTES;
                // Keep 4-byte (stereo S16LE) frame alignment when trimming oldest bytes.
                let drop_bytes = (excess + 3) & !3;
                let actual = drop_bytes.min(q.len());
                q.drain(..actual);
            }
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Ok(mut h) = self.worker.lock() {
            if let Some(handle) = h.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for DbusBridge {
    fn drop(&mut self) {
        self.stop();
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_dbus_loop(
    socket_path: String,
    gpu_index: u32,
    slot: ExternalFrameSlot,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    frames_captured: Arc<AtomicU64>,
    fb_size: Arc<AtomicU32>,
    target_size: Arc<AtomicU32>,
    cursor_slot: Arc<CursorSlot>,
    monitors: Arc<Mutex<Vec<MonitorInfo>>>,
    input_rx: mpsc::Receiver<(InputEvent, Option<(u16, u16)>)>,
    audio_publish: Option<AudioPublishFn>,
    audio_in_buf: Arc<Mutex<VecDeque<u8>>>,
) {
    // Defense-in-depth against D-Bus address parameter injection (e.g. ';' or ',' in socket path).
    if socket_path.is_empty()
        || socket_path.contains(';')
        || socket_path.contains(',')
        || socket_path.contains('\0')
        || socket_path.contains("..")
    {
        warn!("Refusing unsafe QEMU D-Bus socket path: {:?}", socket_path);
        connected.store(false, Ordering::Relaxed);
        return;
    }
    let dbus_addr = if socket_path.starts_with("unix:") {
        socket_path.clone()
    } else {
        format!("unix:path={socket_path}")
    };

    while !stop.load(Ordering::Relaxed) {
        match run_dbus_session(
            &dbus_addr,
            gpu_index,
            &slot,
            &stop,
            &connected,
            &frames_captured,
            &fb_size,
            &target_size,
            &cursor_slot,
            &monitors,
            &input_rx,
            &audio_publish,
            &audio_in_buf,
        )
        .await
        {
            Ok(()) => break,
            Err(e) => {
                connected.store(false, Ordering::Relaxed);
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                warn!("QEMU D-Bus display ({dbus_addr}) disconnected: {e} — retrying in 500ms");
                thread::sleep(Duration::from_millis(500));
            }
        }
    }
    connected.store(false, Ordering::Relaxed);
}

fn is_missing_dbus_object(err: &qemu_display::Error) -> bool {
    let s = err.to_string();
    s.contains("org.freedesktop.DBus.Error.UnknownObject")
        || s.contains("org.freedesktop.DBus.Error.UnknownMethod")
        || s.contains("Object does not exist")
}

fn is_transient_input_error(err: &zbus::Error) -> bool {
    match err {
        zbus::Error::MethodError(name, ..) => {
            let n = name.as_str();
            n == "org.qemu.Display1.Error.Invalid"
                || n == "org.qemu.Display1.Error.Unsupported"
                || n == "org.freedesktop.DBus.Error.InvalidArgs"
        }
        _ => false,
    }
}

const MAX_PROBED_CONSOLES: u32 = 8;

#[derive(Default)]
struct InputDispatchState {
    active_display: u8,
    stylus_tip_down: bool,
    stylus_right_down: bool,
    stylus_middle_down: bool,
    logged_rel_motion_unsupported: bool,
    logged_stylus_fallback: bool,
}

async fn enumerate_graphic_consoles(
    conn: &zbus::Connection,
    primary: Console,
    fb_size: &AtomicU32,
) -> (Vec<Console>, Vec<MonitorInfo>) {
    let mut consoles = vec![primary];
    let mut layout = Vec::new();
    let mut x_cursor: i32 = 0;

    for idx in 1..MAX_PROBED_CONSOLES {
        let Ok(candidate) = Console::new(conn, idx).await else {
            break;
        };
        match candidate.proxy.type_().await {
            Ok(kind) if kind.eq_ignore_ascii_case("Graphic") => {
                consoles.push(candidate);
            }
            Ok(_) => {
                // Skip non-graphic consoles (e.g. serial/monitor text consoles).
            }
            Err(_) => break,
        }
    }

    let (fb_w, fb_h) = unpack_dims(fb_size.load(Ordering::Relaxed));
    for (idx, c) in consoles.iter().enumerate() {
        let name = c
            .label()
            .await
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("Display {idx}"));
        let cw = c.width().await.ok().unwrap_or(0).min(7680) as u16;
        let ch = c.height().await.ok().unwrap_or(0).min(4320) as u16;
        let (width, height) = if idx == 0 && cw == 0 && ch == 0 {
            (fb_w, fb_h)
        } else {
            (cw, ch)
        };
        layout.push(MonitorInfo {
            id: idx as u8,
            name,
            width,
            height,
            x: x_cursor,
            y: 0,
            primary: idx == 0,
        });
        x_cursor = x_cursor.saturating_add(width as i32);
    }

    (consoles, layout)
}

#[allow(clippy::too_many_arguments)]
async fn run_dbus_session(
    dbus_addr: &str,
    gpu_index: u32,
    slot: &ExternalFrameSlot,
    stop: &AtomicBool,
    connected: &AtomicBool,
    frames_captured: &Arc<AtomicU64>,
    fb_size: &Arc<AtomicU32>,
    target_size: &Arc<AtomicU32>,
    cursor_slot: &Arc<CursorSlot>,
    monitors: &Arc<Mutex<Vec<MonitorInfo>>>,
    input_rx: &mpsc::Receiver<(InputEvent, Option<(u16, u16)>)>,
    audio_publish: &Option<AudioPublishFn>,
    audio_in_buf: &Arc<Mutex<VecDeque<u8>>>,
) -> Result<(), String> {
    let conn = zbus::connection::Builder::address(dbus_addr)
        .map_err(|e| format!("invalid dbus address: {e}"))?
        .build()
        .await
        .map_err(|e| format!("dbus connect failed: {e}"))?;

    let primary = Console::new(&conn, 0)
        .await
        .map_err(|e| format!("Console_0 init failed: {e}"))?;

    let (consoles, discovered_monitors) = enumerate_graphic_consoles(&conn, primary, fb_size).await;
    if consoles.len() > 1 {
        info!(
            "Discovered {} QEMU D-Bus graphic consoles on {dbus_addr}",
            consoles.len()
        );
    }
    if let Ok(mut g) = monitors.lock() {
        *g = discovered_monitors.clone();
    }

    let active_display = Arc::new(AtomicU8::new(0));
    let console_fb_sizes: Arc<Mutex<HashMap<u8, (u16, u16)>>> = Arc::new(Mutex::new(
        discovered_monitors
            .iter()
            .filter(|m| m.width > 0 && m.height > 0)
            .map(|m| (m.id, (m.width, m.height)))
            .collect(),
    ));
    let listener_disconnected = Arc::new(AtomicBool::new(false));

    for (idx, console) in consoles.iter().enumerate() {
        let importer = match VulkanDmabufImporter::new(gpu_index) {
            Ok(imp) => Some(imp),
            Err(e) => {
                if idx == 0 {
                    warn!("VulkanDmabufImporter init failed ({e}); 2D Scanout only");
                }
                None
            }
        };
        let publisher =
            FramePublisher::spawn(slot.clone(), target_size.clone(), frames_captured.clone());
        let listener = ListenerImpl {
            display_id: idx as u8,
            active_display: Arc::clone(&active_display),
            console_fb_sizes: Arc::clone(&console_fb_sizes),
            listener_disconnected: Arc::clone(&listener_disconnected),
            slot: slot.clone(),
            cursor_slot: cursor_slot.clone(),
            fb_size: fb_size.clone(),
            target_size: target_size.clone(),
            frames_captured: frames_captured.clone(),
            publisher,
            importer,
            local_fb: Vec::new(),
            sw_pool: FrameBufPool::new(4),
            fb_w: 0,
            fb_h: 0,
            dmabuf_active: false,
            has_seen_update_dmabuf: false,
            logged_no_active_scanout: false,
        };
        if let Err(e) = console.register_listener(listener).await {
            if idx == 0 {
                return Err(format!("register_listener(0) failed: {e}"));
            }
            warn!("register_listener({idx}) failed on {dbus_addr}: {e}");
        }
    }

    // Optional `-audiodev dbus` out & in (microphone) listeners.
    let mut _audio_holder: Option<Audio> = None;
    match Audio::new(&conn, None::<&str>).await {
        Ok(mut audio) => {
            let mut any_registered = false;
            let mut audio_object_missing = false;
            if let Some(ref pub_fn) = audio_publish {
                let handler = DbusAudioHandler {
                    publish: pub_fn.clone(),
                    sample_rate: 48_000,
                    channels: 2,
                };
                match audio.register_out_listener(handler).await {
                    Ok(()) => {
                        info!("Registered QEMU D-Bus audio output listener ({dbus_addr})");
                        any_registered = true;
                    }
                    Err(e) if is_missing_dbus_object(&e) => {
                        info!("QEMU D-Bus audio not exposed on {dbus_addr} (start VM with -display dbus,...,audiodev=audio0 to enable)");
                        audio_object_missing = true;
                    }
                    Err(e) => warn!("QEMU D-Bus audio output listener registration failed: {e}"),
                }
            }
            if !audio_object_missing {
                let in_handler = DbusAudioInHandler {
                    buf: audio_in_buf.clone(),
                    enabled: false,
                };
                match audio.register_in_listener(in_handler).await {
                    Ok(()) => {
                        info!("Registered QEMU D-Bus audio input listener ({dbus_addr})");
                        any_registered = true;
                    }
                    Err(e) if is_missing_dbus_object(&e) => {
                        info!("QEMU D-Bus audio not exposed on {dbus_addr} (start VM with -display dbus,...,audiodev=audio0 to enable)");
                    }
                    Err(e) => warn!("QEMU D-Bus audio input listener registration failed: {e}"),
                }
            }
            if any_registered {
                _audio_holder = Some(audio);
            }
        }
        Err(e) => {
            warn!("QEMU D-Bus Audio interface unavailable on {dbus_addr} ({e}); ensure QEMU passes -display dbus,...,audiodev=audio0");
        }
    }

    connected.store(true, Ordering::Relaxed);
    info!("QEMU D-Bus zero-timer display connected ({dbus_addr})");

    // Forward viewer input events to QEMU D-Bus Mouse / Keyboard / Console over the session
    // connection (independent of the P2P scanout listener thread), coalescing consecutive
    // MouseMove events so high-rate mice never back up sequential D-Bus RPCs.
    let mut pending_batch: Vec<(InputEvent, Option<(u16, u16)>)> = Vec::with_capacity(16);
    let mut input_state = InputDispatchState::default();
    while !stop.load(Ordering::Relaxed) {
        if listener_disconnected.load(Ordering::Acquire) {
            return Err("QEMU D-Bus display listener disconnected".into());
        }
        match input_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(first) => {
                pending_batch.clear();
                pending_batch.push(first);
                while let Ok((ev, src_sz)) = input_rx.try_recv() {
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
                            continue;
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
                            continue;
                        }
                    }
                    pending_batch.push((ev, src_sz));
                }
                for (ev, src_sz) in pending_batch.drain(..) {
                    if let Err(e) = dispatch_dbus_input(
                        &consoles,
                        &ev,
                        src_sz,
                        fb_size,
                        target_size,
                        &active_display,
                        &console_fb_sizes,
                        &mut input_state,
                    )
                    .await
                    {
                        if is_transient_input_error(&e) {
                            // e.g. `Invalid mouse position` during a concurrent guest resize;
                            // never tear down the DMA-BUF session for a rejected input event.
                            debug!("Ignored transient QEMU D-Bus input error: {e}");
                            continue;
                        }
                        return Err(format!("dbus input dispatch failed: {e}"));
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    Ok(())
}

fn map_abs_coords(
    x: i32,
    y: i32,
    fb_size: &AtomicU32,
    target_size: &AtomicU32,
    src_size: Option<(u16, u16)>,
) -> Option<(u32, u32)> {
    let (fb_w, fb_h) = unpack_dims(fb_size.load(Ordering::Relaxed));
    if fb_w == 0 || fb_h == 0 {
        return None;
    }
    let (tgt_w, tgt_h) = src_size
        .filter(|&(w, h)| w > 0 && h > 0)
        .unwrap_or_else(|| unpack_dims(target_size.load(Ordering::Relaxed)));
    let max_x = fb_w.saturating_sub(1) as u64;
    let max_y = fb_h.saturating_sub(1) as u64;
    if tgt_w > 0 && tgt_h > 0 && (tgt_w != fb_w || tgt_h != fb_h) {
        Some((
            (x.max(0) as u64 * fb_w as u64 / tgt_w as u64).min(max_x) as u32,
            (y.max(0) as u64 * fb_h as u64 / tgt_h as u64).min(max_y) as u32,
        ))
    } else {
        Some((
            (x.max(0) as u64).min(max_x) as u32,
            (y.max(0) as u64).min(max_y) as u32,
        ))
    }
}

async fn sync_mouse_button(
    console: &Console,
    btn: MouseButton,
    was_down: &mut bool,
    now_down: bool,
) -> Result<(), zbus::Error> {
    if now_down && !*was_down {
        console.mouse.press(btn).await?;
        *was_down = true;
    } else if !now_down && *was_down {
        console.mouse.release(btn).await?;
        *was_down = false;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_dbus_input(
    consoles: &[Console],
    ev: &InputEvent,
    src_size: Option<(u16, u16)>,
    fb_size: &AtomicU32,
    target_size: &AtomicU32,
    active_display: &AtomicU8,
    console_fb_sizes: &Mutex<HashMap<u8, (u16, u16)>>,
    state: &mut InputDispatchState,
) -> Result<(), zbus::Error> {
    let idx = (state.active_display as usize).min(consoles.len().saturating_sub(1));
    let console = &consoles[idx];
    match ev {
        InputEvent::SelectDisplay { display_id } => {
            let next_id = if (*display_id as usize) < consoles.len() {
                *display_id
            } else {
                0
            };
            state.active_display = next_id;
            active_display.store(next_id, Ordering::Release);
            if let Ok(map) = console_fb_sizes.lock() {
                if let Some(&(w, h)) = map.get(&next_id) {
                    if w > 0 && h > 0 {
                        fb_size.store(pack_dims(w, h), Ordering::Relaxed);
                    }
                }
            }
            debug!("D-Bus video & input routed to display {}", next_id);
        }
        InputEvent::MouseMove { x, y, absolute } => {
            if *absolute {
                if let Some((mx, my)) = map_abs_coords(*x, *y, fb_size, target_size, src_size) {
                    console.mouse.set_abs_position(mx, my).await?;
                }
            } else if *x != 0 || *y != 0 {
                if let Err(e) = console.mouse.rel_motion(*x, *y).await {
                    if is_transient_input_error(&e) {
                        if !state.logged_rel_motion_unsupported {
                            state.logged_rel_motion_unsupported = true;
                            debug!("QEMU D-Bus relative mouse motion unsupported on current guest pointer: {e}");
                        }
                    } else {
                        return Err(e);
                    }
                }
            }
        }
        InputEvent::Stylus {
            x,
            y,
            pressure,
            tilt_x: _,
            tilt_y: _,
            buttons,
            in_range,
        } => {
            if !state.logged_stylus_fallback {
                state.logged_stylus_fallback = true;
                debug!("Forwarding stylus input via QEMU D-Bus absolute tablet fallback");
            }
            if *in_range || *pressure > 0.0 {
                if let Some((mx, my)) = map_abs_coords(*x, *y, fb_size, target_size, src_size) {
                    console.mouse.set_abs_position(mx, my).await?;
                }
            }
            let tip_down = *in_range && (*pressure > 0.0 || (*buttons & 1) != 0);
            let right_down = *in_range && (*buttons & 2) != 0;
            let middle_down = *in_range && (*buttons & 4) != 0;
            sync_mouse_button(
                console,
                MouseButton::Left,
                &mut state.stylus_tip_down,
                tip_down,
            )
            .await?;
            sync_mouse_button(
                console,
                MouseButton::Right,
                &mut state.stylus_right_down,
                right_down,
            )
            .await?;
            sync_mouse_button(
                console,
                MouseButton::Middle,
                &mut state.stylus_middle_down,
                middle_down,
            )
            .await?;
        }
        InputEvent::MouseButton { button, pressed } => {
            let btn = match *button {
                0 | 1 => MouseButton::Left,
                2 => MouseButton::Middle,
                3 => MouseButton::Right,
                4 => MouseButton::Side,
                5 => MouseButton::Extra,
                _ => return Ok(()),
            };
            if *pressed {
                console.mouse.press(btn).await?;
            } else {
                console.mouse.release(btn).await?;
            }
        }
        InputEvent::MouseWheel { dx, dy } => {
            if *dy != 0 {
                let btn = if *dy > 0 {
                    MouseButton::WheelUp
                } else {
                    MouseButton::WheelDown
                };
                let steps = ((*dy as i32).unsigned_abs() / 120).clamp(1, 8);
                for _ in 0..steps {
                    console.mouse.press(btn).await?;
                    console.mouse.release(btn).await?;
                }
            }
            if *dx != 0 {
                // QEMU org.qemu.Display1.Mouse maps INPUT_BUTTON_WHEEL_LEFT=7, WHEEL_RIGHT=8.
                let raw_btn: u32 = if *dx < 0 { 7 } else { 8 };
                let steps = ((*dx as i32).unsigned_abs() / 120).clamp(1, 8);
                for _ in 0..steps {
                    if let Err(e) = console
                        .mouse
                        .inner()
                        .call_method("Press", &(raw_btn,))
                        .await
                    {
                        if is_transient_input_error(&e) {
                            break;
                        }
                        return Err(e);
                    }
                    let _ = console
                        .mouse
                        .inner()
                        .call_method("Release", &(raw_btn,))
                        .await;
                }
            }
        }
        InputEvent::Key { scancode, pressed } => {
            // QEMU D-Bus Keyboard uses standard XT Set 1 scancodes (extended 0xE0 encoded with bit 7 set).
            if *scancode > 0 && *scancode <= 0xFF {
                if *pressed {
                    console.keyboard.press(*scancode).await?;
                } else {
                    console.keyboard.release(*scancode).await?;
                }
            }
        }
        InputEvent::Resize { width, height } => {
            let w = ((*width).clamp(640, 3840) & !1) as u32;
            let h = ((*height).clamp(480, 2160) & !1) as u32;
            let _ = console.proxy.set_ui_info(0, 0, 0, 0, w, h).await;
        }
        InputEvent::Clipboard { .. } => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_unpack_dims_roundtrip() {
        assert_eq!(unpack_dims(pack_dims(1920, 1080)), (1920, 1080));
        assert_eq!(unpack_dims(pack_dims(0, 0)), (0, 0));
        assert_eq!(unpack_dims(pack_dims(7680, 4320)), (7680, 4320));
    }

    #[test]
    fn map_abs_coords_handles_identity_scaling_and_clamping() {
        let fb_size = AtomicU32::new(0);
        let target_size = AtomicU32::new(0);
        // Zero framebuffer -> None
        assert_eq!(map_abs_coords(100, 100, &fb_size, &target_size, None), None);

        // 1:1 without scaling + negative/overflow clamping
        fb_size.store(pack_dims(1920, 1080), Ordering::Relaxed);
        assert_eq!(
            map_abs_coords(500, 300, &fb_size, &target_size, None),
            Some((500, 300))
        );
        assert_eq!(
            map_abs_coords(-50, 9999, &fb_size, &target_size, None),
            Some((0, 1079))
        );

        // Scaled via target_size (960x540 -> 1920x1080 = 2x)
        target_size.store(pack_dims(960, 540), Ordering::Relaxed);
        assert_eq!(
            map_abs_coords(480, 270, &fb_size, &target_size, None),
            Some((960, 540))
        );

        // Explicit src_size overrides target_size (3840x2160 -> 1920x1080 = 0.5x)
        assert_eq!(
            map_abs_coords(1920, 1080, &fb_size, &target_size, Some((3840, 2160))),
            Some((960, 540))
        );
    }

    #[test]
    fn frame_publisher_slot_selection_and_idle_lifecycle() {
        let slot = ExternalFrameSlot::default();
        let target_size = Arc::new(AtomicU32::new(0));
        let frames_captured = Arc::new(AtomicU64::new(0));
        let pub_w = FramePublisher::spawn(slot, target_size, frames_captured);
        assert!(pub_w.is_async());
        assert_eq!(pub_w.acquire_slot(), 0);
        // Simulate worker holding slot 0 -> acquire_slot must return slot 1
        {
            let (lock, _, _) = &*pub_w.shared;
            let mut mb = lock.lock().unwrap();
            mb.active_slot = Some(0);
        }
        assert_eq!(pub_w.acquire_slot(), 1);
        {
            let (lock, _, _) = &*pub_w.shared;
            let mut mb = lock.lock().unwrap();
            mb.active_slot = None;
        }
        pub_w.wait_idle();
    }

    #[test]
    fn listener_2d_scanout_update_cursor_and_disconnect() {
        let slot = ExternalFrameSlot::default();
        let cursor_slot = Arc::new(CursorSlot::new());
        let fb_size = Arc::new(AtomicU32::new(0));
        let target_size = Arc::new(AtomicU32::new(0));
        let frames_captured = Arc::new(AtomicU64::new(0));
        let active_display = Arc::new(AtomicU8::new(0));
        let console_fb_sizes = Arc::new(Mutex::new(HashMap::new()));
        let listener_disconnected = Arc::new(AtomicBool::new(false));
        let publisher = FramePublisher::spawn(
            slot.clone(),
            Arc::clone(&target_size),
            Arc::clone(&frames_captured),
        );

        let mut listener = ListenerImpl {
            display_id: 0,
            active_display,
            console_fb_sizes,
            listener_disconnected: Arc::clone(&listener_disconnected),
            slot: slot.clone(),
            cursor_slot: Arc::clone(&cursor_slot),
            fb_size: Arc::clone(&fb_size),
            target_size,
            frames_captured: Arc::clone(&frames_captured),
            publisher,
            importer: None,
            local_fb: Vec::new(),
            sw_pool: FrameBufPool::new(2),
            fb_w: 0,
            fb_h: 0,
            dmabuf_active: false,
            has_seen_update_dmabuf: false,
            logged_no_active_scanout: false,
        };

        futures_lite::future::block_on(async {
            // 2x2 BGRA scanout with padded stride (12 bytes/row instead of 8)
            let mut scanout_bytes = vec![0u8; 24];
            scanout_bytes[0..8].copy_from_slice(&[1, 2, 3, 255, 4, 5, 6, 255]);
            scanout_bytes[12..20].copy_from_slice(&[7, 8, 9, 255, 10, 11, 12, 255]);
            listener
                .scanout(Scanout {
                    width: 2,
                    height: 2,
                    stride: 12,
                    format: 0,
                    data: scanout_bytes,
                })
                .await;
            assert_eq!(unpack_dims(fb_size.load(Ordering::Relaxed)), (2, 2));
            assert_eq!(frames_captured.load(Ordering::Relaxed), 1);

            // Partial 1x1 update at (1, 1)
            listener
                .update(Update {
                    x: 1,
                    y: 1,
                    w: 1,
                    h: 1,
                    stride: 4,
                    format: 0,
                    data: vec![0xAA, 0xBB, 0xCC, 0xFF],
                })
                .await;
            assert_eq!(frames_captured.load(Ordering::Relaxed), 2);
            let latest = slot.latest().unwrap();
            assert_eq!((latest.0, latest.1), (2, 2));
            assert_eq!(&latest.2[12..16], &[0xAA, 0xBB, 0xCC, 0xFF]);

            // Cursor define (BGRA -> RGBA swizzle) and hidden cursor (0x0)
            listener
                .cursor_define(Cursor {
                    width: 1,
                    height: 1,
                    hot_x: 0,
                    hot_y: 0,
                    data: vec![0x10, 0x20, 0x30, 0xFF],
                })
                .await;
            let (gen1, cur) = cursor_slot.snapshot_if_newer(0).unwrap();
            assert!(cur.visible);
            assert_eq!(cur.rgba, vec![0x30, 0x20, 0x10, 0xFF]);

            listener
                .cursor_define(Cursor {
                    width: 0,
                    height: 0,
                    hot_x: 0,
                    hot_y: 0,
                    data: vec![],
                })
                .await;
            let (_, cur2) = cursor_slot.snapshot_if_newer(gen1).unwrap();
            assert!(!cur2.visible);
        });

        listener.disconnected();
        assert!(listener_disconnected.load(Ordering::Acquire));
    }

    #[test]
    fn dbus_audio_out_and_in_handlers() {
        let captured = Arc::new(Mutex::new(Vec::<AudioPacket>::new()));
        let cap_clone = Arc::clone(&captured);
        let mut out_h = DbusAudioHandler {
            publish: Arc::new(move |pkt| cap_clone.lock().unwrap().push(pkt)),
            sample_rate: 44_100,
            channels: 1,
        };
        futures_lite::future::block_on(async {
            out_h
                .init(
                    1,
                    PCMInfo {
                        bits: 16,
                        is_signed: true,
                        is_float: false,
                        freq: 48_000,
                        nchannels: 2,
                        bytes_per_frame: 4,
                        bytes_per_second: 192_000,
                        be: false,
                    },
                )
                .await;
            out_h.write(1, vec![]).await; // empty ignored
            out_h.write(1, vec![1, 2, 3, 4]).await;
        });
        let pkts = captured.lock().unwrap();
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].sample_rate, 48_000);
        assert_eq!(pkts[0].channels, 2);
        assert_eq!(pkts[0].data, vec![1, 2, 3, 4]);

        let in_buf = Arc::new(Mutex::new(VecDeque::from(vec![99u8, 98])));
        let mut in_h = DbusAudioInHandler {
            buf: Arc::clone(&in_buf),
            enabled: false,
        };
        futures_lite::future::block_on(async {
            // Disabled returns silence and clears stale buffered audio
            assert_eq!(in_h.read(1, 4).await, vec![0, 0, 0, 0]);
            assert!(in_buf.lock().unwrap().is_empty());

            // Enabling flushes stale bytes; bytes pushed while enabled are returned and zero-padded
            in_buf.lock().unwrap().extend([1u8, 2]);
            in_h.set_enabled(1, true).await;
            assert!(in_buf.lock().unwrap().is_empty());
            in_buf.lock().unwrap().extend([10u8, 20, 30, 40]);
            let got = in_h.read(1, 6).await;
            assert_eq!(got, vec![10, 20, 30, 40, 0, 0]);
            assert_eq!(in_h.read(1, 0).await, Vec::<u8>::new());
            in_h.fini(1).await;
            assert!(!in_h.enabled);
        });
    }
}
