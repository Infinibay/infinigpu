//! Zero-timer QEMU `-display dbus,gl=on` display, input, cursor, and audio bridge.
//!
//! Connects to a per-VM QEMU D-Bus Unix socket (`dbus:/path/to/vm.sock`), registers
//! an `org.qemu.Display1.Listener` (receiving GPU `ScanoutDMABUF` + `UpdateDMABUF`
//! notifications immediately on every `virtio-vga-gl` swap without VNC's 30ms timer),
//! imports DMA-BUF textures on the host GPU via `VulkanDmabufImporter`, and forwards
//! HID input (`Mouse`, `Keyboard`, `SetUIInfo` resize), hardware cursor shapes, and
//! `-audiodev dbus` PCM audio.

use crate::nvenc_encoder::ExternalFrameSlot;
use crate::rfb_bridge::{scale_bgra_nearest, CursorSlot};
use crate::vulkan_dmabuf::VulkanDmabufImporter;
use infinigpu_proto::{
    now_us, AudioCodec, AudioPacket, CursorShapePacket, InputEvent, MAX_CURSOR_DIM,
};
use log::{info, warn};
use qemu_display::{
    Audio, AudioInHandler, AudioOutHandler, Console, ConsoleListenerHandler, Cursor, MouseButton,
    MouseSet, PCMInfo, Scanout, ScanoutDMABUF, Update, UpdateDMABUF, Volume,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Callback invoked whenever QEMU `-audiodev dbus` emits a PCM audio chunk.
pub type AudioPublishFn = Arc<dyn Fn(AudioPacket) + Send + Sync>;

/// Maximum queued microphone PCM bytes (~1s of 48kHz stereo S16LE).
const MAX_AUDIO_IN_BUFFER_BYTES: usize = 48_000 * 2 * 2;

struct ListenerImpl {
    slot: ExternalFrameSlot,
    cursor_slot: Arc<CursorSlot>,
    fb_size: Arc<Mutex<(u16, u16)>>,
    target_size: Arc<Mutex<(u16, u16)>>,
    frames_captured: Arc<AtomicU64>,
    importer: Option<VulkanDmabufImporter>,
    local_fb: Vec<u8>,
    fb_w: u16,
    fb_h: u16,
    dmabuf_active: bool,
}

impl ListenerImpl {
    fn push_frame(&self, bgra: Vec<u8>, w: u16, h: u16) {
        if w == 0 || h == 0 || bgra.len() < (w as usize) * (h as usize) * 4 {
            return;
        }
        let tgt = self.target_size.lock().map(|g| *g).unwrap_or((0, 0));
        if tgt.0 > 0 && tgt.1 > 0 && (tgt.0 != w || tgt.1 != h) {
            let scaled = scale_bgra_nearest(&bgra, w, h, tgt.0, tgt.1);
            self.slot.push(tgt.0, tgt.1, scaled);
        } else {
            self.slot.push(w, h, bgra);
        }
        self.frames_captured.fetch_add(1, Ordering::Relaxed);
    }
}

#[async_trait::async_trait]
impl ConsoleListenerHandler for ListenerImpl {
    async fn scanout(&mut self, scanout: Scanout) {
        self.dmabuf_active = false;
        let w = scanout.width.min(7680) as usize;
        let h = scanout.height.min(4320) as usize;
        let stride = scanout.stride as usize;
        if w == 0 || h == 0 || stride < w * 4 {
            return;
        }
        self.fb_w = w as u16;
        self.fb_h = h as u16;
        if let Ok(mut g) = self.fb_size.lock() {
            *g = (self.fb_w, self.fb_h);
        }
        self.local_fb.resize(w * h * 4, 0);
        for row in 0..h {
            let src_off = row * stride;
            let dst_off = row * w * 4;
            if src_off + w * 4 <= scanout.data.len() {
                self.local_fb[dst_off..dst_off + w * 4]
                    .copy_from_slice(&scanout.data[src_off..src_off + w * 4]);
            }
        }
        self.push_frame(self.local_fb.clone(), self.fb_w, self.fb_h);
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
        self.push_frame(self.local_fb.clone(), self.fb_w, self.fb_h);
    }

    async fn scanout_dmabuf(&mut self, scanout: ScanoutDMABUF) {
        let Some(ref mut importer) = self.importer else {
            warn!("Received ScanoutDMABUF but VulkanDmabufImporter is unavailable");
            return;
        };
        let fd0 = scanout.fd[0];
        match importer.set_scanout(
            fd0,
            scanout.width,
            scanout.height,
            scanout.stride[0],
            scanout.offset[0],
            scanout.fourcc,
            scanout.modifier,
            scanout.y0_top,
        ) {
            Ok(()) => {
                self.dmabuf_active = true;
                self.fb_w = scanout.width.min(7680) as u16;
                self.fb_h = scanout.height.min(4320) as u16;
                if let Ok(mut g) = self.fb_size.lock() {
                    *g = (self.fb_w, self.fb_h);
                }
                match importer.readback_bgra(&mut self.local_fb) {
                    Ok((w, h)) => {
                        let buf = std::mem::take(&mut self.local_fb);
                        self.push_frame(buf, w, h);
                    }
                    Err(e) => warn!("DMA-BUF scanout readback error: {e}"),
                }
            }
            Err(e) => {
                warn!("VulkanDmabufImporter set_scanout failed: {e}");
            }
        }
    }

    async fn update_dmabuf(&mut self, _update: UpdateDMABUF) {
        let Some(ref importer) = self.importer else {
            return;
        };
        match importer.readback_bgra(&mut self.local_fb) {
            Ok((w, h)) => {
                let buf = std::mem::take(&mut self.local_fb);
                self.push_frame(buf, w, h);
            }
            Err(e) => {
                warn!("DMA-BUF update readback error: {e}");
            }
        }
    }

    async fn disable(&mut self) {
        self.dmabuf_active = false;
    }

    async fn mouse_set(&mut self, _set: MouseSet) {}

    async fn cursor_define(&mut self, cursor: Cursor) {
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
        self.dmabuf_active = false;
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
    }

    async fn set_enabled(&mut self, _id: u64, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            if let Ok(mut q) = self.buf.lock() {
                q.clear();
            }
        }
    }

    async fn set_volume(&mut self, _id: u64, _volume: Volume) {}

    async fn read(&mut self, _id: u64, size: u64) -> Vec<u8> {
        let want = (size as usize).min(65_536);
        if want == 0 {
            return Vec::new();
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
    fb_size: Arc<Mutex<(u16, u16)>>,
    target_size: Arc<Mutex<(u16, u16)>>,
    cursor_slot: Arc<CursorSlot>,
    input_tx: mpsc::Sender<InputEvent>,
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
        let fb_size = Arc::new(Mutex::new((0u16, 0u16)));
        let target_size = Arc::new(Mutex::new((target_width, target_height)));
        let cursor_slot = Arc::new(CursorSlot::new());
        let (input_tx, input_rx) = mpsc::channel::<InputEvent>();
        let audio_in_buf = Arc::new(Mutex::new(VecDeque::with_capacity(32_768)));

        let addr_for_thread = socket_path.clone();
        let stop_t = stop.clone();
        let conn_t = connected.clone();
        let frames_t = frames_captured.clone();
        let fb_t = fb_size.clone();
        let tgt_t = target_size.clone();
        let cur_t = cursor_slot.clone();
        let audio_in_t = audio_in_buf.clone();

        let handle = thread::Builder::new()
            .name(format!("dbus-bridge-{socket_path}"))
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
        self.fb_size.lock().map(|g| *g).unwrap_or((0, 0))
    }

    pub fn cursor_slot(&self) -> &Arc<CursorSlot> {
        &self.cursor_slot
    }

    pub fn set_target_size(&self, width: u16, height: u16) {
        if let Ok(mut g) = self.target_size.lock() {
            *g = (width, height);
        }
    }

    pub fn send_input(&self, event: &InputEvent) {
        if let InputEvent::Resize { width, height } = event {
            let w = (*width).clamp(640, 3840) & !1;
            let h = (*height).clamp(480, 2160) & !1;
            self.set_target_size(w, h);
        }
        let _ = self.input_tx.send(event.clone());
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
    fb_size: Arc<Mutex<(u16, u16)>>,
    target_size: Arc<Mutex<(u16, u16)>>,
    cursor_slot: Arc<CursorSlot>,
    input_rx: mpsc::Receiver<InputEvent>,
    audio_publish: Option<AudioPublishFn>,
    audio_in_buf: Arc<Mutex<VecDeque<u8>>>,
) {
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

#[allow(clippy::too_many_arguments)]
async fn run_dbus_session(
    dbus_addr: &str,
    gpu_index: u32,
    slot: &ExternalFrameSlot,
    stop: &AtomicBool,
    connected: &AtomicBool,
    frames_captured: &Arc<AtomicU64>,
    fb_size: &Arc<Mutex<(u16, u16)>>,
    target_size: &Arc<Mutex<(u16, u16)>>,
    cursor_slot: &Arc<CursorSlot>,
    input_rx: &mpsc::Receiver<InputEvent>,
    audio_publish: &Option<AudioPublishFn>,
    audio_in_buf: &Arc<Mutex<VecDeque<u8>>>,
) -> Result<(), String> {
    let conn = zbus::connection::Builder::address(dbus_addr)
        .map_err(|e| format!("invalid dbus address: {e}"))?
        .build()
        .await
        .map_err(|e| format!("dbus connect failed: {e}"))?;

    let console = Console::new(&conn, 0)
        .await
        .map_err(|e| format!("Console_0 init failed: {e}"))?;

    let importer = match VulkanDmabufImporter::new(gpu_index) {
        Ok(imp) => Some(imp),
        Err(e) => {
            warn!("VulkanDmabufImporter init failed ({e}); 2D Scanout only");
            None
        }
    };

    let listener = ListenerImpl {
        slot: slot.clone(),
        cursor_slot: cursor_slot.clone(),
        fb_size: fb_size.clone(),
        target_size: target_size.clone(),
        frames_captured: frames_captured.clone(),
        importer,
        local_fb: Vec::new(),
        fb_w: 0,
        fb_h: 0,
        dmabuf_active: false,
    };

    console
        .register_listener(listener)
        .await
        .map_err(|e| format!("register_listener failed: {e}"))?;

    // Optional `-audiodev dbus` out & in (microphone) listeners.
    let mut _audio_holder: Option<Audio> = None;
    match Audio::new(&conn, None::<&str>).await {
        Ok(mut audio) => {
            let mut any_registered = false;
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
                    Err(e) => warn!("QEMU D-Bus audio output listener registration failed: {e}"),
                }
            }
            let in_handler = DbusAudioInHandler {
                buf: audio_in_buf.clone(),
                enabled: false,
            };
            match audio.register_in_listener(in_handler).await {
                Ok(()) => {
                    info!("Registered QEMU D-Bus audio input listener ({dbus_addr})");
                    any_registered = true;
                }
                Err(e) => warn!("QEMU D-Bus audio input listener registration failed: {e}"),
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

    // Forward viewer input events to QEMU D-Bus Mouse / Keyboard / Console,
    // coalescing queued MouseMove events so high-rate mice never back up sequential D-Bus RPCs.
    let mut pending_batch: Vec<InputEvent> = Vec::with_capacity(16);
    while !stop.load(Ordering::Relaxed) {
        match input_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(first) => {
                pending_batch.clear();
                pending_batch.push(first);
                while let Ok(ev) = input_rx.try_recv() {
                    if let (
                        Some(InputEvent::MouseMove {
                            x: px,
                            y: py,
                            absolute: pabs,
                        }),
                        InputEvent::MouseMove { x, y, absolute },
                    ) = (pending_batch.last_mut(), &ev)
                    {
                        if *pabs == *absolute {
                            if *absolute {
                                *px = *x;
                                *py = *y;
                            } else {
                                *px = px.saturating_add(*x);
                                *py = py.saturating_add(*y);
                            }
                            continue;
                        }
                    }
                    pending_batch.push(ev);
                }
                for ev in pending_batch.drain(..) {
                    if let Err(e) = dispatch_dbus_input(&console, &ev, fb_size, target_size).await {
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

async fn dispatch_dbus_input(
    console: &Console,
    ev: &InputEvent,
    fb_size: &Mutex<(u16, u16)>,
    target_size: &Mutex<(u16, u16)>,
) -> Result<(), zbus::Error> {
    match ev {
        InputEvent::MouseMove { x, y, absolute } => {
            if *absolute {
                let (fb_w, fb_h) = fb_size.lock().map(|g| *g).unwrap_or((0, 0));
                let (tgt_w, tgt_h) = target_size.lock().map(|g| *g).unwrap_or((0, 0));
                let (mx, my) = if fb_w > 0 && fb_h > 0 && tgt_w > 0 && tgt_h > 0 && (tgt_w != fb_w || tgt_h != fb_h) {
                    (
                        ((*x).max(0) as u64 * fb_w as u64 / tgt_w as u64).min(fb_w.saturating_sub(1) as u64) as u32,
                        ((*y).max(0) as u64 * fb_h as u64 / tgt_h as u64).min(fb_h.saturating_sub(1) as u64) as u32,
                    )
                } else {
                    ((*x).max(0) as u32, (*y).max(0) as u32)
                };
                console.mouse.set_abs_position(mx, my).await?;
            } else {
                console.mouse.rel_motion(*x, *y).await?;
            }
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
        InputEvent::MouseWheel { dy, .. } => {
            if *dy == 0 {
                return Ok(());
            }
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
