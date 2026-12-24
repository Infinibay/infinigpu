use crate::nvenc_encoder::ExternalFrameSlot;
use infinigpu_proto::{CursorShapePacket, InputEvent, MonitorInfo, MAX_CURSOR_DIM};
use log::{debug, info, warn};
use serde::Serialize;
use std::collections::HashMap;
use std::io::{self, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const RFB_VERSION_38: &[u8; 12] = b"RFB 003.008\n";
const ENCODING_RAW: i32 = 0;
const ENCODING_DESKTOP_SIZE: i32 = -223;
const ENCODING_CURSOR: i32 = -239;
const ENCODING_QEMU_EXTENDED_KEY_EVENT: i32 = -258;
const ENCODING_EXTENDED_DESKTOP_SIZE: i32 = -308;
const MIN_POLL_INTERVAL: Duration = Duration::ZERO; // 0ms floor so dirty frames are captured with zero added delay
const RECONNECT_BACKOFF: Duration = Duration::from_millis(500);
const RFB_READ_BUF_CAPACITY: usize = 256 * 1024;
const MAX_FB_WIDTH: u16 = 7680;
const MAX_FB_HEIGHT: u16 = 4320;
const MAX_CUT_TEXT: usize = 1_048_576; // 1 MiB

/// Small pool of reusable `Arc<Vec<u8>>` frame buffers to avoid per-frame 8-33MB
/// `malloc`/`free` churn when pushing into `ExternalFrameSlot::push_arc`.
///
/// Any pooled entry with `Arc::strong_count == 1` is exclusively owned by the producer
/// (the slot has moved on and the encoder has dropped its reference) and can be mutated
/// in place via `Arc::get_mut`.
pub(crate) struct FrameBufPool {
    bufs: Vec<Arc<Vec<u8>>>,
    max_entries: usize,
}

impl FrameBufPool {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            bufs: Vec::with_capacity(max_entries),
            max_entries: max_entries.max(1),
        }
    }

    /// Acquires an exclusively-owned `Arc<Vec<u8>>` (either recycled from the pool or freshly
    /// allocated if all pooled entries are still referenced by readers) and calls `fill` on it,
    /// returning a clone ready for `ExternalFrameSlot::push_arc`.
    pub(crate) fn fill_and_clone(&mut self, fill: impl FnOnce(&mut Vec<u8>)) -> Arc<Vec<u8>> {
        if let Some(pos) = self.bufs.iter().position(|b| Arc::strong_count(b) == 1) {
            if let Some(vec) = Arc::get_mut(&mut self.bufs[pos]) {
                fill(vec);
                return Arc::clone(&self.bufs[pos]);
            }
        }
        let mut vec = Vec::new();
        fill(&mut vec);
        let arc = Arc::new(vec);
        if self.bufs.len() < self.max_entries {
            self.bufs.push(Arc::clone(&arc));
        }
        arc
    }
}

/// Latest guest cursor shape captured via RFB RichCursor (-239) so viewers
/// can render a 0ms native hardware cursor instead of a lagged framebuffer cursor.
#[derive(Default)]
pub struct CursorSlot {
    inner: Mutex<(u64, Option<Arc<CursorShapePacket>>)>,
}

impl CursorSlot {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn publish(&self, pkt: CursorShapePacket) {
        if let Ok(mut g) = self.inner.lock() {
            g.0 = g.0.wrapping_add(1);
            g.1 = Some(Arc::new(pkt));
        }
    }

    pub fn snapshot_if_newer(&self, last_gen: u64) -> Option<(u64, Arc<CursorShapePacket>)> {
        let g = self.inner.lock().ok()?;
        if g.0 != last_gen {
            g.1.as_ref().map(|p| (g.0, Arc::clone(p)))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Default)]
struct PointerState {
    x: u16,
    y: u16,
    button_mask: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct BridgeStatus {
    pub vm_id: String,
    pub rfb_addr: String,
    pub connected: bool,
    pub fb_width: u16,
    pub fb_height: u16,
    pub frames_captured: u64,
}

/// Pure-Rust zero-copy RFB 3.8 client bridging a QEMU VNC/RFB framebuffer and HID input
/// directly into an InfiniGPU `ExternalFrameSlot` (32-bit BGRA little-endian).
pub struct RfbBridge {
    rfb_addr: String,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    ext_key_supported: Arc<AtomicBool>,
    ext_desktop_supported: Arc<AtomicBool>,
    primary_screen_id: Arc<Mutex<u32>>,
    frames_captured: Arc<AtomicU64>,
    fb_size: Arc<Mutex<(u16, u16)>>,
    target_size: Arc<Mutex<(u16, u16)>>,
    cursor_slot: Arc<CursorSlot>,
    pointer: Arc<Mutex<PointerState>>,
    writer: Arc<Mutex<Option<TcpStream>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl RfbBridge {
    /// Spawns a background RFB 3.8 capture & auto-reconnect loop targeting `rfb_addr`.
    pub fn spawn(
        rfb_addr: String,
        slot: ExternalFrameSlot,
        target_width: u16,
        target_height: u16,
    ) -> Arc<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let connected = Arc::new(AtomicBool::new(false));
        let ext_key_supported = Arc::new(AtomicBool::new(false));
        let ext_desktop_supported = Arc::new(AtomicBool::new(false));
        let primary_screen_id = Arc::new(Mutex::new(0u32));
        let frames_captured = Arc::new(AtomicU64::new(0));
        let fb_size = Arc::new(Mutex::new((0u16, 0u16)));
        let target_size = Arc::new(Mutex::new((target_width, target_height)));
        let cursor_slot = Arc::new(CursorSlot::new());
        let pointer = Arc::new(Mutex::new(PointerState::default()));
        let writer: Arc<Mutex<Option<TcpStream>>> = Arc::new(Mutex::new(None));

        let t_addr = rfb_addr.clone();
        let t_stop = stop.clone();
        let t_connected = connected.clone();
        let t_ext_key = ext_key_supported.clone();
        let t_ext_desktop = ext_desktop_supported.clone();
        let t_screen_id = primary_screen_id.clone();
        let t_frames = frames_captured.clone();
        let t_fb_size = fb_size.clone();
        let t_target_size = target_size.clone();
        let t_cursor_slot = cursor_slot.clone();
        let t_writer = writer.clone();

        let handle = thread::spawn(move || {
            run_rfb_loop(
                &t_addr,
                slot,
                t_stop,
                t_connected,
                t_ext_key,
                t_ext_desktop,
                t_screen_id,
                t_frames,
                t_fb_size,
                t_target_size,
                t_cursor_slot,
                t_writer,
            );
        });

        Arc::new(Self {
            rfb_addr,
            stop,
            connected,
            ext_key_supported,
            ext_desktop_supported,
            primary_screen_id,
            frames_captured,
            fb_size,
            target_size,
            cursor_slot,
            pointer,
            writer,
            worker: Mutex::new(Some(handle)),
        })
    }

    pub fn cursor_slot(&self) -> Arc<CursorSlot> {
        Arc::clone(&self.cursor_slot)
    }

    pub fn rfb_addr(&self) -> &str {
        &self.rfb_addr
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

    pub fn set_target_size(&self, width: u16, height: u16) {
        if let Ok(mut g) = self.target_size.lock() {
            *g = (width, height);
        }
    }

    /// Injects a live HID `InputEvent` into the attached QEMU VM over RFB.
    pub fn send_input(&self, event: &InputEvent) {
        self.send_input_with_source_size(event, None);
    }

    pub fn send_input_with_source_size(&self, event: &InputEvent, src_size: Option<(u16, u16)>) {
        match event {
            InputEvent::MouseMove { x, y, absolute } => {
                let (fb_w, fb_h) = self.fb_size();
                if fb_w == 0 || fb_h == 0 {
                    return;
                }
                let (tgt_w, tgt_h) = src_size
                    .filter(|&(w, h)| w > 0 && h > 0)
                    .unwrap_or_else(|| self.target_size.lock().map(|g| *g).unwrap_or((0, 0)));
                let mut ptr = match self.pointer.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                if *absolute {
                    let (mx, my) = if tgt_w > 0 && tgt_h > 0 && (tgt_w != fb_w || tgt_h != fb_h) {
                        let sx = ((*x).max(0) as u64 * fb_w as u64) / tgt_w as u64;
                        let sy = ((*y).max(0) as u64 * fb_h as u64) / tgt_h as u64;
                        (
                            sx.min(fb_w.saturating_sub(1) as u64) as u16,
                            sy.min(fb_h.saturating_sub(1) as u64) as u16,
                        )
                    } else {
                        (
                            (*x).clamp(0, fb_w.saturating_sub(1) as i32) as u16,
                            (*y).clamp(0, fb_h.saturating_sub(1) as i32) as u16,
                        )
                    };
                    ptr.x = mx;
                    ptr.y = my;
                } else {
                    ptr.x = (ptr.x as i32 + *x).clamp(0, fb_w.saturating_sub(1) as i32) as u16;
                    ptr.y = (ptr.y as i32 + *y).clamp(0, fb_h.saturating_sub(1) as i32) as u16;
                }
                let msg = encode_pointer_event(ptr.button_mask, ptr.x, ptr.y);
                drop(ptr);
                self.write_raw(&msg);
            }
            InputEvent::MouseButton { button, pressed } => {
                // RFB bits 3/4/5/6 are mouse wheel Up/Down/Left/Right, NEVER side/extra buttons!
                // Only map Left (0/1), Middle (2), Right (3) onto RFB pointer mask bits 0..=2.
                let bit: u8 = match *button {
                    0 | 1 => 1 << 0, // Left
                    2 => 1 << 1,     // Middle
                    3 => 1 << 2,     // Right
                    _ => return,
                };
                let mut ptr = match self.pointer.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                if *pressed {
                    ptr.button_mask |= bit;
                } else {
                    ptr.button_mask &= !bit;
                }
                let msg = encode_pointer_event(ptr.button_mask, ptr.x, ptr.y);
                drop(ptr);
                self.write_raw(&msg);
            }
            InputEvent::MouseWheel { dx, dy } => {
                if *dx == 0 && *dy == 0 {
                    return;
                }
                let (mask, x, y) = match self.pointer.lock() {
                    Ok(g) => (g.button_mask, g.x, g.y),
                    Err(_) => return,
                };
                // RFB button 4 (bit 3) = up, 5 (bit 4) = down, 6 (bit 5) = left, 7 (bit 6) = right.
                // Emit exact notch count (120 units = 1 notch, capped at 8 per packet) in one write.
                let mut buf = Vec::with_capacity(96);
                if *dy != 0 {
                    let wheel_bit: u8 = if *dy > 0 { 1 << 3 } else { 1 << 4 };
                    let steps = ((*dy as i32).unsigned_abs() / 120).clamp(1, 8);
                    let press = encode_pointer_event(mask | wheel_bit, x, y);
                    let release = encode_pointer_event(mask & !wheel_bit, x, y);
                    for _ in 0..steps {
                        buf.extend_from_slice(&press);
                        buf.extend_from_slice(&release);
                    }
                }
                if *dx != 0 {
                    let wheel_bit: u8 = if *dx < 0 { 1 << 5 } else { 1 << 6 };
                    let steps = ((*dx as i32).unsigned_abs() / 120).clamp(1, 8);
                    let press = encode_pointer_event(mask | wheel_bit, x, y);
                    let release = encode_pointer_event(mask & !wheel_bit, x, y);
                    for _ in 0..steps {
                        buf.extend_from_slice(&press);
                        buf.extend_from_slice(&release);
                    }
                }
                if !buf.is_empty() {
                    self.write_raw(&buf);
                }
            }
            InputEvent::Key { scancode, pressed } => {
                if self.ext_key_supported.load(Ordering::Relaxed)
                    && *scancode > 0
                    && *scancode <= 0xFF
                {
                    // Pass keysym=0 so QEMU forwards the raw XT scancode without
                    // synthesizing CapsLock toggles to reconcile unshifted keysyms.
                    let msg = encode_qemu_ext_key_event(*pressed, 0, *scancode);
                    self.write_raw(&msg);
                } else if let Some(keysym) = scancode_to_keysym(*scancode) {
                    let msg = encode_key_event(*pressed, keysym);
                    self.write_raw(&msg);
                }
            }
            InputEvent::Clipboard { text } => {
                // RFB ClientCutText (msg 6): [6, 0, 0, 0, len(u32 BE), latin1 bytes]
                let bytes = text.as_bytes();
                let mut buf = Vec::with_capacity(8 + bytes.len());
                buf.extend_from_slice(&[6, 0, 0, 0]);
                buf.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
                buf.extend_from_slice(bytes);
                self.write_raw(&buf);
            }
            InputEvent::Resize { width, height } => {
                let w = (*width).clamp(640, 3840) & !1;
                let h = (*height).clamp(480, 2160) & !1;
                self.set_target_size(w, h);
                if self.ext_desktop_supported.load(Ordering::Relaxed) {
                    let screen_id = self.primary_screen_id.lock().map(|g| *g).unwrap_or(0);
                    let msg = encode_set_desktop_size(w, h, screen_id);
                    self.write_raw(&msg);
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
                let (fb_w, fb_h) = self.fb_size();
                if fb_w == 0 || fb_h == 0 {
                    return;
                }
                let (tgt_w, tgt_h) = src_size
                    .filter(|&(w, h)| w > 0 && h > 0)
                    .unwrap_or_else(|| self.target_size.lock().map(|g| *g).unwrap_or((0, 0)));
                let mut ptr = match self.pointer.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                if *in_range || *pressure > 0.0 {
                    let (mx, my) = if tgt_w > 0 && tgt_h > 0 && (tgt_w != fb_w || tgt_h != fb_h) {
                        let sx = ((*x).max(0) as u64 * fb_w as u64) / tgt_w as u64;
                        let sy = ((*y).max(0) as u64 * fb_h as u64) / tgt_h as u64;
                        (
                            sx.min(fb_w.saturating_sub(1) as u64) as u16,
                            sy.min(fb_h.saturating_sub(1) as u64) as u16,
                        )
                    } else {
                        (
                            (*x).clamp(0, fb_w.saturating_sub(1) as i32) as u16,
                            (*y).clamp(0, fb_h.saturating_sub(1) as i32) as u16,
                        )
                    };
                    ptr.x = mx;
                    ptr.y = my;
                }
                // Map stylus tip/barrel buttons to RFB Left/Middle/Right bits (0, 1, 2).
                ptr.button_mask &= !0b111;
                if *in_range {
                    if *pressure > 0.0 || (*buttons & 1) != 0 {
                        ptr.button_mask |= 1 << 0;
                    }
                    if (*buttons & 4) != 0 {
                        ptr.button_mask |= 1 << 1;
                    }
                    if (*buttons & 2) != 0 {
                        ptr.button_mask |= 1 << 2;
                    }
                }
                let msg = encode_pointer_event(ptr.button_mask, ptr.x, ptr.y);
                drop(ptr);
                self.write_raw(&msg);
            }
            InputEvent::SelectDisplay { .. } => {
                // RFB exposes a single composite framebuffer; ignore monitor selection safely.
            }
        }
    }

    fn write_raw(&self, data: &[u8]) {
        if let Ok(mut guard) = self.writer.lock() {
            if let Some(ref mut stream) = *guard {
                if let Err(e) = stream.write_all(data).and_then(|_| stream.flush()) {
                    debug!("RFB write failed ({}): {}", self.rfb_addr, e);
                }
            }
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.writer.lock() {
            if let Some(stream) = guard.take() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
        if let Ok(mut h) = self.worker.lock() {
            if let Some(handle) = h.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for RfbBridge {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Unified display/input bridge supporting zero-timer QEMU D-Bus (`-display dbus,gl=on`),
/// Hyperion VMM `HFB0` shared-memory + HyperionCtl (`hyperion:`), and legacy RFB/VNC (`-vnc`).
#[derive(Clone)]
pub enum DisplayBridge {
    Rfb(Arc<RfbBridge>),
    Dbus(Arc<crate::dbus_bridge::DbusBridge>),
    Hyperion(Arc<crate::hyperion_bridge::HyperionBridge>),
}

impl DisplayBridge {
    pub fn rfb_addr(&self) -> &str {
        match self {
            Self::Rfb(b) => b.rfb_addr(),
            Self::Dbus(b) => b.addr(),
            Self::Hyperion(b) => b.addr(),
        }
    }

    pub fn is_connected(&self) -> bool {
        match self {
            Self::Rfb(b) => b.is_connected(),
            Self::Dbus(b) => b.is_connected(),
            Self::Hyperion(b) => b.is_connected(),
        }
    }

    pub fn frames_captured(&self) -> u64 {
        match self {
            Self::Rfb(b) => b.frames_captured(),
            Self::Dbus(b) => b.frames_captured(),
            Self::Hyperion(b) => b.frames_captured(),
        }
    }

    pub fn fb_size(&self) -> (u16, u16) {
        match self {
            Self::Rfb(b) => b.fb_size(),
            Self::Dbus(b) => b.fb_size(),
            Self::Hyperion(b) => b.fb_size(),
        }
    }

    pub fn cursor_slot(&self) -> Arc<CursorSlot> {
        match self {
            Self::Rfb(b) => b.cursor_slot(),
            Self::Dbus(b) => Arc::clone(b.cursor_slot()),
            Self::Hyperion(b) => Arc::clone(b.cursor_slot()),
        }
    }

    pub fn monitor_layout(&self) -> Vec<MonitorInfo> {
        match self {
            Self::Dbus(b) => b.monitor_layout(),
            Self::Hyperion(b) => b.monitor_layout(),
            Self::Rfb(b) => {
                let (w, h) = b.fb_size();
                if w > 0 && h > 0 {
                    vec![MonitorInfo {
                        id: 0,
                        name: "Display 0".into(),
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
        }
    }

    pub fn set_target_size(&self, width: u16, height: u16) {
        match self {
            Self::Rfb(b) => b.set_target_size(width, height),
            Self::Dbus(b) => b.set_target_size(width, height),
            Self::Hyperion(b) => b.set_target_size(width, height),
        }
    }

    pub fn send_input(&self, event: &InputEvent) {
        self.send_input_with_source_size(event, None);
    }

    pub fn send_input_with_source_size(&self, event: &InputEvent, src_size: Option<(u16, u16)>) {
        match self {
            Self::Rfb(b) => b.send_input_with_source_size(event, src_size),
            Self::Dbus(b) => b.send_input_with_source_size(event, src_size),
            Self::Hyperion(b) => b.send_input_with_source_size(event, src_size),
        }
    }

    pub fn send_audio_in(&self, pkt: &infinigpu_proto::AudioPacket) -> bool {
        match self {
            Self::Rfb(b) => crate::spice_audio::lookup_by_rfb_addr(b.rfb_addr())
                .map(|spice_audio| spice_audio.push_audio_in(pkt))
                .unwrap_or(false),
            Self::Dbus(b) => {
                b.push_audio_in(pkt);
                true
            }
            Self::Hyperion(b) => b.push_audio_in(pkt),
        }
    }

    pub fn stop(&self) {
        match self {
            Self::Rfb(b) => b.stop(),
            Self::Dbus(b) => b.stop(),
            Self::Hyperion(b) => b.stop(),
        }
    }
}

/// Thread-safe registry mapping `vm_id -> DisplayBridge`.
#[derive(Default)]
pub struct VmBridgeRegistry {
    bridges: Mutex<HashMap<String, DisplayBridge>>,
}

impl VmBridgeRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach(
        &self,
        vm_id: String,
        rfb_addr: String,
        gpu_index: u32,
        slot: ExternalFrameSlot,
        target_width: u16,
        target_height: u16,
        audio_publish: Option<crate::dbus_bridge::AudioPublishFn>,
    ) -> DisplayBridge {
        let old = self
            .bridges
            .lock()
            .ok()
            .and_then(|mut map| map.remove(&vm_id));
        if let Some(prev) = old {
            prev.stop();
        }
        let bridge = if let Some(sock_path) = rfb_addr.strip_prefix("dbus:") {
            let b = crate::dbus_bridge::DbusBridge::spawn(
                sock_path.to_string(),
                gpu_index,
                slot,
                target_width,
                target_height,
                audio_publish,
            );
            info!(
                "Attached QEMU D-Bus display bridge for vm={} -> {} (gpu={})",
                vm_id, rfb_addr, gpu_index
            );
            DisplayBridge::Dbus(b)
        } else if let Some(ctl_path) = rfb_addr.strip_prefix("hyperion:") {
            let b = crate::hyperion_bridge::HyperionBridge::spawn(
                ctl_path.to_string(),
                slot,
                target_width,
                target_height,
                audio_publish,
            );
            info!(
                "Attached Hyperion display+audio bridge for vm={} -> {}",
                vm_id, rfb_addr
            );
            DisplayBridge::Hyperion(b)
        } else {
            let b = RfbBridge::spawn(rfb_addr.clone(), slot, target_width, target_height);
            info!("Attached RFB bridge for vm={} -> {}", vm_id, rfb_addr);
            DisplayBridge::Rfb(b)
        };
        if let Ok(mut map) = self.bridges.lock() {
            map.insert(vm_id, bridge.clone());
        }
        bridge
    }

    pub fn detach(&self, vm_id: &str) -> bool {
        let removed = self
            .bridges
            .lock()
            .ok()
            .and_then(|mut map| map.remove(vm_id));
        if let Some(bridge) = removed {
            bridge.stop();
            info!("Detached display bridge for vm={}", vm_id);
            true
        } else {
            false
        }
    }

    pub fn get(&self, vm_id: &str) -> Option<DisplayBridge> {
        self.bridges.lock().ok().and_then(|map| map.get(vm_id).cloned())
    }

    pub fn list(&self) -> Vec<BridgeStatus> {
        let guard = match self.bridges.lock() {
            Ok(g) => g,
            Err(_) => return Vec::new(),
        };
        guard
            .iter()
            .map(|(vm_id, b)| {
                let (fb_width, fb_height) = b.fb_size();
                BridgeStatus {
                    vm_id: vm_id.clone(),
                    rfb_addr: b.rfb_addr().to_string(),
                    connected: b.is_connected(),
                    fb_width,
                    fb_height,
                    frames_captured: b.frames_captured(),
                }
            })
            .collect()
    }
}

/// Probes whether a TCP RFB endpoint is reachable within `timeout`.
pub fn probe_rfb_reachable(addr: &str, timeout: Duration) -> bool {
    let sock_addr = match addr.to_socket_addrs().ok().and_then(|mut it| it.next()) {
        Some(a) => a,
        None => return false,
    };
    TcpStream::connect_timeout(&sock_addr, timeout).is_ok()
}

#[allow(clippy::too_many_arguments)]
fn run_rfb_loop(
    rfb_addr: &str,
    slot: ExternalFrameSlot,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    ext_key_supported: Arc<AtomicBool>,
    ext_desktop_supported: Arc<AtomicBool>,
    primary_screen_id: Arc<Mutex<u32>>,
    frames_captured: Arc<AtomicU64>,
    fb_size: Arc<Mutex<(u16, u16)>>,
    target_size: Arc<Mutex<(u16, u16)>>,
    cursor_slot: Arc<CursorSlot>,
    writer: Arc<Mutex<Option<TcpStream>>>,
) {
    let mut consecutive_failures: u32 = 0;
    let mut backoff = RECONNECT_BACKOFF;
    while !stop.load(Ordering::Relaxed) {
        ext_key_supported.store(false, Ordering::Relaxed);
        ext_desktop_supported.store(false, Ordering::Relaxed);
        let was_connected_before = connected.load(Ordering::Relaxed);
        match run_rfb_session(
            rfb_addr,
            &slot,
            &stop,
            &connected,
            &ext_key_supported,
            &ext_desktop_supported,
            &primary_screen_id,
            &frames_captured,
            &fb_size,
            &target_size,
            &cursor_slot,
            &writer,
        ) {
            Ok(()) => break,
            Err(e) => {
                let was_connected = connected.swap(false, Ordering::Relaxed) || was_connected_before;
                ext_key_supported.store(false, Ordering::Relaxed);
                ext_desktop_supported.store(false, Ordering::Relaxed);
                if let Ok(mut g) = writer.lock() {
                    *g = None;
                }
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                if was_connected {
                    consecutive_failures = 1;
                    backoff = RECONNECT_BACKOFF;
                } else {
                    consecutive_failures = consecutive_failures.saturating_add(1);
                    backoff = (backoff * 2).min(Duration::from_secs(5));
                }
                if consecutive_failures <= 3 {
                    warn!(
                        "RFB bridge ({}) disconnected: {} — reconnecting in {}ms",
                        rfb_addr,
                        e,
                        backoff.as_millis()
                    );
                } else {
                    debug!(
                        "RFB bridge ({}) still unreachable (attempt {}): {} — retrying in {}ms",
                        rfb_addr,
                        consecutive_failures,
                        e,
                        backoff.as_millis()
                    );
                }
                sleep_interruptible(backoff, &stop);
            }
        }
    }
    connected.store(false, Ordering::Relaxed);
    ext_key_supported.store(false, Ordering::Relaxed);
    ext_desktop_supported.store(false, Ordering::Relaxed);
    if let Ok(mut g) = writer.lock() {
        *g = None;
    }
}

fn sleep_interruptible(total: Duration, stop: &AtomicBool) {
    let start = Instant::now();
    while start.elapsed() < total && !stop.load(Ordering::Relaxed) {
        let rem = total.saturating_sub(start.elapsed());
        thread::sleep(rem.min(Duration::from_millis(50)));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rfb_session(
    rfb_addr: &str,
    slot: &ExternalFrameSlot,
    stop: &AtomicBool,
    connected: &AtomicBool,
    ext_key_supported: &AtomicBool,
    ext_desktop_supported: &AtomicBool,
    primary_screen_id: &Mutex<u32>,
    frames_captured: &AtomicU64,
    fb_size: &Mutex<(u16, u16)>,
    target_size: &Mutex<(u16, u16)>,
    cursor_slot: &CursorSlot,
    writer: &Mutex<Option<TcpStream>>,
) -> io::Result<()> {
    let sock_addr = rfb_addr
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid RFB address"))?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, Duration::from_secs(2))?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_millis(250)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;

    // 1. RFB 3.8 ProtocolVersion handshake.
    let mut ver_buf = [0u8; 12];
    read_exact_interruptible(&mut stream, &mut ver_buf, stop)?;
    if !ver_buf.starts_with(b"RFB ") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected RFB version banner: {:?}", ver_buf),
        ));
    }
    stream.write_all(RFB_VERSION_38)?;
    stream.flush()?;

    // 2. Security negotiation (RFB 3.8 -> SecurityType 1 = None).
    let mut num_sec = [0u8; 1];
    read_exact_interruptible(&mut stream, &mut num_sec, stop)?;
    if num_sec[0] == 0 {
        let reason = read_rfb_string(&mut stream, stop)?;
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("RFB server rejected connection: {reason}"),
        ));
    }
    let mut sec_types = vec![0u8; num_sec[0] as usize];
    read_exact_interruptible(&mut stream, &mut sec_types, stop)?;
    if !sec_types.contains(&1u8) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("RFB server does not offer SecurityType None (1): {sec_types:?}"),
        ));
    }
    stream.write_all(&[1u8])?;
    stream.flush()?;

    let mut sec_result = [0u8; 4];
    read_exact_interruptible(&mut stream, &mut sec_result, stop)?;
    let sec_code = u32::from_be_bytes(sec_result);
    if sec_code != 0 {
        let reason = read_rfb_string(&mut stream, stop).unwrap_or_default();
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("RFB security handshake failed (code={sec_code}): {reason}"),
        ));
    }

    // 3. ClientInit (shared = 1) -> ServerInit.
    stream.write_all(&[1u8])?;
    stream.flush()?;

    let mut init_hdr = [0u8; 24];
    read_exact_interruptible(&mut stream, &mut init_hdr, stop)?;
    let mut fb_w = u16::from_be_bytes([init_hdr[0], init_hdr[1]]);
    let mut fb_h = u16::from_be_bytes([init_hdr[2], init_hdr[3]]);
    validate_fb_dimensions(fb_w as usize, fb_h as usize)?;
    let name_len = u32::from_be_bytes([init_hdr[20], init_hdr[21], init_hdr[22], init_hdr[23]])
        .min(65536) as usize;
    let mut name_bytes = vec![0u8; name_len];
    if name_len > 0 {
        read_exact_interruptible(&mut stream, &mut name_bytes, stop)?;
    }
    let desktop_name = String::from_utf8_lossy(&name_bytes);
    info!(
        "RFB connected to {} ('{}', {}x{})",
        rfb_addr, desktop_name, fb_w, fb_h
    );

    if let Ok(mut g) = fb_size.lock() {
        *g = (fb_w, fb_h);
    }

    // 4. SetPixelFormat: 32-bit BGRA little-endian (zero conversion for NVENC -pix_fmt bgra).
    let set_pixfmt = encode_set_pixel_format_bgra();
    stream.write_all(&set_pixfmt)?;

    // 5. SetEncodings: [Raw (0), DesktopSize (-223), Cursor (-239), QEMU Extended Key Event (-258), ExtendedDesktopSize (-308)].
    // Negotiating Cursor (-239) makes QEMU stop baking the guest cursor into the H.264 framebuffer
    // and instead push cursor shape updates for 0ms native hardware cursor rendering on the client.
    let set_enc = encode_set_encodings(&[
        ENCODING_RAW,
        ENCODING_DESKTOP_SIZE,
        ENCODING_CURSOR,
        ENCODING_QEMU_EXTENDED_KEY_EVENT,
        ENCODING_EXTENDED_DESKTOP_SIZE,
    ]);
    stream.write_all(&set_enc)?;
    stream.flush()?;

    // Share writer half for serialized FramebufferUpdateRequest + HID input events.
    let writer_clone = stream.try_clone()?;
    if let Ok(mut g) = writer.lock() {
        *g = Some(writer_clone);
    }
    connected.store(true, Ordering::Relaxed);

    // Buffer TCP reads so hundreds of dirty rects per frame don't issue thousands of read(2) syscalls.
    let mut reader = BufReader::with_capacity(RFB_READ_BUF_CAPACITY, stream);

    // Keep a dedicated mutable framebuffer for applying dirty rects in-place without Arc::make_mut copies.
    let mut local_fb = vec![0u8; (fb_w as usize) * (fb_h as usize) * 4];
    let mut rect_buf: Vec<u8> = Vec::new();
    let mut fb_pool = FrameBufPool::new(4);
    let mut need_full = true;
    let mut request_in_flight = false;
    let mut last_req_at = Instant::now() - MIN_POLL_INTERVAL;
    let mut last_pushed_target = (0u16, 0u16);

    while !stop.load(Ordering::Relaxed) {
        // Send FramebufferUpdateRequest immediately when pacing floor has elapsed.
        if !request_in_flight {
            let elapsed = last_req_at.elapsed();
            if elapsed < MIN_POLL_INTERVAL {
                sleep_interruptible(MIN_POLL_INTERVAL - elapsed, stop);
                if stop.load(Ordering::Relaxed) {
                    break;
                }
            }
            let req = encode_fb_update_request(!need_full, 0, 0, fb_w, fb_h);
            write_via_shared(writer, &req)?;
            need_full = false;
            request_in_flight = true;
            last_req_at = Instant::now();
        }

        // Wait for the next Server-to-Client message (read timeout is normal when screen is idle).
        let mut msg_type = [0u8; 1];
        match reader.read_exact(&mut msg_type) {
            Ok(()) => {}
            Err(ref e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                // If viewer resized while VM screen is static, re-push cached fb at new target size.
                let cur_tgt = target_size.lock().map(|g| *g).unwrap_or((0, 0));
                if cur_tgt != last_pushed_target && !local_fb.is_empty() && fb_w > 0 && fb_h > 0 {
                    push_fb_to_slot(&local_fb, fb_w, fb_h, cur_tgt, slot, &mut fb_pool);
                    last_pushed_target = cur_tgt;
                }
                continue;
            }
            Err(e) => return Err(e),
        }

        match msg_type[0] {
            0 => {
                // FramebufferUpdate
                request_in_flight = false;
                let mut hdr = [0u8; 3]; // 1 byte padding + u16 num_rects
                read_exact_interruptible(&mut reader, &mut hdr, stop)?;
                let num_rects = u16::from_be_bytes([hdr[1], hdr[2]]);

                let mut resized = false;
                let mut got_raw = false;
                for _ in 0..num_rects {
                    let mut rhdr = [0u8; 12];
                    read_exact_interruptible(&mut reader, &mut rhdr, stop)?;
                    let rx = u16::from_be_bytes([rhdr[0], rhdr[1]]) as usize;
                    let ry = u16::from_be_bytes([rhdr[2], rhdr[3]]) as usize;
                    let rw = u16::from_be_bytes([rhdr[4], rhdr[5]]) as usize;
                    let rh = u16::from_be_bytes([rhdr[6], rhdr[7]]) as usize;
                    let enc = i32::from_be_bytes([rhdr[8], rhdr[9], rhdr[10], rhdr[11]]);

                    match enc {
                        ENCODING_RAW => {
                            validate_fb_dimensions(rw, rh)?;
                            got_raw = true;
                            let row_bytes = rw.checked_mul(4).ok_or_else(|| {
                                io::Error::new(io::ErrorKind::InvalidData, "RFB row_bytes overflow")
                            })?;
                            let total_bytes = row_bytes.checked_mul(rh).ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "RFB total_bytes overflow",
                                )
                            })?;
                            if rx == 0
                                && ry == 0
                                && rw == fb_w as usize
                                && rh == fb_h as usize
                                && total_bytes == local_fb.len()
                            {
                                read_exact_interruptible(&mut reader, &mut local_fb, stop)?;
                            } else {
                                rect_buf.resize(total_bytes, 0);
                                if total_bytes > 0 {
                                    read_exact_interruptible(&mut reader, &mut rect_buf, stop)?;
                                }
                                let fbw = fb_w as usize;
                                let fbh = fb_h as usize;
                                for row in 0..rh {
                                    let dst_y = ry + row;
                                    if dst_y >= fbh || rx >= fbw {
                                        break;
                                    }
                                    let copy_px = rw.min(fbw - rx);
                                    let src_off = row * row_bytes;
                                    let dst_off = (dst_y * fbw + rx) * 4;
                                    local_fb[dst_off..dst_off + copy_px * 4]
                                        .copy_from_slice(&rect_buf[src_off..src_off + copy_px * 4]);
                                }
                            }
                        }
                        ENCODING_DESKTOP_SIZE => {
                            validate_fb_dimensions(rw, rh)?;
                            fb_w = rw as u16;
                            fb_h = rh as u16;
                            local_fb.clear();
                            local_fb.resize((fb_w as usize) * (fb_h as usize) * 4, 0);
                            if let Ok(mut g) = fb_size.lock() {
                                *g = (fb_w, fb_h);
                            }
                            need_full = true;
                            resized = true;
                            info!("RFB ({}) desktop resized to {}x{}", rfb_addr, fb_w, fb_h);
                        }
                        ENCODING_CURSOR => {
                            // RFB RichCursor (-239): (rx, ry) = hotspot, (rw, rh) = cursor size.
                            // Enforce MAX_CURSOR_DIM BEFORE allocating to prevent OOM from oversized headers.
                            if rw > MAX_CURSOR_DIM as usize || rh > MAX_CURSOR_DIM as usize {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!(
                                        "RFB cursor dimensions {rw}x{rh} exceed max {MAX_CURSOR_DIM}x{MAX_CURSOR_DIM}"
                                    ),
                                ));
                            }
                            let pixel_bytes = rw
                                .checked_mul(rh)
                                .and_then(|n| n.checked_mul(4))
                                .ok_or_else(|| {
                                    io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "RFB cursor pixel size overflow",
                                    )
                                })?;
                            let mask_stride = rw.div_ceil(8);
                            let mask_bytes = mask_stride.checked_mul(rh).ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "RFB cursor mask size overflow",
                                )
                            })?;
                            let mut raw_px = vec![0u8; pixel_bytes];
                            let mut raw_mask = vec![0u8; mask_bytes];
                            if pixel_bytes > 0 {
                                read_exact_interruptible(&mut reader, &mut raw_px, stop)?;
                            }
                            if mask_bytes > 0 {
                                read_exact_interruptible(&mut reader, &mut raw_mask, stop)?;
                            }
                            if rw == 0 || rh == 0 {
                                cursor_slot.publish(CursorShapePacket {
                                    width: 0,
                                    height: 0,
                                    hotspot_x: 0,
                                    hotspot_y: 0,
                                    visible: false,
                                    rgba: Vec::new(),
                                });
                            } else {
                                let mut rgba = vec![0u8; pixel_bytes];
                                let mut any_visible = false;
                                for y in 0..rh {
                                    for x in 0..rw {
                                        let bit_byte = raw_mask[y * mask_stride + (x / 8)];
                                        let opaque = (bit_byte & (0x80u8 >> (x % 8))) != 0;
                                        let off = (y * rw + x) * 4;
                                        if opaque {
                                            any_visible = true;
                                            // PixelFormat is BGRA little-endian -> RGBA8888
                                            rgba[off] = raw_px[off + 2];
                                            rgba[off + 1] = raw_px[off + 1];
                                            rgba[off + 2] = raw_px[off];
                                            rgba[off + 3] = 255;
                                        }
                                    }
                                }
                                if any_visible {
                                    cursor_slot.publish(CursorShapePacket {
                                        width: rw as u16,
                                        height: rh as u16,
                                        hotspot_x: (rx as u16).min(rw as u16 - 1),
                                        hotspot_y: (ry as u16).min(rh as u16 - 1),
                                        visible: true,
                                        rgba,
                                    });
                                } else {
                                    cursor_slot.publish(CursorShapePacket {
                                        width: 0,
                                        height: 0,
                                        hotspot_x: 0,
                                        hotspot_y: 0,
                                        visible: false,
                                        rgba: Vec::new(),
                                    });
                                }
                            }
                        }
                        ENCODING_EXTENDED_DESKTOP_SIZE => {
                            let mut ext_hdr = [0u8; 4];
                            read_exact_interruptible(&mut reader, &mut ext_hdr, stop)?;
                            let num_screens = ext_hdr[0] as usize;
                            let mut screens_buf = vec![0u8; num_screens * 16];
                            if !screens_buf.is_empty() {
                                read_exact_interruptible(&mut reader, &mut screens_buf, stop)?;
                            }
                            if !ext_desktop_supported.swap(true, Ordering::Relaxed) {
                                info!(
                                    "RFB ({}) negotiated ExtendedDesktopSize (-308) ({}x{}, screens={})",
                                    rfb_addr, rw, rh, num_screens
                                );
                            }
                            if num_screens > 0 {
                                let screen_id = u32::from_be_bytes([
                                    screens_buf[0],
                                    screens_buf[1],
                                    screens_buf[2],
                                    screens_buf[3],
                                ]);
                                if let Ok(mut g) = primary_screen_id.lock() {
                                    *g = screen_id;
                                }
                            }
                            if rw > 0 && rh > 0 {
                                validate_fb_dimensions(rw, rh)?;
                                if rw as u16 != fb_w || rh as u16 != fb_h {
                                    fb_w = rw as u16;
                                    fb_h = rh as u16;
                                    local_fb.clear();
                                    local_fb.resize((fb_w as usize) * (fb_h as usize) * 4, 0);
                                    if let Ok(mut g) = fb_size.lock() {
                                        *g = (fb_w, fb_h);
                                    }
                                    need_full = true;
                                    resized = true;
                                    info!(
                                        "RFB ({}) ExtendedDesktopSize resized desktop to {}x{}",
                                        rfb_addr, fb_w, fb_h
                                    );
                                }
                            }
                        }
                        ENCODING_QEMU_EXTENDED_KEY_EVENT => {
                            if !ext_key_supported.swap(true, Ordering::Relaxed) {
                                info!(
                                    "RFB ({}) negotiated QEMU Extended Key Event (-258)",
                                    rfb_addr
                                );
                            }
                            // Pseudo-encoding ack carries no pixel data; request a full frame next.
                            need_full = true;
                        }
                        other => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("unsupported RFB encoding: {other}"),
                            ));
                        }
                    }
                }

                if got_raw && !resized && fb_w > 0 && fb_h > 0 {
                    let cur_tgt = target_size.lock().map(|g| *g).unwrap_or((0, 0));
                    push_fb_to_slot(&local_fb, fb_w, fb_h, cur_tgt, slot, &mut fb_pool);
                    last_pushed_target = cur_tgt;
                    frames_captured.fetch_add(1, Ordering::Relaxed);
                }
            }
            1 => {
                // SetColourMapEntries: 1 pad + u16 first_colour + u16 num_colours + num_colours * 6 bytes
                let mut hdr = [0u8; 5];
                read_exact_interruptible(&mut reader, &mut hdr, stop)?;
                let num_colours = u16::from_be_bytes([hdr[3], hdr[4]]) as usize;
                skip_exact_interruptible(&mut reader, num_colours * 6, stop)?;
            }
            2 => {
                // Bell: no payload.
                debug!("RFB ({}) Bell", rfb_addr);
            }
            3 => {
                // ServerCutText: 3 pad + u32 length + text bytes
                let mut hdr = [0u8; 7];
                read_exact_interruptible(&mut reader, &mut hdr, stop)?;
                let len = u32::from_be_bytes([hdr[3], hdr[4], hdr[5], hdr[6]]) as usize;
                if len > MAX_CUT_TEXT {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("RFB ServerCutText exceeds max size: {len} > {MAX_CUT_TEXT}"),
                    ));
                }
                skip_exact_interruptible(&mut reader, len, stop)?;
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown RFB server message type: {other}"),
                ));
            }
        }
    }

    Ok(())
}

fn validate_fb_dimensions(width: usize, height: usize) -> io::Result<()> {
    if width > MAX_FB_WIDTH as usize || height > MAX_FB_HEIGHT as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "RFB dimensions {width}x{height} exceed maximum allowed {}x{}",
                MAX_FB_WIDTH, MAX_FB_HEIGHT
            ),
        ));
    }
    Ok(())
}

fn push_fb_to_slot(
    fb: &[u8],
    fb_w: u16,
    fb_h: u16,
    target: (u16, u16),
    slot: &ExternalFrameSlot,
    pool: &mut FrameBufPool,
) {
    let (tw, th) = target;
    let (out_w, out_h, data) = if tw == 0 || th == 0 || (tw == fb_w && th == fb_h) {
        let total = (fb_w as usize) * (fb_h as usize) * 4;
        let arc = pool.fill_and_clone(|dst| {
            dst.clear();
            dst.extend_from_slice(&fb[..total.min(fb.len())]);
        });
        (fb_w, fb_h, arc)
    } else {
        let arc = pool.fill_and_clone(|dst| {
            scale_bgra_nearest_into(fb, fb_w, fb_h, tw, th, dst);
        });
        (tw, th, arc)
    };
    slot.push_arc(out_w, out_h, data);
}

fn write_via_shared(writer: &Mutex<Option<TcpStream>>, data: &[u8]) -> io::Result<()> {
    let mut guard = writer
        .lock()
        .map_err(|_| io::Error::other("RFB writer lock poisoned"))?;
    let stream = guard
        .as_mut()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "RFB writer closed"))?;
    stream.write_all(data)?;
    stream.flush()
}

fn read_exact_interruptible<R: Read>(
    stream: &mut R,
    mut buf: &mut [u8],
    stop: &AtomicBool,
) -> io::Result<()> {
    while !buf.is_empty() {
        if stop.load(Ordering::Relaxed) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "bridge stopped"));
        }
        match stream.read(buf) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "RFB socket closed",
                ));
            }
            Ok(n) => {
                let tmp = buf;
                buf = &mut tmp[n..];
            }
            Err(ref e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut
                    || e.kind() == io::ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn skip_exact_interruptible<R: Read>(
    stream: &mut R,
    mut remaining: usize,
    stop: &AtomicBool,
) -> io::Result<()> {
    let mut scratch = [0u8; 4096];
    while remaining > 0 {
        let chunk = remaining.min(scratch.len());
        read_exact_interruptible(stream, &mut scratch[..chunk], stop)?;
        remaining -= chunk;
    }
    Ok(())
}

fn read_rfb_string<R: Read>(stream: &mut R, stop: &AtomicBool) -> io::Result<String> {
    let mut len_buf = [0u8; 4];
    read_exact_interruptible(stream, &mut len_buf, stop)?;
    let len = u32::from_be_bytes(len_buf).min(65536) as usize;
    let mut bytes = vec![0u8; len];
    if len > 0 {
        read_exact_interruptible(stream, &mut bytes, stop)?;
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn encode_set_pixel_format_bgra() -> [u8; 20] {
    let mut msg = [0u8; 20];
    msg[0] = 0; // SetPixelFormat
    // [1..4] padding
    msg[4] = 32; // bits-per-pixel
    msg[5] = 24; // depth
    msg[6] = 0; // big-endian-flag = 0 (little-endian)
    msg[7] = 1; // true-colour-flag = 1
    msg[8..10].copy_from_slice(&255u16.to_be_bytes()); // red-max
    msg[10..12].copy_from_slice(&255u16.to_be_bytes()); // green-max
    msg[12..14].copy_from_slice(&255u16.to_be_bytes()); // blue-max
    msg[14] = 16; // red-shift
    msg[15] = 8; // green-shift
    msg[16] = 0; // blue-shift
    // [17..20] padding
    msg
}

fn encode_set_encodings(encodings: &[i32]) -> Vec<u8> {
    let mut msg = Vec::with_capacity(4 + encodings.len() * 4);
    msg.push(2); // SetEncodings
    msg.push(0); // padding
    msg.extend_from_slice(&(encodings.len() as u16).to_be_bytes());
    for &enc in encodings {
        msg.extend_from_slice(&enc.to_be_bytes());
    }
    msg
}

fn encode_fb_update_request(
    incremental: bool,
    x: u16,
    y: u16,
    width: u16,
    height: u16,
) -> [u8; 10] {
    let mut msg = [0u8; 10];
    msg[0] = 3; // FramebufferUpdateRequest
    msg[1] = if incremental { 1 } else { 0 };
    msg[2..4].copy_from_slice(&x.to_be_bytes());
    msg[4..6].copy_from_slice(&y.to_be_bytes());
    msg[6..8].copy_from_slice(&width.to_be_bytes());
    msg[8..10].copy_from_slice(&height.to_be_bytes());
    msg
}

fn encode_key_event(pressed: bool, keysym: u32) -> [u8; 8] {
    let mut msg = [0u8; 8];
    msg[0] = 4; // KeyEvent
    msg[1] = if pressed { 1 } else { 0 };
    msg[4..8].copy_from_slice(&keysym.to_be_bytes());
    msg
}

fn encode_qemu_ext_key_event(pressed: bool, keysym: u32, keycode: u32) -> [u8; 12] {
    let mut msg = [0u8; 12];
    msg[0] = 255; // QEMU Client Message
    msg[1] = 0; // Extended Key Event submessage
    msg[2..4].copy_from_slice(&(if pressed { 1u16 } else { 0u16 }).to_be_bytes());
    msg[4..8].copy_from_slice(&keysym.to_be_bytes());
    msg[8..12].copy_from_slice(&keycode.to_be_bytes());
    msg
}

fn encode_pointer_event(button_mask: u8, x: u16, y: u16) -> [u8; 6] {
    let mut msg = [0u8; 6];
    msg[0] = 5; // PointerEvent
    msg[1] = button_mask;
    msg[2..4].copy_from_slice(&x.to_be_bytes());
    msg[4..6].copy_from_slice(&y.to_be_bytes());
    msg
}

fn encode_set_desktop_size(width: u16, height: u16, screen_id: u32) -> [u8; 24] {
    let mut msg = [0u8; 24];
    msg[0] = 251; // RFB SetDesktopSize
    msg[1] = 0; // padding
    msg[2..4].copy_from_slice(&width.to_be_bytes());
    msg[4..6].copy_from_slice(&height.to_be_bytes());
    msg[6] = 1; // number of screens
    msg[7] = 0; // padding
    msg[8..12].copy_from_slice(&screen_id.to_be_bytes());
    // [12..14] x = 0u16
    // [14..16] y = 0u16
    msg[16..18].copy_from_slice(&width.to_be_bytes());
    msg[18..20].copy_from_slice(&height.to_be_bytes());
    // [20..24] flags = 0u32
    msg
}

/// Fast parallel nearest-neighbor BGRA scaler/blitter using a precomputed horizontal lookup table.
pub fn scale_bgra_nearest(
    src: &[u8],
    src_w: u16,
    src_h: u16,
    dst_w: u16,
    dst_h: u16,
) -> Vec<u8> {
    let mut dst = Vec::new();
    scale_bgra_nearest_into(src, src_w, src_h, dst_w, dst_h, &mut dst);
    dst
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut u8);
unsafe impl Sync for SyncMutPtr {}
impl SyncMutPtr {
    #[inline]
    fn get(self) -> *mut u8 {
        self.0
    }
}

/// Reusable-buffer nearest-neighbor BGRA scaler powered by the persistent pixel worker pool.
pub(crate) fn scale_bgra_nearest_into(
    src: &[u8],
    src_w: u16,
    src_h: u16,
    dst_w: u16,
    dst_h: u16,
    dst: &mut Vec<u8>,
) {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let total = dw * dh * 4;
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src.len() < sw * sh * 4 {
        dst.clear();
        dst.resize(total, 0);
        return;
    }
    if dst.capacity() < total {
        dst.clear();
        dst.reserve_exact(total);
    }
    // SAFETY: Every byte in `0..total` is overwritten below before returning.
    unsafe { dst.set_len(total) };
    if sw == dw && sh == dh {
        dst.copy_from_slice(&src[..total]);
        return;
    }

    let x_map: Vec<usize> = (0..dw).map(|x| (x * sw) / dw).collect();
    let src_px = src[..sw * sh * 4].as_chunks::<4>().0;
    let dst_row_bytes = dw * 4;
    let dst_base = SyncMutPtr(dst.as_mut_ptr());

    let scale_rows = |y_start: usize, y_end: usize| {
        for dy in y_start..y_end {
            let sy = (dy * sh) / dh;
            let src_row = &src_px[sy * sw..(sy + 1) * sw];
            let dst_row = unsafe {
                std::slice::from_raw_parts_mut(dst_base.get().add(dy * dst_row_bytes), dst_row_bytes)
            };
            let dst_px = dst_row.as_chunks_mut::<4>().0;
            for (dp, &sx) in dst_px.iter_mut().zip(x_map.iter()) {
                *dp = src_row[sx];
            }
        }
    };

    if dw * dh < 640 * 480 {
        scale_rows(0, dh);
    } else {
        crate::vulkan_dmabuf::parallel_for_rows(dh, 64, scale_rows);
    }
}

/// Maps common Linux evdev / PC AT Set 1 / winit scancodes to X11 keysyms for RFB `KeyEvent`.
/// Values `>= 0x0100` are passed through directly as X11 keysyms.
pub fn scancode_to_keysym(scancode: u32) -> Option<u32> {
    if scancode >= 0x0100 {
        return Some(scancode);
    }
    let ks = match scancode {
        0x01 => 0xff1b, // Escape
        0x02 => b'1' as u32,
        0x03 => b'2' as u32,
        0x04 => b'3' as u32,
        0x05 => b'4' as u32,
        0x06 => b'5' as u32,
        0x07 => b'6' as u32,
        0x08 => b'7' as u32,
        0x09 => b'8' as u32,
        0x0A => b'9' as u32,
        0x0B => b'0' as u32,
        0x0C => b'-' as u32,
        0x0D => b'=' as u32,
        0x0E => 0xff08, // BackSpace
        0x0F => 0xff09, // Tab
        0x10 => b'q' as u32,
        0x11 => b'w' as u32,
        0x12 => b'e' as u32,
        0x13 => b'r' as u32,
        0x14 => b't' as u32,
        0x15 => b'y' as u32,
        0x16 => b'u' as u32,
        0x17 => b'i' as u32,
        0x18 => b'o' as u32,
        0x19 => b'p' as u32,
        0x1A => b'[' as u32,
        0x1B => b']' as u32,
        0x1C => 0xff0d, // Return / Enter
        0x1D => 0xffe3, // Control_L
        0x1E => b'a' as u32,
        0x1F => b's' as u32,
        0x20 => b'd' as u32,
        0x21 => b'f' as u32,
        0x22 => b'g' as u32,
        0x23 => b'h' as u32,
        0x24 => b'j' as u32,
        0x25 => b'k' as u32,
        0x26 => b'l' as u32,
        0x27 => b';' as u32,
        0x28 => b'\'' as u32,
        0x29 => b'`' as u32,
        0x2A => 0xffe1, // Shift_L
        0x2B => b'\\' as u32,
        0x2C => b'z' as u32,
        0x2D => b'x' as u32,
        0x2E => b'c' as u32,
        0x2F => b'v' as u32,
        0x30 => b'b' as u32,
        0x31 => b'n' as u32,
        0x32 => b'm' as u32,
        0x33 => b',' as u32,
        0x34 => b'.' as u32,
        0x35 => b'/' as u32,
        0x36 => 0xffe2, // Shift_R
        0x38 => 0xffe9, // Alt_L
        0x39 => 0x0020, // Space
        0x3A => 0xffe5, // Caps_Lock
        0x3B => 0xffbe, // F1
        0x3C => 0xffbf, // F2
        0x3D => 0xffc0, // F3
        0x3E => 0xffc1, // F4
        0x3F => 0xffc2, // F5
        0x40 => 0xffc3, // F6
        0x41 => 0xffc4, // F7
        0x42 => 0xffc5, // F8
        0x43 => 0xffc6, // F9
        0x44 => 0xffc7, // F10
        0x47 | 0x66 | 0xC7 => 0xff50, // Home
        0x48 | 0x67 | 0xC8 => 0xff52, // Up
        0x49 | 0x68 | 0xC9 => 0xff55, // Page_Up
        0x4B | 0x69 | 0xCB => 0xff51, // Left
        0x4D | 0x6A | 0xCD => 0xff53, // Right
        0x4F | 0x6B | 0xCF => 0xff57, // End
        0x50 | 0x6C | 0xD0 => 0xff54, // Down
        0x51 | 0x6D | 0xD1 => 0xff56, // Page_Down
        0x52 | 0x6E | 0xD2 => 0xff63, // Insert
        0x53 | 0x6F | 0xD3 => 0xffff, // Delete
        0x57 => 0xffc8, // F11
        0x58 => 0xffc9, // F12
        0x9C => 0xff8d, // KP_Enter
        0x61 | 0x9D => 0xffe4, // Control_R
        0x64 | 0xB8 => 0xffea, // Alt_R
        0x7D | 0xDB => 0xffeb, // Super_L
        0x7E | 0xDC => 0xffec, // Super_R
        _ => return None,
    };
    Some(ks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc;

    #[test]
    fn rfb_handshake_bgra_capture_and_hid_input_roundtrip() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock RFB server");
        let addr = listener.local_addr().unwrap();

        let (input_tx, input_rx) = mpsc::channel::<Vec<u8>>();

        // Known 8x4 BGRA framebuffer pattern: pixel(x, y) = [B=x*30, G=y*60, R=0xAB, A=0xFF]
        let fb_w: u16 = 8;
        let fb_h: u16 = 4;
        let mut expected_bgra = vec![0u8; (fb_w as usize) * (fb_h as usize) * 4];
        for y in 0..fb_h as usize {
            for x in 0..fb_w as usize {
                let off = (y * fb_w as usize + x) * 4;
                expected_bgra[off] = (x * 30) as u8;
                expected_bgra[off + 1] = (y * 60) as u8;
                expected_bgra[off + 2] = 0xAB;
                expected_bgra[off + 3] = 0xFF;
            }
        }
        let server_bgra = expected_bgra.clone();

        let server_thread = thread::spawn(move || {
            let (mut s, _) = listener.accept().expect("accept");
            s.set_nodelay(true).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();

            // 1. Version handshake
            s.write_all(RFB_VERSION_38).unwrap();
            let mut client_ver = [0u8; 12];
            s.read_exact(&mut client_ver).unwrap();
            assert_eq!(&client_ver, RFB_VERSION_38);

            // 2. Security negotiation: offer None (1)
            s.write_all(&[1u8, 1u8]).unwrap();
            let mut chosen = [0u8; 1];
            s.read_exact(&mut chosen).unwrap();
            assert_eq!(chosen[0], 1);
            s.write_all(&0u32.to_be_bytes()).unwrap(); // SecurityResult OK

            // 3. ClientInit -> ServerInit
            let mut shared = [0u8; 1];
            s.read_exact(&mut shared).unwrap();
            assert_eq!(shared[0], 1);

            let name = b"MockQEMU";
            let mut init = Vec::with_capacity(24 + name.len());
            init.extend_from_slice(&fb_w.to_be_bytes());
            init.extend_from_slice(&fb_h.to_be_bytes());
            init.extend_from_slice(&[0u8; 16]); // initial pixel format
            init.extend_from_slice(&(name.len() as u32).to_be_bytes());
            init.extend_from_slice(name);
            s.write_all(&init).unwrap();

            // 4. Verify SetPixelFormat (msg 0)
            let mut pixfmt = [0u8; 20];
            s.read_exact(&mut pixfmt).unwrap();
            assert_eq!(pixfmt[0], 0);
            assert_eq!(pixfmt[4], 32); // bpp
            assert_eq!(pixfmt[5], 24); // depth
            assert_eq!(pixfmt[6], 0); // little-endian
            assert_eq!(pixfmt[7], 1); // true-color
            assert_eq!(u16::from_be_bytes([pixfmt[8], pixfmt[9]]), 255);
            assert_eq!(u16::from_be_bytes([pixfmt[10], pixfmt[11]]), 255);
            assert_eq!(u16::from_be_bytes([pixfmt[12], pixfmt[13]]), 255);
            assert_eq!(pixfmt[14], 16); // red_shift
            assert_eq!(pixfmt[15], 8); // green_shift
            assert_eq!(pixfmt[16], 0); // blue_shift

            // 5. Verify SetEncodings (msg 2)
            let mut enc_hdr = [0u8; 4];
            s.read_exact(&mut enc_hdr).unwrap();
            assert_eq!(enc_hdr[0], 2);
            let num_enc = u16::from_be_bytes([enc_hdr[2], enc_hdr[3]]) as usize;
            let mut encs = Vec::with_capacity(num_enc);
            for _ in 0..num_enc {
                let mut b = [0u8; 4];
                s.read_exact(&mut b).unwrap();
                encs.push(i32::from_be_bytes(b));
            }
            assert_eq!(
                encs,
                vec![
                    ENCODING_RAW,
                    ENCODING_DESKTOP_SIZE,
                    ENCODING_CURSOR,
                    ENCODING_QEMU_EXTENDED_KEY_EVENT,
                    ENCODING_EXTENDED_DESKTOP_SIZE
                ]
            );

            // 6. Read client messages: respond to first FramebufferUpdateRequest,
            //    inject Bell + ServerCutText + SetColourMapEntries to verify stream sync,
            //    and forward PointerEvent / KeyEvent to test assertion channel.
            let mut sent_frame = false;
            loop {
                let mut mtype = [0u8; 1];
                if s.read_exact(&mut mtype).is_err() {
                    break;
                }
                match mtype[0] {
                    3 => {
                        let mut rest = [0u8; 9];
                        s.read_exact(&mut rest).unwrap();
                        if !sent_frame {
                            assert_eq!(rest[0], 0, "first request must be non-incremental");
                            // Send Bell (2)
                            s.write_all(&[2u8]).unwrap();
                            // Send ServerCutText (3)
                            let mut cut = vec![3, 0, 0, 0];
                            cut.extend_from_slice(&4u32.to_be_bytes());
                            cut.extend_from_slice(b"test");
                            s.write_all(&cut).unwrap();
                            // Send SetColourMapEntries (1) with 1 colour
                            let mut cmap = vec![1, 0, 0, 0, 0, 1];
                            cmap.extend_from_slice(&[0u8; 6]);
                            s.write_all(&cmap).unwrap();

                            // Send FramebufferUpdate (0) with 1 Raw rect
                            let mut fbu = Vec::new();
                            fbu.extend_from_slice(&[0u8, 0u8]);
                            fbu.extend_from_slice(&1u16.to_be_bytes());
                            fbu.extend_from_slice(&0u16.to_be_bytes());
                            fbu.extend_from_slice(&0u16.to_be_bytes());
                            fbu.extend_from_slice(&fb_w.to_be_bytes());
                            fbu.extend_from_slice(&fb_h.to_be_bytes());
                            fbu.extend_from_slice(&ENCODING_RAW.to_be_bytes());
                            fbu.extend_from_slice(&server_bgra);
                            s.write_all(&fbu).unwrap();
                            s.flush().unwrap();
                            sent_frame = true;
                        }
                    }
                    4 => {
                        let mut rest = [0u8; 7];
                        s.read_exact(&mut rest).unwrap();
                        let mut full = vec![4u8];
                        full.extend_from_slice(&rest);
                        let _ = input_tx.send(full);
                    }
                    5 => {
                        let mut rest = [0u8; 5];
                        s.read_exact(&mut rest).unwrap();
                        let mut full = vec![5u8];
                        full.extend_from_slice(&rest);
                        let _ = input_tx.send(full);
                    }
                    _ => break,
                }
            }
        });

        let slot = ExternalFrameSlot::default();
        let bridge = RfbBridge::spawn(addr.to_string(), slot.clone(), fb_w, fb_h);

        // Wait for first captured BGRA frame to land in ExternalFrameSlot
        let deadline = Instant::now() + Duration::from_secs(3);
        let captured = loop {
            if let Some(frame) = slot.latest() {
                break frame;
            }
            assert!(Instant::now() < deadline, "timed out waiting for RFB frame");
            thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(captured.0, fb_w);
        assert_eq!(captured.1, fb_h);
        assert_eq!(*captured.2, expected_bgra);
        assert!(bridge.is_connected());
        assert!(bridge.frames_captured() >= 1);

        // Send PointerEvent + MouseButton + MouseWheel + KeyEvent roundtrip
        bridge.send_input(&InputEvent::MouseMove {
            x: 5,
            y: 2,
            absolute: true,
        });
        bridge.send_input(&InputEvent::MouseButton {
            button: 1,
            pressed: true,
        });
        bridge.send_input(&InputEvent::MouseWheel { dx: 0, dy: 120 });
        bridge.send_input(&InputEvent::Key {
            scancode: 0x1C, // Enter -> 0xff0d
            pressed: true,
        });

        let ev_move = input_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("PointerEvent move");
        assert_eq!(ev_move, vec![5, 0x00, 0, 5, 0, 2]);

        let ev_btn = input_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("PointerEvent button");
        assert_eq!(ev_btn, vec![5, 0x01, 0, 5, 0, 2]);

        let ev_wheel_press = input_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("PointerEvent wheel press");
        assert_eq!(ev_wheel_press, vec![5, 0x09, 0, 5, 0, 2]); // left(1) | wheel_up(8)

        let ev_wheel_rel = input_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("PointerEvent wheel release");
        assert_eq!(ev_wheel_rel, vec![5, 0x01, 0, 5, 0, 2]);

        let ev_key = input_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("KeyEvent enter");
        assert_eq!(ev_key, vec![4, 1, 0, 0, 0x00, 0x00, 0xff, 0x0d]);

        bridge.stop();
        let _ = server_thread.join();
    }

    #[test]
    fn scale_bgra_nearest_preserves_corners_and_dimensions() {
        let src = vec![
            10, 20, 30, 255, // (0,0)
            40, 50, 60, 255, // (1,0)
            70, 80, 90, 255, // (0,1)
            100, 110, 120, 255, // (1,1)
        ];
        let dst = scale_bgra_nearest(&src, 2, 2, 4, 4);
        assert_eq!(dst.len(), 4 * 4 * 4);
        assert_eq!(&dst[0..4], &[10, 20, 30, 255]);
        assert_eq!(&dst[3 * 4..4 * 4], &[40, 50, 60, 255]);
        assert_eq!(&dst[(3 * 4) * 4..(3 * 4 + 1) * 4], &[70, 80, 90, 255]);
        assert_eq!(&dst[(3 * 4 + 3) * 4..4 * 4 * 4], &[100, 110, 120, 255]);
    }

    #[test]
    fn qemu_extended_key_event_encoding_matches_rfb_spec() {
        // Enter (0x1C -> Return 0xff0d) pressed
        let msg = encode_qemu_ext_key_event(true, 0xff0d, 0x1C);
        assert_eq!(msg, [255, 0, 0, 1, 0x00, 0x00, 0xff, 0x0d, 0, 0, 0, 0x1C]);

        // Backspace (0x0E -> BackSpace 0xff08) released
        let msg = encode_qemu_ext_key_event(false, 0xff08, 0x0E);
        assert_eq!(msg, [255, 0, 0, 0, 0x00, 0x00, 0xff, 0x08, 0, 0, 0, 0x0E]);

        // Shift_L (0x2A), Control_L (0x1D), Control_R (0x9D), ArrowUp (0xC8), Delete (0xD3)
        assert_eq!(scancode_to_keysym(0x1C), Some(0xff0d));
        assert_eq!(scancode_to_keysym(0x0E), Some(0xff08));
        assert_eq!(scancode_to_keysym(0x2A), Some(0xffe1));
        assert_eq!(scancode_to_keysym(0x1D), Some(0xffe3));
        assert_eq!(scancode_to_keysym(0x9D), Some(0xffe4));
        assert_eq!(scancode_to_keysym(0xC8), Some(0xff52));
        assert_eq!(scancode_to_keysym(0xD3), Some(0xffff));
    }

    #[test]
    fn set_desktop_size_encoding_matches_rfb_spec() {
        let msg = encode_set_desktop_size(1920, 1080, 0x0102_0304);
        assert_eq!(msg[0], 251);
        assert_eq!(msg[1], 0);
        assert_eq!(&msg[2..4], &1920u16.to_be_bytes());
        assert_eq!(&msg[4..6], &1080u16.to_be_bytes());
        assert_eq!(msg[6], 1);
        assert_eq!(msg[7], 0);
        assert_eq!(&msg[8..12], &0x0102_0304u32.to_be_bytes());
        assert_eq!(&msg[12..14], &0u16.to_be_bytes());
        assert_eq!(&msg[14..16], &0u16.to_be_bytes());
        assert_eq!(&msg[16..18], &1920u16.to_be_bytes());
        assert_eq!(&msg[18..20], &1080u16.to_be_bytes());
        assert_eq!(&msg[20..24], &0u32.to_be_bytes());
    }
}
