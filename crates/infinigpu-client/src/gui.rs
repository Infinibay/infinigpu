use crate::audio::{AudioCapture, AudioPlayer};
use crate::cli::ClientConfig;
use crate::clipboard::ClipboardSync;
use crate::decoder::{DecodedFrame, FrameDecoder};
use crate::dialogs::{pick_file, pick_usb_action, UsbPickerChoice};
use crate::files::{upload_path, DirShareWatcher};
use crate::grab::KeyboardGrabber;
use crate::protocol::{run_compute_verification, ClientConnection, ClientWriter, ServerEvent};
use crate::stats::{validate_video_packet, ComputeVerifyReport, SessionMetrics, SessionReport};
use crate::ui::{draw_text, fill_rect_alpha, fill_rounded_rect, measure_text, stroke_rect, Rect};
use crate::usb::{list_usb_devices, UsbRedirManager, MAX_USB_SLOTS};
use infinigpu_proto::{AuthAck, CursorShapePacket, InputEvent};
use softbuffer::{Context, Surface};
use std::collections::{HashSet, VecDeque};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Cursor, CursorIcon, CustomCursor, Fullscreen, Window, WindowId};

const BAR_HEIGHT: i32 = 34;
const BAR_REVEAL_ZONE_Y: f64 = 8.0;
const AUTO_RESIZE_DEBOUNCE: Duration = Duration::from_millis(250);
const STATUS_NOTICE_DURATION: Duration = Duration::from_secs(4);

#[derive(Debug, Clone)]
pub enum ViewerSignal {
    FrameReady,
    UpdateTitle(String),
    StatusNotice(String),
    ClearStatusNotice,
    CursorShape(CursorShapePacket),
    FileUploaded(String),
    SessionFinished,
    ReleaseGrab,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewerAction {
    Continue,
    RequestRedraw,
    ExitToLauncher,
    ExitClosed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolutionMode {
    Auto,
    Fixed720p,
    Fixed900p,
    Fixed1080p,
    Fixed1440p,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PillId {
    Auto,
    P720,
    P900,
    P1080,
    P1440,
    Full,
    Grab,
    Mute,
    Vms,
}

struct PillLayout {
    id: PillId,
    label: &'static str,
    rect: Rect,
}

#[derive(Debug, Clone)]
pub(crate) enum UsbCommand {
    Attach { vid: u16, pid: u16 },
    DetachSlot(u8),
    DetachAll,
}

pub(crate) struct SharedGuiState {
    pub(crate) latest_frame: Mutex<Option<Arc<DecodedFrame>>>,
    pub(crate) writer: Mutex<Option<ClientWriter>>,
    pub(crate) audio: Mutex<Option<Arc<AudioPlayer>>>,
    pub(crate) mic: Mutex<Option<Arc<AudioCapture>>>,
    pub(crate) active_usb: Mutex<Vec<(u8, u16, u16, String)>>,
    pub(crate) transfer_id: Arc<AtomicU32>,
    pub(crate) clipboard: Arc<ClipboardSync>,
    pub(crate) metrics: Mutex<SessionMetrics>,
    pub(crate) stream_size: Mutex<(u16, u16)>,
    pub(crate) live_fps_x10: AtomicU32,
    pub(crate) latest_rtt_us: AtomicU64,
}

pub(crate) fn clamp_even_dimensions(w: u32, h: u32) -> (u16, u16) {
    let cw = (w.clamp(640, 3840) & !1) as u16;
    let ch = (h.clamp(480, 2160) & !1) as u16;
    (cw, ch)
}

/// Reusable viewer controller that can run inside either `run_gui` (standalone CLI)
/// or the unified Launcher + Viewer `EventLoop`.
pub struct ViewerController {
    shared: Arc<SharedGuiState>,
    stop_flag: Arc<AtomicBool>,
    input_tx: Option<mpsc::Sender<InputEvent>>,
    usb_cmd_tx: Option<mpsc::Sender<UsbCommand>>,
    file_picker_open: Arc<AtomicBool>,
    usb_picker_open: Arc<AtomicBool>,
    input_handle: Option<JoinHandle<()>>,
    worker_handle: Option<JoinHandle<SessionReport>>,
    signal_fn: Arc<dyn Fn(ViewerSignal) + Send + Sync>,
    pressed_scancodes: HashSet<u32>,
    modifiers: ModifiersState,
    grabber: KeyboardGrabber,
    base_title: String,
    from_launcher: bool,
    bar_visible: bool,
    bar_pinned: bool,
    cursor_pos: (f64, f64),
    resolution_mode: ResolutionMode,
    pending_auto_resize: Option<(Instant, u16, u16)>,
    is_fullscreen: bool,
    remote_cursor: Option<CustomCursor>,
    remote_cursor_visible: bool,
    bar_cursor_override: bool,
    scroll_accum_x: f64,
    scroll_accum_y: f64,
    mic_enabled: bool,
    status_notice: Option<(String, Instant)>,
}

impl ViewerController {
    pub fn start(
        cfg: ClientConfig,
        from_launcher: bool,
        signal_fn: Arc<dyn Fn(ViewerSignal) + Send + Sync>,
    ) -> Result<Self, String> {
        let mic_enabled = cfg.mic_enabled;
        let stop_flag = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(SharedGuiState {
            latest_frame: Mutex::new(None),
            writer: Mutex::new(None),
            audio: Mutex::new(None),
            mic: Mutex::new(None),
            active_usb: Mutex::new(Vec::new()),
            transfer_id: Arc::new(AtomicU32::new(1)),
            clipboard: Arc::new(ClipboardSync::new()),
            metrics: Mutex::new(SessionMetrics::new()),
            stream_size: Mutex::new((cfg.width.unwrap_or(1280), cfg.height.unwrap_or(720))),
            live_fps_x10: AtomicU32::new(0),
            latest_rtt_us: AtomicU64::new(0),
        });

        let base_title = format!("InfiniGPU - Connecting to {}...", cfg.endpoint());
        log::info!(
            "Shortcuts: Ctrl+Shift+M Mic · Ctrl+Shift+U USB · Ctrl+Shift+O Upload · Drag&Drop files"
        );

        // Dedicated non-blocking input sender thread with MouseMove coalescing.
        let (input_tx, input_rx) = mpsc::channel::<InputEvent>();
        let (usb_cmd_tx, usb_cmd_rx) = mpsc::channel::<UsbCommand>();
        let input_shared = Arc::clone(&shared);
        let input_stop = Arc::clone(&stop_flag);
        let input_handle = thread::Builder::new()
            .name("infinigpu-input-tx".into())
            .spawn(move || input_sender_worker(input_rx, input_shared, input_stop))
            .map_err(|e| format!("failed to spawn input sender thread: {e}"))?;

        let worker_shared = Arc::clone(&shared);
        let worker_stop = Arc::clone(&stop_flag);
        let worker_sig = Arc::clone(&signal_fn);
        let worker_handle = thread::Builder::new()
            .name("infinigpu-gui-net".into())
            .spawn(move || {
                network_worker(cfg, worker_shared, worker_stop, worker_sig, usb_cmd_rx)
            })
            .map_err(|e| format!("failed to spawn network worker: {e}"))?;

        Ok(Self {
            shared,
            stop_flag,
            input_tx: Some(input_tx),
            usb_cmd_tx: Some(usb_cmd_tx),
            file_picker_open: Arc::new(AtomicBool::new(false)),
            usb_picker_open: Arc::new(AtomicBool::new(false)),
            input_handle: Some(input_handle),
            worker_handle: Some(worker_handle),
            signal_fn,
            pressed_scancodes: HashSet::new(),
            modifiers: ModifiersState::empty(),
            grabber: KeyboardGrabber::new(),
            base_title,
            from_launcher,
            bar_visible: false,
            bar_pinned: false,
            cursor_pos: (0.0, 100.0),
            resolution_mode: ResolutionMode::Auto,
            pending_auto_resize: None,
            is_fullscreen: false,
            remote_cursor: None,
            remote_cursor_visible: true,
            bar_cursor_override: false,
            scroll_accum_x: 0.0,
            scroll_accum_y: 0.0,
            mic_enabled,
            status_notice: None,
        })
    }

    pub fn current_title(&self) -> String {
        let mut title = self.base_title.clone();
        if self.mic_enabled {
            title.push_str(" [MIC]");
        }
        if let Some((ref notice, expires)) = self.status_notice {
            if Instant::now() < expires {
                title.push_str(" [");
                title.push_str(notice);
                title.push(']');
            }
        }
        if self.grabber.is_active() {
            title.push_str(" [GRABBED — Right Ctrl or Ctrl+Alt+G to release]");
        }
        title
    }

    fn apply_title(&self, window: Option<&Window>) {
        if let Some(win) = window {
            win.set_title(&self.current_title());
        }
    }

    fn send_input(&self, ev: InputEvent) {
        if let Some(tx) = &self.input_tx {
            let _ = tx.send(ev);
        }
    }

    /// Trigger an asynchronous host->VM clipboard sync off the UI thread so Wayland
    /// clipboard IPC can never stall or freeze the winit event loop.
    fn sync_host_clipboard(&self) {
        let clipboard = Arc::clone(&self.shared.clipboard);
        let Some(tx) = self.input_tx.clone() else {
            return;
        };
        let _ = thread::Builder::new()
            .name("infinigpu-clip-sync".into())
            .spawn(move || {
                if let Some(text) = clipboard.poll_host_change() {
                    let _ = tx.send(InputEvent::Clipboard { text });
                }
            });
    }

    fn release_all_keys(&mut self) {
        let held: Vec<u32> = self.pressed_scancodes.drain().collect();
        for scancode in held {
            self.send_input(InputEvent::Key {
                scancode,
                pressed: false,
            });
        }
    }

    fn toggle_grab(&mut self, window: &Window) {
        if self.grabber.is_active() {
            self.release_grab(Some(window));
        } else if let Some(tx) = self.input_tx.clone() {
            let sig = Arc::clone(&self.signal_fn);
            let on_release = Arc::new(move || {
                sig(ViewerSignal::ReleaseGrab);
            });
            self.grabber.acquire(window, tx, on_release);
            self.apply_title(Some(window));
        }
    }

    fn release_grab(&mut self, window: Option<&Window>) {
        if self.grabber.is_active() {
            self.grabber.release(window);
            self.apply_title(window);
        }
    }

    fn open_file_upload_picker(&mut self, window: &Window) {
        if self.file_picker_open.swap(true, Ordering::AcqRel) {
            return;
        }
        self.release_grab(Some(window));
        self.release_all_keys();

        let shared = Arc::clone(&self.shared);
        let sig = Arc::clone(&self.signal_fn);
        let open_flag = Arc::clone(&self.file_picker_open);
        let _ = thread::Builder::new()
            .name("infinigpu-file-picker".into())
            .spawn(move || {
                let res = pick_file("Upload File to VM (/mnt/client-share)");
                open_flag.store(false, Ordering::Release);
                match res {
                    Ok(Some(path)) => {
                        let writer = shared.writer.lock().ok().and_then(|g| g.clone());
                        if let Some(writer) = writer {
                            let display_name = path
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("file")
                                .to_string();
                            sig(ViewerSignal::StatusNotice(format!(
                                "Uploading {display_name}..."
                            )));
                            match upload_path(&path, None, &shared.transfer_id, &writer) {
                                Ok(count) => {
                                    log::info!(
                                        "Picker upload finished: {} ({count} file(s))",
                                        path.display()
                                    );
                                    sig(ViewerSignal::StatusNotice(format!(
                                        "Uploaded {display_name}"
                                    )));
                                }
                                Err(e) => {
                                    log::warn!(
                                        "Picker upload failed for '{}': {e}",
                                        path.display()
                                    );
                                    sig(ViewerSignal::StatusNotice(format!(
                                        "Upload failed: {display_name}"
                                    )));
                                }
                            }
                        } else {
                            sig(ViewerSignal::StatusNotice(
                                "Upload ignored: not connected".to_string(),
                            ));
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        log::warn!("File picker error: {e}");
                        sig(ViewerSignal::StatusNotice(e));
                    }
                }
            });
    }

    fn open_usb_picker(&mut self, window: &Window) {
        if self.usb_picker_open.swap(true, Ordering::AcqRel) {
            return;
        }
        let Some(usb_tx) = self.usb_cmd_tx.clone() else {
            self.usb_picker_open.store(false, Ordering::Release);
            return;
        };
        self.release_grab(Some(window));
        self.release_all_keys();

        let shared = Arc::clone(&self.shared);
        let sig = Arc::clone(&self.signal_fn);
        let open_flag = Arc::clone(&self.usb_picker_open);
        let _ = thread::Builder::new()
            .name("infinigpu-usb-picker".into())
            .spawn(move || {
                let active = shared
                    .active_usb
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let devices = list_usb_devices();
                if devices.is_empty() && active.is_empty() {
                    open_flag.store(false, Ordering::Release);
                    sig(ViewerSignal::StatusNotice(
                        "No USB devices detected".to_string(),
                    ));
                    return;
                }
                let res = pick_usb_action(&devices, &active);
                open_flag.store(false, Ordering::Release);
                match res {
                    Ok(Some(UsbPickerChoice::Attach { vid, pid })) => {
                        let _ = usb_tx.send(UsbCommand::Attach { vid, pid });
                    }
                    Ok(Some(UsbPickerChoice::DetachSlot(slot))) => {
                        let _ = usb_tx.send(UsbCommand::DetachSlot(slot));
                    }
                    Ok(Some(UsbPickerChoice::DetachAll)) => {
                        let _ = usb_tx.send(UsbCommand::DetachAll);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        log::warn!("USB picker error: {e}");
                        sig(ViewerSignal::StatusNotice(e));
                    }
                }
            });
    }

    fn toggle_fullscreen(&mut self, window: &Window) {
        self.is_fullscreen = !self.is_fullscreen;
        if self.is_fullscreen {
            window.set_fullscreen(Some(Fullscreen::Borderless(None)));
        } else {
            window.set_fullscreen(None);
        }
    }

    fn set_fixed_resolution(&mut self, mode: ResolutionMode, width: u16, height: u16) {
        self.resolution_mode = mode;
        self.pending_auto_resize = None;
        self.send_input(InputEvent::Resize { width, height });
    }

    fn enable_auto_resolution(&mut self, window: &Window) {
        self.resolution_mode = ResolutionMode::Auto;
        self.pending_auto_resize = None;
        let logical = window.inner_size().to_logical::<u32>(window.scale_factor());
        if logical.width > 0 && logical.height > 0 {
            let (w, h) = clamp_even_dimensions(logical.width, logical.height);
            self.send_input(InputEvent::Resize {
                width: w,
                height: h,
            });
        }
    }

    fn pill_layouts(&self) -> Vec<PillLayout> {
        let mut pills = Vec::with_capacity(8);
        let mut x = 10;
        let y = 5;
        let h = BAR_HEIGHT - 10;

        let items: &[(&'static str, PillId)] = &[
            ("Auto", PillId::Auto),
            ("720p", PillId::P720),
            ("900p", PillId::P900),
            ("1080p", PillId::P1080),
            ("1440p", PillId::P1440),
            ("Full", PillId::Full),
            ("Grab", PillId::Grab),
            ("Mute", PillId::Mute),
        ];

        for &(label, id) in items {
            let (tw, _) = measure_text(label, 1);
            let w = tw + 16;
            pills.push(PillLayout {
                id,
                label,
                rect: Rect::new(x, y, w, h),
            });
            x += w + 6;
        }

        if self.from_launcher {
            let label = "VMs";
            let (tw, _) = measure_text(label, 1);
            let w = tw + 16;
            pills.push(PillLayout {
                id: PillId::Vms,
                label,
                rect: Rect::new(x + 4, y, w, h),
            });
        }

        pills
    }

    fn is_pill_active(&self, id: PillId) -> bool {
        match id {
            PillId::Auto => self.resolution_mode == ResolutionMode::Auto,
            PillId::P720 => self.resolution_mode == ResolutionMode::Fixed720p,
            PillId::P900 => self.resolution_mode == ResolutionMode::Fixed900p,
            PillId::P1080 => self.resolution_mode == ResolutionMode::Fixed1080p,
            PillId::P1440 => self.resolution_mode == ResolutionMode::Fixed1440p,
            PillId::Full => self.is_fullscreen,
            PillId::Grab => self.grabber.is_active(),
            PillId::Mute => self
                .shared
                .audio
                .lock()
                .ok()
                .and_then(|a| a.as_ref().map(|p| p.is_muted()))
                .unwrap_or(false),
            PillId::Vms => false,
        }
    }

    fn apply_cursor(&self, window: Option<&Window>) {
        let Some(win) = window else {
            return;
        };
        if self.bar_cursor_override {
            win.set_cursor(Cursor::Icon(CursorIcon::Default));
            win.set_cursor_visible(true);
            return;
        }
        if !self.remote_cursor_visible {
            win.set_cursor_visible(false);
            return;
        }
        win.set_cursor_visible(true);
        if let Some(custom) = &self.remote_cursor {
            win.set_cursor(Cursor::Custom(custom.clone()));
        } else {
            win.set_cursor(Cursor::Icon(CursorIcon::Default));
        }
    }

    pub fn handle_signal(
        &mut self,
        signal: ViewerSignal,
        event_loop: &ActiveEventLoop,
        window: Option<&Window>,
    ) -> ViewerAction {
        match signal {
            ViewerSignal::FrameReady => ViewerAction::RequestRedraw,
            ViewerSignal::UpdateTitle(title) => {
                self.base_title = title;
                self.apply_title(window);
                ViewerAction::Continue
            }
            ViewerSignal::StatusNotice(notice) => {
                self.status_notice = Some((notice, Instant::now() + STATUS_NOTICE_DURATION));
                self.apply_title(window);
                ViewerAction::Continue
            }
            ViewerSignal::ClearStatusNotice => {
                self.status_notice = None;
                self.apply_title(window);
                ViewerAction::Continue
            }
            ViewerSignal::CursorShape(pkt) => {
                if pkt.visible && pkt.width > 0 && pkt.height > 0 {
                    match CustomCursor::from_rgba(
                        pkt.rgba,
                        pkt.width,
                        pkt.height,
                        pkt.hotspot_x,
                        pkt.hotspot_y,
                    ) {
                        Ok(src) => {
                            self.remote_cursor = Some(event_loop.create_custom_cursor(src));
                            self.remote_cursor_visible = true;
                        }
                        Err(e) => {
                            log::debug!("custom cursor rejected: {e}");
                            self.remote_cursor = None;
                            self.remote_cursor_visible = true;
                        }
                    }
                } else {
                    self.remote_cursor_visible = false;
                }
                self.apply_cursor(window);
                ViewerAction::Continue
            }
            ViewerSignal::FileUploaded(_) => ViewerAction::Continue,
            ViewerSignal::SessionFinished => {
                self.release_grab(window);
                ViewerAction::ExitClosed
            }
            ViewerSignal::ReleaseGrab => {
                self.release_grab(window);
                self.release_all_keys();
                ViewerAction::RequestRedraw
            }
        }
    }

    pub fn about_to_wait(&mut self) -> Option<Instant> {
        let now = Instant::now();
        let mut earliest: Option<Instant> = None;

        if let Some((deadline, w, h)) = self.pending_auto_resize {
            if now >= deadline {
                self.pending_auto_resize = None;
                self.send_input(InputEvent::Resize {
                    width: w,
                    height: h,
                });
            } else {
                earliest = Some(deadline);
            }
        }

        if let Some((_, expires)) = self.status_notice {
            if now >= expires {
                self.status_notice = None;
                (self.signal_fn)(ViewerSignal::ClearStatusNotice);
            } else {
                earliest = Some(match earliest {
                    Some(prev) => prev.min(expires),
                    None => expires,
                });
            }
        }

        earliest
    }

    pub fn handle_window_event(&mut self, event: &WindowEvent, window: &Window) -> ViewerAction {
        match event {
            WindowEvent::CloseRequested => {
                self.release_grab(Some(window));
                self.stop_flag.store(true, Ordering::Relaxed);
                ViewerAction::ExitClosed
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    if self.resolution_mode == ResolutionMode::Auto {
                        let logical = new_size.to_logical::<u32>(window.scale_factor());
                        let (w, h) = clamp_even_dimensions(logical.width, logical.height);
                        self.pending_auto_resize =
                            Some((Instant::now() + AUTO_RESIZE_DEBOUNCE, w, h));
                    }
                    ViewerAction::RequestRedraw
                } else {
                    ViewerAction::Continue
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
                ViewerAction::Continue
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x, position.y);

                let prev_visible = self.bar_visible;
                if position.y <= BAR_REVEAL_ZONE_Y {
                    self.bar_visible = true;
                } else if !self.bar_pinned && position.y > (BAR_HEIGHT as f64 + 6.0) {
                    self.bar_visible = false;
                }

                // Do not forward pointer movement while interacting with the visible overlay bar.
                if self.bar_visible && position.y <= BAR_HEIGHT as f64 {
                    return ViewerAction::RequestRedraw;
                }

                let win_size = window.inner_size();
                let (sw, sh) = self
                    .shared
                    .stream_size
                    .lock()
                    .map(|g| *g)
                    .unwrap_or((1280, 720));
                let (x, y) = if win_size.width > 0 && win_size.height > 0 && sw > 0 && sh > 0 {
                    let mx = ((position.x / win_size.width as f64) * sw as f64)
                        .clamp(0.0, sw as f64) as i32;
                    let my = ((position.y / win_size.height as f64) * sh as f64)
                        .clamp(0.0, sh as f64) as i32;
                    (mx, my)
                } else {
                    (position.x as i32, position.y as i32)
                };
                self.send_input(InputEvent::MouseMove {
                    x,
                    y,
                    absolute: true,
                });

                if prev_visible != self.bar_visible {
                    self.bar_cursor_override =
                        self.bar_visible && (position.y as i32) < BAR_HEIGHT;
                    self.apply_cursor(Some(window));
                    ViewerAction::RequestRedraw
                } else {
                    let over_bar = self.bar_visible && (position.y as i32) < BAR_HEIGHT;
                    if over_bar != self.bar_cursor_override {
                        self.bar_cursor_override = over_bar;
                        self.apply_cursor(Some(window));
                    }
                    ViewerAction::Continue
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                // Consume all clicks on the visible overlay bar so they never leak to the VM.
                if self.bar_visible && self.cursor_pos.1 <= BAR_HEIGHT as f64 {
                    if *state == ElementState::Pressed && *button == MouseButton::Left {
                        let (px, py) = self.cursor_pos;
                        for pill in self.pill_layouts() {
                            if pill.rect.contains(px, py) {
                                match pill.id {
                                    PillId::Auto => self.enable_auto_resolution(window),
                                    PillId::P720 => {
                                        self.set_fixed_resolution(ResolutionMode::Fixed720p, 1280, 720)
                                    }
                                    PillId::P900 => {
                                        self.set_fixed_resolution(ResolutionMode::Fixed900p, 1600, 900)
                                    }
                                    PillId::P1080 => self.set_fixed_resolution(
                                        ResolutionMode::Fixed1080p,
                                        1920,
                                        1080,
                                    ),
                                    PillId::P1440 => self.set_fixed_resolution(
                                        ResolutionMode::Fixed1440p,
                                        2560,
                                        1440,
                                    ),
                                    PillId::Full => self.toggle_fullscreen(window),
                                    PillId::Grab => self.toggle_grab(window),
                                    PillId::Mute => {
                                        if let Ok(guard) = self.shared.audio.lock() {
                                            if let Some(audio) = guard.as_ref() {
                                                let muted = audio.toggle_mute();
                                                log::info!("InfiniGPU audio muted={muted}");
                                            }
                                        }
                                    }
                                    PillId::Vms => {
                                        self.release_grab(Some(window));
                                        self.release_all_keys();
                                        self.stop_flag.store(true, Ordering::Relaxed);
                                        return ViewerAction::ExitToLauncher;
                                    }
                                }
                                return ViewerAction::RequestRedraw;
                            }
                        }
                    }
                    return ViewerAction::Continue;
                }

                let btn = match button {
                    MouseButton::Left => 1,
                    MouseButton::Middle => 2,
                    MouseButton::Right => 3,
                    MouseButton::Back => 4,
                    MouseButton::Forward => 5,
                    MouseButton::Other(n) => (*n as u8).max(6),
                };
                self.send_input(InputEvent::MouseButton {
                    button: btn,
                    pressed: *state == ElementState::Pressed,
                });
                ViewerAction::Continue
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.bar_visible && self.cursor_pos.1 <= BAR_HEIGHT as f64 {
                    return ViewerAction::Continue;
                }
                // Normalize both discrete wheel lines (1 line = 120 units) and
                // Wayland high-res pixel deltas (~15 px per wheel detent = 120 units).
                let (add_x, add_y) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => ((*x as f64) * 120.0, (*y as f64) * 120.0),
                    MouseScrollDelta::PixelDelta(pos) => (pos.x * 8.0, pos.y * 8.0),
                };
                // Reset accumulator immediately on direction reversal for zero turnaround lag.
                if (add_x > 0.0 && self.scroll_accum_x < 0.0)
                    || (add_x < 0.0 && self.scroll_accum_x > 0.0)
                {
                    self.scroll_accum_x = 0.0;
                }
                if (add_y > 0.0 && self.scroll_accum_y < 0.0)
                    || (add_y < 0.0 && self.scroll_accum_y > 0.0)
                {
                    self.scroll_accum_y = 0.0;
                }
                self.scroll_accum_x += add_x;
                self.scroll_accum_y += add_y;

                let notches_x = (self.scroll_accum_x / 120.0).trunc() as i32;
                let notches_y = (self.scroll_accum_y / 120.0).trunc() as i32;
                if notches_x != 0 || notches_y != 0 {
                    self.scroll_accum_x -= (notches_x as f64) * 120.0;
                    self.scroll_accum_y -= (notches_y as f64) * 120.0;
                    let dx = (notches_x * 120).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    let dy = (notches_y * 120).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                    self.send_input(InputEvent::MouseWheel { dx, dy });
                }
                ViewerAction::Continue
            }
            WindowEvent::Focused(true) => {
                self.sync_host_clipboard();
                ViewerAction::Continue
            }
            WindowEvent::Focused(false) => {
                // Release grab and any held keys so modifiers never get stuck inside the VM.
                self.release_grab(Some(window));
                self.release_all_keys();
                ViewerAction::RequestRedraw
            }
            WindowEvent::DroppedFile(path) => {
                let path = path.clone();
                let writer = self.shared.writer.lock().ok().and_then(|g| g.clone());
                if let Some(writer) = writer {
                    let transfer_id = Arc::clone(&self.shared.transfer_id);
                    let sig = Arc::clone(&self.signal_fn);
                    let display_name = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("file")
                        .to_string();
                    sig(ViewerSignal::StatusNotice(format!(
                        "Uploading {display_name}..."
                    )));
                    let _ = thread::Builder::new()
                        .name("infinigpu-drop-upload".into())
                        .spawn(move || match upload_path(&path, None, &transfer_id, &writer) {
                            Ok(count) => {
                                log::info!(
                                    "Drag-and-drop upload finished: {} ({count} file(s))",
                                    path.display()
                                );
                                sig(ViewerSignal::StatusNotice(format!(
                                    "Uploaded {display_name}"
                                )));
                            }
                            Err(e) => {
                                log::warn!("Drag-and-drop upload failed for '{}': {e}", path.display());
                                sig(ViewerSignal::StatusNotice(format!(
                                    "Upload failed: {display_name}"
                                )));
                            }
                        });
                } else {
                    log::warn!(
                        "Dropped file '{}' ignored: not connected to host",
                        path.display()
                    );
                }
                ViewerAction::Continue
            }
            WindowEvent::KeyboardInput { event, .. } => {
                // Local viewer hotkeys (handled before forwarding to VM):
                if event.state == ElementState::Pressed && !event.repeat {
                    let ctrl_alt = self.modifiers.control_key() && self.modifiers.alt_key();
                    let ctrl_shift = self.modifiers.control_key()
                        && self.modifiers.shift_key()
                        && !self.modifiers.alt_key();
                    match event.physical_key {
                        // Ctrl+Shift+M: toggle microphone forwarding
                        PhysicalKey::Code(KeyCode::KeyM) if ctrl_shift => {
                            if let Ok(guard) = self.shared.mic.lock() {
                                if let Some(mic) = guard.as_ref() {
                                    self.mic_enabled = mic.toggle();
                                } else {
                                    self.mic_enabled = !self.mic_enabled;
                                }
                            }
                            self.apply_title(Some(window));
                            return ViewerAction::RequestRedraw;
                        }
                        // Ctrl+Shift+O: pick a local file and upload to /mnt/client-share/
                        PhysicalKey::Code(KeyCode::KeyO) if ctrl_shift => {
                            self.open_file_upload_picker(window);
                            return ViewerAction::RequestRedraw;
                        }
                        // Ctrl+Shift+U: pick a USB device to attach or detach mid-session
                        PhysicalKey::Code(KeyCode::KeyU) if ctrl_shift => {
                            self.open_usb_picker(window);
                            return ViewerAction::RequestRedraw;
                        }
                        // Ctrl+Alt+M: toggle overlay bar pin
                        PhysicalKey::Code(KeyCode::KeyM) if ctrl_alt => {
                            self.bar_pinned = !self.bar_pinned;
                            self.bar_visible = self.bar_pinned;
                            return ViewerAction::RequestRedraw;
                        }
                        // Ctrl+Alt+G: toggle keyboard grab mode
                        PhysicalKey::Code(KeyCode::KeyG) if ctrl_alt => {
                            self.toggle_grab(window);
                            return ViewerAction::RequestRedraw;
                        }
                        // Right Ctrl while grabbed: release grab cleanly
                        PhysicalKey::Code(KeyCode::ControlRight) if self.grabber.is_active() => {
                            self.release_grab(Some(window));
                            self.release_all_keys();
                            return ViewerAction::RequestRedraw;
                        }
                        // F11: toggle fullscreen (unless grabbed so VM apps can use F11)
                        PhysicalKey::Code(KeyCode::F11) if !self.grabber.is_active() => {
                            self.toggle_fullscreen(window);
                            return ViewerAction::RequestRedraw;
                        }
                        _ => {}
                    }

                    // Sync host clipboard right before forwarding Ctrl+V / Shift+Insert
                    // so the guest sees the latest text even if the host clipboard changed
                    // while this window stayed focused (e.g. via another monitor or CLI).
                    let is_paste = (self.modifiers.control_key()
                        && matches!(event.physical_key, PhysicalKey::Code(KeyCode::KeyV)))
                        || (self.modifiers.shift_key()
                            && matches!(event.physical_key, PhysicalKey::Code(KeyCode::Insert)));
                    if is_paste {
                        self.sync_host_clipboard();
                    }
                }

                if let Some(scancode) = physical_key_to_xt_scancode(event.physical_key) {
                    match event.state {
                        ElementState::Pressed => {
                            if !event.repeat && self.pressed_scancodes.insert(scancode) {
                                self.send_input(InputEvent::Key {
                                    scancode,
                                    pressed: true,
                                });
                            }
                        }
                        ElementState::Released => {
                            self.pressed_scancodes.remove(&scancode);
                            self.send_input(InputEvent::Key {
                                scancode,
                                pressed: false,
                            });
                        }
                    }
                }
                ViewerAction::Continue
            }
            _ => ViewerAction::Continue,
        }
    }

    pub fn render(&self, buffer: &mut [u32], width: u32, height: u32) {
        let dst_w = width as usize;
        let dst_h = height as usize;
        if dst_w == 0 || dst_h == 0 || buffer.len() < dst_w * dst_h {
            return;
        }

        let frame_opt = self
            .shared
            .latest_frame
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(Arc::clone);
        if let Some(frame) = frame_opt {
            let src_w = frame.width as usize;
            let src_h = frame.height as usize;
            if src_w == dst_w && src_h == dst_h && frame.bgra.len() >= buffer.len() * 4 {
                for (dst, px) in buffer.iter_mut().zip(frame.bgra.chunks_exact(4)) {
                    *dst = u32::from_le_bytes([px[0], px[1], px[2], 0]);
                }
            } else if src_w > 0 && src_h > 0 && frame.bgra.len() >= src_w * src_h * 4 {
                for y in 0..dst_h {
                    let sy = (y * src_h) / dst_h;
                    let src_row = sy * src_w;
                    let dst_row = y * dst_w;
                    for x in 0..dst_w {
                        let sx = (x * src_w) / dst_w;
                        let off = (src_row + sx) * 4;
                        buffer[dst_row + x] = u32::from_le_bytes([
                            frame.bgra[off],
                            frame.bgra[off + 1],
                            frame.bgra[off + 2],
                            0,
                        ]);
                    }
                }
            }
        } else {
            buffer.fill(0x000B_0F19);
            let msg = "Connecting to InfiniGPU stream...";
            let (tw, th) = measure_text(msg, 2);
            draw_text(
                buffer,
                dst_w,
                dst_h,
                ((dst_w as i32) - tw) / 2,
                ((dst_h as i32) - th) / 2,
                msg,
                0x0094_A3B8,
                2,
            );
        }

        if self.bar_visible {
            self.draw_overlay_bar(buffer, dst_w, dst_h);
        }
    }

    fn draw_overlay_bar(&self, buffer: &mut [u32], bw: usize, bh: usize) {
        // Dark translucent slate #111827 bar at top
        fill_rect_alpha(
            buffer,
            bw,
            bh,
            Rect::new(0, 0, bw as i32, BAR_HEIGHT),
            0x0011_1827,
            232,
        );
        // Subtle bottom border
        fill_rect_alpha(
            buffer,
            bw,
            bh,
            Rect::new(0, BAR_HEIGHT - 1, bw as i32, 1),
            0x0033_4155,
            255,
        );

        let (mx, my) = self.cursor_pos;
        for pill in self.pill_layouts() {
            let active = self.is_pill_active(pill.id);
            let hovered = pill.rect.contains(mx, my);
            let bg = if active {
                0x007C_3AED // Violet accent
            } else if hovered {
                0x0028_3548
            } else {
                0x001E_293B
            };
            let fg = if active {
                0x00FF_FFFF
            } else if pill.id == PillId::Vms {
                0x00C4_B5FD
            } else {
                0x00E2_E8F0
            };

            fill_rounded_rect(buffer, bw, bh, pill.rect, 5, bg);
            if active || hovered {
                stroke_rect(
                    buffer,
                    bw,
                    bh,
                    pill.rect,
                    if active { 0x00A7_8BFA } else { 0x0047_5569 },
                );
            }
            let (tw, th) = measure_text(pill.label, 1);
            let tx = pill.rect.x + (pill.rect.w - tw) / 2;
            let ty = pill.rect.y + (pill.rect.h - th) / 2;
            draw_text(buffer, bw, bh, tx, ty, pill.label, fg, 1);
        }

        // Right-side live FPS, RTT & stream resolution readout
        let fps = self.shared.live_fps_x10.load(Ordering::Relaxed) as f64 / 10.0;
        let rtt_us = self.shared.latest_rtt_us.load(Ordering::Relaxed);
        let (sw, sh) = self
            .shared
            .stream_size
            .lock()
            .map(|g| *g)
            .unwrap_or((0, 0));

        let rtt_str = if rtt_us > 0 {
            format!("{:.1}ms", rtt_us as f64 / 1000.0)
        } else {
            "--ms".to_string()
        };
        let stats_text = if self.grabber.is_active() {
            format!("GRABBED | {sw}x{sh} | {fps:.0} FPS | {rtt_str}")
        } else {
            format!("{sw}x{sh} | {fps:.0} FPS | {rtt_str}")
        };
        let (tw, th) = measure_text(&stats_text, 1);
        let sx = (bw as i32) - tw - 12;
        if sx > 380 {
            let sy = (BAR_HEIGHT - th) / 2;
            let color = if self.grabber.is_active() {
                0x00A7_8BFA
            } else {
                0x0094_A3B8
            };
            draw_text(buffer, bw, bh, sx, sy, &stats_text, color, 1);
        }
    }

    pub fn stop_and_join(mut self) -> SessionReport {
        self.grabber.release(None);
        self.stop_flag.store(true, Ordering::Relaxed);
        self.input_tx = None;
        self.usb_cmd_tx = None;
        if let Some(h) = self.input_handle.take() {
            let _ = h.join();
        }
        if let Some(h) = self.worker_handle.take() {
            match h.join() {
                Ok(report) => return report,
                Err(_) => {
                    log::error!("network worker thread panicked");
                }
            }
        }
        let metrics = self
            .shared
            .metrics
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        SessionReport::from_session(
            String::new(),
            "gui",
            String::new(),
            None,
            &metrics,
            None,
            Some("viewer terminated".to_string()),
        )
    }
}

impl Drop for ViewerController {
    fn drop(&mut self) {
        self.grabber.release(None);
        self.stop_flag.store(true, Ordering::Relaxed);
        self.input_tx = None;
        self.usb_cmd_tx = None;
    }
}

fn send_input_now(shared: &SharedGuiState, ev: &InputEvent) {
    let writer = shared.writer.lock().ok().and_then(|g| g.clone());
    if let Some(w) = writer {
        if w.send_input(ev).is_ok() {
            if let Ok(mut m) = shared.metrics.lock() {
                m.input_events_sent += 1;
            }
        }
    }
}

pub(crate) fn input_sender_worker(
    rx: mpsc::Receiver<InputEvent>,
    shared: Arc<SharedGuiState>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut pending: Option<InputEvent> = None;
    let mut deferred_move: Option<(i32, i32, bool)> = None;
    let mut last_sent_abs: Option<(i32, i32)> = None;
    let mut last_move_sent_at = Instant::now() - Duration::from_secs(1);

    let adaptive_interval = |x: i32, y: i32, absolute: bool, last: Option<(i32, i32)>| -> Duration {
        let dist = if absolute {
            match last {
                Some((lx, ly)) => (x - lx).abs() + (y - ly).abs(),
                None => i32::MAX,
            }
        } else {
            x.abs() + y.abs()
        };
        if !absolute || dist >= 4 {
            Duration::from_micros(1_000) // Gaming / relative / normal motion: up to 1000 Hz
        } else {
            Duration::from_micros(2_000) // Micro adjustment: up to 500 Hz
        }
    };

    while !stop_flag.load(Ordering::Relaxed) {
        let wait_dur = if let Some((dx, dy, abs)) = deferred_move {
            let min_iv = adaptive_interval(dx, dy, abs, last_sent_abs);
            min_iv.saturating_sub(last_move_sent_at.elapsed())
        } else {
            Duration::from_millis(50)
        };

        let first = match pending.take() {
            Some(ev) => ev,
            None => match rx.recv_timeout(wait_dur) {
                Ok(ev) => ev,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some((x, y, absolute)) = deferred_move.take() {
                        if !absolute || last_sent_abs != Some((x, y)) {
                            send_input_now(&shared, &InputEvent::MouseMove { x, y, absolute });
                            if absolute {
                                last_sent_abs = Some((x, y));
                            }
                            last_move_sent_at = Instant::now();
                        }
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            },
        };

        // Coalesce consecutive MouseMove or MouseWheel events so high-polling-rate
        // mice and fast wheel flicks never back up TCP or QEMU's input queue.
        match first {
            InputEvent::MouseMove {
                mut x,
                mut y,
                mut absolute,
            } => {
                while let Ok(next) = rx.try_recv() {
                    if let InputEvent::MouseMove {
                        x: nx,
                        y: ny,
                        absolute: nabs,
                    } = next
                    {
                        if nabs {
                            x = nx;
                            y = ny;
                            absolute = true;
                        } else if !absolute {
                            x = x.saturating_add(nx);
                            y = y.saturating_add(ny);
                        } else {
                            x = nx;
                            y = ny;
                            absolute = false;
                        }
                    } else {
                        pending = Some(next);
                        break;
                    }
                }
                if absolute && last_sent_abs == Some((x, y)) {
                    continue;
                }
                let min_iv = adaptive_interval(x, y, absolute, last_sent_abs);
                if last_move_sent_at.elapsed() >= min_iv || pending.is_some() {
                    deferred_move = None;
                    send_input_now(&shared, &InputEvent::MouseMove { x, y, absolute });
                    if absolute {
                        last_sent_abs = Some((x, y));
                    }
                    last_move_sent_at = Instant::now();
                } else {
                    deferred_move = Some((x, y, absolute));
                }
            }
            InputEvent::MouseWheel { mut dx, mut dy } => {
                // Flush latest pointer coordinate first so scroll targets the exact cursor position.
                if let Some((mx, my, mabs)) = deferred_move.take() {
                    if !mabs || last_sent_abs != Some((mx, my)) {
                        send_input_now(
                            &shared,
                            &InputEvent::MouseMove {
                                x: mx,
                                y: my,
                                absolute: mabs,
                            },
                        );
                        if mabs {
                            last_sent_abs = Some((mx, my));
                        }
                        last_move_sent_at = Instant::now();
                    }
                }
                while let Ok(next) = rx.try_recv() {
                    if let InputEvent::MouseWheel { dx: ndx, dy: ndy } = next {
                        dx = dx.saturating_add(ndx);
                        dy = dy.saturating_add(ndy);
                    } else {
                        pending = Some(next);
                        break;
                    }
                }
                send_input_now(&shared, &InputEvent::MouseWheel { dx, dy });
            }
            other => {
                // Flush latest pointer coordinate before clicks/keys so clicks never land stale.
                if let Some((mx, my, mabs)) = deferred_move.take() {
                    if !mabs || last_sent_abs != Some((mx, my)) {
                        send_input_now(
                            &shared,
                            &InputEvent::MouseMove {
                                x: mx,
                                y: my,
                                absolute: mabs,
                            },
                        );
                        if mabs {
                            last_sent_abs = Some((mx, my));
                        }
                        last_move_sent_at = Instant::now();
                    }
                }
                send_input_now(&shared, &other);
            }
        }
    }
}

struct StandaloneGuiApp {
    window: Option<Arc<Window>>,
    surface: Option<Surface<Arc<Window>, Arc<Window>>>,
    last_surface_size: (u32, u32),
    viewer: ViewerController,
    initial_width: u32,
    initial_height: u32,
}

impl StandaloneGuiApp {
    fn redraw(&mut self) {
        let (Some(window), Some(surface)) = (self.window.as_ref(), self.surface.as_mut()) else {
            return;
        };
        let size = window.inner_size();
        let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) else {
            return;
        };
        let dims = (size.width, size.height);
        if dims != self.last_surface_size {
            if surface.resize(w, h).is_err() {
                return;
            }
            self.last_surface_size = dims;
        }
        let Ok(mut buffer) = surface.buffer_mut() else {
            return;
        };
        self.viewer.render(&mut buffer, size.width, size.height);
        let _ = buffer.present();
    }
}

impl ApplicationHandler<ViewerSignal> for StandaloneGuiApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(self.viewer.current_title())
            .with_inner_size(LogicalSize::new(self.initial_width, self.initial_height));
        match event_loop.create_window(attrs) {
            Ok(win) => {
                let win = Arc::new(win);
                match Context::new(Arc::clone(&win))
                    .and_then(|ctx| Surface::new(&ctx, Arc::clone(&win)))
                {
                    Ok(surface) => {
                        self.window = Some(win);
                        self.surface = Some(surface);
                    }
                    Err(e) => {
                        log::error!("failed to initialize softbuffer surface: {e}");
                        self.viewer.stop_flag.store(true, Ordering::Relaxed);
                        event_loop.exit();
                    }
                }
            }
            Err(e) => {
                log::error!("failed to create window: {e}");
                self.viewer.stop_flag.store(true, Ordering::Relaxed);
                event_loop.exit();
            }
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: ViewerSignal) {
        let win_ref = self.window.as_deref();
        match self.viewer.handle_signal(event, event_loop, win_ref) {
            ViewerAction::RequestRedraw => {
                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            ViewerAction::ExitClosed | ViewerAction::ExitToLauncher => {
                event_loop.exit();
            }
            ViewerAction::Continue => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(deadline) = self.viewer.about_to_wait() {
            event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if matches!(event, WindowEvent::RedrawRequested) {
            self.redraw();
            return;
        }
        let Some(win) = self.window.clone() else {
            return;
        };
        match self.viewer.handle_window_event(&event, &win) {
            ViewerAction::RequestRedraw => win.request_redraw(),
            ViewerAction::ExitClosed | ViewerAction::ExitToLauncher => event_loop.exit(),
            ViewerAction::Continue => {}
        }
    }
}

/// Maps `winit::keyboard::PhysicalKey` to standard PC AT/XT Set 1 scancodes.
/// Extended `0xE0`-prefixed keys are encoded with bit 7 set (`0x80 | code`),
/// matching QEMU's Extended Key Event (`-258`) RFB specification.
fn physical_key_to_xt_scancode(key: PhysicalKey) -> Option<u32> {
    match key {
        PhysicalKey::Code(code) => {
            let sc: u32 = match code {
                // Row 0: Escape + Function keys
                KeyCode::Escape => 0x01,
                KeyCode::F1 => 0x3B,
                KeyCode::F2 => 0x3C,
                KeyCode::F3 => 0x3D,
                KeyCode::F4 => 0x3E,
                KeyCode::F5 => 0x3F,
                KeyCode::F6 => 0x40,
                KeyCode::F7 => 0x41,
                KeyCode::F8 => 0x42,
                KeyCode::F9 => 0x43,
                KeyCode::F10 => 0x44,
                KeyCode::F11 => 0x57,
                KeyCode::F12 => 0x58,

                // Row 1: Number row
                KeyCode::Backquote => 0x29,
                KeyCode::Digit1 => 0x02,
                KeyCode::Digit2 => 0x03,
                KeyCode::Digit3 => 0x04,
                KeyCode::Digit4 => 0x05,
                KeyCode::Digit5 => 0x06,
                KeyCode::Digit6 => 0x07,
                KeyCode::Digit7 => 0x08,
                KeyCode::Digit8 => 0x09,
                KeyCode::Digit9 => 0x0A,
                KeyCode::Digit0 => 0x0B,
                KeyCode::Minus => 0x0C,
                KeyCode::Equal => 0x0D,
                KeyCode::Backspace => 0x0E,

                // Row 2: Top alpha row
                KeyCode::Tab => 0x0F,
                KeyCode::KeyQ => 0x10,
                KeyCode::KeyW => 0x11,
                KeyCode::KeyE => 0x12,
                KeyCode::KeyR => 0x13,
                KeyCode::KeyT => 0x14,
                KeyCode::KeyY => 0x15,
                KeyCode::KeyU => 0x16,
                KeyCode::KeyI => 0x17,
                KeyCode::KeyO => 0x18,
                KeyCode::KeyP => 0x19,
                KeyCode::BracketLeft => 0x1A,
                KeyCode::BracketRight => 0x1B,
                KeyCode::Backslash => 0x2B,

                // Row 3: Home alpha row
                KeyCode::CapsLock => 0x3A,
                KeyCode::KeyA => 0x1E,
                KeyCode::KeyS => 0x1F,
                KeyCode::KeyD => 0x20,
                KeyCode::KeyF => 0x21,
                KeyCode::KeyG => 0x22,
                KeyCode::KeyH => 0x23,
                KeyCode::KeyJ => 0x24,
                KeyCode::KeyK => 0x25,
                KeyCode::KeyL => 0x26,
                KeyCode::Semicolon => 0x27,
                KeyCode::Quote => 0x28,
                KeyCode::Enter => 0x1C,

                // Row 4: Bottom alpha row
                KeyCode::ShiftLeft => 0x2A,
                KeyCode::IntlBackslash => 0x56,
                KeyCode::KeyZ => 0x2C,
                KeyCode::KeyX => 0x2D,
                KeyCode::KeyC => 0x2E,
                KeyCode::KeyV => 0x2F,
                KeyCode::KeyB => 0x30,
                KeyCode::KeyN => 0x31,
                KeyCode::KeyM => 0x32,
                KeyCode::Comma => 0x33,
                KeyCode::Period => 0x34,
                KeyCode::Slash => 0x35,
                KeyCode::ShiftRight => 0x36,

                // Row 5: Modifiers & Space
                KeyCode::ControlLeft => 0x1D,
                KeyCode::SuperLeft => 0xDB,   // 0x80 | 0x5B
                KeyCode::AltLeft => 0x38,
                KeyCode::Space => 0x39,
                KeyCode::AltRight => 0xB8,    // 0x80 | 0x38
                KeyCode::SuperRight => 0xDC,  // 0x80 | 0x5C
                KeyCode::ContextMenu => 0xDD, // 0x80 | 0x5D
                KeyCode::ControlRight => 0x9D, // 0x80 | 0x1D

                // System & Navigation (extended 0xE0 -> 0x80 | code)
                KeyCode::PrintScreen => 0xB7, // 0x80 | 0x37
                KeyCode::ScrollLock => 0x46,
                KeyCode::Pause => 0xC5,       // 0x80 | 0x45
                KeyCode::Insert => 0xD2,      // 0x80 | 0x52
                KeyCode::Home => 0xC7,        // 0x80 | 0x47
                KeyCode::PageUp => 0xC9,      // 0x80 | 0x49
                KeyCode::Delete => 0xD3,      // 0x80 | 0x53
                KeyCode::End => 0xCF,         // 0x80 | 0x4F
                KeyCode::PageDown => 0xD1,    // 0x80 | 0x51
                KeyCode::ArrowUp => 0xC8,     // 0x80 | 0x48
                KeyCode::ArrowLeft => 0xCB,   // 0x80 | 0x4B
                KeyCode::ArrowDown => 0xD0,   // 0x80 | 0x50
                KeyCode::ArrowRight => 0xCD,  // 0x80 | 0x4D

                // Numpad
                KeyCode::NumLock => 0x45,
                KeyCode::NumpadDivide => 0xB5, // 0x80 | 0x35
                KeyCode::NumpadMultiply => 0x37,
                KeyCode::NumpadSubtract => 0x4A,
                KeyCode::Numpad7 => 0x47,
                KeyCode::Numpad8 => 0x48,
                KeyCode::Numpad9 => 0x49,
                KeyCode::NumpadAdd => 0x4E,
                KeyCode::Numpad4 => 0x4B,
                KeyCode::Numpad5 => 0x4C,
                KeyCode::Numpad6 => 0x4D,
                KeyCode::Numpad1 => 0x4F,
                KeyCode::Numpad2 => 0x50,
                KeyCode::Numpad3 => 0x51,
                KeyCode::NumpadEnter => 0x9C, // 0x80 | 0x1C
                KeyCode::Numpad0 => 0x52,
                KeyCode::NumpadDecimal => 0x53,

                _ => return None,
            };
            Some(sc)
        }
        PhysicalKey::Unidentified(native) => match native {
            winit::keyboard::NativeKeyCode::Unidentified => None,
            winit::keyboard::NativeKeyCode::Windows(c) => Some(c as u32),
            winit::keyboard::NativeKeyCode::MacOS(c) => Some(c as u32),
            winit::keyboard::NativeKeyCode::Xkb(c) => Some(c),
            winit::keyboard::NativeKeyCode::Android(c) => Some(c),
        },
    }
}

fn sync_active_usb(
    shared: &SharedGuiState,
    active_slots: &[Option<(u16, u16, String)>; MAX_USB_SLOTS],
) {
    if let Ok(mut guard) = shared.active_usb.lock() {
        guard.clear();
        for (idx, entry) in active_slots.iter().enumerate() {
            if let Some((vid, pid, label)) = entry {
                guard.push((idx as u8, *vid, *pid, label.clone()));
            }
        }
    }
}

pub(crate) fn network_worker(
    cfg: ClientConfig,
    shared: Arc<SharedGuiState>,
    stop_flag: Arc<AtomicBool>,
    signal_fn: Arc<dyn Fn(ViewerSignal) + Send + Sync>,
    usb_cmd_rx: mpsc::Receiver<UsbCommand>,
) -> SessionReport {
    let mut decoder = FrameDecoder::new();
    let frame_times = Arc::new(Mutex::new(VecDeque::<Instant>::with_capacity(128)));

    // Push decoded frames directly into SharedGuiState and wake UI immediately.
    let cb_shared = Arc::clone(&shared);
    let cb_sig = Arc::clone(&signal_fn);
    let cb_times = Arc::clone(&frame_times);
    decoder.set_frame_callback(Arc::new(move |decoded| {
        let frame = Arc::new(decoded);
        *cb_shared
            .latest_frame
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(frame);
        if let Ok(mut times) = cb_times.lock() {
            let now = Instant::now();
            times.push_back(now);
            let cutoff = now - Duration::from_secs(1);
            while times.front().is_some_and(|&t| t < cutoff) {
                times.pop_front();
            }
            cb_shared
                .live_fps_x10
                .store((times.len() as u32) * 10, Ordering::Relaxed);
        }
        cb_sig(ViewerSignal::FrameReady);
    }));

    let mut last_ack: Option<AuthAck> = None;
    let mut compute_report: Option<ComputeVerifyReport> = None;
    let mut final_error: Option<String> = None;
    let mut backoff_ms: u64 = 250;
    let ping_interval = Duration::from_millis(cfg.ping_interval_ms);
    let mut initial_uploads_done = false;

    'outer: while !stop_flag.load(Ordering::Relaxed) {
        let mut conn = match ClientConnection::connect(&cfg) {
            Ok(c) => {
                backoff_ms = 250;
                c
            }
            Err(e) => {
                if cfg.auto_reconnect && e.is_transient() && !stop_flag.load(Ordering::Relaxed) {
                    log::warn!("connect failed ({e}); retrying in {backoff_ms} ms");
                    if let Ok(mut m) = shared.metrics.lock() {
                        m.reconnects += 1;
                    }
                    signal_fn(ViewerSignal::UpdateTitle(format!(
                        "InfiniGPU - Reconnecting to {}...",
                        cfg.endpoint()
                    )));
                    thread::sleep(Duration::from_millis(backoff_ms));
                    backoff_ms = (backoff_ms * 2).min(5000);
                    continue 'outer;
                }
                final_error = Some(e.to_string());
                break 'outer;
            }
        };

        let ack = conn.ack.clone();
        last_ack = Some(ack.clone());
        if let Ok(mut sz) = shared.stream_size.lock() {
            *sz = (ack.width, ack.height);
        }
        if let Ok(mut w) = shared.writer.lock() {
            *w = Some(conn.writer.clone());
        }
        if let Ok(mut a) = shared.audio.lock() {
            *a = Some(conn.audio.clone());
        }

        // Start microphone capture (active immediately if --mic was passed, or toggled via Ctrl+Shift+M).
        let mic_capture = AudioCapture::start(cfg.mic_enabled, conn.writer.clone());
        if let Ok(mut m) = shared.mic.lock() {
            *m = Some(Arc::clone(&mic_capture));
        }

        // Attach any CLI/launcher-requested USB devices (up to MAX_USB_SLOTS).
        let mut usb_mgr = UsbRedirManager::new();
        let mut active_usb_slots: [Option<(u16, u16, String)>; MAX_USB_SLOTS] = Default::default();
        for (idx, &(vid, pid)) in cfg.usb_devices.iter().take(MAX_USB_SLOTS).enumerate() {
            match usb_mgr.attach(idx as u8, vid, pid, conn.writer.clone()) {
                Ok(label) => {
                    log::info!("Redirecting USB {vid:04x}:{pid:04x} ({label}) on slot {idx}");
                    active_usb_slots[idx] = Some((vid, pid, label));
                }
                Err(e) => {
                    log::warn!("Failed to redirect USB {vid:04x}:{pid:04x} on slot {idx}: {e}");
                }
            }
        }
        sync_active_usb(&shared, &active_usb_slots);
        if cfg.usb_devices.len() > MAX_USB_SLOTS {
            log::warn!(
                "Only the first {MAX_USB_SLOTS} --usb devices are redirected ({} requested)",
                cfg.usb_devices.len()
            );
        }

        // Upload any CLI-requested files/folders (--upload PATH) once on first connect.
        if !initial_uploads_done && !cfg.upload_paths.is_empty() {
            initial_uploads_done = true;
            let paths = cfg.upload_paths.clone();
            let writer = conn.writer.clone();
            let transfer_id = Arc::clone(&shared.transfer_id);
            let sig = Arc::clone(&signal_fn);
            let _ = thread::Builder::new()
                .name("infinigpu-cli-upload".into())
                .spawn(move || {
                    let mut total_files = 0usize;
                    for p in &paths {
                        match upload_path(p, None, &transfer_id, &writer) {
                            Ok(n) => total_files += n,
                            Err(e) => log::warn!("--upload '{}' failed: {e}", p.display()),
                        }
                    }
                    if total_files > 0 {
                        sig(ViewerSignal::StatusNotice(format!(
                            "Uploaded {total_files} file(s)"
                        )));
                    }
                });
        }

        // Start continuous directory sync (--share-dir DIR) if configured.
        let _dir_watcher = cfg.share_dir.as_ref().map(|dir| {
            DirShareWatcher::start(
                dir.clone(),
                Arc::clone(&shared.transfer_id),
                conn.writer.clone(),
            )
        });

        signal_fn(ViewerSignal::UpdateTitle(format!(
            "InfiniGPU - {} ({:?} {}x{}@{}fps)",
            ack.gpu_name, ack.codec, ack.width, ack.height, ack.fps
        )));
        signal_fn(ViewerSignal::StatusNotice(
            "Shortcuts: Ctrl+Shift+M Mic · Ctrl+Shift+U USB · Ctrl+Shift+O Upload · Drag&Drop"
                .to_string(),
        ));

        if cfg.verify_compute && compute_report.is_none() {
            let mut local_metrics = shared
                .metrics
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            let cv = run_compute_verification(&conn, &mut local_metrics, cfg.preferred_gpu);
            *shared.metrics.lock().unwrap_or_else(|p| p.into_inner()) = local_metrics;
            compute_report = Some(cv);
        }

        if conn.writer.send_ping().is_ok() {
            if let Ok(mut m) = shared.metrics.lock() {
                m.pings_sent += 1;
            }
        }
        let mut last_ping = Instant::now();

        loop {
            if stop_flag.load(Ordering::Relaxed) {
                conn.close();
                break 'outer;
            }

            // Process any interactive mid-session USB attach/detach requests (Ctrl+Shift+U).
            while let Ok(cmd) = usb_cmd_rx.try_recv() {
                match cmd {
                    UsbCommand::Attach { vid, pid } => {
                        let already_attached = active_usb_slots
                            .iter()
                            .flatten()
                            .any(|(v, p, _)| *v == vid && *p == pid);
                        if already_attached {
                            signal_fn(ViewerSignal::StatusNotice(format!(
                                "USB {vid:04x}:{pid:04x} already attached"
                            )));
                        } else if let Some(slot_idx) =
                            active_usb_slots.iter().position(|s| s.is_none())
                        {
                            match usb_mgr.attach(slot_idx as u8, vid, pid, conn.writer.clone()) {
                                Ok(label) => {
                                    log::info!(
                                        "Attached USB {vid:04x}:{pid:04x} ({label}) mid-session on slot {slot_idx}"
                                    );
                                    active_usb_slots[slot_idx] = Some((vid, pid, label.clone()));
                                    sync_active_usb(&shared, &active_usb_slots);
                                    signal_fn(ViewerSignal::StatusNotice(format!(
                                        "USB attached: {label} (slot {slot_idx})"
                                    )));
                                }
                                Err(e) => {
                                    log::warn!(
                                        "Mid-session USB attach failed for {vid:04x}:{pid:04x}: {e}"
                                    );
                                    signal_fn(ViewerSignal::StatusNotice(format!(
                                        "USB attach failed: {e}"
                                    )));
                                }
                            }
                        } else {
                            signal_fn(ViewerSignal::StatusNotice(format!(
                                "All {MAX_USB_SLOTS} USB slots in use — detach one first"
                            )));
                        }
                    }
                    UsbCommand::DetachSlot(slot) => {
                        usb_mgr.detach(slot);
                        if (slot as usize) < MAX_USB_SLOTS {
                            active_usb_slots[slot as usize] = None;
                        }
                        sync_active_usb(&shared, &active_usb_slots);
                        log::info!("Detached USB device on slot {slot} mid-session");
                        signal_fn(ViewerSignal::StatusNotice(format!(
                            "USB detached (slot {slot})"
                        )));
                    }
                    UsbCommand::DetachAll => {
                        usb_mgr.detach_all();
                        active_usb_slots = Default::default();
                        sync_active_usb(&shared, &active_usb_slots);
                        log::info!("Detached all active USB devices mid-session");
                        signal_fn(ViewerSignal::StatusNotice(
                            "All USB devices detached".to_string(),
                        ));
                    }
                }
            }

            if last_ping.elapsed() >= ping_interval {
                if conn.writer.send_ping().is_ok() {
                    if let Ok(mut m) = shared.metrics.lock() {
                        m.pings_sent += 1;
                    }
                }
                last_ping = Instant::now();
            }

            match conn.rx.recv_timeout(Duration::from_millis(50)) {
                Ok(ServerEvent::VideoFrame(pkt)) => {
                    let valid = validate_video_packet(&pkt).is_ok();
                    let frames_now = {
                        let mut m = shared.metrics.lock().unwrap_or_else(|p| p.into_inner());
                        m.record_frame(&pkt, valid);
                        m.frames_received
                    };
                    if let Ok(mut sz) = shared.stream_size.lock() {
                        *sz = (pkt.width, pkt.height);
                    }
                    let _ = decoder.decode(&pkt);
                    if let Some(limit) = cfg.target_frames {
                        if frames_now >= limit {
                            conn.close();
                            break 'outer;
                        }
                    }
                }
                Ok(ServerEvent::CursorShape(pkt)) => {
                    signal_fn(ViewerSignal::CursorShape(pkt));
                }
                Ok(ServerEvent::ClipboardUpdate(text)) => {
                    shared.clipboard.apply_from_guest(text);
                }
                Ok(ServerEvent::FileTransferAck(ack)) => {
                    if ack.ok {
                        log::info!(
                            "File transfer #{} completed: {} ({})",
                            ack.transfer_id,
                            ack.guest_path.as_deref().unwrap_or("/mnt/client-share"),
                            ack.message
                        );
                        let short = ack
                            .guest_path
                            .as_deref()
                            .and_then(|p| p.rsplit('/').next())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("file");
                        let guest_path = ack
                            .guest_path
                            .clone()
                            .unwrap_or_else(|| "/mnt/client-share".to_string());
                        signal_fn(ViewerSignal::FileUploaded(guest_path));
                        signal_fn(ViewerSignal::StatusNotice(format!("Uploaded {short}")));
                    } else {
                        log::warn!(
                            "File transfer #{} failed: {}",
                            ack.transfer_id,
                            ack.message
                        );
                        signal_fn(ViewerSignal::StatusNotice(format!(
                            "Upload error: {}",
                            ack.message
                        )));
                    }
                }
                Ok(ServerEvent::UsbRedirControl(ctrl)) => {
                    log::info!(
                        "USB redir control from host: slot={} action={:?} vid={:?} pid={:?} label={:?}",
                        ctrl.slot,
                        ctrl.action,
                        ctrl.vendor_id,
                        ctrl.product_id,
                        ctrl.label
                    );
                }
                Ok(ServerEvent::UsbRedirData { slot, data }) => {
                    usb_mgr.handle_host_data(slot, &data);
                }
                Ok(ServerEvent::Pong { pong, received_us }) => {
                    let rtt = received_us.saturating_sub(pong.client_ts_us);
                    shared.latest_rtt_us.store(rtt, Ordering::Relaxed);
                    if let Ok(mut m) = shared.metrics.lock() {
                        m.record_rtt(rtt);
                    }
                }
                Ok(ServerEvent::GpuRpcResponse(_)) => {}
                Ok(ServerEvent::Disconnected(reason)) => {
                    if let Ok(mut w) = shared.writer.lock() {
                        *w = None;
                    }
                    if stop_flag.load(Ordering::Relaxed) {
                        break 'outer;
                    }
                    if cfg.auto_reconnect {
                        log::warn!("disconnected ({reason}); reconnecting in {backoff_ms} ms");
                        if let Ok(mut m) = shared.metrics.lock() {
                            m.reconnects += 1;
                        }
                        thread::sleep(Duration::from_millis(backoff_ms));
                        backoff_ms = (backoff_ms * 2).min(5000);
                        continue 'outer;
                    }
                    final_error = Some(format!("disconnected: {reason}"));
                    break 'outer;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if !stop_flag.load(Ordering::Relaxed) && !cfg.auto_reconnect {
                        final_error = Some("connection closed".to_string());
                    }
                    break 'outer;
                }
            }
        }
    }

    if let Ok(mut w) = shared.writer.lock() {
        *w = None;
    }
    if let Ok(mut a) = shared.audio.lock() {
        *a = None;
    }
    if let Ok(mut m) = shared.mic.lock() {
        *m = None;
    }
    if let Ok(mut u) = shared.active_usb.lock() {
        u.clear();
    }
    signal_fn(ViewerSignal::SessionFinished);

    let metrics = shared
        .metrics
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    SessionReport::from_session(
        cfg.endpoint(),
        "gui",
        cfg.vm_id,
        last_ack.as_ref(),
        &metrics,
        compute_report,
        final_error,
    )
}

pub fn run_gui(cfg: ClientConfig) -> Result<SessionReport, String> {
    let event_loop = EventLoop::<ViewerSignal>::with_user_event()
        .build()
        .map_err(|e| format!("failed to create GUI event loop (is a display available?): {e}"))?;

    let proxy = event_loop.create_proxy();
    let signal_fn: Arc<dyn Fn(ViewerSignal) + Send + Sync> = Arc::new(move |sig| {
        let _ = proxy.send_event(sig);
    });

    let init_w = cfg.width.unwrap_or(1280) as u32;
    let init_h = cfg.height.unwrap_or(720) as u32;
    let viewer = ViewerController::start(cfg, false, signal_fn)?;

    let mut app = StandaloneGuiApp {
        window: None,
        surface: None,
        last_surface_size: (0, 0),
        viewer,
        initial_width: init_w,
        initial_height: init_h,
    };

    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("GUI event loop error: {e}"))?;

    Ok(app.viewer.stop_and_join())
}
