use crate::audio::{list_input_devices, list_output_devices};
use crate::cli::ClientConfig;
use crate::config::{load_saved_config, update_saved_config, SavedDisplayResolution};
use crate::decoder::DecodedFrame;
use crate::files::{
    upload_path_with_progress, DirShareEvent, DirShareWatcher, UploadProgress, FOLDER_TOO_LARGE_MSG,
};
use crate::grab::KeyboardGrabber;
use crate::session::{
    clamp_even_dimensions, format_live_bitrate, format_status_notice, input_sender_worker,
    network_worker, SharedGuiState, UsbCommand, ViewerSignal,
};
use crate::stats::SessionReport;
use crate::usb::{list_usb_devices, UsbDeviceInfo};
use gpui::{
    div, img, prelude::*, px, rgb, rgba, size, App, Bounds, Context, CursorStyle, ExternalPaths,
    FocusHandle, KeyDownEvent, KeyUpEvent, Modifiers, ModifiersChangedEvent, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, NavigationDirection, ObjectFit,
    PathPromptOptions, RenderImage, ScrollDelta, ScrollEvent, SharedString, Subscription,
    TitlebarOptions, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use image::{Frame as ImageFrame, RgbaImage};
use infinigpu_proto::{CursorShapePacket, InputEvent, MAX_USB_SLOTS};
use smallvec::smallvec;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::task::{Context as TaskContext, Poll, Waker};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Configuration for the GPUI interactive viewer window.
pub type ViewerConfig = ClientConfig;

#[cfg(test)]
use crate::session::LIBUSB_ACCESS_FRIENDLY_MSG;
const BG_APP: u32 = 0x0c0e14;
const BG_SURFACE: u32 = 0x141722;
const BG_ELEVATED: u32 = 0x1c2030;
const BG_HOVER: u32 = 0x23283b;
const BORDER_SUBTLE: u32 = 0x262b3d;
const ACCENT_PURPLE: u32 = 0x7c3aed;
const ACCENT_PURPLE_HOVER: u32 = 0x6d28d9;
const ACCENT_EMERALD: u32 = 0x10b981;
const ACCENT_EMERALD_DARK: u32 = 0x064e3b;
const ACCENT_RED: u32 = 0xef4444;
const ACCENT_RED_DARK: u32 = 0x450a0a;
const ACCENT_AMBER: u32 = 0xf59e0b;
const TEXT_PRIMARY: u32 = 0xf1f5f9;
const TEXT_SECONDARY: u32 = 0x94a3b8;
const TEXT_MUTED: u32 = 0x64748b;

const TOP_BAR_HEIGHT: f32 = 38.0;
const AUTO_HIDE_DELAY: Duration = Duration::from_secs(3);
const BAR_REVEAL_ZONE_Y: f32 = 8.0;
const BAR_HOVER_ZONE_Y: f32 = 56.0;
const TOAST_DURATION: Duration = Duration::from_secs(4);
const RESIZE_DEBOUNCE: Duration = Duration::from_millis(220);
const MAX_RECENT_UPLOADS: usize = 12;
const RESOLUTION_PRESETS: &[(&str, u16, u16)] = &[
    ("1280 × 720 (HD)", 1280, 720),
    ("1600 × 900", 1600, 900),
    ("1920 × 1080 (Full HD)", 1920, 1080),
    ("2560 × 1440 (QHD)", 2560, 1440),
    ("3840 × 2160 (4K UHD)", 3840, 2160),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActivePopover {
    None,
    Usb,
    Audio,
    Files,
    Display,
    Power,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PowerConfirm {
    None,
    Restart,
    PowerOff,
}

#[derive(Debug, Clone)]
enum UiBgEvent {
    UsbDevicesScanned(Vec<UsbDeviceInfo>),
    AudioDevicesScanned {
        outputs: Vec<String>,
        inputs: Vec<String>,
    },
    DirShareStatus(DirShareEvent),
    FileUploadedLocal(String),
    UploadProgress(UploadProgress),
    UploadFinished {
        cancel: Arc<AtomicBool>,
        toast: Option<String>,
    },
    PowerActionFinished {
        action: &'static str,
        result: Result<(), String>,
    },
    ReleaseGrab,
}

/// Lightweight single-consumer async wakeup primitive (zero extra crate deps).
/// Wakes GPUI's foreground task immediately when a video frame or background event arrives.
struct AsyncNotify {
    notified: AtomicBool,
    waker: Mutex<Option<Waker>>,
}

impl AsyncNotify {
    fn new() -> Self {
        Self {
            notified: AtomicBool::new(false),
            waker: Mutex::new(None),
        }
    }

    fn notify(&self) {
        self.notified.store(true, Ordering::Release);
        if let Ok(mut guard) = self.waker.lock() {
            if let Some(w) = guard.take() {
                drop(guard);
                w.wake();
            }
        }
    }

    fn notified(self: &Arc<Self>) -> AsyncNotified {
        AsyncNotified {
            inner: Arc::clone(self),
        }
    }
}

struct AsyncNotified {
    inner: Arc<AsyncNotify>,
}

impl Future for AsyncNotified {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<()> {
        if self.inner.notified.swap(false, Ordering::AcqRel) {
            return Poll::Ready(());
        }
        if let Ok(mut guard) = self.inner.waker.lock() {
            *guard = Some(cx.waker().clone());
        }
        // Re-check after registering the waker to avoid a lost-wakeup race.
        if self.inner.notified.swap(false, Ordering::AcqRel) {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }
}

async fn race_unit(a: impl Future<Output = ()>, b: impl Future<Output = ()>) {
    let mut a = std::pin::pin!(a);
    let mut b = std::pin::pin!(b);
    std::future::poll_fn(|cx| {
        if a.as_mut().poll(cx).is_ready() || b.as_mut().poll(cx).is_ready() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
}

#[derive(Clone)]
struct UiBgSender {
    tx: mpsc::Sender<UiBgEvent>,
    wakeup: Arc<AsyncNotify>,
}

impl UiBgSender {
    fn send(&self, ev: UiBgEvent) -> Result<(), mpsc::SendError<UiBgEvent>> {
        let res = self.tx.send(ev);
        if res.is_ok() {
            self.wakeup.notify();
        }
        res
    }
}

/// Moves a `DecodedFrame`'s packed opaque `BGRA8` buffer directly into a GPUI `RenderImage`
/// with zero pixel conversion or allocation.
fn decoded_frame_to_render_image(frame: DecodedFrame) -> Option<Arc<RenderImage>> {
    if frame.width == 0 || frame.height == 0 {
        return None;
    }
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)?
        .checked_mul(4)?;
    if frame.bgra.len() < expected {
        return None;
    }
    let mut bgra = frame.bgra;
    bgra.truncate(expected);
    let img_buf = RgbaImage::from_raw(frame.width, frame.height, bgra)?;
    let img_frame = ImageFrame::new(img_buf);
    Some(Arc::new(RenderImage::new(smallvec![img_frame])))
}

/// Maps a GPUI key name (lowercase) to a PC AT/XT Set 1 scancode
/// (extended `0xE0` keys encoded with bit 7 set, matching `gui.rs`).
pub(crate) fn gpui_key_to_xt_scancode(key: &str) -> Option<u32> {
    let sc: u32 = match key {
        // Escape + Function keys
        "escape" => 0x01,
        "f1" => 0x3B,
        "f2" => 0x3C,
        "f3" => 0x3D,
        "f4" => 0x3E,
        "f5" => 0x3F,
        "f6" => 0x40,
        "f7" => 0x41,
        "f8" => 0x42,
        "f9" => 0x43,
        "f10" => 0x44,
        "f11" => 0x57,
        "f12" => 0x58,
        "f13" => 0x64,
        "f14" => 0x65,
        "f15" => 0x66,
        "f16" => 0x67,
        "f17" => 0x68,
        "f18" => 0x69,
        "f19" => 0x6A,
        "f20" => 0x6B,
        "f21" => 0x6C,
        "f22" => 0x6D,
        "f23" => 0x6E,
        "f24" => 0x76,

        // Number row
        "`" | "~" => 0x29,
        "1" | "!" => 0x02,
        "2" | "@" => 0x03,
        "3" | "#" => 0x04,
        "4" | "$" => 0x05,
        "5" | "%" => 0x06,
        "6" | "^" => 0x07,
        "7" | "&" => 0x08,
        "8" | "*" => 0x09,
        "9" | "(" => 0x0A,
        "0" | ")" => 0x0B,
        "-" | "_" => 0x0C,
        "=" | "+" => 0x0D,
        "backspace" => 0x0E,

        // Top alpha row
        "tab" => 0x0F,
        "q" => 0x10,
        "w" => 0x11,
        "e" => 0x12,
        "r" => 0x13,
        "t" => 0x14,
        "y" => 0x15,
        "u" => 0x16,
        "i" => 0x17,
        "o" => 0x18,
        "p" => 0x19,
        "[" | "{" => 0x1A,
        "]" | "}" => 0x1B,
        "\\" | "|" => 0x2B,

        // Home alpha row
        "capslock" => 0x3A,
        "a" => 0x1E,
        "s" => 0x1F,
        "d" => 0x20,
        "f" => 0x21,
        "g" => 0x22,
        "h" => 0x23,
        "j" => 0x24,
        "k" => 0x25,
        "l" => 0x26,
        ";" | ":" => 0x27,
        "'" | "\"" => 0x28,
        "enter" => 0x1C,

        // Bottom alpha row
        "z" => 0x2C,
        "x" => 0x2D,
        "c" => 0x2E,
        "v" => 0x2F,
        "b" => 0x30,
        "n" => 0x31,
        "m" => 0x32,
        "," | "<" => 0x33,
        "." | ">" => 0x34,
        "/" | "?" => 0x35,

        // Space & Navigation
        "space" | " " => 0x39,
        "insert" => 0xD2,
        "home" => 0xC7,
        "pageup" => 0xC9,
        "delete" => 0xD3,
        "end" => 0xCF,
        "pagedown" => 0xD1,
        "up" => 0xC8,
        "left" => 0xCB,
        "down" => 0xD0,
        "right" => 0xCD,

        // Numpad
        "numlock" => 0x45,
        "numpad0" => 0x52,
        "numpad1" => 0x4F,
        "numpad2" => 0x50,
        "numpad3" => 0x51,
        "numpad4" => 0x4B,
        "numpad5" => 0x4C,
        "numpad6" => 0x4D,
        "numpad7" => 0x47,
        "numpad8" => 0x48,
        "numpad9" => 0x49,
        "numpaddecimal" => 0x53,
        "numpadadd" => 0x4E,
        "numpadsubtract" => 0x4A,
        "numpadmultiply" => 0x37,
        "numpaddivide" => 0xB5,
        "numpadenter" => 0x9C,
        "numpadequal" => 0x59,

        // System & International keys
        "printscreen" | "snapshot" => 0xB7,
        "scrolllock" => 0x46,
        "pause" => 0xC5,
        "contextmenu" | "menu" => 0xDD,
        "intlbackslash" => 0x56,

        // Modifiers (distinguish Left vs Right / AltGr)
        "shift" | "shiftleft" | "lshift" => 0x2A,
        "shiftright" | "rshift" => 0x36,
        "control" | "controlleft" | "lcontrol" | "lctrl" => 0x1D,
        "controlright" | "rcontrol" | "rctrl" => 0x9D,
        "alt" | "altleft" | "lalt" => 0x38,
        "altright" | "ralt" | "altgr" | "altgraph" => 0xB8,
        "platform" | "super" | "meta" | "metaleft" | "lsuper" | "lmeta" => 0xDB,
        "metaright" | "rsuper" | "rmeta" => 0xDC,

        _ => return None,
    };
    Some(sc)
}

fn mouse_button_to_proto(btn: MouseButton) -> u8 {
    match btn {
        MouseButton::Left => 1,
        MouseButton::Middle => 2,
        MouseButton::Right => 3,
        MouseButton::Navigate(NavigationDirection::Back) => 4,
        MouseButton::Navigate(NavigationDirection::Forward) => 5,
    }
}

struct SessionRuntime {
    stop_flag: Arc<AtomicBool>,
    input_handle: Option<JoinHandle<()>>,
    worker_handle: Option<JoinHandle<SessionReport>>,
}

impl SessionRuntime {
    fn shutdown_and_join(&mut self) -> Option<SessionReport> {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(h) = self.input_handle.take() {
            let _ = h.join();
        }
        self.worker_handle.take().and_then(|h| h.join().ok())
    }
}

type PendingNativeCursorBitmap = (Vec<u8>, u16, u16, u16, u16);

struct GpuiViewer {
    vm_label: String,
    shared: Arc<SharedGuiState>,
    stop_flag: Arc<AtomicBool>,
    input_tx: mpsc::Sender<InputEvent>,
    usb_cmd_tx: mpsc::Sender<UsbCommand>,
    signal_rx: mpsc::Receiver<ViewerSignal>,
    ui_bg_tx: UiBgSender,
    ui_bg_rx: mpsc::Receiver<UiBgEvent>,
    wakeup: Arc<AsyncNotify>,

    focus_handle: FocusHandle,
    _subscriptions: Vec<Subscription>,

    // Video state
    current_render_image: Option<Arc<RenderImage>>,
    connected: bool,

    // Toolbar & popovers
    bar_collapsed: bool,
    bar_pinned: bool,
    last_bar_activity: Instant,
    cursor_over_bar: bool,
    hud_visible: bool,
    popover: ActivePopover,
    mic_enabled: bool,
    audio_muted: bool,
    grabber: KeyboardGrabber,

    // USB state
    usb_devices: Vec<UsbDeviceInfo>,
    usb_scanning: bool,

    // Audio device selection state
    audio_outputs: Vec<String>,
    audio_inputs: Vec<String>,
    audio_scanning: bool,
    selected_output_device: Option<String>,
    selected_input_device: Option<String>,

    // Files & folder share state
    active_dir_share: Option<(PathBuf, DirShareWatcher)>,
    upload_cancel: Option<Arc<AtomicBool>>,
    uploading_active: bool,
    upload_progress: Option<UploadProgress>,
    recent_uploads: Vec<String>,
    file_picker_open: Arc<AtomicBool>,
    dir_picker_open: Arc<AtomicBool>,

    // Toast notification
    toast: Option<(String, Instant)>,

    // Authenticated VM power actions
    vm_id: String,
    api_url: Option<String>,
    auth_token: Option<String>,
    power_confirm: PowerConfirm,
    power_busy: bool,

    // Input & resize tracking
    pressed_scancodes: HashSet<u32>,
    key_to_scancode: HashMap<String, u32>,
    last_modifiers: Modifiers,
    remote_cursor_visible: bool,
    remote_cursor_image: Option<(Arc<RenderImage>, u16, u16, u16, u16)>,
    pending_native_cursor: Option<Option<PendingNativeCursorBitmap>>,
    pending_dropped_cursor_images: Vec<Arc<RenderImage>>,
    last_cursor_pos: Option<(f32, f32)>,
    viewport_size_shared: Arc<Mutex<(f64, f64)>>,
    scroll_accum_x: f64,
    scroll_accum_y: f64,
    pending_resize: Option<(Instant, u16, u16)>,
    last_sent_resize: Option<(u16, u16)>,
    locked_resolution: Option<(u16, u16)>,
    last_observed_canvas: Option<(u16, u16)>,
    host_display_aspect: f64,
    last_viewport_size: Option<(f32, f32)>,
    last_aspect_snap: Option<(f32, f32, Instant)>,
    last_windowed_size: Arc<Mutex<Option<(u16, u16)>>>,
    last_persisted_window_size: Option<(u16, u16)>,
    session_finished: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CanvasCursorPolicy {
    hide_local_cursor: bool,
    show_dom_cursor: bool,
    use_default_arrow: bool,
    enable_native_custom: bool,
}

/// Decides host-cursor visibility vs. guest cursor rendering over the VM video canvas.
///
/// - Over UI chrome (top bar, popovers) or while disconnected: always show the host OS arrow.
/// - Connected over the VM canvas with a native Wayland custom cursor bitmap: show the native
///   custom cursor (`hide_local_cursor = false`, `enable_native_custom = true`, `use_default_arrow = false`).
/// - Connected over the VM canvas otherwise (Windows `viogpudo.sys` framebuffer cursor with no
///   `CursorShapePacket`, hidden guest cursor, relative mouse grab, or DOM fallback cursor):
///   HIDE the host OS cursor (`hide_local_cursor = true`, `use_default_arrow = false`) so the
///   host arrow NEVER doubles up on top of the VM's own cursor.
fn compute_canvas_cursor_policy(
    connected: bool,
    session_finished: bool,
    over_ui: bool,
    remote_cursor_visible: bool,
    native_custom_cursor: bool,
    has_dom_cursor_image: bool,
    relative_mouse_grab: bool,
) -> CanvasCursorPolicy {
    if over_ui || !connected || session_finished {
        return CanvasCursorPolicy {
            hide_local_cursor: false,
            show_dom_cursor: false,
            use_default_arrow: true,
            enable_native_custom: false,
        };
    }
    if relative_mouse_grab {
        return CanvasCursorPolicy {
            hide_local_cursor: true,
            show_dom_cursor: false,
            use_default_arrow: false,
            enable_native_custom: false,
        };
    }
    if native_custom_cursor && remote_cursor_visible {
        return CanvasCursorPolicy {
            hide_local_cursor: false,
            show_dom_cursor: false,
            use_default_arrow: false,
            enable_native_custom: true,
        };
    }
    CanvasCursorPolicy {
        hide_local_cursor: true,
        show_dom_cursor: remote_cursor_visible && has_dom_cursor_image,
        use_default_arrow: false,
        enable_native_custom: false,
    }
}

/// Replaces `slot` with `next` and queues any displaced `RenderImage` so the next `render()`
/// calls `window.drop_image(...)` and frees its GPU texture atlas entry.
fn replace_cursor_image(
    slot: &mut Option<(Arc<RenderImage>, u16, u16, u16, u16)>,
    pending_drops: &mut Vec<Arc<RenderImage>>,
    next: Option<(Arc<RenderImage>, u16, u16, u16, u16)>,
) {
    if let Some((old_img, ..)) = std::mem::replace(slot, next) {
        pending_drops.push(old_img);
    }
}

fn record_window_open_error(
    err_holder: &Mutex<Option<String>>,
    stop_flag: &AtomicBool,
    msg: String,
) {
    if let Ok(mut g) = err_holder.lock() {
        *g = Some(msg);
    }
    stop_flag.store(true, Ordering::SeqCst);
}

fn cursor_packet_to_render_image(pkt: &CursorShapePacket) -> Option<Arc<RenderImage>> {
    crate::dm_core::validate_cursor(
        pkt.width,
        pkt.height,
        pkt.hotspot_x,
        pkt.hotspot_y,
        pkt.rgba.len(),
    )?;
    // GPUI RenderImage expects BGRA8; swap R and B from wire RGBA8.
    let mut bgra = pkt.rgba.clone();
    for px in bgra.as_chunks_mut::<4>().0.iter_mut() {
        px.swap(0, 2);
    }
    let img_buf = RgbaImage::from_raw(pkt.width as u32, pkt.height as u32, bgra)?;
    Some(Arc::new(RenderImage::new(smallvec![ImageFrame::new(
        img_buf
    )])))
}

/// Computes the target window aspect ratio: uses `locked_resolution`'s aspect when a
/// fixed resolution is locked, otherwise preserves the host monitor's aspect ratio.
pub(crate) fn effective_window_aspect(
    locked_resolution: Option<(u16, u16)>,
    host_display_aspect: f64,
) -> f64 {
    if let Some((w, h)) = locked_resolution {
        if w > 0 && h > 0 {
            return (w as f64) / (h as f64);
        }
    }
    if host_display_aspect.is_finite() && host_display_aspect > 0.1 {
        host_display_aspect
    } else {
        16.0 / 9.0
    }
}

/// Computes the largest centered `(x, y, w, h)` rectangle with `w / h == aspect`
/// that fits inside `(container_w, container_h)`.
fn fit_aspect_rect(container_w: f64, container_h: f64, aspect: f64) -> (f64, f64, f64, f64) {
    let cw = container_w.max(1.0);
    let ch = container_h.max(1.0);
    let a = if aspect.is_finite() && aspect > 0.1 {
        aspect
    } else {
        16.0 / 9.0
    };
    let (w, h) = if cw / ch > a {
        let h = ch;
        let w = (h * a).min(cw);
        (w, h)
    } else {
        let w = cw;
        let h = (w / a).min(ch);
        (w, h)
    };
    let x = ((cw - w) * 0.5).max(0.0);
    let y = ((ch - h) * 0.5).max(0.0);
    (x, y, w.max(1.0), h.max(1.0))
}

fn detect_display_geometry(window: &Window, cx: &App) -> (f64, Option<(f32, f32)>) {
    if let Some(disp) = window.display(cx) {
        let b = disp.bounds();
        let dw = f32::from(b.size.width);
        let dh = f32::from(b.size.height);
        if dw > 1.0 && dh > 1.0 {
            return ((dw as f64) / (dh as f64), Some((dw, dh)));
        }
    }
    (16.0 / 9.0, None)
}

/// Computes initial floating window dimensions (logical pixels) respecting explicit CLI
/// dimensions, saved window size, saved locked resolution, and host display bounds.
fn compute_initial_window_size(
    cli_size: Option<(u16, u16)>,
    saved_window_size: Option<(u16, u16)>,
    locked_resolution: Option<(u16, u16)>,
    primary_display_bounds: Option<(f64, f64)>,
) -> (f32, f32) {
    if let Some((w, h)) = cli_size {
        return (w as f32, h as f32);
    }

    let host_aspect = primary_display_bounds
        .filter(|&(dw, dh)| dw > 1.0 && dh > 1.0)
        .map(|(dw, dh)| dw / dh)
        .unwrap_or(16.0 / 9.0);
    let (max_w, max_h) = primary_display_bounds
        .filter(|&(dw, dh)| dw > 1.0 && dh > 1.0)
        .map(|(dw, dh)| ((dw - 16.0).max(640.0), (dh - 48.0).max(360.0)))
        .unwrap_or((3840.0, 2160.0));

    let clamp_to_display = |target_w: f64, target_h: f64| -> (f32, f32) {
        let aspect = (target_w / target_h.max(1.0)).clamp(0.5, 4.0);
        let mut w = target_w.max(640.0);
        let mut h = target_h.max(360.0);
        if w > max_w {
            w = max_w;
            h = (w / aspect).round();
        }
        if h > max_h {
            h = max_h;
            w = (h * aspect).round();
        }
        (w.max(640.0) as f32, h.max(360.0) as f32)
    };

    if let Some((sw, sh)) = saved_window_size {
        if let Some((lw, lh)) = locked_resolution {
            // Preserve the locked resolution's aspect ratio while keeping the user's saved window width.
            let locked_aspect = (lw as f64) / (lh.max(1) as f64);
            let target_w = sw as f64;
            let target_h = (target_w / locked_aspect).round();
            return clamp_to_display(target_w, target_h);
        }
        return clamp_to_display(sw as f64, sh as f64);
    }

    if let Some((lw, lh)) = locked_resolution {
        return clamp_to_display(lw as f64, lh as f64);
    }

    let w = 1280.0_f64.min(max_w);
    let h = (w / host_aspect).round().max(480.0).min(max_h);
    (w as f32, h as f32)
}

fn persist_display_resolution_async(vm_id: String, res: SavedDisplayResolution) {
    let _ = thread::Builder::new()
        .name("infinigpu-save-cfg".into())
        .spawn(move || {
            update_saved_config(|saved| saved.set_display_resolution(&vm_id, res));
        });
}

fn persist_window_size_async(width: u16, height: u16) {
    let _ = thread::Builder::new()
        .name("infinigpu-save-cfg".into())
        .spawn(move || {
            update_saved_config(|saved| saved.set_window_size(width, height));
        });
}

impl GpuiViewer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cfg: &ClientConfig,
        initial_locked_resolution: Option<(u16, u16)>,
        last_windowed_size: Arc<Mutex<Option<(u16, u16)>>>,
        shared: Arc<SharedGuiState>,
        stop_flag: Arc<AtomicBool>,
        input_tx: mpsc::Sender<InputEvent>,
        usb_cmd_tx: mpsc::Sender<UsbCommand>,
        signal_rx: mpsc::Receiver<ViewerSignal>,
        wakeup: Arc<AsyncNotify>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        focus_handle.focus(window, cx);

        let (raw_ui_bg_tx, ui_bg_rx) = mpsc::channel::<UiBgEvent>();
        let ui_bg_tx = UiBgSender {
            tx: raw_ui_bg_tx,
            wakeup: Arc::clone(&wakeup),
        };

        let vm_label = cfg
            .vm_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                if cfg.vm_id.is_empty() {
                    cfg.endpoint()
                } else {
                    cfg.vm_id.clone()
                }
            });
        let saved_cfg = load_saved_config();

        let bounds_sub = cx.observe_window_bounds(window, |this, window, cx| {
            this.enforce_window_aspect_ratio(window, cx);
            this.schedule_resize_from_window(window);
            cx.notify();
        });

        let activation_sub = cx.observe_window_activation(window, |this, window, cx| {
            if window.is_window_active() {
                this.sync_host_clipboard();
            } else {
                this.release_all_keys();
                if this.grabber.is_active() || this.grabber.is_mouse_active() {
                    this.grabber.release(None);
                }
            }
            cx.notify();
        });

        // Event-driven wakeup loop: wakes immediately when a decoded frame, ViewerSignal, or
        // UiBgEvent arrives (zero polling delay), while sleeping up to 500ms when idle for
        // periodic stats refresh, resize debounce, and toast expiry.
        let wakeup_loop = Arc::clone(&wakeup);
        cx.spawn(async move |this, cx| {
            let mut last_stats_tick = Instant::now();
            let mut next_sleep = Duration::from_millis(250);
            loop {
                race_unit(
                    wakeup_loop.notified(),
                    cx.background_executor().timer(next_sleep),
                )
                .await;
                let res = this.update(cx, |viewer, cx| {
                    let now = Instant::now();
                    let mut dirty = viewer.drain_events();
                    if viewer.has_new_frame() {
                        dirty = true;
                    }
                    let mut sleep_dur =
                        if now.saturating_duration_since(last_stats_tick)
                            >= Duration::from_millis(500)
                        {
                            last_stats_tick = now;
                            dirty = true;
                            Duration::from_millis(500)
                        } else {
                            Duration::from_millis(500)
                                .saturating_sub(now.saturating_duration_since(last_stats_tick))
                        };
                    if let Some((deadline, w, h)) = viewer.pending_resize {
                        if now >= deadline {
                            if viewer.is_writer_ready() {
                                viewer.pending_resize = None;
                                if viewer.last_sent_resize != Some((w, h)) {
                                    viewer.last_sent_resize = Some((w, h));
                                    viewer.send_input(InputEvent::Resize {
                                        width: w,
                                        height: h,
                                    });
                                }
                                // Persist debounced floating window size in Auto mode so
                                // unexpected termination still remembers the last window size.
                                if viewer.locked_resolution.is_none() {
                                    let win_sz = viewer
                                        .last_windowed_size
                                        .lock()
                                        .ok()
                                        .and_then(|g| *g);
                                    if let Some((ww, wh)) = win_sz {
                                        if viewer.last_persisted_window_size != Some((ww, wh)) {
                                            viewer.last_persisted_window_size = Some((ww, wh));
                                            persist_window_size_async(ww, wh);
                                        }
                                    }
                                }
                            } else {
                                // Writer not connected yet; retry periodically (and on UpdateTitle).
                                sleep_dur = sleep_dur.min(Duration::from_millis(200));
                            }
                        } else {
                            sleep_dur = sleep_dur.min(deadline.saturating_duration_since(now));
                        }
                    }
                    if !viewer.uploading_active {
                        if let Some((_, expires)) = &viewer.toast {
                            if now >= *expires {
                                viewer.toast = None;
                                dirty = true;
                            } else {
                                sleep_dur = sleep_dur.min(expires.saturating_duration_since(now));
                            }
                        }
                    }
                    if !viewer.bar_pinned
                        && !viewer.bar_collapsed
                        && viewer.popover == ActivePopover::None
                        && !viewer.cursor_over_bar
                    {
                        let elapsed = now.saturating_duration_since(viewer.last_bar_activity);
                        if elapsed >= AUTO_HIDE_DELAY {
                            viewer.bar_collapsed = true;
                            dirty = true;
                        } else {
                            sleep_dur = sleep_dur.min(AUTO_HIDE_DELAY - elapsed);
                        }
                    }
                    if dirty {
                        cx.notify();
                    }
                    if viewer.session_finished {
                        None
                    } else {
                        Some(sleep_dur.max(Duration::from_millis(10)))
                    }
                });
                match res {
                    Ok(Some(dur)) => next_sleep = dur,
                    _ => break,
                }
            }
        })
        .detach();

        let (init_aspect, _) = detect_display_geometry(window, cx);
        let init_vp = window.viewport_size();
        let init_vp_pair = (f32::from(init_vp.width), f32::from(init_vp.height));
        let viewport_size_shared = Arc::new(Mutex::new((
            init_vp_pair.0.max(1.0) as f64,
            init_vp_pair.1.max(1.0) as f64,
        )));

        let mut viewer = Self {
            vm_label,
            shared,
            stop_flag,
            input_tx,
            usb_cmd_tx,
            signal_rx,
            ui_bg_tx,
            ui_bg_rx,
            wakeup,
            focus_handle,
            _subscriptions: vec![bounds_sub, activation_sub],
            current_render_image: None,
            connected: false,
            bar_collapsed: false,
            bar_pinned: saved_cfg.toolbar_pinned,
            last_bar_activity: Instant::now(),
            cursor_over_bar: false,
            hud_visible: false,
            popover: ActivePopover::None,
            mic_enabled: cfg.mic_enabled,
            audio_muted: false,
            grabber: {
                let mut g = KeyboardGrabber::new();
                g.init_cursor_hider(window);
                g
            },
            usb_devices: Vec::new(),
            usb_scanning: false,
            audio_outputs: Vec::new(),
            audio_inputs: Vec::new(),
            audio_scanning: false,
            selected_output_device: None,
            selected_input_device: None,
            active_dir_share: None,
            upload_cancel: None,
            uploading_active: false,
            upload_progress: None,
            recent_uploads: Vec::new(),
            file_picker_open: Arc::new(AtomicBool::new(false)),
            dir_picker_open: Arc::new(AtomicBool::new(false)),
            toast: None,
            vm_id: cfg.vm_id.clone(),
            api_url: cfg.initial_server_url.clone(),
            auth_token: cfg.api_auth_token.clone(),
            power_confirm: PowerConfirm::None,
            power_busy: false,
            pressed_scancodes: HashSet::new(),
            key_to_scancode: HashMap::new(),
            last_modifiers: Modifiers::default(),
            remote_cursor_visible: true,
            remote_cursor_image: None,
            pending_native_cursor: None,
            pending_dropped_cursor_images: Vec::new(),
            last_cursor_pos: None,
            viewport_size_shared: Arc::clone(&viewport_size_shared),
            scroll_accum_x: 0.0,
            scroll_accum_y: 0.0,
            pending_resize: None,
            last_sent_resize: None,
            locked_resolution: initial_locked_resolution,
            last_observed_canvas: None,
            host_display_aspect: init_aspect,
            last_viewport_size: Some(init_vp_pair),
            last_aspect_snap: None,
            last_windowed_size,
            last_persisted_window_size: saved_cfg.saved_window_size(),
            session_finished: false,
        };

        // Kick off an initial background USB scan so the menu is immediately populated.
        viewer.rescan_usb_devices();
        // Wire input channel & optional tablet/stylus listener with aspect-ratio mapping.
        viewer.grabber.set_input_tx(viewer.input_tx.clone());
        let stylus_shared = Arc::clone(&viewer.shared);
        let stylus_vp = Arc::clone(&viewport_size_shared);
        let stylus_mapper: crate::grab::StylusCoordMapper = Arc::new(move |sx, sy| {
            let (cw, ch) = stylus_vp.lock().map(|g| *g).unwrap_or((1280.0, 720.0));
            let (sw, sh) = stylus_shared
                .stream_size
                .lock()
                .map(|g| *g)
                .unwrap_or((1280, 720));
            let stream_aspect = (sw.max(1) as f64) / (sh.max(1) as f64);
            let (img_x, img_y, img_w, img_h) = fit_aspect_rect(cw, ch, stream_aspect);
            let rel_x = ((sx - img_x) / img_w).clamp(0.0, 1.0);
            let rel_y = ((sy - img_y) / img_h).clamp(0.0, 1.0);
            let mx = (rel_x * sw.saturating_sub(1) as f64).round() as i32;
            let my = (rel_y * sh.saturating_sub(1) as f64).round() as i32;
            (mx, my)
        });
        viewer.grabber.start_tablet_listener_with_mapper(
            window,
            viewer.input_tx.clone(),
            Some(stylus_mapper),
        );
        // Apply remembered locked resolution or sync initial viewport size once connected.
        if let Some((lw, lh)) = viewer.locked_resolution {
            viewer.send_resize_now(lw, lh);
        } else {
            viewer.schedule_resize_from_window(window);
        }
        viewer
    }

    fn has_new_frame(&self) -> bool {
        self.shared
            .latest_frame
            .lock()
            .ok()
            .is_some_and(|g| g.is_some())
    }

    fn refresh_render_image(&mut self, window: &mut Window) {
        let latest = self
            .shared
            .latest_frame
            .lock()
            .ok()
            .and_then(|mut g| g.take());
        let Some(frame_arc) = latest else {
            return;
        };
        let frame = match Arc::try_unwrap(frame_arc) {
            Ok(f) => f,
            Err(arc) => (*arc).clone(),
        };
        if let Some(render_img) = decoded_frame_to_render_image(frame) {
            if let Some(old_img) = self.current_render_image.replace(render_img) {
                let _ = window.drop_image(old_img);
            }
            self.connected = true;
        }
    }

    fn drain_events(&mut self) -> bool {
        let mut dirty = false;

        while let Ok(sig) = self.signal_rx.try_recv() {
            match sig {
                ViewerSignal::FrameReady => {
                    self.connected = true;
                    dirty = true;
                }
                ViewerSignal::UpdateTitle(title) => {
                    let was_connected = self.connected;
                    if title.contains("Reconnecting") || title.contains("Connection failed") {
                        self.connected = false;
                        self.last_sent_resize = None;
                    } else if !title.contains("Connecting") {
                        self.connected = true;
                        // Re-apply locked resolution after initial connect or reconnect.
                        if !was_connected {
                            if let Some((lw, lh)) = self.locked_resolution {
                                self.send_resize_now(lw, lh);
                            }
                        }
                        // Resync mute and mic flags after a fresh reconnect creates new audio handles.
                        if let Ok(guard) = self.shared.audio.lock() {
                            if let Some(audio) = guard.as_ref() {
                                self.audio_muted = audio.is_muted();
                            }
                        }
                        if let Ok(guard) = self.shared.mic.lock() {
                            if let Some(mic) = guard.as_ref() {
                                self.mic_enabled = mic.is_enabled();
                            }
                        }
                    }
                    dirty = true;
                }
                ViewerSignal::StatusNotice(msg) => {
                    // Sync mic button state if microphone failed to initialize on background thread.
                    if msg.starts_with("Microphone unavailable:") {
                        if let Ok(guard) = self.shared.mic.lock() {
                            if let Some(mic) = guard.as_ref() {
                                self.mic_enabled = mic.is_enabled();
                            } else {
                                self.mic_enabled = false;
                            }
                        }
                    }
                    // Suppress the old keyboard-only shortcut hint in the GPUI toolbar viewer,
                    // and avoid per-file toast spam while uploading or syncing a folder.
                    let is_file_ack_spam = msg.starts_with("Uploaded ")
                        && (self.uploading_active || self.active_dir_share.is_some());
                    if !msg.starts_with("Shortcuts:") && !is_file_ack_spam {
                        self.show_toast(format_status_notice(msg));
                        dirty = true;
                    }
                }
                ViewerSignal::ClearStatusNotice => {
                    self.toast = None;
                    dirty = true;
                }
                ViewerSignal::FileUploaded(guest_path) => {
                    self.record_recent_upload(guest_path);
                    dirty = true;
                }
                ViewerSignal::CursorShape(pkt) => {
                    self.remote_cursor_visible = pkt.visible;
                    if pkt.visible && pkt.width > 0 && pkt.height > 0 {
                        if let Some((hot_x, hot_y)) = crate::dm_core::validate_cursor(
                            pkt.width,
                            pkt.height,
                            pkt.hotspot_x,
                            pkt.hotspot_y,
                            pkt.rgba.len(),
                        ) {
                            self.pending_native_cursor = Some(Some((
                                pkt.rgba.clone(),
                                pkt.width,
                                pkt.height,
                                hot_x,
                                hot_y,
                            )));
                            if let Some(render_img) = cursor_packet_to_render_image(&pkt) {
                                replace_cursor_image(
                                    &mut self.remote_cursor_image,
                                    &mut self.pending_dropped_cursor_images,
                                    Some((
                                        render_img,
                                        pkt.width,
                                        pkt.height,
                                        hot_x,
                                        hot_y,
                                    )),
                                );
                            }
                        }
                    } else if !pkt.visible {
                        self.pending_native_cursor = Some(None);
                        replace_cursor_image(
                            &mut self.remote_cursor_image,
                            &mut self.pending_dropped_cursor_images,
                            None,
                        );
                    }
                    dirty = true;
                }
                ViewerSignal::ReleaseGrab => {
                    if self.grabber.is_active() || self.grabber.is_mouse_active() {
                        self.release_all_keys();
                        self.grabber.release(None);
                        self.show_toast("Input capture released");
                        dirty = true;
                    }
                }
                ViewerSignal::SessionFinished => {
                    self.session_finished = true;
                    self.connected = false;
                    dirty = true;
                }
            }
        }

        while let Ok(ev) = self.ui_bg_rx.try_recv() {
            dirty = true;
            match ev {
                UiBgEvent::UsbDevicesScanned(devs) => {
                    self.usb_devices = devs;
                    self.usb_scanning = false;
                }
                UiBgEvent::DirShareStatus(ev) => {
                    self.handle_dir_share_event(ev);
                }
                UiBgEvent::FileUploadedLocal(guest_path) => {
                    self.record_recent_upload(guest_path);
                }
                UiBgEvent::UploadProgress(prog) => {
                    self.upload_progress = Some(prog);
                }
                UiBgEvent::UploadFinished { cancel, toast } => {
                    if let Some(active) = &self.upload_cancel {
                        if Arc::ptr_eq(active, &cancel) {
                            self.upload_cancel = None;
                            self.uploading_active = false;
                            self.upload_progress = None;
                        }
                    } else {
                        self.uploading_active = false;
                        self.upload_progress = None;
                    }
                    if let Some(msg) = toast {
                        self.show_toast(msg);
                    }
                }
                UiBgEvent::ReleaseGrab => {
                    if self.grabber.is_active() || self.grabber.is_mouse_active() {
                        self.release_all_keys();
                        self.grabber.release(None);
                        self.show_toast("Input capture released");
                    }
                }
                UiBgEvent::PowerActionFinished { action, result } => {
                    self.power_busy = false;
                    self.power_confirm = PowerConfirm::None;
                    match result {
                        Ok(()) => {
                            self.popover = ActivePopover::None;
                            self.show_toast(format!("{action} requested for {}", self.vm_label));
                        }
                        Err(e) => {
                            log::warn!("VM {action} failed for {}: {e}", self.vm_id);
                            self.show_toast(format!("{action} failed: {e}"));
                        }
                    }
                }
                UiBgEvent::AudioDevicesScanned { outputs, inputs } => {
                    self.audio_outputs = outputs;
                    self.audio_inputs = inputs;
                    self.audio_scanning = false;
                }
            }
        }

        dirty
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now() + TOAST_DURATION));
    }

    fn record_recent_upload(&mut self, guest_path: String) {
        if let Some(pos) = self.recent_uploads.iter().position(|p| p == &guest_path) {
            self.recent_uploads.remove(pos);
        }
        self.recent_uploads.insert(0, guest_path);
        if self.recent_uploads.len() > MAX_RECENT_UPLOADS {
            self.recent_uploads.truncate(MAX_RECENT_UPLOADS);
        }
    }

    fn send_input(&self, ev: InputEvent) {
        let _ = self.input_tx.send(ev);
    }

    fn sync_host_clipboard(&self) {
        let clipboard = Arc::clone(&self.shared.clipboard);
        let writer_slot = Arc::clone(&self.shared.writer);
        let tx = self.input_tx.clone();
        let _ = thread::Builder::new()
            .name("infinigpu-clip-sync".into())
            .spawn(move || {
                Self::send_host_clipboard_payload(&clipboard, &writer_slot, &tx);
            });
    }

    fn sync_host_clipboard_before_paste(&self) {
        Self::send_host_clipboard_payload(
            &self.shared.clipboard,
            &self.shared.writer,
            &self.input_tx,
        );
    }

    fn send_host_clipboard_payload(
        clipboard: &crate::clipboard::ClipboardSync,
        writer_slot: &Arc<Mutex<Option<crate::protocol::ClientWriter>>>,
        input_tx: &mpsc::Sender<InputEvent>,
    ) {
        let Some(payload) = clipboard.poll_host_payload() else {
            return;
        };
        if payload.mime == "text/plain" {
            if let Ok(text) = String::from_utf8(payload.data) {
                let _ = input_tx.send(InputEvent::Clipboard { text });
            }
        } else if let Some(writer) = writer_slot.lock().ok().and_then(|g| g.clone()) {
            let _ = writer.send_clipboard_data(&payload);
        }
    }

    fn release_all_keys(&mut self) {
        self.key_to_scancode.clear();
        let held: Vec<u32> = self.pressed_scancodes.drain().collect();
        for scancode in held {
            self.send_input(InputEvent::Key {
                scancode,
                pressed: false,
            });
        }
        self.last_modifiers = Modifiers::default();
    }

    fn canvas_top_offset(&self) -> f32 {
        // The toolbar floats over the canvas so showing/hiding it never triggers stream resize.
        0.0
    }

    fn is_writer_ready(&self) -> bool {
        self.shared
            .writer
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }

    fn enforce_window_aspect_ratio(&mut self, window: &mut Window, cx: &App) {
        let (host_aspect, disp_bounds) = detect_display_geometry(window, cx);
        self.host_display_aspect = host_aspect;
        let aspect = effective_window_aspect(self.locked_resolution, host_aspect);

        let vp = window.viewport_size();
        let cur_w = f32::from(vp.width);
        let cur_h = f32::from(vp.height);
        if let Ok(mut vp_shared) = self.viewport_size_shared.lock() {
            *vp_shared = (cur_w.max(1.0) as f64, cur_h.max(1.0) as f64);
        }
        if cur_w < 1.0 || cur_h < 1.0 {
            return;
        }
        if window.is_fullscreen() {
            self.last_viewport_size = Some((cur_w, cur_h));
            return;
        }
        let (win_w, win_h) = clamp_even_dimensions(cur_w.round() as u32, cur_h.round() as u32);
        if win_w >= 640 && win_h >= 360 {
            if let Ok(mut g) = self.last_windowed_size.lock() {
                *g = Some((win_w, win_h));
            }
        }

        if !should_auto_snap_window_aspect(
            std::env::var("WAYLAND_DISPLAY").ok().as_deref(),
            std::env::var("XDG_SESSION_TYPE").ok().as_deref(),
        ) {
            // Wayland compositors (especially tiling WMs like Niri/Hyprland/Sway) own the
            // surface bounds; calling window.resize() here creates an oversized swapchain
            // that the compositor clips on the right/bottom. ObjectFit::Contain + fit_aspect_rect
            // renders 100% of the guest desktop cleanly inside any tile geometry.
            self.last_viewport_size = Some((cur_w, cur_h));
            return;
        }

        let expected_h = (cur_w as f64 / aspect) as f32;
        if (cur_h - expected_h).abs() <= 2.0 {
            self.last_viewport_size = Some((cur_w, cur_h));
            return;
        }

        // Guard against fighting a tiling compositor that rejects our aspect snap.
        if let Some((sw, sh, at)) = self.last_aspect_snap {
            if (sw - cur_w).abs() <= 2.0
                && (sh - cur_h).abs() <= 2.0
                && at.elapsed() < Duration::from_millis(400)
            {
                self.last_viewport_size = Some((cur_w, cur_h));
                return;
            }
        }

        let _ = disp_bounds;
        let min_w = 640.0_f32;
        let min_h = (min_w as f64 / aspect).round().max(360.0) as f32;
        let Some((new_w, new_h)) =
            compute_aspect_snap_within_bounds(cur_w, cur_h, aspect, min_w, min_h)
        else {
            self.last_viewport_size = Some((cur_w, cur_h));
            return;
        };

        self.last_aspect_snap = Some((cur_w, cur_h, Instant::now()));
        self.last_viewport_size = Some((new_w, new_h));
        window.resize(size(px(new_w), px(new_h)));
    }

    fn window_canvas_dimensions(&self, window: &Window) -> Option<(u16, u16)> {
        let vp = window.viewport_size();
        let raw_w = f32::from(vp.width) as f64;
        let raw_h = (f32::from(vp.height) - self.canvas_top_offset()) as f64;
        if raw_w < 1.0 || raw_h < 1.0 {
            return None;
        }
        let (_, _, fit_w, fit_h) = fit_aspect_rect(raw_w, raw_h, self.host_display_aspect);
        Some(clamp_even_dimensions(
            fit_w.round() as u32,
            fit_h.round() as u32,
        ))
    }

    fn schedule_resize_from_window(&mut self, window: &Window) {
        if self.locked_resolution.is_some() {
            return;
        }
        let Some((cw, ch)) = self.window_canvas_dimensions(window) else {
            return;
        };
        self.last_observed_canvas = Some((cw, ch));
        self.pending_resize = Some((Instant::now() + RESIZE_DEBOUNCE, cw, ch));
        self.wakeup.notify();
    }

    fn send_resize_now(&mut self, width: u16, height: u16) {
        self.pending_resize = None;
        if self.is_writer_ready() {
            self.last_sent_resize = Some((width, height));
            self.send_input(InputEvent::Resize { width, height });
        } else {
            self.last_sent_resize = None;
            self.pending_resize = Some((Instant::now(), width, height));
            self.wakeup.notify();
        }
    }

    fn enable_fit_window(&mut self, window: &mut Window, cx: &App) {
        self.locked_resolution = None;
        persist_display_resolution_async(self.vm_id.clone(), SavedDisplayResolution::Auto);
        self.enforce_window_aspect_ratio(window, cx);
        if let Some((w, h)) = self.window_canvas_dimensions(window) {
            self.last_observed_canvas = Some((w, h));
            self.send_resize_now(w, h);
            self.show_toast(format!("Display set to Fit Window ({w}×{h})"));
        } else {
            self.pending_resize = None;
            self.show_toast("Display set to Fit Window (Auto)");
        }
    }

    fn set_locked_resolution(&mut self, width: u16, height: u16, window: &mut Window, cx: &App) {
        let (w, h) = clamp_even_dimensions(width as u32, height as u32);
        self.locked_resolution = Some((w, h));
        persist_display_resolution_async(
            self.vm_id.clone(),
            SavedDisplayResolution::Fixed {
                width: w,
                height: h,
            },
        );
        self.enforce_window_aspect_ratio(window, cx);
        self.send_resize_now(w, h);
        self.show_toast(format!("Resolution set to {w}×{h}"));
    }

    fn map_point_to_stream(&self, pos: gpui::Point<gpui::Pixels>, window: &Window) -> (i32, i32) {
        let vp = window.viewport_size();
        let top_offset = self.canvas_top_offset();
        let canvas_w = f32::from(vp.width).max(1.0) as f64;
        let canvas_h = (f32::from(vp.height) - top_offset).max(1.0) as f64;
        let local_x = f32::from(pos.x) as f64;
        let local_y = (f32::from(pos.y) - top_offset) as f64;

        let (sw, sh) = self
            .shared
            .stream_size
            .lock()
            .map(|g| *g)
            .unwrap_or((1280, 720));
        let stream_aspect = (sw.max(1) as f64) / (sh.max(1) as f64);
        let (img_x, img_y, img_w, img_h) = fit_aspect_rect(canvas_w, canvas_h, stream_aspect);
        let rel_x = ((local_x - img_x) / img_w).clamp(0.0, 1.0);
        let rel_y = ((local_y - img_y) / img_h).clamp(0.0, 1.0);
        let mx = (rel_x * sw.saturating_sub(1) as f64).round() as i32;
        let my = (rel_y * sh.saturating_sub(1) as f64).round() as i32;
        (mx, my)
    }

    fn rescan_usb_devices(&mut self) {
        if self.usb_scanning {
            return;
        }
        self.usb_scanning = true;
        let tx = self.ui_bg_tx.clone();
        let _ = thread::Builder::new()
            .name("infinigpu-usb-scan".into())
            .spawn(move || {
                let devices = list_usb_devices();
                let _ = tx.send(UiBgEvent::UsbDevicesScanned(devices));
            });
    }

    fn attach_usb(&mut self, vid: u16, pid: u16) {
        let _ = self.usb_cmd_tx.send(UsbCommand::Attach { vid, pid });
    }

    fn detach_usb_slot(&mut self, slot: u8) {
        let _ = self.usb_cmd_tx.send(UsbCommand::DetachSlot(slot));
    }

    fn toggle_mic(&mut self) {
        let mic = self.shared.mic.lock().ok().and_then(|g| g.clone());
        if let Some(mic) = mic {
            let enabled = mic.toggle();
            self.mic_enabled = enabled;
            self.show_toast(if enabled {
                "Microphone enabled"
            } else {
                "Microphone muted"
            });
            return;
        }
        self.mic_enabled = !self.mic_enabled;
        self.show_toast("Waiting for session connection for microphone");
    }

    fn cancel_active_transfer(&mut self) {
        if let Some(cancel) = self.upload_cancel.take() {
            cancel.store(true, Ordering::SeqCst);
        }
        if let Some((_dir, watcher)) = self.active_dir_share.take() {
            watcher.cancel();
            let _ = thread::Builder::new()
                .name("infinigpu-dir-share-stop".into())
                .spawn(move || drop(watcher));
        }
        self.uploading_active = false;
        self.upload_progress = None;
        self.show_toast("Transfer cancelled");
    }

    fn trigger_file_upload_picker(&mut self, cx: &mut Context<Self>) {
        if self.file_picker_open.swap(true, Ordering::AcqRel) {
            return;
        }
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Upload File to VM (/mnt/client-share)".into()),
        });
        let flag = Arc::clone(&self.file_picker_open);
        cx.spawn(async move |this, cx| {
            let outcome = rx.await;
            flag.store(false, Ordering::Release);
            let _ = this.update(cx, |viewer, cx| {
                match outcome {
                    Ok(Ok(Some(paths))) => {
                        if let Some(path) = paths.into_iter().next() {
                            viewer.start_file_upload(path);
                        }
                    }
                    Ok(Ok(None)) | Err(_) => {}
                    Ok(Err(e)) => {
                        viewer.show_toast(format!("File picker error: {e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn start_file_upload(&mut self, path: PathBuf) {
        let writer = self.shared.writer.lock().ok().and_then(|g| g.clone());
        let Some(writer) = writer else {
            self.show_toast("Cannot upload: not connected to VM");
            return;
        };
        if let Some(prev_cancel) = self.upload_cancel.take() {
            if self.active_dir_share.is_none() {
                prev_cancel.store(true, Ordering::SeqCst);
            }
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.upload_cancel = Some(Arc::clone(&cancel));
        self.uploading_active = true;

        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file")
            .to_string();
        self.show_toast(format!("Uploading {name}..."));

        let transfer_id = Arc::clone(&self.shared.transfer_id);
        let tx = self.ui_bg_tx.clone();
        let _ = thread::Builder::new()
            .name("infinigpu-file-upload".into())
            .spawn(move || {
                let tx_prog = tx.clone();
                let toast = match upload_path_with_progress(
                    &path,
                    None,
                    &transfer_id,
                    &writer,
                    &cancel,
                    move |prog| {
                        let _ = tx_prog.send(UiBgEvent::UploadProgress(prog));
                    },
                ) {
                    Ok(count) => {
                        let _ = tx.send(UiBgEvent::FileUploadedLocal(format!(
                            "/mnt/client-share/{name}"
                        )));
                        Some(format!("Uploaded {name} ({count} file(s))"))
                    }
                    Err(_) if cancel.load(Ordering::Relaxed) => None,
                    Err(e) if e == FOLDER_TOO_LARGE_MSG => Some(e),
                    Err(e) => Some(format!("Upload failed: {e}")),
                };
                let _ = tx.send(UiBgEvent::UploadFinished { cancel, toast });
            });
    }

    fn trigger_dir_share_picker(&mut self, cx: &mut Context<Self>) {
        if self.dir_picker_open.swap(true, Ordering::AcqRel) {
            return;
        }
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select Local Folder to Share with VM".into()),
        });
        let flag = Arc::clone(&self.dir_picker_open);
        cx.spawn(async move |this, cx| {
            let outcome = rx.await;
            flag.store(false, Ordering::Release);
            let _ = this.update(cx, |viewer, cx| {
                match outcome {
                    Ok(Ok(Some(paths))) => {
                        if let Some(dir) = paths.into_iter().next() {
                            viewer.start_dir_share(dir);
                        }
                    }
                    Ok(Ok(None)) | Err(_) => {}
                    Ok(Err(e)) => {
                        viewer.show_toast(format!("Folder picker error: {e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn start_dir_share(&mut self, dir: PathBuf) {
        if !self.is_writer_ready() {
            self.show_toast("Cannot share folder: not connected to VM");
            return;
        }
        // Stop any existing watcher before starting the new one.
        if let Some((_prev_dir, prev_watcher)) = self.active_dir_share.take() {
            prev_watcher.cancel();
            let _ = thread::Builder::new()
                .name("infinigpu-dir-share-stop".into())
                .spawn(move || drop(prev_watcher));
        }
        let tx = self.ui_bg_tx.clone();
        let watcher = DirShareWatcher::start_with_shared_writer(
            dir.clone(),
            Arc::clone(&self.shared.transfer_id),
            Arc::clone(&self.shared.writer),
            move |ev| {
                let _ = tx.send(UiBgEvent::DirShareStatus(ev));
            },
        );
        self.upload_cancel = Some(watcher.stop_flag());
        self.uploading_active = true;
        let label = dir.display().to_string();
        self.active_dir_share = Some((dir, watcher));
        self.show_toast(format!("Sharing folder: {label}"));
    }

    fn handle_dir_share_event(&mut self, ev: DirShareEvent) {
        match ev {
            DirShareEvent::SyncStarted { file_count } => {
                if let Some((_, watcher)) = &self.active_dir_share {
                    self.upload_cancel = Some(watcher.stop_flag());
                    self.uploading_active = true;
                    self.show_toast(format!("Syncing {file_count} file(s)..."));
                }
            }
            DirShareEvent::Synced { file_count } => {
                self.uploading_active = false;
                if self.active_dir_share.is_some() {
                    if file_count > 0 {
                        self.show_toast(format!("Synced {file_count} file(s)"));
                    } else if let Some((msg, _)) = self.toast.take() {
                        self.show_toast(msg);
                    }
                }
            }
            DirShareEvent::TooLarge(msg) => {
                self.uploading_active = false;
                self.upload_cancel = None;
                if let Some((_dir, watcher)) = self.active_dir_share.take() {
                    watcher.cancel();
                    let _ = thread::Builder::new()
                        .name("infinigpu-dir-share-stop".into())
                        .spawn(move || drop(watcher));
                }
                self.show_toast(msg);
            }
            DirShareEvent::Cancelled => {
                self.uploading_active = false;
            }
            DirShareEvent::Error(msg) => {
                self.uploading_active = false;
                self.show_toast(format!("Folder sync error: {msg}"));
            }
        }
    }

    fn upload_dropped_paths(&mut self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        let writer = self.shared.writer.lock().ok().and_then(|g| g.clone());
        let Some(writer) = writer else {
            self.show_toast("Cannot upload dropped files: not connected to VM");
            return;
        };
        if let Some(prev_cancel) = self.upload_cancel.take() {
            if self.active_dir_share.is_none() {
                prev_cancel.store(true, Ordering::SeqCst);
            }
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.upload_cancel = Some(Arc::clone(&cancel));
        self.uploading_active = true;

        let paths = paths.to_vec();
        let transfer_id = Arc::clone(&self.shared.transfer_id);
        let tx = self.ui_bg_tx.clone();
        let label = if paths.len() == 1 {
            paths[0]
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("file")
                .to_string()
        } else {
            format!("{} items", paths.len())
        };
        self.show_toast(format!("Uploading {label}..."));

        let _ = thread::Builder::new()
            .name("infinigpu-drop-upload".into())
            .spawn(move || {
                let mut total = 0usize;
                for path in &paths {
                    if cancel.load(Ordering::Relaxed) {
                        let _ = tx.send(UiBgEvent::UploadFinished {
                            cancel,
                            toast: None,
                        });
                        return;
                    }
                    let name = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("file")
                        .to_string();
                    let tx_prog = tx.clone();
                    match upload_path_with_progress(
                        path,
                        None,
                        &transfer_id,
                        &writer,
                        &cancel,
                        move |prog| {
                            let _ = tx_prog.send(UiBgEvent::UploadProgress(prog));
                        },
                    ) {
                        Ok(n) => {
                            total += n;
                            let _ = tx.send(UiBgEvent::FileUploadedLocal(format!(
                                "/mnt/client-share/{name}"
                            )));
                        }
                        Err(_) if cancel.load(Ordering::Relaxed) => {
                            let _ = tx.send(UiBgEvent::UploadFinished {
                                cancel,
                                toast: None,
                            });
                            return;
                        }
                        Err(e) => {
                            let msg = if e == FOLDER_TOO_LARGE_MSG {
                                e
                            } else {
                                format!("Upload failed: {e}")
                            };
                            let _ = tx.send(UiBgEvent::UploadFinished {
                                cancel,
                                toast: Some(msg),
                            });
                            return;
                        }
                    }
                }
                let _ = tx.send(UiBgEvent::UploadFinished {
                    cancel,
                    toast: Some(format!("Uploaded {label} ({total} file(s))")),
                });
            });
    }

    fn touch_bar(&mut self) {
        self.last_bar_activity = Instant::now();
        self.bar_collapsed = false;
    }

    fn toggle_pin(&mut self) {
        self.bar_pinned = !self.bar_pinned;
        self.last_bar_activity = Instant::now();
        let pinned = self.bar_pinned;
        let _ = thread::Builder::new()
            .name("infinigpu-save-cfg".into())
            .spawn(move || {
                update_saved_config(|saved| saved.toolbar_pinned = pinned);
            });
        self.show_toast(if self.bar_pinned {
            "Toolbar pinned"
        } else {
            "Toolbar unpinned (auto-hide after 3s)"
        });
    }

    fn toggle_audio_mute(&mut self) {
        let muted_opt = self
            .shared
            .audio
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|a| a.toggle_mute()));
        if let Some(muted) = muted_opt {
            self.audio_muted = muted;
            self.show_toast(if muted {
                "Audio muted"
            } else {
                "Audio unmuted"
            });
        }
    }

    fn toggle_grab(&mut self, window: &Window) {
        if self.grabber.is_active() {
            self.release_all_keys();
            self.grabber.release(None);
            self.show_toast("Input capture released");
        } else {
            let tx = self.input_tx.clone();
            let ui_tx = Mutex::new(self.ui_bg_tx.clone());
            let on_release = Arc::new(move || {
                if let Ok(sender) = ui_tx.lock() {
                    let _ = sender.send(UiBgEvent::ReleaseGrab);
                }
            });
            self.grabber.acquire_with_handles(window, tx, on_release);
            self.show_toast("Keyboard captured — press Ctrl+Alt+G to release");
        }
        self.touch_bar();
    }

    fn rescan_audio_devices(&mut self) {
        if self.audio_scanning {
            return;
        }
        self.audio_scanning = true;
        if let Some(cur_out) = self
            .shared
            .audio
            .lock()
            .ok()
            .and_then(|g| g.as_ref().and_then(|a| a.current_device_name()))
        {
            self.selected_output_device = Some(cur_out);
        }
        if let Some(cur_in) = self
            .shared
            .mic
            .lock()
            .ok()
            .and_then(|g| g.as_ref().and_then(|m| m.current_device_name()))
        {
            self.selected_input_device = Some(cur_in);
        }
        let ui_tx = self.ui_bg_tx.clone();
        let _ = thread::Builder::new()
            .name("infinigpu-audio-scan".into())
            .spawn(move || {
                let outputs = list_output_devices();
                let inputs = list_input_devices();
                let _ = ui_tx.send(UiBgEvent::AudioDevicesScanned { outputs, inputs });
            });
    }

    fn select_output_device(&mut self, name: Option<String>) {
        self.selected_output_device = name.clone();
        let label = name
            .as_deref()
            .unwrap_or("System Default")
            .to_string();
        if let Some(audio) = self.shared.audio.lock().ok().and_then(|g| g.clone()) {
            let _ = thread::Builder::new()
                .name("infinigpu-audio-out".into())
                .spawn(move || audio.set_output_device(name));
        }
        self.show_toast(format!("Audio output: {label}"));
    }

    fn select_input_device(&mut self, name: Option<String>) {
        self.selected_input_device = name.clone();
        let label = name
            .as_deref()
            .unwrap_or("System Default")
            .to_string();
        if let Some(mic) = self.shared.mic.lock().ok().and_then(|g| g.clone()) {
            let _ = thread::Builder::new()
                .name("infinigpu-audio-in".into())
                .spawn(move || mic.set_input_device(name));
        }
        self.show_toast(format!("Microphone: {label}"));
    }

    fn toggle_relative_mouse(&mut self, window: &Window) {
        let next = !self.grabber.is_relative_mouse();
        self.grabber.set_relative_mouse(next);
        self.shared.relative_mouse.store(next, Ordering::Relaxed);
        if self.grabber.is_mouse_active() {
            // Re-acquire pointer constraint so Wayland switches between confine_pointer and lock_pointer.
            self.grabber.release_mouse_handles();
            let _ = self
                .grabber
                .acquire_mouse_handles_with_input(window, self.input_tx.clone());
        }
        self.show_toast(if next {
            "Relative mouse enabled (FPS / 3D mode)"
        } else {
            "Relative mouse disabled (absolute mode)"
        });
        self.touch_bar();
    }

    fn toggle_mouse_grab(&mut self, window: &Window) {
        if self.grabber.is_mouse_active() {
            self.grabber.release_mouse_handles();
            self.show_toast("Mouse capture released");
        } else if self
            .grabber
            .acquire_mouse_handles_with_input(window, self.input_tx.clone())
        {
            let rel = self.shared.relative_mouse.load(Ordering::Relaxed);
            self.grabber.set_relative_mouse(rel);
            self.show_toast("Mouse captured — press Ctrl+Alt+G to release");
        } else {
            self.show_toast("Mouse capture unavailable on this display server");
        }
        self.touch_bar();
    }

    fn open_or_toggle_popover(&mut self, target: ActivePopover) {
        self.touch_bar();
        self.power_confirm = PowerConfirm::None;
        if self.popover == target {
            self.popover = ActivePopover::None;
        } else {
            self.release_all_keys();
            if self.grabber.is_active() || self.grabber.is_mouse_active() {
                self.grabber.release(None);
            }
            self.popover = target;
            if target == ActivePopover::Usb {
                self.rescan_usb_devices();
            } else if target == ActivePopover::Audio {
                self.rescan_audio_devices();
            }
        }
    }

    fn disconnect(&mut self, window: &mut Window) {
        self.release_all_keys();
        self.grabber.release(None);
        self.stop_flag.store(true, Ordering::SeqCst);
        window.remove_window();
    }

    fn handle_key_down(&mut self, ev: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let key_lower = ev.keystroke.key.to_ascii_lowercase();
        let mods = ev.keystroke.modifiers;

        if key_lower == "escape" && self.popover != ActivePopover::None {
            self.popover = ActivePopover::None;
            self.power_confirm = PowerConfirm::None;
            self.last_bar_activity = Instant::now();
            cx.notify();
            return;
        }

        // Ctrl+Alt+T: show/hide floating toolbar pill
        if mods.control && mods.alt && key_lower == "t" {
            self.bar_collapsed = !self.bar_collapsed;
            self.last_bar_activity = Instant::now();
            if self.bar_collapsed {
                self.popover = ActivePopover::None;
            }
            cx.notify();
            return;
        }

        // Ctrl+Alt+P: pin/unpin toolbar
        if mods.control && mods.alt && key_lower == "p" {
            self.toggle_pin();
            cx.notify();
            return;
        }

        // Ctrl+Alt+G: release/toggle keyboard & mouse capture
        if mods.control && mods.alt && key_lower == "g" {
            if self.grabber.is_active() || self.grabber.is_mouse_active() {
                self.release_all_keys();
                self.grabber.release(None);
                self.show_toast("Input capture released");
            } else {
                self.toggle_grab(window);
            }
            cx.notify();
            return;
        }

        // Ctrl+Alt+M: toggle mouse capture
        if mods.control && mods.alt && key_lower == "m" {
            self.toggle_mouse_grab(window);
            cx.notify();
            return;
        }

        // F11 (when not grabbed) or Ctrl+Alt+F: toggle fullscreen
        if (key_lower == "f11" && !self.grabber.is_active())
            || (mods.control && mods.alt && key_lower == "f")
        {
            window.toggle_fullscreen();
            cx.notify();
            return;
        }

        if self.popover != ActivePopover::None {
            self.release_all_keys();
            return;
        }

        // Sync host clipboard right before forwarding Ctrl+V / Cmd+V / Shift+Insert
        // so text and PNG images are already in the guest clipboard when paste triggers.
        if !ev.is_held
            && (((mods.control || mods.platform) && key_lower == "v")
                || (mods.shift && key_lower == "insert"))
        {
            self.sync_host_clipboard_before_paste();
        }

        if let Some(scancode) = gpui_key_to_xt_scancode(&key_lower) {
            // Deduplicate OS auto-repeat events; the guest OS handles key repeat natively.
            if ev.is_held || self.pressed_scancodes.contains(&scancode) {
                return;
            }
            self.key_to_scancode.insert(key_lower, scancode);
            self.pressed_scancodes.insert(scancode);
            self.send_input(InputEvent::Key {
                scancode,
                pressed: true,
            });
        }
    }

    fn handle_key_up(&mut self, ev: &KeyUpEvent, _window: &mut Window, _cx: &mut Context<Self>) {
        let key_lower = ev.keystroke.key.to_ascii_lowercase();
        let scancode = self
            .key_to_scancode
            .remove(&key_lower)
            .or_else(|| gpui_key_to_xt_scancode(&key_lower));
        if let Some(scancode) = scancode {
            // Always release a key that was previously pressed, even if a popover opened meanwhile.
            if self.pressed_scancodes.remove(&scancode) || self.popover == ActivePopover::None {
                self.send_input(InputEvent::Key {
                    scancode,
                    pressed: false,
                });
            }
        }
    }

    fn handle_modifiers_changed(
        &mut self,
        ev: &ModifiersChangedEvent,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) {
        if self.popover != ActivePopover::None {
            self.last_modifiers = ev.modifiers;
            return;
        }
        let prev = self.last_modifiers;
        let next = ev.modifiers;
        let pairs: &[(bool, bool, u32)] = &[
            (prev.shift, next.shift, 0x2A),
            (prev.control, next.control, 0x1D),
            (prev.alt, next.alt, 0x38),
            (prev.platform, next.platform, 0xDB),
        ];
        for &(was, is_now, scancode) in pairs {
            if was != is_now {
                if is_now {
                    self.pressed_scancodes.insert(scancode);
                } else {
                    self.pressed_scancodes.remove(&scancode);
                }
                self.send_input(InputEvent::Key {
                    scancode,
                    pressed: is_now,
                });
            }
        }
        self.last_modifiers = next;
    }

    fn handle_canvas_mouse_move(
        &mut self,
        ev: &MouseMoveEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let pos_x = f32::from(ev.position.x);
        let pos_y = f32::from(ev.position.y);
        self.last_cursor_pos = Some((pos_x, pos_y));
        let win_w = f32::from(window.viewport_size().width);
        let near_center = (pos_x - win_w * 0.5).abs() <= 420.0;
        let was_over = self.cursor_over_bar;
        self.cursor_over_bar = pos_y <= BAR_HOVER_ZONE_Y && near_center;
        if pos_y <= BAR_REVEAL_ZONE_Y && self.bar_collapsed {
            self.touch_bar();
            cx.notify();
        } else if self.cursor_over_bar || was_over {
            self.last_bar_activity = Instant::now();
        }

        let over_ui = self.cursor_over_bar || self.popover != ActivePopover::None;
        let native_cursor = self.grabber.has_native_custom_cursor();
        let relative_grab = self.grabber.is_mouse_active() && self.grabber.is_relative_mouse();
        let cursor_policy = compute_canvas_cursor_policy(
            self.connected,
            self.session_finished,
            over_ui,
            self.remote_cursor_visible,
            native_cursor,
            self.remote_cursor_image.is_some(),
            relative_grab,
        );
        self.grabber
            .set_custom_cursor_enabled(cursor_policy.enable_native_custom);
        self.grabber
            .set_cursor_hidden(window, cursor_policy.hide_local_cursor);
        // Zero-repaint hot path: only trigger a GPUI window redraw on mouse move when
        // using the non-native DOM cursor fallback (NEVER when native OS cursor or
        // guest framebuffer cursor is active!).
        if cursor_policy.show_dom_cursor {
            cx.notify();
        }

        if self.popover != ActivePopover::None {
            return;
        }
        if self.grabber.is_mouse_active() && self.grabber.is_relative_mouse() {
            return;
        }
        let (x, y) = self.map_point_to_stream(ev.position, window);
        self.send_input(InputEvent::MouseMove {
            x,
            y,
            absolute: true,
        });
    }

    fn handle_canvas_mouse_down(
        &mut self,
        ev: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.focus_handle.focus(window, cx);
        if self.popover != ActivePopover::None {
            self.popover = ActivePopover::None;
            cx.notify();
            return;
        }
        if !(self.grabber.is_mouse_active() && self.grabber.is_relative_mouse()) {
            let (x, y) = self.map_point_to_stream(ev.position, window);
            self.send_input(InputEvent::MouseMove {
                x,
                y,
                absolute: true,
            });
        }
        self.send_input(InputEvent::MouseButton {
            button: mouse_button_to_proto(ev.button),
            pressed: true,
        });
    }

    fn handle_canvas_mouse_up(
        &mut self,
        ev: &MouseUpEvent,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) {
        if self.popover != ActivePopover::None {
            return;
        }
        self.send_input(InputEvent::MouseButton {
            button: mouse_button_to_proto(ev.button),
            pressed: false,
        });
    }

    fn handle_canvas_scroll(
        &mut self,
        ev: &ScrollEvent,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) {
        if self.popover != ActivePopover::None {
            return;
        }
        let (add_x, add_y) = match ev.delta {
            ScrollDelta::Lines(pt) => ((pt.x as f64) * 120.0, (pt.y as f64) * 120.0),
            ScrollDelta::Pixels(pt) => ((f32::from(pt.x) as f64) * 8.0, (f32::from(pt.y) as f64) * 8.0),
        };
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
    }

    fn active_usb_snapshot(&self) -> Vec<(u8, u16, u16, String)> {
        self.shared
            .active_usb
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    fn render_floating_pill(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let fps = self.shared.live_fps_x10.load(Ordering::Relaxed) as f32 / 10.0;
        let rtt_ms = self.shared.latest_rtt_us.load(Ordering::Relaxed) as f32 / 1000.0;
        let usb_count = self.active_usb_snapshot().len();
        let usb_open = self.popover == ActivePopover::Usb;
        let audio_open = self.popover == ActivePopover::Audio;
        let files_open = self.popover == ActivePopover::Files;
        let display_open = self.popover == ActivePopover::Display;
        let sharing_active = self.active_dir_share.is_some();
        let grab_active = self.grabber.is_active();
        let mouse_active = self.grabber.is_mouse_active();
        let relative_mouse = self.grabber.is_relative_mouse();
        let capture_active = grab_active || mouse_active;
        let hud_open = self.hud_visible;
        let audio_muted = self.audio_muted;
        let pinned = self.bar_pinned;

        let status_dot_color = if self.connected {
            rgb(ACCENT_EMERALD)
        } else {
            rgb(ACCENT_AMBER)
        };

        let stats_text = if self.connected {
            if rtt_ms > 0.05 {
                format!("{rtt_ms:.0}ms · {fps:.0}fps")
            } else {
                format!("{fps:.0}fps")
            }
        } else {
            "Connecting…".to_string()
        };

        div()
            .absolute()
            .top(px(10.0))
            .left_0()
            .right_0()
            .flex()
            .flex_row()
            .justify_center()
            .child(
                div()
                    .id("floating-toolbar-pill")
                    .occlude()
                    .h(px(TOP_BAR_HEIGHT))
                    .rounded_full()
                    .bg(rgba(0x141722e6))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .shadow_lg()
                    .px_3()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_1p5()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    // Status + RTT/FPS (click toggles HUD)
                    .child(
                        div()
                            .id("btn-hud")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_1p5()
                            .border_1()
                            .bg(if hud_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if hud_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_xs()
                            .text_color(rgb(TEXT_PRIMARY))
                            .hover(|s| {
                                s.bg(if hud_open {
                                    rgb(ACCENT_PURPLE_HOVER)
                                } else {
                                    rgb(BG_HOVER)
                                })
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.hud_visible = !this.hud_visible;
                                this.touch_bar();
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .w(px(7.0))
                                    .h(px(7.0))
                                    .rounded_full()
                                    .bg(status_dot_color),
                            )
                            .child(stats_text)
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_MUTED))
                                    .child("HUD"),
                            ),
                    )
                    // USB button
                    .child(
                        div()
                            .id("btn-usb")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_1()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .border_1()
                            .bg(if usb_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if usb_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(rgb(TEXT_PRIMARY))
                            .hover(|s| {
                                s.bg(if usb_open {
                                    rgb(ACCENT_PURPLE_HOVER)
                                } else {
                                    rgb(BG_HOVER)
                                })
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_or_toggle_popover(ActivePopover::Usb);
                                cx.notify();
                            }))
                            .child("USB")
                            .when(usb_count > 0, |el| {
                                el.child(
                                    div()
                                        .px_1p5()
                                        .py(px(0.5))
                                        .rounded_full()
                                        .bg(rgb(ACCENT_EMERALD))
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(BG_APP))
                                        .child(usb_count.to_string()),
                                )
                            }),
                    )
                    // Mic toggle
                    .child(
                        div()
                            .id("btn-mic")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_1()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .border_1()
                            .bg(if self.mic_enabled {
                                rgb(ACCENT_EMERALD_DARK)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if self.mic_enabled {
                                rgb(ACCENT_EMERALD)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(if self.mic_enabled {
                                rgb(ACCENT_EMERALD)
                            } else {
                                rgb(TEXT_SECONDARY)
                            })
                            .hover(|s| {
                                s.bg(if self.mic_enabled {
                                    rgb(ACCENT_EMERALD_DARK)
                                } else {
                                    rgb(BG_HOVER)
                                })
                            })
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.open_or_toggle_popover(ActivePopover::Audio);
                                    cx.notify();
                                }),
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_mic();
                                this.touch_bar();
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .w(px(6.0))
                                    .h(px(6.0))
                                    .rounded_full()
                                    .bg(if self.mic_enabled {
                                        rgb(ACCENT_EMERALD)
                                    } else {
                                        rgb(TEXT_MUTED)
                                    }),
                            )
                            .child(if self.mic_enabled { "Mic On" } else { "Mic" }),
                    )
                    // Audio mute toggle
                    .child(
                        div()
                            .id("btn-audio")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .border_1()
                            .bg(if audio_muted {
                                rgb(ACCENT_RED_DARK)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if audio_muted {
                                rgb(ACCENT_RED)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(if audio_muted {
                                rgb(ACCENT_RED)
                            } else {
                                rgb(TEXT_PRIMARY)
                            })
                            .hover(|s| s.bg(rgb(BG_HOVER)))
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.open_or_toggle_popover(ActivePopover::Audio);
                                    cx.notify();
                                }),
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_audio_mute();
                                this.touch_bar();
                                cx.notify();
                            }))
                            .child(if audio_muted { "Muted" } else { "Audio" }),
                    )
                    // Audio device selector chevron
                    .child(
                        div()
                            .id("btn-audio-menu")
                            .px(px(6.0))
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .text_xs()
                            .border_1()
                            .bg(if audio_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if audio_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(rgb(TEXT_SECONDARY))
                            .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_or_toggle_popover(ActivePopover::Audio);
                                cx.notify();
                            }))
                            .child("▾"),
                    )
                    // Files button
                    .child(
                        div()
                            .id("btn-files")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_1()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .border_1()
                            .bg(if files_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if files_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(rgb(TEXT_PRIMARY))
                            .hover(|s| {
                                s.bg(if files_open {
                                    rgb(ACCENT_PURPLE_HOVER)
                                } else {
                                    rgb(BG_HOVER)
                                })
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_or_toggle_popover(ActivePopover::Files);
                                cx.notify();
                            }))
                            .child("Files")
                            .when(sharing_active, |el| {
                                el.child(
                                    div()
                                        .w(px(6.0))
                                        .h(px(6.0))
                                        .rounded_full()
                                        .bg(rgb(ACCENT_EMERALD)),
                                )
                            }),
                    )
                    // Display menu button
                    .child(
                        div()
                            .id("btn-display")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .border_1()
                            .bg(if display_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if display_open {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(rgb(TEXT_PRIMARY))
                            .hover(|s| {
                                s.bg(if display_open {
                                    rgb(ACCENT_PURPLE_HOVER)
                                } else {
                                    rgb(BG_HOVER)
                                })
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_or_toggle_popover(ActivePopover::Display);
                                cx.notify();
                            }))
                            .child("Display"),
                    )
                    // Keyboard Grab toggle
                    .child(
                        div()
                            .id("btn-grab")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .border_1()
                            .bg(if grab_active {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if grab_active {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(rgb(TEXT_PRIMARY))
                            .hover(|s| {
                                s.bg(if grab_active {
                                    rgb(ACCENT_PURPLE_HOVER)
                                } else {
                                    rgb(BG_HOVER)
                                })
                            })
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.toggle_grab(window);
                                cx.notify();
                            }))
                            .child(if grab_active { "Keys On" } else { "Keys" }),
                    )
                    // Mouse Capture toggle
                    .child(
                        div()
                            .id("btn-mouse-grab")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .border_1()
                            .bg(if mouse_active {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if mouse_active {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(rgb(TEXT_PRIMARY))
                            .hover(|s| {
                                s.bg(if mouse_active {
                                    rgb(ACCENT_PURPLE_HOVER)
                                } else {
                                    rgb(BG_HOVER)
                                })
                            })
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.toggle_mouse_grab(window);
                                cx.notify();
                            }))
                            .child(if mouse_active {
                                if relative_mouse {
                                    "Mouse (Rel)"
                                } else {
                                    "Mouse On"
                                }
                            } else {
                                "Mouse"
                            }),
                    )
                    // Relative mouse mode toggle (visible while mouse is captured)
                    .when(mouse_active, |el| {
                        el.child(
                            div()
                                .id("btn-mouse-rel")
                                .px_2()
                                .py(px(4.0))
                                .rounded_full()
                                .cursor_pointer()
                                .text_xs()
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .border_1()
                                .bg(if relative_mouse {
                                    rgb(ACCENT_EMERALD_DARK)
                                } else {
                                    rgb(BG_ELEVATED)
                                })
                                .border_color(if relative_mouse {
                                    rgb(ACCENT_EMERALD)
                                } else {
                                    rgb(BORDER_SUBTLE)
                                })
                                .text_color(if relative_mouse {
                                    rgb(ACCENT_EMERALD)
                                } else {
                                    rgb(TEXT_SECONDARY)
                                })
                                .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.toggle_relative_mouse(window);
                                    cx.notify();
                                }))
                                .child("Rel"),
                        )
                    })
                    // Visible release shortcut hint whenever keyboard or mouse is captured
                    .when(capture_active, |el| {
                        el.child(
                            div()
                                .px_2()
                                .py(px(2.0))
                                .rounded_full()
                                .bg(rgb(BG_APP))
                                .border_1()
                                .border_color(rgb(ACCENT_AMBER))
                                .text_xs()
                                .text_color(rgb(ACCENT_AMBER))
                                .child("Release: Ctrl+Alt+G"),
                        )
                    })
                    // Pin / Unpin
                    .child(
                        div()
                            .id("btn-pin")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .text_xs()
                            .border_1()
                            .bg(if pinned {
                                rgb(BG_HOVER)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if pinned {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(if pinned {
                                rgb(TEXT_PRIMARY)
                            } else {
                                rgb(TEXT_SECONDARY)
                            })
                            .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_pin();
                                cx.notify();
                            }))
                            .child(if pinned { "Pinned" } else { "Pin" }),
                    )
                    // Power menu (Restart / Power Off)
                    .child({
                        let power_open = self.popover == ActivePopover::Power;
                        div()
                            .id("btn-power")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .text_xs()
                            .border_1()
                            .bg(if power_open {
                                rgb(BG_HOVER)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_color(if power_open {
                                rgb(ACCENT_AMBER)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .text_color(if power_open {
                                rgb(TEXT_PRIMARY)
                            } else {
                                rgb(TEXT_SECONDARY)
                            })
                            .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_or_toggle_popover(ActivePopover::Power);
                                cx.notify();
                            }))
                            .child("Power")
                    })
                    // Disconnect
                    .child(
                        div()
                            .id("btn-disconnect")
                            .px_2()
                            .py(px(4.0))
                            .rounded_full()
                            .cursor_pointer()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .border_1()
                            .bg(rgb(ACCENT_RED_DARK))
                            .border_color(rgb(ACCENT_RED))
                            .text_color(rgb(ACCENT_RED))
                            .hover(|s| s.bg(rgb(ACCENT_RED)).text_color(rgb(TEXT_PRIMARY)))
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.disconnect(window);
                                cx.notify();
                            }))
                            .child("Disconnect"),
                    ),
            )
    }

    fn render_hud_overlay(&self) -> impl IntoElement {
        let (sw, sh) = self
            .shared
            .stream_size
            .lock()
            .map(|g| *g)
            .unwrap_or((1280, 720));
        let fps = self.shared.live_fps_x10.load(Ordering::Relaxed) as f32 / 10.0;
        let rtt_ms = self.shared.latest_rtt_us.load(Ordering::Relaxed) as f32 / 1000.0;
        let enc_ms = self.shared.encode_us.load(Ordering::Relaxed) as f32 / 1000.0;
        let dropped = self.shared.dropped_frames.load(Ordering::Relaxed);
        let tls = self.shared.tls_active.load(Ordering::Relaxed);
        let codec = self.shared.codec_label();
        let live_bitrate_kbps = self.shared.live_bitrate_kbps.load(Ordering::Relaxed);
        let live_bitrate = format_live_bitrate(live_bitrate_kbps);
        let target_bitrate_kbps = self.shared.target_bitrate_kbps.load(Ordering::Relaxed);
        let monitor_count = self.shared.monitors.lock().map(|g| g.len()).unwrap_or(0);
        let selected_monitor = self.shared.selected_monitor.load(Ordering::Relaxed);
        let target_suffix = if target_bitrate_kbps > 0 {
            format!(" (cap {})", format_live_bitrate(target_bitrate_kbps))
        } else {
            String::new()
        };
        let monitor_suffix = if monitor_count > 1 {
            format!(" · Display {}", selected_monitor + 1)
        } else {
            String::new()
        };
        let gpu = self
            .shared
            .gpu_name
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let gpu_line = if gpu.is_empty() {
            "GPU: —".to_string()
        } else {
            format!("GPU: {gpu}")
        };
        let tls_line = if tls {
            format!("TLS · Drop: {dropped} frames")
        } else {
            format!("Plaintext (local) · Drop: {dropped} frames")
        };

        div()
            .absolute()
            .top(px(14.0))
            .left(px(14.0))
            .px_3()
            .py_2()
            .rounded_md()
            .bg(rgba(0x0c0e14cc))
            .border_1()
            .border_color(rgb(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(2.0))
            .text_xs()
            .text_color(rgb(TEXT_PRIMARY))
            .child(format!(
                "{codec} · {sw}×{sh} @ {fps:.1} fps{monitor_suffix}"
            ))
            .child(
                div()
                    .text_color(rgb(TEXT_SECONDARY))
                    .child(format!(
                        "RTT {rtt_ms:.1} ms · Encode {enc_ms:.1} ms · {live_bitrate}{target_suffix}"
                    )),
            )
            .child(div().text_color(rgb(TEXT_SECONDARY)).child(gpu_line))
            .child(
                div()
                    .text_color(if tls {
                        rgb(ACCENT_EMERALD)
                    } else {
                        rgb(ACCENT_AMBER)
                    })
                    .child(tls_line),
            )
    }

    fn render_collapsed_pill(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let usb_count = self.active_usb_snapshot().len();
        let capture_active = self.grabber.is_active() || self.grabber.is_mouse_active();
        let has_badges = usb_count > 0 || self.mic_enabled || capture_active;

        div()
            .absolute()
            .top(px(6.0))
            .left_0()
            .right_0()
            .flex()
            .flex_row()
            .justify_center()
            .child(
                div()
                    .id("btn-show-bar")
                    .occlude()
                    .cursor_pointer()
                    .rounded_full()
                    .bg(if has_badges {
                        rgba(0x141722d9)
                    } else {
                        rgba(0x94a3b859)
                    })
                    .when(has_badges, |el| {
                        el.px_2p5()
                            .py(px(3.0))
                            .border_1()
                            .border_color(rgb(BORDER_SUBTLE))
                            .shadow_md()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_1p5()
                            .text_xs()
                            .text_color(rgb(TEXT_PRIMARY))
                    })
                    .when(!has_badges, |el| el.w(px(48.0)).h(px(4.0)))
                    .hover(|s| s.bg(rgb(BG_HOVER)))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.touch_bar();
                        cx.notify();
                    }))
                    .when(has_badges, |el| {
                        el.child(
                            div()
                                .w(px(18.0))
                                .h(px(3.0))
                                .rounded_full()
                                .bg(rgb(TEXT_MUTED)),
                        )
                    })
                    .when(self.mic_enabled, |el| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(rgb(ACCENT_EMERALD))
                                .child("MIC"),
                        )
                    })
                    .when(usb_count > 0, |el| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(rgb(ACCENT_EMERALD))
                                .child(format!("{usb_count} USB")),
                        )
                    })
                    .when(capture_active, |el| {
                        el.child(
                            div()
                                .text_xs()
                                .text_color(rgb(ACCENT_AMBER))
                                .child("Captured (Ctrl+Alt+G)"),
                        )
                    }),
            )
    }

    fn render_usb_popover(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let active_usb = self.active_usb_snapshot();
        let slots_full = active_usb.len() >= MAX_USB_SLOTS;

        let mut rows = Vec::new();

        // First render all locally discovered USB devices, marking those currently attached.
        for (idx, dev) in self.usb_devices.iter().enumerate() {
            let attached_slot = active_usb
                .iter()
                .find(|(_, v, p, _)| *v == dev.vendor_id && *p == dev.product_id)
                .map(|(slot, _, _, _)| *slot);
            let vid = dev.vendor_id;
            let pid = dev.product_id;
            let name = dev.display_name();
            let meta = format!("{} · {}", dev.vid_pid_string(), dev.class_name());

            let action_btn = if let Some(slot) = attached_slot {
                div()
                    .id(("usb-detach", idx))
                    .px_2p5()
                    .py(px(4.0))
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(ACCENT_RED_DARK))
                    .border_1()
                    .border_color(rgb(ACCENT_RED))
                    .text_xs()
                    .font_weight(gpui::FontWeight::MEDIUM)
                    .text_color(rgb(TEXT_PRIMARY))
                    .hover(|s| s.bg(rgb(ACCENT_RED)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.detach_usb_slot(slot);
                        cx.notify();
                    }))
                    .child("Disconnect")
            } else if slots_full {
                div()
                    .id(("usb-full", idx))
                    .px_2p5()
                    .py(px(4.0))
                    .rounded_md()
                    .bg(rgb(BG_SURFACE))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .text_xs()
                    .text_color(rgb(TEXT_MUTED))
                    .child("Slots full")
            } else {
                div()
                    .id(("usb-attach", idx))
                    .px_2p5()
                    .py(px(4.0))
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(ACCENT_PURPLE))
                    .text_xs()
                    .font_weight(gpui::FontWeight::MEDIUM)
                    .text_color(rgb(TEXT_PRIMARY))
                    .hover(|s| s.bg(rgb(ACCENT_PURPLE_HOVER)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.attach_usb(vid, pid);
                        cx.notify();
                    }))
                    .child("Connect")
            };

            rows.push(
                div()
                    .w_full()
                    .px_2p5()
                    .py_2()
                    .rounded_md()
                    .bg(rgb(BG_ELEVATED))
                    .border_1()
                    .border_color(if attached_slot.is_some() {
                        rgb(ACCENT_EMERALD)
                    } else {
                        rgb(BORDER_SUBTLE)
                    })
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .overflow_hidden()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(name),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(if attached_slot.is_some() {
                                        rgb(ACCENT_EMERALD)
                                    } else {
                                        rgb(TEXT_MUTED)
                                    })
                                    .child(if let Some(slot) = attached_slot {
                                        format!("Connected (slot {slot}) · {meta}")
                                    } else {
                                        meta
                                    }),
                            ),
                    )
                    .child(div().flex_shrink_0().child(action_btn)),
            );
        }

        // Also show any active USB slot not present in the latest local scan (e.g., hot-unplugged).
        for (slot, vid, pid, label) in &active_usb {
            let in_list = self
                .usb_devices
                .iter()
                .any(|d| d.vendor_id == *vid && d.product_id == *pid);
            if in_list {
                continue;
            }
            let slot_val = *slot;
            rows.push(
                div()
                    .w_full()
                    .px_2p5()
                    .py_2()
                    .rounded_md()
                    .bg(rgb(BG_ELEVATED))
                    .border_1()
                    .border_color(rgb(ACCENT_EMERALD))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(label.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(ACCENT_EMERALD))
                                    .child(format!("Connected (slot {slot_val}) · {vid:04x}:{pid:04x}")),
                            ),
                    )
                    .child(
                        div()
                            .id(("usb-detach-orphan", slot_val as usize))
                            .px_2p5()
                            .py(px(4.0))
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(ACCENT_RED_DARK))
                            .border_1()
                            .border_color(rgb(ACCENT_RED))
                            .text_xs()
                            .text_color(rgb(TEXT_PRIMARY))
                            .hover(|s| s.bg(rgb(ACCENT_RED)))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.detach_usb_slot(slot_val);
                                cx.notify();
                            }))
                            .child("Disconnect"),
                    ),
            );
        }

        div()
            .absolute()
            .top(px(TOP_BAR_HEIGHT + 16.0))
            .occlude()
            .right(px(12.0))
            .w(px(390.0))
            .max_h(px(460.0))
            .bg(rgb(BG_SURFACE))
            .border_1()
            .border_color(rgb(BORDER_SUBTLE))
            .rounded_lg()
            .shadow_lg()
            .p_3()
            .flex()
            .flex_col()
            .gap_2p5()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            // Header
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child("USB Devices"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_MUTED))
                                    .child(format!("{}/{MAX_USB_SLOTS} active", active_usb.len())),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_1p5()
                            .child(
                                div()
                                    .id("btn-usb-rescan")
                                    .px_2()
                                    .py(px(3.0))
                                    .rounded_md()
                                    .cursor_pointer()
                                    .bg(rgb(BG_ELEVATED))
                                    .border_1()
                                    .border_color(rgb(BORDER_SUBTLE))
                                    .text_xs()
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.rescan_usb_devices();
                                        cx.notify();
                                    }))
                                    .child(if self.usb_scanning { "Scanning…" } else { "Rescan" }),
                            )
                            .child(
                                div()
                                    .id("btn-usb-close")
                                    .w(px(24.0))
                                    .h(px(24.0))
                                    .rounded_md()
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_sm()
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.popover = ActivePopover::None;
                                        cx.notify();
                                    }))
                                    .child("×"),
                            ),
                    ),
            )
            // Scrollable device list
            .child(
                div()
                    .id("usb-device-list")
                    .max_h(px(300.0))
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap_1p5()
                    .when(rows.is_empty(), |el| {
                        el.child(
                            div()
                                .py_4()
                                .text_xs()
                                .text_color(rgb(TEXT_MUTED))
                                .text_center()
                                .child(if self.usb_scanning {
                                    "Scanning local USB devices…"
                                } else {
                                    "No non-hub USB devices detected."
                                }),
                        )
                    })
                    .children(rows),
            )
            // Footer note
            .child(
                div()
                    .pt_1p5()
                    .border_t_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .text_xs()
                    .text_color(rgb(TEXT_MUTED))
                    .child(format!(
                        "Supports Xbox/PS controllers, USB headsets, flash drives (max {MAX_USB_SLOTS} devices)"
                    )),
            )
    }

    fn render_files_popover(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let shared_dir_text = self
            .active_dir_share
            .as_ref()
            .map(|(p, _)| p.display().to_string());

        div()
            .absolute()
            .top(px(TOP_BAR_HEIGHT + 16.0))
            .occlude()
            .right(px(12.0))
            .w(px(390.0))
            .max_h(px(480.0))
            .bg(rgb(BG_SURFACE))
            .border_1()
            .border_color(rgb(BORDER_SUBTLE))
            .rounded_lg()
            .shadow_lg()
            .p_3()
            .flex()
            .flex_col()
            .gap_2p5()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            // Header
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child("Files & Folders"),
                    )
                    .child(
                        div()
                            .id("btn-files-close")
                            .w(px(24.0))
                            .h(px(24.0))
                            .rounded_md()
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_sm()
                            .text_color(rgb(TEXT_SECONDARY))
                            .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.popover = ActivePopover::None;
                                cx.notify();
                            }))
                            .child("×"),
                    ),
            )
            // Primary action buttons
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap_2()
                    .child(
                        div()
                            .id("btn-upload-file")
                            .flex_1()
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(ACCENT_PURPLE))
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .text_center()
                            .hover(|s| s.bg(rgb(ACCENT_PURPLE_HOVER)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.trigger_file_upload_picker(cx);
                                cx.notify();
                            }))
                            .child("Upload File to VM…"),
                    )
                    .child(
                        div()
                            .id("btn-share-folder")
                            .flex_1()
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(BG_ELEVATED))
                            .border_1()
                            .border_color(rgb(BORDER_SUBTLE))
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(rgb(TEXT_PRIMARY))
                            .text_center()
                            .hover(|s| s.bg(rgb(BG_HOVER)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.trigger_dir_share_picker(cx);
                                cx.notify();
                            }))
                            .child("Share Local Folder…"),
                    ),
            )
            // Active upload cancel banner
            .when(self.uploading_active && shared_dir_text.is_none(), |el| {
                el.child(
                    div()
                        .px_2p5()
                        .py_2()
                        .rounded_md()
                        .bg(rgb(ACCENT_RED_DARK))
                        .border_1()
                        .border_color(rgb(ACCENT_RED))
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(TEXT_PRIMARY))
                                .child("Upload in progress…"),
                        )
                        .child(
                            div()
                                .id("btn-cancel-upload")
                                .flex_shrink_0()
                                .px_2p5()
                                .py(px(4.0))
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(ACCENT_RED))
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(TEXT_PRIMARY))
                                .hover(|s| s.opacity(0.85))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cancel_active_transfer();
                                    cx.notify();
                                }))
                                .child("Cancel Upload"),
                        ),
                )
            })
            // Active folder share status
            .when_some(shared_dir_text, |el, dir_str| {
                let stop_label = if self.uploading_active {
                    "Cancel Upload"
                } else {
                    "Stop Sharing"
                };
                el.child(
                    div()
                        .px_2p5()
                        .py_2()
                        .rounded_md()
                        .bg(rgb(ACCENT_EMERALD_DARK))
                        .border_1()
                        .border_color(rgb(ACCENT_EMERALD))
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .overflow_hidden()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(ACCENT_EMERALD))
                                        .child(if self.uploading_active {
                                            "Syncing Folder…"
                                        } else {
                                            "Live Folder Sync Active"
                                        }),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(dir_str),
                                ),
                        )
                        .child(
                            div()
                                .id("btn-stop-dir-share")
                                .flex_shrink_0()
                                .px_2p5()
                                .py(px(4.0))
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(ACCENT_RED))
                                .border_1()
                                .border_color(rgb(ACCENT_RED))
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(TEXT_PRIMARY))
                                .hover(|s| s.opacity(0.85))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cancel_active_transfer();
                                    cx.notify();
                                }))
                                .child(stop_label),
                        ),
                )
            })
            // Recent uploads
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_SECONDARY))
                            .child("Recent Uploads"),
                    )
                    .child(
                        div()
                            .id("recent-uploads-list")
                            .max_h(px(160.0))
                            .overflow_y_scroll()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .when(self.recent_uploads.is_empty(), |el| {
                                el.child(
                                    div()
                                        .py_2()
                                        .text_xs()
                                        .text_color(rgb(TEXT_MUTED))
                                        .child("No uploads in this session yet."),
                                )
                            })
                            .children(self.recent_uploads.iter().map(|path| {
                                div()
                                    .px_2()
                                    .py(px(4.0))
                                    .rounded_sm()
                                    .bg(rgb(BG_ELEVATED))
                                    .text_xs()
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .child(path.clone())
                            })),
                    ),
            )
            // Hint
            .child(
                div()
                    .pt_1p5()
                    .border_t_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .text_xs()
                    .text_color(rgb(TEXT_MUTED))
                    .child("Tip: You can also drag & drop any file onto the VM window. Files appear at /mnt/client-share (Linux) or Desktop\\Client-Uploads (Windows)."),
            )
    }

    fn render_audio_popover(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let outputs = self.audio_outputs.clone();
        let inputs = self.audio_inputs.clone();
        let sel_out = self.selected_output_device.clone();
        let sel_in = self.selected_input_device.clone();
        let scanning = self.audio_scanning;

        div()
            .absolute()
            .top(px(TOP_BAR_HEIGHT + 16.0))
            .occlude()
            .left(px(12.0))
            .w(px(300.0))
            .bg(rgb(BG_SURFACE))
            .border_1()
            .border_color(rgb(BORDER_SUBTLE))
            .rounded_lg()
            .shadow_lg()
            .p_3()
            .flex()
            .flex_col()
            .gap_2p5()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            // Header
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child("Audio & Microphone"),
                    )
                    .child(
                        div()
                            .id("btn-audio-close")
                            .w(px(24.0))
                            .h(px(24.0))
                            .rounded_md()
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_sm()
                            .text_color(rgb(TEXT_SECONDARY))
                            .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.popover = ActivePopover::None;
                                cx.notify();
                            }))
                            .child("×"),
                    ),
            )
            // Output devices
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_SECONDARY))
                            .child("Output (Speakers)"),
                    )
                    .child(
                        div()
                            .id("audio-output-list")
                            .max_h(px(130.0))
                            .overflow_y_scroll()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child({
                                let active = sel_out.is_none();
                                div()
                                    .id("audio-out-default")
                                    .flex_shrink_0()
                                    .w_full()
                                    .px_2p5()
                                    .py(px(6.0))
                                    .rounded_md()
                                    .cursor_pointer()
                                    .bg(if active {
                                        rgb(ACCENT_EMERALD_DARK)
                                    } else {
                                        rgb(BG_ELEVATED)
                                    })
                                    .border_1()
                                    .border_color(if active {
                                        rgb(ACCENT_EMERALD)
                                    } else {
                                        rgb(BORDER_SUBTLE)
                                    })
                                    .text_xs()
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .hover(|s| s.bg(rgb(BG_HOVER)))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.select_output_device(None);
                                        cx.notify();
                                    }))
                                    .child("System Default")
                            })
                            .children(outputs.into_iter().enumerate().map(|(idx, dev)| {
                                let active = sel_out.as_deref() == Some(dev.as_str());
                                let dev_click = dev.clone();
                                div()
                                    .id(("audio-out-dev", idx))
                                    .flex_shrink_0()
                                    .w_full()
                                    .px_2p5()
                                    .py(px(6.0))
                                    .rounded_md()
                                    .cursor_pointer()
                                    .bg(if active {
                                        rgb(ACCENT_EMERALD_DARK)
                                    } else {
                                        rgb(BG_ELEVATED)
                                    })
                                    .border_1()
                                    .border_color(if active {
                                        rgb(ACCENT_EMERALD)
                                    } else {
                                        rgb(BORDER_SUBTLE)
                                    })
                                    .text_xs()
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .hover(|s| s.bg(rgb(BG_HOVER)))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_output_device(Some(dev_click.clone()));
                                        cx.notify();
                                    }))
                                    .child(dev)
                            })),
                    ),
            )
            // Input devices
            .child(
                div()
                    .pt_2()
                    .border_t_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(if scanning {
                                "Input (Microphone) · Scanning…"
                            } else {
                                "Input (Microphone)"
                            }),
                    )
                    .child(
                        div()
                            .id("audio-input-list")
                            .max_h(px(130.0))
                            .overflow_y_scroll()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child({
                                let active = sel_in.is_none();
                                div()
                                    .id("audio-in-default")
                                    .flex_shrink_0()
                                    .w_full()
                                    .px_2p5()
                                    .py(px(6.0))
                                    .rounded_md()
                                    .cursor_pointer()
                                    .bg(if active {
                                        rgb(ACCENT_EMERALD_DARK)
                                    } else {
                                        rgb(BG_ELEVATED)
                                    })
                                    .border_1()
                                    .border_color(if active {
                                        rgb(ACCENT_EMERALD)
                                    } else {
                                        rgb(BORDER_SUBTLE)
                                    })
                                    .text_xs()
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .hover(|s| s.bg(rgb(BG_HOVER)))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.select_input_device(None);
                                        cx.notify();
                                    }))
                                    .child("System Default")
                            })
                            .children(inputs.into_iter().enumerate().map(|(idx, dev)| {
                                let active = sel_in.as_deref() == Some(dev.as_str());
                                let dev_click = dev.clone();
                                div()
                                    .id(("audio-in-dev", idx))
                                    .flex_shrink_0()
                                    .w_full()
                                    .px_2p5()
                                    .py(px(6.0))
                                    .rounded_md()
                                    .cursor_pointer()
                                    .bg(if active {
                                        rgb(ACCENT_EMERALD_DARK)
                                    } else {
                                        rgb(BG_ELEVATED)
                                    })
                                    .border_1()
                                    .border_color(if active {
                                        rgb(ACCENT_EMERALD)
                                    } else {
                                        rgb(BORDER_SUBTLE)
                                    })
                                    .text_xs()
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .hover(|s| s.bg(rgb(BG_HOVER)))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_input_device(Some(dev_click.clone()));
                                        cx.notify();
                                    }))
                                    .child(dev)
                            })),
                    ),
            )
    }

    fn render_display_menu(&self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_auto = self.locked_resolution.is_none();
        let is_fullscreen = window.is_fullscreen();
        let monitors = self
            .shared
            .monitors
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let selected_monitor = self.shared.selected_monitor.load(Ordering::Relaxed);
        let fit_label = match self.window_canvas_dimensions(window) {
            Some((w, h)) => format!("Fit Window (Auto · {w}×{h})"),
            None => "Fit Window (Auto)".to_string(),
        };

        div()
            .absolute()
            .top(px(TOP_BAR_HEIGHT + 16.0))
            .occlude()
            .right(px(12.0))
            .w(px(270.0))
            .bg(rgb(BG_SURFACE))
            .border_1()
            .border_color(rgb(BORDER_SUBTLE))
            .rounded_lg()
            .shadow_lg()
            .p_3()
            .flex()
            .flex_col()
            .gap_2()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            // Header
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child("Display"),
                    )
                    .child(
                        div()
                            .id("btn-display-close")
                            .w(px(24.0))
                            .h(px(24.0))
                            .rounded_md()
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_sm()
                            .text_color(rgb(TEXT_SECONDARY))
                            .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.popover = ActivePopover::None;
                                cx.notify();
                            }))
                            .child("×"),
                    ),
            )
            // Fit Window (Auto)
            .child(
                div()
                    .id("btn-display-auto")
                    .w_full()
                    .px_2p5()
                    .py_2()
                    .rounded_md()
                    .cursor_pointer()
                    .bg(if is_auto {
                        rgb(ACCENT_EMERALD_DARK)
                    } else {
                        rgb(BG_ELEVATED)
                    })
                    .border_1()
                    .border_color(if is_auto {
                        rgb(ACCENT_EMERALD)
                    } else {
                        rgb(BORDER_SUBTLE)
                    })
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .font_weight(gpui::FontWeight::MEDIUM)
                    .text_color(rgb(TEXT_PRIMARY))
                    .hover(|s| {
                        if is_auto {
                            s.opacity(0.92)
                        } else {
                            s.bg(rgb(BG_HOVER))
                        }
                    })
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.enable_fit_window(window, cx);
                        this.popover = ActivePopover::None;
                        cx.notify();
                    }))
                    .child(fit_label)
                    .when(is_auto, |el| {
                        el.child(
                            div()
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(ACCENT_EMERALD))
                                .child("Active"),
                        )
                    }),
            )
            // Multi-monitor switcher (when guest exposes monitors)
            .when(!monitors.is_empty(), |el| {
                el.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(TEXT_SECONDARY))
                                .child("Monitors"),
                        )
                        .children(monitors.into_iter().map(|m| {
                            let active = m.id == selected_monitor;
                            let id = m.id;
                            let name = m.name.clone();
                            let label = if m.primary {
                                format!("{} · {}×{} (Primary)", m.name, m.width, m.height)
                            } else {
                                format!("{} · {}×{}", m.name, m.width, m.height)
                            };
                            div()
                                .id(("btn-monitor", id as usize))
                                .w_full()
                                .px_2p5()
                                .py(px(6.0))
                                .rounded_md()
                                .cursor_pointer()
                                .bg(if active {
                                    rgb(ACCENT_PURPLE)
                                } else {
                                    rgb(BG_ELEVATED)
                                })
                                .border_1()
                                .border_color(if active {
                                    rgb(ACCENT_PURPLE)
                                } else {
                                    rgb(BORDER_SUBTLE)
                                })
                                .text_xs()
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_PRIMARY))
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .hover(|s| {
                                    s.bg(if active {
                                        rgb(ACCENT_PURPLE_HOVER)
                                    } else {
                                        rgb(BG_HOVER)
                                    })
                                })
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.shared.selected_monitor.store(id, Ordering::Relaxed);
                                    this.send_input(InputEvent::SelectDisplay { display_id: id });
                                    this.show_toast(format!("Switched to {name}"));
                                    this.popover = ActivePopover::None;
                                    cx.notify();
                                }))
                                .child(label)
                        })),
                )
            })
            // Resolution presets
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_SECONDARY))
                            .child("Resolution"),
                    )
                    .children(RESOLUTION_PRESETS.iter().enumerate().map(|(idx, &(label, w, h))| {
                        let active = self.locked_resolution == Some((w, h));
                        div()
                            .id(("btn-display-preset", idx))
                            .w_full()
                            .px_2p5()
                            .py(px(6.0))
                            .rounded_md()
                            .cursor_pointer()
                            .bg(if active {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BG_ELEVATED)
                            })
                            .border_1()
                            .border_color(if active {
                                rgb(ACCENT_PURPLE)
                            } else {
                                rgb(BORDER_SUBTLE)
                            })
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(rgb(TEXT_PRIMARY))
                            .hover(|s| {
                                s.bg(if active {
                                    rgb(ACCENT_PURPLE_HOVER)
                                } else {
                                    rgb(BG_HOVER)
                                })
                            })
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.set_locked_resolution(w, h, window, cx);
                                this.popover = ActivePopover::None;
                                cx.notify();
                            }))
                            .child(label)
                            .when(active, |el| {
                                el.child(
                                    div()
                                        .w(px(6.0))
                                        .h(px(6.0))
                                        .rounded_full()
                                        .bg(rgb(TEXT_PRIMARY)),
                                )
                            })
                    })),
            )
            // Toggle Fullscreen
            .child(
                div()
                    .pt_2()
                    .border_t_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .child(
                        div()
                            .id("btn-display-fullscreen")
                            .w_full()
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(BG_ELEVATED))
                            .border_1()
                            .border_color(rgb(BORDER_SUBTLE))
                            .text_xs()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(rgb(TEXT_PRIMARY))
                            .text_center()
                            .hover(|s| s.bg(rgb(BG_HOVER)))
                            .on_click(cx.listener(|this, _, window, cx| {
                                window.toggle_fullscreen();
                                this.popover = ActivePopover::None;
                                cx.notify();
                            }))
                            .child(if is_fullscreen {
                                "Exit Fullscreen"
                            } else {
                                "Toggle Fullscreen"
                            }),
                    ),
            )
    }

    fn trigger_power_action(&mut self, action: PowerConfirm) {
        if self.power_busy {
            return;
        }
        let (Some(api_url), Some(token)) = (self.api_url.clone(), self.auth_token.clone()) else {
            self.show_toast("Power controls require an authenticated Infinibay session");
            return;
        };
        if self.power_confirm != action {
            self.power_confirm = action;
            return;
        }
        self.power_busy = true;
        let vm_id = self.vm_id.clone();
        let tx = self.ui_bg_tx.clone();
        let label = match action {
            PowerConfirm::Restart => "Restart",
            PowerConfirm::PowerOff => "Power Off",
            PowerConfirm::None => return,
        };
        let _ = thread::Builder::new()
            .name("infinigpu-vm-power".into())
            .spawn(move || {
                let result = crate::api::InfinibayApi::from_bearer_token(&api_url, &token)
                    .and_then(|api| match action {
                        PowerConfirm::Restart => api.restart_machine(&vm_id),
                        PowerConfirm::PowerOff => api.power_off(&vm_id),
                        PowerConfirm::None => Ok(()),
                    });
                let _ = tx.send(UiBgEvent::PowerActionFinished {
                    action: label,
                    result,
                });
            });
    }

    fn render_power_popover(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let authed = self.api_url.is_some() && self.auth_token.is_some();
        let busy = self.power_busy;
        let confirm = self.power_confirm;

        div()
            .id("popover-power")
            .absolute()
            .top(px(54.0))
            .right(px(16.0))
            .w(px(270.0))
            .p_3()
            .rounded_xl()
            .bg(rgb(BG_SURFACE))
            .border_1()
            .border_color(rgb(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap_2()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(format!("Power · {}", self.vm_label)),
                    )
                    .child(
                        div()
                            .id("btn-power-close")
                            .px_2()
                            .py(px(2.0))
                            .rounded_md()
                            .cursor_pointer()
                            .text_xs()
                            .text_color(rgb(TEXT_MUTED))
                            .hover(|s| s.bg(rgb(BG_HOVER)).text_color(rgb(TEXT_PRIMARY)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.popover = ActivePopover::None;
                                this.power_confirm = PowerConfirm::None;
                                cx.notify();
                            }))
                            .child("×"),
                    ),
            )
            .when(!authed, |el| {
                el.child(
                    div()
                        .px_2()
                        .py_2()
                        .rounded_md()
                        .bg(rgb(BG_ELEVATED))
                        .border_1()
                        .border_color(rgb(BORDER_SUBTLE))
                        .text_xs()
                        .text_color(rgb(TEXT_MUTED))
                        .whitespace_normal()
                        .child("Connect from the Infinibay web console or launcher to enable Restart and Power Off."),
                )
            })
            .when(authed, |el| {
                let restart_armed = confirm == PowerConfirm::Restart;
                let poweroff_armed = confirm == PowerConfirm::PowerOff;
                el.child(
                    div()
                        .id("btn-power-restart")
                        .w_full()
                        .px_3()
                        .py_2()
                        .rounded_md()
                        .cursor_pointer()
                        .border_1()
                        .bg(if restart_armed {
                            rgb(ACCENT_AMBER)
                        } else {
                            rgb(BG_ELEVATED)
                        })
                        .border_color(if restart_armed {
                            rgb(ACCENT_AMBER)
                        } else {
                            rgb(BORDER_SUBTLE)
                        })
                        .text_xs()
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(if restart_armed {
                            rgb(BG_APP)
                        } else {
                            rgb(ACCENT_AMBER)
                        })
                        .text_center()
                        .hover(|s| {
                            if restart_armed {
                                s.opacity(0.9)
                            } else {
                                s.bg(rgb(BG_HOVER))
                            }
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.trigger_power_action(PowerConfirm::Restart);
                            cx.notify();
                        }))
                        .child(if busy && restart_armed {
                            "Restarting..."
                        } else if restart_armed {
                            "Click again to confirm Restart"
                        } else {
                            "Restart Desktop"
                        }),
                )
                .child(
                    div()
                        .id("btn-power-off")
                        .w_full()
                        .px_3()
                        .py_2()
                        .rounded_md()
                        .cursor_pointer()
                        .border_1()
                        .bg(if poweroff_armed {
                            rgb(ACCENT_RED)
                        } else {
                            rgb(ACCENT_RED_DARK)
                        })
                        .border_color(rgb(ACCENT_RED))
                        .text_xs()
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(if poweroff_armed {
                            rgb(TEXT_PRIMARY)
                        } else {
                            rgb(ACCENT_RED)
                        })
                        .text_center()
                        .hover(|s| {
                            if poweroff_armed {
                                s.opacity(0.9)
                            } else {
                                s.bg(rgb(ACCENT_RED)).text_color(rgb(TEXT_PRIMARY))
                            }
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.trigger_power_action(PowerConfirm::PowerOff);
                            cx.notify();
                        }))
                        .child(if busy && poweroff_armed {
                            "Powering off..."
                        } else if poweroff_armed {
                            "Click again to confirm Power Off"
                        } else {
                            "Power Off Desktop"
                        }),
                )
            })
    }

    fn render_toast(&self, msg: String, cx: &mut Context<Self>) -> impl IntoElement {
        let uploading = self.uploading_active;
        let progress = self.upload_progress.clone();
        let (title_line, pct_opt) = if uploading {
            if let Some(ref p) = progress {
                let pct = p
                    .bytes_sent
                    .saturating_mul(100)
                    .checked_div(p.total_bytes)
                    .map(|v| v.min(100))
                    .unwrap_or(0);
                let mb = p.total_bytes as f64 / (1024.0 * 1024.0);
                let size_str = if mb >= 1.0 {
                    format!("{mb:.1} MB")
                } else {
                    format!("{:.0} KB", p.total_bytes as f64 / 1024.0)
                };
                (format!("↑ {}   {}% · {}", p.name, pct, size_str), Some(pct as f32))
            } else {
                (msg, None)
            }
        } else {
            (msg, None)
        };

        div()
            .absolute()
            .occlude()
            .bottom(px(14.0))
            .right(px(14.0))
            .min_w(px(280.0))
            .max_w(px(480.0))
            .px_3()
            .py_2()
            .rounded_md()
            .bg(rgb(BG_SURFACE))
            .border_1()
            .border_color(if uploading {
                rgb(ACCENT_AMBER)
            } else {
                rgb(ACCENT_PURPLE)
            })
            .shadow_lg()
            .flex()
            .flex_col()
            .gap_1p5()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .w(px(7.0))
                            .h(px(7.0))
                            .flex_shrink_0()
                            .rounded_full()
                            .bg(if uploading {
                                rgb(ACCENT_AMBER)
                            } else {
                                rgb(ACCENT_EMERALD)
                            }),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .whitespace_normal()
                            .text_xs()
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(title_line),
                    )
                    .when(uploading, |el| {
                        el.child(
                            div()
                                .id("btn-toast-cancel")
                                .flex_shrink_0()
                                .ml_1()
                                .px_2()
                                .py(px(3.0))
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(ACCENT_RED))
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(TEXT_PRIMARY))
                                .hover(|s| s.opacity(0.85))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cancel_active_transfer();
                                    this.upload_progress = None;
                                    cx.notify();
                                }))
                                .child("Cancel"),
                        )
                    }),
            )
            .when_some(pct_opt, |el, pct| {
                el.child(
                    div()
                        .w_full()
                        .h(px(4.0))
                        .rounded_full()
                        .bg(rgb(BG_ELEVATED))
                        .overflow_hidden()
                        .child(
                            div()
                                .h_full()
                                .w(gpui::relative(pct / 100.0))
                                .rounded_full()
                                .bg(rgb(ACCENT_PURPLE)),
                        ),
                )
            })
    }
}

impl Render for GpuiViewer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for old_cursor in self.pending_dropped_cursor_images.drain(..) {
            let _ = window.drop_image(old_cursor);
        }
        if let Some(cursor_update) = self.pending_native_cursor.take() {
            match cursor_update {
                Some((rgba, cw, ch, hx, hy)) => {
                    let _ = self.grabber.set_custom_cursor(window, &rgba, cw, ch, hx, hy);
                }
                None => {
                    self.grabber.clear_custom_cursor();
                }
            }
        }
        self.refresh_render_image(window);
        if self.locked_resolution.is_none() {
            if let Some(canvas) = self.window_canvas_dimensions(window) {
                if self.last_observed_canvas != Some(canvas) {
                    self.schedule_resize_from_window(window);
                }
            }
        }

        let toast_msg = self
            .toast
            .as_ref()
            .filter(|(_, exp)| self.uploading_active || Instant::now() < *exp)
            .map(|(m, _)| m.clone());

        let last_error = self
            .shared
            .last_error
            .lock()
            .ok()
            .and_then(|g| g.clone());
        let show_status_overlay =
            self.current_render_image.is_none() || !self.connected || self.session_finished;
        let over_ui = self.cursor_over_bar || self.popover != ActivePopover::None;
        let native_cursor = self.grabber.has_native_custom_cursor();
        let relative_grab = self.grabber.is_mouse_active() && self.grabber.is_relative_mouse();
        let cursor_policy = compute_canvas_cursor_policy(
            self.connected,
            self.session_finished,
            over_ui,
            self.remote_cursor_visible,
            native_cursor,
            self.remote_cursor_image.is_some(),
            relative_grab,
        );
        self.grabber
            .set_custom_cursor_enabled(cursor_policy.enable_native_custom);
        self.grabber
            .set_cursor_hidden(window, cursor_policy.hide_local_cursor);
        let show_custom_cursor = cursor_policy.show_dom_cursor;
        let use_default_arrow = cursor_policy.use_default_arrow;
        let cursor_top_offset = self.canvas_top_offset();
        let cursor_scale = {
            let vp = window.viewport_size();
            let canvas_w = f32::from(vp.width).max(1.0) as f64;
            let canvas_h = (f32::from(vp.height) - cursor_top_offset).max(1.0) as f64;
            let (sw, sh) = self
                .shared
                .stream_size
                .lock()
                .map(|g| *g)
                .unwrap_or((1920, 1080));
            let stream_aspect = (sw.max(1) as f64) / (sh.max(1) as f64);
            let (_, _, img_w, _) = fit_aspect_rect(canvas_w, canvas_h, stream_aspect);
            ((img_w / (sw.max(1) as f64)) as f32).clamp(0.5, 2.0)
        };

        let video_surface = div()
            .id("vm-video-surface")
            .relative()
            .flex_1()
            .w_full()
            .h_full()
            .overflow_hidden()
            .bg(rgb(BG_APP))
            .when(use_default_arrow, |el| el.cursor(CursorStyle::Arrow))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_move(cx.listener(Self::handle_canvas_mouse_move))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::handle_canvas_mouse_down))
            .on_mouse_down(MouseButton::Right, cx.listener(Self::handle_canvas_mouse_down))
            .on_mouse_down(MouseButton::Middle, cx.listener(Self::handle_canvas_mouse_down))
            .on_mouse_down(
                MouseButton::Navigate(NavigationDirection::Back),
                cx.listener(Self::handle_canvas_mouse_down),
            )
            .on_mouse_down(
                MouseButton::Navigate(NavigationDirection::Forward),
                cx.listener(Self::handle_canvas_mouse_down),
            )
            .on_mouse_up(MouseButton::Left, cx.listener(Self::handle_canvas_mouse_up))
            .on_mouse_up(MouseButton::Right, cx.listener(Self::handle_canvas_mouse_up))
            .on_mouse_up(MouseButton::Middle, cx.listener(Self::handle_canvas_mouse_up))
            .on_mouse_up(
                MouseButton::Navigate(NavigationDirection::Back),
                cx.listener(Self::handle_canvas_mouse_up),
            )
            .on_mouse_up(
                MouseButton::Navigate(NavigationDirection::Forward),
                cx.listener(Self::handle_canvas_mouse_up),
            )
            .on_scroll(cx.listener(Self::handle_canvas_scroll))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                this.touch_bar();
                this.upload_dropped_paths(paths.paths());
                cx.notify();
            }))
            .when_some(self.current_render_image.clone(), |el, render_img| {
                el.child(
                    img(render_img)
                        .size_full()
                        .object_fit(ObjectFit::Contain),
                )
            })
            .when(show_custom_cursor, |el| {
                if let (Some((ref cur_img, cw, ch, hx, hy)), Some((px_x, px_y))) =
                    (&self.remote_cursor_image, self.last_cursor_pos)
                {
                    let scaled_w = (*cw as f32) * cursor_scale;
                    let scaled_h = (*ch as f32) * cursor_scale;
                    let scaled_hx = (*hx as f32) * cursor_scale;
                    let scaled_hy = (*hy as f32) * cursor_scale;
                    el.child(
                        div()
                            .absolute()
                            .left(px(px_x - scaled_hx))
                            .top(px(px_y - cursor_top_offset - scaled_hy))
                            .w(px(scaled_w))
                            .h(px(scaled_h))
                            .child(img(Arc::clone(cur_img)).size_full()),
                    )
                } else {
                    el
                }
            })
            .when(show_status_overlay, |el| {
                let has_frame = self.current_render_image.is_some();
                let heading = if self.session_finished {
                    format!("Disconnected from {}", self.vm_label)
                } else if has_frame {
                    format!("Reconnecting to {}…", self.vm_label)
                } else {
                    format!("Connecting to {}…", self.vm_label)
                };
                let subtitle = if last_error.is_some() {
                    if self.session_finished {
                        "Session ended"
                    } else {
                        "Connection interrupted — retrying automatically"
                    }
                } else if has_frame {
                    "Restoring GPU stream"
                } else {
                    "Waiting for first GPU video frame"
                };
                el.child(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(if has_frame {
                            rgba(0x0c0e14b8)
                        } else {
                            rgba(0x0c0e1400)
                        })
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap_3()
                        .px_6()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap_1()
                                .child(
                                    div()
                                        .text_base()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(heading),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(TEXT_MUTED))
                                        .child(subtitle),
                                ),
                        )
                        .when_some(last_error, |col, err| {
                            col.child(
                                div()
                                    .max_w(px(460.0))
                                    .px_4()
                                    .py_3()
                                    .rounded_lg()
                                    .bg(rgb(ACCENT_RED_DARK))
                                    .border_1()
                                    .border_color(rgb(ACCENT_RED))
                                    .text_xs()
                                    .text_color(rgb(0xfca5a5))
                                    .text_center()
                                    .whitespace_normal()
                                    .child(err),
                            )
                            .child(
                                div()
                                    .id("btn-connect-err-disconnect")
                                    .px_4()
                                    .py(px(7.0))
                                    .rounded_lg()
                                    .cursor_pointer()
                                    .bg(rgb(BG_ELEVATED))
                                    .border_1()
                                    .border_color(rgb(BORDER_SUBTLE))
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .hover(|s| s.bg(rgb(BG_HOVER)))
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation();
                                    })
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.disconnect(window);
                                        cx.notify();
                                    }))
                                    .child("Disconnect"),
                            )
                        }),
                )
            });

        div()
            .id("infinigpu-gpui-root")
            .relative()
            .size_full()
            .bg(rgb(BG_APP))
            .flex()
            .flex_col()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::handle_key_down))
            .on_key_up(cx.listener(Self::handle_key_up))
            .on_modifiers_changed(cx.listener(Self::handle_modifiers_changed))
            .child(video_surface)
            .when(self.hud_visible, |el| el.child(self.render_hud_overlay()))
            .when(!self.bar_collapsed, |el| {
                el.child(self.render_floating_pill(cx))
            })
            .when(self.bar_collapsed, |el| {
                el.child(self.render_collapsed_pill(cx))
            })
            .when(self.popover == ActivePopover::Usb, |el| {
                el.child(self.render_usb_popover(cx))
            })
            .when(self.popover == ActivePopover::Audio, |el| {
                el.child(self.render_audio_popover(cx))
            })
            .when(self.popover == ActivePopover::Files, |el| {
                el.child(self.render_files_popover(cx))
            })
            .when(self.popover == ActivePopover::Display, |el| {
                el.child(self.render_display_menu(window, cx))
            })
            .when(self.popover == ActivePopover::Power, |el| {
                el.child(self.render_power_popover(cx))
            })
            .when_some(toast_msg, |el, msg| el.child(self.render_toast(msg, cx)))
    }
}

/// Launches the GPUI GPU-accelerated viewer window and returns the full `SessionReport` on exit.
pub fn run_gpui_viewer_with_report(cfg: ClientConfig) -> Result<SessionReport, String> {
    let saved_cfg = load_saved_config();
    let explicit_cli_size = cfg.width.zip(cfg.height);
    let saved_window_size = saved_cfg.saved_window_size();
    let initial_locked_resolution = if explicit_cli_size.is_some() {
        None
    } else {
        saved_cfg
            .resolved_display_resolution(&cfg.vm_id)
            .fixed_dimensions()
    };
    let (stream_init_w, stream_init_h) = explicit_cli_size
        .or(initial_locked_resolution)
        .or(saved_window_size)
        .unwrap_or((1280, 720));

    let stop_flag = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(SharedGuiState::new(stream_init_w, stream_init_h));

    let (input_tx, input_rx) = mpsc::channel::<InputEvent>();
    let (usb_cmd_tx, usb_cmd_rx) = mpsc::channel::<UsbCommand>();
    let (signal_tx, signal_rx) = mpsc::channel::<ViewerSignal>();
    let wakeup = Arc::new(AsyncNotify::new());

    let input_shared = Arc::clone(&shared);
    let input_stop = Arc::clone(&stop_flag);
    let input_handle = thread::Builder::new()
        .name("infinigpu-input-tx".into())
        .spawn(move || input_sender_worker(input_rx, input_shared, input_stop))
        .map_err(|e| format!("failed to spawn input sender thread: {e}"))?;

    let worker_shared = Arc::clone(&shared);
    let worker_stop = Arc::clone(&stop_flag);
    let mut worker_cfg = cfg.clone();
    if worker_cfg.width.is_none() || worker_cfg.height.is_none() {
        worker_cfg.width = Some(stream_init_w);
        worker_cfg.height = Some(stream_init_h);
    }
    let signal_wakeup = Arc::clone(&wakeup);
    let signal_fn: Arc<dyn Fn(ViewerSignal) + Send + Sync> = Arc::new(move |sig| {
        let _ = signal_tx.send(sig);
        signal_wakeup.notify();
    });
    let worker_handle = thread::Builder::new()
        .name("infinigpu-gpui-net".into())
        .spawn(move || {
            network_worker(worker_cfg, worker_shared, worker_stop, signal_fn, usb_cmd_rx)
        })
        .map_err(|e| format!("failed to spawn network worker: {e}"))?;

    let runtime = Arc::new(Mutex::new(SessionRuntime {
        stop_flag: Arc::clone(&stop_flag),
        input_handle: Some(input_handle),
        worker_handle: Some(worker_handle),
    }));

    let title_label = cfg.vm_name.as_deref().unwrap_or(&cfg.vm_id);
    let window_title: SharedString = format!("Infinibay Client — {title_label}").into();

    let signal_rx_holder = Arc::new(Mutex::new(Some(signal_rx)));
    let wakeup_for_app = Arc::clone(&wakeup);
    let runtime_on_close = Arc::clone(&runtime);
    let shared_for_app = Arc::clone(&shared);
    let stop_on_close = Arc::clone(&stop_flag);
    let cfg_for_app = cfg.clone();
    let last_windowed_size = Arc::new(Mutex::new(saved_window_size));
    let last_windowed_size_for_app = Arc::clone(&last_windowed_size);
    let open_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let open_err_cb = Arc::clone(&open_err);
    let stop_on_open_err = Arc::clone(&stop_flag);

    let app = application();
    // Handle macOS Apple Events for `infinibay://` / `infinigpu://` URLs and `.infinibay` files
    // even while a viewer window is already open.
    app.on_open_urls(|urls| {
        for url in urls {
            let Some(target) = crate::gpui_launcher::open_url_spawn_arg(&url) else {
                continue;
            };
            if let Ok(exe) = std::env::current_exe() {
                if let Err(e) = std::process::Command::new(&exe).arg(target).spawn() {
                    log::warn!("Failed to spawn viewer for opened URL/file '{target}': {e}");
                }
            }
        }
    });

    app.run(move |cx: &mut App| {
        cx.on_window_closed(move |cx, _window_id| {
            stop_on_close.store(true, Ordering::SeqCst);
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        let primary_bounds = cx.primary_display().map(|d| {
            let b = d.bounds();
            (f32::from(b.size.width) as f64, f32::from(b.size.height) as f64)
        });
        let (init_w, init_h) = compute_initial_window_size(
            explicit_cli_size,
            saved_window_size,
            initial_locked_resolution,
            primary_bounds,
        );
        let bounds = Bounds::centered(None, size(px(init_w), px(init_h)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some(window_title.clone()),
                ..Default::default()
            }),
            app_id: Some("infinibay-client".to_string()),
            window_min_size: Some(size(px(640.0), px(360.0))),
            ..Default::default()
        };

        let shared_c = Arc::clone(&shared_for_app);
        let stop_c = Arc::clone(&stop_flag);
        let input_tx_c = input_tx.clone();
        let usb_cmd_tx_c = usb_cmd_tx.clone();
        let rx_opt = signal_rx_holder
            .lock()
            .ok()
            .and_then(|mut g| g.take());
        let cfg_c = cfg_for_app.clone();
        let wakeup_c = Arc::clone(&wakeup_for_app);
        let last_win_c = Arc::clone(&last_windowed_size_for_app);
        let err_holder = Arc::clone(&open_err_cb);
        let stop_err = Arc::clone(&stop_on_open_err);

        cx.spawn(async move |cx| {
            let res = cx
                .open_window(options, move |window, cx| {
                    cx.new(|cx| {
                        let rx = rx_opt.unwrap_or_else(|| mpsc::channel().1);
                        GpuiViewer::new(
                            &cfg_c,
                            initial_locked_resolution,
                            last_win_c,
                            shared_c,
                            stop_c,
                            input_tx_c,
                            usb_cmd_tx_c,
                            rx,
                            wakeup_c,
                            window,
                            cx,
                        )
                    })
                })
                .await;
            if let Err(e) = res {
                record_window_open_error(&err_holder, &stop_err, format!("failed to open GPUI viewer window: {e}"));
                cx.update(|cx| cx.quit());
            } else {
                cx.update(|cx| cx.activate(true));
            }
        })
        .detach();
    });

    let window_open_err = open_err.lock().ok().and_then(|mut g| g.take());
    if window_open_err.is_none() {
        if let Some((w, h)) = last_windowed_size.lock().ok().and_then(|g| *g) {
            update_saved_config(|saved| saved.set_window_size(w, h));
        }
    }

    let report = runtime_on_close
        .lock()
        .ok()
        .and_then(|mut rt| rt.shutdown_and_join())
        .unwrap_or_else(|| {
            let metrics = shared
                .metrics
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            SessionReport::from_session(
                cfg.endpoint(),
                "gpui",
                cfg.vm_id,
                None,
                &metrics,
                None,
                None,
            )
        });

    if let Some(err) = window_open_err {
        return Err(err);
    }

    Ok(report)
}

/// Launches the GPUI interactive viewer window.
#[allow(dead_code)]
pub fn run_gpui_viewer(cfg: ViewerConfig) -> Result<(), Box<dyn std::error::Error>> {
    let report = run_gpui_viewer_with_report(cfg).map_err(std::io::Error::other)?;
    if let Some(err) = report.error {
        return Err(std::io::Error::other(err).into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_common_gpui_keys_to_xt_scancodes() {
        assert_eq!(gpui_key_to_xt_scancode("escape"), Some(0x01));
        assert_eq!(gpui_key_to_xt_scancode("enter"), Some(0x1C));
        assert_eq!(gpui_key_to_xt_scancode("space"), Some(0x39));
        assert_eq!(gpui_key_to_xt_scancode("a"), Some(0x1E));
        assert_eq!(gpui_key_to_xt_scancode("up"), Some(0xC8));
        assert_eq!(gpui_key_to_xt_scancode("delete"), Some(0xD3));
        assert_eq!(gpui_key_to_xt_scancode("f12"), Some(0x58));
    }

    #[test]
    fn converts_decoded_frame_to_render_image() {
        let bgra: Vec<u8> = [0x33, 0x22, 0x11, 0xFF].repeat(8);
        let frame = DecodedFrame {
            width: 4,
            height: 2,
            bgra,
        };
        let img = decoded_frame_to_render_image(frame).expect("valid render image");
        assert_eq!(img.frame_count(), 1);
        let bytes = img.as_bytes(0).expect("frame bytes");
        assert_eq!(bytes.len(), 4 * 2 * 4);
        assert_eq!(&bytes[0..4], &[0x33, 0x22, 0x11, 0xFF]);
    }

    #[test]
    fn rewrites_libusb_access_status_notice() {
        let raw = "usbredir failed: error opening device: LIBUSB_ERROR_ACCESS".to_string();
        assert_eq!(format_status_notice(raw), LIBUSB_ACCESS_FRIENDLY_MSG);
        assert_eq!(
            format_status_notice("Connected to VM".to_string()),
            "Connected to VM"
        );
    }

    #[test]
    fn effective_window_aspect_respects_locked_resolution_and_preserves_host_aspect() {
        let host_16_9 = 16.0 / 9.0;
        // Unlocked preserves host display aspect ratio.
        assert!((effective_window_aspect(None, host_16_9) - host_16_9).abs() < 1e-6);
        // Locked resolution overrides aspect ratio to match the locked resolution.
        assert!((effective_window_aspect(Some((1600, 1200)), host_16_9) - (4.0 / 3.0)).abs() < 1e-6);
        assert!((effective_window_aspect(Some((2560, 1080)), host_16_9) - (2560.0 / 1080.0)).abs() < 1e-6);
    }

    #[test]
    fn maps_extended_modifiers_and_numpad_scancodes() {
        assert_eq!(gpui_key_to_xt_scancode("altgr"), Some(0xB8));
        assert_eq!(gpui_key_to_xt_scancode("rcontrol"), Some(0x9D));
        assert_eq!(gpui_key_to_xt_scancode("rshift"), Some(0x36));
        assert_eq!(gpui_key_to_xt_scancode("numpadenter"), Some(0x9C));
        assert_eq!(gpui_key_to_xt_scancode("numpaddivide"), Some(0xB5));
        assert_eq!(gpui_key_to_xt_scancode("printscreen"), Some(0xB7));
    }

    #[test]
    fn compute_initial_window_size_restores_saved_and_clamps_to_display() {
        // Explicit CLI dimensions always take priority.
        assert_eq!(
            compute_initial_window_size(
                Some((1600, 900)),
                Some((1920, 1080)),
                Some((2560, 1440)),
                Some((1920.0, 1080.0)),
            ),
            (1600.0, 900.0)
        );

        // Saved floating window size is restored when within display bounds.
        assert_eq!(
            compute_initial_window_size(None, Some((1600, 900)), None, Some((2560.0, 1440.0))),
            (1600.0, 900.0)
        );

        // Saved locked 4K resolution scales proportionally to fit inside a 1920x1080 display.
        let (w, h) = compute_initial_window_size(
            None,
            None,
            Some((3840, 2160)),
            Some((1920.0, 1080.0)),
        );
        assert!(w <= 1904.0 && h <= 1032.0);
        assert!(((w as f64 / h as f64) - (16.0 / 9.0)).abs() < 0.02);

        // Fallback default when nothing is saved is 1280x720 on 16:9.
        assert_eq!(
            compute_initial_window_size(None, None, None, Some((1920.0, 1080.0))),
            (1280.0, 720.0)
        );
    }

    #[test]
    fn replacing_cursor_image_queues_old_handles_for_atlas_drop() {
        let mut slot = None;
        let mut pending_drops = Vec::new();

        let make_cursor = |seed: u8| {
            let pkt = CursorShapePacket {
                visible: true,
                width: 2,
                height: 2,
                hotspot_x: 0,
                hotspot_y: 0,
                rgba: vec![seed; 16],
            };
            let img = cursor_packet_to_render_image(&pkt).expect("cursor image");
            (img, 2, 2, 0, 0)
        };

        let c1 = make_cursor(10);
        let c1_arc = Arc::clone(&c1.0);
        replace_cursor_image(&mut slot, &mut pending_drops, Some(c1));
        assert!(pending_drops.is_empty());

        let c2 = make_cursor(20);
        let c2_arc = Arc::clone(&c2.0);
        replace_cursor_image(&mut slot, &mut pending_drops, Some(c2));
        assert_eq!(pending_drops.len(), 1);
        assert!(Arc::ptr_eq(&pending_drops[0], &c1_arc));

        // Hiding the cursor queues the active image as well so atlas memory is bounded.
        replace_cursor_image(&mut slot, &mut pending_drops, None);
        assert!(slot.is_none());
        assert_eq!(pending_drops.len(), 2);
        assert!(Arc::ptr_eq(&pending_drops[1], &c2_arc));

        pending_drops.clear();
        assert!(pending_drops.is_empty());
    }

    #[test]
    fn canvas_cursor_policy_prevents_double_cursor_on_windows_framebuffer_guests() {
        // Windows 11 (`viogpudo.sys`): connected, over VM canvas, no CursorShapePacket received
        // (`native_custom_cursor=false`, `has_dom_cursor_image=false`, `remote_cursor_visible=true`).
        // Must HIDE host OS cursor so only the guest framebuffer cursor is visible!
        let win11 = compute_canvas_cursor_policy(true, false, false, true, false, false, false);
        assert!(win11.hide_local_cursor);
        assert!(!win11.show_dom_cursor);
        assert!(!win11.use_default_arrow);
        assert!(!win11.enable_native_custom);

        // Linux/Wayland guest with native custom cursor bitmap: show native custom cursor only.
        let wl_custom = compute_canvas_cursor_policy(true, false, false, true, true, true, false);
        assert!(!wl_custom.hide_local_cursor);
        assert!(!wl_custom.show_dom_cursor);
        assert!(!wl_custom.use_default_arrow);
        assert!(wl_custom.enable_native_custom);

        // Guest hides cursor (`remote_cursor_visible=false`): hide host cursor.
        let hidden = compute_canvas_cursor_policy(true, false, false, false, true, true, false);
        assert!(hidden.hide_local_cursor);
        assert!(!hidden.show_dom_cursor);
        assert!(!hidden.use_default_arrow);
        assert!(!hidden.enable_native_custom);

        // Hovering top bar / popover (`over_ui=true`): restore host OS arrow immediately.
        let ui = compute_canvas_cursor_policy(true, false, true, true, true, true, false);
        assert!(!ui.hide_local_cursor);
        assert!(!ui.show_dom_cursor);
        assert!(ui.use_default_arrow);
        assert!(!ui.enable_native_custom);

        // Disconnected or session finished: keep host OS arrow visible.
        let disc = compute_canvas_cursor_policy(false, false, false, true, false, false, false);
        assert!(!disc.hide_local_cursor);
        assert!(disc.use_default_arrow);

        // Non-native DOM cursor fallback: hide host cursor, draw DOM cursor.
        let dom = compute_canvas_cursor_policy(true, false, false, true, false, true, false);
        assert!(dom.hide_local_cursor);
        assert!(dom.show_dom_cursor);
        assert!(!dom.use_default_arrow);
    }

    #[test]
    fn record_window_open_error_captures_message_and_stops_runtime() {
        let err_holder = Mutex::new(None);
        let stop_flag = AtomicBool::new(false);
        record_window_open_error(
            &err_holder,
            &stop_flag,
            "failed to open GPUI viewer window: vulkan unavailable".into(),
        );
        assert!(stop_flag.load(Ordering::SeqCst));
        assert_eq!(
            err_holder.lock().unwrap().as_deref(),
            Some("failed to open GPUI viewer window: vulkan unavailable")
        );
    }

    #[test]
    fn wayland_tiling_never_auto_resizes_window_and_aspect_snap_never_exceeds_tile() {
        // Regression test for Niri 1.5x HiDPI tiling crop:
        // On Wayland (WAYLAND_DISPLAY or XDG_SESSION_TYPE=wayland), auto-snap MUST be disabled
        // so the Vulkan swapchain never grows wider than the compositor tile (1265x1044 -> 1856x1044).
        assert!(!should_auto_snap_window_aspect(Some("wayland-1"), None));
        assert!(!should_auto_snap_window_aspect(None, Some("wayland")));
        assert!(!should_auto_snap_window_aspect(
            Some("wayland-0"),
            Some("Wayland")
        ));
        assert!(should_auto_snap_window_aspect(None, Some("x11")));
        assert!(should_auto_snap_window_aspect(Some(""), None));

        // Even when aspect snapping is active (non-Wayland), it must NEVER grow wider or taller
        // than the current window bounds (shrink-to-fit inside 1265x1044 -> 1265x712, never 1856x1044).
        let aspect = 16.0 / 9.0;
        let snapped = compute_aspect_snap_within_bounds(1265.0, 1044.0, aspect, 640.0, 360.0)
            .expect("should shrink-to-fit inside taller tile");
        assert!(
            snapped.0 <= 1265.0 && snapped.1 <= 1044.0,
            "aspect snap must never exceed compositor bounds, got {snapped:?}"
        );
        assert!((snapped.0 - 1265.0).abs() <= 1.0);
        assert!((snapped.1 - 712.0).abs() <= 1.0);

        // Exact 16:9 viewport needs no resize.
        assert_eq!(
            compute_aspect_snap_within_bounds(1280.0, 720.0, aspect, 640.0, 360.0),
            None
        );

        // fit_aspect_rect maps the full 16:9 guest frame inside Niri's 1265x1044 tile with 0 right-edge clipping.
        let (ox, oy, fw, fh) = fit_aspect_rect(1265.0, 1044.0, aspect);
        assert!(ox >= 0.0 && oy >= 0.0);
        assert!(ox + fw <= 1265.01 && oy + fh <= 1044.01);
    }
}

/// Returns `false` on Wayland sessions so the client never calls `window.resize()` against
/// compositor-managed tiles (e.g. Niri, Sway, Hyprland), where expanding the Vulkan swapchain
/// beyond the tile clips the right edge of the guest desktop and shifts pointer hitboxes.
/// The canvas always renders with `ObjectFit::Contain` + `fit_aspect_rect` inside any tile size.
fn should_auto_snap_window_aspect(
    wayland_display: Option<&str>,
    xdg_session_type: Option<&str>,
) -> bool {
    let has_wayland = wayland_display.is_some_and(|v| !v.trim().is_empty());
    let is_wayland_session = xdg_session_type
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("wayland"));
    !(has_wayland || is_wayland_session)
}

/// Computes an aspect-locked window size that NEVER exceeds the compositor's current
/// `(cur_w, cur_h)` tile bounds (shrink-to-fit only), returning `None` if already matched
/// or if shrinking would fall below `(min_w, min_h)`.
fn compute_aspect_snap_within_bounds(
    cur_w: f32,
    cur_h: f32,
    aspect: f64,
    min_w: f32,
    min_h: f32,
) -> Option<(f32, f32)> {
    if cur_w < 1.0 || cur_h < 1.0 || aspect <= 0.0 {
        return None;
    }
    let expected_h = (cur_w as f64 / aspect) as f32;
    if (cur_h - expected_h).abs() <= 2.0 {
        return None;
    }
    let (_, _, fit_w, fit_h) = fit_aspect_rect(cur_w as f64, cur_h as f64, aspect);
    let new_w = (fit_w.round() as f32).min(cur_w);
    let new_h = (fit_h.round() as f32).min(cur_h);
    if new_w < min_w || new_h < min_h {
        return None;
    }
    if (new_w - cur_w).abs() <= 2.0 && (new_h - cur_h).abs() <= 2.0 {
        return None;
    }
    Some((new_w, new_h))
}
