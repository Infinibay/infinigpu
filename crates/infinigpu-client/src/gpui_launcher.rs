//! GPUI 0.3 native Login & Virtual Desktops launcher for `infinigpu-client`.
//!
//! Matches the Infinibay web sign-in design and Harbor dark palette while
//! reusing `gpui_viewer.rs`'s `AsyncNotify` + `race_unit` + `RenderImage`
//! conventions. Never blocks the UI thread and never persists plaintext passwords.

use crate::api::{
    load_saved_config, save_client_config, InfiniGpuConnection, InfinibayApi, MachineInfo, UserInfo,
};
use crate::cli::ClientConfig;
use crate::launcher::spawn_gpui_viewer_process;
use crate::usb::{list_usb_devices, UsbDeviceInfo};
use infinigpu_proto::MAX_USB_SLOTS;
use gpui::{
    div, img, prelude::*, px, rgb, rgba, size, App, Bounds, ClipboardItem, Context, FocusHandle,
    FontWeight, Image, ImageFormat, KeyDownEvent, MouseButton, ObjectFit, PathPromptOptions,
    RenderImage, SharedString, TitlebarOptions, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use image::{Frame as ImageFrame, RgbaImage};
use smallvec::smallvec;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::task::{Context as TaskContext, Poll, Waker};
use std::thread;
use std::time::{Duration, Instant};

const LOGO_PNG: &[u8] = include_bytes!("../assets/logo.png");

// Harbor dark palette (aligned with `gpui_viewer.rs` and web sign-in screenshot)
const BG_APP: u32 = 0x0c0e14;
const CARD_BG_LOGIN: u32 = 0x0c0e14eb; // rgba(12, 14, 20, 0.92)
const CARD_SURFACE: u32 = 0x141722;
const CARD_SURFACE_TRANSLUCENT: u32 = 0x141722e6;
const CARD_HOVER: u32 = 0x1c2030;
const INPUT_BG: u32 = 0x141720;
const BORDER_CARD: u32 = 0xffffff14; // rgba(255, 255, 255, 0.08)
const BORDER_CARD_HOVER: u32 = 0xffffff24;
const BORDER_SUBTLE: u32 = 0x262b3d;
const BORDER_FOCUS: u32 = 0x8b5cf6;
const BTN_PRIMARY: u32 = 0x8b3dff;
const BTN_PRIMARY_HOVER: u32 = 0x9333ea;
const BTN_SECONDARY: u32 = 0x1c2030;
const BTN_SECONDARY_HOVER: u32 = 0x262c42;
const ACCENT_PURPLE: u32 = 0x7c3aed;
const ACCENT_CARET: u32 = 0xa78bfa;
const ACCENT_SELECTION: u32 = 0x7c3aed55;
const ACCENT_EMERALD: u32 = 0x10b981;
const ACCENT_EMERALD_BTN: u32 = 0x059669;
const ACCENT_EMERALD_DARK: u32 = 0x064e3b;
const ACCENT_AMBER: u32 = 0xf59e0b;
const ACCENT_AMBER_DARK: u32 = 0x451a03;
const ACCENT_RED: u32 = 0xef4444;
const SLATE_BADGE_BG: u32 = 0x1e293b;
const SLATE_BADGE_DOT: u32 = 0x64748b;
const TEXT_PRIMARY: u32 = 0xf8fafc;
const TEXT_SECONDARY: u32 = 0x94a3b8;
const TEXT_MUTED: u32 = 0x64748b;
const ERROR_BG: u32 = 0x45121a;
const ERROR_BORDER: u32 = 0x991b1b;
const ERROR_TEXT: u32 = 0xfca5a5;
const INFO_BG: u32 = 0x172554;
const INFO_BORDER: u32 = 0x1d4ed8;
const INFO_TEXT: u32 = 0x93c5fd;
const FOOTER_PILL_BG: u32 = 0x0c0e148c;
const FOOTER_PILL_TEXT: u32 = 0xf8fafcc7;

const CARET_BLINK_INTERVAL: Duration = Duration::from_millis(530);
const TITLE_LOGIN: &str = "Infinibay Client — Sign In";
const TITLE_PICKER: &str = "Infinibay Client — Virtual Desktops";

// ---------------------------------------------------------------------------
// Async wakeup primitive (same convention as `gpui_viewer.rs`)
// ---------------------------------------------------------------------------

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
struct EventSender {
    tx: mpsc::Sender<LauncherEvent>,
    wakeup: Arc<AsyncNotify>,
}

impl EventSender {
    fn send(&self, ev: LauncherEvent) {
        if self.tx.send(ev).is_ok() {
            self.wakeup.notify();
        }
    }
}

// ---------------------------------------------------------------------------
// Procedural mesh gradient backdrops (BGRA8 for GPUI RenderImage, 0 KB binary)
// ---------------------------------------------------------------------------

struct GradientBlob {
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    r: f32,
    g: f32,
    b: f32,
    strength: f32,
}

#[inline]
fn dither_noise(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(374_761_393).wrapping_add(y.wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    let v = ((h ^ (h >> 16)) & 0xff) as f32 / 255.0;
    (v - 0.5) * 3.0
}

fn render_mesh_bgra(
    width: u32,
    height: u32,
    base_top: (f32, f32, f32),
    base_bottom: (f32, f32, f32),
    blobs: &[GradientBlob],
) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut bgra = vec![0u8; w * h * 4];
    let inv_w = 1.0 / (width.max(1) - 1).max(1) as f32;
    let inv_h = 1.0 / (height.max(1) - 1).max(1) as f32;

    for y in 0..h {
        let v = y as f32 * inv_h;
        // Smooth vertical base transition
        let t = v * v * (3.0 - 2.0 * v);
        let br = base_top.0 + (base_bottom.0 - base_top.0) * t;
        let bg = base_top.1 + (base_bottom.1 - base_top.1) * t;
        let bb = base_top.2 + (base_bottom.2 - base_top.2) * t;
        let row_off = y * w * 4;

        for x in 0..w {
            let u = x as f32 * inv_w;
            let mut r = br;
            let mut g = bg;
            let mut b = bb;

            for blob in blobs {
                let dx = (u - blob.cx) / blob.rx;
                let dy = (v - blob.cy) / blob.ry;
                let d2 = dx * dx + dy * dy;
                if d2 < 4.5 {
                    let w_blob = (-d2 * 1.15).exp() * blob.strength;
                    r += (blob.r - r) * w_blob;
                    g += (blob.g - g) * w_blob;
                    b += (blob.b - b) * w_blob;
                }
            }

            let n = dither_noise(x as u32, y as u32);
            let idx = row_off + x * 4;
            bgra[idx] = (b + n).clamp(0.0, 255.0) as u8;
            bgra[idx + 1] = (g + n).clamp(0.0, 255.0) as u8;
            bgra[idx + 2] = (r + n).clamp(0.0, 255.0) as u8;
            bgra[idx + 3] = 255;
        }
    }
    bgra
}

fn bgra_to_render_image(width: u32, height: u32, bgra: Vec<u8>) -> Option<Arc<RenderImage>> {
    let img_buf = RgbaImage::from_raw(width, height, bgra)?;
    Some(Arc::new(RenderImage::new(smallvec![ImageFrame::new(
        img_buf
    )])))
}

/// Soft aurora mesh gradient matching the Infinibay web sign-in screenshot:
/// deep indigo/plum top → cool teal-blue upper-right → vibrant magenta/purple mid-right → sky-blue bottom.
fn build_auth_backdrop() -> Arc<RenderImage> {
    const W: u32 = 640;
    const H: u32 = 360;
    let blobs = [
        // Deep violet/plum top-left
        GradientBlob {
            cx: 0.08,
            cy: 0.14,
            rx: 0.42,
            ry: 0.40,
            r: 44.0,
            g: 22.0,
            b: 78.0,
            strength: 0.85,
        },
        // Cool dark indigo-slate top-center/right
        GradientBlob {
            cx: 0.62,
            cy: 0.08,
            rx: 0.45,
            ry: 0.34,
            r: 38.0,
            g: 38.0,
            b: 58.0,
            strength: 0.80,
        },
        // Mid-left deep purple bridge
        GradientBlob {
            cx: 0.05,
            cy: 0.48,
            rx: 0.36,
            ry: 0.28,
            r: 68.0,
            g: 34.0,
            b: 122.0,
            strength: 0.80,
        },
        // Soft slate-teal blue sweep upper-right
        GradientBlob {
            cx: 0.94,
            cy: 0.26,
            rx: 0.34,
            ry: 0.28,
            r: 66.0,
            g: 132.0,
            b: 186.0,
            strength: 0.72,
        },
        // Vibrant lavender-magenta glow mid-right
        GradientBlob {
            cx: 0.96,
            cy: 0.56,
            rx: 0.38,
            ry: 0.30,
            r: 188.0,
            g: 126.0,
            b: 235.0,
            strength: 0.92,
        },
        // Subtle purple center-right halo behind card edge
        GradientBlob {
            cx: 0.78,
            cy: 0.48,
            rx: 0.30,
            ry: 0.30,
            r: 112.0,
            g: 86.0,
            b: 168.0,
            strength: 0.55,
        },
        // Bright periwinkle-sky blue sweep lower-left
        GradientBlob {
            cx: 0.10,
            cy: 0.78,
            rx: 0.48,
            ry: 0.34,
            r: 108.0,
            g: 168.0,
            b: 242.0,
            strength: 0.92,
        },
        // Soft sky blue bottom-center
        GradientBlob {
            cx: 0.50,
            cy: 0.96,
            rx: 0.52,
            ry: 0.30,
            r: 98.0,
            g: 162.0,
            b: 236.0,
            strength: 0.90,
        },
        // Soft sky blue bottom-right
        GradientBlob {
            cx: 0.92,
            cy: 0.92,
            rx: 0.42,
            ry: 0.30,
            r: 104.0,
            g: 164.0,
            b: 238.0,
            strength: 0.88,
        },
    ];
    let bgra = render_mesh_bgra(W, H, (28.0, 22.0, 48.0), (96.0, 158.0, 232.0), &blobs);
    bgra_to_render_image(W, H, bgra).expect("valid auth backdrop dimensions")
}

/// Subtle top-edge ambient glow for the Virtual Desktops screen, melting into `#0c0e14`.
fn build_picker_backdrop() -> Arc<RenderImage> {
    const W: u32 = 480;
    const H: u32 = 160;
    let blobs = [
        GradientBlob {
            cx: 0.18,
            cy: 0.0,
            rx: 0.45,
            ry: 0.80,
            r: 92.0,
            g: 46.0,
            b: 186.0,
            strength: 0.28,
        },
        GradientBlob {
            cx: 0.82,
            cy: 0.0,
            rx: 0.42,
            ry: 0.78,
            r: 56.0,
            g: 130.0,
            b: 214.0,
            strength: 0.22,
        },
    ];
    let mut bgra = render_mesh_bgra(W, H, (18.0, 18.0, 32.0), (12.0, 14.0, 20.0), &blobs);
    // Fade the bottom 60% smoothly into exact BG_APP (12, 14, 20) so there is never a seam.
    let w = W as usize;
    let h = H as usize;
    for y in 0..h {
        let v = y as f32 / (h - 1) as f32;
        if v > 0.40 {
            let fade = ((v - 0.40) / 0.60).clamp(0.0, 1.0);
            let fade = fade * fade * (3.0 - 2.0 * fade);
            let row = y * w * 4;
            for x in 0..w {
                let i = row + x * 4;
                bgra[i] = (bgra[i] as f32 * (1.0 - fade) + 20.0 * fade).round() as u8;
                bgra[i + 1] = (bgra[i + 1] as f32 * (1.0 - fade) + 14.0 * fade).round() as u8;
                bgra[i + 2] = (bgra[i + 2] as f32 * (1.0 - fade) + 12.0 * fade).round() as u8;
            }
        }
    }
    bgra_to_render_image(W, H, bgra).expect("valid picker backdrop dimensions")
}

// ---------------------------------------------------------------------------
// UTF-8 safe single-line text input state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct TextFieldState {
    value: String,
    cursor: usize, // char offset in 0..=char_len
    select_all: bool,
}

impl TextFieldState {
    fn new(initial: String) -> Self {
        let cursor = initial.chars().count();
        Self {
            value: initial,
            cursor,
            select_all: false,
        }
    }

    fn char_len(&self) -> usize {
        self.value.chars().count()
    }

    fn byte_index_of(&self, char_idx: usize) -> usize {
        self.value
            .char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(self.value.len())
    }

    fn insert(&mut self, text: &str) {
        let clean: String = text.chars().filter(|c| !c.is_control()).collect();
        if clean.is_empty() {
            return;
        }
        if self.select_all {
            self.value.clear();
            self.cursor = 0;
            self.select_all = false;
        }
        let byte_idx = self.byte_index_of(self.cursor);
        self.value.insert_str(byte_idx, &clean);
        self.cursor += clean.chars().count();
    }

    fn backspace(&mut self) {
        if self.select_all {
            self.clear();
            return;
        }
        if self.cursor == 0 {
            return;
        }
        let end = self.byte_index_of(self.cursor);
        let start = self.byte_index_of(self.cursor - 1);
        self.value.drain(start..end);
        self.cursor -= 1;
    }

    fn delete(&mut self) {
        if self.select_all {
            self.clear();
            return;
        }
        if self.cursor >= self.char_len() {
            return;
        }
        let start = self.byte_index_of(self.cursor);
        let end = self.byte_index_of(self.cursor + 1);
        self.value.drain(start..end);
    }

    fn move_left(&mut self) {
        self.select_all = false;
        self.cursor = self.cursor.saturating_sub(1);
    }

    fn move_right(&mut self) {
        self.select_all = false;
        self.cursor = (self.cursor + 1).min(self.char_len());
    }

    fn move_home(&mut self) {
        self.select_all = false;
        self.cursor = 0;
    }

    fn move_end(&mut self) {
        self.select_all = false;
        self.cursor = self.char_len();
    }

    fn select_all(&mut self) {
        self.select_all = !self.value.is_empty();
        self.cursor = self.char_len();
    }

    fn clear(&mut self) {
        self.value.clear();
        self.cursor = 0;
        self.select_all = false;
    }

    fn display_parts(&self, masked: bool) -> (String, String) {
        if masked {
            let total = self.char_len();
            let before = "•".repeat(self.cursor.min(total));
            let after = "•".repeat(total.saturating_sub(self.cursor));
            (before, after)
        } else {
            let byte_idx = self.byte_index_of(self.cursor);
            (
                self.value[..byte_idx].to_string(),
                self.value[byte_idx..].to_string(),
            )
        }
    }
}

// Clipboard operations in the GPUI launcher use GPUI's native `cx.read_from_clipboard()`
// and `cx.write_to_clipboard()` directly on the UI thread (no `arboard` re-init per keystroke).

// ---------------------------------------------------------------------------
// Launcher state & events
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppMode {
    Login,
    VmPicker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoginField {
    ServerUrl,
    Email,
    Password,
}

impl LoginField {
    fn next(self) -> Self {
        match self {
            Self::ServerUrl => Self::Email,
            Self::Email => Self::Password,
            Self::Password => Self::ServerUrl,
        }
    }

    fn prev(self) -> Self {
        match self {
            Self::ServerUrl => Self::Password,
            Self::Email => Self::ServerUrl,
            Self::Password => Self::Email,
        }
    }
}

enum LauncherEvent {
    LoginResult(Result<(InfinibayApi, UserInfo, Vec<MachineInfo>), String>),
    MachinesResult(Result<Vec<MachineInfo>, String>),
    PowerOnResult {
        vm_name: String,
        result: Result<(), String>,
    },
    ConnectResult {
        vm_name: String,
        result: Result<InfiniGpuConnection, String>,
    },
    UsbDevicesLoaded(Vec<UsbDeviceInfo>),
    ViewerExited {
        vm_name: String,
        error: Option<String>,
    },
}

struct GpuiLauncher {
    base_cfg: ClientConfig,
    mode: AppMode,
    focus_handle: FocusHandle,
    tx: EventSender,
    rx: mpsc::Receiver<LauncherEvent>,

    // Embedded & generated visuals
    logo_image: Arc<Image>,
    auth_backdrop: Arc<RenderImage>,
    picker_backdrop: Arc<RenderImage>,

    // Login state
    server_url: TextFieldState,
    email: TextFieldState,
    password: TextFieldState,
    focused_field: LoginField,
    show_password: bool,
    caret_visible: bool,
    last_caret_toggle: Instant,

    // Signed-in state
    api: Option<InfinibayApi>,
    user: Option<UserInfo>,
    machines: Vec<MachineInfo>,

    // Peripherals & sharing (forwarded to viewer on connect)
    mic_enabled: bool,
    usb_devices: Vec<UsbDeviceInfo>,
    selected_usb: Vec<(u16, u16)>,
    share_dir: Option<PathBuf>,
    picking_share_dir: bool,
    usb_scanning: bool,
    peripherals_expanded: bool,

    // Feedback
    busy_message: Option<String>,
    error_message: Option<String>,
    info_message: Option<String>,
}

impl GpuiLauncher {
    fn new(base_cfg: ClientConfig, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let saved = load_saved_config();
        let initial_url = base_cfg
            .initial_server_url
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(saved.server_url);
        let initial_focus = if initial_url.trim().is_empty() {
            LoginField::ServerUrl
        } else if saved.email.trim().is_empty() {
            LoginField::Email
        } else {
            LoginField::Password
        };
        let mic_enabled = base_cfg.mic_enabled;
        let selected_usb: Vec<(u16, u16)> = base_cfg
            .usb_devices
            .iter()
            .copied()
            .take(MAX_USB_SLOTS)
            .collect();
        let share_dir = base_cfg.share_dir.clone();

        let (raw_tx, rx) = mpsc::channel::<LauncherEvent>();
        let wakeup = Arc::new(AsyncNotify::new());
        let tx = EventSender {
            tx: raw_tx,
            wakeup: Arc::clone(&wakeup),
        };

        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        window.set_window_title(TITLE_LOGIN);

        let logo_image = Arc::new(Image::from_bytes(ImageFormat::Png, LOGO_PNG.to_vec()));
        let auth_backdrop = build_auth_backdrop();
        let picker_backdrop = build_picker_backdrop();

        // Event-driven wakeup loop (wakes immediately on background events, or on caret blink).
        let wakeup_loop = Arc::clone(&wakeup);
        cx.spawn_in(window, async move |this, cx| {
            let mut next_sleep = CARET_BLINK_INTERVAL;
            loop {
                race_unit(
                    wakeup_loop.notified(),
                    cx.background_executor().timer(next_sleep),
                )
                .await;
                let res = this.update_in(cx, |launcher, window, cx| {
                    let mut dirty = launcher.drain_events(window, cx);
                    let now = Instant::now();
                    if launcher.mode == AppMode::Login && window.is_window_active() {
                        let elapsed = now.saturating_duration_since(launcher.last_caret_toggle);
                        if elapsed >= CARET_BLINK_INTERVAL {
                            launcher.caret_visible = !launcher.caret_visible;
                            launcher.last_caret_toggle = now;
                            dirty = true;
                        }
                        if dirty {
                            cx.notify();
                        }
                        let rem = CARET_BLINK_INTERVAL
                            .saturating_sub(now.saturating_duration_since(launcher.last_caret_toggle));
                        rem.max(Duration::from_millis(20))
                    } else {
                        if launcher.mode == AppMode::Login && !launcher.caret_visible {
                            launcher.caret_visible = true;
                            dirty = true;
                        }
                        if dirty {
                            cx.notify();
                        }
                        // Sleep longer when no caret is blinking; `AsyncNotify` still wakes instantly.
                        Duration::from_secs(5)
                    }
                });
                match res {
                    Ok(dur) => next_sleep = dur,
                    Err(_) => break,
                }
            }
        })
        .detach();

        Self {
            base_cfg,
            mode: AppMode::Login,
            focus_handle,
            tx,
            rx,
            logo_image,
            auth_backdrop,
            picker_backdrop,
            server_url: TextFieldState::new(initial_url),
            email: TextFieldState::new(saved.email),
            password: TextFieldState::default(),
            focused_field: initial_focus,
            show_password: false,
            caret_visible: true,
            last_caret_toggle: Instant::now(),
            api: None,
            user: None,
            machines: Vec::new(),
            mic_enabled,
            usb_devices: Vec::new(),
            selected_usb,
            share_dir,
            picking_share_dir: false,
            usb_scanning: false,
            peripherals_expanded: true,
            busy_message: None,
            error_message: None,
            info_message: None,
        }
    }

    fn reset_caret(&mut self) {
        self.caret_visible = true;
        self.last_caret_toggle = Instant::now();
    }

    fn active_field_mut(&mut self) -> &mut TextFieldState {
        match self.focused_field {
            LoginField::ServerUrl => &mut self.server_url,
            LoginField::Email => &mut self.email,
            LoginField::Password => &mut self.password,
        }
    }

    fn focus_field(&mut self, field: LoginField, window: &mut Window, cx: &mut Context<Self>) {
        if self.focused_field != field {
            self.active_field_mut().select_all = false;
            self.focused_field = field;
        }
        self.active_field_mut().select_all = false;
        self.reset_caret();
        window.focus(&self.focus_handle, cx);
        cx.notify();
    }

    fn submit_login(&mut self, cx: &mut Context<Self>) {
        if self.busy_message.is_some() {
            return;
        }
        let url = self.server_url.value.trim().to_string();
        let email = self.email.value.trim().to_string();
        let password = self.password.value.clone();
        if url.is_empty() {
            self.error_message = Some("Please enter the Infinibay Server URL.".to_string());
            cx.notify();
            return;
        }
        if email.is_empty() || password.is_empty() {
            self.error_message = Some("Email address and password are required.".to_string());
            cx.notify();
            return;
        }

        self.error_message = None;
        self.info_message = None;
        self.busy_message = Some("Signing in…".to_string());
        cx.notify();

        let tx = self.tx.clone();
        thread::spawn(move || {
            let res = (|| -> Result<(InfinibayApi, UserInfo, Vec<MachineInfo>), String> {
                let mut api = InfinibayApi::new(&url)?;
                let user = api.login(&email, &password)?;
                // Never persist plaintext password — only server_url and email.
                let mut updated = load_saved_config();
                updated.server_url = url;
                updated.email = email;
                save_client_config(&updated);
                let machines = api.list_machines()?;
                Ok((api, user, machines))
            })();
            tx.send(LauncherEvent::LoginResult(res));
        });
    }

    fn refresh_machines(&mut self) {
        if self.busy_message.is_some() {
            return;
        }
        let Some(api) = self.api.clone() else {
            return;
        };
        self.error_message = None;
        self.busy_message = Some("Refreshing desktops…".to_string());
        let tx = self.tx.clone();
        thread::spawn(move || {
            tx.send(LauncherEvent::MachinesResult(api.list_machines()));
        });
    }

    fn start_vm(&mut self, vm_id: String, vm_name: String) {
        if self.busy_message.is_some() {
            return;
        }
        let Some(api) = self.api.clone() else {
            return;
        };
        self.error_message = None;
        self.info_message = None;
        self.busy_message = Some(format!("Starting {vm_name}…"));
        let tx = self.tx.clone();
        thread::spawn(move || {
            let result = api.power_on(&vm_id);
            tx.send(LauncherEvent::PowerOnResult { vm_name, result });
        });
    }

    fn connect_vm(&mut self, vm_id: String, vm_name: String) {
        if self.busy_message.is_some() {
            return;
        }
        let Some(api) = self.api.clone() else {
            return;
        };
        self.error_message = None;
        self.info_message = None;
        self.busy_message = Some(format!("Connecting to {vm_name}…"));
        let tx = self.tx.clone();
        thread::spawn(move || {
            let result = api.get_infinigpu_connection(&vm_id);
            tx.send(LauncherEvent::ConnectResult { vm_name, result });
        });
    }

    fn sign_out(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.api = None;
        self.user = None;
        self.machines.clear();
        self.password.clear();
        self.show_password = false;
        self.busy_message = None;
        self.error_message = None;
        self.info_message = None;
        self.focused_field = LoginField::Password;
        self.mode = AppMode::Login;
        self.reset_caret();
        window.set_window_title(TITLE_LOGIN);
        window.focus(&self.focus_handle, cx);
        cx.notify();
    }

    fn rescan_usb_devices(&mut self) {
        if self.usb_scanning {
            return;
        }
        self.usb_scanning = true;
        let tx = self.tx.clone();
        thread::spawn(move || {
            let mut devices = list_usb_devices();
            devices.sort_by_key(|d| match d.device_class {
                0x01 | 0x10 => 0u8,
                0x03 => 1,
                0x08 => 2,
                0x0e => 3,
                0x00 => 4,
                _ => 5,
            });
            tx.send(LauncherEvent::UsbDevicesLoaded(devices));
        });
    }

    fn pick_share_dir(&mut self, cx: &mut Context<Self>) {
        if self.picking_share_dir {
            return;
        }
        self.picking_share_dir = true;
        self.error_message = None;
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select Local Folder to Share with Desktop".into()),
        });
        cx.spawn(async move |this, cx| {
            let outcome = rx.await;
            let _ = this.update(cx, |launcher, cx| {
                launcher.picking_share_dir = false;
                match outcome {
                    Ok(Ok(Some(paths))) => {
                        if let Some(dir) = paths.into_iter().next() {
                            launcher.share_dir = Some(dir);
                            launcher.error_message = None;
                        }
                    }
                    Ok(Ok(None)) | Err(_) => {}
                    Ok(Err(e)) => {
                        launcher.error_message = Some(format!("Folder picker error: {e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn toggle_usb(&mut self, vid: u16, pid: u16) {
        if let Some(pos) = self
            .selected_usb
            .iter()
            .position(|&(v, p)| v == vid && p == pid)
        {
            self.selected_usb.remove(pos);
            self.info_message = None;
        } else if self.selected_usb.len() < MAX_USB_SLOTS {
            self.selected_usb.push((vid, pid));
            self.info_message = None;
        } else {
            self.info_message = Some(format!(
                "Maximum {MAX_USB_SLOTS} USB devices can be redirected at once."
            ));
        }
    }

    fn launch_viewer(&mut self, vm_name: String, conn: InfiniGpuConnection) {
        let mut cfg = self.base_cfg.clone();
        cfg.host = conn.host;
        cfg.port = conn.port;
        cfg.ticket = conn.ticket;
        cfg.vm_id = conn.vm_id;
        cfg.vm_name = Some(vm_name.clone());
        let api_is_tls = self.api.as_ref().is_some_and(|a| a.is_tls());
        cfg.allow_plaintext = self.base_cfg.allow_plaintext
            || (infinigpu_proto::is_loopback_host(&cfg.host) && !api_is_tls);
        cfg.initial_server_url = conn
            .api_url
            .or_else(|| self.api.as_ref().map(|a| a.server_url().to_string()));
        cfg.api_auth_token = conn.auth_token.or_else(|| {
            self.api
                .as_ref()
                .and_then(|a| a.bearer_token().map(ToString::to_string))
        });
        cfg.reconnect_token = None;
        cfg.headless = false;
        cfg.mic_enabled = self.mic_enabled;
        cfg.usb_devices = self.selected_usb.clone();
        cfg.share_dir = self.share_dir.clone();

        match spawn_gpui_viewer_process(&cfg) {
            Ok((mut child, tmp_path)) => {
                self.error_message = None;
                // Keep launcher responsive while viewer runs (do not hold `busy_message` lock).
                self.info_message = Some(format!("Opened desktop viewer for {vm_name}."));
                let tx = self.tx.clone();
                let _ = thread::Builder::new()
                    .name("infinigpu-viewer-wait".into())
                    .spawn(move || {
                        let status = child.wait();
                        let _ = std::fs::remove_file(&tmp_path);
                        let error = match status {
                            Ok(s) if s.success() => None,
                            Ok(s) => Some(format!(
                                "Viewer exited with status {}",
                                s.code()
                                    .map(|c| c.to_string())
                                    .unwrap_or_else(|| "signal".to_string())
                            )),
                            Err(e) => Some(format!("Failed waiting for viewer: {e}")),
                        };
                        tx.send(LauncherEvent::ViewerExited { vm_name, error });
                    });
            }
            Err(e) => {
                log::warn!("Failed to spawn GPUI viewer process: {e}");
                self.error_message = Some(format!("Could not launch viewer: {e}"));
            }
        }
    }

    fn drain_events(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let mut dirty = false;
        while let Ok(ev) = self.rx.try_recv() {
            dirty = true;
            match ev {
                LauncherEvent::LoginResult(res) => {
                    self.busy_message = None;
                    match res {
                        Ok((api, user, machines)) => {
                            self.api = Some(api);
                            self.user = Some(user);
                            self.machines = machines;
                            self.password.clear();
                            self.show_password = false;
                            self.error_message = None;
                            self.info_message = None;
                            self.mode = AppMode::VmPicker;
                            window.set_window_title(TITLE_PICKER);
                            self.rescan_usb_devices();
                        }
                        Err(e) => {
                            self.error_message = Some(friendly_auth_error(&e));
                        }
                    }
                }
                LauncherEvent::MachinesResult(res) => {
                    self.busy_message = None;
                    match res {
                        Ok(list) => {
                            self.machines = list;
                            self.error_message = None;
                        }
                        Err(e) => {
                            self.error_message = Some(e);
                        }
                    }
                }
                LauncherEvent::PowerOnResult { vm_name, result } => {
                    self.busy_message = None;
                    match result {
                        Ok(()) => {
                            self.info_message = Some(format!(
                                "Started {vm_name}. Refresh in a few seconds once it is running."
                            ));
                            self.refresh_machines();
                        }
                        Err(e) => {
                            self.error_message = Some(format!("Failed to start {vm_name}: {e}"));
                        }
                    }
                }
                LauncherEvent::ConnectResult { vm_name, result } => {
                    self.busy_message = None;
                    match result {
                        Ok(conn) => {
                            self.launch_viewer(vm_name, conn);
                        }
                        Err(e) => {
                            self.error_message = Some(format!("Cannot connect to {vm_name}: {e}"));
                        }
                    }
                }
                LauncherEvent::UsbDevicesLoaded(devices) => {
                    self.usb_scanning = false;
                    self.usb_devices = devices;
                }
                LauncherEvent::ViewerExited { vm_name, error } => {
                    self.busy_message = None;
                    if let Some(err) = error {
                        self.error_message = Some(err);
                    } else {
                        self.info_message = Some(format!("Disconnected from {vm_name}."));
                    }
                    window.activate_window();
                    cx.activate(true);
                    window.set_window_title(TITLE_PICKER);
                    self.rescan_usb_devices();
                    self.refresh_machines();
                }
            }
        }
        dirty
    }

    fn handle_key_down(
        &mut self,
        ev: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = ev.keystroke.key.to_ascii_lowercase();
        let mods = ev.keystroke.modifiers;
        let primary = mods.control || mods.platform;

        if self.mode == AppMode::VmPicker {
            if key == "f5" || (primary && key == "r") {
                self.refresh_machines();
                cx.notify();
            }
            return;
        }

        match key.as_str() {
            "tab" => {
                let next = if mods.shift {
                    self.focused_field.prev()
                } else {
                    self.focused_field.next()
                };
                self.focus_field(next, window, cx);
                return;
            }
            "enter" => {
                self.submit_login(cx);
                return;
            }
            "backspace" => {
                if primary {
                    self.active_field_mut().clear();
                } else {
                    self.active_field_mut().backspace();
                }
                self.reset_caret();
                cx.notify();
                return;
            }
            "delete" => {
                self.active_field_mut().delete();
                self.reset_caret();
                cx.notify();
                return;
            }
            "left" => {
                self.active_field_mut().move_left();
                self.reset_caret();
                cx.notify();
                return;
            }
            "right" => {
                self.active_field_mut().move_right();
                self.reset_caret();
                cx.notify();
                return;
            }
            "home" => {
                self.active_field_mut().move_home();
                self.reset_caret();
                cx.notify();
                return;
            }
            "end" => {
                self.active_field_mut().move_end();
                self.reset_caret();
                cx.notify();
                return;
            }
            "a" if primary => {
                self.active_field_mut().select_all();
                self.reset_caret();
                cx.notify();
                return;
            }
            "u" if primary => {
                self.active_field_mut().clear();
                self.reset_caret();
                cx.notify();
                return;
            }
            "v" if primary => {
                if let Some(clip) = cx.read_from_clipboard().and_then(|item| item.text()) {
                    self.active_field_mut().insert(&clip);
                    self.reset_caret();
                    cx.notify();
                }
                return;
            }
            "c" if primary => {
                // Never copy password contents.
                if self.focused_field != LoginField::Password {
                    let field = match self.focused_field {
                        LoginField::ServerUrl => &self.server_url,
                        LoginField::Email => &self.email,
                        LoginField::Password => unreachable!(),
                    };
                    if field.select_all && !field.value.is_empty() {
                        cx.write_to_clipboard(ClipboardItem::new_string(field.value.clone()));
                    }
                }
                return;
            }
            _ => {}
        }

        if primary {
            return;
        }

        if let Some(ref text) = ev.keystroke.key_char {
            if !text.is_empty() && !text.chars().all(|c| c.is_control()) {
                self.active_field_mut().insert(text);
                self.reset_caret();
                cx.notify();
                return;
            }
        }
        if key == "space" {
            self.active_field_mut().insert(" ");
            self.reset_caret();
            cx.notify();
        }
    }

    // -----------------------------------------------------------------------
    // Rendering: Sign-In screen
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn render_login_input(
        &self,
        id: &'static str,
        field: LoginField,
        label: &'static str,
        required: bool,
        placeholder: &'static str,
        masked: bool,
        is_password: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let state = match field {
            LoginField::ServerUrl => &self.server_url,
            LoginField::Email => &self.email,
            LoginField::Password => &self.password,
        };
        let focused = self.focused_field == field;
        let is_empty = state.value.is_empty();
        let (before, after) = state.display_parts(masked);
        let selected_all = state.select_all && focused;
        let show_caret = focused && self.caret_visible && !selected_all;
        let show_pw = self.show_password;

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(3.0))
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(TEXT_SECONDARY))
                    .child(label)
                    .when(required, |el| {
                        el.child(div().text_color(rgb(ACCENT_RED)).child("*"))
                    }),
            )
            .child(
                div()
                    .id(id)
                    .h(px(42.0))
                    .w_full()
                    .px_3()
                    .rounded_lg()
                    .bg(rgb(INPUT_BG))
                    .border_1()
                    .border_color(if focused {
                        rgb(BORDER_FOCUS)
                    } else {
                        rgb(BORDER_SUBTLE)
                    })
                    .hover(|s| {
                        if focused {
                            s.border_color(rgb(BORDER_FOCUS))
                        } else {
                            s.border_color(rgba(0x94a3b866))
                        }
                    })
                    .cursor_text()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, window, cx| {
                            this.focus_field(field, window, cx);
                        }),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .flex()
                            .flex_row()
                            .items_center()
                            .text_sm()
                            .when(is_empty && !focused, |el| {
                                el.text_color(rgb(TEXT_MUTED)).child(placeholder)
                            })
                            .when(!is_empty || focused, |el| {
                                el.text_color(rgb(TEXT_PRIMARY))
                                    .when(selected_all, |inner| {
                                        let full = if masked {
                                            "•".repeat(state.char_len())
                                        } else {
                                            state.value.clone()
                                        };
                                        inner.child(
                                            div()
                                                .bg(rgba(ACCENT_SELECTION))
                                                .rounded(px(3.0))
                                                .px(px(2.0))
                                                .child(full),
                                        )
                                    })
                                    .when(!selected_all, |inner| {
                                        inner
                                            .when(!before.is_empty(), |b| b.child(before))
                                            .when(show_caret, |c| {
                                                c.child(
                                                    div()
                                                        .w(px(1.5))
                                                        .h(px(18.0))
                                                        .flex_shrink_0()
                                                        .bg(rgb(ACCENT_CARET)),
                                                )
                                            })
                                            .when(!show_caret && focused, |c| {
                                                c.child(
                                                    div()
                                                        .w(px(1.5))
                                                        .h(px(18.0))
                                                        .flex_shrink_0(),
                                                )
                                            })
                                            .when(!after.is_empty(), |a| a.child(after))
                                            .when(is_empty && focused, |p| {
                                                p.child(
                                                    div()
                                                        .ml(px(2.0))
                                                        .text_color(rgb(TEXT_MUTED))
                                                        .child(placeholder),
                                                )
                                            })
                                    })
                            }),
                    )
                    .when(is_password, |el| {
                        el.child(
                            div()
                                .id("btn-toggle-password")
                                .flex_shrink_0()
                                .px_2()
                                .py(px(3.0))
                                .rounded_md()
                                .cursor_pointer()
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_SECONDARY))
                                .hover(|s| {
                                    s.bg(rgba(0xffffff10)).text_color(rgb(TEXT_PRIMARY))
                                })
                                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                    cx.stop_propagation();
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_password = !this.show_password;
                                    this.reset_caret();
                                    cx.notify();
                                }))
                                .child(if show_pw { "Hide" } else { "Show" }),
                        )
                    }),
            )
    }

    fn render_login(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.busy_message.is_some();
        let error = self.error_message.clone();

        div()
            .id("login-screen")
            .relative()
            .size_full()
            .overflow_hidden()
            .bg(rgb(BG_APP))
            // Full-bleed procedural aurora mesh gradient
            .child(
                div()
                    .absolute()
                    .inset_0()
                    .size_full()
                    .overflow_hidden()
                    .child(
                        img(Arc::clone(&self.auth_backdrop))
                            .size_full()
                            .object_fit(ObjectFit::Fill),
                    ),
            )
            // Centered column: logo + card + frosted footer pill
            .child(
                div()
                    .relative()
                    .size_full()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .px_4()
                    .py_6()
                    .gap_5()
                    .child(
                        img(Arc::clone(&self.logo_image))
                            .w(px(148.0))
                            .h(px(61.0))
                            .object_fit(ObjectFit::Contain),
                    )
                    .child(
                        div()
                            .w(px(440.0))
                            .max_w_full()
                            .rounded_2xl()
                            .bg(rgba(CARD_BG_LOGIN))
                            .border_1()
                            .border_color(rgba(BORDER_CARD))
                            .shadow_2xl()
                            .p_8()
                            .flex()
                            .flex_col()
                            .gap_5()
                            // Heading & subtitle
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .text_2xl()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .text_center()
                                            .child("Welcome back"),
                                    )
                                    .child(
                                        div()
                                            .text_sm()
                                            .text_color(rgb(TEXT_SECONDARY))
                                            .text_center()
                                            .child("Sign in to access your desktops."),
                                    ),
                            )
                            // Inputs
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap_4()
                                    .child(self.render_login_input(
                                        "input-server-url",
                                        LoginField::ServerUrl,
                                        "Server URL",
                                        false,
                                        "http://127.0.0.1:4000",
                                        false,
                                        false,
                                        cx,
                                    ))
                                    .child(self.render_login_input(
                                        "input-email",
                                        LoginField::Email,
                                        "Email address",
                                        true,
                                        "admin@infinibay.com",
                                        false,
                                        false,
                                        cx,
                                    ))
                                    .child(self.render_login_input(
                                        "input-password",
                                        LoginField::Password,
                                        "Password",
                                        true,
                                        "Enter your password",
                                        !self.show_password,
                                        true,
                                        cx,
                                    )),
                            )
                            // Inline error banner
                            .when_some(error, |el, msg| {
                                el.child(
                                    div()
                                        .w_full()
                                        .px_3()
                                        .py_2p5()
                                        .rounded_lg()
                                        .bg(rgb(ERROR_BG))
                                        .border_1()
                                        .border_color(rgb(ERROR_BORDER))
                                        .text_xs()
                                        .text_color(rgb(ERROR_TEXT))
                                        .whitespace_normal()
                                        .child(msg),
                                )
                            })
                            // Sign in button
                            .child(
                                div()
                                    .id("btn-sign-in")
                                    .w_full()
                                    .h(px(42.0))
                                    .rounded_lg()
                                    .bg(rgb(BTN_PRIMARY))
                                    .when(busy, |s| s.opacity(0.68))
                                    .when(!busy, |s| {
                                        s.cursor_pointer()
                                            .hover(|h| h.bg(rgb(BTN_PRIMARY_HOVER)))
                                    })
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .justify_center()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.submit_login(cx);
                                    }))
                                    .child(if busy { "Signing in…" } else { "Sign in" }),
                            ),
                    )
                    // Bottom frosted pill badge
                    .child(
                        div()
                            .px(px(14.0))
                            .py(px(5.0))
                            .rounded_full()
                            .bg(rgba(FOOTER_PILL_BG))
                            .border_1()
                            .border_color(rgba(0xffffff10))
                            .text_xs()
                            .text_color(rgba(FOOTER_PILL_TEXT))
                            .child("Infinibay Client · Powered by InfiniGPU"),
                    ),
            )
    }

    // -----------------------------------------------------------------------
    // Rendering: Virtual Desktops screen
    // -----------------------------------------------------------------------

    fn render_vm_picker(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let busy = self.busy_message.is_some();
        let user_label = self
            .user
            .as_ref()
            .map(|u| {
                let name = u.display_name();
                if name.eq_ignore_ascii_case(&u.email) {
                    u.email.clone()
                } else {
                    format!("{name} · {}", u.email)
                }
            })
            .unwrap_or_else(|| "Signed in".to_string());

        let error = self.error_message.clone();
        let info_or_busy = self
            .busy_message
            .as_ref()
            .map(|m| (m.clone(), true))
            .or_else(|| self.info_message.as_ref().map(|m| (m.clone(), false)));

        let mic_on = self.mic_enabled;
        let picking = self.picking_share_dir;
        let share_dir_display = self.share_dir.as_ref().map(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| p.display().to_string())
        });
        let usb_selected_count = self.selected_usb.len();
        let usb_full = usb_selected_count >= MAX_USB_SLOTS;
        let usb_scanning = self.usb_scanning;
        let expanded = self.peripherals_expanded;

        div()
            .id("picker-screen")
            .relative()
            .size_full()
            .bg(rgb(BG_APP))
            .flex()
            .flex_col()
            .overflow_hidden()
            // Subtle top ambient gradient
            .child(
                div()
                    .absolute()
                    .top_0()
                    .left_0()
                    .right_0()
                    .w_full()
                    .h(px(260.0))
                    .overflow_hidden()
                    .child(
                        img(Arc::clone(&self.picker_backdrop))
                            .size_full()
                            .object_fit(ObjectFit::Fill),
                    ),
            )
            // Top header bar
            .child(
                div()
                    .relative()
                    .h(px(64.0))
                    .w_full()
                    .flex_shrink_0()
                    .px_6()
                    .bg(rgba(0x0c0e14cc))
                    .border_b_1()
                    .border_color(rgba(0xffffff12))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_4()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_3()
                            .min_w_0()
                            .child(
                                img(Arc::clone(&self.logo_image))
                                    .w(px(36.0))
                                    .h(px(15.0))
                                    .flex_shrink_0()
                                    .object_fit(ObjectFit::Contain),
                            )
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .flex_shrink_0()
                                    .child("Infinibay"),
                            )
                            .child(
                                div()
                                    .w(px(1.0))
                                    .h(px(16.0))
                                    .flex_shrink_0()
                                    .bg(rgba(0xffffff1f)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .child(user_label),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .flex_shrink_0()
                            .child(
                                div()
                                    .id("btn-refresh-vms")
                                    .h(px(32.0))
                                    .px_3()
                                    .rounded_lg()
                                    .bg(rgb(BTN_SECONDARY))
                                    .border_1()
                                    .border_color(rgb(BORDER_SUBTLE))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_xs()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .when(busy, |s| s.opacity(0.55))
                                    .when(!busy, |s| {
                                        s.cursor_pointer()
                                            .hover(|h| h.bg(rgb(BTN_SECONDARY_HOVER)))
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.refresh_machines();
                                        cx.notify();
                                    }))
                                    .child("Refresh"),
                            )
                            .child(
                                div()
                                    .id("btn-sign-out")
                                    .h(px(32.0))
                                    .px_3()
                                    .rounded_lg()
                                    .bg(rgba(0xffffff08))
                                    .border_1()
                                    .border_color(rgba(0xffffff14))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_xs()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .hover(|s| {
                                        s.bg(rgba(0xffffff14)).text_color(rgb(TEXT_PRIMARY))
                                    })
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.sign_out(window, cx);
                                    }))
                                    .child("Sign out"),
                            ),
                    ),
            )
            // Scrollable main body
            .child(
                div()
                    .id("picker-scroll")
                    .relative()
                    .flex_1()
                    .w_full()
                    .overflow_y_scroll()
                    .px_6()
                    .py_5()
                    .child(
                        div()
                            .w_full()
                            .max_w(px(960.0))
                            .mx_auto()
                            .flex()
                            .flex_col()
                            .gap_5()
                            // Error banner
                            .when_some(error, |el, msg| {
                                el.child(
                                    div()
                                        .w_full()
                                        .px(px(14.0))
                                        .py_2p5()
                                        .rounded_lg()
                                        .bg(rgb(ERROR_BG))
                                        .border_1()
                                        .border_color(rgb(ERROR_BORDER))
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .justify_between()
                                        .gap_3()
                                        .child(
                                            div()
                                                .flex_1()
                                                .text_xs()
                                                .text_color(rgb(ERROR_TEXT))
                                                .whitespace_normal()
                                                .child(msg),
                                        )
                                        .child(
                                            div()
                                                .id("btn-dismiss-error")
                                                .px_1p5()
                                                .rounded_sm()
                                                .cursor_pointer()
                                                .text_sm()
                                                .text_color(rgb(ERROR_TEXT))
                                                .hover(|s| s.bg(rgba(0xffffff14)))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.error_message = None;
                                                    cx.notify();
                                                }))
                                                .child("×"),
                                        ),
                                )
                            })
                            // Busy / info banner
                            .when_some(info_or_busy, |el, (msg, is_busy)| {
                                el.child(
                                    div()
                                        .w_full()
                                        .px(px(14.0))
                                        .py_2p5()
                                        .rounded_lg()
                                        .bg(rgb(INFO_BG))
                                        .border_1()
                                        .border_color(rgb(INFO_BORDER))
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .justify_between()
                                        .gap_3()
                                        .child(
                                            div()
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap_2()
                                                .flex_1()
                                                .child(
                                                    div()
                                                        .w(px(7.0))
                                                        .h(px(7.0))
                                                        .flex_shrink_0()
                                                        .rounded_full()
                                                        .bg(rgb(if is_busy {
                                                            ACCENT_AMBER
                                                        } else {
                                                            INFO_TEXT
                                                        })),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(rgb(INFO_TEXT))
                                                        .whitespace_normal()
                                                        .child(msg),
                                                ),
                                        )
                                        .when(!is_busy, |row| {
                                            row.child(
                                                div()
                                                    .id("btn-dismiss-info")
                                                    .px_1p5()
                                                    .rounded_sm()
                                                    .cursor_pointer()
                                                    .text_sm()
                                                    .text_color(rgb(INFO_TEXT))
                                                    .hover(|s| s.bg(rgba(0xffffff14)))
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.info_message = None;
                                                        cx.notify();
                                                    }))
                                                    .child("×"),
                                            )
                                        }),
                                )
                            })
                            // Peripherals & Sharing card
                            .child(self.render_peripherals_card(
                                expanded,
                                mic_on,
                                picking,
                                share_dir_display,
                                usb_selected_count,
                                usb_full,
                                usb_scanning,
                                cx,
                            ))
                            // Your Desktops section
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap_3()
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_sm()
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(rgb(TEXT_PRIMARY))
                                                    .child(format!(
                                                        "Your Desktops ({})",
                                                        self.machines.len()
                                                    )),
                                            ),
                                    )
                                    .when(self.machines.is_empty(), |el| {
                                        el.child(
                                            div()
                                                .w_full()
                                                .py_10()
                                                .px_6()
                                                .rounded_xl()
                                                .bg(rgb(CARD_SURFACE))
                                                .border_1()
                                                .border_color(rgba(BORDER_CARD))
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .text_sm()
                                                .text_color(rgb(TEXT_SECONDARY))
                                                .child(if busy {
                                                    "Loading virtual desktops…"
                                                } else {
                                                    "No virtual desktops found for this account."
                                                }),
                                        )
                                    })
                                    .children(
                                        self.machines
                                            .iter()
                                            .enumerate()
                                            .map(|(idx, vm)| self.render_vm_card(idx, vm, busy, cx)),
                                    ),
                            ),
                    ),
            )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_peripherals_card(
        &self,
        expanded: bool,
        mic_on: bool,
        picking: bool,
        share_dir_display: Option<String>,
        usb_selected_count: usize,
        usb_full: bool,
        usb_scanning: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .w_full()
            .rounded_xl()
            .bg(rgba(CARD_SURFACE_TRANSLUCENT))
            .border_1()
            .border_color(rgba(BORDER_CARD))
            .p_4()
            .flex()
            .flex_col()
            .gap_3()
            // Header row
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .id("btn-toggle-peripherals")
                            .cursor_pointer()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.peripherals_expanded = !this.peripherals_expanded;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .child(if expanded {
                                        "▾  Peripherals & Sharing"
                                    } else {
                                        "▸  Peripherals & Sharing"
                                    }),
                            )
                            .when(!expanded, |row| {
                                row.child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(TEXT_MUTED))
                                        .child(format!(
                                            "Mic {} · USB {}/{}",
                                            if mic_on { "On" } else { "Off" },
                                            usb_selected_count,
                                            MAX_USB_SLOTS
                                        )),
                                )
                            }),
                    )
                    .when(expanded, |row| {
                        row.child(
                            div()
                                .id("btn-rescan-usb")
                                .px_2p5()
                                .py(px(4.0))
                                .rounded_md()
                                .bg(rgb(BTN_SECONDARY))
                                .border_1()
                                .border_color(rgb(BORDER_SUBTLE))
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(TEXT_PRIMARY))
                                .when(usb_scanning, |s| s.opacity(0.6))
                                .when(!usb_scanning, |s| {
                                    s.cursor_pointer()
                                        .hover(|h| h.bg(rgb(BTN_SECONDARY_HOVER)))
                                })
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.rescan_usb_devices();
                                    cx.notify();
                                }))
                                .child(if usb_scanning { "Scanning…" } else { "Rescan USB" }),
                        )
                    }),
            )
            .when(expanded, |card| {
                card
                    // Controls row: Mic pill + Share folder + active path chip
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .items_center()
                            .gap_2p5()
                            // Mic toggle pill
                            .child(
                                div()
                                    .id("btn-toggle-mic")
                                    .h(px(32.0))
                                    .px_3()
                                    .rounded_full()
                                    .cursor_pointer()
                                    .bg(if mic_on {
                                        rgb(ACCENT_EMERALD_DARK)
                                    } else {
                                        rgb(BTN_SECONDARY)
                                    })
                                    .border_1()
                                    .border_color(if mic_on {
                                        rgb(ACCENT_EMERALD)
                                    } else {
                                        rgb(BORDER_SUBTLE)
                                    })
                                    .hover(|s| {
                                        if mic_on {
                                            s.opacity(0.9)
                                        } else {
                                            s.bg(rgb(BTN_SECONDARY_HOVER))
                                        }
                                    })
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_2()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.mic_enabled = !this.mic_enabled;
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .w(px(7.0))
                                            .h(px(7.0))
                                            .rounded_full()
                                            .bg(rgb(if mic_on {
                                                ACCENT_EMERALD
                                            } else {
                                                SLATE_BADGE_DOT
                                            })),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .child(if mic_on {
                                                "Microphone: On"
                                            } else {
                                                "Microphone: Off"
                                            }),
                                    ),
                            )
                            // Share folder button
                            .child(
                                div()
                                    .id("btn-share-folder")
                                    .h(px(32.0))
                                    .px_3()
                                    .rounded_lg()
                                    .bg(rgb(BTN_SECONDARY))
                                    .border_1()
                                    .border_color(rgb(BORDER_SUBTLE))
                                    .text_xs()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(TEXT_PRIMARY))
                                    .when(picking, |s| s.opacity(0.6))
                                    .when(!picking, |s| {
                                        s.cursor_pointer()
                                            .hover(|h| h.bg(rgb(BTN_SECONDARY_HOVER)))
                                    })
                                    .flex()
                                    .items_center()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.pick_share_dir(cx);
                                        cx.notify();
                                    }))
                                    .child(if picking {
                                        "Selecting…"
                                    } else {
                                        "Share folder"
                                    }),
                            )
                            // Active folder chip or muted placeholder
                            .when_some(share_dir_display, |row, name| {
                                row.child(
                                    div()
                                        .h(px(30.0))
                                        .px_2p5()
                                        .rounded_full()
                                        .bg(rgb(INFO_BG))
                                        .border_1()
                                        .border_color(rgb(INFO_BORDER))
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .gap_2()
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(INFO_TEXT))
                                                .child(format!("Folder: {name}")),
                                        )
                                        .child(
                                            div()
                                                .id("btn-clear-share")
                                                .w(px(18.0))
                                                .h(px(18.0))
                                                .rounded_full()
                                                .cursor_pointer()
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .text_xs()
                                                .text_color(rgb(INFO_TEXT))
                                                .hover(|s| s.bg(rgba(0xffffff1a)))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.share_dir = None;
                                                    cx.notify();
                                                }))
                                                .child("×"),
                                        ),
                                )
                            })
                            .when(self.share_dir.is_none(), |row| {
                                row.child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(TEXT_MUTED))
                                        .child("No folder shared"),
                                )
                            }),
                    )
                    // USB devices section
                    .child(
                        div()
                            .pt_2()
                            .border_t_1()
                            .border_color(rgba(0xffffff0d))
                            .flex()
                            .flex_col()
                            .gap_2()
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(rgb(TEXT_MUTED))
                                            .child("USB Devices"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(if usb_full {
                                                ACCENT_AMBER
                                            } else {
                                                TEXT_SECONDARY
                                            }))
                                            .child(format!(
                                                "{usb_selected_count} / {MAX_USB_SLOTS}"
                                            )),
                                    ),
                            )
                            .when(self.usb_devices.is_empty(), |el| {
                                el.child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(TEXT_MUTED))
                                        .child(if usb_scanning {
                                            "Scanning connected USB devices…"
                                        } else {
                                            "No non-hub USB devices detected. Connect a device and click Rescan USB."
                                        }),
                                )
                            })
                            .when(!self.usb_devices.is_empty(), |el| {
                                el.child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .flex_wrap()
                                        .gap_2()
                                        .children(self.usb_devices.iter().enumerate().map(
                                            |(idx, dev)| {
                                                let selected = self.selected_usb.iter().any(
                                                    |&(v, p)| {
                                                        v == dev.vendor_id && p == dev.product_id
                                                    },
                                                );
                                                let disabled = usb_full && !selected;
                                                let vid = dev.vendor_id;
                                                let pid = dev.product_id;
                                                div()
                                                    .id(("usb-dev", idx))
                                                    .px_3()
                                                    .py(px(6.0))
                                                    .rounded_lg()
                                                    .bg(if selected {
                                                        rgba(0x7c3aed28)
                                                    } else {
                                                        rgb(INPUT_BG)
                                                    })
                                                    .border_1()
                                                    .border_color(if selected {
                                                        rgb(ACCENT_PURPLE)
                                                    } else {
                                                        rgb(BORDER_SUBTLE)
                                                    })
                                                    .when(disabled, |s| s.opacity(0.5))
                                                    .when(!disabled, |s| {
                                                        s.cursor_pointer().hover(|h| {
                                                            if selected {
                                                                h.bg(rgba(0x7c3aed38))
                                                            } else {
                                                                h.bg(rgb(BTN_SECONDARY_HOVER))
                                                            }
                                                        })
                                                    })
                                                    .flex()
                                                    .flex_row()
                                                    .items_center()
                                                    .gap_2()
                                                    .on_click(cx.listener(
                                                        move |this, _, _, cx| {
                                                            this.toggle_usb(vid, pid);
                                                            cx.notify();
                                                        },
                                                    ))
                                                    .child(
                                                        div()
                                                            .w(px(14.0))
                                                            .h(px(14.0))
                                                            .rounded(px(4.0))
                                                            .flex_shrink_0()
                                                            .bg(if selected {
                                                                rgb(ACCENT_PURPLE)
                                                            } else {
                                                                rgb(CARD_SURFACE)
                                                            })
                                                            .border_1()
                                                            .border_color(if selected {
                                                                rgb(BORDER_FOCUS)
                                                            } else {
                                                                rgb(BORDER_SUBTLE)
                                                            })
                                                            .flex()
                                                            .items_center()
                                                            .justify_center()
                                                            .text_color(rgb(TEXT_PRIMARY))
                                                            .text_size(px(10.0))
                                                            .when(selected, |c| c.child("✓")),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(rgb(if selected {
                                                                TEXT_PRIMARY
                                                            } else {
                                                                TEXT_SECONDARY
                                                            }))
                                                            .child(dev.display_name()),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .text_color(rgb(TEXT_MUTED))
                                                            .child(format!(
                                                                "{} · {}",
                                                                dev.vid_pid_string(),
                                                                dev.class_name()
                                                            )),
                                                    )
                                            },
                                        )),
                                )
                            }),
                    )
            })
    }

    fn render_vm_card(
        &self,
        idx: usize,
        vm: &MachineInfo,
        busy: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let is_running = vm.is_running();
        let is_stopped = vm.is_stopped();
        let (pill_bg, dot_color, pill_text, status_label) = if is_running {
            (ACCENT_EMERALD_DARK, ACCENT_EMERALD, ACCENT_EMERALD, "Running")
        } else if is_stopped {
            (SLATE_BADGE_BG, SLATE_BADGE_DOT, TEXT_SECONDARY, "Stopped")
        } else {
            (ACCENT_AMBER_DARK, ACCENT_AMBER, ACCENT_AMBER, "Busy")
        };
        let status_display = if is_running || is_stopped {
            status_label.to_string()
        } else if vm.status.trim().is_empty() {
            "Starting".to_string()
        } else {
            capitalize_first(&vm.status)
        };

        let badge = os_badge(vm);
        let specs = format_vm_specs(vm);
        let vm_id = vm.id.clone();
        let vm_name = vm.name.clone();

        div()
            .id(("vm-card", idx))
            .w_full()
            .rounded_xl()
            .bg(rgb(CARD_SURFACE))
            .border_1()
            .border_color(rgba(BORDER_CARD))
            .hover(|s| {
                s.bg(rgb(CARD_HOVER))
                    .border_color(rgba(BORDER_CARD_HOVER))
            })
            .px_5()
            .py_4()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap_4()
            // Left: OS badge + name + status + specs
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_4()
                    .min_w_0()
                    .flex_1()
                    .child(
                        div()
                            .w(px(42.0))
                            .h(px(42.0))
                            .rounded_lg()
                            .flex_shrink_0()
                            .bg(rgba(0x7c3aed22))
                            .border_1()
                            .border_color(rgba(0x7c3aed48))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(ACCENT_CARET))
                            .child(badge),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .min_w_0()
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_2p5()
                                    .min_w_0()
                                    .child(
                                        div()
                                            .text_lg()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(TEXT_PRIMARY))
                                            .overflow_hidden()
                                            .whitespace_nowrap()
                                            .child(vm.name.clone()),
                                    )
                                    .child(
                                        div()
                                            .px_2()
                                            .py(px(2.0))
                                            .rounded_full()
                                            .flex_shrink_0()
                                            .bg(rgb(pill_bg))
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap(px(5.0))
                                            .child(
                                                div()
                                                    .w(px(6.0))
                                                    .h(px(6.0))
                                                    .rounded_full()
                                                    .bg(rgb(dot_color)),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(rgb(pill_text))
                                                    .child(status_display),
                                            ),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(TEXT_SECONDARY))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .child(specs),
                            ),
                    ),
            )
            // Right: Connect / Start / Busy button
            .child(if is_running {
                div()
                    .id(("btn-connect-vm", idx))
                    .flex_shrink_0()
                    .h(px(36.0))
                    .px_5()
                    .rounded_lg()
                    .bg(rgb(BTN_PRIMARY))
                    .when(busy, |s| s.opacity(0.6))
                    .when(!busy, |s| {
                        s.cursor_pointer().hover(|h| h.bg(rgb(BTN_PRIMARY_HOVER)))
                    })
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(TEXT_PRIMARY))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.connect_vm(vm_id.clone(), vm_name.clone());
                        cx.notify();
                    }))
                    .child("Connect")
            } else if is_stopped {
                div()
                    .id(("btn-start-vm", idx))
                    .flex_shrink_0()
                    .h(px(36.0))
                    .px_5()
                    .rounded_lg()
                    .bg(rgb(ACCENT_EMERALD_BTN))
                    .when(busy, |s| s.opacity(0.6))
                    .when(!busy, |s| {
                        s.cursor_pointer().hover(|h| h.bg(rgb(ACCENT_EMERALD)))
                    })
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(TEXT_PRIMARY))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.start_vm(vm_id.clone(), vm_name.clone());
                        cx.notify();
                    }))
                    .child("Start")
            } else {
                div()
                    .id(("btn-busy-vm", idx))
                    .flex_shrink_0()
                    .h(px(36.0))
                    .px_5()
                    .rounded_lg()
                    .bg(rgb(BTN_SECONDARY))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(TEXT_MUTED))
                    .child("Busy")
            })
    }
}

impl Render for GpuiLauncher {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("infinigpu-launcher-root")
            .size_full()
            .bg(rgb(BG_APP))
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::handle_key_down))
            .when(self.mode == AppMode::Login, |el| el.child(self.render_login(cx)))
            .when(self.mode == AppMode::VmPicker, |el| {
                el.child(self.render_vm_picker(cx))
            })
    }
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

fn friendly_auth_error(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("invalid credentials")
        || lower.contains("unauthenticated")
        || lower.contains("401")
        || lower.contains("403")
    {
        "Invalid email or password. Please check your credentials and try again.".to_string()
    } else {
        raw.to_string()
    }
}

fn capitalize_first(s: &str) -> String {
    let trimmed = s.trim();
    let mut chars = trimmed.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().collect::<String>() + &chars.as_str().to_ascii_lowercase(),
        None => String::new(),
    }
}

fn os_badge(vm: &MachineInfo) -> &'static str {
    let src = if !vm.os.trim().is_empty() {
        vm.os.to_ascii_lowercase()
    } else {
        vm.template_name
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
    };
    if src.contains("win") {
        "WIN"
    } else if src.contains("ubuntu") {
        "UBU"
    } else if src.contains("fedora") {
        "FED"
    } else if src.contains("debian") {
        "DEB"
    } else if src.contains("arch") {
        "ARC"
    } else if src.contains("linux") {
        "LIN"
    } else {
        "VM"
    }
}

fn format_vm_specs(vm: &MachineInfo) -> String {
    vm.specs_summary().replace(" | ", " · ")
}

// ---------------------------------------------------------------------------
// Public entrypoint
// ---------------------------------------------------------------------------

/// Prepares a macOS/OS opened URL or `file://` URI for passing as a CLI arg to a
/// spawned child process. Never strips `file://` so `cli::decode_file_uri_path` can
/// cleanly decode `%20` percent-escapes and `file://localhost/...` authorities.
pub(crate) fn open_url_spawn_arg(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Runs the GPUI 0.3 Login & Virtual Desktops launcher window.
/// Returns `Err` if opening the window fails so `main.rs` can fall back to `launcher::run_launcher`.
pub fn run_gpui_launcher(base_cfg: ClientConfig) -> Result<(), String> {
    let open_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let open_err_cb = Arc::clone(&open_err);

    let app = application();
    // Handle macOS Apple Events for `infinibay://` / `infinigpu://` URLs and `.infinibay` files.
    app.on_open_urls(|urls| {
        for url in urls {
            let Some(target) = open_url_spawn_arg(&url) else {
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
        cx.on_window_closed(|cx, _window_id| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(920.0), px(660.0)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some(SharedString::from(TITLE_LOGIN)),
                ..Default::default()
            }),
            app_id: Some("infinibay-client".to_string()),
            window_min_size: Some(size(px(520.0), px(560.0))),
            ..Default::default()
        };

        let cfg_for_view = base_cfg.clone();
        let err_holder = Arc::clone(&open_err_cb);
        cx.spawn(async move |cx| {
            let res = cx
                .open_window(options, move |window, cx| {
                    cx.new(|cx| GpuiLauncher::new(cfg_for_view, window, cx))
                })
                .await;
            if let Err(e) = res {
                if let Ok(mut g) = err_holder.lock() {
                    *g = Some(format!("failed to open GPUI launcher window: {e}"));
                }
                cx.update(|cx| cx.quit());
            } else {
                cx.update(|cx| cx.activate(true));
            }
        })
        .detach();
    });

    if let Some(err) = open_err.lock().ok().and_then(|mut g| g.take()) {
        return Err(err);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_field_editing_utf8_and_cursor() {
        let mut f = TextFieldState::default();
        f.insert("hóla");
        assert_eq!(f.value, "hóla");
        assert_eq!(f.cursor, 4);

        f.move_left();
        f.move_left();
        f.insert("X");
        assert_eq!(f.value, "hóXla");
        assert_eq!(f.display_parts(false), ("hóX".into(), "la".into()));
        assert_eq!(f.display_parts(true), ("•••".into(), "••".into()));

        f.backspace();
        assert_eq!(f.value, "hóla");
        f.delete();
        assert_eq!(f.value, "hóa");

        f.move_home();
        f.insert("!");
        assert_eq!(f.value, "!hóa");

        f.move_end();
        f.insert("?");
        assert_eq!(f.value, "!hóa?");

        f.select_all();
        assert!(f.select_all);
        f.insert("new\n\tvalue");
        assert_eq!(f.value, "newvalue");
        assert!(!f.select_all);
    }

    #[test]
    fn login_field_tab_cycles() {
        assert_eq!(LoginField::ServerUrl.next(), LoginField::Email);
        assert_eq!(LoginField::Email.next(), LoginField::Password);
        assert_eq!(LoginField::Password.next(), LoginField::ServerUrl);
        assert_eq!(LoginField::ServerUrl.prev(), LoginField::Password);
    }

    #[test]
    fn generates_procedural_backdrops() {
        let auth = build_auth_backdrop();
        assert_eq!(auth.frame_count(), 1);
        assert_eq!(auth.as_bytes(0).unwrap().len(), 640 * 360 * 4);

        let picker = build_picker_backdrop();
        assert_eq!(picker.frame_count(), 1);
        let bytes = picker.as_bytes(0).unwrap();
        assert_eq!(bytes.len(), 480 * 160 * 4);
        // Bottom-most row fades strictly into BG_APP (#0c0e14 -> BGRA 20, 14, 12, 255).
        let last = bytes.len() - 4;
        assert_eq!(&bytes[last..], &[20, 14, 12, 255]);
    }

    #[test]
    fn formats_specs_and_auth_errors() {
        assert_eq!(
            friendly_auth_error("UNAUTHENTICATED: Invalid credentials"),
            "Invalid email or password. Please check your credentials and try again."
        );
        assert_eq!(friendly_auth_error("connection refused"), "connection refused");

        let vm = MachineInfo {
            id: "1".into(),
            name: "Dev".into(),
            os: "Ubuntu 24.04".into(),
            status: "running".into(),
            cpu_cores: Some(6),
            ram_gb: Some(12),
            disk_size_gb: Some(60),
            gpu_pci_address: Some("0000:01:00.0".into()),
            setup_complete: true,
            template_name: None,
        };
        assert_eq!(os_badge(&vm), "UBU");
        assert_eq!(
            format_vm_specs(&vm),
            "Ubuntu 24.04 · 6 vCPU · 12 GB RAM · 60 GB · GPU"
        );
    }

    #[test]
    fn open_url_spawn_arg_preserves_file_uri_for_percent_decoding() {
        let uri = "  file://localhost/Users/Alice/My%20Desktop.infinibay \n";
        let arg = open_url_spawn_arg(uri).expect("non-empty arg");
        assert_eq!(arg, "file://localhost/Users/Alice/My%20Desktop.infinibay");
        assert!(arg.starts_with("file://"));
        assert_eq!(
            crate::cli::decode_file_uri_path_for_os(arg, false),
            Some(std::path::PathBuf::from("/Users/Alice/My Desktop.infinibay"))
        );
        assert_eq!(open_url_spawn_arg("   "), None);
    }
}
