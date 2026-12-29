//! Native Login & VM Picker GUI (`winit` + `softbuffer`) matching the
//! Infinibay Harbor dark enterprise theme, with seamless single-EventLoop
//! transition into and back from the live InfiniGPU viewer.

use crate::api::{
    load_saved_config, save_client_config, InfiniGpuConnection, InfinibayApi, MachineInfo, UserInfo,
};
use crate::cli::ClientConfig;
use crate::dialogs::pick_directory;
use crate::gui::{ViewerAction, ViewerController, ViewerSignal};
use crate::ui::{
    draw_text, draw_text_clipped, fill_rect, fill_rounded_rect, measure_text, stroke_rect, Rect,
};
use crate::usb::{list_usb_devices, UsbDeviceInfo, MAX_USB_SLOTS};
use softbuffer::{Context, Surface};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{Window, WindowId};

// Infinibay Harbor dark enterprise palette
const BG_COLOR: u32 = 0x000C_0E14;
const CARD_BG: u32 = 0x0014_1722;
const CARD_HOVER_BG: u32 = 0x0019_2238;
const INPUT_BG: u32 = 0x000F_1524;
const BORDER_COLOR: u32 = 0x0024_3047;
const ACCENT: u32 = 0x007C_3AED;
const ACCENT_HOVER: u32 = 0x008B_5CF6;
const GREEN_BG: u32 = 0x0005_9669;
const GREEN_HOVER: u32 = 0x0010_B981;
const BADGE_RUNNING: u32 = 0x0010_B981;
const BADGE_STOPPED: u32 = 0x0064_748B;
const BADGE_BUSY: u32 = 0x00D9_7706;
const BTN_SECONDARY: u32 = 0x001E_293B;
const BTN_SECONDARY_HOVER: u32 = 0x002B_3A52;
const TEXT_PRIMARY: u32 = 0x00F8_FAFC;
const TEXT_SECONDARY: u32 = 0x0094_A3B8;
const TEXT_MUTED: u32 = 0x0064_748B;
const ERROR_BG: u32 = 0x0045_121A;
const ERROR_BORDER: u32 = 0x0099_1B1B;
const ERROR_TEXT: u32 = 0x00FC_A5A5;
const INFO_BG: u32 = 0x0017_2554;
const INFO_BORDER: u32 = 0x001D_4ED8;
const INFO_TEXT: u32 = 0x0093_C5FD;

#[derive(Debug)]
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
    ShareDirPicked(Result<Option<PathBuf>, String>),
    Viewer(ViewerSignal),
    ViewerExited {
        vm_name: String,
        error: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoginField {
    ServerUrl,
    Email,
    Password,
}

enum AppMode {
    Login,
    VmPicker,
    Viewer(Box<ViewerController>),
}

#[derive(Debug, Clone)]
enum HitAction {
    FocusField(LoginField),
    SubmitLogin,
    RefreshVms,
    SignOut,
    StartVm { id: String, name: String },
    ConnectVm { id: String, name: String },
    ToggleMic,
    ToggleUsb { vid: u16, pid: u16 },
    RescanUsb,
    PickShareDir,
    ClearShareDir,
}

struct HitTarget {
    rect: Rect,
    action: HitAction,
}

struct LauncherApp {
    window: Option<Arc<Window>>,
    surface: Option<Surface<Arc<Window>, Arc<Window>>>,
    last_surface_size: (u32, u32),
    proxy: EventLoopProxy<LauncherEvent>,
    base_cfg: ClientConfig,
    mode: AppMode,

    // Login state
    server_url: String,
    email: String,
    password: String,
    focused_field: LoginField,
    modifiers: ModifiersState,

    // Signed-in state
    api: Option<InfinibayApi>,
    user: Option<UserInfo>,
    machines: Vec<MachineInfo>,
    scroll_y: i32,

    // Device & Sharing Options (passed into ViewerController on connect)
    mic_enabled: bool,
    usb_devices: Vec<UsbDeviceInfo>,
    selected_usb: Vec<(u16, u16)>,
    share_dir: Option<PathBuf>,
    picking_share_dir: bool,

    // UI feedback & hit-testing
    busy_message: Option<String>,
    error_message: Option<String>,
    info_message: Option<String>,
    cursor_pos: (f64, f64),
    hit_targets: Vec<HitTarget>,
}

impl LauncherApp {
    fn new(proxy: EventLoopProxy<LauncherEvent>, base_cfg: ClientConfig) -> Self {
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
        Self {
            window: None,
            surface: None,
            last_surface_size: (0, 0),
            proxy,
            base_cfg,
            mode: AppMode::Login,
            server_url: initial_url,
            email: saved.email,
            password: String::new(),
            focused_field: initial_focus,
            modifiers: ModifiersState::empty(),
            api: None,
            user: None,
            machines: Vec::new(),
            scroll_y: 0,
            mic_enabled,
            usb_devices: Vec::new(),
            selected_usb,
            share_dir,
            picking_share_dir: false,
            busy_message: None,
            error_message: None,
            info_message: None,
            cursor_pos: (0.0, 0.0),
            hit_targets: Vec::new(),
        }
    }

    fn request_redraw(&self) {
        if let Some(win) = &self.window {
            win.request_redraw();
        }
    }

    fn active_field_mut(&mut self) -> &mut String {
        match self.focused_field {
            LoginField::ServerUrl => &mut self.server_url,
            LoginField::Email => &mut self.email,
            LoginField::Password => &mut self.password,
        }
    }

    fn submit_login(&mut self) {
        if self.busy_message.is_some() {
            return;
        }
        let url = self.server_url.trim().to_string();
        let email = self.email.trim().to_string();
        let password = self.password.clone();
        if url.is_empty() {
            self.error_message = Some("Please enter the Infinibay Server URL".to_string());
            self.request_redraw();
            return;
        }
        if email.is_empty() || password.is_empty() {
            self.error_message = Some("Email and password are required".to_string());
            self.request_redraw();
            return;
        }

        self.error_message = None;
        self.info_message = None;
        self.busy_message = Some("Signing in...".to_string());
        self.request_redraw();

        let proxy = self.proxy.clone();
        thread::spawn(move || {
            let res = (|| -> Result<(InfinibayApi, UserInfo, Vec<MachineInfo>), String> {
                let mut api = InfinibayApi::new(&url)?;
                let user = api.login(&email, &password)?;
                let mut updated = load_saved_config();
                updated.server_url = url;
                updated.email = email;
                save_client_config(&updated);
                let machines = api.list_machines()?;
                Ok((api, user, machines))
            })();
            let _ = proxy.send_event(LauncherEvent::LoginResult(res));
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
        self.busy_message = Some("Refreshing desktops...".to_string());
        self.request_redraw();

        let proxy = self.proxy.clone();
        thread::spawn(move || {
            let res = api.list_machines();
            let _ = proxy.send_event(LauncherEvent::MachinesResult(res));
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
        self.busy_message = Some(format!("Starting {vm_name}..."));
        self.request_redraw();

        let proxy = self.proxy.clone();
        thread::spawn(move || {
            let result = api.power_on(&vm_id);
            let _ = proxy.send_event(LauncherEvent::PowerOnResult { vm_name, result });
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
        self.busy_message = Some(format!("Connecting to {vm_name}..."));
        self.request_redraw();

        let proxy = self.proxy.clone();
        thread::spawn(move || {
            let result = api.get_infinigpu_connection(&vm_id);
            let _ = proxy.send_event(LauncherEvent::ConnectResult { vm_name, result });
        });
    }

    fn sign_out(&mut self) {
        self.api = None;
        self.user = None;
        self.machines.clear();
        self.password.clear();
        self.scroll_y = 0;
        self.busy_message = None;
        self.error_message = None;
        self.info_message = None;
        self.focused_field = LoginField::Password;
        self.mode = AppMode::Login;
        if let Some(win) = &self.window {
            win.set_title("Infinibay Client - Sign In");
        }
        self.request_redraw();
    }

    fn rescan_usb_devices(&mut self) {
        let proxy = self.proxy.clone();
        thread::spawn(move || {
            let mut devices = list_usb_devices();
            // Prioritize user-facing peripherals (Audio, HID/Gamepads, Mass Storage, Video)
            devices.sort_by_key(|d| match d.device_class {
                0x01 | 0x10 => 0u8, // Audio / Audio-Video
                0x03 => 1,          // HID (gamepads, drawing tablets, etc.)
                0x08 => 2,          // Mass Storage (flash drives)
                0x0e => 3,          // Video (webcams)
                0x00 => 4,          // Per-interface (common for composite audio/gamepad/storage)
                _ => 5,
            });
            let _ = proxy.send_event(LauncherEvent::UsbDevicesLoaded(devices));
        });
    }

    fn pick_share_dir(&mut self) {
        if self.picking_share_dir {
            return;
        }
        self.picking_share_dir = true;
        self.error_message = None;
        self.request_redraw();
        let proxy = self.proxy.clone();
        thread::spawn(move || {
            let res = pick_directory("Select Local Folder to Share with Desktop");
            let _ = proxy.send_event(LauncherEvent::ShareDirPicked(res));
        });
    }

    fn toggle_usb(&mut self, vid: u16, pid: u16) {
        self.info_message = toggle_usb_selection(&mut self.selected_usb, vid, pid);
        self.request_redraw();
    }

    fn enter_viewer(&mut self, vm_name: String, conn: InfiniGpuConnection) {
        let mut cfg = self.base_cfg.clone();
        cfg.host = conn.host;
        cfg.port = conn.port;
        cfg.ticket = conn.ticket;
        cfg.vm_id = conn.vm_id;
        cfg.vm_name = Some(vm_name.clone());
        let api_is_tls = self.api.as_ref().is_some_and(|a| a.is_tls());
        cfg.allow_plaintext = self.base_cfg.allow_plaintext
            || (infinigpu_proto::is_loopback_host(&cfg.host) && !api_is_tls);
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

        // Prefer spawning a fresh `infinigpu-client` process so GPUI (`gpui_viewer`, with the
        // floating pill toolbar) owns the main-thread event loop cleanly without conflicting with
        // winit's single-process EventLoop constraint. Pass credentials via a mode-0600
        // `delete_after_open` `.infinibay` file so the ticket never appears in process args.
        match spawn_gpui_viewer_process(&cfg) {
            Ok((mut child, tmp_path)) => {
                self.error_message = None;
                self.busy_message = Some(format!("Connected to {vm_name}…"));
                if let Some(win) = &self.window {
                    win.set_visible(false);
                }
                let proxy = self.proxy.clone();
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
                        let _ = proxy.send_event(LauncherEvent::ViewerExited { vm_name, error });
                    });
                self.request_redraw();
                return;
            }
            Err(e) => {
                log::warn!("Could not spawn GPUI viewer process ({e}); falling back to embedded winit viewer");
            }
        }

        let proxy = self.proxy.clone();
        let signal_fn: Arc<dyn Fn(ViewerSignal) + Send + Sync> = Arc::new(move |sig| {
            let _ = proxy.send_event(LauncherEvent::Viewer(sig));
        });

        match ViewerController::start(cfg, true, signal_fn) {
            Ok(viewer) => {
                if let Some(win) = &self.window {
                    win.set_title(&viewer.current_title());
                    let cur = win.inner_size();
                    if cur.width < 1280 || cur.height < 720 {
                        let _ = win.request_inner_size(LogicalSize::new(1280u32, 720u32));
                    }
                }
                self.mode = AppMode::Viewer(Box::new(viewer));
                self.request_redraw();
            }
            Err(e) => {
                self.error_message = Some(format!("Failed to start viewer: {e}"));
                self.request_redraw();
            }
        }
    }

    fn return_to_picker(&mut self) {
        let prev = std::mem::replace(&mut self.mode, AppMode::VmPicker);
        if let AppMode::Viewer(viewer) = prev {
            let report = viewer.stop_and_join();
            if let Some(err) = report.error {
                self.error_message = Some(err);
            }
        }
        if let Some(win) = &self.window {
            win.set_fullscreen(None);
            win.set_title("Infinibay Client - Virtual Desktops");
        }
        self.rescan_usb_devices();
        self.refresh_machines();
    }

    fn redraw(&mut self) {
        let Some(window) = self.window.as_ref().cloned() else {
            return;
        };
        let size = window.inner_size();
        let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) else {
            return;
        };
        let Some(mut surface) = self.surface.take() else {
            return;
        };
        let dims = (size.width, size.height);
        if dims != self.last_surface_size {
            if surface.resize(w, h).is_err() {
                self.surface = Some(surface);
                return;
            }
            self.last_surface_size = dims;
        }
        let Ok(mut buffer) = surface.buffer_mut() else {
            self.surface = Some(surface);
            return;
        };

        let bw = size.width as usize;
        let bh = size.height as usize;

        match &self.mode {
            AppMode::Viewer(viewer) => {
                viewer.render(&mut buffer, size.width, size.height);
            }
            AppMode::Login => {
                self.hit_targets.clear();
                self.render_login(&mut buffer, bw, bh);
            }
            AppMode::VmPicker => {
                self.hit_targets.clear();
                self.render_vm_picker(&mut buffer, bw, bh);
            }
        }

        let _ = buffer.present();
        self.surface = Some(surface);
    }

    fn render_login(&mut self, buf: &mut [u32], bw: usize, bh: usize) {
        buf.fill(BG_COLOR);

        let card_w = (bw as i32 - 48).clamp(320, 460);
        let card_h = 430;
        let cx = ((bw as i32) - card_w) / 2;
        let cy = (((bh as i32) - card_h) / 2).max(20);
        let card = Rect::new(cx, cy, card_w, card_h);

        fill_rounded_rect(buf, bw, bh, card, 12, CARD_BG);
        stroke_rect(buf, bw, bh, card, BORDER_COLOR);

        // Brand header
        let pad = 28;
        let x = cx + pad;
        let field_w = card_w - pad * 2;
        let mut y = cy + 28;

        // Small violet accent bar
        fill_rounded_rect(buf, bw, bh, Rect::new(x, y, 36, 4), 2, ACCENT);
        y += 14;
        draw_text(buf, bw, bh, x, y, "INFINIBAY CLIENT", TEXT_PRIMARY, 2);
        y += 22;
        draw_text(
            buf,
            bw,
            bh,
            x,
            y,
            "Sign in to your Infinibay workspace",
            TEXT_SECONDARY,
            1,
        );
        y += 26;

        // Error or busy banner
        if let Some(err) = &self.error_message {
            let banner = Rect::new(x, y, field_w, 30);
            fill_rounded_rect(buf, bw, bh, banner, 6, ERROR_BG);
            stroke_rect(buf, bw, bh, banner, ERROR_BORDER);
            draw_text_clipped(buf, bw, bh, x + 10, y + 11, err, ERROR_TEXT, 1, field_w - 20);
            y += 40;
        } else if let Some(busy) = &self.busy_message {
            let banner = Rect::new(x, y, field_w, 30);
            fill_rounded_rect(buf, bw, bh, banner, 6, INFO_BG);
            stroke_rect(buf, bw, bh, banner, INFO_BORDER);
            draw_text_clipped(buf, bw, bh, x + 10, y + 11, busy, INFO_TEXT, 1, field_w - 20);
            y += 40;
        } else {
            y += 8;
        }

        // Fields
        let fields: [(&str, LoginField, String, bool); 3] = [
            ("SERVER URL", LoginField::ServerUrl, self.server_url.clone(), false),
            ("EMAIL", LoginField::Email, self.email.clone(), false),
            (
                "PASSWORD",
                LoginField::Password,
                "*".repeat(self.password.chars().count()),
                true,
            ),
        ];

        for (label, field, display_val, _masked) in fields {
            draw_text(buf, bw, bh, x, y, label, TEXT_SECONDARY, 1);
            y += 13;

            let rect = Rect::new(x, y, field_w, 36);
            let focused = self.focused_field == field;
            fill_rounded_rect(buf, bw, bh, rect, 6, INPUT_BG);
            stroke_rect(
                buf,
                bw,
                bh,
                rect,
                if focused { ACCENT } else { BORDER_COLOR },
            );

            let max_text_w = field_w - 22;
            let text_to_draw = if display_val.is_empty() && !focused {
                let placeholder = match field {
                    LoginField::ServerUrl => "http://127.0.0.1:4000",
                    LoginField::Email => "user@company.com",
                    LoginField::Password => "Enter password",
                };
                draw_text_clipped(buf, bw, bh, x + 10, y + 11, placeholder, TEXT_MUTED, 1, max_text_w);
                String::new()
            } else {
                // Show trailing characters if longer than input box
                let max_chars = ((max_text_w) / 12).max(1) as usize;
                let count = display_val.chars().count();
                let visible: String = if count > max_chars {
                    display_val.chars().skip(count - max_chars).collect()
                } else {
                    display_val
                };
                draw_text(buf, bw, bh, x + 10, y + 11, &visible, TEXT_PRIMARY, 2);
                visible
            };

            if focused {
                let (tw, _) = measure_text(&text_to_draw, 2);
                let caret_x = (x + 12 + tw).min(x + field_w - 8);
                fill_rect(buf, bw, bh, Rect::new(caret_x, y + 8, 2, 20), ACCENT_HOVER);
            }

            self.hit_targets.push(HitTarget {
                rect,
                action: HitAction::FocusField(field),
            });
            y += 50;
        }

        // Sign In button
        y += 6;
        let btn = Rect::new(x, y, field_w, 40);
        let hovered = btn.contains(self.cursor_pos.0, self.cursor_pos.1);
        let btn_color = if self.busy_message.is_some() {
            BTN_SECONDARY
        } else if hovered {
            ACCENT_HOVER
        } else {
            ACCENT
        };
        fill_rounded_rect(buf, bw, bh, btn, 8, btn_color);
        let btn_label = if self.busy_message.is_some() {
            "SIGNING IN..."
        } else {
            "SIGN IN"
        };
        let (tw, th) = measure_text(btn_label, 2);
        draw_text(
            buf,
            bw,
            bh,
            btn.x + (btn.w - tw) / 2,
            btn.y + (btn.h - th) / 2,
            btn_label,
            TEXT_PRIMARY,
            2,
        );
        self.hit_targets.push(HitTarget {
            rect: btn,
            action: HitAction::SubmitLogin,
        });

        // Subtle footer hint
        let hint = "Tab: switch field  |  Enter: sign in  |  Ctrl+V: paste";
        let (hw, _) = measure_text(hint, 1);
        draw_text(
            buf,
            bw,
            bh,
            cx + (card_w - hw) / 2,
            cy + card_h - 20,
            hint,
            TEXT_MUTED,
            1,
        );
    }

    fn render_vm_picker(&mut self, buf: &mut [u32], bw: usize, bh: usize) {
        buf.fill(BG_COLOR);

        // Top header bar
        let header_h = 64;
        fill_rect(buf, bw, bh, Rect::new(0, 0, bw as i32, header_h), CARD_BG);
        fill_rect(buf, bw, bh, Rect::new(0, header_h - 1, bw as i32, 1), BORDER_COLOR);

        draw_text(buf, bw, bh, 24, 16, "INFINIBAY CLIENT", TEXT_PRIMARY, 2);
        let subtitle = self
            .user
            .as_ref()
            .map(|u| format!("{} ({})", u.display_name(), u.email))
            .unwrap_or_else(|| "Signed in".to_string());
        draw_text_clipped(
            buf,
            bw,
            bh,
            24,
            38,
            &subtitle,
            TEXT_SECONDARY,
            1,
            (bw as i32 - 260).max(100),
        );

        // Header buttons: Refresh & Sign Out
        let signout_rect = Rect::new(bw as i32 - 110, 16, 88, 32);
        let refresh_rect = Rect::new(bw as i32 - 206, 16, 86, 32);

        let r_hov = refresh_rect.contains(self.cursor_pos.0, self.cursor_pos.1);
        fill_rounded_rect(
            buf,
            bw,
            bh,
            refresh_rect,
            6,
            if r_hov {
                BTN_SECONDARY_HOVER
            } else {
                BTN_SECONDARY
            },
        );
        stroke_rect(buf, bw, bh, refresh_rect, BORDER_COLOR);
        let (rw, rh) = measure_text("Refresh", 1);
        draw_text(
            buf,
            bw,
            bh,
            refresh_rect.x + (refresh_rect.w - rw) / 2,
            refresh_rect.y + (refresh_rect.h - rh) / 2,
            "Refresh",
            TEXT_PRIMARY,
            1,
        );
        self.hit_targets.push(HitTarget {
            rect: refresh_rect,
            action: HitAction::RefreshVms,
        });

        let s_hov = signout_rect.contains(self.cursor_pos.0, self.cursor_pos.1);
        fill_rounded_rect(
            buf,
            bw,
            bh,
            signout_rect,
            6,
            if s_hov {
                BTN_SECONDARY_HOVER
            } else {
                BTN_SECONDARY
            },
        );
        stroke_rect(buf, bw, bh, signout_rect, BORDER_COLOR);
        let (sw, sh) = measure_text("Sign Out", 1);
        draw_text(
            buf,
            bw,
            bh,
            signout_rect.x + (signout_rect.w - sw) / 2,
            signout_rect.y + (signout_rect.h - sh) / 2,
            "Sign Out",
            TEXT_SECONDARY,
            1,
        );
        self.hit_targets.push(HitTarget {
            rect: signout_rect,
            action: HitAction::SignOut,
        });

        let mut content_y = header_h + 18;
        let pad_x = 24;
        let list_w = (bw as i32 - pad_x * 2).max(280);

        // Status / error banners
        if let Some(err) = &self.error_message {
            let banner = Rect::new(pad_x, content_y, list_w, 32);
            fill_rounded_rect(buf, bw, bh, banner, 6, ERROR_BG);
            stroke_rect(buf, bw, bh, banner, ERROR_BORDER);
            draw_text_clipped(
                buf,
                bw,
                bh,
                pad_x + 12,
                content_y + 12,
                err,
                ERROR_TEXT,
                1,
                list_w - 24,
            );
            content_y += 42;
        } else if let Some(msg) = self.busy_message.as_ref().or(self.info_message.as_ref()) {
            let banner = Rect::new(pad_x, content_y, list_w, 32);
            fill_rounded_rect(buf, bw, bh, banner, 6, INFO_BG);
            stroke_rect(buf, bw, bh, banner, INFO_BORDER);
            draw_text_clipped(
                buf,
                bw,
                bh,
                pad_x + 12,
                content_y + 12,
                msg,
                INFO_TEXT,
                1,
                list_w - 24,
            );
            content_y += 42;
        }

        // Device & Sharing Options panel
        let visible_usb_count = self.usb_devices.len().min(4);
        let usb_rows = if visible_usb_count == 0 {
            1
        } else {
            visible_usb_count.div_ceil(2) as i32
        };
        let panel_h = 84 + usb_rows * 30;
        let panel_rect = Rect::new(pad_x, content_y, list_w, panel_h);
        fill_rounded_rect(buf, bw, bh, panel_rect, 10, CARD_BG);
        stroke_rect(buf, bw, bh, panel_rect, BORDER_COLOR);

        let inner_x = pad_x + 16;
        let inner_w = (list_w - 32).max(200);
        let mut py = content_y + 12;

        // Panel heading + Rescan USB button
        draw_text(
            buf,
            bw,
            bh,
            inner_x,
            py + 4,
            "DEVICE & SHARING OPTIONS",
            TEXT_SECONDARY,
            1,
        );
        let rescan_rect = Rect::new(inner_x + inner_w - 92, py, 92, 22);
        let rescan_hov = rescan_rect.contains(self.cursor_pos.0, self.cursor_pos.1);
        fill_rounded_rect(
            buf,
            bw,
            bh,
            rescan_rect,
            5,
            if rescan_hov {
                BTN_SECONDARY_HOVER
            } else {
                BTN_SECONDARY
            },
        );
        stroke_rect(buf, bw, bh, rescan_rect, BORDER_COLOR);
        let (rtw, rth) = measure_text("Rescan USB", 1);
        draw_text(
            buf,
            bw,
            bh,
            rescan_rect.x + (rescan_rect.w - rtw) / 2,
            rescan_rect.y + (rescan_rect.h - rth) / 2,
            "Rescan USB",
            TEXT_PRIMARY,
            1,
        );
        self.hit_targets.push(HitTarget {
            rect: rescan_rect,
            action: HitAction::RescanUsb,
        });
        py += 28;

        // Row 1: Microphone toggle (left) + Shared Folder picker (right)
        let mic_row_w = 186;
        let mic_rect = Rect::new(inner_x, py, mic_row_w, 26);
        let mic_hov = mic_rect.contains(self.cursor_pos.0, self.cursor_pos.1);
        fill_rounded_rect(
            buf,
            bw,
            bh,
            mic_rect,
            6,
            if self.mic_enabled {
                INFO_BG
            } else if mic_hov {
                BTN_SECONDARY_HOVER
            } else {
                INPUT_BG
            },
        );
        stroke_rect(
            buf,
            bw,
            bh,
            mic_rect,
            if self.mic_enabled { ACCENT } else { BORDER_COLOR },
        );
        let cb_rect = Rect::new(mic_rect.x + 8, mic_rect.y + 6, 14, 14);
        fill_rounded_rect(
            buf,
            bw,
            bh,
            cb_rect,
            3,
            if self.mic_enabled { ACCENT } else { CARD_BG },
        );
        stroke_rect(
            buf,
            bw,
            bh,
            cb_rect,
            if self.mic_enabled {
                ACCENT_HOVER
            } else {
                BORDER_COLOR
            },
        );
        if self.mic_enabled {
            draw_text(buf, bw, bh, cb_rect.x + 4, cb_rect.y + 3, "x", TEXT_PRIMARY, 1);
        }
        draw_text(
            buf,
            bw,
            bh,
            cb_rect.x + 22,
            mic_rect.y + 9,
            "Forward Microphone",
            TEXT_PRIMARY,
            1,
        );
        self.hit_targets.push(HitTarget {
            rect: mic_rect,
            action: HitAction::ToggleMic,
        });

        // Shared Folder button + selected folder name
        let folder_x = inner_x + mic_row_w + 14;
        let share_btn_w = 148;
        let share_btn = Rect::new(folder_x, py, share_btn_w, 26);
        let share_hov = share_btn.contains(self.cursor_pos.0, self.cursor_pos.1);
        fill_rounded_rect(
            buf,
            bw,
            bh,
            share_btn,
            6,
            if share_hov {
                BTN_SECONDARY_HOVER
            } else {
                BTN_SECONDARY
            },
        );
        stroke_rect(buf, bw, bh, share_btn, BORDER_COLOR);
        let share_label = if self.picking_share_dir {
            "Selecting..."
        } else {
            "Share Local Folder..."
        };
        let (sfw, sfh) = measure_text(share_label, 1);
        draw_text(
            buf,
            bw,
            bh,
            share_btn.x + (share_btn.w - sfw) / 2,
            share_btn.y + (share_btn.h - sfh) / 2,
            share_label,
            TEXT_PRIMARY,
            1,
        );
        self.hit_targets.push(HitTarget {
            rect: share_btn,
            action: HitAction::PickShareDir,
        });

        let folder_info_x = share_btn.x + share_btn.w + 10;
        let clear_w = if self.share_dir.is_some() { 52 } else { 0 };
        let folder_label_max_w = (inner_x + inner_w - folder_info_x - clear_w - 6).max(40);
        if let Some(dir) = &self.share_dir {
            let display_name = dir
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .map(|s| format!("Folder: {s}"))
                .unwrap_or_else(|| format!("Folder: {}", dir.display()));
            draw_text_clipped(
                buf,
                bw,
                bh,
                folder_info_x,
                py + 9,
                &display_name,
                INFO_TEXT,
                1,
                folder_label_max_w,
            );
            let clear_rect = Rect::new(inner_x + inner_w - 48, py + 2, 48, 22);
            let clear_hov = clear_rect.contains(self.cursor_pos.0, self.cursor_pos.1);
            fill_rounded_rect(
                buf,
                bw,
                bh,
                clear_rect,
                5,
                if clear_hov {
                    BTN_SECONDARY_HOVER
                } else {
                    BTN_SECONDARY
                },
            );
            stroke_rect(buf, bw, bh, clear_rect, BORDER_COLOR);
            let (cw, ch) = measure_text("Clear", 1);
            draw_text(
                buf,
                bw,
                bh,
                clear_rect.x + (clear_rect.w - cw) / 2,
                clear_rect.y + (clear_rect.h - ch) / 2,
                "Clear",
                TEXT_SECONDARY,
                1,
            );
            self.hit_targets.push(HitTarget {
                rect: clear_rect,
                action: HitAction::ClearShareDir,
            });
        } else {
            draw_text_clipped(
                buf,
                bw,
                bh,
                folder_info_x,
                py + 9,
                "No shared folder selected",
                TEXT_MUTED,
                1,
                folder_label_max_w,
            );
        }
        py += 34;

        // Row 2: USB Devices list (clickable toggle checkboxes, up to MAX_USB_SLOTS)
        let usb_heading = format!(
            "USB DEVICES ({}/{} selected)",
            self.selected_usb.len(),
            MAX_USB_SLOTS
        );
        draw_text(buf, bw, bh, inner_x, py, &usb_heading, TEXT_MUTED, 1);
        py += 14;

        if self.usb_devices.is_empty() {
            draw_text_clipped(
                buf,
                bw,
                bh,
                inner_x,
                py + 5,
                "No non-hub USB devices detected (connect a device and click Rescan USB)",
                TEXT_MUTED,
                1,
                inner_w,
            );
        } else {
            let col_gap = 10;
            let col_w = ((inner_w - col_gap) / 2).max(120);
            let usb_snapshot: Vec<UsbDeviceInfo> = self.usb_devices.iter().take(4).cloned().collect();
            for (idx, dev) in usb_snapshot.iter().enumerate() {
                let col = (idx % 2) as i32;
                let row = (idx / 2) as i32;
                let ux = inner_x + col * (col_w + col_gap);
                let uy = py + row * 30;
                let cell = Rect::new(ux, uy, col_w, 24);
                let selected = self
                    .selected_usb
                    .iter()
                    .any(|&(v, p)| v == dev.vendor_id && p == dev.product_id);
                let hov = cell.contains(self.cursor_pos.0, self.cursor_pos.1);

                fill_rounded_rect(
                    buf,
                    bw,
                    bh,
                    cell,
                    5,
                    if selected {
                        INFO_BG
                    } else if hov {
                        BTN_SECONDARY_HOVER
                    } else {
                        INPUT_BG
                    },
                );
                stroke_rect(
                    buf,
                    bw,
                    bh,
                    cell,
                    if selected { ACCENT } else { BORDER_COLOR },
                );

                let ucb = Rect::new(cell.x + 6, cell.y + 5, 14, 14);
                fill_rounded_rect(
                    buf,
                    bw,
                    bh,
                    ucb,
                    3,
                    if selected { ACCENT } else { CARD_BG },
                );
                stroke_rect(
                    buf,
                    bw,
                    bh,
                    ucb,
                    if selected { ACCENT_HOVER } else { BORDER_COLOR },
                );
                if selected {
                    draw_text(buf, bw, bh, ucb.x + 4, ucb.y + 3, "x", TEXT_PRIMARY, 1);
                }

                let label = format!(
                    "{} ({} - {})",
                    dev.display_name(),
                    dev.vid_pid_string(),
                    dev.class_name()
                );
                draw_text_clipped(
                    buf,
                    bw,
                    bh,
                    ucb.x + 20,
                    cell.y + 8,
                    &label,
                    if selected { TEXT_PRIMARY } else { TEXT_SECONDARY },
                    1,
                    (cell.w - 30).max(40),
                );
                self.hit_targets.push(HitTarget {
                    rect: cell,
                    action: HitAction::ToggleUsb {
                        vid: dev.vendor_id,
                        pid: dev.product_id,
                    },
                });
            }
        }

        content_y += panel_h + 16;

        // Section heading
        let heading = format!("YOUR VIRTUAL DESKTOPS ({})", self.machines.len());
        draw_text(buf, bw, bh, pad_x, content_y, &heading, TEXT_SECONDARY, 1);
        content_y += 20;

        if self.machines.is_empty() {
            let empty = Rect::new(pad_x, content_y, list_w, 96);
            fill_rounded_rect(buf, bw, bh, empty, 10, CARD_BG);
            stroke_rect(buf, bw, bh, empty, BORDER_COLOR);
            let msg = if self.busy_message.is_some() {
                "Loading virtual desktops..."
            } else {
                "No virtual desktops found for this account."
            };
            let (mw, mh) = measure_text(msg, 2);
            draw_text(
                buf,
                bw,
                bh,
                empty.x + (empty.w - mw) / 2,
                empty.y + (empty.h - mh) / 2,
                msg,
                TEXT_SECONDARY,
                2,
            );
            return;
        }

        let card_h = 78;
        let gap = 12;
        let total_h = (self.machines.len() as i32) * (card_h + gap);
        let avail_h = (bh as i32 - content_y - 16).max(100);
        let max_scroll = (total_h - avail_h).max(0);
        self.scroll_y = self.scroll_y.clamp(0, max_scroll);

        let machines_snapshot = self.machines.clone();
        for (i, vm) in machines_snapshot.iter().enumerate() {
            let y = content_y + (i as i32) * (card_h + gap) - self.scroll_y;
            if y + card_h < content_y || y > bh as i32 {
                continue;
            }
            let card = Rect::new(pad_x, y, list_w, card_h);
            let hovered = card.contains(self.cursor_pos.0, self.cursor_pos.1);
            fill_rounded_rect(
                buf,
                bw,
                bh,
                card,
                10,
                if hovered { CARD_HOVER_BG } else { CARD_BG },
            );
            stroke_rect(buf, bw, bh, card, BORDER_COLOR);

            // VM Name
            let info_max_w = (list_w - 170).max(120);
            draw_text_clipped(buf, bw, bh, pad_x + 18, y + 16, &vm.name, TEXT_PRIMARY, 2, info_max_w);

            // Status badge
            let badge_color = if vm.is_running() {
                BADGE_RUNNING
            } else if vm.is_stopped() {
                BADGE_STOPPED
            } else {
                BADGE_BUSY
            };
            let status_label = vm.status.to_ascii_uppercase();
            let (stw, _) = measure_text(&status_label, 1);
            let badge_w = stw + 14;
            let badge_rect = Rect::new(pad_x + 18, y + 46, badge_w, 18);
            fill_rounded_rect(buf, bw, bh, badge_rect, 4, badge_color);
            draw_text(
                buf,
                bw,
                bh,
                badge_rect.x + 7,
                badge_rect.y + 5,
                &status_label,
                TEXT_PRIMARY,
                1,
            );

            // Specs summary next to badge
            let specs = vm.specs_summary();
            draw_text_clipped(
                buf,
                bw,
                bh,
                badge_rect.x + badge_rect.w + 12,
                y + 51,
                &specs,
                TEXT_SECONDARY,
                1,
                (info_max_w - badge_rect.w - 20).max(60),
            );

            // Right-side action button
            let btn_w = 116;
            let btn_h = 36;
            let btn = Rect::new(pad_x + list_w - btn_w - 18, y + (card_h - btn_h) / 2, btn_w, btn_h);
            let btn_hov = btn.contains(self.cursor_pos.0, self.cursor_pos.1);

            if vm.is_running() {
                fill_rounded_rect(
                    buf,
                    bw,
                    bh,
                    btn,
                    7,
                    if btn_hov { ACCENT_HOVER } else { ACCENT },
                );
                let (tw, th) = measure_text("Connect", 2);
                draw_text(
                    buf,
                    bw,
                    bh,
                    btn.x + (btn.w - tw) / 2,
                    btn.y + (btn.h - th) / 2,
                    "Connect",
                    TEXT_PRIMARY,
                    2,
                );
                self.hit_targets.push(HitTarget {
                    rect: btn,
                    action: HitAction::ConnectVm {
                        id: vm.id.clone(),
                        name: vm.name.clone(),
                    },
                });
            } else if vm.is_stopped() {
                fill_rounded_rect(
                    buf,
                    bw,
                    bh,
                    btn,
                    7,
                    if btn_hov { GREEN_HOVER } else { GREEN_BG },
                );
                let (tw, th) = measure_text("Start", 2);
                draw_text(
                    buf,
                    bw,
                    bh,
                    btn.x + (btn.w - tw) / 2,
                    btn.y + (btn.h - th) / 2,
                    "Start",
                    TEXT_PRIMARY,
                    2,
                );
                self.hit_targets.push(HitTarget {
                    rect: btn,
                    action: HitAction::StartVm {
                        id: vm.id.clone(),
                        name: vm.name.clone(),
                    },
                });
            } else {
                fill_rounded_rect(buf, bw, bh, btn, 7, BTN_SECONDARY);
                let (tw, th) = measure_text("Busy", 1);
                draw_text(
                    buf,
                    bw,
                    bh,
                    btn.x + (btn.w - tw) / 2,
                    btn.y + (btn.h - th) / 2,
                    "Busy",
                    TEXT_MUTED,
                    1,
                );
            }
        }
    }
}

impl ApplicationHandler<LauncherEvent> for LauncherApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Infinibay Client - Sign In")
            .with_inner_size(LogicalSize::new(880u32, 600u32));
        match event_loop.create_window(attrs) {
            Ok(win) => {
                let win = Arc::new(win);
                match Context::new(Arc::clone(&win))
                    .and_then(|ctx| Surface::new(&ctx, Arc::clone(&win)))
                {
                    Ok(surface) => {
                        self.window = Some(win);
                        self.surface = Some(surface);
                        self.request_redraw();
                    }
                    Err(e) => {
                        log::error!("failed to initialize launcher surface: {e}");
                        event_loop.exit();
                    }
                }
            }
            Err(e) => {
                log::error!("failed to create launcher window: {e}");
                event_loop.exit();
            }
        }
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: LauncherEvent) {
        match event {
            LauncherEvent::LoginResult(res) => {
                self.busy_message = None;
                match res {
                    Ok((api, user, machines)) => {
                        self.api = Some(api);
                        self.user = Some(user);
                        self.machines = machines;
                        self.password.clear();
                        self.error_message = None;
                        self.info_message = None;
                        self.mode = AppMode::VmPicker;
                        if let Some(win) = &self.window {
                            win.set_title("Infinibay Client - Virtual Desktops");
                        }
                        self.rescan_usb_devices();
                    }
                    Err(e) => {
                        self.error_message = Some(e);
                    }
                }
                self.request_redraw();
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
                self.request_redraw();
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
                        self.request_redraw();
                    }
                }
            }
            LauncherEvent::ConnectResult { vm_name, result } => {
                self.busy_message = None;
                match result {
                    Ok(conn) => {
                        self.enter_viewer(vm_name, conn);
                    }
                    Err(e) => {
                        self.error_message = Some(format!("Cannot connect to {vm_name}: {e}"));
                        self.request_redraw();
                    }
                }
            }
            LauncherEvent::ViewerExited { vm_name, error } => {
                self.busy_message = None;
                if let Some(err) = error {
                    self.error_message = Some(err);
                } else {
                    self.info_message = Some(format!("Disconnected from {vm_name}"));
                }
                if let Some(win) = &self.window {
                    win.set_visible(true);
                    win.focus_window();
                    win.set_title("Infinibay Client - Virtual Desktops");
                }
                self.rescan_usb_devices();
                self.refresh_machines();
            }
            LauncherEvent::UsbDevicesLoaded(devices) => {
                self.usb_devices = devices;
                self.request_redraw();
            }
            LauncherEvent::ShareDirPicked(res) => {
                self.picking_share_dir = false;
                match res {
                    Ok(Some(path)) => {
                        self.share_dir = Some(path);
                        self.error_message = None;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        self.error_message = Some(e);
                    }
                }
                self.request_redraw();
            }
            LauncherEvent::Viewer(sig) => {
                let win_opt = self.window.clone();
                if let AppMode::Viewer(viewer) = &mut self.mode {
                    match viewer.handle_signal(sig, event_loop, win_opt.as_deref()) {
                        ViewerAction::RequestRedraw => self.request_redraw(),
                        ViewerAction::ExitToLauncher | ViewerAction::ExitClosed => {
                            self.return_to_picker();
                        }
                        ViewerAction::Continue => {}
                    }
                }
            }
        }
        let _ = event_loop;
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let AppMode::Viewer(viewer) = &mut self.mode {
            if let Some(deadline) = viewer.about_to_wait() {
                event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
                return;
            }
        }
        event_loop.set_control_flow(ControlFlow::Wait);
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

        // Delegate all events to ViewerController when in Viewer mode.
        if let AppMode::Viewer(viewer) = &mut self.mode {
            let Some(win) = self.window.clone() else {
                return;
            };
            match viewer.handle_window_event(&event, &win) {
                ViewerAction::RequestRedraw => win.request_redraw(),
                ViewerAction::ExitToLauncher => self.return_to_picker(),
                ViewerAction::ExitClosed => {
                    let prev = std::mem::replace(&mut self.mode, AppMode::VmPicker);
                    if let AppMode::Viewer(v) = prev {
                        let _ = v.stop_and_join();
                    }
                    event_loop.exit();
                }
                ViewerAction::Continue => {}
            }
            return;
        }

        // Launcher (Login / VM Picker) event handling
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(_) => {
                self.request_redraw();
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x, position.y);
                self.request_redraw();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if matches!(self.mode, AppMode::VmPicker) {
                    let dy = match delta {
                        MouseScrollDelta::LineDelta(_, y) => (y * 36.0) as i32,
                        MouseScrollDelta::PixelDelta(pos) => pos.y as i32,
                    };
                    self.scroll_y = (self.scroll_y - dy).max(0);
                    self.request_redraw();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if state == ElementState::Pressed && button == MouseButton::Left {
                    let (px, py) = self.cursor_pos;
                    let clicked = self
                        .hit_targets
                        .iter()
                        .find(|t| t.rect.contains(px, py))
                        .map(|t| t.action.clone());
                    if let Some(action) = clicked {
                        match action {
                            HitAction::FocusField(f) => {
                                self.focused_field = f;
                                self.request_redraw();
                            }
                            HitAction::SubmitLogin => self.submit_login(),
                            HitAction::RefreshVms => self.refresh_machines(),
                            HitAction::SignOut => self.sign_out(),
                            HitAction::StartVm { id, name } => self.start_vm(id, name),
                            HitAction::ConnectVm { id, name } => self.connect_vm(id, name),
                            HitAction::ToggleMic => {
                                self.mic_enabled = !self.mic_enabled;
                                self.request_redraw();
                            }
                            HitAction::ToggleUsb { vid, pid } => self.toggle_usb(vid, pid),
                            HitAction::RescanUsb => self.rescan_usb_devices(),
                            HitAction::PickShareDir => self.pick_share_dir(),
                            HitAction::ClearShareDir => {
                                self.share_dir = None;
                                self.request_redraw();
                            }
                        }
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state != ElementState::Pressed {
                    return;
                }
                if matches!(self.mode, AppMode::Login) {
                    let ctrl = self.modifiers.control_key();
                    match &event.logical_key {
                        Key::Named(NamedKey::Tab) => {
                            self.focused_field = if self.modifiers.shift_key() {
                                match self.focused_field {
                                    LoginField::ServerUrl => LoginField::Password,
                                    LoginField::Email => LoginField::ServerUrl,
                                    LoginField::Password => LoginField::Email,
                                }
                            } else {
                                match self.focused_field {
                                    LoginField::ServerUrl => LoginField::Email,
                                    LoginField::Email => LoginField::Password,
                                    LoginField::Password => LoginField::ServerUrl,
                                }
                            };
                            self.request_redraw();
                            return;
                        }
                        Key::Named(NamedKey::Enter) => {
                            self.submit_login();
                            return;
                        }
                        Key::Named(NamedKey::Backspace) => {
                            if ctrl {
                                self.active_field_mut().clear();
                            } else {
                                self.active_field_mut().pop();
                            }
                            self.request_redraw();
                            return;
                        }
                        Key::Character(s) if ctrl && s.eq_ignore_ascii_case("v") => {
                            if let Some(clip) = read_clipboard_text() {
                                let clean: String = clip
                                    .chars()
                                    .filter(|c| !c.is_control())
                                    .collect();
                                self.active_field_mut().push_str(&clean);
                                self.request_redraw();
                            }
                            return;
                        }
                        Key::Character(s)
                            if ctrl && (s.eq_ignore_ascii_case("u") || s.eq_ignore_ascii_case("a")) =>
                        {
                            self.active_field_mut().clear();
                            self.request_redraw();
                            return;
                        }
                        _ => {}
                    }

                    if !ctrl && !self.modifiers.alt_key() {
                        if let Some(text) = &event.text {
                            let clean: String = text
                                .chars()
                                .filter(|c| !c.is_control())
                                .collect();
                            if !clean.is_empty() {
                                self.active_field_mut().push_str(&clean);
                                self.request_redraw();
                            }
                        }
                    }
                } else if matches!(self.mode, AppMode::VmPicker) {
                    if let Key::Named(NamedKey::F5) = event.logical_key {
                        self.refresh_machines();
                    }
                }
            }
            _ => {}
        }
    }
}

/// Zero-dependency clipboard read helper for Ctrl+V in login fields.
fn read_clipboard_text() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        use std::process::Command;
        for (cmd, args) in [
            ("wl-paste", &["--no-newline"][..]),
            ("xclip", &["-o", "-selection", "clipboard"][..]),
            ("xsel", &["-ob"][..]),
        ] {
            if let Ok(out) = Command::new(cmd).args(args).output() {
                if out.status.success() {
                    if let Ok(s) = String::from_utf8(out.stdout) {
                        return Some(s);
                    }
                }
            }
        }
        None
    }

    #[cfg(target_os = "windows")]
    {
        use std::ffi::c_void;
        const CF_UNICODETEXT: u32 = 13;

        #[link(name = "user32")]
        extern "system" {
            fn OpenClipboard(hwnd: *mut c_void) -> i32;
            fn GetClipboardData(format: u32) -> *mut c_void;
            fn CloseClipboard() -> i32;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalLock(hmem: *mut c_void) -> *const u16;
            fn GlobalUnlock(hmem: *mut c_void) -> i32;
        }

        unsafe {
            if OpenClipboard(std::ptr::null_mut()) == 0 {
                return None;
            }
            let handle = GetClipboardData(CF_UNICODETEXT);
            let result = if !handle.is_null() {
                let ptr = GlobalLock(handle);
                if !ptr.is_null() {
                    let mut len = 0usize;
                    while *ptr.add(len) != 0 && len < 4096 {
                        len += 1;
                    }
                    let slice = std::slice::from_raw_parts(ptr, len);
                    let s = String::from_utf16_lossy(slice);
                    GlobalUnlock(handle);
                    Some(s)
                } else {
                    None
                }
            } else {
                None
            };
            CloseClipboard();
            result
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

pub(crate) fn spawn_gpui_viewer_process(
    cfg: &ClientConfig,
) -> Result<(std::process::Child, PathBuf), String> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static SEQ: AtomicU64 = AtomicU64::new(1);

    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = runtime_dir.join(format!(
        "infinigpu-launch-{}-{}-{}.infinibay",
        std::process::id(),
        nanos,
        seq
    ));

    let conn_file = build_viewer_connection_file(cfg);
    let payload =
        serde_json::to_vec(&conn_file).map_err(|e| format!("serialize connection file: {e}"))?;

    let mut open_opts = std::fs::OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.mode(0o600);
    }
    let mut file = open_opts
        .open(&tmp_path)
        .map_err(|e| format!("create temp connection file: {e}"))?;
    if let Err(e) = file.write_all(&payload) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("write temp connection file: {e}"));
    }
    drop(file);

    let mut cmd = std::process::Command::new(&exe);
    cmd.arg("--file").arg(&tmp_path);
    if cfg.mic_enabled {
        cmd.arg("--mic");
    }
    for (vid, pid) in &cfg.usb_devices {
        cmd.arg("--usb").arg(format!("{vid:04x}:{pid:04x}"));
    }
    if let Some(ref dir) = cfg.share_dir {
        cmd.arg("--share-dir").arg(dir);
    }
    if !cfg.auto_reconnect {
        cmd.arg("--no-reconnect");
    }
    if let Some(w) = cfg.width {
        cmd.arg("--width").arg(w.to_string());
    }
    if let Some(h) = cfg.height {
        cmd.arg("--height").arg(h.to_string());
    }
    if let Some(fps) = cfg.fps {
        cmd.arg("--fps").arg(fps.to_string());
    }
    if let Some(gpu) = cfg.preferred_gpu {
        cmd.arg("--gpu").arg(gpu.to_string());
    }

    match cmd.spawn() {
        Ok(child) => Ok((child, tmp_path)),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            Err(format!("spawn viewer process: {e}"))
        }
    }
}

pub fn run_launcher(base_cfg: ClientConfig) -> Result<(), String> {
    let event_loop = EventLoop::<LauncherEvent>::with_user_event()
        .build()
        .map_err(|e| format!("failed to create launcher event loop: {e}"))?;
    let proxy = event_loop.create_proxy();
    let mut app = LauncherApp::new(proxy, base_cfg);

    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("launcher event loop error: {e}"))?;

    if let AppMode::Viewer(viewer) = app.mode {
        let _ = viewer.stop_and_join();
    }
    Ok(())
}

fn toggle_usb_selection(selected: &mut Vec<(u16, u16)>, vid: u16, pid: u16) -> Option<String> {
    if let Some(pos) = selected.iter().position(|&(v, p)| v == vid && p == pid) {
        selected.remove(pos);
        None
    } else if selected.len() < MAX_USB_SLOTS {
        selected.push((vid, pid));
        None
    } else {
        Some(format!(
            "Maximum {MAX_USB_SLOTS} USB devices can be redirected at once."
        ))
    }
}

fn build_viewer_connection_file(cfg: &ClientConfig) -> infinigpu_proto::ConnectionFile {
    use infinigpu_proto::ConnectionFile;
    ConnectionFile {
        version: ConnectionFile::CURRENT_VERSION,
        file_type: ConnectionFile::TYPE_CONNECT.to_string(),
        host: cfg.host.clone(),
        port: cfg.port,
        vm_id: cfg.vm_id.clone(),
        vm_name: cfg.vm_name.clone(),
        tls: !cfg.allow_plaintext,
        ticket: cfg.ticket.clone(),
        expires_at: None,
        delete_after_open: true,
        server_url: cfg.initial_server_url.clone(),
        auth_token: cfg.api_auth_token.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggle_usb_selection_enforces_max_slots_and_deselects() {
        let mut selected = Vec::new();
        for i in 0..MAX_USB_SLOTS {
            assert_eq!(toggle_usb_selection(&mut selected, 0x1000, i as u16), None);
        }
        assert_eq!(selected.len(), MAX_USB_SLOTS);

        // Adding beyond MAX_USB_SLOTS returns an info warning and does not grow list
        let warn = toggle_usb_selection(&mut selected, 0x2000, 0x0001);
        assert!(warn.is_some());
        assert_eq!(selected.len(), MAX_USB_SLOTS);

        // Deselecting an existing device succeeds and frees a slot
        assert_eq!(toggle_usb_selection(&mut selected, 0x1000, 0), None);
        assert_eq!(selected.len(), MAX_USB_SLOTS - 1);
        assert_eq!(toggle_usb_selection(&mut selected, 0x2000, 0x0001), None);
        assert_eq!(selected.len(), MAX_USB_SLOTS);
    }

    #[test]
    fn build_viewer_connection_file_sets_tls_and_validates() {
        let mut cfg = ClientConfig {
            host: "gpu.example.com".into(),
            port: 9443,
            ticket: "abc.def".into(),
            vm_id: "vm-prod-01".into(),
            vm_name: Some("Studio VM".into()),
            allow_plaintext: false,
            initial_server_url: Some("https://app.example.com".into()),
            api_auth_token: Some("jwt-token".into()),
            reconnect_token: None,
            preferred_gpu: None,
            preferred_codec: None,
            width: None,
            height: None,
            fps: None,
            vram_min_mb: None,
            vram_max_mb: None,
            headless: false,
            target_frames: None,
            verify_compute: false,
            json_output: false,
            auto_reconnect: true,
            ping_interval_ms: 1000,
            timeout_secs: 10,
            launch_picker: false,
            usb_devices: Vec::new(),
            upload_paths: Vec::new(),
            share_dir: None,
            mic_enabled: false,
        };

        let cf = build_viewer_connection_file(&cfg);
        assert!(cf.validate().is_ok());
        assert!(cf.tls);
        assert!(cf.delete_after_open);
        assert_eq!(cf.host, "gpu.example.com");
        assert_eq!(cf.vm_id, "vm-prod-01");
        assert_eq!(cf.auth_token.as_deref(), Some("jwt-token"));

        cfg.allow_plaintext = true;
        let cf_plain = build_viewer_connection_file(&cfg);
        assert!(!cf_plain.tls);
    }
}
