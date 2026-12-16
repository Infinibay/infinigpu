//! Cross-platform Keyboard Capture / Grab mode ("Capture Alt+Tab & WM shortcuts").
//!
//! - Linux Wayland (including Niri, Sway, Hyprland, GNOME, KDE): binds
//!   `zwp_keyboard_shortcuts_inhibit_manager_v1` on the window's foreign
//!   `wl_display` / `wl_surface` and creates an inhibitor for the active seat,
//!   plus confines the cursor to the window.
//! - Linux X11: confines the cursor to the window.
//! - Windows: installs a `WH_KEYBOARD_LL` hook via `user32.dll` FFI to intercept
//!   `Alt+Tab`, `Alt+Esc`, `LWin`, `RWin` and forward them to the VM while
//!   grabbed, releasing cleanly on `Right Ctrl` or `Ctrl+Alt+G`.

use infinigpu_proto::InputEvent;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use winit::window::{CursorGrabMode, Window};

pub struct KeyboardGrabber {
    active: bool,
    #[cfg(target_os = "linux")]
    wayland: Option<wayland_impl::WaylandShortcutInhibitor>,
    #[cfg(target_os = "windows")]
    windows: Option<windows_impl::WindowsKeyHook>,
}

impl KeyboardGrabber {
    pub fn new() -> Self {
        Self {
            active: false,
            #[cfg(target_os = "linux")]
            wayland: None,
            #[cfg(target_os = "windows")]
            windows: None,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn acquire(
        &mut self,
        window: &Window,
        input_tx: Sender<InputEvent>,
        on_release: Arc<dyn Fn() + Send + Sync>,
    ) {
        if self.active {
            return;
        }
        // Best-effort cursor confinement (some compositors allow it only on focus).
        let _ = window
            .set_cursor_grab(CursorGrabMode::Confined)
            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Locked));

        #[cfg(target_os = "linux")]
        {
            let _ = (input_tx, on_release);
            match wayland_impl::WaylandShortcutInhibitor::try_acquire(window) {
                Ok(Some(inh)) => {
                    log::info!("Wayland keyboard-shortcuts-inhibit active");
                    self.wayland = Some(inh);
                }
                Ok(None) => {
                    log::debug!("Wayland shortcuts-inhibit not available on this display");
                }
                Err(e) => {
                    log::warn!("Wayland shortcuts-inhibit failed: {e}");
                }
            }
        }

        #[cfg(target_os = "windows")]
        {
            match windows_impl::WindowsKeyHook::install(input_tx, on_release) {
                Ok(hook) => {
                    log::info!("Windows WH_KEYBOARD_LL grab hook active");
                    self.windows = Some(hook);
                }
                Err(e) => {
                    log::warn!("Windows keyboard grab hook failed: {e}");
                }
            }
        }

        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let _ = (input_tx, on_release);
        }

        self.active = true;
    }

    pub fn release(&mut self, window: Option<&Window>) {
        if !self.active {
            return;
        }
        if let Some(w) = window {
            let _ = w.set_cursor_grab(CursorGrabMode::None);
        }
        #[cfg(target_os = "linux")]
        {
            self.wayland = None;
        }
        #[cfg(target_os = "windows")]
        {
            self.windows = None;
        }
        self.active = false;
    }
}

impl Default for KeyboardGrabber {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for KeyboardGrabber {
    fn drop(&mut self) {
        self.release(None);
    }
}

#[cfg(target_os = "linux")]
mod wayland_impl {
    use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
    use wayland_backend::client::ObjectId;
    use wayland_backend::sys::client::Backend;
    use wayland_client::protocol::{wl_registry, wl_seat::WlSeat, wl_surface::WlSurface};
    use wayland_client::{Connection, Dispatch, Proxy, QueueHandle};
    use wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::client::{
        zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1,
        zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1,
    };
    use winit::window::Window;

    struct InhibitState {
        seat: Option<WlSeat>,
        manager: Option<ZwpKeyboardShortcutsInhibitManagerV1>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for InhibitState {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            {
                if interface == WlSeat::interface().name && state.seat.is_none() {
                    let seat = registry.bind::<WlSeat, _, _>(name, version.min(1), qh, ());
                    state.seat = Some(seat);
                } else if interface == ZwpKeyboardShortcutsInhibitManagerV1::interface().name
                    && state.manager.is_none()
                {
                    let mgr = registry.bind::<ZwpKeyboardShortcutsInhibitManagerV1, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    );
                    state.manager = Some(mgr);
                }
            }
        }
    }

    impl Dispatch<WlSeat, ()> for InhibitState {
        fn event(
            _: &mut Self,
            _: &WlSeat,
            _: wayland_client::protocol::wl_seat::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpKeyboardShortcutsInhibitManagerV1, ()> for InhibitState {
        fn event(
            _: &mut Self,
            _: &ZwpKeyboardShortcutsInhibitManagerV1,
            _: wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpKeyboardShortcutsInhibitorV1, ()> for InhibitState {
        fn event(
            _: &mut Self,
            _: &ZwpKeyboardShortcutsInhibitorV1,
            _: wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    pub struct WaylandShortcutInhibitor {
        conn: Connection,
        inhibitor: ZwpKeyboardShortcutsInhibitorV1,
    }

    impl WaylandShortcutInhibitor {
        pub fn try_acquire(window: &Window) -> Result<Option<Self>, String> {
            let display_handle = window
                .display_handle()
                .map_err(|e| format!("display_handle error: {e}"))?;
            let window_handle = window
                .window_handle()
                .map_err(|e| format!("window_handle error: {e}"))?;

            let (RawDisplayHandle::Wayland(wl_disp), RawWindowHandle::Wayland(wl_win)) =
                (display_handle.as_raw(), window_handle.as_raw())
            else {
                return Ok(None);
            };

            let backend = unsafe { Backend::from_foreign_display(wl_disp.display.as_ptr().cast()) };
            let conn = Connection::from_backend(backend);

            let surface_id = unsafe {
                ObjectId::from_ptr(WlSurface::interface(), wl_win.surface.as_ptr().cast())
            }
            .map_err(|e| format!("wl_surface ObjectId error: {e}"))?;
            let wl_surface = WlSurface::from_id(&conn, surface_id)
                .map_err(|e| format!("WlSurface::from_id error: {e}"))?;

            let mut event_queue = conn.new_event_queue::<InhibitState>();
            let qh = event_queue.handle();
            let _registry = conn.display().get_registry(&qh, ());

            let mut state = InhibitState {
                seat: None,
                manager: None,
            };
            event_queue
                .roundtrip(&mut state)
                .map_err(|e| format!("wayland roundtrip failed: {e}"))?;

            let (Some(manager), Some(seat)) = (state.manager, state.seat) else {
                return Ok(None);
            };

            let inhibitor = manager.inhibit_shortcuts(&wl_surface, &seat, &qh, ());
            let _ = conn.flush();

            Ok(Some(Self { conn, inhibitor }))
        }
    }

    impl Drop for WaylandShortcutInhibitor {
        fn drop(&mut self) {
            self.inhibitor.destroy();
            let _ = self.conn.flush();
        }
    }
}

#[cfg(target_os = "windows")]
mod windows_impl {
    use infinigpu_proto::InputEvent;
    use std::ffi::c_void;
    use std::sync::mpsc::Sender;
    use std::sync::{Arc, Mutex, OnceLock};

    const WH_KEYBOARD_LL: i32 = 13;
    const WM_KEYDOWN: usize = 0x0100;
    const WM_KEYUP: usize = 0x0101;
    const WM_SYSKEYDOWN: usize = 0x0104;
    const WM_SYSKEYUP: usize = 0x0105;
    const LLKHF_ALTDOWN: u32 = 0x20;

    const VK_TAB: u32 = 0x09;
    const VK_ESCAPE: u32 = 0x1B;
    const VK_G: u32 = 0x47;
    const VK_LWIN: u32 = 0x5B;
    const VK_RWIN: u32 = 0x5C;
    const VK_CONTROL: i32 = 0x11;
    const VK_MENU: i32 = 0x12;
    const VK_RCONTROL: u32 = 0xA3;

    #[repr(C)]
    struct KbdLlHookStruct {
        vk_code: u32,
        scan_code: u32,
        flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    type HookProc = unsafe extern "system" fn(i32, usize, isize) -> isize;

    #[link(name = "user32")]
    extern "system" {
        fn SetWindowsHookExW(
            id_hook: i32,
            lpfn: HookProc,
            hmod: *mut c_void,
            dw_thread_id: u32,
        ) -> *mut c_void;
        fn UnhookWindowsHookEx(hhk: *mut c_void) -> i32;
        fn CallNextHookEx(
            hhk: *mut c_void,
            n_code: i32,
            w_param: usize,
            l_param: isize,
        ) -> isize;
        fn GetAsyncKeyState(v_key: i32) -> i16;
    }

    struct HookContext {
        input_tx: Sender<InputEvent>,
        on_release: Arc<dyn Fn() + Send + Sync>,
    }

    static HOOK_CTX: OnceLock<Mutex<Option<HookContext>>> = OnceLock::new();

    unsafe extern "system" fn ll_keyboard_proc(
        n_code: i32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        if n_code >= 0 && l_param != 0 {
            let kb = &*(l_param as *const KbdLlHookStruct);
            let is_down = w_param == WM_KEYDOWN || w_param == WM_SYSKEYDOWN;
            let is_up = w_param == WM_KEYUP || w_param == WM_SYSKEYUP;

            if is_down || is_up {
                let alt_down = (kb.flags & LLKHF_ALTDOWN) != 0
                    || (GetAsyncKeyState(VK_MENU) as u16 & 0x8000) != 0;
                let ctrl_down = (GetAsyncKeyState(VK_CONTROL) as u16 & 0x8000) != 0;

                // Release grab on Right Ctrl or Ctrl+Alt+G.
                if is_down && (kb.vk_code == VK_RCONTROL || (kb.vk_code == VK_G && ctrl_down && alt_down)) {
                    if let Some(lock) = HOOK_CTX.get() {
                        if let Ok(guard) = lock.lock() {
                            if let Some(ctx) = guard.as_ref() {
                                (ctx.on_release)();
                            }
                        }
                    }
                    return 1;
                }

                // Intercept WM-level keys (Win, Alt+Tab, Alt+Esc) and forward to VM.
                let intercepted_scancode: Option<u32> = match kb.vk_code {
                    VK_LWIN => Some(0xDB), // 0x80 | 0x5B
                    VK_RWIN => Some(0xDC), // 0x80 | 0x5C
                    VK_TAB if alt_down => Some(0x0F),
                    VK_ESCAPE if alt_down => Some(0x01),
                    _ => None,
                };

                if let Some(scancode) = intercepted_scancode {
                    if let Some(lock) = HOOK_CTX.get() {
                        if let Ok(guard) = lock.lock() {
                            if let Some(ctx) = guard.as_ref() {
                                let _ = ctx.input_tx.send(InputEvent::Key {
                                    scancode,
                                    pressed: is_down,
                                });
                            }
                        }
                    }
                    return 1;
                }
            }
        }
        CallNextHookEx(std::ptr::null_mut(), n_code, w_param, l_param)
    }

    pub struct WindowsKeyHook {
        handle: *mut c_void,
    }

    impl WindowsKeyHook {
        pub fn install(
            input_tx: Sender<InputEvent>,
            on_release: Arc<dyn Fn() + Send + Sync>,
        ) -> Result<Self, String> {
            let lock = HOOK_CTX.get_or_init(|| Mutex::new(None));
            if let Ok(mut guard) = lock.lock() {
                *guard = Some(HookContext {
                    input_tx,
                    on_release,
                });
            }
            let handle = unsafe {
                SetWindowsHookExW(WH_KEYBOARD_LL, ll_keyboard_proc, std::ptr::null_mut(), 0)
            };
            if handle.is_null() {
                if let Ok(mut guard) = lock.lock() {
                    *guard = None;
                }
                return Err("SetWindowsHookExW returned NULL".into());
            }
            Ok(Self { handle })
        }
    }

    impl Drop for WindowsKeyHook {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    UnhookWindowsHookEx(self.handle);
                }
                self.handle = std::ptr::null_mut();
            }
            if let Some(lock) = HOOK_CTX.get() {
                if let Ok(mut guard) = lock.lock() {
                    *guard = None;
                }
            }
        }
    }
}
