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
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use winit::window::{CursorGrabMode, Window};

/// User-facing shortcut hint for releasing keyboard/mouse capture.
pub const GRAB_RELEASE_HINT: &str = "Right Ctrl or Ctrl+Alt+G";

pub struct KeyboardGrabber {
    active: bool,
    mouse_active: bool,
    relative_mouse: bool,
    mouse_active_flag: Arc<AtomicBool>,
    relative_mouse_flag: Arc<AtomicBool>,
    cursor_hidden: bool,
    input_tx: Option<Sender<InputEvent>>,
    #[cfg(target_os = "linux")]
    wayland: Option<wayland_impl::WaylandShortcutInhibitor>,
    #[cfg(target_os = "linux")]
    wayland_pointer: Option<wayland_impl::WaylandPointerConfine>,
    #[cfg(target_os = "linux")]
    wayland_relative: Option<wayland_impl::WaylandRelativePointer>,
    #[cfg(target_os = "linux")]
    wayland_tablet: Option<wayland_impl::WaylandTabletListener>,
    #[cfg(target_os = "linux")]
    wayland_cursor: Option<wayland_impl::WaylandCursorHider>,
    #[cfg(target_os = "windows")]
    windows: Option<windows_impl::WindowsKeyHook>,
    #[cfg(target_os = "windows")]
    windows_cursor_clip: Option<windows_impl::WindowsCursorClip>,
    #[cfg(target_os = "windows")]
    windows_raw_mouse: Option<windows_impl::WindowsRawMouse>,
}

/// Optional callback transforming Wayland surface-local `(x, y)` coordinates into
/// guest stream coordinates (accounting for aspect-ratio letterboxing).
pub type StylusCoordMapper = Arc<dyn Fn(f64, f64) -> (i32, i32) + Send + Sync>;

impl KeyboardGrabber {
    pub fn new() -> Self {
        Self {
            active: false,
            mouse_active: false,
            relative_mouse: false,
            mouse_active_flag: Arc::new(AtomicBool::new(false)),
            relative_mouse_flag: Arc::new(AtomicBool::new(false)),
            cursor_hidden: false,
            input_tx: None,
            #[cfg(target_os = "linux")]
            wayland: None,
            #[cfg(target_os = "linux")]
            wayland_pointer: None,
            #[cfg(target_os = "linux")]
            wayland_relative: None,
            #[cfg(target_os = "linux")]
            wayland_tablet: None,
            #[cfg(target_os = "linux")]
            wayland_cursor: None,
            #[cfg(target_os = "windows")]
            windows: None,
            #[cfg(target_os = "windows")]
            windows_cursor_clip: None,
            #[cfg(target_os = "windows")]
            windows_raw_mouse: None,
        }
    }

    /// Returns `true` if the local OS cursor is actively hidden over the viewer surface.
    #[allow(dead_code)]
    pub fn is_cursor_hidden(&self) -> bool {
        self.cursor_hidden
    }

    /// Eagerly starts the Wayland cursor hider at window creation so its `wl_pointer`
    /// receives the very first `wl_pointer::enter` event (and valid serial).
    pub fn init_cursor_hider<W: HasWindowHandle + HasDisplayHandle>(&mut self, window: &W) {
        #[cfg(target_os = "linux")]
        {
            if self.wayland_cursor.is_none() {
                match wayland_impl::WaylandCursorHider::try_start(window) {
                    Ok(Some(hider)) => {
                        log::info!("WaylandCursorHider started at window init");
                        self.wayland_cursor = Some(hider);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        log::warn!("Wayland cursor hider unavailable at init: {e}");
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = window;
        }
    }

    /// Uploads a guest RGBA8 cursor bitmap to the native OS hardware cursor plane (Wayland
    /// `wl_shm` + `wl_surface` + `wl_pointer::set_cursor`) so cursor movement runs at 0 ms lag
    /// and full monitor refresh rate with zero GPUI layout/repaint overhead.
    /// Returns `true` if native hardware cursor rendering is active.
    #[allow(dead_code)]
    pub fn set_custom_cursor<W: HasWindowHandle + HasDisplayHandle>(
        &mut self,
        window: &W,
        rgba: &[u8],
        width: u16,
        height: u16,
        hot_x: u16,
        hot_y: u16,
    ) -> bool {
        #[cfg(target_os = "linux")]
        {
            if self.wayland_cursor.is_none() {
                if let Ok(Some(hider)) = wayland_impl::WaylandCursorHider::try_start(window) {
                    self.wayland_cursor = Some(hider);
                }
            }
            if let Some(ref hider) = self.wayland_cursor {
                return hider.set_custom_cursor(rgba, width, height, hot_x, hot_y);
            }
            false
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (window, rgba, width, height, hot_x, hot_y);
            false
        }
    }

    /// Clears any active native OS custom cursor bitmap (reverting to default OS cursor).
    #[allow(dead_code)]
    pub fn clear_custom_cursor(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(ref hider) = self.wayland_cursor {
            hider.clear_custom_cursor();
        }
    }

    /// Enables or suppresses the active native custom cursor (e.g. suppressed while hovering the
    /// top toolbar or a popover so the normal OS arrow is shown cleanly).
    #[allow(dead_code)]
    pub fn set_custom_cursor_enabled(&self, enabled: bool) {
        #[cfg(target_os = "linux")]
        if let Some(ref hider) = self.wayland_cursor {
            hider.set_custom_enabled(enabled);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = enabled;
    }

    /// Returns `true` if the OS compositor is natively rendering the remote cursor bitmap.
    #[allow(dead_code)]
    pub fn has_native_custom_cursor(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.wayland_cursor
                .as_ref()
                .is_some_and(|h| h.has_custom_cursor())
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Hides or restores the local OS cursor over the viewer surface (used when the guest
    /// hides its hardware cursor via `CursorShapePacket { visible: false }`).
    #[allow(dead_code)]
    pub fn set_cursor_hidden<W: HasWindowHandle + HasDisplayHandle>(
        &mut self,
        window: &W,
        hidden: bool,
    ) {
        if self.cursor_hidden == hidden {
            return;
        }
        #[cfg(target_os = "linux")]
        {
            if hidden {
                if self.wayland_cursor.is_none() {
                    match wayland_impl::WaylandCursorHider::try_start(window) {
                        Ok(Some(hider)) => self.wayland_cursor = Some(hider),
                        Ok(None) => return,
                        Err(e) => {
                            log::debug!("Wayland cursor hider unavailable: {e}");
                            return;
                        }
                    }
                }
                if let Some(ref hider) = self.wayland_cursor {
                    hider.set_hidden(true);
                    self.cursor_hidden = true;
                }
            } else {
                if let Some(ref hider) = self.wayland_cursor {
                    hider.set_hidden(false);
                }
                self.cursor_hidden = false;
            }
        }
        #[cfg(target_os = "windows")]
        {
            let _ = window;
            windows_impl::set_cursor_visible(!hidden);
            self.cursor_hidden = hidden;
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let _ = (window, hidden);
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn is_mouse_active(&self) -> bool {
        self.mouse_active
    }

    pub fn set_mouse_active(&mut self, active: bool) {
        self.mouse_active = active;
        self.mouse_active_flag.store(active, Ordering::Release);
    }

    #[allow(dead_code)]
    pub fn is_relative_mouse(&self) -> bool {
        self.relative_mouse
    }

    #[allow(dead_code)]
    pub fn set_relative_mouse(&mut self, enabled: bool) {
        self.relative_mouse = enabled;
        self.relative_mouse_flag.store(enabled, Ordering::Release);
    }

    /// Registers the input event channel used for relative-pointer and stylus forwarding.
    #[allow(dead_code)]
    pub fn set_input_tx(&mut self, input_tx: Sender<InputEvent>) {
        self.input_tx = Some(input_tx);
    }

    /// Acquires mouse confinement + relative-pointer capture (when supported) with the
    /// provided `input_tx` for forwarding relative `MouseMove` deltas.
    #[allow(dead_code)]
    pub fn acquire_mouse_handles_with_input<W: HasWindowHandle + HasDisplayHandle>(
        &mut self,
        window: &W,
        input_tx: Sender<InputEvent>,
    ) -> bool {
        self.input_tx = Some(input_tx);
        self.acquire_mouse_handles(window)
    }

    /// Starts the optional stylus/tablet listener (`zwp_tablet_manager_v2` on Linux Wayland)
    /// with an optional coordinate mapper for aspect-ratio letterbox transformation.
    #[allow(dead_code)]
    pub fn start_tablet_listener_with_mapper<W: HasWindowHandle + HasDisplayHandle>(
        &mut self,
        window: &W,
        input_tx: Sender<InputEvent>,
        mapper: Option<StylusCoordMapper>,
    ) {
        self.input_tx = Some(input_tx.clone());
        #[cfg(target_os = "linux")]
        {
            if self.wayland_tablet.is_some() {
                return;
            }
            match wayland_impl::WaylandTabletListener::try_start(window, input_tx, mapper) {
                Ok(Some(listener)) => {
                    log::info!("Wayland tablet-v2 stylus listener active");
                    self.wayland_tablet = Some(listener);
                }
                Ok(None) => {
                    log::debug!("Wayland zwp_tablet_manager_v2 not advertised by compositor");
                }
                Err(e) => {
                    log::debug!("Wayland tablet-v2 listener unavailable: {e}");
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (window, mapper);
        }
    }

    /// Starts the optional stylus/tablet listener (`zwp_tablet_manager_v2` on Linux Wayland).
    /// Graceful no-op on non-Linux platforms or compositors without tablet-v2 support.
    #[allow(dead_code)]
    pub fn start_tablet_listener<W: HasWindowHandle + HasDisplayHandle>(
        &mut self,
        window: &W,
        input_tx: Sender<InputEvent>,
    ) {
        self.start_tablet_listener_with_mapper(window, input_tx, None);
    }

    pub fn acquire_mouse_handles<W: HasWindowHandle + HasDisplayHandle>(
        &mut self,
        window: &W,
    ) -> bool {
        if self.mouse_active {
            return true;
        }
        #[cfg(target_os = "linux")]
        {
            match wayland_impl::WaylandPointerConfine::try_acquire(window, self.relative_mouse) {
                Ok(Some(c)) => {
                    log::info!(
                        "Wayland pointer-constraints {} active",
                        if self.relative_mouse { "lock" } else { "confinement" }
                    );
                    self.wayland_pointer = Some(c);
                    self.mouse_active = true;
                    self.mouse_active_flag.store(true, Ordering::Release);
                    if let Some(tx) = self.input_tx.clone() {
                        match wayland_impl::WaylandRelativePointer::try_start(
                            window,
                            tx,
                            Arc::clone(&self.mouse_active_flag),
                            Arc::clone(&self.relative_mouse_flag),
                        ) {
                            Ok(Some(rel)) => {
                                log::info!("Wayland relative-pointer-v1 capture active");
                                self.wayland_relative = Some(rel);
                            }
                            Ok(None) => {
                                log::debug!("Wayland zwp_relative_pointer_manager_v1 not advertised");
                            }
                            Err(e) => {
                                log::warn!("Wayland relative-pointer-v1 failed: {e}");
                            }
                        }
                    }
                    return true;
                }
                Ok(None) => {
                    log::debug!("Wayland pointer-constraints not available on this display");
                }
                Err(e) => {
                    log::warn!("Wayland pointer-constraints failed: {e}");
                }
            }
        }
        #[cfg(target_os = "windows")]
        {
            let clip_ok = match windows_impl::WindowsCursorClip::try_acquire(window) {
                Ok(clip) => {
                    self.windows_cursor_clip = Some(clip);
                    true
                }
                Err(e) => {
                    log::warn!("Windows ClipCursor failed: {e}");
                    false
                }
            };
            if clip_ok {
                self.mouse_active = true;
                self.mouse_active_flag.store(true, Ordering::Release);
                if let Some(tx) = self.input_tx.clone() {
                    match windows_impl::WindowsRawMouse::try_start(
                        tx,
                        Arc::clone(&self.mouse_active_flag),
                        Arc::clone(&self.relative_mouse_flag),
                    ) {
                        Ok(raw) => {
                            log::info!("Windows RawInput relative mouse capture active");
                            self.windows_raw_mouse = Some(raw);
                        }
                        Err(e) => {
                            log::debug!("Windows RawInput mouse capture unavailable: {e}");
                        }
                    }
                }
                return true;
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let _ = window;
        }
        false
    }

    pub fn release_mouse_handles(&mut self) {
        if !self.mouse_active {
            return;
        }
        self.mouse_active = false;
        self.mouse_active_flag.store(false, Ordering::Release);
        #[cfg(target_os = "linux")]
        {
            self.wayland_relative = None;
            self.wayland_pointer = None;
        }
        #[cfg(target_os = "windows")]
        {
            self.windows_raw_mouse = None;
            self.windows_cursor_clip = None;
        }
    }

    pub fn acquire_with_handles<W: HasWindowHandle + HasDisplayHandle>(
        &mut self,
        window: &W,
        input_tx: Sender<InputEvent>,
        on_release: Arc<dyn Fn() + Send + Sync>,
    ) {
        if self.active {
            return;
        }
        self.input_tx = Some(input_tx.clone());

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
            let _ = (window, input_tx, on_release);
        }

        self.active = true;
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
        self.acquire_with_handles(window, input_tx, on_release);
    }

    pub fn release(&mut self, window: Option<&Window>) {
        if self.cursor_hidden {
            #[cfg(target_os = "linux")]
            if let Some(ref hider) = self.wayland_cursor {
                hider.set_hidden(false);
            }
            #[cfg(target_os = "windows")]
            windows_impl::set_cursor_visible(true);
            self.cursor_hidden = false;
        }
        if !self.active && !self.mouse_active {
            #[cfg(target_os = "linux")]
            {
                self.wayland_tablet = None;
                self.wayland_cursor = None;
            }
            return;
        }
        self.mouse_active_flag.store(false, Ordering::Release);
        if let Some(w) = window {
            let _ = w.set_cursor_grab(CursorGrabMode::None);
        }
        #[cfg(target_os = "linux")]
        {
            self.wayland = None;
            self.wayland_relative = None;
            self.wayland_pointer = None;
            self.wayland_tablet = None;
            self.wayland_cursor = None;
        }
        #[cfg(target_os = "windows")]
        {
            self.windows = None;
            self.windows_raw_mouse = None;
            self.windows_cursor_clip = None;
        }
        self.active = false;
        self.mouse_active = false;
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
    use infinigpu_proto::InputEvent;
    use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
    use std::io::Write;
    use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::Sender;
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;
    use wayland_backend::client::ObjectId;
    use wayland_backend::sys::client::Backend;
    use wayland_client::protocol::{
        wl_buffer::WlBuffer, wl_compositor::WlCompositor, wl_pointer::WlPointer, wl_registry,
        wl_seat::WlSeat, wl_shm::{Format as ShmFormat, WlShm}, wl_shm_pool::WlShmPool,
        wl_surface::WlSurface,
    };
    use wayland_client::{event_created_child, Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum};
    use wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::client::{
        zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1,
        zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1,
    };
    use wayland_protocols::wp::pointer_constraints::zv1::client::{
        zwp_confined_pointer_v1::ZwpConfinedPointerV1,
        zwp_locked_pointer_v1::ZwpLockedPointerV1,
        zwp_pointer_constraints_v1::{Lifetime, ZwpPointerConstraintsV1},
    };
    use wayland_protocols::wp::relative_pointer::zv1::client::{
        zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1,
        zwp_relative_pointer_v1::{self, ZwpRelativePointerV1},
    };
    use wayland_protocols::wp::tablet::zv2::client::{
        zwp_tablet_manager_v2::ZwpTabletManagerV2,
        zwp_tablet_pad_v2::ZwpTabletPadV2,
        zwp_tablet_seat_v2::{self, ZwpTabletSeatV2},
        zwp_tablet_tool_v2::{self, ZwpTabletToolV2},
        zwp_tablet_v2::ZwpTabletV2,
    };

    #[repr(C)]
    struct PollFd {
        fd: std::ffi::c_int,
        events: std::ffi::c_short,
        revents: std::ffi::c_short,
    }

    const POLLIN: std::ffi::c_short = 0x0001;
    const MFD_CLOEXEC: std::ffi::c_uint = 0x0001;

    extern "C" {
        fn poll(fds: *mut PollFd, nfds: std::ffi::c_ulong, timeout: std::ffi::c_int) -> std::ffi::c_int;
        fn memfd_create(name: *const std::ffi::c_char, flags: std::ffi::c_uint) -> std::ffi::c_int;
    }

    fn create_shm_file(bytes: &[u8]) -> Option<std::fs::File> {
        let fd = unsafe { memfd_create(c"infinigpu-cursor".as_ptr(), MFD_CLOEXEC) };
        if fd < 0 {
            return None;
        }
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        let mut file = std::fs::File::from(owned);
        if file.write_all(bytes).is_err() {
            return None;
        }
        Some(file)
    }

    /// Converts straight RGBA8 into premultiplied ARGB8888 (little-endian `[B, G, R, A]`) for `wl_shm`.
    fn rgba_to_premul_argb8888(rgba: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; rgba.len()];
        for (src, dst) in rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<4>().0.iter_mut())
        {
            let a = src[3] as u16;
            let r = ((src[0] as u16 * a + 127) / 255) as u8;
            let g = ((src[1] as u16 * a + 127) / 255) as u8;
            let b = ((src[2] as u16 * a + 127) / 255) as u8;
            dst[0] = b;
            dst[1] = g;
            dst[2] = r;
            dst[3] = src[3];
        }
        out
    }

    fn poll_readable(fd: std::ffi::c_int, timeout_ms: i32) -> bool {
        let mut pfd = PollFd {
            fd,
            events: POLLIN,
            revents: 0,
        };
        let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
        rc > 0 && (pfd.revents & POLLIN) != 0
    }

    fn pump_wayland_queue<S>(
        conn: &Connection,
        event_queue: &mut EventQueue<S>,
        state: &mut S,
        stop: &AtomicBool,
    ) {
        while !stop.load(Ordering::Acquire) {
            let _ = event_queue.dispatch_pending(state);
            let _ = conn.flush();
            if let Some(guard) = event_queue.prepare_read() {
                let fd = guard.connection_fd().as_raw_fd();
                if poll_readable(fd, 20) {
                    let _ = guard.read();
                    let _ = event_queue.dispatch_pending(state);
                } else {
                    drop(guard);
                }
            } else {
                thread::sleep(Duration::from_millis(2));
            }
        }
    }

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
        pub fn try_acquire<W: HasWindowHandle + HasDisplayHandle>(
            window: &W,
        ) -> Result<Option<Self>, String> {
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

    struct PointerConfineState {
        seat: Option<WlSeat>,
        constraints: Option<ZwpPointerConstraintsV1>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for PointerConfineState {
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
                    state.seat = Some(registry.bind::<WlSeat, _, _>(name, version.min(5), qh, ()));
                } else if interface == ZwpPointerConstraintsV1::interface().name
                    && state.constraints.is_none()
                {
                    state.constraints = Some(
                        registry.bind::<ZwpPointerConstraintsV1, _, _>(name, version.min(1), qh, ()),
                    );
                }
            }
        }
    }

    impl Dispatch<WlSeat, ()> for PointerConfineState {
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

    impl Dispatch<WlPointer, ()> for PointerConfineState {
        fn event(
            _: &mut Self,
            _: &WlPointer,
            _: wayland_client::protocol::wl_pointer::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpPointerConstraintsV1, ()> for PointerConfineState {
        fn event(
            _: &mut Self,
            _: &ZwpPointerConstraintsV1,
            _: wayland_protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpConfinedPointerV1, ()> for PointerConfineState {
        fn event(
            _: &mut Self,
            _: &ZwpConfinedPointerV1,
            _: wayland_protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpLockedPointerV1, ()> for PointerConfineState {
        fn event(
            _: &mut Self,
            _: &ZwpLockedPointerV1,
            _: wayland_protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    enum WaylandPointerConstraint {
        Confined(ZwpConfinedPointerV1),
        Locked(ZwpLockedPointerV1),
    }

    pub struct WaylandPointerConfine {
        conn: Connection,
        pointer: WlPointer,
        constraint: WaylandPointerConstraint,
    }

    impl WaylandPointerConfine {
        pub fn try_acquire<W: HasWindowHandle + HasDisplayHandle>(
            window: &W,
            prefer_lock: bool,
        ) -> Result<Option<Self>, String> {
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

            let mut event_queue = conn.new_event_queue::<PointerConfineState>();
            let qh = event_queue.handle();
            let _registry = conn.display().get_registry(&qh, ());

            let mut state = PointerConfineState {
                seat: None,
                constraints: None,
            };
            event_queue
                .roundtrip(&mut state)
                .map_err(|e| format!("wayland roundtrip failed: {e}"))?;

            let (Some(constraints), Some(seat)) = (state.constraints, state.seat) else {
                return Ok(None);
            };

            let pointer = seat.get_pointer(&qh, ());
            let constraint = if prefer_lock {
                let locked = constraints.lock_pointer(
                    &wl_surface,
                    &pointer,
                    None,
                    Lifetime::Persistent,
                    &qh,
                    (),
                );
                WaylandPointerConstraint::Locked(locked)
            } else {
                let confined = constraints.confine_pointer(
                    &wl_surface,
                    &pointer,
                    None,
                    Lifetime::Persistent,
                    &qh,
                    (),
                );
                WaylandPointerConstraint::Confined(confined)
            };
            let _ = conn.flush();

            Ok(Some(Self {
                conn,
                pointer,
                constraint,
            }))
        }
    }

    impl Drop for WaylandPointerConfine {
        fn drop(&mut self) {
            match &self.constraint {
                WaylandPointerConstraint::Confined(c) => c.destroy(),
                WaylandPointerConstraint::Locked(l) => l.destroy(),
            }
            if self.pointer.version() >= 3 {
                self.pointer.release();
            }
            let _ = self.conn.flush();
        }
    }

    struct RelativePointerState {
        seat: Option<WlSeat>,
        manager: Option<ZwpRelativePointerManagerV1>,
        input_tx: Sender<InputEvent>,
        mouse_active: Arc<AtomicBool>,
        relative_enabled: Arc<AtomicBool>,
        frac_x: f64,
        frac_y: f64,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for RelativePointerState {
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
                    state.seat = Some(registry.bind::<WlSeat, _, _>(name, version.min(5), qh, ()));
                } else if interface == ZwpRelativePointerManagerV1::interface().name
                    && state.manager.is_none()
                {
                    state.manager = Some(registry.bind::<ZwpRelativePointerManagerV1, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    ));
                }
            }
        }
    }

    impl Dispatch<WlSeat, ()> for RelativePointerState {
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

    impl Dispatch<WlPointer, ()> for RelativePointerState {
        fn event(
            _: &mut Self,
            _: &WlPointer,
            _: wayland_client::protocol::wl_pointer::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpRelativePointerManagerV1, ()> for RelativePointerState {
        fn event(
            _: &mut Self,
            _: &ZwpRelativePointerManagerV1,
            _: wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpRelativePointerV1, ()> for RelativePointerState {
        fn event(
            state: &mut Self,
            _: &ZwpRelativePointerV1,
            event: zwp_relative_pointer_v1::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let zwp_relative_pointer_v1::Event::RelativeMotion {
                dx_unaccel,
                dy_unaccel,
                ..
            } = event
            {
                if !state.mouse_active.load(Ordering::Acquire)
                    || !state.relative_enabled.load(Ordering::Acquire)
                {
                    state.frac_x = 0.0;
                    state.frac_y = 0.0;
                    return;
                }
                state.frac_x += dx_unaccel;
                state.frac_y += dy_unaccel;
                let ix = state.frac_x.trunc() as i32;
                let iy = state.frac_y.trunc() as i32;
                state.frac_x -= ix as f64;
                state.frac_y -= iy as f64;
                if ix != 0 || iy != 0 {
                    let _ = state.input_tx.send(InputEvent::MouseMove {
                        x: ix,
                        y: iy,
                        absolute: false,
                    });
                }
            }
        }
    }

    pub struct WaylandRelativePointer {
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl WaylandRelativePointer {
        pub fn try_start<W: HasWindowHandle + HasDisplayHandle>(
            window: &W,
            input_tx: Sender<InputEvent>,
            mouse_active: Arc<AtomicBool>,
            relative_enabled: Arc<AtomicBool>,
        ) -> Result<Option<Self>, String> {
            let display_handle = window
                .display_handle()
                .map_err(|e| format!("display_handle error: {e}"))?;
            let RawDisplayHandle::Wayland(wl_disp) = display_handle.as_raw() else {
                return Ok(None);
            };
            let backend = unsafe { Backend::from_foreign_display(wl_disp.display.as_ptr().cast()) };
            let conn = Connection::from_backend(backend);

            let mut event_queue = conn.new_event_queue::<RelativePointerState>();
            let qh = event_queue.handle();
            let _registry = conn.display().get_registry(&qh, ());
            let mut state = RelativePointerState {
                seat: None,
                manager: None,
                input_tx,
                mouse_active,
                relative_enabled,
                frac_x: 0.0,
                frac_y: 0.0,
            };
            event_queue
                .roundtrip(&mut state)
                .map_err(|e| format!("wayland roundtrip failed: {e}"))?;

            let (Some(manager), Some(seat)) = (state.manager.take(), state.seat.take()) else {
                return Ok(None);
            };

            let pointer = seat.get_pointer(&qh, ());
            let rel_pointer = manager.get_relative_pointer(&pointer, &qh, ());
            let _ = conn.flush();

            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop);
            let handle = thread::Builder::new()
                .name("infinigpu-wl-relptr".into())
                .spawn(move || {
                    let _keep_registry = _registry;
                    let _keep_seat = seat;
                    let _keep_mgr = manager;
                    pump_wayland_queue(&conn, &mut event_queue, &mut state, &stop_c);
                    rel_pointer.destroy();
                    if pointer.version() >= 3 {
                        pointer.release();
                    }
                    let _ = conn.flush();
                })
                .map_err(|e| format!("failed to spawn relative pointer thread: {e}"))?;

            Ok(Some(Self {
                stop,
                handle: Some(handle),
            }))
        }
    }

    impl Drop for WaylandRelativePointer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    struct TabletState {
        seat: Option<WlSeat>,
        manager: Option<ZwpTabletManagerV2>,
        input_tx: Sender<InputEvent>,
        mapper: Option<super::StylusCoordMapper>,
        x: i32,
        y: i32,
        pressure: f32,
        tilt_x: f32,
        tilt_y: f32,
        buttons: u32,
        in_range: bool,
        dirty: bool,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for TabletState {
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
                    state.seat = Some(registry.bind::<WlSeat, _, _>(name, version.min(5), qh, ()));
                } else if interface == ZwpTabletManagerV2::interface().name
                    && state.manager.is_none()
                {
                    state.manager = Some(registry.bind::<ZwpTabletManagerV2, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    ));
                }
            }
        }
    }

    impl Dispatch<WlSeat, ()> for TabletState {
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

    impl Dispatch<ZwpTabletManagerV2, ()> for TabletState {
        fn event(
            _: &mut Self,
            _: &ZwpTabletManagerV2,
            _: wayland_protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpTabletSeatV2, ()> for TabletState {
        fn event(
            _: &mut Self,
            _: &ZwpTabletSeatV2,
            _: zwp_tablet_seat_v2::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }

        event_created_child!(TabletState, ZwpTabletSeatV2, [
            zwp_tablet_seat_v2::EVT_TABLET_ADDED_OPCODE => (ZwpTabletV2, ()),
            zwp_tablet_seat_v2::EVT_TOOL_ADDED_OPCODE => (ZwpTabletToolV2, ()),
            zwp_tablet_seat_v2::EVT_PAD_ADDED_OPCODE => (ZwpTabletPadV2, ()),
        ]);
    }

    impl Dispatch<ZwpTabletV2, ()> for TabletState {
        fn event(
            _: &mut Self,
            _: &ZwpTabletV2,
            _: wayland_protocols::wp::tablet::zv2::client::zwp_tablet_v2::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpTabletPadV2, ()> for TabletState {
        fn event(
            _: &mut Self,
            _: &ZwpTabletPadV2,
            _: wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ZwpTabletToolV2, ()> for TabletState {
        fn event(
            state: &mut Self,
            _: &ZwpTabletToolV2,
            event: zwp_tablet_tool_v2::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            match event {
                zwp_tablet_tool_v2::Event::ProximityIn { .. } => {
                    state.in_range = true;
                    state.dirty = true;
                }
                zwp_tablet_tool_v2::Event::ProximityOut => {
                    state.in_range = false;
                    state.pressure = 0.0;
                    state.buttons = 0;
                    let _ = state.input_tx.send(InputEvent::Stylus {
                        x: state.x,
                        y: state.y,
                        pressure: 0.0,
                        tilt_x: state.tilt_x,
                        tilt_y: state.tilt_y,
                        buttons: 0,
                        in_range: false,
                    });
                    state.dirty = false;
                }
                zwp_tablet_tool_v2::Event::Down { .. } => {
                    state.buttons |= 1;
                    state.dirty = true;
                }
                zwp_tablet_tool_v2::Event::Up => {
                    state.buttons &= !1;
                    state.pressure = 0.0;
                    state.dirty = true;
                }
                zwp_tablet_tool_v2::Event::Motion { x, y } => {
                    if let Some(ref map) = state.mapper {
                        let (mx, my) = map(x, y);
                        state.x = mx;
                        state.y = my;
                    } else {
                        state.x = x.round() as i32;
                        state.y = y.round() as i32;
                    }
                    state.dirty = true;
                }
                zwp_tablet_tool_v2::Event::Pressure { pressure } => {
                    state.pressure = (pressure as f32 / 65535.0).clamp(0.0, 1.0);
                    state.dirty = true;
                }
                zwp_tablet_tool_v2::Event::Tilt { tilt_x, tilt_y } => {
                    state.tilt_x = tilt_x as f32;
                    state.tilt_y = tilt_y as f32;
                    state.dirty = true;
                }
                zwp_tablet_tool_v2::Event::Button {
                    button,
                    state: btn_state,
                    ..
                } => {
                    // Map Linux input stylus buttons (BTN_STYLUS=0x14b, BTN_STYLUS2=0x14c) into bits 1..
                    let bit = match button {
                        0x14b => 1u32 << 1,
                        0x14c => 1u32 << 2,
                        other => 1u32 << ((other % 28) + 3),
                    };
                    if matches!(btn_state, WEnum::Value(zwp_tablet_tool_v2::ButtonState::Pressed)) {
                        state.buttons |= bit;
                    } else {
                        state.buttons &= !bit;
                    }
                    state.dirty = true;
                }
                zwp_tablet_tool_v2::Event::Frame { .. } if state.dirty && state.in_range => {
                    let _ = state.input_tx.send(InputEvent::Stylus {
                        x: state.x,
                        y: state.y,
                        pressure: state.pressure,
                        tilt_x: state.tilt_x,
                        tilt_y: state.tilt_y,
                        buttons: state.buttons,
                        in_range: state.in_range,
                    });
                    state.dirty = false;
                }
                _ => {}
            }
        }
    }

    pub struct WaylandTabletListener {
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl WaylandTabletListener {
        pub fn try_start<W: HasWindowHandle + HasDisplayHandle>(
            window: &W,
            input_tx: Sender<InputEvent>,
            mapper: Option<super::StylusCoordMapper>,
        ) -> Result<Option<Self>, String> {
            let display_handle = window
                .display_handle()
                .map_err(|e| format!("display_handle error: {e}"))?;
            let RawDisplayHandle::Wayland(wl_disp) = display_handle.as_raw() else {
                return Ok(None);
            };
            let backend = unsafe { Backend::from_foreign_display(wl_disp.display.as_ptr().cast()) };
            let conn = Connection::from_backend(backend);

            let mut event_queue = conn.new_event_queue::<TabletState>();
            let qh = event_queue.handle();
            let _registry = conn.display().get_registry(&qh, ());
            let mut state = TabletState {
                seat: None,
                manager: None,
                input_tx,
                mapper,
                x: 0,
                y: 0,
                pressure: 0.0,
                tilt_x: 0.0,
                tilt_y: 0.0,
                buttons: 0,
                in_range: false,
                dirty: false,
            };
            event_queue
                .roundtrip(&mut state)
                .map_err(|e| format!("wayland roundtrip failed: {e}"))?;

            let (Some(manager), Some(seat)) = (state.manager.take(), state.seat.take()) else {
                return Ok(None);
            };

            let tablet_seat = manager.get_tablet_seat(&seat, &qh, ());
            let _ = conn.flush();

            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop);
            let handle = thread::Builder::new()
                .name("infinigpu-wl-tablet".into())
                .spawn(move || {
                    let _keep_registry = _registry;
                    let _keep_seat = seat;
                    let _keep_mgr = manager;
                    pump_wayland_queue(&conn, &mut event_queue, &mut state, &stop_c);
                    tablet_seat.destroy();
                    let _ = conn.flush();
                })
                .map_err(|e| format!("failed to spawn tablet listener thread: {e}"))?;

            Ok(Some(Self {
                stop,
                handle: Some(handle),
            }))
        }
    }

    impl Drop for WaylandTabletListener {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    #[derive(Clone)]
    struct CustomCursorSpec {
        generation: u64,
        width: i32,
        height: i32,
        hot_x: i32,
        hot_y: i32,
        argb: Vec<u8>,
    }

    struct ActiveCursorResources {
        generation: u64,
        hot_x: i32,
        hot_y: i32,
        surface: WlSurface,
        _buffer: WlBuffer,
        _pool: WlShmPool,
        _file: std::fs::File,
    }

    struct CursorHideState {
        seat: Option<WlSeat>,
        compositor: Option<WlCompositor>,
        shm: Option<WlShm>,
        hidden: Arc<AtomicBool>,
        custom_enabled: Arc<AtomicBool>,
        custom_spec: Arc<Mutex<Option<CustomCursorSpec>>>,
        active_cursor: Option<ActiveCursorResources>,
        last_serial: u32,
        pointer_inside: bool,
    }

    impl CursorHideState {
        fn sync_custom_surface(&mut self, qh: &QueueHandle<Self>) {
            let spec = self.custom_spec.lock().ok().and_then(|g| g.clone());
            match spec {
                None => {
                    if let Some(old) = self.active_cursor.take() {
                        old._buffer.destroy();
                        old._pool.destroy();
                        old.surface.destroy();
                    }
                }
                Some(spec) => {
                    if self
                        .active_cursor
                        .as_ref()
                        .is_some_and(|a| a.generation == spec.generation)
                    {
                        return;
                    }
                    let (Some(comp), Some(shm)) = (&self.compositor, &self.shm) else {
                        return;
                    };
                    let Some(file) = create_shm_file(&spec.argb) else {
                        return;
                    };
                    let stride = spec.width * 4;
                    let byte_len = spec.argb.len() as i32;
                    let pool = shm.create_pool(file.as_fd(), byte_len, qh, ());
                    let buffer = pool.create_buffer(
                        0,
                        spec.width,
                        spec.height,
                        stride,
                        ShmFormat::Argb8888,
                        qh,
                        (),
                    );
                    let surface = comp.create_surface(qh, ());
                    surface.attach(Some(&buffer), 0, 0);
                    surface.damage(0, 0, spec.width, spec.height);
                    surface.commit();
                    if let Some(old) = self.active_cursor.replace(ActiveCursorResources {
                        generation: spec.generation,
                        hot_x: spec.hot_x,
                        hot_y: spec.hot_y,
                        surface,
                        _buffer: buffer,
                        _pool: pool,
                        _file: file,
                    }) {
                        old._buffer.destroy();
                        old._pool.destroy();
                        old.surface.destroy();
                    }
                }
            }
        }

        fn apply_cursor(&mut self, pointer: &WlPointer, serial: u32, conn: &Connection, qh: &QueueHandle<Self>) {
            if self.hidden.load(Ordering::Acquire) {
                pointer.set_cursor(serial, None, 0, 0);
                let _ = conn.flush();
                return;
            }
            if self.custom_enabled.load(Ordering::Acquire) {
                self.sync_custom_surface(qh);
                if let Some(ref active) = self.active_cursor {
                    pointer.set_cursor(serial, Some(&active.surface), active.hot_x, active.hot_y);
                    let _ = conn.flush();
                }
            }
        }
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for CursorHideState {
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
                    state.seat = Some(registry.bind::<WlSeat, _, _>(name, version.min(5), qh, ()));
                } else if interface == WlCompositor::interface().name && state.compositor.is_none() {
                    state.compositor =
                        Some(registry.bind::<WlCompositor, _, _>(name, version.min(4), qh, ()));
                } else if interface == WlShm::interface().name && state.shm.is_none() {
                    state.shm = Some(registry.bind::<WlShm, _, _>(name, 1, qh, ()));
                }
            }
        }
    }

    impl Dispatch<WlCompositor, ()> for CursorHideState {
        fn event(
            _: &mut Self,
            _: &WlCompositor,
            _: wayland_client::protocol::wl_compositor::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlShm, ()> for CursorHideState {
        fn event(
            _: &mut Self,
            _: &WlShm,
            _: wayland_client::protocol::wl_shm::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlShmPool, ()> for CursorHideState {
        fn event(
            _: &mut Self,
            _: &WlShmPool,
            _: wayland_client::protocol::wl_shm_pool::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlBuffer, ()> for CursorHideState {
        fn event(
            _: &mut Self,
            _: &WlBuffer,
            _: wayland_client::protocol::wl_buffer::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlSurface, ()> for CursorHideState {
        fn event(
            _: &mut Self,
            _: &WlSurface,
            _: wayland_client::protocol::wl_surface::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<WlSeat, ()> for CursorHideState {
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

    impl Dispatch<WlPointer, ()> for CursorHideState {
        fn event(
            state: &mut Self,
            pointer: &WlPointer,
            event: wayland_client::protocol::wl_pointer::Event,
            _: &(),
            conn: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            use wayland_client::protocol::wl_pointer::Event;
            match event {
                Event::Enter { serial, .. } => {
                    state.last_serial = serial;
                    state.pointer_inside = true;
                    state.apply_cursor(pointer, serial, conn, qh);
                }
                Event::Button { serial, .. } => {
                    state.last_serial = serial;
                    state.pointer_inside = true;
                    state.apply_cursor(pointer, serial, conn, qh);
                }
                Event::Motion { .. } => {
                    if state.pointer_inside
                        && state.last_serial != 0
                        && state.hidden.load(Ordering::Acquire)
                    {
                        pointer.set_cursor(state.last_serial, None, 0, 0);
                        let _ = conn.flush();
                    }
                }
                Event::Leave { .. } => {
                    state.pointer_inside = false;
                }
                _ => {}
            }
        }
    }

    /// Lightweight Wayland hardware cursor controller supporting both cursor hiding
    /// (`wl_pointer::set_cursor(serial, None, 0, 0)`) and zero-lag native OS custom cursor
    /// bitmaps (`wl_shm` + `wl_surface` + `wl_pointer::set_cursor(serial, Some(&surface), hx, hy)`).
    pub struct WaylandCursorHider {
        hidden: Arc<AtomicBool>,
        custom_enabled: Arc<AtomicBool>,
        has_custom: Arc<AtomicBool>,
        shm_capable: bool,
        custom_spec: Arc<Mutex<Option<CustomCursorSpec>>>,
        next_gen: std::sync::atomic::AtomicU64,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    }

    impl WaylandCursorHider {
        pub fn try_start<W: HasWindowHandle + HasDisplayHandle>(
            window: &W,
        ) -> Result<Option<Self>, String> {
            let display_handle = window
                .display_handle()
                .map_err(|e| format!("display_handle error: {e}"))?;
            let RawDisplayHandle::Wayland(wl_disp) = display_handle.as_raw() else {
                return Ok(None);
            };
            let backend = unsafe { Backend::from_foreign_display(wl_disp.display.as_ptr().cast()) };
            let conn = Connection::from_backend(backend);

            let mut event_queue = conn.new_event_queue::<CursorHideState>();
            let qh = event_queue.handle();
            let _registry = conn.display().get_registry(&qh, ());
            let hidden = Arc::new(AtomicBool::new(false));
            let custom_enabled = Arc::new(AtomicBool::new(true));
            let custom_spec: Arc<Mutex<Option<CustomCursorSpec>>> = Arc::new(Mutex::new(None));
            let mut state = CursorHideState {
                seat: None,
                compositor: None,
                shm: None,
                hidden: Arc::clone(&hidden),
                custom_enabled: Arc::clone(&custom_enabled),
                custom_spec: Arc::clone(&custom_spec),
                active_cursor: None,
                last_serial: 0,
                pointer_inside: false,
            };
            event_queue
                .roundtrip(&mut state)
                .map_err(|e| format!("wayland roundtrip failed: {e}"))?;
            let Some(seat) = state.seat.take() else {
                return Ok(None);
            };
            let shm_capable = state.compositor.is_some() && state.shm.is_some();
            let pointer = seat.get_pointer(&qh, ());
            let _ = conn.flush();

            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop);
            let hidden_c = Arc::clone(&hidden);
            let custom_enabled_c = Arc::clone(&custom_enabled);
            let handle = thread::Builder::new()
                .name("infinigpu-wl-cursor".into())
                .spawn(move || {
                    let _keep_registry = _registry;
                    let _keep_seat = seat;
                    let qh = event_queue.handle();
                    let mut applied_hidden = false;
                    let mut applied_custom_gen: u64 = 0;
                    let mut applied_custom_on = false;
                    let mut last_hide_apply = std::time::Instant::now() - Duration::from_secs(1);
                    while !stop_c.load(Ordering::Acquire) {
                        let want_hidden = hidden_c.load(Ordering::Acquire);
                        let want_custom_on = custom_enabled_c.load(Ordering::Acquire);
                        if state.pointer_inside && state.last_serial != 0 {
                            if want_hidden
                                && (!applied_hidden
                                    || last_hide_apply.elapsed() >= Duration::from_millis(50))
                            {
                                pointer.set_cursor(state.last_serial, None, 0, 0);
                                let _ = conn.flush();
                                applied_hidden = true;
                                applied_custom_on = false;
                                last_hide_apply = std::time::Instant::now();
                            } else if !want_hidden {
                                if applied_hidden {
                                    applied_hidden = false;
                                    applied_custom_gen = 0;
                                }
                                if want_custom_on {
                                    state.sync_custom_surface(&qh);
                                    if let Some(ref active) = state.active_cursor {
                                        if !applied_custom_on || applied_custom_gen != active.generation {
                                            pointer.set_cursor(
                                                state.last_serial,
                                                Some(&active.surface),
                                                active.hot_x,
                                                active.hot_y,
                                            );
                                            let _ = conn.flush();
                                            applied_custom_gen = active.generation;
                                            applied_custom_on = true;
                                        }
                                    } else {
                                        applied_custom_on = false;
                                        applied_custom_gen = 0;
                                    }
                                } else {
                                    applied_custom_on = false;
                                }
                            }
                        }
                        let _ = event_queue.dispatch_pending(&mut state);
                        let _ = conn.flush();
                        if let Some(guard) = event_queue.prepare_read() {
                            let fd = guard.connection_fd().as_raw_fd();
                            if poll_readable(fd, 15) {
                                let _ = guard.read();
                                let _ = event_queue.dispatch_pending(&mut state);
                            } else {
                                drop(guard);
                            }
                        } else {
                            thread::sleep(Duration::from_millis(2));
                        }
                    }
                    if let Some(old) = state.active_cursor.take() {
                        old._buffer.destroy();
                        old._pool.destroy();
                        old.surface.destroy();
                    }
                    if pointer.version() >= 3 {
                        pointer.release();
                    }
                    let _ = conn.flush();
                })
                .map_err(|e| format!("failed to spawn cursor hider thread: {e}"))?;

            Ok(Some(Self {
                hidden,
                custom_enabled,
                has_custom: Arc::new(AtomicBool::new(false)),
                shm_capable,
                custom_spec,
                next_gen: std::sync::atomic::AtomicU64::new(1),
                stop,
                handle: Some(handle),
            }))
        }

        pub fn set_hidden(&self, hidden: bool) {
            self.hidden.store(hidden, Ordering::Release);
        }

        pub fn set_custom_enabled(&self, enabled: bool) {
            self.custom_enabled.store(enabled, Ordering::Release);
        }

        pub fn has_custom_cursor(&self) -> bool {
            self.shm_capable && self.has_custom.load(Ordering::Acquire)
        }

        pub fn set_custom_cursor(
            &self,
            rgba: &[u8],
            width: u16,
            height: u16,
            hot_x: u16,
            hot_y: u16,
        ) -> bool {
            if !self.shm_capable || width == 0 || height == 0 {
                return false;
            }
            let expected = (width as usize) * (height as usize) * 4;
            if rgba.len() < expected {
                return false;
            }
            let argb = rgba_to_premul_argb8888(&rgba[..expected]);
            let generation = self.next_gen.fetch_add(1, Ordering::AcqRel);
            if let Ok(mut guard) = self.custom_spec.lock() {
                *guard = Some(CustomCursorSpec {
                    generation,
                    width: width as i32,
                    height: height as i32,
                    hot_x: hot_x as i32,
                    hot_y: hot_y as i32,
                    argb,
                });
                self.has_custom.store(true, Ordering::Release);
                return true;
            }
            false
        }

        pub fn clear_custom_cursor(&self) {
            self.has_custom.store(false, Ordering::Release);
            if let Ok(mut guard) = self.custom_spec.lock() {
                *guard = None;
            }
        }
    }

    impl Drop for WaylandCursorHider {
        fn drop(&mut self) {
            self.hidden.store(false, Ordering::Release);
            self.stop.store(true, Ordering::Release);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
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
        intercepted_tab: bool,
        intercepted_esc: bool,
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
                // Track intercepted Tab/Esc across key-up even if Alt was released first so keys never stick.
                if let Some(lock) = HOOK_CTX.get() {
                    if let Ok(mut guard) = lock.lock() {
                        if let Some(ctx) = guard.as_mut() {
                            let intercepted_scancode: Option<u32> = match kb.vk_code {
                                VK_LWIN => Some(0xDB), // 0x80 | 0x5B
                                VK_RWIN => Some(0xDC), // 0x80 | 0x5C
                                VK_TAB => {
                                    if is_down && alt_down {
                                        ctx.intercepted_tab = true;
                                        Some(0x0F)
                                    } else if is_up && ctx.intercepted_tab {
                                        ctx.intercepted_tab = false;
                                        Some(0x0F)
                                    } else {
                                        None
                                    }
                                }
                                VK_ESCAPE => {
                                    if is_down && alt_down {
                                        ctx.intercepted_esc = true;
                                        Some(0x01)
                                    } else if is_up && ctx.intercepted_esc {
                                        ctx.intercepted_esc = false;
                                        Some(0x01)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };

                            if let Some(scancode) = intercepted_scancode {
                                let _ = ctx.input_tx.send(InputEvent::Key {
                                    scancode,
                                    pressed: is_down,
                                });
                                return 1;
                            }
                        }
                    }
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
                    intercepted_tab: false,
                    intercepted_esc: false,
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

    const WM_INPUT: u32 = 0x00FF;
    const WM_QUIT: u32 = 0x0012;
    const RID_INPUT: u32 = 0x10000003;
    const RIDEV_INPUTSINK: u32 = 0x00000100;
    const RIM_TYPEMOUSE: u32 = 0;
    const MOUSE_MOVE_ABSOLUTE: u16 = 0x0001;
    const HID_USAGE_PAGE_GENERIC: u16 = 0x01;
    const HID_USAGE_GENERIC_MOUSE: u16 = 0x02;
    const HWND_MESSAGE: isize = -3;

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn ClipCursor(lp_rect: *const Rect) -> i32;
        fn GetClientRect(hwnd: *mut c_void, lp_rect: *mut Rect) -> i32;
        fn ClientToScreen(hwnd: *mut c_void, lp_point: *mut Point) -> i32;
        fn ShowCursor(b_show: i32) -> i32;
    }

    pub fn set_cursor_visible(visible: bool) {
        unsafe {
            ShowCursor(if visible { 1 } else { 0 });
        }
    }

    /// Confines the Windows cursor to the viewer window's client rectangle via `ClipCursor`,
    /// automatically releasing confinement (`ClipCursor(NULL)`) on drop.
    pub struct WindowsCursorClip;

    impl WindowsCursorClip {
        pub fn try_acquire<W: raw_window_handle::HasWindowHandle>(window: &W) -> Result<Self, String> {
            let wh = window
                .window_handle()
                .map_err(|e| format!("window_handle error: {e}"))?;
            let raw_window_handle::RawWindowHandle::Win32(win32) = wh.as_raw() else {
                return Err("not a Win32 window handle".into());
            };
            let hwnd = win32.hwnd.get() as *mut c_void;
            unsafe {
                let mut rc = Rect {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                };
                if GetClientRect(hwnd, &mut rc) == 0 {
                    return Err("GetClientRect failed".into());
                }
                let mut tl = Point {
                    x: rc.left,
                    y: rc.top,
                };
                let mut br = Point {
                    x: rc.right,
                    y: rc.bottom,
                };
                if ClientToScreen(hwnd, &mut tl) == 0 || ClientToScreen(hwnd, &mut br) == 0 {
                    return Err("ClientToScreen failed".into());
                }
                let screen_rc = Rect {
                    left: tl.x,
                    top: tl.y,
                    right: br.x,
                    bottom: br.y,
                };
                if ClipCursor(&screen_rc) == 0 {
                    return Err("ClipCursor failed".into());
                }
            }
            Ok(Self)
        }
    }

    impl Drop for WindowsCursorClip {
        fn drop(&mut self) {
            unsafe {
                ClipCursor(std::ptr::null());
            }
        }
    }

    #[repr(C)]
    struct RawInputDevice {
        usage_page: u16,
        usage: u16,
        flags: u32,
        hwnd_target: *mut c_void,
    }

    #[repr(C)]
    struct RawInputHeader {
        dw_type: u32,
        dw_size: u32,
        h_device: *mut c_void,
        w_param: usize,
    }

    #[repr(C)]
    struct RawMouse {
        us_flags: u16,
        _pad: u16,
        ul_buttons: u32,
        ul_raw_buttons: u32,
        l_last_x: i32,
        l_last_y: i32,
        ul_extra_information: u32,
    }

    #[repr(C)]
    struct RawInput {
        header: RawInputHeader,
        mouse: RawMouse,
    }

    #[repr(C)]
    struct Msg {
        hwnd: *mut c_void,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt_x: i32,
        pt_y: i32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            hwnd_parent: *mut c_void,
            h_menu: *mut c_void,
            h_instance: *mut c_void,
            lp_param: *mut c_void,
        ) -> *mut c_void;
        fn DestroyWindow(hwnd: *mut c_void) -> i32;
        fn RegisterRawInputDevices(
            p_raw_input_devices: *const RawInputDevice,
            ui_num_devices: u32,
            cb_size: u32,
        ) -> i32;
        fn GetRawInputData(
            h_raw_input: *mut c_void,
            ui_command: u32,
            p_data: *mut c_void,
            pcb_size: *mut u32,
            cb_size_header: u32,
        ) -> u32;
        fn GetMessageW(
            lp_msg: *mut Msg,
            hwnd: *mut c_void,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
        ) -> i32;
        fn PostMessageW(
            hwnd: *mut c_void,
            msg: u32,
            w_param: usize,
            l_param: isize,
        ) -> i32;
    }

    /// Background Windows RawInput mouse-delta listener for relative pointer mode.
    pub struct WindowsRawMouse {
        stop: Arc<std::sync::atomic::AtomicBool>,
        hwnd: usize,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl WindowsRawMouse {
        pub fn try_start(
            input_tx: Sender<InputEvent>,
            mouse_active: Arc<std::sync::atomic::AtomicBool>,
            relative_enabled: Arc<std::sync::atomic::AtomicBool>,
        ) -> Result<Self, String> {
            use std::sync::atomic::Ordering;
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stop_c = Arc::clone(&stop);
            let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<usize, String>>();

            let handle = std::thread::Builder::new()
                .name("infinigpu-win-rawmouse".into())
                .spawn(move || unsafe {
                    let class_name: Vec<u16> = "STATIC\0".encode_utf16().collect();
                    let hwnd = CreateWindowExW(
                        0,
                        class_name.as_ptr(),
                        std::ptr::null(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        HWND_MESSAGE as *mut c_void,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    );
                    if hwnd.is_null() {
                        let _ = ready_tx.send(Err("CreateWindowExW(HWND_MESSAGE) failed".into()));
                        return;
                    }
                    let rid = RawInputDevice {
                        usage_page: HID_USAGE_PAGE_GENERIC,
                        usage: HID_USAGE_GENERIC_MOUSE,
                        flags: RIDEV_INPUTSINK,
                        hwnd_target: hwnd,
                    };
                    if RegisterRawInputDevices(
                        &rid,
                        1,
                        std::mem::size_of::<RawInputDevice>() as u32,
                    ) == 0
                    {
                        DestroyWindow(hwnd);
                        let _ = ready_tx.send(Err("RegisterRawInputDevices failed".into()));
                        return;
                    }
                    let _ = ready_tx.send(Ok(hwnd as usize));

                    let mut msg: Msg = std::mem::zeroed();
                    while !stop_c.load(Ordering::Acquire)
                        && GetMessageW(&mut msg, hwnd, 0, 0) > 0
                    {
                        if msg.message == WM_INPUT
                            && mouse_active.load(Ordering::Acquire)
                            && relative_enabled.load(Ordering::Acquire)
                        {
                            let mut size = std::mem::size_of::<RawInput>() as u32;
                            let mut raw: RawInput = std::mem::zeroed();
                            let rc = GetRawInputData(
                                msg.l_param as *mut c_void,
                                RID_INPUT,
                                (&mut raw as *mut RawInput).cast(),
                                &mut size,
                                std::mem::size_of::<RawInputHeader>() as u32,
                            );
                            if rc != u32::MAX
                                && raw.header.dw_type == RIM_TYPEMOUSE
                                && (raw.mouse.us_flags & MOUSE_MOVE_ABSOLUTE) == 0
                                && (raw.mouse.l_last_x != 0 || raw.mouse.l_last_y != 0)
                            {
                                let _ = input_tx.send(InputEvent::MouseMove {
                                    x: raw.mouse.l_last_x,
                                    y: raw.mouse.l_last_y,
                                    absolute: false,
                                });
                            }
                        }
                    }
                    DestroyWindow(hwnd);
                })
                .map_err(|e| format!("failed to spawn raw mouse thread: {e}"))?;

            let hwnd = ready_rx
                .recv()
                .map_err(|_| "raw mouse thread exited early".to_string())??;

            Ok(Self {
                stop,
                hwnd,
                handle: Some(handle),
            })
        }
    }

    impl Drop for WindowsRawMouse {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::Release);
            if self.hwnd != 0 {
                unsafe {
                    PostMessageW(self.hwnd as *mut c_void, WM_QUIT, 0, 0);
                }
            }
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_grabber_initial_state_flags_and_idempotent_release() {
        assert!(!GRAB_RELEASE_HINT.is_empty());
        let mut g = KeyboardGrabber::new();
        assert!(!g.is_active());
        assert!(!g.is_mouse_active());
        assert!(!g.is_relative_mouse());
        assert!(!g.is_cursor_hidden());

        g.set_mouse_active(true);
        assert!(g.is_mouse_active());
        g.set_relative_mouse(true);
        assert!(g.is_relative_mouse());

        let (tx, _rx) = std::sync::mpsc::channel();
        g.set_input_tx(tx);

        // Releasing mouse handles resets mouse_active cleanly without touching any display
        g.release_mouse_handles();
        assert!(!g.is_mouse_active());
        g.release_mouse_handles(); // idempotent

        // Releasing grabber with None window is safe and idempotent
        g.release(None);
        assert!(!g.is_active());
        assert!(!g.is_cursor_hidden());
    }
}
