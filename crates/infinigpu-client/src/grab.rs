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
    use std::os::fd::AsRawFd;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::Sender;
    use std::sync::Arc;
    use std::thread::{self, JoinHandle};
    use std::time::Duration;
    use wayland_backend::client::ObjectId;
    use wayland_backend::sys::client::Backend;
    use wayland_client::protocol::{
        wl_pointer::WlPointer, wl_registry, wl_seat::WlSeat, wl_surface::WlSurface,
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

    extern "C" {
        fn poll(fds: *mut PollFd, nfds: std::ffi::c_ulong, timeout: std::ffi::c_int) -> std::ffi::c_int;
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

    struct CursorHideState {
        seat: Option<WlSeat>,
        hidden: Arc<AtomicBool>,
        last_serial: u32,
        pointer_inside: bool,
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
                }
            }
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
            _: &QueueHandle<Self>,
        ) {
            use wayland_client::protocol::wl_pointer::Event;
            match event {
                Event::Enter { serial, .. } => {
                    state.last_serial = serial;
                    state.pointer_inside = true;
                    if state.hidden.load(Ordering::Acquire) {
                        pointer.set_cursor(serial, None, 0, 0);
                        let _ = conn.flush();
                    }
                }
                Event::Button { serial, .. } => {
                    state.last_serial = serial;
                    state.pointer_inside = true;
                    if state.hidden.load(Ordering::Acquire) {
                        pointer.set_cursor(serial, None, 0, 0);
                        let _ = conn.flush();
                    }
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

    /// Lightweight Wayland cursor hider using `wl_pointer::set_cursor(serial, None, 0, 0)`.
    pub struct WaylandCursorHider {
        hidden: Arc<AtomicBool>,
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
            let mut state = CursorHideState {
                seat: None,
                hidden: Arc::clone(&hidden),
                last_serial: 0,
                pointer_inside: false,
            };
            event_queue
                .roundtrip(&mut state)
                .map_err(|e| format!("wayland roundtrip failed: {e}"))?;
            let Some(seat) = state.seat.take() else {
                return Ok(None);
            };
            let pointer = seat.get_pointer(&qh, ());
            let _ = conn.flush();

            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop);
            let hidden_c = Arc::clone(&hidden);
            let handle = thread::Builder::new()
                .name("infinigpu-wl-cursor".into())
                .spawn(move || {
                    let _keep_registry = _registry;
                    let _keep_seat = seat;
                    let mut applied_hidden = false;
                    let mut last_hide_apply = std::time::Instant::now() - Duration::from_secs(1);
                    while !stop_c.load(Ordering::Acquire) {
                        let want_hidden = hidden_c.load(Ordering::Acquire);
                        if state.pointer_inside && state.last_serial != 0 {
                            if want_hidden
                                && (!applied_hidden
                                    || last_hide_apply.elapsed() >= Duration::from_millis(50))
                            {
                                pointer.set_cursor(state.last_serial, None, 0, 0);
                                let _ = conn.flush();
                                applied_hidden = true;
                                last_hide_apply = std::time::Instant::now();
                            } else if !want_hidden && applied_hidden {
                                applied_hidden = false;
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
                    if pointer.version() >= 3 {
                        pointer.release();
                    }
                    let _ = conn.flush();
                })
                .map_err(|e| format!("failed to spawn cursor hider thread: {e}"))?;

            Ok(Some(Self {
                hidden,
                stop,
                handle: Some(handle),
            }))
        }

        pub fn set_hidden(&self, hidden: bool) {
            self.hidden.store(hidden, Ordering::Release);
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
