use log::debug;
use std::sync::Mutex;

const MAX_CLIPBOARD_BYTES: usize = 1024 * 1024; // 1 MiB

/// Cross-platform bidirectional clipboard bridge backed by `arboard`
/// (Wayland/X11 on Linux, Win32 on Windows, NSPasteboard on macOS).
/// Tracks `last_text` to prevent host<->guest echo loops.
pub struct ClipboardSync {
    inner: Mutex<ClipboardState>,
}

struct ClipboardState {
    board: Option<arboard::Clipboard>,
    init_attempted: bool,
    last_text: Option<String>,
}

impl ClipboardState {
    fn ensure_board(&mut self) -> Option<&mut arboard::Clipboard> {
        if !self.init_attempted {
            self.init_attempted = true;
            match arboard::Clipboard::new() {
                Ok(cb) => self.board = Some(cb),
                Err(e) => debug!("InfiniGPU clipboard unavailable (non-fatal): {e}"),
            }
        }
        self.board.as_mut()
    }
}

impl ClipboardSync {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(ClipboardState {
                board: None,
                init_attempted: false,
                last_text: None,
            }),
        }
    }

    /// Reads the local host clipboard and returns `Some(text)` if it changed
    /// since the last sync (Host -> VM).
    pub fn poll_host_change(&self) -> Option<String> {
        let mut st = self.inner.lock().ok()?;
        let board = st.ensure_board()?;
        let text = match board.get_text() {
            Ok(t) => t,
            Err(_) => return None,
        };
        if text.is_empty() || text.len() > MAX_CLIPBOARD_BYTES {
            return None;
        }
        if st.last_text.as_deref() == Some(text.as_str()) {
            return None;
        }
        st.last_text = Some(text.clone());
        Some(text)
    }

    /// Applies text copied inside the guest VM to the local host clipboard (VM -> Host).
    pub fn apply_from_guest(&self, text: String) {
        if text.len() > MAX_CLIPBOARD_BYTES {
            return;
        }
        if let Ok(mut st) = self.inner.lock() {
            if st.last_text.as_deref() == Some(text.as_str()) {
                return;
            }
            st.last_text = Some(text.clone());
            if let Some(board) = st.ensure_board() {
                if let Err(e) = board.set_text(text) {
                    debug!("InfiniGPU clipboard set_text failed: {e}");
                }
            }
        }
    }
}
