//! Persistent local client configuration (`~/.config/infinigpu/client.json`
//! or `%APPDATA%\infinigpu\client.json`).
//!
//! Never stores plaintext passwords or session tickets.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

pub const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:4000";
pub const DEFAULT_TOOLBAR_SHORTCUT: &str = "Ctrl+Alt+T";

const MIN_SAVED_WIDTH: u16 = 320;
const MAX_SAVED_WIDTH: u16 = 7680;
const MIN_SAVED_HEIGHT: u16 = 240;
const MAX_SAVED_HEIGHT: u16 = 4320;
const MIN_WINDOW_WIDTH: u16 = 640;
const MIN_WINDOW_HEIGHT: u16 = 360;

static CONFIG_IO_LOCK: Mutex<()> = Mutex::new(());

fn sanitize_even_dim(val: u16, min: u16, max: u16) -> u16 {
    (val.clamp(min, max)) & !1
}

/// Persisted display resolution preference for the InfiniGPU viewer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SavedDisplayResolution {
    #[default]
    Auto,
    Fixed {
        width: u16,
        height: u16,
    },
}

impl SavedDisplayResolution {
    pub fn sanitized(self) -> Self {
        match self {
            Self::Auto => Self::Auto,
            Self::Fixed { width, height } => Self::Fixed {
                width: sanitize_even_dim(width, MIN_SAVED_WIDTH, MAX_SAVED_WIDTH),
                height: sanitize_even_dim(height, MIN_SAVED_HEIGHT, MAX_SAVED_HEIGHT),
            },
        }
    }

    pub fn fixed_dimensions(self) -> Option<(u16, u16)> {
        match self.sanitized() {
            Self::Auto => None,
            Self::Fixed { width, height } => Some((width, height)),
        }
    }
}

fn default_server_url() -> String {
    DEFAULT_SERVER_URL.to_string()
}

fn default_toolbar_shortcut() -> String {
    DEFAULT_TOOLBAR_SHORTCUT.to_string()
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedClientConfig {
    #[serde(default = "default_server_url")]
    pub server_url: String,
    #[serde(default)]
    pub email: String,
    #[serde(default)]
    pub toolbar_pinned: bool,
    #[serde(default = "default_toolbar_shortcut")]
    pub toolbar_shortcut: String,
    #[serde(default = "default_true")]
    pub auto_check_updates: bool,
    #[serde(default)]
    pub display_resolution: SavedDisplayResolution,
    #[serde(default)]
    pub vm_resolutions: HashMap<String, SavedDisplayResolution>,
    #[serde(default)]
    pub window_width: Option<u16>,
    #[serde(default)]
    pub window_height: Option<u16>,
}

impl Default for SavedClientConfig {
    fn default() -> Self {
        Self {
            server_url: DEFAULT_SERVER_URL.to_string(),
            email: String::new(),
            toolbar_pinned: false,
            toolbar_shortcut: DEFAULT_TOOLBAR_SHORTCUT.to_string(),
            auto_check_updates: true,
            display_resolution: SavedDisplayResolution::Auto,
            vm_resolutions: HashMap::new(),
            window_width: None,
            window_height: None,
        }
    }
}

impl SavedClientConfig {
    /// Resolves the remembered display resolution for `vm_id`, falling back to
    /// the global `display_resolution` preference when the VM has no entry yet.
    pub fn resolved_display_resolution(&self, vm_id: &str) -> SavedDisplayResolution {
        if !vm_id.is_empty() {
            if let Some(&res) = self.vm_resolutions.get(vm_id) {
                return res.sanitized();
            }
        }
        self.display_resolution.sanitized()
    }

    /// Updates both the global default resolution and the per-VM override (if `vm_id` is non-empty).
    pub fn set_display_resolution(&mut self, vm_id: &str, res: SavedDisplayResolution) {
        let clean = res.sanitized();
        self.display_resolution = clean;
        if !vm_id.is_empty() {
            self.vm_resolutions.insert(vm_id.to_string(), clean);
        }
    }

    /// Returns the remembered non-fullscreen viewer window size, if valid.
    pub fn saved_window_size(&self) -> Option<(u16, u16)> {
        let (w, h) = (self.window_width?, self.window_height?);
        if w < MIN_WINDOW_WIDTH || h < MIN_WINDOW_HEIGHT {
            return None;
        }
        Some((
            sanitize_even_dim(w, MIN_WINDOW_WIDTH, MAX_SAVED_WIDTH),
            sanitize_even_dim(h, MIN_WINDOW_HEIGHT, MAX_SAVED_HEIGHT),
        ))
    }

    /// Stores the non-fullscreen viewer window size (even pixels, clamped to sane bounds).
    pub fn set_window_size(&mut self, width: u16, height: u16) {
        if width < MIN_WINDOW_WIDTH || height < MIN_WINDOW_HEIGHT {
            return;
        }
        self.window_width = Some(sanitize_even_dim(width, MIN_WINDOW_WIDTH, MAX_SAVED_WIDTH));
        self.window_height = Some(sanitize_even_dim(
            height,
            MIN_WINDOW_HEIGHT,
            MAX_SAVED_HEIGHT,
        ));
    }
}

pub fn config_file_path() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            return Some(PathBuf::from(appdata).join("infinigpu").join("client.json"));
        }
        std::env::var("USERPROFILE").ok().map(|home| {
            PathBuf::from(home)
                .join(".config")
                .join("infinigpu")
                .join("client.json")
        })
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return Some(PathBuf::from(xdg).join("infinigpu").join("client.json"));
            }
        }
        std::env::var("HOME").ok().map(|home| {
            PathBuf::from(home)
                .join(".config")
                .join("infinigpu")
                .join("client.json")
        })
    }
}

fn load_saved_config_unlocked() -> SavedClientConfig {
    let Some(path) = config_file_path() else {
        return SavedClientConfig::default();
    };
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return SavedClientConfig::default();
    };
    let mut cfg: SavedClientConfig = serde_json::from_str(&raw).unwrap_or_default();
    if cfg.server_url.trim().is_empty() {
        cfg.server_url = DEFAULT_SERVER_URL.to_string();
    }
    if cfg.toolbar_shortcut.trim().is_empty() {
        cfg.toolbar_shortcut = DEFAULT_TOOLBAR_SHORTCUT.to_string();
    }
    cfg
}

fn save_client_config_unlocked(cfg: &SavedClientConfig) {
    let Some(path) = config_file_path() else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json_str) = serde_json::to_string_pretty(cfg) {
        let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
        if std::fs::write(&tmp_path, &json_str).is_ok() {
            if std::fs::rename(&tmp_path, &path).is_err() {
                let _ = std::fs::remove_file(&tmp_path);
                let _ = std::fs::write(&path, &json_str);
            }
        } else {
            let _ = std::fs::write(&path, &json_str);
        }
    }
}

pub fn load_saved_config() -> SavedClientConfig {
    let _guard = CONFIG_IO_LOCK.lock().ok();
    load_saved_config_unlocked()
}

pub fn save_client_config(cfg: &SavedClientConfig) {
    let _guard = CONFIG_IO_LOCK.lock().ok();
    save_client_config_unlocked(cfg);
}

/// Atomically loads, mutates, and persists `SavedClientConfig` under an internal lock
/// so concurrent background saves (toolbar pin, resolution change, window resize) never
/// clobber each other.
pub fn update_saved_config<F: FnOnce(&mut SavedClientConfig)>(mutate: F) {
    let _guard = CONFIG_IO_LOCK.lock().ok();
    let mut cfg = load_saved_config_unlocked();
    mutate(&mut cfg);
    save_client_config_unlocked(&cfg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_display_resolution_roundtrips_and_defaults_to_auto() {
        let legacy = r#"{
            "server_url": "http://127.0.0.1:4000",
            "email": "admin@infinibay.com",
            "toolbar_pinned": true
        }"#;
        let parsed: SavedClientConfig = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.display_resolution, SavedDisplayResolution::Auto);
        assert!(parsed.vm_resolutions.is_empty());
        assert_eq!(parsed.saved_window_size(), None);
        assert_eq!(
            parsed.resolved_display_resolution("vm-1"),
            SavedDisplayResolution::Auto
        );

        let mut cfg = parsed;
        cfg.set_display_resolution(
            "vm-1",
            SavedDisplayResolution::Fixed {
                width: 1920,
                height: 1080,
            },
        );
        cfg.set_window_size(1921, 1081);

        let json = serde_json::to_string_pretty(&cfg).unwrap();
        let reloaded: SavedClientConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(
            reloaded.resolved_display_resolution("vm-1"),
            SavedDisplayResolution::Fixed {
                width: 1920,
                height: 1080
            }
        );
        // Unseen VM inherits last global preference.
        assert_eq!(
            reloaded.resolved_display_resolution("vm-2"),
            SavedDisplayResolution::Fixed {
                width: 1920,
                height: 1080
            }
        );
        // Odd window dimensions are clamped to even values.
        assert_eq!(reloaded.saved_window_size(), Some((1920, 1080)));
    }

    #[test]
    fn per_vm_auto_overrides_global_fixed() {
        let mut cfg = SavedClientConfig::default();
        cfg.set_display_resolution(
            "vm-a",
            SavedDisplayResolution::Fixed {
                width: 2560,
                height: 1440,
            },
        );
        cfg.set_display_resolution("vm-b", SavedDisplayResolution::Auto);

        assert_eq!(
            cfg.resolved_display_resolution("vm-a"),
            SavedDisplayResolution::Fixed {
                width: 2560,
                height: 1440
            }
        );
        assert_eq!(
            cfg.resolved_display_resolution("vm-b"),
            SavedDisplayResolution::Auto
        );
    }

    #[test]
    fn sanitization_clamps_bounds_and_ignores_tiny_window_sizes() {
        assert_eq!(
            SavedDisplayResolution::Fixed {
                width: 100,
                height: 100
            }
            .fixed_dimensions(),
            Some((MIN_SAVED_WIDTH, MIN_SAVED_HEIGHT))
        );
        assert_eq!(
            SavedDisplayResolution::Fixed {
                width: 9999,
                height: 9999
            }
            .fixed_dimensions(),
            Some((MAX_SAVED_WIDTH, MAX_SAVED_HEIGHT))
        );
        assert_eq!(SavedDisplayResolution::Auto.fixed_dimensions(), None);

        let mut cfg = SavedClientConfig::default();
        // Tiny window sizes below MIN_WINDOW_* are ignored
        cfg.set_window_size(320, 200);
        assert_eq!(cfg.saved_window_size(), None);
        cfg.window_width = Some(100);
        cfg.window_height = Some(100);
        assert_eq!(cfg.saved_window_size(), None);

        // Empty vm_id updates global only without inserting "" key
        cfg.set_display_resolution(
            "",
            SavedDisplayResolution::Fixed {
                width: 1281,
                height: 721,
            },
        );
        assert!(cfg.vm_resolutions.is_empty());
        assert_eq!(
            cfg.display_resolution,
            SavedDisplayResolution::Fixed {
                width: 1280,
                height: 720
            }
        );
    }
}
