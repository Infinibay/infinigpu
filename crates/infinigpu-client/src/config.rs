//! Persistent local client configuration (`~/.config/infinigpu/client.json`
//! or `%APPDATA%\infinigpu\client.json`).
//!
//! Never stores plaintext passwords or session tickets.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:4000";
pub const DEFAULT_TOOLBAR_SHORTCUT: &str = "Ctrl+Alt+T";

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
}

impl Default for SavedClientConfig {
    fn default() -> Self {
        Self {
            server_url: DEFAULT_SERVER_URL.to_string(),
            email: String::new(),
            toolbar_pinned: false,
            toolbar_shortcut: DEFAULT_TOOLBAR_SHORTCUT.to_string(),
            auto_check_updates: true,
        }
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

pub fn load_saved_config() -> SavedClientConfig {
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

pub fn save_client_config(cfg: &SavedClientConfig) {
    let Some(path) = config_file_path() else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json_str) = serde_json::to_string_pretty(cfg) {
        let _ = std::fs::write(path, json_str);
    }
}
