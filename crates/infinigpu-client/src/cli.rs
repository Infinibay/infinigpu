use crate::usb::parse_vid_pid;
use clap::{Parser, ValueEnum};
use infinigpu_proto::{
    is_loopback_host, parse_connection_uri, redact_uri, sanitize_display_name, ConnectionFile,
    VideoCodec,
};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 9443;
pub const DEFAULT_VM_ID: &str = "vm-01";
pub const DEFAULT_HEADLESS_FRAMES: u64 = 60;

#[derive(Debug, Error)]
pub enum CliError {
    #[error("invalid connection URI: {0}")]
    InvalidUri(String),
    #[error("invalid --usb device specification: {0}")]
    InvalidUsbDevice(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CodecArg {
    H264,
    Hevc,
    Av1,
    Raw,
}

impl From<CodecArg> for VideoCodec {
    fn from(value: CodecArg) -> Self {
        match value {
            CodecArg::H264 => VideoCodec::H264,
            CodecArg::Hevc => VideoCodec::Hevc,
            CodecArg::Av1 => VideoCodec::Av1,
            CodecArg::Raw => VideoCodec::RawBgra,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "infinigpu-client",
    version,
    about = "Infinibay Client (powered by InfiniGPU) — remote GPU streaming and Vulkan compute verification client"
)]
pub struct CliArgs {
    /// Optional positional URI (`infinibay://connect?...` or `infinigpu://...`) or `.infinibay` file path
    #[arg(value_name = "URI_OR_FILE")]
    pub positional_uri: Option<String>,

    /// Connection URI (`infinibay://connect?...` or legacy `infinigpu://...`)
    #[arg(long)]
    pub uri: Option<String>,

    /// Path to a `.infinibay` JSON connection file
    #[arg(long, value_name = "PATH")]
    pub file: Option<PathBuf>,

    /// Remote infinigpu-host hostname or IP address
    #[arg(long)]
    pub host: Option<String>,

    /// Remote infinigpu-host TCP port
    #[arg(long)]
    pub port: Option<u16>,

    /// Signed authentication ticket
    #[arg(long)]
    pub ticket: Option<String>,

    /// Target VM identifier
    #[arg(long)]
    pub vm_id: Option<String>,

    /// Open the native Login & VM Picker launcher UI
    #[arg(long)]
    pub launcher: bool,

    /// Preferred GPU index on the remote host
    #[arg(long, value_name = "INDEX")]
    pub gpu: Option<u32>,

    /// Preferred video codec (h264, hevc, av1, raw)
    #[arg(long, value_enum)]
    pub codec: Option<CodecArg>,

    /// Requested stream width in pixels
    #[arg(long)]
    pub width: Option<u16>,

    /// Requested stream height in pixels
    #[arg(long)]
    pub height: Option<u16>,

    /// Requested stream frames per second
    #[arg(long)]
    pub fps: Option<u16>,

    /// Run without opening a native GUI window (headless verification/benchmark mode)
    #[arg(long)]
    pub headless: bool,

    /// Maximum number of video frames to receive before exiting (default: 60 in --headless mode)
    #[arg(long, value_name = "N")]
    pub frames: Option<u64>,

    /// Execute remote Vulkan compute verification RPC sequence (Enumerate -> CreateContext -> RunComputeVerify -> DestroyContext)
    #[arg(long)]
    pub verify_compute: bool,

    /// Print machine-readable JSON summary on exit
    #[arg(long)]
    pub json: bool,

    /// Disable automatic reconnection on transient disconnects
    #[arg(long)]
    pub no_reconnect: bool,

    /// Interval between Ping probes in milliseconds
    #[arg(long, default_value_t = 1000)]
    pub ping_interval_ms: u64,

    /// Overall timeout in seconds for headless mode (0 = no timeout)
    #[arg(long, default_value_t = 30)]
    pub timeout_secs: u64,

    /// Guaranteed minimum VRAM in MiB for elastic ballooning
    #[arg(long)]
    pub vram_min_mb: Option<u64>,

    /// Maximum burst VRAM in MiB for elastic ballooning
    #[arg(long)]
    pub vram_max_mb: Option<u64>,

    /// List connected USB devices (VID:PID, manufacturer/product, class) and exit
    #[arg(long)]
    pub list_usb: bool,

    /// Redirect a local USB device (VID:PID hex, e.g. 045e:02ea) on connect (repeatable, max 4)
    #[arg(long = "usb", value_name = "VID:PID")]
    pub usb_devices: Vec<String>,

    /// Upload a local file or folder into /mnt/client-share/ on connect (repeatable)
    #[arg(long = "upload", value_name = "PATH")]
    pub upload_paths: Vec<PathBuf>,

    /// Continuously sync a local directory into /mnt/client-share/shared/ in the VM
    #[arg(long = "share-dir", value_name = "DIR")]
    pub share_dir: Option<PathBuf>,

    /// Enable microphone forwarding on connect (toggle at runtime with Ctrl+Shift+M)
    #[arg(long)]
    pub mic: bool,

    /// Allow plaintext TCP connections (loopback only, for local development/testing)
    #[arg(long)]
    pub insecure_allow_plaintext: bool,
}

#[derive(Clone)]
pub struct ClientConfig {
    pub host: String,
    pub port: u16,
    pub ticket: String,
    pub vm_id: String,
    pub vm_name: Option<String>,
    pub allow_plaintext: bool,
    pub initial_server_url: Option<String>,
    /// GraphQL bearer token used only for Infinibay API power controls (never sent to `infinigpu-host`).
    pub api_auth_token: Option<String>,
    /// Opaque host reconnect token populated exclusively from `AuthAck.session_token`.
    pub reconnect_token: Option<String>,
    pub preferred_gpu: Option<u32>,
    pub preferred_codec: Option<VideoCodec>,
    pub width: Option<u16>,
    pub height: Option<u16>,
    pub fps: Option<u16>,
    pub vram_min_mb: Option<u64>,
    pub vram_max_mb: Option<u64>,
    pub headless: bool,
    pub target_frames: Option<u64>,
    pub verify_compute: bool,
    pub json_output: bool,
    pub auto_reconnect: bool,
    pub ping_interval_ms: u64,
    pub timeout_secs: u64,
    pub launch_picker: bool,
    pub usb_devices: Vec<(u16, u16)>,
    pub upload_paths: Vec<PathBuf>,
    pub share_dir: Option<PathBuf>,
    pub mic_enabled: bool,
}

impl ClientConfig {
    pub fn from_args(args: CliArgs) -> Result<Self, CliError> {
        let positional_file: Option<PathBuf> = args.positional_uri.as_deref().and_then(|s| {
            if let Some(decoded) = decode_file_uri_path(s) {
                if decoded
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("infinibay"))
                {
                    return Some(decoded);
                }
            }
            if !s.contains("://") && s.to_ascii_lowercase().ends_with(".infinibay") {
                Some(PathBuf::from(s))
            } else {
                None
            }
        });
        let positional_is_file = positional_file.is_some();

        let file_path: Option<PathBuf> = args.file.clone().or(positional_file);

        let raw_uri = args.uri.as_deref().or(if positional_is_file {
            None
        } else {
            args.positional_uri.as_deref()
        });

        let mut uri_host: Option<String> = None;
        let mut uri_port: Option<u16> = None;
        let mut uri_ticket: Option<String> = None;
        let mut uri_vm_id: Option<String> = None;
        let mut vm_name: Option<String> = None;
        let mut initial_server_url: Option<String> = None;
        let mut api_auth_token: Option<String> = None;
        let mut file_wants_launcher = false;
        let mut file_allow_plaintext = false;

        if let Some(ref path) = file_path {
            let cf = load_connection_file(path)?;
            if cf.ticket.is_empty() && cf.server_url.as_deref().is_some_and(|s| !s.is_empty()) {
                file_wants_launcher = true;
                initial_server_url = cf.server_url;
            } else {
                uri_host = Some(cf.host.clone());
                uri_port = Some(cf.port);
                if !cf.ticket.is_empty() {
                    uri_ticket = Some(cf.ticket);
                }
                if !cf.vm_id.is_empty() {
                    uri_vm_id = Some(cf.vm_id);
                }
                vm_name = cf.vm_name.map(|n| sanitize_display_name(&n)).filter(|n| !n.is_empty());
                if cf.server_url.as_deref().is_some_and(|s| !s.is_empty()) {
                    initial_server_url = cf.server_url;
                }
                if cf.auth_token.as_deref().is_some_and(|s| !s.is_empty()) {
                    api_auth_token = cf.auth_token;
                }
                if !cf.tls {
                    if !is_loopback_host(&cf.host) {
                        return Err(CliError::InvalidUri(
                            "plaintext (.infinibay tls=false) is only allowed for loopback hosts"
                                .into(),
                        ));
                    }
                    file_allow_plaintext = true;
                }
            }
            if cf.delete_after_open && !file_wants_launcher {
                let _ = std::fs::remove_file(path);
            }
        } else if let Some(u) = raw_uri {
            log::debug!("Parsing connection URI: {}", redact_uri(u));
            let parsed =
                parse_connection_uri(u).map_err(|e| CliError::InvalidUri(e.to_string()))?;
            if parsed.tls == Some(false) {
                if !is_loopback_host(&parsed.host) {
                    return Err(CliError::InvalidUri(
                        "plaintext (tls=0) is only allowed for loopback hosts".into(),
                    ));
                }
                file_allow_plaintext = true;
            }
            uri_host = Some(parsed.host);
            uri_port = Some(parsed.port);
            if !parsed.ticket.is_empty() {
                uri_ticket = Some(parsed.ticket);
            }
            uri_vm_id = parsed.vm_id;
            vm_name = parsed.name;
            if parsed.api_url.as_deref().is_some_and(|s| !s.is_empty()) {
                initial_server_url = parsed.api_url;
            }
            if parsed.auth_token.as_deref().is_some_and(|s| !s.is_empty()) {
                api_auth_token = parsed.auth_token;
            }
        }

        let launch_picker = !args.headless
            && (args.launcher
                || file_wants_launcher
                || (args.positional_uri.is_none()
                    && args.uri.is_none()
                    && args.file.is_none()
                    && args.vm_id.is_none()
                    && args.ticket.is_none()
                    && args.host.is_none()));

        let host = args
            .host
            .or(uri_host)
            .unwrap_or_else(|| DEFAULT_HOST.to_string());
        let port = args.port.or(uri_port).unwrap_or(DEFAULT_PORT);
        let ticket = args.ticket.or(uri_ticket).unwrap_or_default();

        let allow_plaintext = args.insecure_allow_plaintext || file_allow_plaintext;
        if allow_plaintext && !is_loopback_host(&host) {
            return Err(CliError::InvalidUri(
                "--insecure-allow-plaintext is only permitted for loopback hosts (127.0.0.1/::1/localhost)"
                    .into(),
            ));
        }

        let vm_id = match args.vm_id {
            Some(id) => id,
            None => {
                let from_ticket = ticket.rsplitn(3, '.').nth(2).filter(|s| !s.is_empty());
                match uri_vm_id.as_deref() {
                    Some(seg) if seg == ticket && from_ticket.is_some() => {
                        from_ticket.unwrap().to_string()
                    }
                    Some(seg) if !seg.is_empty() => seg.to_string(),
                    _ => from_ticket.unwrap_or(DEFAULT_VM_ID).to_string(),
                }
            }
        };

        let target_frames = match args.frames {
            Some(n) => Some(n),
            None if args.headless => Some(DEFAULT_HEADLESS_FRAMES),
            None => None,
        };

        let mut usb_devices = Vec::with_capacity(args.usb_devices.len());
        for raw in &args.usb_devices {
            let pair = parse_vid_pid(raw).map_err(CliError::InvalidUsbDevice)?;
            usb_devices.push(pair);
        }

        // Disable auto-reconnect when --no-reconnect or --headless is set.
        let auto_reconnect = !args.no_reconnect && !args.headless;

        Ok(Self {
            host,
            port,
            ticket,
            vm_id,
            vm_name,
            allow_plaintext,
            initial_server_url,
            api_auth_token,
            reconnect_token: None,
            preferred_gpu: args.gpu,
            preferred_codec: args.codec.map(VideoCodec::from),
            width: args.width,
            height: args.height,
            fps: args.fps,
            vram_min_mb: args.vram_min_mb,
            vram_max_mb: args.vram_max_mb,
            headless: args.headless,
            target_frames,
            verify_compute: args.verify_compute,
            json_output: args.json,
            auto_reconnect,
            ping_interval_ms: args.ping_interval_ms.max(50),
            timeout_secs: args.timeout_secs,
            launch_picker,
            usb_devices,
            upload_paths: args.upload_paths,
            share_dir: args.share_dir,
            mic_enabled: args.mic,
        })
    }

    pub fn endpoint(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

impl std::fmt::Debug for ClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("ticket", &if self.ticket.is_empty() { "" } else { "[REDACTED]" })
            .field("vm_id", &self.vm_id)
            .field("vm_name", &self.vm_name)
            .field("allow_plaintext", &self.allow_plaintext)
            .field("initial_server_url", &self.initial_server_url)
            .field(
                "api_auth_token",
                &self.api_auth_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "reconnect_token",
                &self.reconnect_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("headless", &self.headless)
            .field("launch_picker", &self.launch_picker)
            .finish()
    }
}

/// Loads and validates a `.infinibay` connection file (capped at 64 KiB).
fn load_connection_file(path: &Path) -> Result<ConnectionFile, CliError> {
    const MAX_CONNECTION_FILE_BYTES: u64 = 64 * 1024;
    let meta = std::fs::metadata(path)
        .map_err(|e| CliError::InvalidUri(format!("failed to stat '{}': {e}", path.display())))?;
    if meta.len() > MAX_CONNECTION_FILE_BYTES {
        return Err(CliError::InvalidUri(format!(
            ".infinibay file exceeds maximum size of {MAX_CONNECTION_FILE_BYTES} bytes"
        )));
    }
    let raw = std::fs::read_to_string(path)
        .map_err(|e| CliError::InvalidUri(format!("failed to read '{}': {e}", path.display())))?;
    let cf: ConnectionFile = serde_json::from_str(&raw)
        .map_err(|e| CliError::InvalidUri(format!("invalid .infinibay JSON: {e}")))?;
    cf.validate()
        .map_err(|e| CliError::InvalidUri(e.to_string()))?;
    Ok(cf)
}

fn decode_file_uri_path(raw: &str) -> Option<PathBuf> {
    decode_file_uri_path_for_os(raw, cfg!(target_os = "windows"))
}

pub(crate) fn decode_file_uri_path_for_os(raw: &str, is_windows: bool) -> Option<PathBuf> {
    let head = raw.get(..7)?;
    if !head.eq_ignore_ascii_case("file://") {
        return None;
    }
    let rest = &raw[7..];
    // Strip optional `localhost` authority (`file://localhost/path` -> `/path`).
    let path_enc = rest
        .get(..9)
        .filter(|h| h.eq_ignore_ascii_case("localhost"))
        .map(|_| &rest[9..])
        .unwrap_or(rest);
    if !path_enc.starts_with('/') {
        return None;
    }
    let bytes = path_enc.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((hi << 4) | lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    let decoded = String::from_utf8(out).ok()?;
    let final_path = if is_windows {
        let b = decoded.as_bytes();
        if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
            decoded[1..].to_string()
        } else {
            decoded
        }
    } else {
        decoded
    };
    Some(PathBuf::from(final_path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_uri_and_overrides() {
        let args = CliArgs::parse_from([
            "infinigpu-client",
            "infinigpu://my-ticket@10.20.30.40:9555/vm-gpu-2",
            "--headless",
            "--codec",
            "hevc",
            "--verify-compute",
            "--json",
        ]);
        let cfg = ClientConfig::from_args(args).unwrap();
        assert_eq!(cfg.host, "10.20.30.40");
        assert_eq!(cfg.port, 9555);
        assert_eq!(cfg.ticket, "my-ticket");
        assert_eq!(cfg.vm_id, "vm-gpu-2");
        assert_eq!(cfg.preferred_codec, Some(VideoCodec::Hevc));
        assert!(cfg.headless);
        assert_eq!(cfg.target_frames, Some(DEFAULT_HEADLESS_FRAMES));
        assert!(cfg.verify_compute);
        assert!(cfg.json_output);
        assert!(!cfg.auto_reconnect);
    }

    #[test]
    fn explicit_flags_override_uri() {
        let args = CliArgs::parse_from([
            "infinigpu-client",
            "--uri",
            "infinigpu://uri-tok@10.0.0.1:9443",
            "--host",
            "192.168.1.50",
            "--port",
            "9999",
            "--ticket",
            "flag-tok",
            "--frames",
            "120",
        ]);
        let cfg = ClientConfig::from_args(args).unwrap();
        assert_eq!(cfg.host, "192.168.1.50");
        assert_eq!(cfg.port, 9999);
        assert_eq!(cfg.ticket, "flag-tok");
        assert_eq!(cfg.target_frames, Some(120));
        assert!(cfg.auto_reconnect);
    }

    #[test]
    fn default_values() {
        let args = CliArgs::parse_from(["infinigpu-client"]);
        let cfg = ClientConfig::from_args(args).unwrap();
        assert_eq!(cfg.host, DEFAULT_HOST);
        assert_eq!(cfg.port, DEFAULT_PORT);
        assert_eq!(cfg.vm_id, DEFAULT_VM_ID);
        assert!(!cfg.headless);
        assert_eq!(cfg.target_frames, None);
        assert!(cfg.auto_reconnect);
        assert!(cfg.launch_picker);
    }

    #[test]
    fn launcher_mode_flags() {
        let with_launcher = ClientConfig::from_args(CliArgs::parse_from([
            "infinigpu-client",
            "--launcher",
        ]))
        .unwrap();
        assert!(with_launcher.launch_picker);

        let with_host = ClientConfig::from_args(CliArgs::parse_from([
            "infinigpu-client",
            "--host",
            "10.0.0.1",
        ]))
        .unwrap();
        assert!(!with_host.launch_picker);

        let with_headless = ClientConfig::from_args(CliArgs::parse_from([
            "infinigpu-client",
            "--headless",
        ]))
        .unwrap();
        assert!(!with_headless.launch_picker);
    }

    #[test]
    fn parses_usb_upload_share_and_mic_flags() {
        let args = CliArgs::parse_from([
            "infinigpu-client",
            "--host",
            "10.0.0.5",
            "--usb",
            "045e:02ea",
            "--usb",
            "046d:c52b",
            "--upload",
            "/tmp/a.txt",
            "--upload",
            "/tmp/dir",
            "--share-dir",
            "/tmp/shared",
            "--mic",
        ]);
        let cfg = ClientConfig::from_args(args).unwrap();
        assert_eq!(cfg.usb_devices, vec![(0x045e, 0x02ea), (0x046d, 0xc52b)]);
        assert_eq!(
            cfg.upload_paths,
            vec![PathBuf::from("/tmp/a.txt"), PathBuf::from("/tmp/dir")]
        );
        assert_eq!(cfg.share_dir, Some(PathBuf::from("/tmp/shared")));
        assert!(cfg.mic_enabled);
    }

    #[test]
    fn decode_file_uri_handles_windows_drive_prefix_and_percent_encoding() {
        assert_eq!(
            decode_file_uri_path_for_os("file:///C:/Users/Alice/My%20VM.infinibay", true),
            Some(PathBuf::from("C:/Users/Alice/My VM.infinibay"))
        );
        assert_eq!(
            decode_file_uri_path_for_os("file://localhost/d:/VMs/dev%20box.infinibay", true),
            Some(PathBuf::from("d:/VMs/dev box.infinibay"))
        );
        assert_eq!(
            decode_file_uri_path_for_os("file://localhost/Users/Alice/My%20VM.infinibay", false),
            Some(PathBuf::from("/Users/Alice/My VM.infinibay"))
        );
        assert_eq!(
            decode_file_uri_path_for_os("infinibay://connect?host=1.2.3.4&vm=v1", false),
            None
        );
    }

    #[test]
    fn uri_token_populates_api_auth_token_only_never_reconnect_token() {
        let args = CliArgs::parse_from([
            "infinigpu-client",
            "infinibay://connect/?host=10.0.0.1&port=9443&vm=vm-1&ticket=tkt_1&token=gql_jwt_secret",
        ]);
        let cfg = ClientConfig::from_args(args).unwrap();
        assert_eq!(cfg.api_auth_token.as_deref(), Some("gql_jwt_secret"));
        assert_eq!(cfg.reconnect_token, None);
    }
}
