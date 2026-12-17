use crate::usb::parse_vid_pid;
use clap::{Parser, ValueEnum};
use infinigpu_proto::{parse_infinigpu_uri, VideoCodec};
use std::path::PathBuf;
use thiserror::Error;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 9443;
pub const DEFAULT_VM_ID: &str = "vm-01";
pub const DEFAULT_HEADLESS_FRAMES: u64 = 60;

#[derive(Debug, Error)]
pub enum CliError {
    #[error("invalid infinigpu URI: {0}")]
    InvalidUri(String),
    #[error("invalid --usb device specification: {0}")]
    InvalidUsbDevice(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CodecArg {
    H264,
    Hevc,
    Raw,
}

impl From<CodecArg> for VideoCodec {
    fn from(value: CodecArg) -> Self {
        match value {
            CodecArg::H264 => VideoCodec::H264,
            CodecArg::Hevc => VideoCodec::Hevc,
            CodecArg::Raw => VideoCodec::RawBgra,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "infinigpu-client",
    version,
    about = "Multiplatform InfiniGPU remote GPU streaming and Vulkan compute verification client"
)]
pub struct CliArgs {
    /// Optional positional URI: infinigpu://[ticket@]host[:port][/vm-id]
    #[arg(value_name = "URI")]
    pub positional_uri: Option<String>,

    /// Connection URI: infinigpu://[ticket@]host[:port][/vm-id]
    #[arg(long)]
    pub uri: Option<String>,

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

    /// Preferred video codec (h264, hevc, raw)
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

    /// Redirect a local USB device (VID:PID hex, e.g. 045e:02ea) on connect (repeatable, max 2)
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
}

#[derive(Debug, Clone)]
pub struct ClientConfig {
    pub host: String,
    pub port: u16,
    pub ticket: String,
    pub vm_id: String,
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
        let raw_uri = args.uri.as_deref().or(args.positional_uri.as_deref());

        let (uri_host, uri_port, uri_ticket, uri_path) = if let Some(u) = raw_uri {
            let parsed =
                parse_infinigpu_uri(u).map_err(|e| CliError::InvalidUri(e.to_string()))?;
            (
                Some(parsed.host),
                Some(parsed.port),
                if parsed.ticket.is_empty() {
                    None
                } else {
                    Some(parsed.ticket)
                },
                parsed.path,
            )
        } else {
            (None, None, None, String::new())
        };

        let launch_picker = !args.headless
            && (args.launcher
                || (args.positional_uri.is_none()
                    && args.uri.is_none()
                    && args.vm_id.is_none()
                    && args.ticket.is_none()
                    && args.host.is_none()));

        let host = args
            .host
            .or(uri_host)
            .unwrap_or_else(|| DEFAULT_HOST.to_string());
        let port = args.port.or(uri_port).unwrap_or(DEFAULT_PORT);
        let ticket = args.ticket.or(uri_ticket).unwrap_or_default();

        let vm_id = match args.vm_id {
            Some(id) => id,
            None => {
                let from_path = uri_path
                    .trim_matches('/')
                    .rsplit('/')
                    .next()
                    .filter(|s| !s.is_empty());
                let from_ticket = ticket.rsplitn(3, '.').nth(2).filter(|s| !s.is_empty());
                match from_path {
                    // Legacy URIs put the full ticket `<vm_id>.<exp>.<sig>` as the last path segment.
                    Some(seg) if seg == ticket && from_ticket.is_some() => {
                        from_ticket.unwrap().to_string()
                    }
                    Some(seg) => seg.to_string(),
                    None => from_ticket.unwrap_or(DEFAULT_VM_ID).to_string(),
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
}
