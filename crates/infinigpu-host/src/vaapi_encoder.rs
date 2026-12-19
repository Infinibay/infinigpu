//! VAAPI hardware video encoder backend (AMD VCN & Intel QuickSync) via `ffmpeg` subprocess,
//! plus Linux DRM/PCI GPU vendor detection.
//!
//! Spawns `ffmpeg -vaapi_device <render_node> -f rawvideo -pix_fmt bgra ...` with zero-latency
//! flags when encoding on AMD/Intel GPUs (or as a fallback when NVENC is unavailable).

use crate::abr::AbrController;
use crate::nvenc_encoder::{EncoderError, FramePixelFormat};
use infinigpu_proto::VideoCodec;
use log::{debug, warn};
use std::io::{BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// PCI vendor ID for NVIDIA GPUs.
pub const PCI_VENDOR_NVIDIA: u16 = 0x10DE;
/// PCI vendor ID for AMD GPUs.
pub const PCI_VENDOR_AMD: u16 = 0x1002;
/// PCI vendor ID for Intel GPUs.
pub const PCI_VENDOR_INTEL: u16 = 0x8086;

/// Detected GPU hardware vendor from sysfs PCI vendor ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Unknown,
}

/// Parses a sysfs PCI vendor string such as `"0x10de\n"`, `"0x1002"`, or `"8086"`.
pub fn parse_pci_vendor_id(raw: &str) -> GpuVendor {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    match u16::from_str_radix(hex, 16) {
        Ok(PCI_VENDOR_NVIDIA) => GpuVendor::Nvidia,
        Ok(PCI_VENDOR_AMD) => GpuVendor::Amd,
        Ok(PCI_VENDOR_INTEL) => GpuVendor::Intel,
        _ => GpuVendor::Unknown,
    }
}

/// Detects the GPU vendor for a Linux DRM render node (e.g. `"/dev/dri/renderD128"`).
pub fn detect_gpu_vendor(render_node: &str) -> GpuVendor {
    let Some(name) = Path::new(render_node).file_name().and_then(|n| n.to_str()) else {
        return GpuVendor::Unknown;
    };
    let sysfs_path = format!("/sys/class/drm/{name}/device/vendor");
    match std::fs::read_to_string(&sysfs_path) {
        Ok(contents) => parse_pci_vendor_id(&contents),
        Err(_) => GpuVendor::Unknown,
    }
}

/// Resolves a zero-based `gpu_index` to its DRM render node path and detected vendor.
pub fn detect_gpu_by_index(gpu_index: u32) -> (String, GpuVendor) {
    let mut nodes: Vec<String> = std::fs::read_dir("/dev/dri")
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            if name.starts_with("renderD") {
                Some(format!("/dev/dri/{name}"))
            } else {
                None
            }
        })
        .collect();
    nodes.sort();
    let render_node = nodes
        .get(gpu_index as usize)
        .cloned()
        .unwrap_or_else(|| format!("/dev/dri/renderD{}", 128 + gpu_index));
    let vendor = detect_gpu_vendor(&render_node);
    (render_node, vendor)
}

/// Returns `true` if `render_node` exists and `ffmpeg` can initialize a VAAPI `h264_vaapi`
/// hardware encode pipeline on it.
pub fn is_vaapi_available(render_node: &str) -> bool {
    is_vaapi_codec_available(render_node, VideoCodec::H264)
}

/// Returns `true` if `render_node` exists and `ffmpeg` can encode `codec` via VAAPI on it.
pub fn is_vaapi_codec_available(render_node: &str, codec: VideoCodec) -> bool {
    if !Path::new(render_node).exists() {
        return false;
    }
    let Some((encoder_name, _)) = vaapi_codec_args(codec) else {
        return false;
    };
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-vaapi_device",
            render_node,
            "-f",
            "lavfi",
            "-i",
            "color=black:s=64x64:d=0.04",
            "-vf",
            "format=nv12,hwupload",
            "-c:v",
            encoder_name,
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    matches!(status, Ok(s) if s.success())
}

fn vaapi_codec_args(codec: VideoCodec) -> Option<(&'static str, &'static str)> {
    match codec {
        VideoCodec::H264 => Some(("h264_vaapi", "h264")),
        VideoCodec::Hevc => Some(("hevc_vaapi", "hevc")),
        VideoCodec::Av1 => Some(("av1_vaapi", "ivf")),
        VideoCodec::RawBgra => None,
    }
}

struct FfmpegProcess {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Vec<u8>>,
    reader: Option<JoinHandle<()>>,
}

impl FfmpegProcess {
    fn shutdown(mut self) {
        drop(self.stdin.take());
        let deadline = Instant::now() + Duration::from_millis(200);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) if Instant::now() >= deadline => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
                Ok(None) => thread::sleep(Duration::from_millis(10)),
            }
        }
        if let Some(handle) = self.reader.take() {
            let _ = handle.join();
        }
    }
}

/// Hardware encoder backed by `ffmpeg` VAAPI (`h264_vaapi`, `hevc_vaapi`, `av1_vaapi`).
pub struct VaapiEncoder {
    render_node: String,
    width: u16,
    height: u16,
    fps: u16,
    codec: VideoCodec,
    active_bitrate_kbps: u32,
    pending_bitrate_kbps: u32,
    proc: Option<FfmpegProcess>,
    /// Scratch buffer used only when converting `FramePixelFormat::Rgba` -> BGRA.
    swap_buf: Vec<u8>,
}

impl VaapiEncoder {
    /// Spawns a VAAPI `ffmpeg` encoder subprocess for `render_node`.
    pub fn new(
        render_node: String,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
    ) -> Result<Self, EncoderError> {
        let initial_kbps = AbrController::initial_bitrate_kbps(width, height);
        Self::with_bitrate(render_node, width, height, fps, codec, initial_kbps)
    }

    /// Spawns a VAAPI `ffmpeg` encoder subprocess with an explicit target bitrate in kbps.
    pub fn with_bitrate(
        render_node: String,
        width: u16,
        height: u16,
        fps: u16,
        codec: VideoCodec,
        bitrate_kbps: u32,
    ) -> Result<Self, EncoderError> {
        let w = (width.max(64)) & !1;
        let h = (height.max(64)) & !1;
        let fps = fps.clamp(1, 240);
        if vaapi_codec_args(codec).is_none() {
            return Err(EncoderError::Spawn(format!(
                "VAAPI does not support codec {codec:?}"
            )));
        }
        if !Path::new(&render_node).exists() {
            return Err(EncoderError::Spawn(format!(
                "VAAPI render node {render_node} does not exist"
            )));
        }
        let proc = spawn_ffmpeg(&render_node, w, h, fps, codec, bitrate_kbps)?;
        Ok(Self {
            render_node,
            width: w,
            height: h,
            fps,
            codec,
            active_bitrate_kbps: bitrate_kbps,
            pending_bitrate_kbps: bitrate_kbps,
            proc: Some(proc),
            swap_buf: Vec::new(),
        })
    }

    pub fn render_node(&self) -> &str {
        &self.render_node
    }

    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    /// Updates the desired target bitrate in kbps. Applied cleanly on the next keyframe
    /// or when the delta exceeds 15% of the active bitrate.
    pub fn set_target_bitrate_kbps(&mut self, kbps: u32) {
        self.pending_bitrate_kbps = kbps.clamp(
            crate::abr::MIN_BITRATE_KBPS,
            crate::abr::MAX_BITRATE_KBPS,
        );
    }

    fn needs_bitrate_reinit(&self, force_keyframe: bool) -> bool {
        if self.pending_bitrate_kbps == self.active_bitrate_kbps {
            return false;
        }
        if force_keyframe {
            return true;
        }
        let diff = self.pending_bitrate_kbps.abs_diff(self.active_bitrate_kbps);
        diff.saturating_mul(100) >= self.active_bitrate_kbps.saturating_mul(15)
    }

    fn restart(&mut self) -> Result<(), EncoderError> {
        if let Some(old) = self.proc.take() {
            old.shutdown();
        }
        let next = spawn_ffmpeg(
            &self.render_node,
            self.width,
            self.height,
            self.fps,
            self.codec,
            self.pending_bitrate_kbps,
        )?;
        self.active_bitrate_kbps = self.pending_bitrate_kbps;
        self.proc = Some(next);
        Ok(())
    }

    /// Encodes one 32-bit `Bgra` or `Rgba` frame into `out`.
    pub fn encode_into(
        &mut self,
        pixels: &[u8],
        format: FramePixelFormat,
        force_keyframe: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), EncoderError> {
        let expected = (self.width as usize) * (self.height as usize) * 4;
        if pixels.len() != expected {
            return Err(EncoderError::InvalidFrameSize {
                expected,
                actual: pixels.len(),
            });
        }

        if self.proc.is_none() || self.needs_bitrate_reinit(force_keyframe) {
            debug!(
                "Reinitializing VAAPI {:?} encoder on {} at {} kbps",
                self.codec, self.render_node, self.pending_bitrate_kbps
            );
            self.restart()?;
        }

        let input: &[u8] = match format {
            FramePixelFormat::Bgra => pixels,
            FramePixelFormat::Rgba => {
                self.swap_buf.resize(expected, 0);
                for (sp, dp) in pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(self.swap_buf.as_chunks_mut::<4>().0.iter_mut())
                {
                    dp[0] = sp[2];
                    dp[1] = sp[1];
                    dp[2] = sp[0];
                    dp[3] = sp[3];
                }
                &self.swap_buf
            }
        };

        let proc = self.proc.as_mut().ok_or(EncoderError::ProcessExited)?;
        let stdin = proc.stdin.as_mut().ok_or(EncoderError::ProcessExited)?;
        if let Err(e) = stdin.write_all(input).and_then(|_| stdin.flush()) {
            warn!("VAAPI ffmpeg stdin write failed: {e}");
            if let Some(dead) = self.proc.take() {
                dead.shutdown();
            }
            return Err(EncoderError::Write(e.to_string()));
        }

        let first = match proc.rx.recv_timeout(Duration::from_millis(500)) {
            Ok(chunk) => chunk,
            Err(mpsc::RecvTimeoutError::Timeout) => return Err(EncoderError::Timeout),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(dead) = self.proc.take() {
                    dead.shutdown();
                }
                return Err(EncoderError::ProcessExited);
            }
        };
        out.clear();
        out.extend_from_slice(&first);
        // Drain any immediately-queued chunks for Annex-B streams.
        if self.codec != VideoCodec::Av1 {
            while let Ok(chunk) = proc.rx.try_recv() {
                out.extend_from_slice(&chunk);
            }
        }
        Ok(())
    }
}

impl Drop for VaapiEncoder {
    fn drop(&mut self) {
        if let Some(proc) = self.proc.take() {
            proc.shutdown();
        }
    }
}

fn spawn_ffmpeg(
    render_node: &str,
    width: u16,
    height: u16,
    fps: u16,
    codec: VideoCodec,
    bitrate_kbps: u32,
) -> Result<FfmpegProcess, EncoderError> {
    let (encoder_name, mux_fmt) = vaapi_codec_args(codec).ok_or_else(|| {
        EncoderError::Spawn(format!("unsupported VAAPI codec {codec:?}"))
    })?;
    let size = format!("{width}x{height}");
    let fps_str = fps.to_string();
    let gop = (fps as u32).saturating_mul(2).max(30).to_string();
    let br = format!("{bitrate_kbps}k");
    let maxrate = format!("{}k", bitrate_kbps.saturating_mul(3) / 2);
    let bufsize = format!("{}k", (bitrate_kbps / (fps as u32).max(1)).max(256));

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-fflags",
        "nobuffer",
        "-flags",
        "low_delay",
        "-vaapi_device",
        render_node,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgra",
        "-s",
        &size,
        "-r",
        &fps_str,
        "-i",
        "pipe:0",
        "-vf",
        "format=nv12,hwupload",
        "-c:v",
        encoder_name,
        "-bf",
        "0",
        "-g",
        &gop,
        "-b:v",
        &br,
        "-maxrate",
        &maxrate,
        "-bufsize",
        &bufsize,
        "-flush_packets",
        "1",
    ]);
    if matches!(codec, VideoCodec::H264 | VideoCodec::Hevc) {
        cmd.args(["-low_power", "1"]);
    }
    cmd.args(["-f", mux_fmt, "pipe:1"]);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let mut child = cmd
        .spawn()
        .map_err(|e| EncoderError::Spawn(format!("failed to spawn ffmpeg VAAPI: {e}")))?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| EncoderError::Spawn("missing ffmpeg stdin pipe".into()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| EncoderError::Spawn("missing ffmpeg stdout pipe".into()))?;

    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let reader = thread::Builder::new()
        .name("vaapi-stdout".into())
        .spawn(move || {
            let mut r = BufReader::with_capacity(256 * 1024, stdout);
            if codec == VideoCodec::Av1 {
                // IVF stream: 32-byte file header followed by [u32 LE frame_size][u64 LE pts][payload].
                let mut file_hdr = [0u8; 32];
                if r.read_exact(&mut file_hdr).is_err() {
                    return;
                }
                let mut frame_hdr = [0u8; 12];
                while r.read_exact(&mut frame_hdr).is_ok() {
                    let len = u32::from_le_bytes([
                        frame_hdr[0],
                        frame_hdr[1],
                        frame_hdr[2],
                        frame_hdr[3],
                    ]) as usize;
                    if len == 0 || len > 32 * 1024 * 1024 {
                        break;
                    }
                    let mut payload = vec![0u8; len];
                    if r.read_exact(&mut payload).is_err() {
                        break;
                    }
                    if tx.send(payload).is_err() {
                        break;
                    }
                }
            } else {
                let mut buf = vec![0u8; 256 * 1024];
                while let Ok(n) = r.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    if tx.send(buf[..n].to_vec()).is_err() {
                        break;
                    }
                }
            }
        })
        .map_err(|e| EncoderError::Spawn(format!("failed to spawn vaapi reader thread: {e}")))?;

    Ok(FfmpegProcess {
        child,
        stdin: Some(stdin),
        rx,
        reader: Some(reader),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pci_vendor_id_parsing() {
        assert_eq!(parse_pci_vendor_id("0x10de\n"), GpuVendor::Nvidia);
        assert_eq!(parse_pci_vendor_id("0x10DE"), GpuVendor::Nvidia);
        assert_eq!(parse_pci_vendor_id("0x1002\n"), GpuVendor::Amd);
        assert_eq!(parse_pci_vendor_id("0x8086"), GpuVendor::Intel);
        assert_eq!(parse_pci_vendor_id("8086"), GpuVendor::Intel);
        assert_eq!(parse_pci_vendor_id("0x1234"), GpuVendor::Unknown);
        assert_eq!(parse_pci_vendor_id("not-hex"), GpuVendor::Unknown);
    }

    #[test]
    fn nonexistent_render_node_reports_unavailable() {
        assert_eq!(
            detect_gpu_vendor("/dev/dri/renderD_does_not_exist"),
            GpuVendor::Unknown
        );
        assert!(!is_vaapi_available("/dev/dri/renderD_does_not_exist"));
    }

    #[test]
    fn detects_local_render_node_if_present() {
        if Path::new("/dev/dri/renderD128").exists() {
            let vendor = detect_gpu_vendor("/dev/dri/renderD128");
            assert_ne!(vendor, GpuVendor::Unknown);
        }
    }
}
