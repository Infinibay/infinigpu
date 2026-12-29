//! VAAPI hardware video encoder backend (AMD VCN & Intel QuickSync) via `ffmpeg` subprocess,
//! plus Linux DRM/PCI GPU vendor detection.
//!
//! Uses length-prefixed NUT framing for H.264/HEVC (and IVF for AV1) over `ffmpeg`'s stdout pipe
//! so encoded Access Units are NEVER split across arbitrary OS pipe read boundaries.

use crate::abr::AbrController;
use crate::nvenc_encoder::{EncoderError, FramePixelFormat};
use infinigpu_proto::VideoCodec;
use log::{debug, warn};
use std::collections::HashMap;
use std::io::{self, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Mutex, OnceLock};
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

impl GpuVendor {
    /// Converts a numeric PCI vendor ID (e.g. from Vulkan `VkPhysicalDeviceProperties.vendorID`)
    /// into a `GpuVendor`.
    pub fn from_pci_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 => Self::Amd,
            0x8086 => Self::Intel,
            _ => Self::Unknown,
        }
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VaapiProbe {
    Unavailable,
    Supported { low_power: bool },
}

fn vaapi_probe_cache() -> &'static Mutex<HashMap<(String, u8), VaapiProbe>> {
    static CACHE: OnceLock<Mutex<HashMap<(String, u8), VaapiProbe>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Minimum resolution used for VA-API encoder capability probes.
/// AMD VCN HEVC/AV1 and Intel AV1 reject tiny 64x64 surfaces; 256x256 is universally accepted.
pub(crate) const VAAPI_PROBE_RESOLUTION: &str = "256x256";

fn vaapi_probe_lavfi_input() -> String {
    format!("color=black:s={VAAPI_PROBE_RESOLUTION}:d=0.04")
}

fn run_vaapi_probe_once(render_node: &str, codec: VideoCodec, low_power: bool) -> Result<(), String> {
    let Some((encoder_name, mux_fmt)) = vaapi_codec_args(codec) else {
        return Err(format!("unsupported VAAPI codec {codec:?}"));
    };
    let lavfi_input = vaapi_probe_lavfi_input();
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-vaapi_device",
        render_node,
        "-f",
        "lavfi",
        "-i",
        &lavfi_input,
        "-vf",
        "format=nv12,hwupload",
        "-c:v",
        encoder_name,
        "-bf",
        "0",
    ]);
    if low_power && matches!(codec, VideoCodec::H264 | VideoCodec::Hevc) {
        cmd.args(["-low_power", "1"]);
    }
    cmd.args(["-frames:v", "1", "-f", mux_fmt, "-"]);
    let output = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to run ffmpeg probe: {e}"))?;
    if output.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(if stderr.is_empty() {
            format!("ffmpeg exited with {}", output.status)
        } else {
            stderr
        })
    }
}

fn probe_vaapi_codec(render_node: &str, codec: VideoCodec) -> VaapiProbe {
    if !Path::new(render_node).exists() || vaapi_codec_args(codec).is_none() {
        return VaapiProbe::Unavailable;
    }
    let key = (render_node.to_string(), codec as u8);
    if let Ok(cache) = vaapi_probe_cache().lock() {
        if let Some(&cached) = cache.get(&key) {
            return cached;
        }
    }

    let result = if matches!(codec, VideoCodec::H264 | VideoCodec::Hevc) {
        // Probe `-low_power 1` first (Intel HuC low-power mode), then fall back to normal mode
        // (required on AMD VCN and Intel GPUs without HuC firmware).
        match run_vaapi_probe_once(render_node, codec, true) {
            Ok(()) => VaapiProbe::Supported { low_power: true },
            Err(lp_err) => {
                debug!(
                    "VAAPI {:?} low_power probe failed on {}: {}; retrying without -low_power",
                    codec, render_node, lp_err
                );
                match run_vaapi_probe_once(render_node, codec, false) {
                    Ok(()) => VaapiProbe::Supported { low_power: false },
                    Err(err) => {
                        debug!(
                            "VAAPI {:?} probe failed on {}: {}",
                            codec, render_node, err
                        );
                        VaapiProbe::Unavailable
                    }
                }
            }
        }
    } else {
        match run_vaapi_probe_once(render_node, codec, false) {
            Ok(()) => VaapiProbe::Supported { low_power: false },
            Err(err) => {
                debug!(
                    "VAAPI {:?} probe failed on {}: {}",
                    codec, render_node, err
                );
                VaapiProbe::Unavailable
            }
        }
    };

    if let Ok(mut cache) = vaapi_probe_cache().lock() {
        cache.insert(key, result);
    }
    result
}

/// Returns `true` if `render_node` exists and `ffmpeg` can initialize a VAAPI `h264_vaapi`
/// hardware encode pipeline on it.
pub fn is_vaapi_available(render_node: &str) -> bool {
    is_vaapi_codec_available(render_node, VideoCodec::H264)
}

/// Returns `true` if `render_node` exists and `ffmpeg` can encode `codec` via VAAPI on it.
pub fn is_vaapi_codec_available(render_node: &str, codec: VideoCodec) -> bool {
    matches!(
        probe_vaapi_codec(render_node, codec),
        VaapiProbe::Supported { .. }
    )
}

fn vaapi_codec_args(codec: VideoCodec) -> Option<(&'static str, &'static str)> {
    match codec {
        VideoCodec::H264 => Some(("h264_vaapi", "nut")),
        VideoCodec::Hevc => Some(("hevc_vaapi", "nut")),
        VideoCodec::Av1 => Some(("av1_vaapi", "ivf")),
        VideoCodec::RawBgra => None,
    }
}

struct FfmpegProcess {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Vec<u8>>,
    reader: Option<JoinHandle<()>>,
    stderr_reader: Option<JoinHandle<()>>,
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
        if let Some(handle) = self.stderr_reader.take() {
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
    low_power: bool,
    active_bitrate_kbps: u32,
    pending_bitrate_kbps: u32,
    frames_sent: u64,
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
        let low_power = match probe_vaapi_codec(&render_node, codec) {
            VaapiProbe::Supported { low_power } => low_power,
            VaapiProbe::Unavailable => {
                return Err(EncoderError::Spawn(format!(
                    "VAAPI {:?} unavailable on {}",
                    codec, render_node
                )));
            }
        };
        let proc = spawn_ffmpeg(&render_node, w, h, fps, codec, bitrate_kbps, low_power)?;
        Ok(Self {
            render_node,
            width: w,
            height: h,
            fps,
            codec,
            low_power,
            active_bitrate_kbps: bitrate_kbps,
            pending_bitrate_kbps: bitrate_kbps,
            frames_sent: 0,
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
            self.low_power,
        )?;
        self.active_bitrate_kbps = self.pending_bitrate_kbps;
        self.frames_sent = 0;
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

        // Honor explicit `force_keyframe` after frame 0 by reinitializing the VAAPI process so
        // an immediate IDR + inline SPS/PPS is emitted cleanly.
        let need_forced_idr_restart = force_keyframe && self.frames_sent > 0;
        if self.proc.is_none() || need_forced_idr_restart || self.needs_bitrate_reinit(force_keyframe)
        {
            debug!(
                "Reinitializing VAAPI {:?} encoder on {} at {} kbps (force_idr={})",
                self.codec, self.render_node, self.pending_bitrate_kbps, force_keyframe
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
        self.frames_sent = self.frames_sent.saturating_add(1);

        let pkt = match proc.rx.recv_timeout(Duration::from_millis(500)) {
            Ok(pkt) => pkt,
            Err(mpsc::RecvTimeoutError::Timeout) => return Err(EncoderError::Timeout),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(dead) = self.proc.take() {
                    dead.shutdown();
                }
                return Err(EncoderError::ProcessExited);
            }
        };
        out.clear();
        out.extend_from_slice(&pkt);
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

/// Returns `true` if `ffmpeg` with `libx264` is available on this host for low-latency
/// software H.264 fallback when no hardware encoder can initialize.
pub fn is_libx264_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=256x256:d=0.04",
                "-vf",
                "format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-bf",
                "0",
                "-frames:v",
                "1",
                "-f",
                "nut",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

/// Low-latency software H.264 fallback encoder (`ffmpeg -c:v libx264 -preset ultrafast -tune zerolatency`)
/// using length-prefixed NUT framing over stdout so streaming stays smooth even when hardware
/// encode is unavailable on any vendor.
pub struct SoftwareX264Encoder {
    width: u16,
    height: u16,
    fps: u16,
    active_bitrate_kbps: u32,
    pending_bitrate_kbps: u32,
    frames_sent: u64,
    proc: Option<FfmpegProcess>,
    swap_buf: Vec<u8>,
}

impl SoftwareX264Encoder {
    pub fn new(width: u16, height: u16, fps: u16) -> Result<Self, EncoderError> {
        let initial_kbps = AbrController::initial_bitrate_kbps(width, height);
        Self::with_bitrate(width, height, fps, initial_kbps)
    }

    pub fn with_bitrate(
        width: u16,
        height: u16,
        fps: u16,
        bitrate_kbps: u32,
    ) -> Result<Self, EncoderError> {
        let w = (width.max(64)) & !1;
        let h = (height.max(64)) & !1;
        let fps = fps.clamp(1, 240);
        if !is_libx264_available() {
            return Err(EncoderError::Spawn(
                "ffmpeg libx264 software encoder unavailable".into(),
            ));
        }
        let proc = spawn_ffmpeg_libx264(w, h, fps, bitrate_kbps)?;
        Ok(Self {
            width: w,
            height: h,
            fps,
            active_bitrate_kbps: bitrate_kbps,
            pending_bitrate_kbps: bitrate_kbps,
            frames_sent: 0,
            proc: Some(proc),
            swap_buf: Vec::new(),
        })
    }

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
        let next = spawn_ffmpeg_libx264(self.width, self.height, self.fps, self.pending_bitrate_kbps)?;
        self.active_bitrate_kbps = self.pending_bitrate_kbps;
        self.frames_sent = 0;
        self.proc = Some(next);
        Ok(())
    }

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

        let need_forced_idr_restart = force_keyframe && self.frames_sent > 0;
        if self.proc.is_none() || need_forced_idr_restart || self.needs_bitrate_reinit(force_keyframe)
        {
            debug!(
                "Reinitializing libx264 software encoder at {} kbps (force_idr={})",
                self.pending_bitrate_kbps, force_keyframe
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
            warn!("libx264 ffmpeg stdin write failed: {e}");
            if let Some(dead) = self.proc.take() {
                dead.shutdown();
            }
            return Err(EncoderError::Write(e.to_string()));
        }
        self.frames_sent = self.frames_sent.saturating_add(1);

        let pkt = match proc.rx.recv_timeout(Duration::from_millis(1000)) {
            Ok(pkt) => pkt,
            Err(mpsc::RecvTimeoutError::Timeout) => return Err(EncoderError::Timeout),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(dead) = self.proc.take() {
                    dead.shutdown();
                }
                return Err(EncoderError::ProcessExited);
            }
        };
        out.clear();
        out.extend_from_slice(&pkt);
        Ok(())
    }
}

impl Drop for SoftwareX264Encoder {
    fn drop(&mut self) {
        if let Some(proc) = self.proc.take() {
            proc.shutdown();
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal Length-Prefixed NUT Demuxer (for exact Annex-B H.264/HEVC framing)
// ---------------------------------------------------------------------------

const NUT_MAIN_STARTCODE: u64 = 0x4E4D_7A56_1F5F_04AD;
const NUT_FLAG_PTS: u64 = 1 << 3;
const NUT_FLAG_STREAM_ID: u64 = 1 << 4;
const NUT_FLAG_SIZE_MSB: u64 = 1 << 5;
const NUT_FLAG_CHECKSUM: u64 = 1 << 6;
const NUT_FLAG_RESERVED: u64 = 1 << 7;
const NUT_FLAG_SM_DATA: u64 = 1 << 8;
const NUT_FLAG_HEADER_IDX: u64 = 1 << 10;
const NUT_FLAG_MATCH_TIME: u64 = 1 << 11;
const NUT_FLAG_CODED: u64 = 1 << 12;
const NUT_FLAG_INVALID: u64 = 1 << 13;
const MAX_NUT_FRAME_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy, Default)]
struct NutFrameCode {
    flags: u64,
    data_size_mul: u64,
    data_size_lsb: u64,
    header_idx: usize,
}

fn nut_read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn nut_read_v<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut val = 0u64;
    for _ in 0..10 {
        let b = nut_read_u8(r)?;
        val = (val << 7) | u64::from(b & 0x7F);
        if (b & 0x80) == 0 {
            return Ok(val);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "NUT varint overflow",
    ))
}

fn nut_read_s<R: Read>(r: &mut R) -> io::Result<i64> {
    let t = nut_read_v(r)?.wrapping_add(1);
    if (t & 1) != 0 {
        Ok(-((t >> 1) as i64))
    } else {
        Ok((t >> 1) as i64)
    }
}

fn nut_skip_exact<R: Read>(r: &mut R, mut len: usize) -> io::Result<()> {
    let mut sink = [0u8; 4096];
    while len > 0 {
        let step = len.min(sink.len());
        r.read_exact(&mut sink[..step])?;
        len -= step;
    }
    Ok(())
}

fn nut_skip_sm_data<R: Read>(r: &mut R) -> io::Result<()> {
    for _ in 0..2 {
        let count = nut_read_v(r)?;
        for _ in 0..count {
            let name_len = nut_read_v(r)? as usize;
            if name_len > 65536 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "NUT sm_data name too long"));
            }
            nut_skip_exact(r, name_len)?;
            let v = nut_read_s(r)?;
            if v == -1 {
                let s_len = nut_read_v(r)? as usize;
                if s_len > 1024 * 1024 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "NUT sm_data string too long"));
                }
                nut_skip_exact(r, s_len)?;
            } else if v == -2 {
                let t_len = nut_read_v(r)? as usize;
                nut_skip_exact(r, t_len)?;
                let v_len = nut_read_v(r)? as usize;
                nut_skip_exact(r, v_len)?;
            } else if v == -3 {
                let _ = nut_read_s(r)?;
            } else if v == -4 {
                let _ = nut_read_v(r)?;
                let _ = nut_read_v(r)?;
            } else if v < -4 {
                let _ = nut_read_s(r)?;
            }
        }
    }
    Ok(())
}

fn parse_nut_main_header(body: &[u8]) -> io::Result<([NutFrameCode; 256], Vec<Vec<u8>>)> {
    let mut cur = io::Cursor::new(body);
    let version = nut_read_v(&mut cur)?;
    if version > 3 {
        let _minor = nut_read_v(&mut cur)?;
    }
    let _stream_count = nut_read_v(&mut cur)?;
    let _max_distance = nut_read_v(&mut cur)?;
    let time_base_count = nut_read_v(&mut cur)?;
    for _ in 0..time_base_count {
        let _num = nut_read_v(&mut cur)?;
        let _den = nut_read_v(&mut cur)?;
    }

    let mut table = [NutFrameCode::default(); 256];
    let mut tmp_mul = 1u64;
    let mut tmp_head_idx = 0usize;
    let mut i = 0usize;
    while i < 256 {
        let tmp_flags = nut_read_v(&mut cur)?;
        let tmp_fields = nut_read_v(&mut cur)?;
        if tmp_fields > 0 {
            let _tmp_pts = nut_read_s(&mut cur)?;
        }
        if tmp_fields > 1 {
            tmp_mul = nut_read_v(&mut cur)?;
        }
        if tmp_fields > 2 {
            let _tmp_stream = nut_read_v(&mut cur)?;
        }
        let tmp_size = if tmp_fields > 3 {
            nut_read_v(&mut cur)?
        } else {
            0
        };
        if tmp_fields > 4 {
            let _tmp_res = nut_read_v(&mut cur)?;
        }
        let count = if tmp_fields > 5 {
            nut_read_v(&mut cur)?
        } else {
            tmp_mul.saturating_sub(tmp_size)
        };
        if tmp_fields > 6 {
            let _tmp_match = nut_read_s(&mut cur)?;
        }
        if tmp_fields > 7 {
            tmp_head_idx = nut_read_v(&mut cur)? as usize;
        }
        for _ in 8..tmp_fields {
            let _ = nut_read_v(&mut cur)?;
        }
        let mut j = 0u64;
        while j < count && i < 256 {
            if i == b'N' as usize {
                table[i] = NutFrameCode {
                    flags: NUT_FLAG_INVALID,
                    data_size_mul: 1,
                    data_size_lsb: 0,
                    header_idx: 0,
                };
                i += 1;
                continue;
            }
            table[i] = NutFrameCode {
                flags: tmp_flags,
                data_size_mul: tmp_mul,
                data_size_lsb: tmp_size.saturating_add(j),
                header_idx: tmp_head_idx,
            };
            j += 1;
            i += 1;
        }
    }

    let mut elision_headers: Vec<Vec<u8>> = vec![Vec::new()];
    if (cur.position() as usize) < body.len() {
        let header_count_minus1 = nut_read_v(&mut cur)? as usize;
        for _ in 0..header_count_minus1 {
            let len = nut_read_v(&mut cur)? as usize;
            if len > 4096 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "NUT elision header too large",
                ));
            }
            let mut hdr = vec![0u8; len];
            cur.read_exact(&mut hdr)?;
            elision_headers.push(hdr);
        }
    }

    Ok((table, elision_headers))
}

/// Reads complete length-prefixed frames from a NUT stream and invokes `on_frame` for each.
pub(crate) fn demux_nut_stream<R: Read>(
    r: &mut R,
    mut on_frame: impl FnMut(Vec<u8>) -> bool,
) -> io::Result<()> {
    // Skip file_id_string up to and including the NUL terminator.
    loop {
        let b = nut_read_u8(r)?;
        if b == 0 {
            break;
        }
    }

    let mut table = [NutFrameCode {
        flags: NUT_FLAG_INVALID,
        data_size_mul: 1,
        data_size_lsb: 0,
        header_idx: 0,
    }; 256];
    let mut elision_headers: Vec<Vec<u8>> = vec![Vec::new()];
    let mut have_main = false;

    loop {
        let first = match nut_read_u8(r) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(e),
        };

        if first == b'N' {
            let mut rest = [0u8; 7];
            r.read_exact(&mut rest)?;
            let mut sc_bytes = [0u8; 8];
            sc_bytes[0] = b'N';
            sc_bytes[1..8].copy_from_slice(&rest);
            let startcode = u64::from_be_bytes(sc_bytes);
            let forward_ptr = nut_read_v(r)? as usize;
            if forward_ptr > 4096 {
                let mut hdr_crc = [0u8; 4];
                r.read_exact(&mut hdr_crc)?;
            }
            if !(4..=MAX_NUT_FRAME_BYTES).contains(&forward_ptr) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid NUT forward_ptr: {forward_ptr}"),
                ));
            }
            let body_len = forward_ptr - 4;
            if startcode == NUT_MAIN_STARTCODE {
                let mut body = vec![0u8; body_len];
                r.read_exact(&mut body)?;
                let mut crc = [0u8; 4];
                r.read_exact(&mut crc)?;
                let (parsed_table, parsed_headers) = parse_nut_main_header(&body)?;
                table = parsed_table;
                elision_headers = parsed_headers;
                have_main = true;
            } else {
                nut_skip_exact(r, forward_ptr)?;
            }
            continue;
        }

        if !have_main {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "NUT frame received before main header",
            ));
        }

        let entry = table[first as usize];
        let mut flags = entry.flags;
        if (flags & NUT_FLAG_CODED) != 0 {
            flags ^= nut_read_v(r)?;
        }
        if (flags & NUT_FLAG_INVALID) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid NUT framecode 0x{first:02x}"),
            ));
        }
        if (flags & NUT_FLAG_STREAM_ID) != 0 {
            let _stream_id = nut_read_v(r)?;
        }
        if (flags & NUT_FLAG_PTS) != 0 {
            let _pts = nut_read_v(r)?;
        }
        let data_size_msb = if (flags & NUT_FLAG_SIZE_MSB) != 0 {
            nut_read_v(r)?
        } else {
            0
        };
        if (flags & NUT_FLAG_MATCH_TIME) != 0 {
            let _match_time = nut_read_s(r)?;
        }
        let header_idx = if (flags & NUT_FLAG_HEADER_IDX) != 0 {
            nut_read_v(r)? as usize
        } else {
            entry.header_idx
        };
        if (flags & NUT_FLAG_RESERVED) != 0 {
            let res_count = nut_read_v(r)?;
            for _ in 0..res_count {
                let _ = nut_read_v(r)?;
            }
        }
        if (flags & NUT_FLAG_CHECKSUM) != 0 {
            let mut crc = [0u8; 4];
            r.read_exact(&mut crc)?;
        }
        if (flags & NUT_FLAG_SM_DATA) != 0 {
            nut_skip_sm_data(r)?;
        }

        let data_size = entry
            .data_size_lsb
            .saturating_add(data_size_msb.saturating_mul(entry.data_size_mul))
            as usize;
        if data_size > MAX_NUT_FRAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("NUT frame size exceeds limit: {data_size}"),
            ));
        }
        let prefix = elision_headers.get(header_idx).map(Vec::as_slice).unwrap_or(&[]);
        let mut payload = vec![0u8; prefix.len() + data_size];
        if !prefix.is_empty() {
            payload[..prefix.len()].copy_from_slice(prefix);
        }
        if data_size > 0 {
            r.read_exact(&mut payload[prefix.len()..])?;
        }
        if !payload.is_empty() && !on_frame(payload) {
            return Ok(());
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
    low_power: bool,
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
    if low_power && matches!(codec, VideoCodec::H264 | VideoCodec::Hevc) {
        cmd.args(["-low_power", "1"]);
    }
    cmd.args(["-f", mux_fmt, "pipe:1"]);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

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
    let stderr = child.stderr.take();

    let node_log = render_node.to_string();
    let stderr_reader = stderr.and_then(|mut err_pipe| {
        thread::Builder::new()
            .name("vaapi-stderr".into())
            .spawn(move || {
                let mut msg = String::new();
                let _ = err_pipe.read_to_string(&mut msg);
                let trimmed = msg.trim();
                if !trimmed.is_empty() {
                    warn!("VAAPI ffmpeg ({node_log}, {codec:?}) stderr: {trimmed}");
                }
            })
            .ok()
    });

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
                    if len == 0 || len > MAX_NUT_FRAME_BYTES {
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
                // NUT container delivers exact length-prefixed Annex-B Access Units with zero delay.
                if let Err(e) = demux_nut_stream(&mut r, |pkt| tx.send(pkt).is_ok()) {
                    debug!("VAAPI NUT demuxer ended: {e}");
                }
            }
        })
        .map_err(|e| EncoderError::Spawn(format!("failed to spawn vaapi reader thread: {e}")))?;

    Ok(FfmpegProcess {
        child,
        stdin: Some(stdin),
        rx,
        reader: Some(reader),
        stderr_reader,
    })
}

fn spawn_ffmpeg_libx264(
    width: u16,
    height: u16,
    fps: u16,
    bitrate_kbps: u32,
) -> Result<FfmpegProcess, EncoderError> {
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
        "-flags",
        "low_delay",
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
        "format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-tune",
        "zerolatency",
        "-profile:v",
        "baseline",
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
        "-x264-params",
        "repeat-headers=1",
        "-flush_packets",
        "1",
        "-f",
        "nut",
        "pipe:1",
    ]);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| EncoderError::Spawn(format!("failed to spawn ffmpeg libx264: {e}")))?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| EncoderError::Spawn("missing ffmpeg libx264 stdin pipe".into()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| EncoderError::Spawn("missing ffmpeg libx264 stdout pipe".into()))?;
    let stderr = child.stderr.take();

    let stderr_reader = stderr.and_then(|mut err_pipe| {
        thread::Builder::new()
            .name("libx264-stderr".into())
            .spawn(move || {
                let mut msg = String::new();
                let _ = err_pipe.read_to_string(&mut msg);
                let trimmed = msg.trim();
                if !trimmed.is_empty() {
                    warn!("libx264 ffmpeg stderr: {trimmed}");
                }
            })
            .ok()
    });

    let (tx, rx) = mpsc::channel::<Vec<u8>>();
    let reader = thread::Builder::new()
        .name("libx264-stdout".into())
        .spawn(move || {
            let mut r = BufReader::with_capacity(256 * 1024, stdout);
            if let Err(e) = demux_nut_stream(&mut r, |pkt| tx.send(pkt).is_ok()) {
                debug!("libx264 NUT demuxer ended: {e}");
            }
        })
        .map_err(|e| EncoderError::Spawn(format!("failed to spawn libx264 reader thread: {e}")))?;

    Ok(FfmpegProcess {
        child,
        stdin: Some(stdin),
        rx,
        reader: Some(reader),
        stderr_reader,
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

    #[test]
    fn vaapi_probe_uses_256x256_resolution() {
        assert_eq!(VAAPI_PROBE_RESOLUTION, "256x256");
        assert!(vaapi_probe_lavfi_input().contains("s=256x256"));
    }

    #[test]
    fn vendor_from_numeric_pci_id() {
        assert_eq!(GpuVendor::from_pci_vendor_id(0x10DE), GpuVendor::Nvidia);
        assert_eq!(GpuVendor::from_pci_vendor_id(0x1002), GpuVendor::Amd);
        assert_eq!(GpuVendor::from_pci_vendor_id(0x8086), GpuVendor::Intel);
        assert_eq!(GpuVendor::from_pci_vendor_id(0x9999), GpuVendor::Unknown);
    }

    #[test]
    fn software_libx264_encodes_live_h264_frames() {
        if !is_libx264_available() {
            return;
        }
        let mut enc = SoftwareX264Encoder::new(320, 240, 30).expect("libx264 encoder");
        let mut out = Vec::new();
        for idx in 0..3u64 {
            let bgra = crate::nvenc_encoder::generate_test_frame_bgra(320, 240, idx, 0);
            enc.encode_into(&bgra, FramePixelFormat::Bgra, idx == 0, &mut out)
                .expect("libx264 encode_into");
            assert!(!out.is_empty(), "frame {idx} must be non-empty");
            if idx == 0 {
                assert!(
                    crate::nvenc_encoder::detect_keyframe(&out, VideoCodec::H264),
                    "first libx264 frame must contain SPS/IDR keyframe"
                );
            }
        }
    }

    #[test]
    fn nut_demuxer_extracts_complete_annexb_frames_from_ffmpeg() {
        let Ok(out) = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=s=64x64:d=0.1:r=30",
                "-vf",
                "format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-bf",
                "0",
                "-f",
                "nut",
                "pipe:1",
            ])
            .output()
        else {
            return;
        };
        if !out.status.success() {
            return;
        }
        let mut frames = Vec::new();
        demux_nut_stream(&mut io::Cursor::new(&out.stdout), |pkt| {
            frames.push(pkt);
            true
        })
        .expect("NUT demux");
        assert_eq!(frames.len(), 3, "expected 3 exact H.264 AUs");
        assert!(
            crate::nvenc_encoder::detect_keyframe(&frames[0], VideoCodec::H264),
            "first NUT frame must be a complete H.264 IDR/SPS keyframe"
        );
        for f in &frames {
            assert!(
                f.windows(4).any(|w| w == [0, 0, 0, 1]) || f.windows(3).any(|w| w == [0, 0, 1]),
                "every demuxed NUT frame must contain valid Annex-B start codes"
            );
        }
    }
}
